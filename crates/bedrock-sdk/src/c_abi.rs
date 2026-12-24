use bedrock_ir::{
    Callee, ExternId, FnLinkage, FuncId, IrBuilder, ModuleBuilder, ParamAttr, Type, ValueId,
};

/// Target C Application Binary Interface (ABI) for struct layout and call lowering.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CAbi {
    /// System V AMD64 ABI (Linux, macOS, BSD on x86_64).
    SysV64,
    /// ARM64 Procedure Call Standard (Linux/ELF on aarch64).
    Aapcs64,
    /// Apple Darwin ARM64 Procedure Call Standard (macOS on aarch64: variadic arguments always pass on the stack).
    Aapcs64Darwin,
}

impl CAbi {
    /// Returns the C ABI matching the current compilation host architecture and OS.
    pub fn host() -> Self {
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            CAbi::Aapcs64Darwin
        }
        #[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
        {
            CAbi::Aapcs64
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            CAbi::SysV64
        }
    }

    #[inline]
    pub(crate) fn is_aapcs64(self) -> bool {
        matches!(self, CAbi::Aapcs64 | CAbi::Aapcs64Darwin)
    }
}

/// C type description for computing ABI-exact struct layouts and FFI calling conventions.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CType {
    Bool,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    I128,
    U128,
    F32,
    F64,
    Ptr,
    /// Fixed-length C array `[elem; len]`.
    Array(Box<CType>, u32),
    /// C `struct` with fields laid out in order using standard C alignment rules.
    Struct(Vec<CType>),
    /// Packed C `struct` (`__attribute__((packed))`): alignment 1, zero inter-field or tail padding.
    PackedStruct(Vec<CType>),
    /// C `union` with all fields overlaid at byte offset 0.
    Union(Vec<CType>),
}

/// Byte size and alignment of a `CType`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CLayout {
    pub size: u32,
    pub align: u32,
}

/// Computed C `struct` layout with exact size, alignment, and per-field byte offsets.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CStructLayout {
    pub size: u32,
    pub align: u32,
    pub field_offsets: Vec<u32>,
}

/// How a C parameter or return value is lowered across a Bedrock FFI call boundary.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CAbiPassMode {
    /// Zero-sized aggregate omitted from ABI arguments/returns.
    Ignore,
    /// Passed or returned directly in registers as one or more Bedrock scalar IR values.
    Direct(Vec<Type>),
    /// Passed or returned indirectly through a `ptr` annotated with `byval` or `sret`.
    Indirect(ParamAttr),
    /// Passed by caller-allocated copy as a plain `ptr` (no `byval` attribute), used for
    /// AAPCS64 `>16B` non-HFA composite parameters (AAPCS64 Rule B.4).
    IndirectCopy { size: u32, align: u32 },
    /// Spilled to the stack via `byval` after exhausting remaining AAPCS64 register slots
    /// (AAPCS64 §6.8.2 C.2/C.12/C.13). `pad_regs` are dummy register parameters prepended before
    /// the `byval` pointer so LLVM places subsequent scalar parameters on the stack rather than
    /// into leftover `x7`/`d6..d7` registers.
    IndirectPadded {
        attr: ParamAttr,
        pad_regs: Vec<Type>,
    },
}

/// Flattened Bedrock IR function signature lowered from a C function signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweredCSig {
    pub params: Vec<Type>,
    pub param_attrs: Vec<Option<ParamAttr>>,
    pub rets: Vec<Type>,
    pub ret_mode: CAbiPassMode,
    pub param_modes: Vec<CAbiPassMode>,
}

fn checked_align_up(offset: u32, align: u32) -> Option<u32> {
    debug_assert!(align.is_power_of_two());
    let off = offset as u64;
    let al = align as u64;
    let aligned = off.checked_add(al - 1)? & !(al - 1);
    u32::try_from(aligned).ok()
}

impl CType {
    /// Checked version of [`CType::layout`] returning `None` on `u32` size overflow.
    pub fn checked_layout(&self, abi: CAbi) -> Option<CLayout> {
        match self {
            CType::Bool | CType::I8 | CType::U8 => Some(CLayout { size: 1, align: 1 }),
            CType::I16 | CType::U16 => Some(CLayout { size: 2, align: 2 }),
            CType::I32 | CType::U32 | CType::F32 => Some(CLayout { size: 4, align: 4 }),
            CType::I64 | CType::U64 | CType::F64 | CType::Ptr => {
                Some(CLayout { size: 8, align: 8 })
            }
            CType::I128 | CType::U128 => Some(CLayout {
                size: 16,
                align: 16,
            }),
            CType::Array(elem, len) => {
                let el = elem.checked_layout(abi)?;
                Some(CLayout {
                    size: el.size.checked_mul(*len)?,
                    align: el.align,
                })
            }
            CType::Struct(fields) => {
                let sl = CStructLayout::checked_compute(fields, abi)?;
                Some(CLayout {
                    size: sl.size,
                    align: sl.align,
                })
            }
            CType::PackedStruct(fields) => {
                let mut offset = 0u32;
                for f in fields {
                    let fl = f.checked_layout(abi)?;
                    offset = offset.checked_add(fl.size)?;
                }
                Some(CLayout {
                    size: offset,
                    align: 1,
                })
            }
            CType::Union(fields) => {
                let mut max_size = 0u32;
                let mut max_align = 1u32;
                for f in fields {
                    let fl = f.checked_layout(abi)?;
                    max_size = max_size.max(fl.size);
                    max_align = max_align.max(fl.align);
                }
                let size = checked_align_up(max_size, max_align)?;
                Some(CLayout {
                    size,
                    align: max_align,
                })
            }
        }
    }

    /// Computes the `(size, align)` of this C type under `abi`.
    pub fn layout(&self, abi: CAbi) -> CLayout {
        self.checked_layout(abi)
            .expect("CType::layout overflowed u32")
    }

    fn as_scalar_ir(&self) -> Option<Type> {
        match self {
            CType::Bool => Some(Type::Bool),
            CType::I8 => Some(Type::I8),
            CType::U8 => Some(Type::U8),
            CType::I16 => Some(Type::I16),
            CType::U16 => Some(Type::U16),
            CType::I32 => Some(Type::I32),
            CType::U32 => Some(Type::U32),
            CType::I64 => Some(Type::I64),
            CType::U64 => Some(Type::U64),
            CType::I128 => Some(Type::I128),
            CType::U128 => Some(Type::U128),
            CType::F32 => Some(Type::F32),
            CType::F64 => Some(Type::F64),
            CType::Ptr => Some(Type::Ptr),
            CType::Array(_, _) | CType::Struct(_) | CType::PackedStruct(_) | CType::Union(_) => {
                None
            }
        }
    }
}

impl CStructLayout {
    /// Checked version of [`CStructLayout::compute`] returning `None` on `u32` size overflow.
    pub fn checked_compute(fields: &[CType], abi: CAbi) -> Option<Self> {
        let mut offset = 0u32;
        let mut max_align = 1u32;
        let mut field_offsets = Vec::with_capacity(fields.len());

        for f in fields {
            let fl = f.checked_layout(abi)?;
            max_align = max_align.max(fl.align);
            offset = checked_align_up(offset, fl.align)?;
            field_offsets.push(offset);
            offset = offset.checked_add(fl.size)?;
        }

        let size = checked_align_up(offset, max_align)?;
        Some(Self {
            size,
            align: max_align,
            field_offsets,
        })
    }

    /// Computes C-ABI struct field offsets, total size (with tail padding), and alignment.
    pub fn compute(fields: &[CType], abi: CAbi) -> Self {
        Self::checked_compute(fields, abi).expect("CStructLayout::compute overflowed u32")
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SysVClass {
    NoClass,
    Sse,
    Integer,
}

impl SysVClass {
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (SysVClass::NoClass, x) | (x, SysVClass::NoClass) => x,
            (SysVClass::Integer, _) | (_, SysVClass::Integer) => SysVClass::Integer,
            (SysVClass::Sse, SysVClass::Sse) => SysVClass::Sse,
        }
    }
}

fn collect_sysv_leaves(ty: &CType, base_off: u32, abi: CAbi, out: &mut Vec<(u32, u32, SysVClass)>) {
    match ty {
        CType::F32 => out.push((base_off, 4, SysVClass::Sse)),
        CType::F64 => out.push((base_off, 8, SysVClass::Sse)),
        CType::Bool | CType::I8 | CType::U8 => out.push((base_off, 1, SysVClass::Integer)),
        CType::I16 | CType::U16 => out.push((base_off, 2, SysVClass::Integer)),
        CType::I32 | CType::U32 => out.push((base_off, 4, SysVClass::Integer)),
        CType::I64 | CType::U64 | CType::Ptr => out.push((base_off, 8, SysVClass::Integer)),
        CType::I128 | CType::U128 => {
            out.push((base_off, 8, SysVClass::Integer));
            out.push((base_off.saturating_add(8), 8, SysVClass::Integer));
        }
        CType::Array(elem, len) => {
            let stride = elem.layout(abi).size;
            if stride == 0 || *len == 0 {
                return;
            }
            for i in 0..*len {
                collect_sysv_leaves(
                    elem,
                    base_off.saturating_add(i.saturating_mul(stride)),
                    abi,
                    out,
                );
            }
        }
        CType::Struct(fields) => {
            let sl = CStructLayout::compute(fields, abi);
            for (f, &foff) in fields.iter().zip(sl.field_offsets.iter()) {
                collect_sysv_leaves(f, base_off.saturating_add(foff), abi, out);
            }
        }
        CType::PackedStruct(fields) => {
            let mut off = base_off;
            for f in fields {
                collect_sysv_leaves(f, off, abi, out);
                off = off.saturating_add(f.layout(abi).size);
            }
        }
        CType::Union(fields) => {
            for f in fields {
                collect_sysv_leaves(f, base_off, abi, out);
            }
        }
    }
}

fn has_unaligned_field(ty: &CType, base_off: u32, abi: CAbi) -> bool {
    match ty {
        CType::Bool | CType::I8 | CType::U8 => false,
        CType::I16 | CType::U16 => !base_off.is_multiple_of(2),
        CType::I32 | CType::U32 | CType::F32 => !base_off.is_multiple_of(4),
        CType::I64 | CType::U64 | CType::F64 | CType::Ptr => !base_off.is_multiple_of(8),
        CType::I128 | CType::U128 => !base_off.is_multiple_of(16),
        CType::Array(elem, len) => {
            if *len == 0 {
                return false;
            }
            let stride = elem.layout(abi).size;
            if stride == 0 {
                return has_unaligned_field(elem, base_off, abi);
            }
            // Alignment of `base_off + i * stride` modulo any power-of-2 alignment is fully
            // determined by `i = 0` and (when `len > 1`) `i = 1`.
            has_unaligned_field(elem, base_off, abi)
                || (*len > 1 && has_unaligned_field(elem, base_off.saturating_add(stride), abi))
        }
        CType::Struct(fields) => {
            let sl = CStructLayout::compute(fields, abi);
            fields
                .iter()
                .zip(sl.field_offsets.iter())
                .any(|(f, &foff)| has_unaligned_field(f, base_off.saturating_add(foff), abi))
        }
        CType::PackedStruct(fields) => {
            let mut off = base_off;
            for f in fields {
                if has_unaligned_field(f, off, abi) {
                    return true;
                }
                off = off.saturating_add(f.layout(abi).size);
            }
            false
        }
        CType::Union(fields) => fields.iter().any(|f| has_unaligned_field(f, base_off, abi)),
    }
}

fn classify_sysv64_aggregate(ty: &CType, is_return: bool) -> CAbiPassMode {
    let layout = ty.layout(CAbi::SysV64);
    if layout.size == 0 {
        return CAbiPassMode::Ignore;
    }
    // SysV64 §3.2.3: aggregates > 16B or containing unaligned fields (e.g. packed structs)
    // are always classified as MEMORY (`byval` / `sret`).
    if layout.size > 16 || has_unaligned_field(ty, 0, CAbi::SysV64) {
        let attr = if is_return {
            ParamAttr::SRet {
                size: layout.size,
                align: layout.align,
            }
        } else {
            ParamAttr::ByVal {
                size: layout.size,
                align: layout.align,
            }
        };
        return CAbiPassMode::Indirect(attr);
    }

    let n_eb = layout.size.div_ceil(8) as usize;
    let mut classes = [SysVClass::NoClass; 2];
    let mut eb_used = [0u32; 2];
    let mut leaves = Vec::new();
    collect_sysv_leaves(ty, 0, CAbi::SysV64, &mut leaves);

    for &(off, sz, cls) in &leaves {
        if sz == 0 {
            continue;
        }
        let first_eb = (off / 8) as usize;
        let last_eb = ((off + sz - 1) / 8) as usize;
        for (eb_idx, slot) in classes
            .iter_mut()
            .enumerate()
            .take(last_eb.min(1) + 1)
            .skip(first_eb)
        {
            *slot = slot.merge(cls);
            let eb_start = (eb_idx as u32) * 8;
            let leaf_end_in_eb = (off + sz).saturating_sub(eb_start).min(8);
            eb_used[eb_idx] = eb_used[eb_idx].max(leaf_end_in_eb);
        }
    }

    let mut regs = Vec::with_capacity(n_eb);
    for (eb, &cls) in classes.iter().enumerate().take(n_eb) {
        let eb_start = (eb as u32) * 8;
        let rem = layout.size.saturating_sub(eb_start).min(8);
        let used = eb_used[eb];
        match cls {
            SysVClass::NoClass => {}
            SysVClass::Integer => {
                let reg_ty = match rem {
                    1 => Type::U8,
                    2 => Type::U16,
                    3 | 4 => Type::U32,
                    _ => Type::U64,
                };
                regs.push(reg_ty);
            }
            SysVClass::Sse => {
                // Single 4-byte float in this eightbyte maps to `f32` (ignoring struct tail padding);
                // an 8-byte `f64` or packed `{ f32, f32 }` uses the low 64 bits of an XMM register (`f64`).
                let reg_ty = if used <= 4 { Type::F32 } else { Type::F64 };
                regs.push(reg_ty);
            }
        }
    }

    if regs.is_empty() {
        CAbiPassMode::Ignore
    } else {
        CAbiPassMode::Direct(regs)
    }
}

fn collect_hfa_elems(ty: &CType, out: &mut Vec<Type>) -> bool {
    match ty {
        CType::F32 => {
            out.push(Type::F32);
            true
        }
        CType::F64 => {
            out.push(Type::F64);
            true
        }
        CType::Array(elem, len) => {
            if *len == 0 {
                return true;
            }
            if elem.layout(CAbi::Aapcs64).size == 0 {
                return false;
            }
            for _ in 0..*len {
                if !collect_hfa_elems(elem, out) || out.len() > 4 {
                    return false;
                }
            }
            true
        }
        CType::Struct(fields) => {
            for f in fields {
                if !collect_hfa_elems(f, out) || out.len() > 4 {
                    return false;
                }
            }
            true
        }
        CType::PackedStruct(fields) => {
            // Packed structs with unaligned float fields are not HFAs under AAPCS64.
            if has_unaligned_field(ty, 0, CAbi::Aapcs64) {
                return false;
            }
            for f in fields {
                if !collect_hfa_elems(f, out) || out.len() > 4 {
                    return false;
                }
            }
            true
        }
        CType::Union(fields) => {
            if fields.is_empty() {
                return false;
            }
            let mut base_ty: Option<Type> = None;
            let mut max_count = 0usize;
            for f in fields {
                let mut sub = Vec::new();
                if !collect_hfa_elems(f, &mut sub) || sub.is_empty() || sub.len() > 4 {
                    return false;
                }
                let first = sub[0];
                if !sub.iter().all(|&t| t == first) {
                    return false;
                }
                if let Some(bt) = base_ty {
                    if bt != first {
                        return false;
                    }
                } else {
                    base_ty = Some(first);
                }
                max_count = max_count.max(sub.len());
            }
            let bt = base_ty.unwrap();
            for _ in 0..max_count {
                out.push(bt);
                if out.len() > 4 {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

fn classify_aapcs64_aggregate(ty: &CType, is_return: bool) -> CAbiPassMode {
    let layout = ty.layout(CAbi::Aapcs64);
    if layout.size == 0 {
        return CAbiPassMode::Ignore;
    }

    // Check Homogeneous Floating-point Aggregate (HFA): 1..=4 identical float elements, no padding.
    let mut hfa = Vec::new();
    if collect_hfa_elems(ty, &mut hfa) && !hfa.is_empty() && hfa.len() <= 4 {
        let first = hfa[0];
        let elem_sz = first.byte_size().unwrap();
        if hfa.iter().all(|&t| t == first) && layout.size == (hfa.len() as u32) * elem_sz {
            return CAbiPassMode::Direct(hfa);
        }
    }

    if layout.size > 16 {
        if is_return {
            return CAbiPassMode::Indirect(ParamAttr::SRet {
                size: layout.size,
                align: layout.align,
            });
        }
        // AAPCS64 Rule B.4: >16B non-HFA composite parameters are copied by the caller
        // and passed via a plain pointer in GP registers x0..x7 (NOT LLVM `byval`).
        return CAbiPassMode::IndirectCopy {
            size: layout.size,
            align: layout.align,
        };
    }

    // Non-HFA composite <= 16 bytes is passed/returned in 1 or 2 general-purpose registers.
    if layout.size <= 8 {
        let reg_ty = match layout.size {
            1 => Type::U8,
            2 => Type::U16,
            3 | 4 => Type::U32,
            _ => Type::U64,
        };
        CAbiPassMode::Direct(vec![reg_ty])
    } else {
        CAbiPassMode::Direct(vec![Type::U64, Type::U64])
    }
}

/// Classifies how a C parameter of type `ty` is passed across a C-ABI call boundary.
pub fn classify_param(ty: &CType, abi: CAbi) -> CAbiPassMode {
    if let Some(scalar) = ty.as_scalar_ir() {
        return CAbiPassMode::Direct(vec![scalar]);
    }
    match abi {
        CAbi::SysV64 => classify_sysv64_aggregate(ty, false),
        CAbi::Aapcs64 | CAbi::Aapcs64Darwin => classify_aapcs64_aggregate(ty, false),
    }
}

/// Classifies how a C return value of type `ty` is returned across a C-ABI call boundary.
pub fn classify_return(ty: &CType, abi: CAbi) -> CAbiPassMode {
    if let Some(scalar) = ty.as_scalar_ir() {
        return CAbiPassMode::Direct(vec![scalar]);
    }
    match abi {
        CAbi::SysV64 => classify_sysv64_aggregate(ty, true),
        CAbi::Aapcs64 | CAbi::Aapcs64Darwin => classify_aapcs64_aggregate(ty, true),
    }
}

fn lower_param_with_regs(
    p: &CType,
    abi: CAbi,
    gp_rem: &mut usize,
    fp_rem: &mut usize,
    is_variadic: bool,
) -> CAbiPassMode {
    // On Apple Darwin ARM64 (macOS aarch64), ALL variadic arguments are passed on the stack
    // at 8-byte slots (no GP/FP register allocation, no `byval`, no `IndirectPadded`).
    if is_variadic && abi == CAbi::Aapcs64Darwin {
        if let Some(scalar) = p.as_scalar_ir() {
            let promoted = match p {
                CType::F32 => Type::F64,
                CType::I8 | CType::I16 | CType::U8 | CType::U16 | CType::Bool => Type::I32,
                _ => scalar,
            };
            return CAbiPassMode::Direct(vec![promoted]);
        }
        return match classify_aapcs64_aggregate(p, false) {
            CAbiPassMode::Ignore => CAbiPassMode::Ignore,
            CAbiPassMode::IndirectCopy { size, align } => {
                CAbiPassMode::IndirectCopy { size, align }
            }
            CAbiPassMode::Direct(_)
            | CAbiPassMode::Indirect(_)
            | CAbiPassMode::IndirectPadded { .. } => {
                let layout = p.layout(abi);
                let words = (layout.size as usize).div_ceil(8).max(1);
                CAbiPassMode::Direct(vec![Type::U64; words])
            }
        };
    }

    if let Some(scalar) = p.as_scalar_ir() {
        let effective = if is_variadic {
            match p {
                CType::F32 => Type::F64,
                CType::I8 | CType::I16 | CType::U8 | CType::U16 | CType::Bool => Type::I32,
                _ => scalar,
            }
        } else {
            scalar
        };
        if effective.is_float() {
            *fp_rem = fp_rem.saturating_sub(1);
        } else if matches!(effective, Type::I128 | Type::U128) {
            if abi.is_aapcs64() {
                if *gp_rem % 2 == 1 {
                    *gp_rem -= 1;
                }
                *gp_rem = gp_rem.saturating_sub(2);
            } else if *gp_rem >= 2 {
                // SysV64 §3.2.3: an `i128` requires 2 GP registers atomically; if only 1 remains,
                // it spills to memory without consuming the remaining GP register.
                *gp_rem -= 2;
            }
        } else {
            *gp_rem = gp_rem.saturating_sub(1);
        }
        return CAbiPassMode::Direct(vec![effective]);
    }

    let mut mode = classify_param(p, abi);
    if let CAbiPassMode::Direct(ref tys) = mode {
        let need_fp = tys.iter().filter(|t| t.is_float()).count();
        let need_gp = tys.len() - need_fp;
        if need_gp <= *gp_rem && need_fp <= *fp_rem {
            *gp_rem -= need_gp;
            *fp_rem -= need_fp;
        } else {
            // Insufficient registers: spill the entire aggregate atomically to the stack
            // rather than splitting across registers and stack (SysV64 §3.2.3 / AAPCS64 C.2/C.12-C.13).
            let layout = p.layout(abi);
            let byval = ParamAttr::ByVal {
                size: layout.size.max(1),
                align: layout.align.max(1),
            };
            if abi.is_aapcs64() {
                // AAPCS64 §6.8.2 C.2/C.12-C.13: spilling an aggregate exhausts the remaining
                // GP or FP register pool (NGRN/NSRN = 8) so subsequent scalar parameters also
                // go on the stack. Emit dummy pad register params before `byval` so LLVM's
                // AArch64 lowering consumes those registers identically to C.
                let mut pad_regs = Vec::new();
                if need_gp > 0 && *gp_rem > 0 {
                    pad_regs.extend(std::iter::repeat_n(Type::U64, *gp_rem));
                    *gp_rem = 0;
                }
                if need_fp > 0 && *fp_rem > 0 {
                    pad_regs.extend(std::iter::repeat_n(Type::F64, *fp_rem));
                    *fp_rem = 0;
                }
                if pad_regs.is_empty() {
                    mode = CAbiPassMode::Indirect(byval);
                } else {
                    mode = CAbiPassMode::IndirectPadded {
                        attr: byval,
                        pad_regs,
                    };
                }
            } else {
                mode = CAbiPassMode::Indirect(byval);
            }
        }
    } else if matches!(mode, CAbiPassMode::IndirectCopy { .. }) {
        *gp_rem = gp_rem.saturating_sub(1);
    }
    mode
}

fn lower_c_signature_with_regs(
    params: &[CType],
    ret: Option<&CType>,
    abi: CAbi,
) -> (LoweredCSig, usize, usize) {
    let ret_mode = match ret {
        None => CAbiPassMode::Ignore,
        Some(r) => classify_return(r, abi),
    };

    let mut ir_params = Vec::new();
    let mut ir_param_attrs = Vec::new();
    let mut ir_rets = Vec::new();

    let (mut gp_rem, mut fp_rem) = match abi {
        CAbi::SysV64 => (6usize, 8usize),
        CAbi::Aapcs64 | CAbi::Aapcs64Darwin => (8usize, 8usize),
    };

    match &ret_mode {
        CAbiPassMode::Ignore
        | CAbiPassMode::IndirectCopy { .. }
        | CAbiPassMode::IndirectPadded { .. } => {}
        CAbiPassMode::Direct(tys) => ir_rets.extend_from_slice(tys),
        CAbiPassMode::Indirect(attr) => {
            ir_params.push(Type::Ptr);
            ir_param_attrs.push(Some(*attr));
            // On SysV64, the hidden `sret` pointer occupies `%rdi` (1 GP arg register).
            // On AAPCS64, `sret` uses dedicated register `x8` and does not consume `x0..x7`.
            if abi == CAbi::SysV64 {
                gp_rem = gp_rem.saturating_sub(1);
            }
        }
    }

    let mut param_modes = Vec::with_capacity(params.len());
    for p in params {
        let mode = lower_param_with_regs(p, abi, &mut gp_rem, &mut fp_rem, false);
        match &mode {
            CAbiPassMode::Ignore => {}
            CAbiPassMode::Direct(tys) => {
                for &t in tys {
                    ir_params.push(t);
                    ir_param_attrs.push(None);
                }
            }
            CAbiPassMode::Indirect(attr) => {
                ir_params.push(Type::Ptr);
                ir_param_attrs.push(Some(*attr));
            }
            CAbiPassMode::IndirectPadded { attr, pad_regs } => {
                for &pt in pad_regs {
                    ir_params.push(pt);
                    ir_param_attrs.push(None);
                }
                ir_params.push(Type::Ptr);
                ir_param_attrs.push(Some(*attr));
            }
            CAbiPassMode::IndirectCopy { .. } => {
                ir_params.push(Type::Ptr);
                ir_param_attrs.push(None);
            }
        }
        param_modes.push(mode);
    }

    if !ir_param_attrs.iter().any(Option::is_some) {
        ir_param_attrs.clear();
    }

    (
        LoweredCSig {
            params: ir_params,
            param_attrs: ir_param_attrs,
            rets: ir_rets,
            ret_mode,
            param_modes,
        },
        gp_rem,
        fp_rem,
    )
}

/// Lowers a complete C function signature (`params`, optional `ret`) into flattened Bedrock IR
/// `(params, param_attrs, rets)` ready for `ModuleBuilder::declare_extern_full` or `Function`.
///
/// If the return type lowers to `Indirect(ParamAttr::SRet { .. })`, the hidden `sret` pointer is
/// automatically prepended as parameter #0 and `rets` becomes empty (`void`).
pub fn lower_c_signature(params: &[CType], ret: Option<&CType>, abi: CAbi) -> LoweredCSig {
    lower_c_signature_with_regs(params, ret, abi).0
}

/// Argument value supplied by a frontend when lowering a C-ABI call via [`emit_c_call`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CArgValue {
    /// A Bedrock scalar SSA value (`i8`..`u64`, `bool`, `f32`, `f64`, `ptr`).
    Scalar(ValueId),
    /// A `ptr` to an in-memory C aggregate (`struct` or fixed `array`) laid out with C alignment.
    AggregatePtr(ValueId),
}

/// Declared external C function handle bundling its [`ExternId`], C types, ABI, and pre-lowered
/// [`LoweredCSig`] so call sites do not have to repeat signature types or ABI arguments.
///
/// # Example: Variadic C Call (`printf`)
///
/// ```
/// use bedrock_sdk::ir::{ModuleBuilder, Type};
/// use bedrock_sdk::{
///     compile_and_run_captured, BuildConfig, CAbi, CArgValue, CExternFn, CType,
/// };
///
/// let mut mb = ModuleBuilder::new();
/// let printf = CExternFn::declare_variadic(
///     &mut mb,
///     "printf",
///     "printf",
///     &[CType::Ptr],
///     Some(&CType::I32),
///     CAbi::host(),
/// );
///
/// {
///     let mut b = mb.begin_ir_builder("main", Type::I32);
///     b.create_and_switch("entry");
///     let fmt = b.intern_cstr("fmt", "%d");
///     let fmt_ptr = b.data_addr(fmt);
///     let val = b.iconst(Type::I32, 42);
///     printf.emit_call_variadic(
///         &mut b,
///         &[CArgValue::Scalar(fmt_ptr)],
///         &[(CType::I32, CArgValue::Scalar(val))],
///         None,
///     );
///     let zero = b.iconst(Type::I32, 0);
///     b.ret(zero);
///     b.finish().unwrap();
/// }
///
/// let module = mb.finish();
/// let out = compile_and_run_captured(&module, &BuildConfig::default(), &[]).unwrap();
/// assert!(out.status.success());
/// assert_eq!(String::from_utf8_lossy(&out.stdout), "42");
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CExternFn {
    pub id: ExternId,
    pub params: Vec<CType>,
    pub ret: Option<CType>,
    pub variadic: bool,
    pub abi: CAbi,
    pub sig: LoweredCSig,
}

impl CExternFn {
    /// Declares a non-variadic external C function and returns a reusable [`CExternFn`] handle.
    pub fn declare(
        mb: &mut ModuleBuilder,
        name: impl Into<String>,
        symbol: impl Into<String>,
        params: &[CType],
        ret: Option<&CType>,
        abi: CAbi,
    ) -> Self {
        let (id, sig) = declare_c_extern(mb, name, symbol, params, ret, abi);
        Self {
            id,
            params: params.to_vec(),
            ret: ret.cloned(),
            variadic: false,
            abi,
            sig,
        }
    }

    /// Declares a variadic external C function and returns a reusable [`CExternFn`] handle.
    pub fn declare_variadic(
        mb: &mut ModuleBuilder,
        name: impl Into<String>,
        symbol: impl Into<String>,
        fixed_params: &[CType],
        ret: Option<&CType>,
        abi: CAbi,
    ) -> Self {
        let (id, sig) = declare_c_variadic_extern(mb, name, symbol, fixed_params, ret, abi);
        Self {
            id,
            params: fixed_params.to_vec(),
            ret: ret.cloned(),
            variadic: true,
            abi,
            sig,
        }
    }

    /// Emits a call to this non-variadic C function using its stored signature and ABI.
    pub fn emit_call(
        &self,
        b: &mut IrBuilder<'_>,
        args: &[CArgValue],
        ret_dst: Option<ValueId>,
    ) -> Option<ValueId> {
        debug_assert!(
            !self.variadic,
            "CExternFn::emit_call called on a variadic extern; use emit_call_variadic"
        );
        emit_c_call_with_sig(
            b,
            self.id,
            &self.params,
            self.ret.as_ref(),
            &self.sig,
            args,
            &[],
            ret_dst,
            self.abi,
        )
    }

    /// Emits a call to this variadic C function, automatically promoting every variadic argument.
    pub fn emit_call_variadic(
        &self,
        b: &mut IrBuilder<'_>,
        fixed_args: &[CArgValue],
        var_args: &[(CType, CArgValue)],
        ret_dst: Option<ValueId>,
    ) -> Option<ValueId> {
        debug_assert!(
            self.variadic,
            "CExternFn::emit_call_variadic called on a non-variadic extern; use emit_call"
        );
        emit_c_call_with_sig(
            b,
            self.id,
            &self.params,
            self.ret.as_ref(),
            &self.sig,
            fixed_args,
            var_args,
            ret_dst,
            self.abi,
        )
    }
}

impl From<&CExternFn> for ExternId {
    fn from(ext: &CExternFn) -> Self {
        ext.id
    }
}

impl From<&CExternFn> for Callee {
    fn from(ext: &CExternFn) -> Self {
        Callee::Extern(ext.id)
    }
}

/// Declares an `extern fn` in `mb` whose signature is lowered from C types via [`lower_c_signature`].
pub fn declare_c_extern(
    mb: &mut ModuleBuilder,
    name: impl Into<String>,
    symbol: impl Into<String>,
    params: &[CType],
    ret: Option<&CType>,
    abi: CAbi,
) -> (ExternId, LoweredCSig) {
    let sig = lower_c_signature(params, ret, abi);
    let id = mb.declare_extern_full(
        name,
        symbol,
        sig.params.clone(),
        sig.param_attrs.clone(),
        false,
        sig.rets.clone(),
    );
    (id, sig)
}

/// Declares a variadic `extern fn` in `mb` whose fixed parameters and return type are lowered
/// from C types via [`lower_c_signature`].
pub fn declare_c_variadic_extern(
    mb: &mut ModuleBuilder,
    name: impl Into<String>,
    symbol: impl Into<String>,
    fixed_params: &[CType],
    ret: Option<&CType>,
    abi: CAbi,
) -> (ExternId, LoweredCSig) {
    let sig = lower_c_signature(fixed_params, ret, abi);
    let id = mb.declare_extern_full(
        name,
        symbol,
        sig.params.clone(),
        sig.param_attrs.clone(),
        true,
        sig.rets.clone(),
    );
    (id, sig)
}

/// Declares a Bedrock `fn` matching the C ABI for `(params, ret)` under `abi`, ready to be
/// invoked directly from C code (or via C function pointers).
///
/// Use [`unpack_c_params`] at the start of the function body and [`emit_c_ret`] at return sites.
pub fn define_c_fn(
    mb: &mut ModuleBuilder,
    name: impl Into<String>,
    linkage: FnLinkage,
    params: &[CType],
    ret: Option<&CType>,
    abi: CAbi,
) -> (FuncId, LoweredCSig, Vec<ValueId>) {
    let sig = lower_c_signature(params, ret, abi);
    let (fid, fb) = mb.begin_function_multi(name, sig.rets.clone());
    fb.set_linkage(mb, linkage);
    let mut raw_params = Vec::with_capacity(sig.params.len());
    for (i, &pty) in sig.params.iter().enumerate() {
        let attr = sig.param_attrs.get(i).copied().flatten();
        let pid = if let Some(a) = attr {
            fb.add_param_with_attr(mb, format!("c_p{i}"), pty, Some(a))
        } else {
            fb.add_param(mb, format!("c_p{i}"), pty)
        };
        raw_params.push(pid);
    }
    (fid, sig, raw_params)
}

/// Callee-side helper: unpacks raw C-ABI Bedrock parameters produced by [`define_c_fn`] into
/// `(sret_ptr, unpacked_params)`.
///
/// - Scalar parameters are returned directly as `Some(val)`.
/// - Aggregate parameters (`Direct`, `Indirect`, `IndirectCopy`, `IndirectPadded`) are returned
///   as `Some(agg_ptr)` pointing to in-memory C-laid-out bytes (staging register-packed `Direct`
///   aggregates into a local `stack_alloc` slot).
/// - Zero-sized `Ignore` parameters return `None`.
pub fn unpack_c_params(
    b: &mut IrBuilder<'_>,
    params: &[CType],
    sig: &LoweredCSig,
    raw_params: &[ValueId],
    abi: CAbi,
) -> (Option<ValueId>, Vec<Option<ValueId>>) {
    assert_eq!(
        params.len(),
        sig.param_modes.len(),
        "unpack_c_params: params len ({}) != sig.param_modes len ({})",
        params.len(),
        sig.param_modes.len()
    );
    assert_eq!(
        raw_params.len(),
        sig.params.len(),
        "unpack_c_params: raw_params len ({}) != sig.params len ({})",
        raw_params.len(),
        sig.params.len()
    );

    let mut idx = 0usize;
    let sret_ptr = match sig.ret_mode {
        CAbiPassMode::Indirect(ParamAttr::SRet { .. }) => {
            let p = raw_params[idx];
            idx += 1;
            Some(p)
        }
        _ => None,
    };

    let mut out = Vec::with_capacity(params.len());
    for (c_ty, mode) in params.iter().zip(sig.param_modes.iter()) {
        match mode {
            CAbiPassMode::Ignore => out.push(None),
            CAbiPassMode::Indirect(_) | CAbiPassMode::IndirectCopy { .. } => {
                out.push(Some(raw_params[idx]));
                idx += 1;
            }
            CAbiPassMode::IndirectPadded { pad_regs, .. } => {
                idx += pad_regs.len();
                out.push(Some(raw_params[idx]));
                idx += 1;
            }
            CAbiPassMode::Direct(reg_tys) => {
                let slice = &raw_params[idx..idx + reg_tys.len()];
                idx += reg_tys.len();
                if c_ty.as_scalar_ir().is_some() {
                    out.push(Some(slice[0]));
                } else {
                    let agg_ptr = unpack_c_ret(b, c_ty, slice, mode, None, abi);
                    out.push(agg_ptr);
                }
            }
        }
    }
    assert_eq!(
        idx,
        raw_params.len(),
        "unpack_c_params: unconsumed raw params"
    );
    (sret_ptr, out)
}

/// Callee-side helper: lowers a return value from a C-ABI function defined via [`define_c_fn`]
/// and emits the `ret` terminator.
pub fn emit_c_ret(
    b: &mut IrBuilder<'_>,
    ret_ty: Option<&CType>,
    ret_val: Option<CArgValue>,
    sret_ptr: Option<ValueId>,
    sig: &LoweredCSig,
    abi: CAbi,
) {
    match (&sig.ret_mode, ret_ty) {
        (CAbiPassMode::Ignore, _) | (_, None) => b.ret_void(),
        (CAbiPassMode::Indirect(ParamAttr::SRet { size, .. }), Some(_)) => {
            let dst = sret_ptr.expect("emit_c_ret: sret_ptr required for SRet return");
            let src = match ret_val.expect("emit_c_ret: ret_val required for SRet return") {
                CArgValue::AggregatePtr(p) | CArgValue::Scalar(p) => p,
            };
            if *size > 0 {
                let len = b.iconst(Type::U64, *size as i64);
                b.memcpy(dst, src, len);
            }
            b.ret_void();
        }
        (mode @ CAbiPassMode::Direct(_), Some(c_ty)) => {
            let rv = ret_val.expect("emit_c_ret: ret_val required for Direct return");
            let vals = pack_c_arg(b, c_ty, rv, mode, abi);
            b.ret_multi(vals);
        }
        _ => unreachable!("invalid CAbiPassMode for return"),
    }
}

/// Applies C standard default argument promotions (`f32 -> f64`, `bool`/`i8`/`u8`/`i16`/`u16` ->
/// `i32`) to a variadic C argument and packs it for a variadic `call`.
pub fn promote_c_variadic_arg(
    b: &mut IrBuilder<'_>,
    c_ty: &CType,
    arg: CArgValue,
    abi: CAbi,
) -> Vec<ValueId> {
    if let (Some(_), CArgValue::Scalar(v)) = (c_ty.as_scalar_ir(), arg) {
        let promoted = match c_ty {
            CType::F32 => b.fpext(Type::F64, v),
            CType::I8 | CType::I16 => b.sext(Type::I32, v),
            CType::U8 | CType::U16 | CType::Bool => b.zext(Type::I32, v),
            _ => v,
        };
        return vec![promoted];
    }
    let mode = classify_param(c_ty, abi);
    pack_c_arg(b, c_ty, arg, &mode, abi)
}

fn direct_reg_offsets(reg_tys: &[Type], abi: CAbi) -> Vec<(u32, Type)> {
    // On AAPCS64, Homogeneous Floating-point Aggregates (HFAs) pack tightly at element stride.
    if abi.is_aapcs64() && !reg_tys.is_empty() && reg_tys.iter().all(|t| t.is_float()) {
        let stride = reg_tys[0].byte_size().unwrap_or(8);
        return reg_tys
            .iter()
            .enumerate()
            .map(|(i, &ty)| ((i as u32) * stride, ty))
            .collect();
    }
    // SysV64 eightbytes and AAPCS64 GPR chunks always sit at 8-byte boundaries.
    reg_tys
        .iter()
        .enumerate()
        .map(|(i, &ty)| ((i as u32) * 8, ty))
        .collect()
}

/// Packs a single C argument (`Scalar` or `AggregatePtr`) into the lowered Bedrock IR call
/// argument value(s) required by `mode`.
///
/// For `Direct` aggregates whose register width exceeds `c_ty.layout(abi).size` (e.g., 3-, 5-,
/// 6-, 7-byte structs or 12-byte non-HFA structs on AAPCS64), this copies through a
/// zero-initialized staging slot so no out-of-bounds read ever occurs.
pub fn pack_c_arg(
    b: &mut IrBuilder<'_>,
    c_ty: &CType,
    arg: CArgValue,
    mode: &CAbiPassMode,
    abi: CAbi,
) -> Vec<ValueId> {
    match mode {
        CAbiPassMode::Ignore => Vec::new(),
        CAbiPassMode::Indirect(_) => {
            let ptr = match arg {
                CArgValue::AggregatePtr(p) | CArgValue::Scalar(p) => p,
            };
            vec![ptr]
        }
        CAbiPassMode::IndirectPadded { pad_regs, .. } => {
            let ptr = match arg {
                CArgValue::AggregatePtr(p) | CArgValue::Scalar(p) => p,
            };
            let mut out = Vec::with_capacity(pad_regs.len() + 1);
            for &pt in pad_regs {
                let dummy = if pt.is_float() {
                    b.fconst(pt, 0.0)
                } else {
                    b.iconst(pt, 0)
                };
                out.push(dummy);
            }
            out.push(ptr);
            out
        }
        CAbiPassMode::IndirectCopy { size, align } => {
            let src_ptr = match arg {
                CArgValue::AggregatePtr(p) | CArgValue::Scalar(p) => p,
            };
            let copy = b.stack_alloc((*size).max(1), (*align).max(1));
            if *size > 0 {
                let copy_len = b.iconst(Type::U64, *size as i64);
                b.memcpy(copy, src_ptr, copy_len);
            }
            vec![copy]
        }
        CAbiPassMode::Direct(reg_tys) => {
            if c_ty.as_scalar_ir().is_some() {
                if let CArgValue::Scalar(v) = arg {
                    return vec![v];
                }
            }
            let src_ptr = match arg {
                CArgValue::AggregatePtr(p) | CArgValue::Scalar(p) => p,
            };
            let layout = c_ty.layout(abi);
            let offsets = direct_reg_offsets(reg_tys, abi);
            let max_end = offsets
                .iter()
                .map(|&(off, ty)| off + ty.byte_size().unwrap_or(0))
                .max()
                .unwrap_or(0);

            let read_base = if max_end <= layout.size {
                src_ptr
            } else {
                let stage = b.stack_alloc(max_end.max(1), 8);
                let zero = b.iconst(Type::U8, 0);
                let stage_len = b.iconst(Type::U64, max_end as i64);
                b.memset(stage, zero, stage_len);
                if layout.size > 0 {
                    let copy_len = b.iconst(Type::U64, layout.size as i64);
                    b.memcpy(stage, src_ptr, copy_len);
                }
                stage
            };

            offsets
                .into_iter()
                .map(|(off, ty)| {
                    let addr = b.ptr_add_const(read_base, off as u64);
                    b.load(ty, addr)
                })
                .collect()
        }
    }
}

/// Unpacks the raw return value(s) from a C-ABI call according to `mode`.
///
/// - For `Ignore` (void / zero-sized): returns `None`.
/// - For scalar `Direct` with `dst_ptr == None`: returns `Some(scalar_val)`.
/// - For aggregate `Direct`: stores the register values safely into `dst_ptr` (or a fresh
///   `stack_alloc` if `dst_ptr` is `None`) and returns `Some(agg_ptr)`.
/// - For `Indirect` (`sret`): the callee already wrote into `dst_ptr`; returns `dst_ptr`.
pub fn unpack_c_ret(
    b: &mut IrBuilder<'_>,
    c_ty: &CType,
    ret_vals: &[ValueId],
    mode: &CAbiPassMode,
    dst_ptr: Option<ValueId>,
    abi: CAbi,
) -> Option<ValueId> {
    match mode {
        CAbiPassMode::Ignore => None,
        CAbiPassMode::Indirect(_)
        | CAbiPassMode::IndirectCopy { .. }
        | CAbiPassMode::IndirectPadded { .. } => dst_ptr,
        CAbiPassMode::Direct(reg_tys) => {
            if c_ty.as_scalar_ir().is_some() && dst_ptr.is_none() {
                assert_eq!(
                    ret_vals.len(),
                    1,
                    "unpack_c_ret: expected 1 scalar return value, got {}",
                    ret_vals.len()
                );
                return ret_vals.first().copied();
            }
            let layout = c_ty.layout(abi);
            let target =
                dst_ptr.unwrap_or_else(|| b.stack_alloc(layout.size.max(1), layout.align.max(1)));
            let offsets = direct_reg_offsets(reg_tys, abi);
            assert_eq!(
                ret_vals.len(),
                offsets.len(),
                "unpack_c_ret: return value count ({}) != expected register count ({})",
                ret_vals.len(),
                offsets.len()
            );
            let max_end = offsets
                .iter()
                .map(|&(off, ty)| off + ty.byte_size().unwrap_or(0))
                .max()
                .unwrap_or(0);

            if max_end <= layout.size {
                for ((off, ty), &val) in offsets.into_iter().zip(ret_vals.iter()) {
                    let addr = b.ptr_add_const(target, off as u64);
                    b.store(ty, addr, val);
                }
            } else {
                let stage = b.stack_alloc(max_end.max(1), 8);
                for ((off, ty), &val) in offsets.into_iter().zip(ret_vals.iter()) {
                    let addr = b.ptr_add_const(stage, off as u64);
                    b.store(ty, addr, val);
                }
                if layout.size > 0 {
                    let copy_len = b.iconst(Type::U64, layout.size as i64);
                    b.memcpy(target, stage, copy_len);
                }
            }
            Some(target)
        }
    }
}

fn pack_c_variadic_arg_with_regs(
    b: &mut IrBuilder<'_>,
    c_ty: &CType,
    arg: CArgValue,
    abi: CAbi,
    gp_rem: &mut usize,
    fp_rem: &mut usize,
) -> (Vec<ValueId>, Vec<Option<ParamAttr>>) {
    let mode = lower_param_with_regs(c_ty, abi, gp_rem, fp_rem, true);
    if let (Some(_), CArgValue::Scalar(v)) = (c_ty.as_scalar_ir(), arg) {
        let promoted = match c_ty {
            CType::F32 => b.fpext(Type::F64, v),
            CType::I8 | CType::I16 => b.sext(Type::I32, v),
            CType::U8 | CType::U16 | CType::Bool => b.zext(Type::I32, v),
            _ => v,
        };
        return (vec![promoted], vec![None]);
    }
    let vals = pack_c_arg(b, c_ty, arg, &mode, abi);
    let attrs = match &mode {
        CAbiPassMode::Ignore => Vec::new(),
        CAbiPassMode::Indirect(attr) => vec![Some(*attr)],
        CAbiPassMode::IndirectPadded { attr, pad_regs } => {
            let mut a = vec![None; pad_regs.len()];
            a.push(Some(*attr));
            a
        }
        CAbiPassMode::IndirectCopy { .. } | CAbiPassMode::Direct(_) => vec![None; vals.len()],
    };
    (vals, attrs)
}

#[allow(clippy::too_many_arguments)]
fn emit_c_call_with_sig(
    b: &mut IrBuilder<'_>,
    callee: impl Into<Callee>,
    fixed_param_tys: &[CType],
    ret_ty: Option<&CType>,
    sig: &LoweredCSig,
    fixed_args: &[CArgValue],
    var_args: &[(CType, CArgValue)],
    ret_dst: Option<ValueId>,
    abi: CAbi,
) -> Option<ValueId> {
    assert_eq!(
        fixed_param_tys.len(),
        fixed_args.len(),
        "C-ABI call: param_tys len ({}) != args len ({})",
        fixed_param_tys.len(),
        fixed_args.len()
    );
    let mut ir_args = Vec::with_capacity(sig.params.len() + var_args.len());
    let mut ir_arg_attrs: Vec<Option<ParamAttr>> =
        Vec::with_capacity(sig.params.len() + var_args.len());

    let effective_ret_dst = match sig.ret_mode {
        CAbiPassMode::Indirect(ParamAttr::SRet { size, align }) => {
            let slot = ret_dst.unwrap_or_else(|| b.stack_alloc(size.max(1), align.max(1)));
            ir_args.push(slot);
            ir_arg_attrs.push(None);
            Some(slot)
        }
        _ => ret_dst,
    };

    for ((c_ty, &arg), mode) in fixed_param_tys
        .iter()
        .zip(fixed_args.iter())
        .zip(sig.param_modes.iter())
    {
        let packed = pack_c_arg(b, c_ty, arg, mode, abi);
        ir_arg_attrs.resize(ir_arg_attrs.len() + packed.len(), None);
        ir_args.extend(packed);
    }

    if !var_args.is_empty() {
        let (_, mut gp_rem, mut fp_rem) = lower_c_signature_with_regs(fixed_param_tys, ret_ty, abi);
        for (v_ty, v_arg) in var_args {
            let (vals, attrs) =
                pack_c_variadic_arg_with_regs(b, v_ty, *v_arg, abi, &mut gp_rem, &mut fp_rem);
            ir_args.extend(vals);
            ir_arg_attrs.extend(attrs);
        }
    }

    if !ir_arg_attrs.iter().any(Option::is_some) {
        ir_arg_attrs.clear();
    }

    let ret_vals = b.call_multi_with_attrs(callee, ir_args, ir_arg_attrs);
    let rt = ret_ty?;
    unpack_c_ret(b, rt, &ret_vals, &sig.ret_mode, effective_ret_dst, abi)
}

/// Emits a complete C-ABI call through `b`, handling `sret` slot allocation/prepending, `byval`
/// pointers, direct multi-register struct packing/unpacking, and zero-sized aggregate omission.
///
/// Returns:
/// - `None` if `ret_ty` is `None` or zero-sized;
/// - `Some(scalar_val)` if `ret_ty` is a scalar and `ret_dst` is `None`;
/// - `Some(agg_ptr)` pointing to the returned aggregate (either `ret_dst` or a fresh `stack_alloc`).
pub fn emit_c_call(
    b: &mut IrBuilder<'_>,
    callee: impl Into<Callee>,
    param_tys: &[CType],
    ret_ty: Option<&CType>,
    args: &[CArgValue],
    ret_dst: Option<ValueId>,
    abi: CAbi,
) -> Option<ValueId> {
    let sig = lower_c_signature(param_tys, ret_ty, abi);
    emit_c_call_with_sig(b, callee, param_tys, ret_ty, &sig, args, &[], ret_dst, abi)
}

/// Emits a variadic C-ABI call through `b`, automatically applying C default argument promotions
/// (`f32 -> f64`, `bool`/`i8`/`u8`/`i16`/`u16` -> `i32`) to every variadic argument.
#[allow(clippy::too_many_arguments)]
pub fn emit_c_call_variadic(
    b: &mut IrBuilder<'_>,
    callee: impl Into<Callee>,
    fixed_param_tys: &[CType],
    ret_ty: Option<&CType>,
    fixed_args: &[CArgValue],
    var_args: &[(CType, CArgValue)],
    ret_dst: Option<ValueId>,
    abi: CAbi,
) -> Option<ValueId> {
    let sig = lower_c_signature(fixed_param_tys, ret_ty, abi);
    emit_c_call_with_sig(
        b,
        callee,
        fixed_param_tys,
        ret_ty,
        &sig,
        fixed_args,
        var_args,
        ret_dst,
        abi,
    )
}

/// Emits an indirect C-ABI call through a function pointer `callee_ptr`, handling `sret`, `byval`,
/// AAPCS64 `IndirectCopy`/`IndirectPadded`, and register-packed aggregates.
pub fn emit_c_call_indirect(
    b: &mut IrBuilder<'_>,
    callee_ptr: ValueId,
    param_tys: &[CType],
    ret_ty: Option<&CType>,
    args: &[CArgValue],
    ret_dst: Option<ValueId>,
    abi: CAbi,
) -> Option<ValueId> {
    assert_eq!(
        param_tys.len(),
        args.len(),
        "emit_c_call_indirect: param_tys len ({}) != args len ({})",
        param_tys.len(),
        args.len()
    );
    let sig = lower_c_signature(param_tys, ret_ty, abi);
    let mut ir_args = Vec::with_capacity(sig.params.len());

    let effective_ret_dst = match sig.ret_mode {
        CAbiPassMode::Indirect(ParamAttr::SRet { size, align }) => {
            let slot = ret_dst.unwrap_or_else(|| b.stack_alloc(size.max(1), align.max(1)));
            ir_args.push(slot);
            Some(slot)
        }
        _ => ret_dst,
    };

    for ((c_ty, &arg), mode) in param_tys
        .iter()
        .zip(args.iter())
        .zip(sig.param_modes.iter())
    {
        ir_args.extend(pack_c_arg(b, c_ty, arg, mode, abi));
    }

    let ret_vals = b.call_indirect_with_attrs(
        callee_ptr,
        sig.params.clone(),
        sig.param_attrs.clone(),
        sig.rets.clone(),
        ir_args,
    );
    let rt = ret_ty?;
    unpack_c_ret(b, rt, &ret_vals, &sig.ret_mode, effective_ret_dst, abi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_struct_layout_padding_and_alignment() {
        // struct { uint8_t a; int32_t b; uint8_t c; int64_t d; uint8_t e; }
        let fields = vec![CType::U8, CType::I32, CType::U8, CType::I64, CType::U8];
        let sl = CStructLayout::compute(&fields, CAbi::SysV64);
        assert_eq!(sl.field_offsets, vec![0, 4, 8, 16, 24]);
        assert_eq!(sl.align, 8);
        assert_eq!(sl.size, 32);
    }

    #[test]
    fn sysv64_small_and_large_struct_classification() {
        // struct Point { int64_t x; int64_t y; } -> 16B integer pair -> Direct([U64, U64])
        let point = CType::Struct(vec![CType::I64, CType::I64]);
        assert_eq!(
            classify_param(&point, CAbi::SysV64),
            CAbiPassMode::Direct(vec![Type::U64, Type::U64])
        );
        assert_eq!(
            classify_return(&point, CAbi::SysV64),
            CAbiPassMode::Direct(vec![Type::U64, Type::U64])
        );

        // struct Mixed { int32_t a; float b; double c; } -> eb0 = Integer (a+b), eb1 = Sse (c)
        let mixed = CType::Struct(vec![CType::I32, CType::F32, CType::F64]);
        assert_eq!(
            classify_param(&mixed, CAbi::SysV64),
            CAbiPassMode::Direct(vec![Type::U64, Type::F64])
        );

        // struct Vec2f { float x; float y; } -> 8B single SSE eightbyte -> Direct([F64])
        let vec2f = CType::Struct(vec![CType::F32, CType::F32]);
        assert_eq!(
            classify_param(&vec2f, CAbi::SysV64),
            CAbiPassMode::Direct(vec![Type::F64])
        );

        // struct Big { int64_t a; int64_t b; int64_t c; } -> 24B -> ByVal / SRet
        let big = CType::Struct(vec![CType::I64, CType::I64, CType::I64]);
        assert_eq!(
            classify_param(&big, CAbi::SysV64),
            CAbiPassMode::Indirect(ParamAttr::ByVal { size: 24, align: 8 })
        );
        assert_eq!(
            classify_return(&big, CAbi::SysV64),
            CAbiPassMode::Indirect(ParamAttr::SRet { size: 24, align: 8 })
        );
    }

    #[test]
    fn aapcs64_hfa_and_large_struct_classification() {
        // struct Vec4f { float x, y, z, w; } -> 16B HFA -> 4 x F32 registers
        let vec4f = CType::Struct(vec![CType::F32, CType::F32, CType::F32, CType::F32]);
        assert_eq!(
            classify_param(&vec4f, CAbi::Aapcs64),
            CAbiPassMode::Direct(vec![Type::F32, Type::F32, Type::F32, Type::F32])
        );

        // struct Mat2d { double m[4]; } -> 32B HFA -> 4 x F64 registers even though > 16B!
        let mat2d = CType::Array(Box::new(CType::F64), 4);
        assert_eq!(
            classify_return(&mat2d, CAbi::Aapcs64),
            CAbiPassMode::Direct(vec![Type::F64, Type::F64, Type::F64, Type::F64])
        );

        // 24B non-HFA struct -> caller-copied plain pointer (AAPCS64 Rule B.4) / SRet
        let big = CType::Struct(vec![CType::I64, CType::I64, CType::I64]);
        assert_eq!(
            classify_param(&big, CAbi::Aapcs64),
            CAbiPassMode::IndirectCopy { size: 24, align: 8 }
        );
        assert_eq!(
            classify_return(&big, CAbi::Aapcs64),
            CAbiPassMode::Indirect(ParamAttr::SRet { size: 24, align: 8 })
        );
    }

    #[test]
    fn lower_c_signature_prepends_sret_and_marks_byval() {
        let big = CType::Struct(vec![CType::I64, CType::I64, CType::I64]);
        let sig = lower_c_signature(&[big.clone(), CType::I64], Some(&big), CAbi::SysV64);
        assert_eq!(sig.params, vec![Type::Ptr, Type::Ptr, Type::I64]);
        assert_eq!(
            sig.param_attrs,
            vec![
                Some(ParamAttr::SRet { size: 24, align: 8 }),
                Some(ParamAttr::ByVal { size: 24, align: 8 }),
                None,
            ]
        );
        assert!(sig.rets.is_empty());
    }

    #[test]
    fn aapcs64_spilled_aggregate_pads_remaining_regs_for_trailing_scalars() {
        // 6 doubles (d0..d5) + 4-float HFA (doesn't fit in d6..d7 -> pads d6,d7 + byval) + trailing double
        let hfa4 = CType::Struct(vec![CType::F32, CType::F32, CType::F32, CType::F32]);
        let params = vec![
            CType::F64,
            CType::F64,
            CType::F64,
            CType::F64,
            CType::F64,
            CType::F64,
            hfa4,
            CType::F64,
        ];
        let sig = lower_c_signature(&params, Some(&CType::F64), CAbi::Aapcs64);
        assert_eq!(
            sig.params,
            vec![
                Type::F64,
                Type::F64,
                Type::F64,
                Type::F64,
                Type::F64,
                Type::F64,
                Type::F64,
                Type::F64, // 2 pad regs consuming d6..d7
                Type::Ptr, // byval(16, 4)
                Type::F64, // trailing scalar -> stack!
            ]
        );
        assert_eq!(
            sig.param_modes[6],
            CAbiPassMode::IndirectPadded {
                attr: ParamAttr::ByVal { size: 16, align: 4 },
                pad_regs: vec![Type::F64, Type::F64],
            }
        );

        // 7 i64s (x0..x6) + 16B Pair (doesn't fit in x7 -> pads x7 + byval) + trailing i64
        let pair = CType::Struct(vec![CType::I64, CType::I64]);
        let gp_params = vec![
            CType::I64,
            CType::I64,
            CType::I64,
            CType::I64,
            CType::I64,
            CType::I64,
            CType::I64,
            pair,
            CType::I64,
        ];
        let gp_sig = lower_c_signature(&gp_params, Some(&CType::I64), CAbi::Aapcs64);
        assert_eq!(gp_sig.params.len(), 10);
        assert_eq!(gp_sig.params[7], Type::U64); // pad x7
        assert_eq!(gp_sig.params[8], Type::Ptr); // byval(16, 8)
        assert_eq!(gp_sig.params[9], Type::I64);
    }

    #[test]
    fn packed_struct_and_union_classification_and_checked_overflow() {
        // __attribute__((packed)) struct { uint8_t a; uint64_t b; } -> 9B, unaligned -> SysV64 ByVal!
        let packed = CType::PackedStruct(vec![CType::U8, CType::U64]);
        assert_eq!(packed.layout(CAbi::SysV64), CLayout { size: 9, align: 1 });
        assert_eq!(
            classify_param(&packed, CAbi::SysV64),
            CAbiPassMode::Indirect(ParamAttr::ByVal { size: 9, align: 1 })
        );

        // union { int32_t i; double d; } -> 8B align 8, Integer beats Sse on SysV64!
        let u_int_fp = CType::Union(vec![CType::I32, CType::F64]);
        assert_eq!(u_int_fp.layout(CAbi::SysV64), CLayout { size: 8, align: 8 });
        assert_eq!(
            classify_param(&u_int_fp, CAbi::SysV64),
            CAbiPassMode::Direct(vec![Type::U64])
        );

        // union { float a; struct { float x; float y; }; } -> 8B HFA of 2x f32 on AAPCS64!
        let u_hfa = CType::Union(vec![
            CType::F32,
            CType::Struct(vec![CType::F32, CType::F32]),
        ]);
        assert_eq!(
            classify_param(&u_hfa, CAbi::Aapcs64),
            CAbiPassMode::Direct(vec![Type::F32, Type::F32])
        );

        // Checked overflow returns None instead of saturating to u32::MAX.
        let huge = CType::Array(Box::new(CType::I64), u32::MAX);
        assert_eq!(huge.checked_layout(CAbi::SysV64), None);
    }
}

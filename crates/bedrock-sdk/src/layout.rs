use bedrock_ir::{
    BlockId, FnBuilder, IntBinOp, IntFlags, IrBuilder, MemAttrs, ModuleBuilder, Type, ValueId,
};
use thiserror::Error;

use crate::c_abi::{CAbi, CType};

/// Errors produced by [`LayoutEngine`] during aggregate layout calculation or IR lowering.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum LayoutError {
    #[error("type `{0}` cannot be laid out in memory")]
    UnsupportedType(Type),
    #[error("invalid enum tag type `{0}` (must be an integer scalar)")]
    InvalidTagType(Type),
    #[error("field index {index} out of bounds (len {len})")]
    FieldOutOfBounds { index: usize, len: usize },
    #[error("enum variant index {index} out of bounds (len {len})")]
    VariantOutOfBounds { index: usize, len: usize },
    #[error("field #{index} is a composite type and cannot be loaded/stored as a single scalar")]
    NonScalarField { index: usize },
    #[error("array element is a composite type and cannot be loaded/stored as a single scalar")]
    NonScalarElement,
    #[error("aggregate layout size or offset overflows u32")]
    SizeOverflow,
    #[error("enum has {variants} variants, which exceeds tag type `{tag}` capacity")]
    TagOverflow { tag: Type, variants: usize },
    #[error("explicit alignment {0} must be a non-zero power of two")]
    InvalidAlignment(u32),
}

/// Recursive aggregate & scalar type description for [`LayoutEngine`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LayoutType {
    Scalar(Type),
    Struct(Vec<LayoutType>),
    /// Packed struct with alignment 1 and zero inter-field or tail padding.
    PackedStruct(Vec<LayoutType>),
    /// Untagged union with all fields overlaid at byte offset 0.
    Union(Vec<LayoutType>),
    /// Explicit minimum alignment override (`#[repr(align(N))]`, must be power of two).
    Aligned(Box<LayoutType>, u32),
    Array(Box<LayoutType>, u32),
    /// Tagged union (sum type / Rust-style enum).
    /// When `tag` is `None`, `LayoutEngine` automatically chooses the smallest unsigned integer
    /// scalar (`u8`, `u16`, `u32`, `u64`) large enough to represent `variants.len()`.
    Enum {
        tag: Option<Type>,
        variants: Vec<Vec<LayoutType>>,
    },
}

impl LayoutType {
    /// Converts a [`CType`] into an equivalent [`LayoutType`].
    pub fn from_c_type(ct: &CType) -> Self {
        match ct {
            CType::Bool => LayoutType::Scalar(Type::Bool),
            CType::I8 => LayoutType::Scalar(Type::I8),
            CType::U8 => LayoutType::Scalar(Type::U8),
            CType::I16 => LayoutType::Scalar(Type::I16),
            CType::U16 => LayoutType::Scalar(Type::U16),
            CType::I32 => LayoutType::Scalar(Type::I32),
            CType::U32 => LayoutType::Scalar(Type::U32),
            CType::I64 => LayoutType::Scalar(Type::I64),
            CType::U64 => LayoutType::Scalar(Type::U64),
            CType::I128 => LayoutType::Scalar(Type::I128),
            CType::U128 => LayoutType::Scalar(Type::U128),
            CType::F32 => LayoutType::Scalar(Type::F32),
            CType::F64 => LayoutType::Scalar(Type::F64),
            CType::Ptr => LayoutType::Scalar(Type::Ptr),
            CType::Array(elem, len) => LayoutType::Array(Box::new(Self::from_c_type(elem)), *len),
            CType::Struct(fields) => {
                LayoutType::Struct(fields.iter().map(Self::from_c_type).collect())
            }
            CType::PackedStruct(fields) => {
                LayoutType::PackedStruct(fields.iter().map(Self::from_c_type).collect())
            }
            CType::Union(fields) => {
                LayoutType::Union(fields.iter().map(Self::from_c_type).collect())
            }
        }
    }

    pub fn as_scalar(&self) -> Option<Type> {
        match self {
            LayoutType::Scalar(t) => Some(*t),
            _ => None,
        }
    }
}

/// Computed `(size, align)` pair for any [`LayoutType`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct LayoutInfo {
    pub size: u32,
    pub align: u32,
}

/// Computed layout for a single field within a [`StructLayout`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FieldLayout {
    pub offset: u32,
    pub size: u32,
    pub align: u32,
    pub ty: LayoutType,
}

/// C-ABI-compatible struct layout with exact field offsets, total size, and alignment.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StructLayout {
    pub size: u32,
    pub align: u32,
    pub fields: Vec<FieldLayout>,
}

/// Computed layout for a contiguous fixed-length array `[T; len]`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ArrayLayout {
    pub elem_size: u32,
    pub stride: u32,
    pub align: u32,
    pub len: u32,
    pub size: u32,
    pub elem_ty: LayoutType,
}

/// Computed layout for an untagged C/Rust `union`: all fields overlaid at offset 0.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct UnionLayout {
    pub size: u32,
    pub align: u32,
    pub fields: Vec<FieldLayout>,
}

/// Computed layout for a tagged union (`enum`): tag field followed by aligned max-sized payload.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EnumLayout {
    pub size: u32,
    pub align: u32,
    pub tag_type: Type,
    pub tag_offset: u32,
    pub payload_offset: u32,
    pub variants: Vec<StructLayout>,
}

fn checked_align_up(offset: u32, align: u32) -> Result<u32, LayoutError> {
    debug_assert!(align.is_power_of_two());
    let off = offset as u64;
    let al = align as u64;
    let aligned = off
        .checked_add(al - 1)
        .map(|x| x & !(al - 1))
        .ok_or(LayoutError::SizeOverflow)?;
    u32::try_from(aligned).map_err(|_| LayoutError::SizeOverflow)
}

fn effective_align(base_align: u32, offset_or_stride: u32, natural_align: u32) -> u32 {
    let off_align = if offset_or_stride == 0 {
        base_align
    } else {
        1u32 << offset_or_stride.trailing_zeros().min(30)
    };
    base_align.min(off_align).min(natural_align).max(1)
}

fn tag_capacity(ty: Type) -> usize {
    match ty {
        Type::U8 => (u8::MAX as usize) + 1,
        Type::I8 => (i8::MAX as usize) + 1,
        Type::U16 => (u16::MAX as usize) + 1,
        Type::I16 => (i16::MAX as usize) + 1,
        Type::U32 => (u32::MAX as usize).saturating_add(1),
        Type::I32 => (i32::MAX as usize).saturating_add(1),
        Type::U64 | Type::I64 => usize::MAX,
        _ => 0,
    }
}

fn scalar_layout(ty: Type, abi: CAbi) -> Result<LayoutInfo, LayoutError> {
    if !ty.is_value_type()
        || matches!(
            ty,
            Type::Soa(_) | Type::Stream(_) | Type::Region | Type::Void
        )
    {
        return Err(LayoutError::UnsupportedType(ty));
    }
    let size = ty.byte_size().ok_or(LayoutError::UnsupportedType(ty))?;
    // Both SysV64 and AAPCS64 use natural power-of-two alignment for all scalars & SIMD vectors
    // (capped at 16B on AAPCS64 for >128-bit vectors if laid out in C structs, 64B on x86-64 AVX-512).
    let align = match abi {
        CAbi::Aapcs64 | CAbi::Aapcs64Darwin if ty.is_vec() => size.next_power_of_two().min(16),
        CAbi::SysV64 | CAbi::Aapcs64 | CAbi::Aapcs64Darwin => size.next_power_of_two(),
    };
    Ok(LayoutInfo { size, align })
}

fn default_tag_type(num_variants: usize) -> Type {
    if num_variants <= (u8::MAX as usize) + 1 {
        Type::U8
    } else if num_variants <= (u16::MAX as usize) + 1 {
        Type::U16
    } else {
        Type::U32
    }
}

/// Reusable aggregate layout engine & IR lowering helper kit for language frontends.
///
/// Prefer the `*_ir` methods paired with [`IrBuilder`] (`alloc_struct_ir`, `store_struct_field_ir`,
/// `load_struct_field_ir`, `alloc_enum_ir`, `store_enum_tag_ir`, `load_enum_tag_ir`, etc.).
///
/// # Example: Structs & Tagged Enums
///
/// ```
/// use bedrock_sdk::ir::{ModuleBuilder, Type};
/// use bedrock_sdk::{LayoutEngine, LayoutType};
///
/// let le = LayoutEngine::host();
/// let pt = le
///     .struct_layout(&[LayoutType::Scalar(Type::I64), LayoutType::Scalar(Type::I64)])
///     .unwrap();
/// let opt = le
///     .enum_layout(None, &[vec![], vec![LayoutType::Scalar(Type::I64)]])
///     .unwrap();
///
/// let mut mb = ModuleBuilder::new();
/// {
///     let mut b = mb.begin_ir_builder("eval", Type::I64);
///     b.create_and_switch("entry");
///     let on_none = b.create_block("on_none");
///     let on_some = b.create_block("on_some");
///
///     let p = le.alloc_struct_ir(&mut b, &pt);
///     let c10 = b.iconst(Type::I64, 10);
///     let c32 = b.iconst(Type::I64, 32);
///     le.store_struct_field_ir(&mut b, p, &pt, 0, c10).unwrap();
///     le.store_struct_field_ir(&mut b, p, &pt, 1, c32).unwrap();
///     let x = le.load_struct_field_ir(&mut b, p, &pt, 0).unwrap();
///     let y = le.load_struct_field_ir(&mut b, p, &pt, 1).unwrap();
///     let sum = b.add(x, y);
///
///     let e = le.alloc_enum_ir(&mut b, &opt);
///     le.store_enum_tag_ir(&mut b, e, &opt, 1).unwrap();
///     le.store_enum_field_ir(&mut b, e, &opt, 1, 0, sum).unwrap();
///     let tag = le.load_enum_tag_ir(&mut b, e, &opt);
///     b.switch(tag, on_none, [(1, on_some)]);
///
///     b.switch_to_block(on_some);
///     let payload = le.load_enum_field_ir(&mut b, e, &opt, 1, 0).unwrap();
///     b.ret(payload);
///
///     b.switch_to_block(on_none);
///     let zero = b.iconst(Type::I64, 0);
///     b.ret(zero);
///     b.finish().unwrap();
/// }
///
/// mb.finish().verify().unwrap();
/// ```
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LayoutEngine {
    pub abi: CAbi,
}

impl Default for LayoutEngine {
    fn default() -> Self {
        Self::host()
    }
}

impl LayoutEngine {
    pub fn new(abi: CAbi) -> Self {
        Self { abi }
    }

    pub fn host() -> Self {
        Self { abi: CAbi::host() }
    }

    /// Registers a composite DWARF `struct` debug type in `mb` matching `layout` and the given
    /// `(field_name, field_type)` pairs (ordered identically to `layout.fields`).
    pub fn declare_struct_debug_type(
        &self,
        mb: &mut bedrock_ir::ModuleBuilder,
        name: impl Into<String>,
        layout: &StructLayout,
        fields: &[(&str, bedrock_ir::DebugTypeRef)],
    ) -> bedrock_ir::DebugTypeId {
        assert_eq!(
            layout.fields.len(),
            fields.len(),
            "declare_struct_debug_type: layout fields ({}) != debug fields ({})",
            layout.fields.len(),
            fields.len()
        );
        let dbg_fields = layout
            .fields
            .iter()
            .zip(fields.iter())
            .map(|(fl, (fname, fty))| bedrock_ir::DebugField {
                name: (*fname).to_string(),
                ty: fty.clone(),
                offset_bytes: fl.offset,
            })
            .collect();
        mb.declare_debug_struct(name, layout.size, layout.align, dbg_fields)
    }

    /// Computes `(size, align)` for any scalar or composite [`LayoutType`].
    pub fn layout_of(&self, ty: &LayoutType) -> Result<LayoutInfo, LayoutError> {
        match ty {
            LayoutType::Scalar(t) => scalar_layout(*t, self.abi),
            LayoutType::Struct(fields) => {
                let sl = self.struct_layout(fields)?;
                Ok(LayoutInfo {
                    size: sl.size,
                    align: sl.align,
                })
            }
            LayoutType::PackedStruct(fields) => {
                let sl = self.packed_struct_layout(fields)?;
                Ok(LayoutInfo {
                    size: sl.size,
                    align: sl.align,
                })
            }
            LayoutType::Union(fields) => {
                let ul = self.union_layout(fields)?;
                Ok(LayoutInfo {
                    size: ul.size,
                    align: ul.align,
                })
            }
            LayoutType::Aligned(inner, min_align) => {
                if *min_align == 0 || !min_align.is_power_of_two() {
                    return Err(LayoutError::InvalidAlignment(*min_align));
                }
                let info = self.layout_of(inner)?;
                let align = info.align.max(*min_align);
                let size = checked_align_up(info.size, align)?;
                Ok(LayoutInfo { size, align })
            }
            LayoutType::Array(elem, len) => {
                let al = self.array_layout(elem, *len)?;
                Ok(LayoutInfo {
                    size: al.size,
                    align: al.align,
                })
            }
            LayoutType::Enum { tag, variants } => {
                let el = self.enum_layout(*tag, variants)?;
                Ok(LayoutInfo {
                    size: el.size,
                    align: el.align,
                })
            }
        }
    }

    /// Computes C-ABI-compatible struct layout (offsets, padding, total size, alignment).
    pub fn struct_layout(&self, fields: &[LayoutType]) -> Result<StructLayout, LayoutError> {
        let mut offset = 0u32;
        let mut max_align = 1u32;
        let mut out_fields = Vec::with_capacity(fields.len());

        for f in fields {
            let info = self.layout_of(f)?;
            max_align = max_align.max(info.align);
            offset = checked_align_up(offset, info.align)?;
            out_fields.push(FieldLayout {
                offset,
                size: info.size,
                align: info.align,
                ty: f.clone(),
            });
            offset = offset
                .checked_add(info.size)
                .ok_or(LayoutError::SizeOverflow)?;
        }

        let size = checked_align_up(offset, max_align)?;
        Ok(StructLayout {
            size,
            align: max_align,
            fields: out_fields,
        })
    }

    /// Computes a packed struct layout (`align = 1`, zero inter-field or tail padding).
    pub fn packed_struct_layout(&self, fields: &[LayoutType]) -> Result<StructLayout, LayoutError> {
        let mut offset = 0u32;
        let mut out_fields = Vec::with_capacity(fields.len());
        for f in fields {
            let info = self.layout_of(f)?;
            out_fields.push(FieldLayout {
                offset,
                size: info.size,
                align: 1,
                ty: f.clone(),
            });
            offset = offset
                .checked_add(info.size)
                .ok_or(LayoutError::SizeOverflow)?;
        }
        Ok(StructLayout {
            size: offset,
            align: 1,
            fields: out_fields,
        })
    }

    /// Computes layout for an untagged `union` (all fields at byte offset 0).
    pub fn union_layout(&self, fields: &[LayoutType]) -> Result<UnionLayout, LayoutError> {
        let mut max_size = 0u32;
        let mut max_align = 1u32;
        let mut out_fields = Vec::with_capacity(fields.len());
        for f in fields {
            let info = self.layout_of(f)?;
            max_size = max_size.max(info.size);
            max_align = max_align.max(info.align);
            out_fields.push(FieldLayout {
                offset: 0,
                size: info.size,
                align: info.align,
                ty: f.clone(),
            });
        }
        let size = checked_align_up(max_size, max_align)?;
        Ok(UnionLayout {
            size,
            align: max_align,
            fields: out_fields,
        })
    }

    /// Computes layout for a contiguous array `[elem; len]`.
    pub fn array_layout(&self, elem: &LayoutType, len: u32) -> Result<ArrayLayout, LayoutError> {
        let info = self.layout_of(elem)?;
        let stride = checked_align_up(info.size, info.align)?;
        let size = stride.checked_mul(len).ok_or(LayoutError::SizeOverflow)?;
        Ok(ArrayLayout {
            elem_size: info.size,
            stride,
            align: info.align,
            len,
            size,
            elem_ty: elem.clone(),
        })
    }

    /// Computes layout for a tagged union (`enum`) with explicit or auto-sized discriminant tag.
    pub fn enum_layout(
        &self,
        tag: Option<Type>,
        variants: &[Vec<LayoutType>],
    ) -> Result<EnumLayout, LayoutError> {
        let tag_type = match tag {
            Some(t) => {
                if !t.is_int() {
                    return Err(LayoutError::InvalidTagType(t));
                }
                if variants.len() > tag_capacity(t) {
                    return Err(LayoutError::TagOverflow {
                        tag: t,
                        variants: variants.len(),
                    });
                }
                t
            }
            None => default_tag_type(variants.len()),
        };
        let tag_info = scalar_layout(tag_type, self.abi)?;

        let mut variant_layouts = Vec::with_capacity(variants.len());
        let mut max_payload_size = 0u32;
        let mut max_payload_align = 1u32;
        for vfields in variants {
            let vl = self.struct_layout(vfields)?;
            max_payload_size = max_payload_size.max(vl.size);
            max_payload_align = max_payload_align.max(vl.align);
            variant_layouts.push(vl);
        }

        let payload_offset = checked_align_up(tag_info.size, max_payload_align)?;
        let align = tag_info.align.max(max_payload_align);
        let raw_end = payload_offset
            .checked_add(max_payload_size)
            .ok_or(LayoutError::SizeOverflow)?;
        let size = checked_align_up(raw_end, align)?;

        Ok(EnumLayout {
            size,
            align,
            tag_type,
            tag_offset: 0,
            payload_offset,
            variants: variant_layouts,
        })
    }

    // --- Legacy `FnBuilder` IR Lowering Helpers (prefer `*_ir` methods with `IrBuilder`) ---

    /// Allocates a stack slot of `size` bytes aligned to `align` (clamps zero-sized allocations to 1 byte).
    #[deprecated(
        since = "0.1.0",
        note = "use `alloc_local_ir` with `IrBuilder` instead"
    )]
    pub fn alloc_local(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        size: u32,
        align: u32,
    ) -> ValueId {
        fb.stack_alloc(mb, block, size.max(1), align.max(1))
    }

    #[deprecated(
        since = "0.1.0",
        note = "use `alloc_struct_ir` with `IrBuilder` instead"
    )]
    #[allow(deprecated)]
    pub fn alloc_struct(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        layout: &StructLayout,
    ) -> ValueId {
        self.alloc_local(mb, fb, block, layout.size, layout.align)
    }

    #[deprecated(
        since = "0.1.0",
        note = "use `alloc_array_ir` with `IrBuilder` instead"
    )]
    #[allow(deprecated)]
    pub fn alloc_array(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        layout: &ArrayLayout,
    ) -> ValueId {
        self.alloc_local(mb, fb, block, layout.size, layout.align)
    }

    #[deprecated(since = "0.1.0", note = "use `alloc_enum_ir` with `IrBuilder` instead")]
    #[allow(deprecated)]
    pub fn alloc_enum(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        layout: &EnumLayout,
    ) -> ValueId {
        self.alloc_local(mb, fb, block, layout.size, layout.align)
    }

    /// Computes `base_ptr + offset`, eliding `ptr_add` when `offset == 0`.
    #[deprecated(
        since = "0.1.0",
        note = "use `byte_offset_ptr_ir` with `IrBuilder` instead"
    )]
    pub fn byte_offset_ptr(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        base_ptr: ValueId,
        offset: u32,
    ) -> ValueId {
        if offset == 0 {
            base_ptr
        } else {
            let off = fb.iconst(mb, block, Type::U64, offset as i64);
            fb.ptr_add_inbounds(mb, block, base_ptr, off)
        }
    }

    /// Returns a pointer to field `field_idx` inside a struct at `base_ptr`.
    #[deprecated(
        since = "0.1.0",
        note = "use `struct_field_ptr_ir` with `IrBuilder` instead"
    )]
    #[allow(deprecated)]
    pub fn field_ptr(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        base_ptr: ValueId,
        layout: &StructLayout,
        field_idx: usize,
    ) -> Result<ValueId, LayoutError> {
        let field = layout
            .fields
            .get(field_idx)
            .ok_or(LayoutError::FieldOutOfBounds {
                index: field_idx,
                len: layout.fields.len(),
            })?;
        Ok(self.byte_offset_ptr(mb, fb, block, base_ptr, field.offset))
    }

    /// Emits a typed scalar `load` of field `field_idx` from a struct at `base_ptr`.
    #[deprecated(
        since = "0.1.0",
        note = "use `load_struct_field_ir` with `IrBuilder` instead"
    )]
    #[allow(deprecated)]
    pub fn load_field(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        base_ptr: ValueId,
        layout: &StructLayout,
        field_idx: usize,
    ) -> Result<ValueId, LayoutError> {
        let field = layout
            .fields
            .get(field_idx)
            .ok_or(LayoutError::FieldOutOfBounds {
                index: field_idx,
                len: layout.fields.len(),
            })?;
        let scalar = field
            .ty
            .as_scalar()
            .ok_or(LayoutError::NonScalarField { index: field_idx })?;
        let ptr = self.byte_offset_ptr(mb, fb, block, base_ptr, field.offset);
        let align = effective_align(layout.align, field.offset, field.align);
        Ok(fb.load(mb, block, scalar, ptr, MemAttrs::new().with_align(align)))
    }

    /// Emits a typed scalar `store` to field `field_idx` of a struct at `base_ptr`.
    #[deprecated(
        since = "0.1.0",
        note = "use `store_struct_field_ir` with `IrBuilder` instead"
    )]
    #[allow(deprecated, clippy::too_many_arguments)]
    pub fn store_field(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        base_ptr: ValueId,
        layout: &StructLayout,
        field_idx: usize,
        val: ValueId,
    ) -> Result<(), LayoutError> {
        let field = layout
            .fields
            .get(field_idx)
            .ok_or(LayoutError::FieldOutOfBounds {
                index: field_idx,
                len: layout.fields.len(),
            })?;
        let scalar = field
            .ty
            .as_scalar()
            .ok_or(LayoutError::NonScalarField { index: field_idx })?;
        let ptr = self.byte_offset_ptr(mb, fb, block, base_ptr, field.offset);
        let align = effective_align(layout.align, field.offset, field.align);
        fb.store(
            mb,
            block,
            scalar,
            ptr,
            val,
            MemAttrs::new().with_align(align),
        );
        Ok(())
    }

    /// Returns a pointer to element `index_u64` inside an array at `base_ptr`.
    #[deprecated(since = "0.1.0", note = "use `elem_ptr_ir` with `IrBuilder` instead")]
    pub fn elem_ptr(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        base_ptr: ValueId,
        layout: &ArrayLayout,
        index_u64: ValueId,
    ) -> ValueId {
        if layout.stride == 0 {
            return base_ptr;
        }
        let byte_off = if layout.stride == 1 {
            index_u64
        } else {
            let stride = fb.iconst(mb, block, Type::U64, layout.stride as i64);
            fb.int_bin_with_flags(mb, block, IntBinOp::Mul, index_u64, stride, IntFlags::NUW)
        };
        fb.ptr_add_inbounds(mb, block, base_ptr, byte_off)
    }

    /// Emits a scalar `load` of element `index_u64` from an array at `base_ptr`.
    #[deprecated(since = "0.1.0", note = "use `load_elem_ir` with `IrBuilder` instead")]
    #[allow(deprecated)]
    pub fn load_elem(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        base_ptr: ValueId,
        layout: &ArrayLayout,
        index_u64: ValueId,
    ) -> Result<ValueId, LayoutError> {
        let scalar = layout
            .elem_ty
            .as_scalar()
            .ok_or(LayoutError::NonScalarElement)?;
        let ptr = self.elem_ptr(mb, fb, block, base_ptr, layout, index_u64);
        let align = effective_align(layout.align, layout.stride, layout.align);
        Ok(fb.load(mb, block, scalar, ptr, MemAttrs::new().with_align(align)))
    }

    /// Emits a scalar `store` to element `index_u64` of an array at `base_ptr`.
    #[deprecated(since = "0.1.0", note = "use `store_elem_ir` with `IrBuilder` instead")]
    #[allow(deprecated, clippy::too_many_arguments)]
    pub fn store_elem(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        base_ptr: ValueId,
        layout: &ArrayLayout,
        index_u64: ValueId,
        val: ValueId,
    ) -> Result<(), LayoutError> {
        let scalar = layout
            .elem_ty
            .as_scalar()
            .ok_or(LayoutError::NonScalarElement)?;
        let ptr = self.elem_ptr(mb, fb, block, base_ptr, layout, index_u64);
        let align = effective_align(layout.align, layout.stride, layout.align);
        fb.store(
            mb,
            block,
            scalar,
            ptr,
            val,
            MemAttrs::new().with_align(align),
        );
        Ok(())
    }

    /// Emits a `memcpy` of `size` bytes from `src_ptr` to `dst_ptr` (no-op for zero-sized types).
    #[deprecated(
        since = "0.1.0",
        note = "use `copy_aggregate_ir` with `IrBuilder` instead"
    )]
    pub fn copy_aggregate(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        dst_ptr: ValueId,
        src_ptr: ValueId,
        size: u32,
    ) {
        if size == 0 {
            return;
        }
        let len = fb.iconst(mb, block, Type::U64, size as i64);
        fb.memcpy(mb, block, dst_ptr, src_ptr, len);
    }

    /// Zero-initializes `size` bytes at `dst_ptr` via `memset` (no-op for zero-sized types).
    #[deprecated(
        since = "0.1.0",
        note = "use `zero_aggregate_ir` with `IrBuilder` instead"
    )]
    pub fn zero_aggregate(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        dst_ptr: ValueId,
        size: u32,
    ) {
        if size == 0 {
            return;
        }
        let zero = fb.iconst(mb, block, Type::U8, 0);
        let len = fb.iconst(mb, block, Type::U64, size as i64);
        fb.memset(mb, block, dst_ptr, zero, len);
    }

    /// Stores the discriminant tag for `variant_idx` into `enum_ptr`.
    #[deprecated(
        since = "0.1.0",
        note = "use `store_enum_tag_ir` with `IrBuilder` instead"
    )]
    #[allow(deprecated)]
    pub fn store_enum_tag(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        enum_ptr: ValueId,
        layout: &EnumLayout,
        variant_idx: usize,
    ) -> Result<(), LayoutError> {
        if variant_idx >= layout.variants.len() {
            return Err(LayoutError::VariantOutOfBounds {
                index: variant_idx,
                len: layout.variants.len(),
            });
        }
        let tag_ptr = self.byte_offset_ptr(mb, fb, block, enum_ptr, layout.tag_offset);
        let tag_val = fb.iconst(mb, block, layout.tag_type, variant_idx as i64);
        let tag_align = effective_align(
            layout.align,
            layout.tag_offset,
            layout.tag_type.byte_size().unwrap_or(1),
        );
        fb.store(
            mb,
            block,
            layout.tag_type,
            tag_ptr,
            tag_val,
            MemAttrs::new().with_align(tag_align),
        );
        Ok(())
    }

    /// Loads the discriminant tag from `enum_ptr` (ready for `Term::Switch`).
    #[deprecated(
        since = "0.1.0",
        note = "use `load_enum_tag_ir` with `IrBuilder` instead"
    )]
    #[allow(deprecated)]
    pub fn load_enum_tag(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        enum_ptr: ValueId,
        layout: &EnumLayout,
    ) -> ValueId {
        let tag_ptr = self.byte_offset_ptr(mb, fb, block, enum_ptr, layout.tag_offset);
        let tag_align = effective_align(
            layout.align,
            layout.tag_offset,
            layout.tag_type.byte_size().unwrap_or(1),
        );
        fb.load(
            mb,
            block,
            layout.tag_type,
            tag_ptr,
            MemAttrs::new().with_align(tag_align),
        )
    }

    /// Returns a pointer to field `field_idx` inside variant `variant_idx` of `enum_ptr`.
    #[deprecated(
        since = "0.1.0",
        note = "use `enum_field_ptr_ir` with `IrBuilder` instead"
    )]
    #[allow(deprecated, clippy::too_many_arguments)]
    pub fn enum_field_ptr(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        enum_ptr: ValueId,
        layout: &EnumLayout,
        variant_idx: usize,
        field_idx: usize,
    ) -> Result<ValueId, LayoutError> {
        let variant = layout
            .variants
            .get(variant_idx)
            .ok_or(LayoutError::VariantOutOfBounds {
                index: variant_idx,
                len: layout.variants.len(),
            })?;
        let field = variant
            .fields
            .get(field_idx)
            .ok_or(LayoutError::FieldOutOfBounds {
                index: field_idx,
                len: variant.fields.len(),
            })?;
        let off = layout
            .payload_offset
            .checked_add(field.offset)
            .ok_or(LayoutError::SizeOverflow)?;
        Ok(self.byte_offset_ptr(mb, fb, block, enum_ptr, off))
    }

    /// Loads scalar field `field_idx` from variant `variant_idx` of `enum_ptr`.
    #[deprecated(
        since = "0.1.0",
        note = "use `load_enum_field_ir` with `IrBuilder` instead"
    )]
    #[allow(deprecated, clippy::too_many_arguments)]
    pub fn load_enum_field(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        enum_ptr: ValueId,
        layout: &EnumLayout,
        variant_idx: usize,
        field_idx: usize,
    ) -> Result<ValueId, LayoutError> {
        let variant = layout
            .variants
            .get(variant_idx)
            .ok_or(LayoutError::VariantOutOfBounds {
                index: variant_idx,
                len: layout.variants.len(),
            })?;
        let field = variant
            .fields
            .get(field_idx)
            .ok_or(LayoutError::FieldOutOfBounds {
                index: field_idx,
                len: variant.fields.len(),
            })?;
        let scalar = field
            .ty
            .as_scalar()
            .ok_or(LayoutError::NonScalarField { index: field_idx })?;
        let off = layout
            .payload_offset
            .checked_add(field.offset)
            .ok_or(LayoutError::SizeOverflow)?;
        let ptr = self.byte_offset_ptr(mb, fb, block, enum_ptr, off);
        let align = effective_align(layout.align, off, field.align);
        Ok(fb.load(mb, block, scalar, ptr, MemAttrs::new().with_align(align)))
    }

    /// Stores scalar field `field_idx` into variant `variant_idx` of `enum_ptr`.
    #[deprecated(
        since = "0.1.0",
        note = "use `store_enum_field_ir` with `IrBuilder` instead"
    )]
    #[allow(deprecated, clippy::too_many_arguments)]
    pub fn store_enum_field(
        &self,
        mb: &mut ModuleBuilder,
        fb: FnBuilder,
        block: BlockId,
        enum_ptr: ValueId,
        layout: &EnumLayout,
        variant_idx: usize,
        field_idx: usize,
        val: ValueId,
    ) -> Result<(), LayoutError> {
        let variant = layout
            .variants
            .get(variant_idx)
            .ok_or(LayoutError::VariantOutOfBounds {
                index: variant_idx,
                len: layout.variants.len(),
            })?;
        let field = variant
            .fields
            .get(field_idx)
            .ok_or(LayoutError::FieldOutOfBounds {
                index: field_idx,
                len: variant.fields.len(),
            })?;
        let scalar = field
            .ty
            .as_scalar()
            .ok_or(LayoutError::NonScalarField { index: field_idx })?;
        let off = layout
            .payload_offset
            .checked_add(field.offset)
            .ok_or(LayoutError::SizeOverflow)?;
        let ptr = self.byte_offset_ptr(mb, fb, block, enum_ptr, off);
        let align = effective_align(layout.align, off, field.align);
        fb.store(
            mb,
            block,
            scalar,
            ptr,
            val,
            MemAttrs::new().with_align(align),
        );
        Ok(())
    }

    // --- Ergonomic `IrBuilder` Cursor Helpers ---

    pub fn alloc_local_ir(&self, b: &mut IrBuilder<'_>, size: u32, align: u32) -> ValueId {
        b.stack_alloc(size.max(1), align.max(1))
    }

    pub fn alloc_struct_ir(&self, b: &mut IrBuilder<'_>, layout: &StructLayout) -> ValueId {
        self.alloc_local_ir(b, layout.size, layout.align)
    }

    pub fn alloc_array_ir(&self, b: &mut IrBuilder<'_>, layout: &ArrayLayout) -> ValueId {
        self.alloc_local_ir(b, layout.size, layout.align)
    }

    pub fn alloc_enum_ir(&self, b: &mut IrBuilder<'_>, layout: &EnumLayout) -> ValueId {
        self.alloc_local_ir(b, layout.size, layout.align)
    }

    pub fn byte_offset_ptr_ir(
        &self,
        b: &mut IrBuilder<'_>,
        base_ptr: ValueId,
        offset: u32,
    ) -> ValueId {
        b.ptr_add_const_inbounds(base_ptr, offset as u64)
    }

    /// Returns a pointer to field `field_idx` inside a struct at `base_ptr`.
    pub fn struct_field_ptr_ir(
        &self,
        b: &mut IrBuilder<'_>,
        base_ptr: ValueId,
        layout: &StructLayout,
        field_idx: usize,
    ) -> Result<ValueId, LayoutError> {
        let field = layout
            .fields
            .get(field_idx)
            .ok_or(LayoutError::FieldOutOfBounds {
                index: field_idx,
                len: layout.fields.len(),
            })?;
        Ok(self.byte_offset_ptr_ir(b, base_ptr, field.offset))
    }

    /// Emits a typed scalar `load` of field `field_idx` from a struct at `base_ptr`.
    pub fn load_struct_field_ir(
        &self,
        b: &mut IrBuilder<'_>,
        base_ptr: ValueId,
        layout: &StructLayout,
        field_idx: usize,
    ) -> Result<ValueId, LayoutError> {
        let field = layout
            .fields
            .get(field_idx)
            .ok_or(LayoutError::FieldOutOfBounds {
                index: field_idx,
                len: layout.fields.len(),
            })?;
        let scalar = field
            .ty
            .as_scalar()
            .ok_or(LayoutError::NonScalarField { index: field_idx })?;
        let ptr = self.byte_offset_ptr_ir(b, base_ptr, field.offset);
        let align = effective_align(layout.align, field.offset, field.align);
        Ok(b.load_with_attrs(scalar, ptr, MemAttrs::new().with_align(align)))
    }

    /// Emits a typed scalar `store` to field `field_idx` of a struct at `base_ptr`.
    pub fn store_struct_field_ir(
        &self,
        b: &mut IrBuilder<'_>,
        base_ptr: ValueId,
        layout: &StructLayout,
        field_idx: usize,
        val: ValueId,
    ) -> Result<(), LayoutError> {
        let field = layout
            .fields
            .get(field_idx)
            .ok_or(LayoutError::FieldOutOfBounds {
                index: field_idx,
                len: layout.fields.len(),
            })?;
        let scalar = field
            .ty
            .as_scalar()
            .ok_or(LayoutError::NonScalarField { index: field_idx })?;
        let ptr = self.byte_offset_ptr_ir(b, base_ptr, field.offset);
        let align = effective_align(layout.align, field.offset, field.align);
        b.store_with_attrs(scalar, ptr, val, MemAttrs::new().with_align(align));
        Ok(())
    }

    /// Deprecated alias for [`Self::struct_field_ptr_ir`].
    #[deprecated(since = "0.1.0", note = "use `struct_field_ptr_ir` instead")]
    pub fn field_ptr_ir(
        &self,
        b: &mut IrBuilder<'_>,
        base_ptr: ValueId,
        layout: &StructLayout,
        field_idx: usize,
    ) -> Result<ValueId, LayoutError> {
        self.struct_field_ptr_ir(b, base_ptr, layout, field_idx)
    }

    /// Deprecated alias for [`Self::load_struct_field_ir`].
    #[deprecated(since = "0.1.0", note = "use `load_struct_field_ir` instead")]
    pub fn load_field_ir(
        &self,
        b: &mut IrBuilder<'_>,
        base_ptr: ValueId,
        layout: &StructLayout,
        field_idx: usize,
    ) -> Result<ValueId, LayoutError> {
        self.load_struct_field_ir(b, base_ptr, layout, field_idx)
    }

    /// Deprecated alias for [`Self::store_struct_field_ir`].
    #[deprecated(since = "0.1.0", note = "use `store_struct_field_ir` instead")]
    pub fn store_field_ir(
        &self,
        b: &mut IrBuilder<'_>,
        base_ptr: ValueId,
        layout: &StructLayout,
        field_idx: usize,
        val: ValueId,
    ) -> Result<(), LayoutError> {
        self.store_struct_field_ir(b, base_ptr, layout, field_idx, val)
    }

    pub fn elem_ptr_ir(
        &self,
        b: &mut IrBuilder<'_>,
        base_ptr: ValueId,
        layout: &ArrayLayout,
        index_u64: ValueId,
    ) -> ValueId {
        if layout.stride == 0 {
            return base_ptr;
        }
        let byte_off = if layout.stride == 1 {
            index_u64
        } else {
            let stride = b.iconst(Type::U64, layout.stride as i64);
            b.mul_nuw(index_u64, stride)
        };
        b.ptr_add_inbounds(base_ptr, byte_off)
    }

    pub fn load_elem_ir(
        &self,
        b: &mut IrBuilder<'_>,
        base_ptr: ValueId,
        layout: &ArrayLayout,
        index_u64: ValueId,
    ) -> Result<ValueId, LayoutError> {
        let scalar = layout
            .elem_ty
            .as_scalar()
            .ok_or(LayoutError::NonScalarElement)?;
        let ptr = self.elem_ptr_ir(b, base_ptr, layout, index_u64);
        let align = effective_align(layout.align, layout.stride, layout.align);
        Ok(b.load_with_attrs(scalar, ptr, MemAttrs::new().with_align(align)))
    }

    pub fn store_elem_ir(
        &self,
        b: &mut IrBuilder<'_>,
        base_ptr: ValueId,
        layout: &ArrayLayout,
        index_u64: ValueId,
        val: ValueId,
    ) -> Result<(), LayoutError> {
        let scalar = layout
            .elem_ty
            .as_scalar()
            .ok_or(LayoutError::NonScalarElement)?;
        let ptr = self.elem_ptr_ir(b, base_ptr, layout, index_u64);
        let align = effective_align(layout.align, layout.stride, layout.align);
        b.store_with_attrs(scalar, ptr, val, MemAttrs::new().with_align(align));
        Ok(())
    }

    pub fn copy_aggregate_ir(
        &self,
        b: &mut IrBuilder<'_>,
        dst_ptr: ValueId,
        src_ptr: ValueId,
        size: u32,
    ) {
        if size == 0 {
            return;
        }
        let len = b.iconst(Type::U64, size as i64);
        b.memcpy(dst_ptr, src_ptr, len);
    }

    /// Copies a struct value from `src_ptr` to `dst_ptr` using `layout.size`.
    pub fn copy_struct_ir(
        &self,
        b: &mut IrBuilder<'_>,
        dst_ptr: ValueId,
        src_ptr: ValueId,
        layout: &StructLayout,
    ) {
        self.copy_aggregate_ir(b, dst_ptr, src_ptr, layout.size);
    }

    /// Copies a fixed-size array value from `src_ptr` to `dst_ptr` using `layout.size`.
    pub fn copy_array_ir(
        &self,
        b: &mut IrBuilder<'_>,
        dst_ptr: ValueId,
        src_ptr: ValueId,
        layout: &ArrayLayout,
    ) {
        self.copy_aggregate_ir(b, dst_ptr, src_ptr, layout.size);
    }

    /// Copies a tagged enum value from `src_ptr` to `dst_ptr` using `layout.size`.
    pub fn copy_enum_ir(
        &self,
        b: &mut IrBuilder<'_>,
        dst_ptr: ValueId,
        src_ptr: ValueId,
        layout: &EnumLayout,
    ) {
        self.copy_aggregate_ir(b, dst_ptr, src_ptr, layout.size);
    }

    pub fn zero_aggregate_ir(&self, b: &mut IrBuilder<'_>, dst_ptr: ValueId, size: u32) {
        if size == 0 {
            return;
        }
        let zero = b.iconst(Type::U8, 0);
        let len = b.iconst(Type::U64, size as i64);
        b.memset(dst_ptr, zero, len);
    }

    pub fn store_enum_tag_ir(
        &self,
        b: &mut IrBuilder<'_>,
        enum_ptr: ValueId,
        layout: &EnumLayout,
        variant_idx: usize,
    ) -> Result<(), LayoutError> {
        if variant_idx >= layout.variants.len() {
            return Err(LayoutError::VariantOutOfBounds {
                index: variant_idx,
                len: layout.variants.len(),
            });
        }
        let tag_ptr = self.byte_offset_ptr_ir(b, enum_ptr, layout.tag_offset);
        let tag_val = b.iconst(layout.tag_type, variant_idx as i64);
        let tag_align = effective_align(
            layout.align,
            layout.tag_offset,
            layout.tag_type.byte_size().unwrap_or(1),
        );
        b.store_with_attrs(
            layout.tag_type,
            tag_ptr,
            tag_val,
            MemAttrs::new().with_align(tag_align),
        );
        Ok(())
    }

    pub fn load_enum_tag_ir(
        &self,
        b: &mut IrBuilder<'_>,
        enum_ptr: ValueId,
        layout: &EnumLayout,
    ) -> ValueId {
        let tag_ptr = self.byte_offset_ptr_ir(b, enum_ptr, layout.tag_offset);
        let tag_align = effective_align(
            layout.align,
            layout.tag_offset,
            layout.tag_type.byte_size().unwrap_or(1),
        );
        b.load_with_attrs(
            layout.tag_type,
            tag_ptr,
            MemAttrs::new().with_align(tag_align),
        )
    }

    pub fn enum_field_ptr_ir(
        &self,
        b: &mut IrBuilder<'_>,
        enum_ptr: ValueId,
        layout: &EnumLayout,
        variant_idx: usize,
        field_idx: usize,
    ) -> Result<ValueId, LayoutError> {
        let variant = layout
            .variants
            .get(variant_idx)
            .ok_or(LayoutError::VariantOutOfBounds {
                index: variant_idx,
                len: layout.variants.len(),
            })?;
        let field = variant
            .fields
            .get(field_idx)
            .ok_or(LayoutError::FieldOutOfBounds {
                index: field_idx,
                len: variant.fields.len(),
            })?;
        let off = layout
            .payload_offset
            .checked_add(field.offset)
            .ok_or(LayoutError::SizeOverflow)?;
        Ok(self.byte_offset_ptr_ir(b, enum_ptr, off))
    }

    pub fn load_enum_field_ir(
        &self,
        b: &mut IrBuilder<'_>,
        enum_ptr: ValueId,
        layout: &EnumLayout,
        variant_idx: usize,
        field_idx: usize,
    ) -> Result<ValueId, LayoutError> {
        let variant = layout
            .variants
            .get(variant_idx)
            .ok_or(LayoutError::VariantOutOfBounds {
                index: variant_idx,
                len: layout.variants.len(),
            })?;
        let field = variant
            .fields
            .get(field_idx)
            .ok_or(LayoutError::FieldOutOfBounds {
                index: field_idx,
                len: variant.fields.len(),
            })?;
        let scalar = field
            .ty
            .as_scalar()
            .ok_or(LayoutError::NonScalarField { index: field_idx })?;
        let off = layout
            .payload_offset
            .checked_add(field.offset)
            .ok_or(LayoutError::SizeOverflow)?;
        let ptr = self.byte_offset_ptr_ir(b, enum_ptr, off);
        let align = effective_align(layout.align, off, field.align);
        Ok(b.load_with_attrs(scalar, ptr, MemAttrs::new().with_align(align)))
    }

    pub fn store_enum_field_ir(
        &self,
        b: &mut IrBuilder<'_>,
        enum_ptr: ValueId,
        layout: &EnumLayout,
        variant_idx: usize,
        field_idx: usize,
        val: ValueId,
    ) -> Result<(), LayoutError> {
        let variant = layout
            .variants
            .get(variant_idx)
            .ok_or(LayoutError::VariantOutOfBounds {
                index: variant_idx,
                len: layout.variants.len(),
            })?;
        let field = variant
            .fields
            .get(field_idx)
            .ok_or(LayoutError::FieldOutOfBounds {
                index: field_idx,
                len: variant.fields.len(),
            })?;
        let scalar = field
            .ty
            .as_scalar()
            .ok_or(LayoutError::NonScalarField { index: field_idx })?;
        let off = layout
            .payload_offset
            .checked_add(field.offset)
            .ok_or(LayoutError::SizeOverflow)?;
        let ptr = self.byte_offset_ptr_ir(b, enum_ptr, off);
        let align = effective_align(layout.align, off, field.align);
        b.store_with_attrs(scalar, ptr, val, MemAttrs::new().with_align(align));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bedrock_ir::{verify_module, BranchTarget, Term};

    #[test]
    fn computes_nested_struct_array_and_enum_layouts() {
        let le = LayoutEngine::new(CAbi::SysV64);

        // struct Inner { a: u8, b: i32 } -> size 8, align 4, offsets [0, 4]
        let inner = LayoutType::Struct(vec![
            LayoutType::Scalar(Type::U8),
            LayoutType::Scalar(Type::I32),
        ]);
        let inner_l = le
            .struct_layout(&[LayoutType::Scalar(Type::U8), LayoutType::Scalar(Type::I32)])
            .unwrap();
        assert_eq!(inner_l.size, 8);
        assert_eq!(inner_l.align, 4);
        assert_eq!(inner_l.fields[0].offset, 0);
        assert_eq!(inner_l.fields[1].offset, 4);

        // array [Inner; 3] -> stride 8, size 24, align 4
        let arr_l = le.array_layout(&inner, 3).unwrap();
        assert_eq!(arr_l.stride, 8);
        assert_eq!(arr_l.size, 24);
        assert_eq!(arr_l.align, 4);

        // enum Shape { Empty, Circle(f64), Rect(i32, i32) }
        // tag = u8 (1B), payload align = 8, payload_offset = 8, max payload = 8 -> total size = 16, align = 8
        let el = le
            .enum_layout(
                None,
                &[
                    vec![],
                    vec![LayoutType::Scalar(Type::F64)],
                    vec![LayoutType::Scalar(Type::I32), LayoutType::Scalar(Type::I32)],
                ],
            )
            .unwrap();
        assert_eq!(el.tag_type, Type::U8);
        assert_eq!(el.tag_offset, 0);
        assert_eq!(el.payload_offset, 8);
        assert_eq!(el.align, 8);
        assert_eq!(el.size, 16);
        assert_eq!(el.variants[2].fields[1].offset, 4);
    }

    #[test]
    #[allow(deprecated)]
    fn lowers_struct_and_enum_switch_to_valid_ir() {
        let le = LayoutEngine::host();
        let el = le
            .enum_layout(
                None,
                &[
                    vec![],                                                             // 0: None
                    vec![LayoutType::Scalar(Type::I64), LayoutType::Scalar(Type::I32)], // 1: Pair(i64, i32)
                ],
            )
            .unwrap();

        let mut mb = ModuleBuilder::new();
        let (_, fb) = mb.begin_function("eval_enum", Type::I64);
        let entry = fb.create_block(&mut mb, "entry");
        let case_none = fb.create_block(&mut mb, "case_none");
        let case_pair = fb.create_block(&mut mb, "case_pair");

        let slot = le.alloc_enum(&mut mb, fb, entry, &el);
        le.zero_aggregate(&mut mb, fb, entry, slot, el.size);
        le.store_enum_tag(&mut mb, fb, entry, slot, &el, 1).unwrap();
        let v_a = fb.iconst(&mut mb, entry, Type::I64, 30);
        let v_b = fb.iconst(&mut mb, entry, Type::I32, 12);
        le.store_enum_field(&mut mb, fb, entry, slot, &el, 1, 0, v_a)
            .unwrap();
        le.store_enum_field(&mut mb, fb, entry, slot, &el, 1, 1, v_b)
            .unwrap();

        let tag = le.load_enum_tag(&mut mb, fb, entry, slot, &el);
        fb.terminate(
            &mut mb,
            entry,
            Term::Switch {
                scrutinee: tag,
                default: BranchTarget {
                    block: case_none,
                    args: vec![],
                },
                cases: vec![(
                    1,
                    BranchTarget {
                        block: case_pair,
                        args: vec![],
                    },
                )],
            },
        );

        let zero = fb.iconst(&mut mb, case_none, Type::I64, 0);
        fb.terminate(&mut mb, case_none, Term::Ret(vec![zero]));

        let a = le
            .load_enum_field(&mut mb, fb, case_pair, slot, &el, 1, 0)
            .unwrap();
        let b = le
            .load_enum_field(&mut mb, fb, case_pair, slot, &el, 1, 1)
            .unwrap();
        let b64 = fb.sext(&mut mb, case_pair, Type::I64, b);
        let sum = fb.int_bin(&mut mb, case_pair, IntBinOp::Add, a, b64);
        fb.terminate(&mut mb, case_pair, Term::Ret(vec![sum]));

        let module = mb.finish();
        verify_module(&module).expect("LayoutEngine-generated enum IR must verify");
    }

    #[test]
    fn rejects_high_ir_types_and_computes_packed_union_aligned_layouts() {
        let le = LayoutEngine::new(CAbi::SysV64);
        assert!(matches!(
            le.layout_of(&LayoutType::Scalar(Type::Soa(bedrock_ir::SoaId(0)))),
            Err(LayoutError::UnsupportedType(_))
        ));
        assert!(matches!(
            le.layout_of(&LayoutType::Scalar(Type::Region)),
            Err(LayoutError::UnsupportedType(_))
        ));
        let pk = le
            .packed_struct_layout(&[LayoutType::Scalar(Type::U8), LayoutType::Scalar(Type::U64)])
            .unwrap();
        assert_eq!(pk.size, 9);
        assert_eq!(pk.align, 1);
        assert_eq!(pk.fields[1].offset, 1);

        let ul = le
            .union_layout(&[LayoutType::Scalar(Type::U8), LayoutType::Scalar(Type::U64)])
            .unwrap();
        assert_eq!(ul.size, 8);
        assert_eq!(ul.align, 8);
        assert_eq!(ul.fields[1].offset, 0);

        let aligned = le
            .layout_of(&LayoutType::Aligned(
                Box::new(LayoutType::Scalar(Type::U32)),
                16,
            ))
            .unwrap();
        assert_eq!(
            aligned,
            LayoutInfo {
                size: 16,
                align: 16
            }
        );
        assert!(matches!(
            le.layout_of(&LayoutType::Aligned(
                Box::new(LayoutType::Scalar(Type::U32)),
                3
            )),
            Err(LayoutError::InvalidAlignment(3))
        ));
    }
}

use std::fmt;

/// Dense identifier for an SSA value within a function.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u32);

/// Dense identifier for a basic block within a function.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

/// Dense identifier for a defined function within a module.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FuncId(pub u32);

/// Dense identifier for an external function declaration within a module.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExternId(pub u32);

/// Dense identifier for a Struct-of-Arrays (SoA) table schema within a module.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SoaId(pub u32);

/// Dense identifier for a static data symbol (`.rodata` / `.data`) within a module.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DataId(pub u32);

/// Dense identifier for a composite DWARF debug type declaration within a module.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DebugTypeId(pub u32);

/// Dense identifier for a module-level TBAA (Type-Based Alias Analysis) type node.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TbaaTypeId(pub u32);

/// Module-level TBAA type node declaration (`tbaa @int` or `tbaa @i32 : @char`).
/// Nodes with `parent: None` attach directly to the module's root TBAA node.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TbaaTypeDecl {
    pub name: String,
    pub parent: Option<TbaaTypeId>,
}

/// Memory side-effect classification for functions and `extern fn` declarations.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MemoryEffect {
    /// Default conservative behavior (may read/write arbitrary memory).
    #[default]
    Default,
    /// Pure function: accesses no memory at all (`memory(none)`).
    None,
    /// Reads memory only, never writes (`memory(read)`).
    Read,
    /// Reads only through pointer arguments (`memory(argmem: read)`).
    ArgMemRead,
    /// Reads/writes only through pointer arguments (`memory(argmem: readwrite)`).
    ArgMemReadWrite,
}

/// Inlining policy attribute for functions (`noinline` / `alwaysinline`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum InlineHint {
    /// Default optimizer/LLVM inlining heuristic.
    #[default]
    Default,
    /// Prevent inlining in both `bedrock-opt` and LLVM (`noinline`).
    NoInline,
    /// Force LLVM to inline this function at call sites (`alwaysinline`).
    AlwaysInline,
}

/// Function-level LLVM optimization attributes for `fn` and `extern fn` declarations.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FnAttrs {
    /// Memory side-effect classification (`memory(...)`).
    pub memory: MemoryEffect,
    /// Guarantees the function always returns (no infinite loop / divergence without UB).
    pub willreturn: bool,
    /// Safe to hoist/speculatively execute without introducing UB (`speculatable`).
    pub speculatable: bool,
    /// Return value is guaranteed not to be `undef` or `poison` (`noundef`).
    pub ret_noundef: bool,
    /// Inlining policy (`noinline` or `alwaysinline`).
    pub inline: InlineHint,
    /// Marks the function as rarely executed (`cold`), keeping slow paths out of hot code.
    pub cold: bool,
}

impl FnAttrs {
    pub const fn new() -> Self {
        Self {
            memory: MemoryEffect::Default,
            willreturn: false,
            speculatable: false,
            ret_noundef: false,
            inline: InlineHint::Default,
            cold: false,
        }
    }

    pub const fn with_memory(mut self, memory: MemoryEffect) -> Self {
        self.memory = memory;
        self
    }

    pub const fn with_willreturn(mut self) -> Self {
        self.willreturn = true;
        self
    }

    pub const fn with_speculatable(mut self) -> Self {
        self.speculatable = true;
        self
    }

    pub const fn with_ret_noundef(mut self) -> Self {
        self.ret_noundef = true;
        self
    }

    pub const fn with_inline(mut self, inline: InlineHint) -> Self {
        self.inline = inline;
        self
    }

    pub const fn with_noinline(mut self) -> Self {
        self.inline = InlineHint::NoInline;
        self
    }

    pub const fn with_alwaysinline(mut self) -> Self {
        self.inline = InlineHint::AlwaysInline;
        self
    }

    pub const fn with_cold(mut self) -> Self {
        self.cold = true;
        self
    }

    pub const fn is_default(self) -> bool {
        matches!(self.memory, MemoryEffect::Default)
            && !self.willreturn
            && !self.speculatable
            && !self.ret_noundef
            && matches!(self.inline, InlineHint::Default)
            && !self.cold
    }
}

/// Static branch-prediction hint for `Term::BrIf` (`[likely]` / `[unlikely]`), lowering to
/// LLVM `!prof !{!"branch_weights", ...}` metadata for cold error-path outlining.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BranchHint {
    /// True branch (`then_target`) is hot (`2000 : 1`).
    Likely,
    /// True branch (`then_target`) is cold (`1 : 2000`).
    Unlikely,
}

/// Loop unrolling optimization hint attached to a loop back-edge branch.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum UnrollHint {
    Disable,
    Full,
    Count(u32),
}

/// LLVM `!llvm.loop.*` optimization hints attached to a `br` / `br_if` back-edge block.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct LoopHint {
    /// `Some(true)` -> `llvm.loop.vectorize.enable true`, `Some(false)` -> `false`.
    pub vectorize: Option<bool>,
    /// Optional explicit SIMD vectorization width (`llvm.loop.vectorize.width`).
    pub vectorize_width: Option<u32>,
    /// Optional loop interleave count (`llvm.loop.interleave.count`).
    pub interleave_count: Option<u32>,
    /// Optional loop unroll hint (`disable`, `full`, or explicit count).
    pub unroll: Option<UnrollHint>,
    /// Marks loop memory accesses as independent (`llvm.loop.parallel_accesses` / `ivdep`).
    pub parallel: bool,
}

impl LoopHint {
    pub const fn new() -> Self {
        Self {
            vectorize: None,
            vectorize_width: None,
            interleave_count: None,
            unroll: None,
            parallel: false,
        }
    }

    pub const fn is_empty(self) -> bool {
        self.vectorize.is_none()
            && self.vectorize_width.is_none()
            && self.interleave_count.is_none()
            && self.unroll.is_none()
            && !self.parallel
    }
}

/// Granular IEEE-754 fast-math flags for floating-point instructions (mapping 1:1 to LLVM FMF).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FastMathFlags {
    /// Assume arguments and result are not NaN (`nnan`).
    pub nnan: bool,
    /// Assume arguments and result are not +/-Inf (`ninf`).
    pub ninf: bool,
    /// Treat sign of zero as insignificant (`nsz`).
    pub nsz: bool,
    /// Allow reciprocal approximations (`arcp`).
    pub arcp: bool,
    /// Allow floating-point contraction such as FMA fusion (`contract`).
    pub contract: bool,
    /// Allow approximate math functions (`afn`).
    pub afn: bool,
    /// Allow algebraic reassociation (`reassoc`).
    pub reassoc: bool,
}

impl FastMathFlags {
    pub const NONE: Self = Self {
        nnan: false,
        ninf: false,
        nsz: false,
        arcp: false,
        contract: false,
        afn: false,
        reassoc: false,
    };

    pub const FAST: Self = Self {
        nnan: true,
        ninf: true,
        nsz: true,
        arcp: true,
        contract: true,
        afn: true,
        reassoc: true,
    };

    pub const fn from_fast(fast: bool) -> Self {
        if fast {
            Self::FAST
        } else {
            Self::NONE
        }
    }

    pub const fn is_empty(self) -> bool {
        !self.nnan
            && !self.ninf
            && !self.nsz
            && !self.arcp
            && !self.contract
            && !self.afn
            && !self.reassoc
    }

    pub const fn is_fast(self) -> bool {
        self.nnan && self.ninf && self.nsz && self.arcp && self.contract && self.afn && self.reassoc
    }

    /// Formats canonical `.brir` / LLVM fast-math flag tokens (without leading/trailing space).
    pub fn format_tokens(self) -> String {
        if self.is_empty() {
            return String::new();
        }
        if self.is_fast() {
            return "fast".to_string();
        }
        let mut parts = Vec::new();
        if self.nnan {
            parts.push("nnan");
        }
        if self.ninf {
            parts.push("ninf");
        }
        if self.nsz {
            parts.push("nsz");
        }
        if self.arcp {
            parts.push("arcp");
        }
        if self.contract {
            parts.push("contract");
        }
        if self.afn {
            parts.push("afn");
        }
        if self.reassoc {
            parts.push("reassoc");
        }
        parts.join(" ")
    }
}

/// Reference to either a primitive Bedrock IR scalar/vector type or a module-declared composite DWARF debug type.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DebugTypeRef {
    Primitive(Type),
    Named(DebugTypeId),
}

/// Named field inside a composite DWARF `struct` or `union` debug type.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DebugField {
    pub name: String,
    pub ty: DebugTypeRef,
    pub offset_bytes: u32,
}

/// Kind of composite/derived DWARF debug type declaration.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum DebugTypeKind {
    Struct {
        size_bytes: u32,
        align_bytes: u32,
        fields: Vec<DebugField>,
    },
    Union {
        size_bytes: u32,
        align_bytes: u32,
        fields: Vec<DebugField>,
    },
    Array {
        elem: DebugTypeRef,
        count: u32,
        size_bytes: u32,
        align_bytes: u32,
    },
    Pointer {
        pointee: DebugTypeRef,
    },
}

/// Module-level DWARF debug type declaration (`dbg_type @Point = struct ...`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DebugTypeDecl {
    pub name: String,
    pub kind: DebugTypeKind,
}

/// Call target: either a module-defined function or an external runtime/FFI function.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Callee {
    Func(FuncId),
    Extern(ExternId),
}

impl From<FuncId> for Callee {
    fn from(id: FuncId) -> Self {
        Callee::Func(id)
    }
}

impl From<ExternId> for Callee {
    fn from(id: ExternId) -> Self {
        Callee::Extern(id)
    }
}

/// Function visibility/linkage for multi-module linking.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum FnLinkage {
    #[default]
    Local,
    Export,
    /// Weak/deduplicated (`linkonce_odr`) linkage for cross-module monomorphized generics and inline helpers.
    LinkOnce,
}

/// Memory access annotations for alias analysis, alignment, TBAA, range/nonnull, volatility, and backend optimization.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MemAttrs {
    /// Disjoint alias-region identifier. Accesses in different regions are guaranteed not to alias.
    pub alias_region: Option<u32>,
    /// Memory at this address is immutable for the duration of the region/function.
    pub readonly: bool,
    /// Volatile memory access (cannot be elided, reordered, or merged).
    pub volatile: bool,
    /// Guaranteed byte alignment (must be a non-zero power of two). `None` defaults to `1`.
    pub align: Option<u32>,
    /// Loaded pointer is guaranteed non-null (`!nonnull`, valid on `load ptr` only).
    pub nonnull: bool,
    /// Loaded integer is guaranteed to lie in `[lo, hi)` (wrapping modular range `!range`, valid on scalar int `load` only).
    pub range: Option<(i128, i128)>,
    /// Optional module TBAA type tag (`!tbaa`).
    pub tbaa: Option<TbaaTypeId>,
}

impl MemAttrs {
    pub const fn new() -> Self {
        Self {
            alias_region: None,
            readonly: false,
            volatile: false,
            align: None,
            nonnull: false,
            range: None,
            tbaa: None,
        }
    }

    pub const fn with_align(mut self, align: u32) -> Self {
        self.align = Some(align);
        self
    }

    /// Sets `align` to the natural/minimum byte alignment of `ty`, if defined.
    pub fn with_natural_align(mut self, ty: Type) -> Self {
        self.align = ty.min_byte_size();
        self
    }

    pub const fn with_nonnull(mut self) -> Self {
        self.nonnull = true;
        self
    }

    pub const fn with_range(mut self, lo: i128, hi: i128) -> Self {
        self.range = Some((lo, hi));
        self
    }

    pub const fn with_tbaa(mut self, tbaa: TbaaTypeId) -> Self {
        self.tbaa = Some(tbaa);
        self
    }

    pub const fn is_default(self) -> bool {
        self.alias_region.is_none()
            && !self.readonly
            && !self.volatile
            && self.align.is_none()
            && !self.nonnull
            && self.range.is_none()
            && self.tbaa.is_none()
    }
}

/// Optional wrap/overflow guarantees for integer arithmetic (`add`, `sub`, `mul`, `shl`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct IntFlags {
    /// No signed wrap (`nsw`): signed overflow produces poison.
    pub nsw: bool,
    /// No unsigned wrap (`nuw`): unsigned overflow produces poison.
    pub nuw: bool,
}

impl IntFlags {
    pub const NONE: Self = Self {
        nsw: false,
        nuw: false,
    };
    pub const NSW: Self = Self {
        nsw: true,
        nuw: false,
    };
    pub const NUW: Self = Self {
        nsw: false,
        nuw: true,
    };
    pub const NSW_NUW: Self = Self {
        nsw: true,
        nuw: true,
    };

    pub const fn is_empty(self) -> bool {
        !self.nsw && !self.nuw
    }
}

/// C11/LLVM atomic memory ordering.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MemOrder {
    Relaxed,
    Acquire,
    Release,
    AcqRel,
    SeqCst,
}

impl fmt::Display for MemOrder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            MemOrder::Relaxed => "relaxed",
            MemOrder::Acquire => "acquire",
            MemOrder::Release => "release",
            MemOrder::AcqRel => "acq_rel",
            MemOrder::SeqCst => "seq_cst",
        };
        f.write_str(s)
    }
}

/// Atomic read-modify-write operations (`atomic_rmw`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum AtomicRmwOp {
    Xchg,
    Add,
    Sub,
    And,
    Or,
    Xor,
    Smin,
    Smax,
    Umin,
    Umax,
}

impl fmt::Display for AtomicRmwOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            AtomicRmwOp::Xchg => "xchg",
            AtomicRmwOp::Add => "add",
            AtomicRmwOp::Sub => "sub",
            AtomicRmwOp::And => "and",
            AtomicRmwOp::Or => "or",
            AtomicRmwOp::Xor => "xor",
            AtomicRmwOp::Smin => "smin",
            AtomicRmwOp::Smax => "smax",
            AtomicRmwOp::Umin => "umin",
            AtomicRmwOp::Umax => "umax",
        };
        f.write_str(s)
    }
}

/// Parameter attribute for C-ABI aggregate passing/returning and pointer optimization hints.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ParamAttr {
    /// Pass aggregate of `size` bytes (alignment `align`) by value on the C ABI stack (`byval`).
    ByVal { size: u32, align: u32 },
    /// Hidden caller-allocated return buffer of `size` bytes (alignment `align`) for C ABI struct return (`sret`).
    SRet { size: u32, align: u32 },
    /// Pointer parameter does not alias other pointers (`noalias`), with optional `readonly`,
    /// `writeonly`, `nocapture`, `nonnull`, and `dereferenceable(N)` (0 = unspecified) guarantees.
    NoAlias {
        readonly: bool,
        writeonly: bool,
        nocapture: bool,
        nonnull: bool,
        dereferenceable: u32,
    },
    /// Pointer parameter does not escape the callee (`nocapture`), with optional `readonly`,
    /// `writeonly`, `nonnull`, and `dereferenceable(N)` (0 = unspecified) guarantees.
    NoCapture {
        readonly: bool,
        writeonly: bool,
        nonnull: bool,
        dereferenceable: u32,
    },
    /// Parameter value is guaranteed not to be `undef` or `poison` (`noundef`).
    NoUndef,
}

impl fmt::Display for ParamAttr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            ParamAttr::ByVal { size, align } => write!(f, "byval({size}, {align})"),
            ParamAttr::SRet { size, align } => write!(f, "sret({size}, {align})"),
            ParamAttr::NoAlias {
                readonly,
                writeonly,
                nocapture,
                nonnull,
                dereferenceable,
            } => {
                if !readonly && !writeonly && !nocapture && !nonnull && dereferenceable == 0 {
                    f.write_str("noalias")
                } else {
                    f.write_str("noalias(")?;
                    let mut first = true;
                    if readonly {
                        f.write_str("readonly")?;
                        first = false;
                    }
                    if writeonly {
                        if !first {
                            f.write_str(", ")?;
                        }
                        f.write_str("writeonly")?;
                        first = false;
                    }
                    if nocapture {
                        if !first {
                            f.write_str(", ")?;
                        }
                        f.write_str("nocapture")?;
                        first = false;
                    }
                    if nonnull {
                        if !first {
                            f.write_str(", ")?;
                        }
                        f.write_str("nonnull")?;
                        first = false;
                    }
                    if dereferenceable > 0 {
                        if !first {
                            f.write_str(", ")?;
                        }
                        write!(f, "deref={dereferenceable}")?;
                    }
                    f.write_str(")")
                }
            }
            ParamAttr::NoCapture {
                readonly,
                writeonly,
                nonnull,
                dereferenceable,
            } => {
                if !readonly && !writeonly && !nonnull && dereferenceable == 0 {
                    f.write_str("nocapture")
                } else {
                    f.write_str("nocapture(")?;
                    let mut first = true;
                    if readonly {
                        f.write_str("readonly")?;
                        first = false;
                    }
                    if writeonly {
                        if !first {
                            f.write_str(", ")?;
                        }
                        f.write_str("writeonly")?;
                        first = false;
                    }
                    if nonnull {
                        if !first {
                            f.write_str(", ")?;
                        }
                        f.write_str("nonnull")?;
                        first = false;
                    }
                    if dereferenceable > 0 {
                        if !first {
                            f.write_str(", ")?;
                        }
                        write!(f, "deref={dereferenceable}")?;
                    }
                    f.write_str(")")
                }
            }
            ParamAttr::NoUndef => f.write_str("noundef"),
        }
    }
}

/// Optional local variable / parameter debug binding for DWARF `#dbg_value` / `#dbg_declare` emission.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DebugVar {
    pub name: String,
    pub value: ValueId,
    /// 1-based parameter index for function parameters, or `None` for local variables.
    pub arg_index: Option<u32>,
    pub loc: Option<SourceLoc>,
    /// Optional composite/derived DWARF debug type overriding the raw SSA `Type` (e.g., `@Point` for a `stack_alloc` struct slot).
    pub dbg_type: Option<DebugTypeId>,
}

/// Optional frontend source location metadata (`file:line:col`) for traps and DWARF/line debug info.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SourceLoc {
    pub file: String,
    pub line: u32,
    pub col: u32,
}

impl SourceLoc {
    pub fn new(file: impl Into<String>, line: u32, col: u32) -> Self {
        Self {
            file: file.into(),
            line,
            col,
        }
    }
}

/// Scalar element types supported inside lazy `stream<T>` pipelines.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum StreamElem {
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
}

impl StreamElem {
    pub fn to_type(self) -> Type {
        match self {
            StreamElem::Bool => Type::Bool,
            StreamElem::I8 => Type::I8,
            StreamElem::U8 => Type::U8,
            StreamElem::I16 => Type::I16,
            StreamElem::U16 => Type::U16,
            StreamElem::I32 => Type::I32,
            StreamElem::U32 => Type::U32,
            StreamElem::I64 => Type::I64,
            StreamElem::U64 => Type::U64,
            StreamElem::I128 => Type::I128,
            StreamElem::U128 => Type::U128,
            StreamElem::F32 => Type::F32,
            StreamElem::F64 => Type::F64,
            StreamElem::Ptr => Type::Ptr,
        }
    }

    pub fn from_type(ty: Type) -> Option<Self> {
        match ty {
            Type::Bool => Some(StreamElem::Bool),
            Type::I8 => Some(StreamElem::I8),
            Type::U8 => Some(StreamElem::U8),
            Type::I16 => Some(StreamElem::I16),
            Type::U16 => Some(StreamElem::U16),
            Type::I32 => Some(StreamElem::I32),
            Type::U32 => Some(StreamElem::U32),
            Type::I64 => Some(StreamElem::I64),
            Type::U64 => Some(StreamElem::U64),
            Type::I128 => Some(StreamElem::I128),
            Type::U128 => Some(StreamElem::U128),
            Type::F32 => Some(StreamElem::F32),
            Type::F64 => Some(StreamElem::F64),
            Type::Ptr => Some(StreamElem::Ptr),
            _ => None,
        }
    }
}

impl fmt::Display for StreamElem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_type())
    }
}

/// Core Bedrock IR types: scalars, floats, opaque pointers, SIMD vectors, SoA, and lazy streams.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    Void,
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
    /// 16-lane x 8-bit unsigned SIMD vector (128-bit: SSE/AVX/NEON).
    V16U8,
    /// 32-lane x 8-bit unsigned SIMD vector (256-bit: AVX2/AVX-512, split on 128-bit targets).
    V32U8,
    /// 64-lane x 8-bit unsigned SIMD vector (512-bit: AVX-512, split on narrower targets).
    V64U8,
    /// 8-lane x 16-bit signed SIMD vector (128-bit).
    V8I16,
    /// 8-lane x 16-bit unsigned SIMD vector (128-bit).
    V8U16,
    /// 4-lane x 32-bit signed SIMD vector (128-bit).
    V4I32,
    /// 8-lane x 32-bit signed SIMD vector (256-bit).
    V8I32,
    /// 16-lane x 32-bit signed SIMD vector (512-bit).
    V16I32,
    /// 2-lane x 64-bit signed SIMD vector (128-bit).
    V2I64,
    V4I64,
    /// 4-lane x 32-bit float SIMD vector (128-bit: SSE/AVX/NEON).
    V4F32,
    /// 8-lane x 32-bit float SIMD vector (256-bit: AVX2/AVX-512, split on 128-bit targets).
    V8F32,
    /// 16-lane x 32-bit float SIMD vector (512-bit: AVX-512, split on narrower targets).
    V16F32,
    /// 2-lane x 64-bit float SIMD vector (128-bit).
    V2F64,
    /// 4-lane x 64-bit float SIMD vector (256-bit).
    V4F64,
    /// Scalable 16*vscale x 8-bit unsigned SIMD vector (ARM SVE / RISC-V RVV).
    NxV16U8,
    /// Scalable 8*vscale x 16-bit signed SIMD vector.
    NxV8I16,
    /// Scalable 8*vscale x 16-bit unsigned SIMD vector.
    NxV8U16,
    /// Scalable 4*vscale x 32-bit signed SIMD vector.
    NxV4I32,
    /// Scalable 2*vscale x 64-bit signed SIMD vector.
    NxV2I64,
    /// Scalable 4*vscale x 32-bit float SIMD vector.
    NxV4F32,
    /// Scalable 2*vscale x 64-bit float SIMD vector.
    NxV2F64,
    /// High-level Struct-of-Arrays table handle (lowered to columnar buffers by `bedrock-opt`).
    Soa(SoaId),
    /// High-level lazy data stream (fused & lowered to zero-allocation loops by `bedrock-opt`).
    Stream(StreamElem),
    /// High-level lexical scoped arena handle (escape-checked by `verify_module`, lowered by `bedrock-opt`).
    Region,
}

impl Type {
    pub fn is_int(self) -> bool {
        matches!(
            self,
            Type::I8
                | Type::U8
                | Type::I16
                | Type::U16
                | Type::I32
                | Type::U32
                | Type::I64
                | Type::U64
                | Type::I128
                | Type::U128
        )
    }

    pub fn is_float(self) -> bool {
        matches!(self, Type::F32 | Type::F64)
    }

    pub fn is_int_or_ptr(self) -> bool {
        self.is_int() || self == Type::Ptr
    }

    pub fn is_scalable_vec(self) -> bool {
        matches!(
            self,
            Type::NxV16U8
                | Type::NxV8I16
                | Type::NxV8U16
                | Type::NxV4I32
                | Type::NxV2I64
                | Type::NxV4F32
                | Type::NxV2F64
        )
    }

    pub fn is_fixed_vec(self) -> bool {
        self.is_vec() && !self.is_scalable_vec()
    }

    pub fn is_int_vec(self) -> bool {
        matches!(
            self,
            Type::V16U8
                | Type::V32U8
                | Type::V64U8
                | Type::V8I16
                | Type::V8U16
                | Type::V4I32
                | Type::V8I32
                | Type::V16I32
                | Type::V2I64
                | Type::V4I64
                | Type::NxV16U8
                | Type::NxV8I16
                | Type::NxV8U16
                | Type::NxV4I32
                | Type::NxV2I64
        )
    }

    /// Returns the matching-width integer mask vector type produced by SIMD `fcmp`.
    pub fn float_vec_mask(self) -> Option<Type> {
        match self {
            Type::V4F32 => Some(Type::V4I32),
            Type::V8F32 => Some(Type::V8I32),
            Type::V16F32 => Some(Type::V16I32),
            Type::V2F64 => Some(Type::V2I64),
            Type::V4F64 => Some(Type::V4I64),
            Type::NxV4F32 => Some(Type::NxV4I32),
            Type::NxV2F64 => Some(Type::NxV2I64),
            _ => None,
        }
    }

    pub fn is_float_vec(self) -> bool {
        matches!(
            self,
            Type::V4F32
                | Type::V8F32
                | Type::V16F32
                | Type::V2F64
                | Type::V4F64
                | Type::NxV4F32
                | Type::NxV2F64
        )
    }

    pub fn is_float_or_float_vec(self) -> bool {
        self.is_float() || self.is_float_vec()
    }

    pub fn is_vec(self) -> bool {
        self.is_int_vec() || self.is_float_vec()
    }

    pub fn vec_elem(self) -> Option<Type> {
        match self {
            Type::V16U8 | Type::V32U8 | Type::V64U8 | Type::NxV16U8 => Some(Type::U8),
            Type::V8I16 | Type::NxV8I16 => Some(Type::I16),
            Type::V8U16 | Type::NxV8U16 => Some(Type::U16),
            Type::V4I32 | Type::V8I32 | Type::V16I32 | Type::NxV4I32 => Some(Type::I32),
            Type::V2I64 | Type::V4I64 | Type::NxV2I64 => Some(Type::I64),
            Type::V4F32 | Type::V8F32 | Type::V16F32 | Type::NxV4F32 => Some(Type::F32),
            Type::V2F64 | Type::V4F64 | Type::NxV2F64 => Some(Type::F64),
            _ => None,
        }
    }

    /// Returns the exact lane count for fixed-width SIMD vectors (`None` for scalable vectors).
    pub fn vec_lanes(self) -> Option<u32> {
        match self {
            Type::V2I64 | Type::V2F64 => Some(2),
            Type::V4I32 | Type::V4I64 | Type::V4F32 | Type::V4F64 => Some(4),
            Type::V8I16 | Type::V8U16 | Type::V8I32 | Type::V8F32 => Some(8),
            Type::V16U8 | Type::V16I32 | Type::V16F32 => Some(16),
            Type::V32U8 => Some(32),
            Type::V64U8 => Some(64),
            _ => None,
        }
    }

    /// Returns the lane count for fixed vectors or the minimum (`vscale=1`) lane count for scalable vectors.
    pub fn vec_min_lanes(self) -> Option<u32> {
        self.vec_lanes().or(match self {
            Type::NxV2I64 | Type::NxV2F64 => Some(2),
            Type::NxV4I32 | Type::NxV4F32 => Some(4),
            Type::NxV8I16 | Type::NxV8U16 => Some(8),
            Type::NxV16U8 => Some(16),
            _ => None,
        })
    }

    pub fn bitmask_type(self) -> Option<Type> {
        match self {
            Type::V16U8
            | Type::V32U8
            | Type::V8I16
            | Type::V8U16
            | Type::V4I32
            | Type::V8I32
            | Type::V16I32
            | Type::V2I64
            | Type::V4I64 => Some(Type::I32),
            Type::V64U8 => Some(Type::U64),
            _ => None,
        }
    }

    pub fn stream_elem(self) -> Option<Type> {
        match self {
            Type::Stream(e) => Some(e.to_type()),
            _ => None,
        }
    }

    pub fn is_value_type(self) -> bool {
        self != Type::Void
    }

    pub fn bit_width(self) -> Option<u32> {
        match self {
            Type::Bool => Some(1),
            _ => self.byte_size().map(|b| b * 8),
        }
    }

    pub fn byte_size(self) -> Option<u32> {
        match self {
            Type::Void
            | Type::Stream(_)
            | Type::Region
            | Type::NxV16U8
            | Type::NxV8I16
            | Type::NxV8U16
            | Type::NxV4I32
            | Type::NxV2I64
            | Type::NxV4F32
            | Type::NxV2F64 => None,
            Type::Bool | Type::I8 | Type::U8 => Some(1),
            Type::I16 | Type::U16 => Some(2),
            Type::I32 | Type::U32 | Type::F32 => Some(4),
            Type::I64 | Type::U64 | Type::F64 | Type::Ptr | Type::Soa(_) => Some(8),
            Type::I128
            | Type::U128
            | Type::V16U8
            | Type::V8I16
            | Type::V8U16
            | Type::V4I32
            | Type::V2I64
            | Type::V4F32
            | Type::V2F64 => Some(16),
            Type::V32U8 | Type::V8I32 | Type::V4I64 | Type::V8F32 | Type::V4F64 => Some(32),
            Type::V64U8 | Type::V16I32 | Type::V16F32 => Some(64),
        }
    }

    /// Returns `byte_size` for fixed-size types, or the minimum (`vscale=1`) byte size for scalable vectors.
    pub fn min_byte_size(self) -> Option<u32> {
        self.byte_size().or(if self.is_scalable_vec() {
            Some(16)
        } else {
            None
        })
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Void => f.write_str("void"),
            Type::Bool => f.write_str("bool"),
            Type::I8 => f.write_str("i8"),
            Type::U8 => f.write_str("u8"),
            Type::I16 => f.write_str("i16"),
            Type::U16 => f.write_str("u16"),
            Type::I32 => f.write_str("i32"),
            Type::U32 => f.write_str("u32"),
            Type::I64 => f.write_str("i64"),
            Type::U64 => f.write_str("u64"),
            Type::I128 => f.write_str("i128"),
            Type::U128 => f.write_str("u128"),
            Type::F32 => f.write_str("f32"),
            Type::F64 => f.write_str("f64"),
            Type::Ptr => f.write_str("ptr"),
            Type::V16U8 => f.write_str("v16u8"),
            Type::V32U8 => f.write_str("v32u8"),
            Type::V64U8 => f.write_str("v64u8"),
            Type::V8I16 => f.write_str("v8i16"),
            Type::V8U16 => f.write_str("v8u16"),
            Type::V4I32 => f.write_str("v4i32"),
            Type::V8I32 => f.write_str("v8i32"),
            Type::V16I32 => f.write_str("v16i32"),
            Type::V2I64 => f.write_str("v2i64"),
            Type::V4I64 => f.write_str("v4i64"),
            Type::V4F32 => f.write_str("v4f32"),
            Type::V8F32 => f.write_str("v8f32"),
            Type::V16F32 => f.write_str("v16f32"),
            Type::V2F64 => f.write_str("v2f64"),
            Type::V4F64 => f.write_str("v4f64"),
            Type::NxV16U8 => f.write_str("nxv16u8"),
            Type::NxV8I16 => f.write_str("nxv8i16"),
            Type::NxV8U16 => f.write_str("nxv8u16"),
            Type::NxV4I32 => f.write_str("nxv4i32"),
            Type::NxV2I64 => f.write_str("nxv2i64"),
            Type::NxV4F32 => f.write_str("nxv4f32"),
            Type::NxV2F64 => f.write_str("nxv2f64"),
            Type::Soa(id) => write!(f, "soa#{}", id.0),
            Type::Stream(elem) => write!(f, "stream<{elem}>"),
            Type::Region => f.write_str("region"),
        }
    }
}

/// Linkage/visibility for module-level static data globals.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DataLinkage {
    #[default]
    Local,
    Export,
    /// Weak/deduplicated (`linkonce_odr`) linkage for shared static data across modules (e.g., monomorphized vtables).
    LinkOnce,
    Extern,
}

/// Relocation target for a pointer-sized entry inside a static data initializer.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DataRelocTarget {
    Data(DataId),
    Func(FuncId),
    TailFunc(FuncId),
    Extern(ExternId),
}

/// Element inside a structured static data initializer (`.rodata` / `.data` / `.bss`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DataInit {
    /// Raw initialized bytes (string literals, packed scalar tables, etc.).
    Bytes(Vec<u8>),
    /// Zero-initialized byte region (`.bss` when used alone on a mutable global).
    Zero(u64),
    /// 8-byte pointer relocation to a static data symbol, function, or extern, plus byte addend.
    SymAddr {
        target: DataRelocTarget,
        addend: i64,
    },
}

/// Static read-only or writable global data (`.rodata` / `.data` / `.bss` / TLS), supporting
/// byte blobs, zero-init regions, explicit alignment, global visibility, thread-local storage, and pointer relocations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataDecl {
    pub name: String,
    /// Linker symbol name (`br_data_<name>` by default for `Local`, or exact C symbol for `Export`/`Extern`).
    pub symbol: String,
    pub linkage: DataLinkage,
    pub writable: bool,
    pub thread_local: bool,
    /// Address is not significant (`unnamed_addr`), allowing cross-module linker merging of identical constants.
    pub unnamed_addr: bool,
    pub align: u32,
    pub items: Vec<DataInit>,
}

impl DataDecl {
    pub fn default_symbol(name: &str, linkage: DataLinkage) -> String {
        match linkage {
            DataLinkage::Local => format!("br_data_{}", name.replace('.', "_")),
            DataLinkage::Export | DataLinkage::LinkOnce | DataLinkage::Extern => {
                name.replace('.', "_")
            }
        }
    }

    pub fn local_bytes(name: impl Into<String>, bytes: Vec<u8>, writable: bool) -> Self {
        let name = name.into();
        let symbol = Self::default_symbol(&name, DataLinkage::Local);
        Self {
            name,
            symbol,
            linkage: DataLinkage::Local,
            writable,
            thread_local: false,
            unnamed_addr: false,
            align: 1,
            items: vec![DataInit::Bytes(bytes)],
        }
    }
}

/// A field in a Struct-of-Arrays (`soa`) schema.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SoaField {
    pub name: String,
    pub ty: Type,
}

/// Module-level Struct-of-Arrays schema declaration, e.g. `soa @Users { age: u64, score: u64 }`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SoaSchema {
    pub name: String,
    pub fields: Vec<SoaField>,
}

impl SoaSchema {
    pub fn field_index(&self, name: &str) -> Option<usize> {
        self.fields.iter().position(|f| f.name == name)
    }
}

/// Integer & lane-wise SIMD binary arithmetic/bitwise operations.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum IntBinOp {
    Add,
    Sub,
    Mul,
    Sdiv,
    Udiv,
    Srem,
    Urem,
    And,
    Or,
    Xor,
    Shl,
    Ushr,
    Sshr,
    Rotl,
    Rotr,
}

impl IntBinOp {
    pub fn supports_vec(self) -> bool {
        matches!(
            self,
            IntBinOp::Add
                | IntBinOp::Sub
                | IntBinOp::Mul
                | IntBinOp::And
                | IntBinOp::Or
                | IntBinOp::Xor
        )
    }
}

impl fmt::Display for IntBinOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            IntBinOp::Add => "add",
            IntBinOp::Sub => "sub",
            IntBinOp::Mul => "mul",
            IntBinOp::Sdiv => "sdiv",
            IntBinOp::Udiv => "udiv",
            IntBinOp::Srem => "srem",
            IntBinOp::Urem => "urem",
            IntBinOp::And => "and",
            IntBinOp::Or => "or",
            IntBinOp::Xor => "xor",
            IntBinOp::Shl => "shl",
            IntBinOp::Ushr => "ushr",
            IntBinOp::Sshr => "sshr",
            IntBinOp::Rotl => "rotl",
            IntBinOp::Rotr => "rotr",
        };
        f.write_str(s)
    }
}

/// Checked / overflowing integer binary operations returning `(T, bool)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum OverflowOp {
    Sadd,
    Uadd,
    Ssub,
    Usub,
    Smul,
    Umul,
}

impl fmt::Display for OverflowOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            OverflowOp::Sadd => "sadd_overflow",
            OverflowOp::Uadd => "uadd_overflow",
            OverflowOp::Ssub => "ssub_overflow",
            OverflowOp::Usub => "usub_overflow",
            OverflowOp::Smul => "smul_overflow",
            OverflowOp::Umul => "umul_overflow",
        };
        f.write_str(s)
    }
}

/// Floating-point unary operations (`f32`, `f64`, and float SIMD vectors).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum FloatUnaryOp {
    Fneg,
    Fabs,
    Fsqrt,
}

impl fmt::Display for FloatUnaryOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            FloatUnaryOp::Fneg => "fneg",
            FloatUnaryOp::Fabs => "fabs",
            FloatUnaryOp::Fsqrt => "fsqrt",
        };
        f.write_str(s)
    }
}

/// Floating-point binary operations (`f32`, `f64`, and float SIMD vectors).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum FloatBinOp {
    Fadd,
    Fsub,
    Fmul,
    Fdiv,
    Fmin,
    Fmax,
}

impl fmt::Display for FloatBinOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            FloatBinOp::Fadd => "fadd",
            FloatBinOp::Fsub => "fsub",
            FloatBinOp::Fmul => "fmul",
            FloatBinOp::Fdiv => "fdiv",
            FloatBinOp::Fmin => "fmin",
            FloatBinOp::Fmax => "fmax",
        };
        f.write_str(s)
    }
}

/// Integer/pointer/SIMD-lane comparison predicates.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum IcmpOp {
    Eq,
    Ne,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ult,
    Ule,
    Ugt,
    Uge,
}

impl fmt::Display for IcmpOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            IcmpOp::Eq => "eq",
            IcmpOp::Ne => "ne",
            IcmpOp::Slt => "slt",
            IcmpOp::Sle => "sle",
            IcmpOp::Sgt => "sgt",
            IcmpOp::Sge => "sge",
            IcmpOp::Ult => "ult",
            IcmpOp::Ule => "ule",
            IcmpOp::Ugt => "ugt",
            IcmpOp::Uge => "uge",
        };
        f.write_str(s)
    }
}

/// Half-precision (`f16` / `bf16`) bit-pattern (`u16`) <-> `f32` conversions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum HalfConvertOp {
    F16ToF32,
    F32ToF16,
    Bf16ToF32,
    F32ToBf16,
}

impl fmt::Display for HalfConvertOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            HalfConvertOp::F16ToF32 => "f16_to_f32",
            HalfConvertOp::F32ToF16 => "f32_to_f16",
            HalfConvertOp::Bf16ToF32 => "bf16_to_f32",
            HalfConvertOp::F32ToBf16 => "f32_to_bf16",
        };
        f.write_str(s)
    }
}

/// Floating-point comparison predicates (ordered, except `Ne` which is unordered `!=`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum FcmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl fmt::Display for FcmpOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            FcmpOp::Eq => "eq",
            FcmpOp::Ne => "ne",
            FcmpOp::Lt => "lt",
            FcmpOp::Le => "le",
            FcmpOp::Gt => "gt",
            FcmpOp::Ge => "ge",
        };
        f.write_str(s)
    }
}

/// An SSA instruction inside a basic block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Inst {
    /// `%dst = iconst <ty> <val>` (valid for bool, int, ptr)
    IConst { dst: ValueId, ty: Type, value: i128 },
    /// `%dst = fconst <f32|f64> <val>` (stored as canonical IEEE-754 bits: f32 in low 32 bits, f64 in 64 bits)
    FConst { dst: ValueId, ty: Type, bits: u64 },
    /// `%dst = <op> %lhs, %rhs` (matching scalar int or SIMD vector types)
    IntBin {
        dst: ValueId,
        op: IntBinOp,
        lhs: ValueId,
        rhs: ValueId,
        flags: IntFlags,
    },
    /// `%res, %ovf = <sadd|uadd|ssub|usub|smul|umul>_overflow %lhs, %rhs` -> `(T, bool)`
    IntOverflow {
        dsts: [ValueId; 2],
        op: OverflowOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// `%dst = <fneg|fabs|fsqrt> [fmf...] %val` (supports `f32`, `f64`, and float SIMD vectors)
    FloatUnary {
        dst: ValueId,
        op: FloatUnaryOp,
        val: ValueId,
        fmf: FastMathFlags,
    },
    /// `%dst = <fadd|fsub|fmul|fdiv|fmin|fmax> [fmf...] %lhs, %rhs` (supports `f32`, `f64`, and float SIMD vectors)
    FloatBin {
        dst: ValueId,
        op: FloatBinOp,
        lhs: ValueId,
        rhs: ValueId,
        fmf: FastMathFlags,
    },
    /// `%dst = fma [fmf...] %a, %b, %c` (`a * b + c`; supports `f32`, `f64`, and float SIMD vectors)
    Fma {
        dst: ValueId,
        a: ValueId,
        b: ValueId,
        c: ValueId,
        fmf: FastMathFlags,
    },
    /// `%dst = bf16_dot %acc, %a, %b`
    /// Pairwise bfloat16 dot-product accumulating into `f32` lanes:
    /// `dst[i] = acc[i] + f32(a[2i]) * f32(b[2i]) + f32(a[2i+1]) * f32(b[2i+1])`.
    /// Supports `(v16f32, v64u8, v64u8)`, `(v8f32, v32u8, v32u8)`, and `(v4f32, v16u8, v16u8)`.
    /// Lowers to hardware `vdpbf16ps` (x86 AVX-512 BF16) or `bfdot` (ARMv8.6-BF16) when the
    /// target enables it, and to a portable `bfloat` `fpext` + `fma` fallback everywhere else.
    Bf16Dot {
        dst: ValueId,
        acc: ValueId,
        a: ValueId,
        b: ValueId,
    },
    /// `%dst = vreduce_add [fmf...] %vec` (horizontal sum of SIMD vector)
    VReduceAdd {
        dst: ValueId,
        val: ValueId,
        fmf: FastMathFlags,
    },
    /// `%dst = <f16_to_f32|f32_to_f16|bf16_to_f32|f32_to_bf16> %val` (`u16` <-> `f32`)
    HalfConvert {
        dst: ValueId,
        op: HalfConvertOp,
        val: ValueId,
    },
    /// `trap_if %cond, "msg" [@loc("file":line:col)]` (aborts with diagnostic if `%cond` is true)
    TrapIf {
        cond: ValueId,
        message: String,
        loc: Option<SourceLoc>,
    },
    /// `assume %cond` (optimization assumption lowered to `@llvm.assume`; `%cond == false` is UB)
    Assume { cond: ValueId },
    /// `%dst = vscale <i32|u32|i64|u64>` (runtime hardware scalable-vector multiplier `@llvm.vscale`)
    VScale { dst: ValueId, ty: Type },
    /// `[%d0, ... = ] asm [sideeffect] [alignstack] [inteldialect] "tpl", "cons" (%args...) [-> RetTy]`
    InlineAsm {
        dsts: Vec<ValueId>,
        template: String,
        constraints: String,
        args: Vec<ValueId>,
        ret_tys: Vec<Type>,
        side_effects: bool,
        align_stack: bool,
        intel_dialect: bool,
    },
    /// `%dst = icmp <pred> %lhs, %rhs` -> `bool` (scalar) or same vector mask type (SIMD)
    Icmp {
        dst: ValueId,
        op: IcmpOp,
        lhs: ValueId,
        rhs: ValueId,
    },
    /// `%dst = fcmp [fmf...] <pred> %lhs, %rhs` -> `bool` (or SIMD int mask vector)
    Fcmp {
        dst: ValueId,
        op: FcmpOp,
        lhs: ValueId,
        rhs: ValueId,
        fmf: FastMathFlags,
    },
    /// `%dst = select %cond, %then_val, %else_val`
    Select {
        dst: ValueId,
        cond: ValueId,
        then_val: ValueId,
        else_val: ValueId,
    },
    /// `%dst = zext <to_ty> %val` (widens unsigned/bool integer)
    Zext {
        dst: ValueId,
        ty: Type,
        val: ValueId,
    },
    /// `%dst = sext <to_ty> %val` (widens signed integer)
    Sext {
        dst: ValueId,
        ty: Type,
        val: ValueId,
    },
    /// `%dst = trunc <to_ty> %val` (narrows integer)
    Trunc {
        dst: ValueId,
        ty: Type,
        val: ValueId,
    },
    /// `%dst = sitofp|uitofp <f32|f64> %val`
    IntToFloat {
        dst: ValueId,
        ty: Type,
        val: ValueId,
        signed: bool,
    },
    /// `%dst = fptosi|fptoui <int_ty> %val`
    FloatToInt {
        dst: ValueId,
        ty: Type,
        val: ValueId,
        signed: bool,
    },
    /// `%dst = fpext <to_ty> %val` (widens floating-point scalar/vector, e.g. `f32` -> `f64`, `v4f32` -> `v4f64`)
    FpExt {
        dst: ValueId,
        ty: Type,
        val: ValueId,
    },
    /// `%dst = fptrunc <to_ty> %val` (narrows floating-point scalar/vector, e.g. `f64` -> `f32`, `v4f64` -> `v4f32`)
    FpTrunc {
        dst: ValueId,
        ty: Type,
        val: ValueId,
    },
    /// `%dst = bitcast <to_ty> %val` (same-width bitwise reinterpret between non-ptr/non-bool value types)
    Bitcast {
        dst: ValueId,
        ty: Type,
        val: ValueId,
    },
    /// `%dst = ptr_to_int <u64|i64> %val`
    PtrToInt {
        dst: ValueId,
        ty: Type,
        val: ValueId,
    },
    /// `%dst = int_to_ptr %val` (`u64`/`i64` -> `ptr`)
    IntToPtr { dst: ValueId, val: ValueId },
    /// `%dst = bswap %val` (byte-swap `i16`/`u16`/`i32`/`u32`/`i64`/`u64`)
    Bswap { dst: ValueId, val: ValueId },
    /// `%dst = vsplat <vec_ty> %scalar` (broadcasts a scalar to every SIMD lane)
    VSplat {
        dst: ValueId,
        ty: Type,
        val: ValueId,
    },
    /// `%dst = vbitmask %vec` (extracts MSB of each SIMD lane into an `i32`/`u64` bitmask)
    VBitmask { dst: ValueId, val: ValueId },
    /// `%dst = vextract %vec, <lane>` (extracts scalar lane `lane` from SIMD vector)
    VExtract {
        dst: ValueId,
        vec: ValueId,
        lane: u32,
    },
    /// `%dst = vinsert %vec, %val, <lane>` (replaces lane `lane` in SIMD vector)
    VInsert {
        dst: ValueId,
        vec: ValueId,
        val: ValueId,
        lane: u32,
    },
    /// `%dst = vshuffle %a, %b, [i0, i1, ...]` (constant lane permutation across two matching vectors)
    VShuffle {
        dst: ValueId,
        a: ValueId,
        b: ValueId,
        lanes: Vec<u32>,
    },
    /// `%dst = vselect %mask, %then_val, %else_val` (per-lane select via int-vector MSB mask)
    VSelect {
        dst: ValueId,
        mask: ValueId,
        then_val: ValueId,
        else_val: ValueId,
    },
    /// `%dst = popcnt %val` (hardware population count of set bits in `i32`/`i64`/`u64`)
    Popcnt { dst: ValueId, val: ValueId },
    /// `%dst = ctz %val` (hardware count trailing zeros in `i32`/`i64`/`u64`; returns bitwidth if 0)
    Ctz { dst: ValueId, val: ValueId },
    /// `%dst = clz %val` (hardware count leading zeros in `i32`/`i64`/`u64`; returns bitwidth if 0)
    Clz { dst: ValueId, val: ValueId },
    /// `%dst = stack_alloc <size>, align <align>` -> `ptr`
    StackAlloc { dst: ValueId, size: u32, align: u32 },
    /// `%dst = data_addr @sym` -> `ptr`
    DataAddr { dst: ValueId, data: DataId },
    /// `%dst = func_addr @fn` -> `ptr` (C-ABI `fn` or `extern fn`; for `call_indirect` / callbacks)
    FuncAddr { dst: ValueId, callee: Callee },
    /// `%dst = tail_func_addr @fn` -> `ptr` (`tail fn` only; for `tail_call_indirect`)
    TailFuncAddr { dst: ValueId, func: FuncId },
    /// `%dst = ptr_add %base, %offset` (base: ptr, offset: u64/i64 -> ptr)
    PtrAdd {
        dst: ValueId,
        base: ValueId,
        offset: ValueId,
        inbounds: bool,
    },
    /// `%dst = load <ty> %addr [region=N, readonly]`
    Load {
        dst: ValueId,
        ty: Type,
        addr: ValueId,
        attrs: MemAttrs,
    },
    /// `store <ty> %addr, %val [region=N]`
    Store {
        ty: Type,
        addr: ValueId,
        val: ValueId,
        attrs: MemAttrs,
    },
    /// `memcpy %dst, %src, %len` (non-overlapping byte copy: `(ptr, ptr, u64)`)
    Memcpy {
        dst: ValueId,
        src: ValueId,
        len: ValueId,
    },
    /// `memmove %dst, %src, %len` (overlapping-safe byte copy: `(ptr, ptr, u64)`)
    Memmove {
        dst: ValueId,
        src: ValueId,
        len: ValueId,
    },
    /// `memset %dst, %val, %len` (fill bytes: `(ptr, u8, u64)`)
    Memset {
        dst: ValueId,
        val: ValueId,
        len: ValueId,
    },
    /// `%cmp = memcmp %lhs, %rhs, %len` (lexicographical byte compare: `(ptr, ptr, u64) -> i32`)
    Memcmp {
        dst: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        len: ValueId,
    },
    /// `%eq = memeq %lhs, %rhs, %len` (byte-slice equality: `(ptr, ptr, u64) -> bool`)
    Memeq {
        dst: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        len: ValueId,
    },
    /// `%dst = atomic_load <ty> %addr, <order>`
    AtomicLoad {
        dst: ValueId,
        ty: Type,
        addr: ValueId,
        order: MemOrder,
    },
    /// `atomic_store <ty> %addr, %val, <order>`
    AtomicStore {
        ty: Type,
        addr: ValueId,
        val: ValueId,
        order: MemOrder,
    },
    /// `%old = atomic_rmw <op> %addr, %val, <order>`
    AtomicRmw {
        dst: ValueId,
        op: AtomicRmwOp,
        addr: ValueId,
        val: ValueId,
        order: MemOrder,
    },
    /// `%old, %ok = atomic_cmpxchg %addr, %expected, %desired, <success>, <failure>`
    AtomicCmpxchg {
        dsts: [ValueId; 2],
        addr: ValueId,
        expected: ValueId,
        desired: ValueId,
        success: MemOrder,
        failure: MemOrder,
    },
    /// `fence <order>`
    Fence { order: MemOrder },
    /// `[%d0, %d1 = ] call @callee(%args...)`
    Call {
        dsts: Vec<ValueId>,
        callee: Callee,
        args: Vec<ValueId>,
        /// Optional per-call-site C-ABI attributes for variadic arguments (e.g., `byval(size, align)`).
        /// Empty means no extra call-site attributes beyond the callee declaration's `param_attrs`.
        arg_attrs: Vec<Option<ParamAttr>>,
    },
    /// `[%d0 = ] call_indirect %fp(%args...) : (T0, T1) -> R`
    CallIndirect {
        dsts: Vec<ValueId>,
        callee_ptr: ValueId,
        param_tys: Vec<Type>,
        param_attrs: Vec<Option<ParamAttr>>,
        ret_tys: Vec<Type>,
        args: Vec<ValueId>,
    },
    /// High-IR: `%dst = soa_alloc @Schema, %count [, %alloc_fn]`
    /// Optional `allocator` is a C-ABI function pointer `(u64 /*align*/, u64 /*size*/) -> ptr`
    /// (falling back to libc `aligned_alloc` if omitted or null at runtime).
    SoaAlloc {
        dst: ValueId,
        schema: SoaId,
        count: ValueId,
        allocator: Option<ValueId>,
    },
    /// High-IR: `soa_free %table [, %free_fn]`
    /// Optional `deallocator` is a C-ABI function pointer `(ptr) -> void`
    /// (falling back to libc `free` if omitted or null at runtime).
    SoaFree {
        table: ValueId,
        deallocator: Option<ValueId>,
    },
    /// High-IR: `%dst = soa_load @Schema.field %table, %idx`
    SoaLoad {
        dst: ValueId,
        schema: SoaId,
        field: u32,
        table: ValueId,
        index: ValueId,
    },
    /// High-IR: `soa_store @Schema.field %table, %idx, %val`
    SoaStore {
        schema: SoaId,
        field: u32,
        table: ValueId,
        index: ValueId,
        val: ValueId,
    },
    /// High-IR Pipeline Producer: `%dst = stream_slice <elem_ty> %base, %len [region=N, align=A]`
    StreamSlice {
        dst: ValueId,
        elem: StreamElem,
        base: ValueId,
        len: ValueId,
        alias_region: Option<u32>,
        /// Optional guaranteed byte alignment of `%base` (must be a non-zero power of two).
        align: Option<u32>,
    },
    /// High-IR Pipeline Producer: `%dst = stream_soa @Schema.field %table, %len`
    StreamSoa {
        dst: ValueId,
        schema: SoaId,
        field: u32,
        table: ValueId,
        len: ValueId,
    },
    /// High-IR Pipeline Producer: `%dst = stream_range %start, %end` -> `stream<u64>`
    StreamRange {
        dst: ValueId,
        start: ValueId,
        end: ValueId,
    },
    /// High-IR Pipeline Transform: `%dst = stream_map %stream, @fn[(%env...)]`
    StreamMap {
        dst: ValueId,
        stream: ValueId,
        func: FuncId,
        env: Vec<ValueId>,
    },
    /// High-IR Pipeline Transform: `%dst = stream_filter %stream, @pred[(%env...)]`
    StreamFilter {
        dst: ValueId,
        stream: ValueId,
        pred: FuncId,
        env: Vec<ValueId>,
    },
    /// High-IR Pipeline Sink: `%dst = stream_reduce %stream, %init, @step[(%env...)]`
    StreamReduce {
        dst: ValueId,
        stream: ValueId,
        init: ValueId,
        func: FuncId,
        env: Vec<ValueId>,
    },
    /// High-IR Pipeline Sink: `%dst = stream_count_eq %stream, %needle` -> `u64`
    StreamCountEq {
        dst: ValueId,
        stream: ValueId,
        needle: ValueId,
    },
    /// High-IR Pipeline Sink: `%dst = stream_find_eq %stream, %needle` -> `u64`
    /// Returns index of first matching element, or `len` if not found (auto-SIMD + `ctz` on `u8` slices!).
    StreamFindEq {
        dst: ValueId,
        stream: ValueId,
        needle: ValueId,
    },
    /// High-IR Pipeline Sink: `%dst = stream_find_any %stream, %n0, %n1 [, %n2 [, %n3]]` -> `u64`
    /// Returns index of first element matching any of 2..=4 needles, or `len` if not found (auto-SIMD + `ctz`).
    StreamFindAny {
        dst: ValueId,
        stream: ValueId,
        needles: Vec<ValueId>,
    },
    /// High-IR Scoped Region: `%r = region_enter[(%alloc_fn, %free_fn)]` -> `region`
    /// Optional `allocator` is a C-ABI function pointer `(u64 /*align*/, u64 /*size*/) -> ptr`
    /// and optional `deallocator` is `(ptr) -> void` (falling back to libc `malloc`/`free` if omitted or null).
    RegionEnter {
        dst: ValueId,
        allocator: Option<ValueId>,
        deallocator: Option<ValueId>,
    },
    /// High-IR Scoped Region: `%p = region_alloc %r, %size, align <align>` -> `ptr`
    RegionAlloc {
        dst: ValueId,
        region: ValueId,
        size: ValueId,
        align: u32,
    },
    /// High-IR Scoped Region: `region_exit %r`
    RegionExit { region: ValueId },
}

impl Inst {
    /// Returns all SSA `ValueId`s defined by this instruction (0, 1, or N for multi-value calls).
    pub fn results(&self) -> &[ValueId] {
        match self {
            Inst::IConst { dst, .. }
            | Inst::FConst { dst, .. }
            | Inst::IntBin { dst, .. }
            | Inst::FloatUnary { dst, .. }
            | Inst::FloatBin { dst, .. }
            | Inst::Fma { dst, .. }
            | Inst::Bf16Dot { dst, .. }
            | Inst::VReduceAdd { dst, .. }
            | Inst::HalfConvert { dst, .. }
            | Inst::Icmp { dst, .. }
            | Inst::Fcmp { dst, .. }
            | Inst::Select { dst, .. }
            | Inst::Zext { dst, .. }
            | Inst::Sext { dst, .. }
            | Inst::Trunc { dst, .. }
            | Inst::IntToFloat { dst, .. }
            | Inst::FloatToInt { dst, .. }
            | Inst::FpExt { dst, .. }
            | Inst::FpTrunc { dst, .. }
            | Inst::Bitcast { dst, .. }
            | Inst::PtrToInt { dst, .. }
            | Inst::IntToPtr { dst, .. }
            | Inst::Bswap { dst, .. }
            | Inst::VSplat { dst, .. }
            | Inst::VBitmask { dst, .. }
            | Inst::VExtract { dst, .. }
            | Inst::VInsert { dst, .. }
            | Inst::VShuffle { dst, .. }
            | Inst::VSelect { dst, .. }
            | Inst::Popcnt { dst, .. }
            | Inst::Ctz { dst, .. }
            | Inst::Clz { dst, .. }
            | Inst::StackAlloc { dst, .. }
            | Inst::DataAddr { dst, .. }
            | Inst::FuncAddr { dst, .. }
            | Inst::TailFuncAddr { dst, .. }
            | Inst::PtrAdd { dst, .. }
            | Inst::Load { dst, .. }
            | Inst::AtomicLoad { dst, .. }
            | Inst::AtomicRmw { dst, .. }
            | Inst::SoaAlloc { dst, .. }
            | Inst::SoaLoad { dst, .. }
            | Inst::StreamSlice { dst, .. }
            | Inst::StreamSoa { dst, .. }
            | Inst::StreamRange { dst, .. }
            | Inst::StreamMap { dst, .. }
            | Inst::StreamFilter { dst, .. }
            | Inst::StreamReduce { dst, .. }
            | Inst::Memcmp { dst, .. }
            | Inst::Memeq { dst, .. }
            | Inst::StreamCountEq { dst, .. }
            | Inst::StreamFindEq { dst, .. }
            | Inst::StreamFindAny { dst, .. }
            | Inst::RegionEnter { dst, .. }
            | Inst::RegionAlloc { dst, .. }
            | Inst::VScale { dst, .. } => std::slice::from_ref(dst),
            Inst::Store { .. }
            | Inst::Memcpy { .. }
            | Inst::Memmove { .. }
            | Inst::Memset { .. }
            | Inst::AtomicStore { .. }
            | Inst::Fence { .. }
            | Inst::SoaFree { .. }
            | Inst::SoaStore { .. }
            | Inst::RegionExit { .. }
            | Inst::TrapIf { .. }
            | Inst::Assume { .. } => &[],
            Inst::IntOverflow { dsts, .. } | Inst::AtomicCmpxchg { dsts, .. } => dsts.as_slice(),
            Inst::Call { dsts, .. }
            | Inst::CallIndirect { dsts, .. }
            | Inst::InlineAsm { dsts, .. } => dsts.as_slice(),
        }
    }

    pub fn result(&self) -> Option<ValueId> {
        self.results().first().copied()
    }

    /// Visits every SSA `ValueId` read (used) by this instruction.
    pub fn visit_uses(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Inst::IConst { .. }
            | Inst::FConst { .. }
            | Inst::StackAlloc { .. }
            | Inst::DataAddr { .. }
            | Inst::FuncAddr { .. }
            | Inst::TailFuncAddr { .. }
            | Inst::VScale { .. } => {}
            Inst::RegionEnter {
                allocator,
                deallocator,
                ..
            } => {
                if let Some(a) = allocator {
                    f(*a);
                }
                if let Some(d) = deallocator {
                    f(*d);
                }
            }
            Inst::IntBin { lhs, rhs, .. }
            | Inst::IntOverflow { lhs, rhs, .. }
            | Inst::FloatBin { lhs, rhs, .. }
            | Inst::Icmp { lhs, rhs, .. }
            | Inst::Fcmp { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            Inst::Fma { a, b, c, .. } => {
                f(*a);
                f(*b);
                f(*c);
            }
            Inst::Bf16Dot { acc, a, b, .. } => {
                f(*acc);
                f(*a);
                f(*b);
            }
            Inst::FloatUnary { val, .. }
            | Inst::VReduceAdd { val, .. }
            | Inst::HalfConvert { val, .. } => f(*val),
            Inst::TrapIf { cond, .. } | Inst::Assume { cond } => f(*cond),
            Inst::InlineAsm { args, .. } => {
                for &a in args {
                    f(a);
                }
            }
            Inst::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                f(*cond);
                f(*then_val);
                f(*else_val);
            }
            Inst::Zext { val, .. }
            | Inst::Sext { val, .. }
            | Inst::Trunc { val, .. }
            | Inst::IntToFloat { val, .. }
            | Inst::FloatToInt { val, .. }
            | Inst::FpExt { val, .. }
            | Inst::FpTrunc { val, .. }
            | Inst::Bitcast { val, .. }
            | Inst::PtrToInt { val, .. }
            | Inst::IntToPtr { val, .. }
            | Inst::Bswap { val, .. }
            | Inst::VSplat { val, .. }
            | Inst::VBitmask { val, .. }
            | Inst::VExtract { vec: val, .. }
            | Inst::Popcnt { val, .. }
            | Inst::Ctz { val, .. }
            | Inst::Clz { val, .. } => f(*val),
            Inst::VInsert { vec, val, .. } => {
                f(*vec);
                f(*val);
            }
            Inst::VShuffle { a, b, .. } => {
                f(*a);
                f(*b);
            }
            Inst::VSelect {
                mask,
                then_val,
                else_val,
                ..
            } => {
                f(*mask);
                f(*then_val);
                f(*else_val);
            }
            Inst::PtrAdd { base, offset, .. } => {
                f(*base);
                f(*offset);
            }
            Inst::Load { addr, .. } => f(*addr),
            Inst::Store { addr, val, .. } => {
                f(*addr);
                f(*val);
            }
            Inst::Memcpy { dst, src, len } | Inst::Memmove { dst, src, len } => {
                f(*dst);
                f(*src);
                f(*len);
            }
            Inst::Memset { dst, val, len } => {
                f(*dst);
                f(*val);
                f(*len);
            }
            Inst::Memcmp { lhs, rhs, len, .. } | Inst::Memeq { lhs, rhs, len, .. } => {
                f(*lhs);
                f(*rhs);
                f(*len);
            }
            Inst::AtomicLoad { addr, .. } => f(*addr),
            Inst::AtomicStore { addr, val, .. } | Inst::AtomicRmw { addr, val, .. } => {
                f(*addr);
                f(*val);
            }
            Inst::AtomicCmpxchg {
                addr,
                expected,
                desired,
                ..
            } => {
                f(*addr);
                f(*expected);
                f(*desired);
            }
            Inst::Fence { .. } => {}
            Inst::Call { args, .. } => {
                for &a in args {
                    f(a);
                }
            }
            Inst::CallIndirect {
                callee_ptr, args, ..
            } => {
                f(*callee_ptr);
                for &a in args {
                    f(a);
                }
            }
            Inst::SoaAlloc {
                count, allocator, ..
            } => {
                f(*count);
                if let Some(a) = allocator {
                    f(*a);
                }
            }
            Inst::SoaFree { table, deallocator } => {
                f(*table);
                if let Some(d) = deallocator {
                    f(*d);
                }
            }
            Inst::SoaLoad { table, index, .. } => {
                f(*table);
                f(*index);
            }
            Inst::SoaStore {
                table, index, val, ..
            } => {
                f(*table);
                f(*index);
                f(*val);
            }
            Inst::StreamSlice { base, len, .. } => {
                f(*base);
                f(*len);
            }
            Inst::StreamSoa { table, len, .. } => {
                f(*table);
                f(*len);
            }
            Inst::StreamRange { start, end, .. } => {
                f(*start);
                f(*end);
            }
            Inst::StreamMap { stream, env, .. } | Inst::StreamFilter { stream, env, .. } => {
                f(*stream);
                for &e in env {
                    f(e);
                }
            }
            Inst::StreamReduce {
                stream, init, env, ..
            } => {
                f(*stream);
                f(*init);
                for &e in env {
                    f(e);
                }
            }
            Inst::StreamCountEq { stream, needle, .. }
            | Inst::StreamFindEq { stream, needle, .. } => {
                f(*stream);
                f(*needle);
            }
            Inst::StreamFindAny {
                stream, needles, ..
            } => {
                f(*stream);
                for n in needles {
                    f(*n);
                }
            }
            Inst::RegionAlloc { region, size, .. } => {
                f(*region);
                f(*size);
            }
            Inst::RegionExit { region } => f(*region),
        }
    }

    /// Mutably visits every SSA `ValueId` read (used) by this instruction.
    pub fn visit_uses_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Inst::IConst { .. }
            | Inst::FConst { .. }
            | Inst::StackAlloc { .. }
            | Inst::DataAddr { .. }
            | Inst::FuncAddr { .. }
            | Inst::TailFuncAddr { .. }
            | Inst::VScale { .. } => {}
            Inst::RegionEnter {
                allocator,
                deallocator,
                ..
            } => {
                if let Some(a) = allocator {
                    f(a);
                }
                if let Some(d) = deallocator {
                    f(d);
                }
            }
            Inst::IntBin { lhs, rhs, .. }
            | Inst::IntOverflow { lhs, rhs, .. }
            | Inst::FloatBin { lhs, rhs, .. }
            | Inst::Icmp { lhs, rhs, .. }
            | Inst::Fcmp { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            Inst::Fma { a, b, c, .. } => {
                f(a);
                f(b);
                f(c);
            }
            Inst::Bf16Dot { acc, a, b, .. } => {
                f(acc);
                f(a);
                f(b);
            }
            Inst::FloatUnary { val, .. }
            | Inst::VReduceAdd { val, .. }
            | Inst::HalfConvert { val, .. } => f(val),
            Inst::TrapIf { cond, .. } | Inst::Assume { cond } => f(cond),
            Inst::InlineAsm { args, .. } => {
                for a in args {
                    f(a);
                }
            }
            Inst::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                f(cond);
                f(then_val);
                f(else_val);
            }
            Inst::Zext { val, .. }
            | Inst::Sext { val, .. }
            | Inst::Trunc { val, .. }
            | Inst::IntToFloat { val, .. }
            | Inst::FloatToInt { val, .. }
            | Inst::FpExt { val, .. }
            | Inst::FpTrunc { val, .. }
            | Inst::Bitcast { val, .. }
            | Inst::PtrToInt { val, .. }
            | Inst::IntToPtr { val, .. }
            | Inst::Bswap { val, .. }
            | Inst::VSplat { val, .. }
            | Inst::VBitmask { val, .. }
            | Inst::VExtract { vec: val, .. }
            | Inst::Popcnt { val, .. }
            | Inst::Ctz { val, .. }
            | Inst::Clz { val, .. } => f(val),
            Inst::VInsert { vec, val, .. } => {
                f(vec);
                f(val);
            }
            Inst::VShuffle { a, b, .. } => {
                f(a);
                f(b);
            }
            Inst::VSelect {
                mask,
                then_val,
                else_val,
                ..
            } => {
                f(mask);
                f(then_val);
                f(else_val);
            }
            Inst::PtrAdd { base, offset, .. } => {
                f(base);
                f(offset);
            }
            Inst::Load { addr, .. } => f(addr),
            Inst::Store { addr, val, .. } => {
                f(addr);
                f(val);
            }
            Inst::Memcpy { dst, src, len } | Inst::Memmove { dst, src, len } => {
                f(dst);
                f(src);
                f(len);
            }
            Inst::Memset { dst, val, len } => {
                f(dst);
                f(val);
                f(len);
            }
            Inst::Memcmp { lhs, rhs, len, .. } | Inst::Memeq { lhs, rhs, len, .. } => {
                f(lhs);
                f(rhs);
                f(len);
            }
            Inst::AtomicLoad { addr, .. } => f(addr),
            Inst::AtomicStore { addr, val, .. } | Inst::AtomicRmw { addr, val, .. } => {
                f(addr);
                f(val);
            }
            Inst::AtomicCmpxchg {
                addr,
                expected,
                desired,
                ..
            } => {
                f(addr);
                f(expected);
                f(desired);
            }
            Inst::Fence { .. } => {}
            Inst::Call { args, .. } => {
                for a in args {
                    f(a);
                }
            }
            Inst::CallIndirect {
                callee_ptr, args, ..
            } => {
                f(callee_ptr);
                for a in args {
                    f(a);
                }
            }
            Inst::SoaAlloc {
                count, allocator, ..
            } => {
                f(count);
                if let Some(a) = allocator {
                    f(a);
                }
            }
            Inst::SoaFree { table, deallocator } => {
                f(table);
                if let Some(d) = deallocator {
                    f(d);
                }
            }
            Inst::SoaLoad { table, index, .. } => {
                f(table);
                f(index);
            }
            Inst::SoaStore {
                table, index, val, ..
            } => {
                f(table);
                f(index);
                f(val);
            }
            Inst::StreamSlice { base, len, .. } => {
                f(base);
                f(len);
            }
            Inst::StreamSoa { table, len, .. } => {
                f(table);
                f(len);
            }
            Inst::StreamRange { start, end, .. } => {
                f(start);
                f(end);
            }
            Inst::StreamMap { stream, env, .. } | Inst::StreamFilter { stream, env, .. } => {
                f(stream);
                for e in env {
                    f(e);
                }
            }
            Inst::StreamReduce {
                stream, init, env, ..
            } => {
                f(stream);
                f(init);
                for e in env {
                    f(e);
                }
            }
            Inst::StreamCountEq { stream, needle, .. }
            | Inst::StreamFindEq { stream, needle, .. } => {
                f(stream);
                f(needle);
            }
            Inst::StreamFindAny {
                stream, needles, ..
            } => {
                f(stream);
                for n in needles {
                    f(n);
                }
            }
            Inst::RegionAlloc { region, size, .. } => {
                f(region);
                f(size);
            }
            Inst::RegionExit { region } => f(region),
        }
    }

    /// Mutably visits every SSA `ValueId` defined by this instruction.
    pub fn visit_defs_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Inst::IConst { dst, .. }
            | Inst::FConst { dst, .. }
            | Inst::IntBin { dst, .. }
            | Inst::FloatUnary { dst, .. }
            | Inst::FloatBin { dst, .. }
            | Inst::Fma { dst, .. }
            | Inst::Bf16Dot { dst, .. }
            | Inst::VReduceAdd { dst, .. }
            | Inst::HalfConvert { dst, .. }
            | Inst::Icmp { dst, .. }
            | Inst::Fcmp { dst, .. }
            | Inst::Select { dst, .. }
            | Inst::Zext { dst, .. }
            | Inst::Sext { dst, .. }
            | Inst::Trunc { dst, .. }
            | Inst::IntToFloat { dst, .. }
            | Inst::FloatToInt { dst, .. }
            | Inst::FpExt { dst, .. }
            | Inst::FpTrunc { dst, .. }
            | Inst::Bitcast { dst, .. }
            | Inst::PtrToInt { dst, .. }
            | Inst::IntToPtr { dst, .. }
            | Inst::Bswap { dst, .. }
            | Inst::VSplat { dst, .. }
            | Inst::VBitmask { dst, .. }
            | Inst::VExtract { dst, .. }
            | Inst::VInsert { dst, .. }
            | Inst::VShuffle { dst, .. }
            | Inst::VSelect { dst, .. }
            | Inst::Popcnt { dst, .. }
            | Inst::Ctz { dst, .. }
            | Inst::Clz { dst, .. }
            | Inst::StackAlloc { dst, .. }
            | Inst::DataAddr { dst, .. }
            | Inst::FuncAddr { dst, .. }
            | Inst::TailFuncAddr { dst, .. }
            | Inst::PtrAdd { dst, .. }
            | Inst::Load { dst, .. }
            | Inst::AtomicLoad { dst, .. }
            | Inst::AtomicRmw { dst, .. }
            | Inst::SoaAlloc { dst, .. }
            | Inst::SoaLoad { dst, .. }
            | Inst::StreamSlice { dst, .. }
            | Inst::StreamSoa { dst, .. }
            | Inst::StreamRange { dst, .. }
            | Inst::StreamMap { dst, .. }
            | Inst::StreamFilter { dst, .. }
            | Inst::StreamReduce { dst, .. }
            | Inst::Memcmp { dst, .. }
            | Inst::Memeq { dst, .. }
            | Inst::StreamCountEq { dst, .. }
            | Inst::StreamFindEq { dst, .. }
            | Inst::StreamFindAny { dst, .. }
            | Inst::RegionEnter { dst, .. }
            | Inst::RegionAlloc { dst, .. }
            | Inst::VScale { dst, .. } => f(dst),
            Inst::Store { .. }
            | Inst::Memcpy { .. }
            | Inst::Memmove { .. }
            | Inst::Memset { .. }
            | Inst::AtomicStore { .. }
            | Inst::Fence { .. }
            | Inst::SoaFree { .. }
            | Inst::SoaStore { .. }
            | Inst::RegionExit { .. }
            | Inst::TrapIf { .. }
            | Inst::Assume { .. } => {}
            Inst::IntOverflow { dsts, .. } | Inst::AtomicCmpxchg { dsts, .. } => {
                for d in dsts {
                    f(d);
                }
            }
            Inst::Call { dsts, .. }
            | Inst::CallIndirect { dsts, .. }
            | Inst::InlineAsm { dsts, .. } => {
                for d in dsts {
                    f(d);
                }
            }
        }
    }
}

/// Branch destination with block arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchTarget {
    pub block: BlockId,
    pub args: Vec<ValueId>,
}

impl BranchTarget {
    /// Creates a branch target with no block arguments.
    pub fn new(block: BlockId) -> Self {
        Self {
            block,
            args: Vec::new(),
        }
    }

    /// Creates a branch target carrying block arguments.
    pub fn with_args(block: BlockId, args: Vec<ValueId>) -> Self {
        Self { block, args }
    }
}

impl From<BlockId> for BranchTarget {
    fn from(block: BlockId) -> Self {
        Self::new(block)
    }
}

/// Basic block terminator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Term {
    /// Unconditional jump with block arguments.
    Br(BranchTarget),
    /// Conditional branch on a `bool` value.
    BrIf {
        cond: ValueId,
        then_target: BranchTarget,
        else_target: BranchTarget,
    },
    /// Multi-way integer switch with block arguments.
    Switch {
        scrutinee: ValueId,
        default: BranchTarget,
        cases: Vec<(i64, BranchTarget)>,
    },
    /// Return 0 (void), 1, or multiple values from the function.
    Ret(Vec<ValueId>),
    /// Guaranteed tail call terminator (lowers to hardware `return_call` on `tail fn`).
    TailCall { callee: Callee, args: Vec<ValueId> },
    /// Guaranteed indirect tail call terminator (lowers to hardware `return_call_indirect` / `musttail`).
    TailCallIndirect {
        callee_ptr: ValueId,
        param_tys: Vec<Type>,
        ret_tys: Vec<Type>,
        args: Vec<ValueId>,
    },
    /// Unconditional runtime trap with message and optional frontend source location.
    Trap {
        message: String,
        loc: Option<SourceLoc>,
    },
    /// Provably unreachable control-flow point (lowers directly to LLVM `unreachable` with zero runtime overhead).
    Unreachable,
    /// Sentinel terminator for freshly created blocks in `FnBuilder` / `IrBuilder` before a terminator is set.
    /// Always rejected by `verify_module` (`E_VERIFY_UNTERMINATED`) so forgotten terminators never silently miscompile.
    Unterminated,
}

impl Term {
    pub fn is_terminated(&self) -> bool {
        !matches!(self, Term::Unterminated)
    }

    /// Visits every successor `BlockId` of this terminator.
    pub fn visit_successors(&self, mut f: impl FnMut(BlockId)) {
        match self {
            Term::Br(t) => f(t.block),
            Term::BrIf {
                then_target,
                else_target,
                ..
            } => {
                f(then_target.block);
                f(else_target.block);
            }
            Term::Switch { default, cases, .. } => {
                f(default.block);
                for (_, t) in cases {
                    f(t.block);
                }
            }
            Term::Ret(_)
            | Term::TailCall { .. }
            | Term::TailCallIndirect { .. }
            | Term::Trap { .. }
            | Term::Unreachable
            | Term::Unterminated => {}
        }
    }

    /// Visits every SSA `ValueId` read by this terminator.
    pub fn visit_uses(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Term::Br(t) => {
                for &a in &t.args {
                    f(a);
                }
            }
            Term::BrIf {
                cond,
                then_target,
                else_target,
            } => {
                f(*cond);
                for &a in &then_target.args {
                    f(a);
                }
                for &a in &else_target.args {
                    f(a);
                }
            }
            Term::Switch {
                scrutinee,
                default,
                cases,
            } => {
                f(*scrutinee);
                for &a in &default.args {
                    f(a);
                }
                for (_, t) in cases {
                    for &a in &t.args {
                        f(a);
                    }
                }
            }
            Term::Ret(vals) => {
                for &v in vals {
                    f(v);
                }
            }
            Term::TailCall { args, .. } => {
                for &a in args {
                    f(a);
                }
            }
            Term::TailCallIndirect {
                callee_ptr, args, ..
            } => {
                f(*callee_ptr);
                for &a in args {
                    f(a);
                }
            }
            Term::Trap { .. } | Term::Unreachable | Term::Unterminated => {}
        }
    }

    /// Mutably visits every SSA `ValueId` read by this terminator.
    pub fn visit_uses_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Term::Br(t) => {
                for a in &mut t.args {
                    f(a);
                }
            }
            Term::BrIf {
                cond,
                then_target,
                else_target,
            } => {
                f(cond);
                for a in &mut then_target.args {
                    f(a);
                }
                for a in &mut else_target.args {
                    f(a);
                }
            }
            Term::Switch {
                scrutinee,
                default,
                cases,
            } => {
                f(scrutinee);
                for a in &mut default.args {
                    f(a);
                }
                for (_, t) in cases {
                    for a in &mut t.args {
                        f(a);
                    }
                }
            }
            Term::Ret(vals) => {
                for v in vals {
                    f(v);
                }
            }
            Term::TailCall { args, .. } => {
                for a in args {
                    f(a);
                }
            }
            Term::TailCallIndirect {
                callee_ptr, args, ..
            } => {
                f(callee_ptr);
                for a in args {
                    f(a);
                }
            }
            Term::Trap { .. } | Term::Unreachable | Term::Unterminated => {}
        }
    }
}

/// A basic block with optional SSA block parameters and lockstep instruction/terminator source locations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub name: String,
    pub params: Vec<ValueId>,
    pub insts: Vec<Inst>,
    /// Optional per-instruction `SourceLoc` table kept in lockstep with `insts` (empty if no locs set).
    pub inst_locs: Vec<Option<SourceLoc>>,
    pub term: Term,
    /// Optional `SourceLoc` attached to `term` for DWARF line attribution.
    pub term_loc: Option<SourceLoc>,
    /// Optional `!llvm.loop.*` optimization hints attached to a `br` / `br_if` back-edge terminator.
    pub loop_hint: Option<LoopHint>,
    /// Optional `[likely]` / `[unlikely]` branch-weight hint attached to a `br_if` terminator.
    pub branch_hint: Option<BranchHint>,
}

impl Block {
    /// Creates an empty block with `Term::Unterminated`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            params: Vec::new(),
            insts: Vec::new(),
            inst_locs: Vec::new(),
            term: Term::Unterminated,
            term_loc: None,
            loop_hint: None,
            branch_hint: None,
        }
    }

    /// Creates a block with the given parts and no instruction/terminator source locations.
    pub fn with_parts(
        name: impl Into<String>,
        params: Vec<ValueId>,
        insts: Vec<Inst>,
        term: Term,
    ) -> Self {
        Self {
            name: name.into(),
            params,
            insts,
            inst_locs: Vec::new(),
            term,
            term_loc: None,
            loop_hint: None,
            branch_hint: None,
        }
    }

    /// Appends an instruction with an optional `SourceLoc`, keeping `inst_locs` compact and aligned.
    pub fn push_inst(&mut self, inst: Inst, loc: Option<SourceLoc>) {
        let idx = self.insts.len();
        if self.inst_locs.len() > idx {
            self.inst_locs.truncate(idx);
        }
        self.insts.push(inst);
        if let Some(l) = loc {
            if self.inst_locs.len() < idx {
                self.inst_locs.resize(idx, None);
            }
            self.inst_locs.push(Some(l));
        } else if !self.inst_locs.is_empty() {
            self.inst_locs.push(None);
        }
    }

    /// Sets the `SourceLoc` for instruction `idx` inside this block.
    pub fn set_inst_loc(&mut self, idx: usize, loc: SourceLoc) {
        if idx >= self.insts.len() {
            return;
        }
        if let Inst::TrapIf { loc: trap_loc, .. } = &mut self.insts[idx] {
            *trap_loc = Some(loc.clone());
        }
        if self.inst_locs.len() <= idx {
            self.inst_locs.resize(idx + 1, None);
        }
        self.inst_locs[idx] = Some(loc);
    }

    /// Returns the `SourceLoc` for instruction `idx`, if present.
    pub fn inst_loc(&self, idx: usize) -> Option<&SourceLoc> {
        self.inst_locs.get(idx).and_then(Option::as_ref)
    }

    /// Retains instructions where `keep[i]` is true, keeping `inst_locs` aligned in lockstep.
    pub fn retain_insts(&mut self, keep: &[bool]) {
        let mut idx = 0usize;
        self.insts.retain(|_| {
            let k = keep.get(idx).copied().unwrap_or(true);
            idx += 1;
            k
        });
        if !self.inst_locs.is_empty() {
            let mut lidx = 0usize;
            self.inst_locs.retain(|_| {
                let k = keep.get(lidx).copied().unwrap_or(true);
                lidx += 1;
                k
            });
            self.normalize_inst_locs();
        }
    }

    /// Splits instructions (and aligned `inst_locs`) starting at `at`.
    pub fn split_off_insts(&mut self, at: usize) -> (Vec<Inst>, Vec<Option<SourceLoc>>) {
        let tail_insts = self.insts.split_off(at);
        let tail_locs = if self.inst_locs.len() > at {
            let tl = self.inst_locs.split_off(at);
            self.normalize_inst_locs();
            tl
        } else {
            Vec::new()
        };
        (tail_insts, tail_locs)
    }

    /// Pops the last instruction and its optional `SourceLoc`.
    pub fn pop_inst(&mut self) -> Option<(Inst, Option<SourceLoc>)> {
        let inst = self.insts.pop()?;
        let loc = if self.inst_locs.len() == self.insts.len() + 1 {
            let l = self.inst_locs.pop().flatten();
            self.normalize_inst_locs();
            l
        } else {
            if self.inst_locs.len() > self.insts.len() {
                self.inst_locs.truncate(self.insts.len());
                self.normalize_inst_locs();
            }
            None
        };
        Some((inst, loc))
    }

    /// Takes `insts` paired 1-to-1 with their `Option<SourceLoc>`.
    pub fn take_insts_with_locs(&mut self) -> Vec<(Inst, Option<SourceLoc>)> {
        let insts = std::mem::take(&mut self.insts);
        let mut locs = std::mem::take(&mut self.inst_locs);
        locs.resize(insts.len(), None);
        insts.into_iter().zip(locs).collect()
    }

    /// Replaces `insts` and `inst_locs` and normalizes `inst_locs` for canonical equality.
    pub fn set_insts_with_locs(&mut self, insts: Vec<Inst>, locs: Vec<Option<SourceLoc>>) {
        self.insts = insts;
        self.inst_locs = locs;
        self.normalize_inst_locs();
    }

    /// Appends `(inst, loc)` pairs while keeping `inst_locs` compact and aligned.
    pub fn extend_insts_with_locs(&mut self, insts: Vec<Inst>, mut locs: Vec<Option<SourceLoc>>) {
        let any_new = locs.iter().any(Option::is_some);
        if any_new || !self.inst_locs.is_empty() {
            self.inst_locs.resize(self.insts.len(), None);
            let n = insts.len();
            self.insts.extend(insts);
            locs.resize(n, None);
            self.inst_locs.extend(locs);
            self.normalize_inst_locs();
        } else {
            self.insts.extend(insts);
        }
    }

    /// Strips trailing `None`s (or clears `inst_locs` if all entries are `None`) so `PartialEq` is canonical.
    pub fn normalize_inst_locs(&mut self) {
        while matches!(self.inst_locs.last(), Some(None)) {
            self.inst_locs.pop();
        }
    }
}

/// An external function declaration (linked from another Bedrock `.o`, libc, or C FFI).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternFn {
    /// Logical IR name, e.g. `libc.open` or `malloc`.
    pub name: String,
    /// Linker symbol name, e.g. `open` or `malloc`.
    pub symbol: String,
    pub params: Vec<Type>,
    /// Optional per-parameter C-ABI attributes (`byval` / `sret`); empty means no attributes.
    pub param_attrs: Vec<Option<ParamAttr>>,
    /// Whether this extern accepts C variadic arguments (`...`).
    pub variadic: bool,
    pub rets: Vec<Type>,
    /// Optional LLVM optimization attributes (`pure`/`readonly`/`willreturn`/`speculatable`/`noundef`).
    pub attrs: FnAttrs,
}

impl ExternFn {
    pub fn ret_single(&self) -> Type {
        self.rets.first().copied().unwrap_or(Type::Void)
    }

    pub fn param_attr(&self, idx: usize) -> Option<ParamAttr> {
        self.param_attrs.get(idx).copied().flatten()
    }
}

/// A defined function in a Bedrock IR module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Function {
    pub name: String,
    pub linkage: FnLinkage,
    /// When `true`, uses the tail-call calling convention (`tailcc`)
    /// enabling guaranteed zero-stack-growth `tail_call` transitions between `tail fn`s.
    pub is_tail: bool,
    /// Optional frontend source location for DWARF debug info.
    pub source_loc: Option<SourceLoc>,
    pub params: Vec<ValueId>,
    /// Optional per-parameter C-ABI attributes (`byval` / `sret`); empty means no attributes.
    pub param_attrs: Vec<Option<ParamAttr>>,
    /// Return types (`empty` = `void`, `len == 1` = single return, `len > 1` = multi-value return).
    pub rets: Vec<Type>,
    /// Optional LLVM optimization attributes (`pure`/`readonly`/`willreturn`/`speculatable`/`noundef`).
    pub attrs: FnAttrs,
    pub blocks: Vec<Block>,
    /// Dense table mapping `ValueId.0` -> `Type`.
    pub value_types: Vec<Type>,
    /// Optional human-readable SSA names for printing/debugging.
    pub value_names: Vec<Option<String>>,
    /// Optional explicit local-variable / parameter debug metadata for DWARF `#dbg_value`.
    pub debug_vars: Vec<DebugVar>,
    /// Deferred SSA construction errors recorded if `IrBuilder` is dropped without explicit `finish()`.
    #[doc(hidden)]
    pub deferred_ssa_errors: Vec<String>,
}

impl Function {
    pub fn new(name: impl Into<String>, ret: Type) -> Self {
        let rets = if ret == Type::Void { vec![] } else { vec![ret] };
        Self::new_multi(name, rets)
    }

    pub fn new_multi(name: impl Into<String>, rets: Vec<Type>) -> Self {
        let name = name.into();
        let linkage = if name == "main" {
            FnLinkage::Export
        } else {
            FnLinkage::Local
        };
        Self {
            name,
            linkage,
            is_tail: false,
            source_loc: None,
            params: Vec::new(),
            param_attrs: Vec::new(),
            rets,
            attrs: FnAttrs::default(),
            blocks: Vec::new(),
            value_types: Vec::new(),
            value_names: Vec::new(),
            debug_vars: Vec::new(),
            deferred_ssa_errors: Vec::new(),
        }
    }

    /// Maps this function's logical IR name to its C ABI linker symbol name (replacing `.` with `_`).
    pub fn linker_symbol(&self) -> String {
        self.name.replace('.', "_")
    }

    pub fn set_inst_loc(&mut self, block: BlockId, inst_idx: usize, loc: SourceLoc) {
        if let Some(b) = self.blocks.get_mut(block.0 as usize) {
            b.set_inst_loc(inst_idx, loc);
        }
    }

    pub fn inst_loc(&self, block: BlockId, inst_idx: usize) -> Option<&SourceLoc> {
        self.blocks
            .get(block.0 as usize)
            .and_then(|b| b.inst_loc(inst_idx))
    }

    pub fn set_term_loc(&mut self, block: BlockId, loc: SourceLoc) {
        if let Some(b) = self.blocks.get_mut(block.0 as usize) {
            if let Term::Trap { loc: trap_loc, .. } = &mut b.term {
                *trap_loc = Some(loc.clone());
            }
            b.term_loc = Some(loc);
        }
    }

    pub fn term_loc(&self, block: BlockId) -> Option<&SourceLoc> {
        self.blocks
            .get(block.0 as usize)
            .and_then(|b| b.term_loc.as_ref())
    }

    /// Returns the total number of instruction source locations attached across all blocks.
    pub fn inst_loc_count(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| b.inst_locs.iter().filter(|l| l.is_some()).count())
            .sum()
    }

    pub fn add_debug_var(&mut self, var: DebugVar) {
        self.debug_vars.push(var);
    }

    pub fn set_value_name(&mut self, v: ValueId, name: impl Into<String>) {
        if let Some(slot) = self.value_names.get_mut(v.0 as usize) {
            *slot = Some(name.into());
        }
    }

    /// Formats `v` using its user-assigned SSA name (`%acc`) when present, or `%v<id>` otherwise.
    pub fn display_value(&self, v: ValueId) -> String {
        match self.value_name(v) {
            Some(name) => format!("%{name}"),
            None => format!("%v{}", v.0),
        }
    }

    pub fn param_attr(&self, idx: usize) -> Option<ParamAttr> {
        self.param_attrs.get(idx).copied().flatten()
    }

    pub fn ret_single(&self) -> Type {
        self.rets.first().copied().unwrap_or(Type::Void)
    }

    pub fn alloc_value(&mut self, ty: Type, name: Option<String>) -> ValueId {
        let id = ValueId(self.value_types.len() as u32);
        self.value_types.push(ty);
        self.value_names.push(name);
        id
    }

    pub fn value_type(&self, v: ValueId) -> Option<Type> {
        self.value_types.get(v.0 as usize).copied()
    }

    pub fn value_name(&self, v: ValueId) -> Option<&str> {
        self.value_names
            .get(v.0 as usize)
            .and_then(|o| o.as_deref())
    }
}

/// A complete compilation unit in Bedrock IR.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Module {
    pub data: Vec<DataDecl>,
    pub soas: Vec<SoaSchema>,
    pub debug_types: Vec<DebugTypeDecl>,
    pub tbaa_types: Vec<TbaaTypeDecl>,
    pub externs: Vec<ExternFn>,
    pub functions: Vec<Function>,
    /// Optional custom trap/panic handler invoked by `trap` and `trap_if`
    /// with signature `(ptr /*msg*/, u64 /*msg_len*/, ptr /*file*/, u64 /*file_len*/, u32 /*line*/, u32 /*col*/) -> void`.
    pub trap_handler: Option<Callee>,
}

impl Module {
    pub fn new() -> Self {
        Self::default()
    }

    /// Verifies this module's types, SSA dominance, CFG structure, and ABI invariants.
    pub fn verify(&self) -> Result<(), crate::verify::VerifyError> {
        crate::verify::verify_module(self)
    }

    /// Maps a logical IR extern name to its default C ABI linker symbol name.
    pub fn default_extern_symbol(name: &str) -> String {
        name.replace('.', "_")
    }

    pub fn callee_signature(&self, callee: Callee) -> Option<(String, Vec<Type>, Vec<Type>)> {
        match callee {
            Callee::Extern(id) => self
                .externs
                .get(id.0 as usize)
                .map(|e| (e.name.clone(), e.params.clone(), e.rets.clone())),
            Callee::Func(id) => self.functions.get(id.0 as usize).map(|f| {
                let params = f
                    .params
                    .iter()
                    .map(|v| f.value_type(*v).unwrap_or(Type::Void))
                    .collect();
                (f.name.clone(), params, f.rets.clone())
            }),
        }
    }

    pub fn soa_schema(&self, id: SoaId) -> Option<&SoaSchema> {
        self.soas.get(id.0 as usize)
    }

    pub fn data_decl(&self, id: DataId) -> Option<&DataDecl> {
        self.data.get(id.0 as usize)
    }

    pub fn debug_type(&self, id: DebugTypeId) -> Option<&DebugTypeDecl> {
        self.debug_types.get(id.0 as usize)
    }

    pub fn find_debug_type(&self, name: &str) -> Option<DebugTypeId> {
        self.debug_types
            .iter()
            .position(|d| d.name == name)
            .map(|i| DebugTypeId(i as u32))
    }

    pub fn tbaa_type(&self, id: TbaaTypeId) -> Option<&TbaaTypeDecl> {
        self.tbaa_types.get(id.0 as usize)
    }

    pub fn find_tbaa_type(&self, name: &str) -> Option<TbaaTypeId> {
        self.tbaa_types
            .iter()
            .position(|t| t.name == name)
            .map(|i| TbaaTypeId(i as u32))
    }

    pub fn find_extern(&self, name: &str) -> Option<ExternId> {
        self.externs
            .iter()
            .position(|e| e.name == name)
            .map(|i| ExternId(i as u32))
    }

    pub fn find_func(&self, name: &str) -> Option<FuncId> {
        self.functions
            .iter()
            .position(|f| f.name == name)
            .map(|i| FuncId(i as u32))
    }

    pub fn find_data(&self, name: &str) -> Option<DataId> {
        self.data
            .iter()
            .position(|d| d.name == name)
            .map(|i| DataId(i as u32))
    }

    pub fn ensure_extern(&mut self, name: &str, params: Vec<Type>, ret: Type) -> ExternId {
        let symbol = Self::default_extern_symbol(name);
        let rets = if ret == Type::Void { vec![] } else { vec![ret] };
        // Prefer an existing extern with the exact same linker symbol & ABI signature.
        if let Some(pos) = self.externs.iter().position(|e| {
            e.symbol == symbol
                && e.params == params
                && e.rets == rets
                && !e.variadic
                && e.param_attrs.iter().all(Option::is_none)
        }) {
            return ExternId(pos as u32);
        }
        // Choose a non-colliding logical IR name if `name` is already taken by another declaration.
        let mut ir_name = name.to_string();
        let name_taken = |m: &Module, candidate: &str| {
            m.externs.iter().any(|e| e.name == candidate)
                || m.functions.iter().any(|f| f.name == candidate)
                || m.data.iter().any(|d| d.name == candidate)
                || m.soas.iter().any(|s| s.name == candidate)
        };
        if name_taken(self, &ir_name) {
            let mut n = 0usize;
            loop {
                let candidate = format!("__bedrock_ext_{symbol}_{n}");
                if !name_taken(self, &candidate) {
                    ir_name = candidate;
                    break;
                }
                n += 1;
            }
        }
        let id = ExternId(self.externs.len() as u32);
        self.externs.push(ExternFn {
            name: ir_name,
            symbol,
            params,
            param_attrs: Vec::new(),
            variadic: false,
            rets,
            attrs: FnAttrs::default(),
        });
        id
    }
}

impl fmt::Display for Module {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&crate::printer::format_module(self))
    }
}

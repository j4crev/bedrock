use std::collections::{HashMap, HashSet};
use thiserror::Error;

use crate::cfg::CfgInfo;
use crate::ir::{
    AtomicRmwOp, BlockId, BranchTarget, Callee, DataId, DataInit, DataLinkage, DataRelocTarget,
    DebugTypeKind, DebugTypeRef, ExternId, FnAttrs, FnLinkage, FuncId, Function, HalfConvertOp,
    InlineHint, Inst, LoopHint, MemOrder, Module, ParamAttr, SoaId, StreamElem, Term, Type,
    UnrollHint, ValueId,
};
use crate::parser::{ParseSpans, TextLoc};

/// Specific IR entity where a [`VerifyError`] occurred, allowing callers to map errors back to
/// `.brir` source lines/columns via [`ParseSpans`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum VerifySite {
    Data(DataId),
    Soa(SoaId),
    Extern(ExternId),
    Func(FuncId),
    TrapHandler,
    Block(FuncId, BlockId),
    Inst(FuncId, BlockId, usize),
    Term(FuncId, BlockId),
}

impl VerifySite {
    /// Looks up the 1-based `(line, col)` for this IR entity in `spans`.
    pub fn resolve_in(self, spans: &ParseSpans) -> Option<TextLoc> {
        match self {
            VerifySite::Data(id) => spans.data.get(id.0 as usize).copied(),
            VerifySite::Soa(id) => spans.soas.get(id.0 as usize).copied(),
            VerifySite::Extern(id) => spans.externs.get(id.0 as usize).copied(),
            VerifySite::Func(fid) => spans.funcs.get(fid.0 as usize).copied(),
            VerifySite::TrapHandler => spans.trap_handler,
            VerifySite::Block(fid, bid) => spans
                .blocks
                .get(&(fid, bid))
                .copied()
                .or_else(|| spans.funcs.get(fid.0 as usize).copied()),
            VerifySite::Inst(fid, bid, idx) => spans
                .insts
                .get(&(fid, bid, idx))
                .copied()
                .or_else(|| spans.blocks.get(&(fid, bid)).copied()),
            VerifySite::Term(fid, bid) => spans
                .terms
                .get(&(fid, bid))
                .copied()
                .or_else(|| spans.blocks.get(&(fid, bid)).copied()),
        }
    }
}

/// A verification error paired with its exact IR location [`VerifySite`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocatedVerifyError {
    pub error: VerifyError,
    pub site: Option<VerifySite>,
}

impl std::fmt::Display for LocatedVerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.error)
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum VerifyError {
    #[error("duplicate symbol `@{0}`")]
    DuplicateSymbol(String),
    #[error("soa schema `@{name}` has invalid or duplicate field `{field}`")]
    InvalidSoaSchema { name: String, field: String },
    #[error("extern `@{name}` has invalid parameter or return type `{ty}`")]
    InvalidExternType { name: String, ty: Type },
    #[error("function `@main` cannot be declared `tail fn` (must use C ABI)")]
    MainCannotBeTail,
    #[error("function `@{name}` has no basic blocks")]
    EmptyFunction { name: String },
    #[error("function `@{func}` has duplicate block name `{block}`")]
    DuplicateBlockName { func: String, block: String },
    #[error("function `@{func}` entry block `{block}` must not have block parameters")]
    EntryBlockHasParams { func: String, block: String },
    #[error("function `@{func}` block `{block}` has no terminator")]
    UnterminatedBlock { func: String, block: String },
    #[error("function `@{func}`: value %{val} out of bounds")]
    ValueOutOfBounds { func: String, val: u32 },
    #[error("function `@{func}`: value {val} defined more than once")]
    DuplicateValueDef { func: String, val: String },
    #[error("function `@{func}`: value {val} has invalid non-value type `{ty}`")]
    InvalidValueType { func: String, val: String, ty: Type },
    #[error("function `@{func}` block `{block}`: value {val} used before definition or does not dominate use")]
    UseNotDominated {
        func: String,
        block: String,
        val: String,
    },
    #[error("function `@{func}` block `{block}`: type mismatch: {detail}")]
    TypeMismatch {
        func: String,
        block: String,
        detail: String,
    },
    #[error("function `@{func}` block `{block}`: invalid branch target block #{target}")]
    InvalidTargetBlock {
        func: String,
        block: String,
        target: u32,
    },
    #[error("function `@{func}` block `{block}`: invalid callee `{callee:?}`")]
    InvalidCallee {
        func: String,
        block: String,
        callee: Callee,
    },
    #[error("function `@{func}` block `{block}`: invalid data symbol #{data:?}")]
    InvalidDataRef {
        func: String,
        block: String,
        data: DataId,
    },
    #[error("function `@{func}` block `{block}`: invalid function ref #{target:?}")]
    InvalidFuncRef {
        func: String,
        block: String,
        target: FuncId,
    },
    #[error(
        "function `@{func}` block `{block}`: invalid SoA schema #{schema:?} or field #{field}"
    )]
    InvalidSoaRef {
        func: String,
        block: String,
        schema: SoaId,
        field: u32,
    },
    #[error("invalid identifier or linker symbol `{0}`")]
    InvalidSymbol(String),
    #[error("duplicate linker symbol `{0}`")]
    DuplicateLinkerSymbol(String),
    #[error("invalid data declaration `@{name}`: {detail}")]
    InvalidDataDecl { name: String, detail: String },
    #[error(
        "function `@{func}` metadata length mismatch (value_types={types}, value_names={names})"
    )]
    ValueTableMismatch {
        func: String,
        types: usize,
        names: usize,
    },
    #[error("function `@{func}` block `{block}`: scoped region error: {detail}")]
    RegionEscape {
        func: String,
        block: String,
        detail: String,
    },
    #[error("cross-module link mismatch: {detail}")]
    LinkMismatch { detail: String },
    #[error("function `@{func}`: SSA construction failed: {detail}")]
    SsaConstruction { func: String, detail: String },
}

impl VerifyError {
    /// Returns a stable machine-readable diagnostic code for this verification failure.
    pub fn code(&self) -> &'static str {
        match self {
            VerifyError::DuplicateSymbol(_) => "E_VERIFY_DUP_SYM",
            VerifyError::InvalidSoaSchema { .. } => "E_VERIFY_SOA_SCHEMA",
            VerifyError::InvalidExternType { .. } => "E_VERIFY_EXTERN_TYPE",
            VerifyError::MainCannotBeTail => "E_VERIFY_MAIN_TAIL",
            VerifyError::EmptyFunction { .. } => "E_VERIFY_EMPTY_FN",
            VerifyError::DuplicateBlockName { .. } => "E_VERIFY_DUP_BLOCK",
            VerifyError::EntryBlockHasParams { .. } => "E_VERIFY_ENTRY_PARAMS",
            VerifyError::UnterminatedBlock { .. } => "E_VERIFY_UNTERMINATED",
            VerifyError::ValueOutOfBounds { .. } => "E_VERIFY_VAL_OOB",
            VerifyError::DuplicateValueDef { .. } => "E_VERIFY_DUP_DEF",
            VerifyError::InvalidValueType { .. } => "E_VERIFY_VAL_TYPE",
            VerifyError::UseNotDominated { .. } => "E_VERIFY_DOM",
            VerifyError::TypeMismatch { .. } => "E_VERIFY_TYPE",
            VerifyError::InvalidTargetBlock { .. } => "E_VERIFY_TARGET",
            VerifyError::InvalidCallee { .. } => "E_VERIFY_CALLEE",
            VerifyError::InvalidDataRef { .. } => "E_VERIFY_DATA_REF",
            VerifyError::InvalidFuncRef { .. } => "E_VERIFY_FUNC_REF",
            VerifyError::InvalidSoaRef { .. } => "E_VERIFY_SOA_REF",
            VerifyError::InvalidSymbol(_) => "E_VERIFY_SYMBOL",
            VerifyError::DuplicateLinkerSymbol(_) => "E_VERIFY_DUP_LINK_SYM",
            VerifyError::InvalidDataDecl { .. } => "E_VERIFY_DATA_DECL",
            VerifyError::ValueTableMismatch { .. } => "E_VERIFY_VAL_TABLE",
            VerifyError::RegionEscape { .. } => "E_VERIFY_REGION",
            VerifyError::LinkMismatch { .. } => "E_VERIFY_LINK",
            VerifyError::SsaConstruction { .. } => "E_VERIFY_SSA",
        }
    }

    /// Returns a concise IR location description (`fn @foo, block bar`, `data @baz`, etc.).
    pub fn location_hint(&self) -> Option<String> {
        match self {
            VerifyError::DuplicateSymbol(s) | VerifyError::InvalidSymbol(s) => {
                Some(format!("symbol `@{s}`"))
            }
            VerifyError::DuplicateLinkerSymbol(s) => Some(format!("linker symbol `{s}`")),
            VerifyError::InvalidSoaSchema { name, field } => {
                Some(format!("soa `@{name}`, field `{field}`"))
            }
            VerifyError::InvalidExternType { name, .. } => Some(format!("extern fn `@{name}`")),
            VerifyError::MainCannotBeTail => Some("fn `@main`".to_string()),
            VerifyError::EmptyFunction { name } => Some(format!("fn `@{name}`")),
            VerifyError::DuplicateBlockName { func, block }
            | VerifyError::EntryBlockHasParams { func, block }
            | VerifyError::UnterminatedBlock { func, block }
            | VerifyError::UseNotDominated { func, block, .. }
            | VerifyError::TypeMismatch { func, block, .. }
            | VerifyError::InvalidTargetBlock { func, block, .. }
            | VerifyError::InvalidCallee { func, block, .. }
            | VerifyError::InvalidDataRef { func, block, .. }
            | VerifyError::InvalidFuncRef { func, block, .. }
            | VerifyError::InvalidSoaRef { func, block, .. }
            | VerifyError::RegionEscape { func, block, .. } => {
                Some(format!("fn `@{func}`, block `{block}`"))
            }
            VerifyError::ValueOutOfBounds { func, val } => {
                Some(format!("fn `@{func}`, value `%{val}`"))
            }
            VerifyError::DuplicateValueDef { func, val }
            | VerifyError::InvalidValueType { func, val, .. } => {
                Some(format!("fn `@{func}`, value `{val}`"))
            }
            VerifyError::InvalidDataDecl { name, .. } => Some(format!("data `@{name}`")),
            VerifyError::ValueTableMismatch { func, .. } => Some(format!("fn `@{func}`")),
            VerifyError::LinkMismatch { .. } => Some("multi-module link interface".to_string()),
            VerifyError::SsaConstruction { func, .. } => Some(format!("fn `@{func}`")),
        }
    }

    /// Returns an actionable remediation hint suitable for developers and AI agents.
    pub fn fix_hint(&self) -> Option<String> {
        let hint = match self {
            VerifyError::DuplicateSymbol(s) => {
                format!("rename one of the declarations sharing `@{s}` so module symbols are unique")
            }
            VerifyError::DuplicateLinkerSymbol(s) => {
                format!("ensure each data/extern/function maps to a distinct C linker symbol (conflict on `{s}`)")
            }
            VerifyError::InvalidSymbol(_) => {
                "use ASCII identifiers matching `[A-Za-z_][A-Za-z0-9_.]*` (and `[A-Za-z_][A-Za-z0-9_]*` for C linker symbols)".to_string()
            }
            VerifyError::InvalidSoaSchema { .. } => {
                "ensure the `soa` schema has at least one unique field with a scalar, pointer, or SIMD type".to_string()
            }
            VerifyError::InvalidExternType { .. } => {
                "extern functions only accept value types (scalars, pointers, SIMD vectors); `void` and `stream<T>` are disallowed".to_string()
            }
            VerifyError::MainCannotBeTail => {
                "remove the `tail` keyword from `fn @main` (the OS entry point requires the standard C ABI)".to_string()
            }
            VerifyError::EmptyFunction { .. } => {
                "add at least an `entry:` basic block ending with a terminator (`ret`, `br`, `br_if`, `switch`, `tail_call`, `trap`, or `unreachable`)".to_string()
            }
            VerifyError::DuplicateBlockName { block, .. } => {
                format!("give each basic block in the function a unique label (duplicate `{block}`)")
            }
            VerifyError::EntryBlockHasParams { .. } => {
                "declare function inputs in the `fn @name(...)` parameter list rather than on the entry block".to_string()
            }
            VerifyError::UnterminatedBlock { block, .. } => {
                format!("terminate block `{block}` with `ret`, `br`, `br_if`, `switch`, `tail_call`, `tail_call_indirect`, `trap`, or `unreachable`")
            }
            VerifyError::UseNotDominated { val, .. } => {
                format!("define `{val}` in a dominating block, pass it via a block parameter (or use `SsaBuilder`), or move the definition earlier")
            }
            VerifyError::DuplicateValueDef { val, .. } => {
                format!("each SSA value (`{val}`) may only be defined once; allocate a fresh value name or use a block parameter")
            }
            VerifyError::ValueOutOfBounds { .. } => {
                "ensure every referenced `ValueId` was allocated on the same `Function`".to_string()
            }
            VerifyError::InvalidValueType { .. } => {
                "use a valid value type (not `void`) for SSA definitions and parameters".to_string()
            }
            VerifyError::InvalidTargetBlock { .. } => {
                "verify every `br`, `br_if`, and `switch` target refers to an existing `BlockId` in this function".to_string()
            }
            VerifyError::InvalidCallee { .. } => {
                "declare the target `fn` or `extern fn` in the module before calling it".to_string()
            }
            VerifyError::InvalidDataRef { .. } => {
                "declare the referenced `data @sym` at module top-level before using `data_addr`".to_string()
            }
            VerifyError::InvalidFuncRef { .. } => {
                "declare the target `fn` before taking its address with `func_addr` or `tail_func_addr`".to_string()
            }
            VerifyError::InvalidSoaRef { .. } => {
                "declare the `soa @Schema` and verify the field name/index matches the schema definition".to_string()
            }
            VerifyError::InvalidDataDecl { detail, .. } => {
                if detail.contains("power of two") {
                    "set `align` to a power of two (e.g. `align 1`, `align 8`, `align 16`)".to_string()
                } else if detail.contains("thread-local") {
                    "compute TLS addresses at runtime via `data_addr @tls_sym` instead of static data relocations".to_string()
                } else {
                    "check data alignment, linkage, and relocation targets (`func` vs `tail_func` vs `extern`)".to_string()
                }
            }
            VerifyError::ValueTableMismatch { .. } => {
                "always allocate SSA values via `Function::alloc_value` or `FnBuilder`".to_string()
            }
            VerifyError::RegionEscape { .. } => {
                "keep pointers allocated by `region_alloc` within their lexical `region_enter`..`region_exit` scope (do not return them, store them into outer memory/stack_alloc, or use them after `region_exit`)".to_string()
            }
            VerifyError::LinkMismatch { .. } => {
                "make `extern fn` / `extern data` declarations match the corresponding `export fn` / `export data` signature, linkage, and TLS attributes across modules".to_string()
            }
            VerifyError::SsaConstruction { .. } => {
                "ensure every SSA variable declared on `IrBuilder` is defined on all paths reaching its use with matching types (or call `b.finish()?` to catch `SsaError` immediately)".to_string()
            }
            VerifyError::TypeMismatch { detail, .. } => {
                if detail.contains("atomic_load") {
                    "use `relaxed`, `acquire`, or `seq_cst` ordering on `atomic_load`".to_string()
                } else if detail.contains("atomic_store") {
                    "use `relaxed`, `release`, or `seq_cst` ordering on `atomic_store`".to_string()
                } else if detail.contains("atomic_cmpxchg") {
                    "ensure `atomic_cmpxchg` failure ordering is `relaxed`, `acquire`, or `seq_cst` and no stronger than success ordering".to_string()
                } else if detail.contains("fence") {
                    "use `acquire`, `release`, `acq_rel`, or `seq_cst` on `fence`".to_string()
                } else if detail.contains("sret") {
                    "place `sret(size, align)` on parameter #0 (`ptr`) of a `-> void` function with power-of-two align".to_string()
                } else if detail.contains("byval") {
                    "apply `byval(size, align)` only to `ptr` parameters of regular (non-`tail`) functions with power-of-two align".to_string()
                } else if detail.contains("tail_func_addr") || detail.contains("func_addr") {
                    "use `func_addr` for regular C-ABI `fn`/`extern fn` and `tail_func_addr` for `tail fn`".to_string()
                } else if detail.contains("bitcast") {
                    "ensure source and destination types of `bitcast` have identical bit widths (e.g. `f32 <-> u32`, `f64 <-> u64`)".to_string()
                } else if detail.contains("fpext") || detail.contains("fptrunc") {
                    "use `fpext` to widen `f32 -> f64` (`v4f32 -> v4f64`) and `fptrunc` to narrow `f64 -> f32` (`v4f64 -> v4f32`)".to_string()
                } else {
                    "check operand types, parameter/return counts, and explicit cast instructions (`zext`/`sext`/`trunc`/`fpext`/`fptrunc`/`bitcast`)".to_string()
                }
            }
        };
        Some(hint)
    }
}

fn is_valid_ir_symbol(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.')
}

fn is_valid_c_ident(name: &str) -> bool {
    let bytes = name.as_bytes();
    !bytes.is_empty()
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_')
}

fn is_valid_non_stream_type(module: &Module, ty: Type) -> bool {
    if !ty.is_value_type() || matches!(ty, Type::Stream(_) | Type::Region) {
        return false;
    }
    if let Type::Soa(sid) = ty {
        return module.soa_schema(sid).is_some();
    }
    true
}

fn is_valid_extern_type(ty: Type) -> bool {
    ty.is_value_type() && !matches!(ty, Type::Stream(_) | Type::Region | Type::Soa(_))
}

fn int_lit_fits_type(ty: Type, value: i128) -> bool {
    match ty {
        Type::Bool => value == 0 || value == 1,
        Type::Ptr => value == 0,
        Type::I8 => (i8::MIN as i128..=i8::MAX as i128).contains(&value),
        Type::U8 => (0..=u8::MAX as i128).contains(&value),
        Type::I16 => (i16::MIN as i128..=i16::MAX as i128).contains(&value),
        Type::U16 => (0..=u16::MAX as i128).contains(&value),
        Type::I32 => (i32::MIN as i128..=i32::MAX as i128).contains(&value),
        Type::U32 => (0..=u32::MAX as i128).contains(&value),
        Type::I64 => (i64::MIN as i128..=i64::MAX as i128).contains(&value),
        Type::U64 => (i64::MIN as i128..=u64::MAX as i128).contains(&value),
        Type::I128 | Type::U128 => true,
        _ => false,
    }
}

fn is_atomic_scalar_int(ty: Type) -> bool {
    matches!(
        ty,
        Type::I8 | Type::U8 | Type::I16 | Type::U16 | Type::I32 | Type::U32 | Type::I64 | Type::U64
    )
}

fn is_atomic_int_or_ptr(ty: Type) -> bool {
    is_atomic_scalar_int(ty) || ty == Type::Ptr
}

fn verify_param_attrs(
    fn_name: &str,
    block_name: &str,
    param_tys: &[Type],
    param_attrs: &[Option<ParamAttr>],
    ret_tys: &[Type],
) -> Result<(), VerifyError> {
    if param_attrs.is_empty() {
        return Ok(());
    }
    if param_attrs.len() != param_tys.len() {
        return Err(VerifyError::TypeMismatch {
            func: fn_name.to_string(),
            block: block_name.to_string(),
            detail: format!(
                "param_attrs length {} does not match param count {}",
                param_attrs.len(),
                param_tys.len()
            ),
        });
    }
    for (idx, (&ty, &opt_attr)) in param_tys.iter().zip(param_attrs.iter()).enumerate() {
        let Some(attr) = opt_attr else { continue };
        if matches!(attr, ParamAttr::NoUndef) {
            continue;
        }
        if ty != Type::Ptr {
            return Err(VerifyError::TypeMismatch {
                func: fn_name.to_string(),
                block: block_name.to_string(),
                detail: format!(
                    "parameter #{idx} attribute `{attr}` requires `ptr` type, got `{ty}`"
                ),
            });
        }
        let (size, align) = match attr {
            ParamAttr::ByVal { size, align } => (size, align),
            ParamAttr::SRet { size, align } => {
                if idx != 0 {
                    return Err(VerifyError::TypeMismatch {
                        func: fn_name.to_string(),
                        block: block_name.to_string(),
                        detail: format!("`{attr}` is only valid on parameter #0 (got #{idx})"),
                    });
                }
                if !ret_tys.is_empty() {
                    return Err(VerifyError::TypeMismatch {
                        func: fn_name.to_string(),
                        block: block_name.to_string(),
                        detail: format!("`{attr}` requires `void` return type, got `{ret_tys:?}`"),
                    });
                }
                (size, align)
            }
            ParamAttr::NoAlias { .. } | ParamAttr::NoUndef => continue,
        };
        if size == 0 || align == 0 || !align.is_power_of_two() {
            return Err(VerifyError::TypeMismatch {
                func: fn_name.to_string(),
                block: block_name.to_string(),
                detail: format!(
                    "invalid `{attr}` (size must be > 0 and align must be power of two)"
                ),
            });
        }
    }
    Ok(())
}

fn verify_fn_attrs(
    fn_name: &str,
    block_name: &str,
    attrs: FnAttrs,
    ret_tys: &[Type],
    is_extern: bool,
) -> Result<(), VerifyError> {
    if attrs.ret_noundef && ret_tys.is_empty() {
        return Err(VerifyError::TypeMismatch {
            func: fn_name.to_string(),
            block: block_name.to_string(),
            detail: "function attribute `noundef` requires a non-void return type".into(),
        });
    }
    if is_extern && attrs.inline == InlineHint::AlwaysInline {
        return Err(VerifyError::TypeMismatch {
            func: fn_name.to_string(),
            block: block_name.to_string(),
            detail: "function attribute `alwaysinline` is only valid on defined functions, not `extern fn`".into(),
        });
    }
    Ok(())
}

fn verify_loop_hint(
    fn_name: &str,
    block_name: &str,
    term: &Term,
    hint: LoopHint,
) -> Result<(), VerifyError> {
    if hint.is_empty() {
        return Ok(());
    }
    if !matches!(term, Term::Br(_) | Term::BrIf { .. }) {
        return Err(VerifyError::TypeMismatch {
            func: fn_name.to_string(),
            block: block_name.to_string(),
            detail: "`[loop(...)]` hints are only valid on `br` or `br_if` terminators".into(),
        });
    }
    if let Some(w) = hint.vectorize_width {
        if w == 0 || !w.is_power_of_two() {
            return Err(VerifyError::TypeMismatch {
                func: fn_name.to_string(),
                block: block_name.to_string(),
                detail: format!("`vectorize_width={w}` must be a positive power of two"),
            });
        }
    }
    if let Some(ic) = hint.interleave_count {
        if ic == 0 {
            return Err(VerifyError::TypeMismatch {
                func: fn_name.to_string(),
                block: block_name.to_string(),
                detail: "`interleave` count must be greater than 0".into(),
            });
        }
    }
    if let Some(UnrollHint::Count(n)) = hint.unroll {
        if n == 0 {
            return Err(VerifyError::TypeMismatch {
                func: fn_name.to_string(),
                block: block_name.to_string(),
                detail: "`unroll` count must be greater than 0".into(),
            });
        }
    }
    Ok(())
}

/// Strictly verifies structural, type, CFG, and SSA dominance invariants of a module,
/// returning the first error if verification fails.
pub fn verify_module(module: &Module) -> Result<(), VerifyError> {
    verify_module_all(module).map_err(|mut errs| errs.remove(0).error)
}

/// Strictly verifies a module and collects ALL structural, type, CFG, SSA dominance, and
/// scoped-region errors together with their exact IR [`VerifySite`]s.
pub fn verify_module_all(module: &Module) -> Result<(), Vec<LocatedVerifyError>> {
    let mut errors: Vec<LocatedVerifyError> = Vec::new();
    let mut seen_names = HashSet::new();
    let mut seen_linker_syms = HashSet::new();

    for (di, d) in module.data.iter().enumerate() {
        let site = Some(VerifySite::Data(DataId(di as u32)));
        if !is_valid_ir_symbol(&d.name) {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidSymbol(d.name.clone()),
                site,
            });
        }
        if !is_valid_c_ident(&d.symbol) {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidSymbol(d.symbol.clone()),
                site,
            });
        }
        if !seen_names.insert(d.name.clone()) {
            errors.push(LocatedVerifyError {
                error: VerifyError::DuplicateSymbol(d.name.clone()),
                site,
            });
        }
        if !seen_linker_syms.insert(d.symbol.clone()) {
            errors.push(LocatedVerifyError {
                error: VerifyError::DuplicateLinkerSymbol(d.symbol.clone()),
                site,
            });
        }
        if d.align == 0 || !d.align.is_power_of_two() {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidDataDecl {
                    name: d.name.clone(),
                    detail: format!("alignment `{}` must be a non-zero power of two", d.align),
                },
                site,
            });
        }
        if d.linkage == DataLinkage::Extern && !d.items.is_empty() {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidDataDecl {
                    name: d.name.clone(),
                    detail: "extern data declaration cannot have an initializer".into(),
                },
                site,
            });
        }
    }

    for (si, schema) in module.soas.iter().enumerate() {
        let site = Some(VerifySite::Soa(SoaId(si as u32)));
        if !is_valid_ir_symbol(&schema.name) {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidSymbol(schema.name.clone()),
                site,
            });
        }
        if !seen_names.insert(schema.name.clone()) {
            errors.push(LocatedVerifyError {
                error: VerifyError::DuplicateSymbol(schema.name.clone()),
                site,
            });
        }
        if schema.fields.is_empty() {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidSoaSchema {
                    name: schema.name.clone(),
                    field: "<empty>".into(),
                },
                site,
            });
        }
        let mut fnames = HashSet::new();
        for f in &schema.fields {
            if !is_valid_c_ident(&f.name)
                || !fnames.insert(f.name.clone())
                || !f.ty.is_value_type()
                || f.ty.is_scalable_vec()
                || matches!(f.ty, Type::Soa(_) | Type::Stream(_) | Type::Region)
            {
                errors.push(LocatedVerifyError {
                    error: VerifyError::InvalidSoaSchema {
                        name: schema.name.clone(),
                        field: f.name.clone(),
                    },
                    site,
                });
            }
        }
    }

    // Validate module-level DWARF debug type declarations (unique names, valid alignments & refs, no non-pointer cycles).
    let mut seen_dbg_types: HashSet<String> = HashSet::new();
    for (di, dt) in module.debug_types.iter().enumerate() {
        if !is_valid_ir_symbol(&dt.name) {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidSymbol(dt.name.clone()),
                site: None,
            });
        }
        if !seen_dbg_types.insert(dt.name.clone()) {
            errors.push(LocatedVerifyError {
                error: VerifyError::DuplicateSymbol(dt.name.clone()),
                site: None,
            });
        }
        let check_ref = |r: &DebugTypeRef, errors: &mut Vec<LocatedVerifyError>| match r {
            DebugTypeRef::Primitive(ty) => {
                if !is_valid_extern_type(*ty) {
                    errors.push(LocatedVerifyError {
                        error: VerifyError::TypeMismatch {
                            func: format!("dbg_type @{}", dt.name),
                            block: "<dbg_type>".into(),
                            detail: format!("invalid primitive debug type `{ty}`"),
                        },
                        site: None,
                    });
                }
            }
            DebugTypeRef::Named(tid) => {
                if (tid.0 as usize) >= module.debug_types.len() {
                    errors.push(LocatedVerifyError {
                        error: VerifyError::TypeMismatch {
                            func: format!("dbg_type @{}", dt.name),
                            block: "<dbg_type>".into(),
                            detail: format!("referenced dbg_type #{} out of bounds", tid.0),
                        },
                        site: None,
                    });
                }
            }
        };
        match &dt.kind {
            DebugTypeKind::Struct {
                align_bytes,
                fields,
                ..
            }
            | DebugTypeKind::Union {
                align_bytes,
                fields,
                ..
            } => {
                if *align_bytes == 0 || !align_bytes.is_power_of_two() {
                    errors.push(LocatedVerifyError {
                        error: VerifyError::TypeMismatch {
                            func: format!("dbg_type @{}", dt.name),
                            block: "<dbg_type>".into(),
                            detail: format!(
                                "alignment `{align_bytes}` must be a non-zero power of two"
                            ),
                        },
                        site: None,
                    });
                }
                for f in fields {
                    check_ref(&f.ty, &mut errors);
                    if let DebugTypeRef::Named(tid) = f.ty {
                        if tid.0 as usize == di {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::TypeMismatch {
                                    func: format!("dbg_type @{}", dt.name),
                                    block: "<dbg_type>".into(),
                                    detail: format!(
                                        "direct self-referential field `{}` without pointer indirection",
                                        f.name
                                    ),
                                },
                                site: None,
                            });
                        }
                    }
                }
            }
            DebugTypeKind::Array {
                elem, align_bytes, ..
            } => {
                if *align_bytes == 0 || !align_bytes.is_power_of_two() {
                    errors.push(LocatedVerifyError {
                        error: VerifyError::TypeMismatch {
                            func: format!("dbg_type @{}", dt.name),
                            block: "<dbg_type>".into(),
                            detail: format!(
                                "alignment `{align_bytes}` must be a non-zero power of two"
                            ),
                        },
                        site: None,
                    });
                }
                check_ref(elem, &mut errors);
            }
            DebugTypeKind::Pointer { pointee } => {
                check_ref(pointee, &mut errors);
            }
        }
    }

    // Validate module-level TBAA type declarations (unique names, valid parents, acyclic hierarchy).
    let mut seen_tbaa_types: HashSet<String> = HashSet::new();
    for (ti, tb) in module.tbaa_types.iter().enumerate() {
        if !is_valid_ir_symbol(&tb.name) {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidSymbol(tb.name.clone()),
                site: None,
            });
        }
        if !seen_tbaa_types.insert(tb.name.clone()) {
            errors.push(LocatedVerifyError {
                error: VerifyError::DuplicateSymbol(tb.name.clone()),
                site: None,
            });
        }
        if let Some(pid) = tb.parent {
            if (pid.0 as usize) >= module.tbaa_types.len() {
                errors.push(LocatedVerifyError {
                    error: VerifyError::TypeMismatch {
                        func: format!("tbaa @{}", tb.name),
                        block: "<tbaa>".into(),
                        detail: format!("parent tbaa #{} out of bounds", pid.0),
                    },
                    site: None,
                });
            } else {
                let mut cur = Some(pid);
                let mut steps = 0usize;
                while let Some(id) = cur {
                    if id.0 as usize == ti || steps > module.tbaa_types.len() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::TypeMismatch {
                                func: format!("tbaa @{}", tb.name),
                                block: "<tbaa>".into(),
                                detail: format!("cyclic parent chain on tbaa `@{}`", tb.name),
                            },
                            site: None,
                        });
                        break;
                    }
                    cur = module.tbaa_types.get(id.0 as usize).and_then(|p| p.parent);
                    steps += 1;
                }
            }
        }
    }

    for (ei, ext) in module.externs.iter().enumerate() {
        let site = Some(VerifySite::Extern(ExternId(ei as u32)));
        if !is_valid_ir_symbol(&ext.name) {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidSymbol(ext.name.clone()),
                site,
            });
        }
        if !is_valid_c_ident(&ext.symbol) {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidSymbol(ext.symbol.clone()),
                site,
            });
        }
        if !seen_names.insert(ext.name.clone()) {
            errors.push(LocatedVerifyError {
                error: VerifyError::DuplicateSymbol(ext.name.clone()),
                site,
            });
        }
        if !seen_linker_syms.insert(ext.symbol.clone()) {
            errors.push(LocatedVerifyError {
                error: VerifyError::DuplicateLinkerSymbol(ext.symbol.clone()),
                site,
            });
        }
        for &ty in &ext.params {
            if !is_valid_extern_type(ty) {
                errors.push(LocatedVerifyError {
                    error: VerifyError::InvalidExternType {
                        name: ext.name.clone(),
                        ty,
                    },
                    site,
                });
            }
        }
        for &ty in &ext.rets {
            if !is_valid_extern_type(ty) {
                errors.push(LocatedVerifyError {
                    error: VerifyError::InvalidExternType {
                        name: ext.name.clone(),
                        ty,
                    },
                    site,
                });
            }
        }
        if let Err(error) = verify_param_attrs(
            &ext.name,
            "<extern>",
            &ext.params,
            &ext.param_attrs,
            &ext.rets,
        ) {
            errors.push(LocatedVerifyError { error, site });
        }
        if let Err(error) = verify_fn_attrs(&ext.name, "<extern>", ext.attrs, &ext.rets, true) {
            errors.push(LocatedVerifyError { error, site });
        }
    }

    for (fi, func) in module.functions.iter().enumerate() {
        let site = Some(VerifySite::Func(FuncId(fi as u32)));
        if !is_valid_ir_symbol(&func.name) {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidSymbol(func.name.clone()),
                site,
            });
        }
        if !seen_names.insert(func.name.clone()) {
            errors.push(LocatedVerifyError {
                error: VerifyError::DuplicateSymbol(func.name.clone()),
                site,
            });
        }
        let fn_linker_sym = func.linker_symbol();
        if !seen_linker_syms.insert(fn_linker_sym.clone()) {
            errors.push(LocatedVerifyError {
                error: VerifyError::DuplicateLinkerSymbol(fn_linker_sym),
                site,
            });
        }
        if func.name == "main" && func.is_tail {
            errors.push(LocatedVerifyError {
                error: VerifyError::MainCannotBeTail,
                site,
            });
        }
        if func.name == "main" && func.linkage != FnLinkage::Export {
            errors.push(LocatedVerifyError {
                error: VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: "<signature>".into(),
                    detail: "`@main` must have `export` linkage".into(),
                },
                site,
            });
        }
        for &ty in &func.rets {
            if !is_valid_non_stream_type(module, ty) {
                errors.push(LocatedVerifyError {
                    error: VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: "<signature>".into(),
                        detail: format!("invalid return type `{ty}` in function return list"),
                    },
                    site,
                });
            }
        }
        let f_param_tys: Vec<Type> = func
            .params
            .iter()
            .map(|v| func.value_type(*v).unwrap_or(Type::Void))
            .collect();
        if let Err(error) = verify_param_attrs(
            &func.name,
            "<signature>",
            &f_param_tys,
            &func.param_attrs,
            &func.rets,
        ) {
            errors.push(LocatedVerifyError { error, site });
        }
        if func.is_tail
            && func
                .param_attrs
                .iter()
                .any(|a| matches!(a, Some(ParamAttr::ByVal { .. } | ParamAttr::SRet { .. })))
        {
            errors.push(LocatedVerifyError {
                error: VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: "<signature>".into(),
                    detail: "`byval`/`sret` parameter attributes are not supported on `tail fn`"
                        .into(),
                },
                site,
            });
        }
    }

    // Validate optional module-level custom `trap_handler` target and ABI signature.
    if let Some(handler) = module.trap_handler {
        const WANT_PARAMS: [Type; 6] = [
            Type::Ptr,
            Type::U64,
            Type::Ptr,
            Type::U64,
            Type::U32,
            Type::U32,
        ];
        let site = Some(VerifySite::TrapHandler);
        match handler {
            Callee::Func(fid) => {
                match module.functions.get(fid.0 as usize) {
                    None => {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::TypeMismatch {
                                func: "<trap_handler>".into(),
                                block: "<module>".into(),
                                detail: format!(
                                    "`trap_handler` references unknown function #{}",
                                    fid.0
                                ),
                            },
                            site,
                        });
                    }
                    Some(f) => {
                        let param_tys: Vec<Type> = f
                            .params
                            .iter()
                            .map(|v| f.value_type(*v).unwrap_or(Type::Void))
                            .collect();
                        if f.is_tail {
                            errors.push(LocatedVerifyError {
                            error: VerifyError::TypeMismatch {
                                func: f.name.clone(),
                                block: "<trap_handler>".into(),
                                detail: "`trap_handler` cannot target a `tail fn` (must use standard C ABI)".into(),
                            },
                            site,
                        });
                        } else if f.param_attrs.iter().any(|a| {
                            matches!(a, Some(ParamAttr::ByVal { .. } | ParamAttr::SRet { .. }))
                        }) {
                            errors.push(LocatedVerifyError {
                            error: VerifyError::TypeMismatch {
                                func: f.name.clone(),
                                block: "<trap_handler>".into(),
                                detail: "`trap_handler` cannot use `byval`/`sret` parameter attributes".into(),
                            },
                            site,
                        });
                        } else if param_tys.as_slice() != WANT_PARAMS || !f.rets.is_empty() {
                            errors.push(LocatedVerifyError {
                            error: VerifyError::TypeMismatch {
                                func: f.name.clone(),
                                block: "<trap_handler>".into(),
                                detail: format!(
                                    "`trap_handler` must have signature `(ptr, u64, ptr, u64, u32, u32) -> void`, got `({:?}) -> {:?}`",
                                    param_tys, f.rets
                                ),
                            },
                            site,
                        });
                        }
                    }
                }
            }
            Callee::Extern(eid) => match module.externs.get(eid.0 as usize) {
                None => {
                    errors.push(LocatedVerifyError {
                        error: VerifyError::TypeMismatch {
                            func: "<trap_handler>".into(),
                            block: "<module>".into(),
                            detail: format!("`trap_handler` references unknown extern #{}", eid.0),
                        },
                        site,
                    });
                }
                Some(ext) => {
                    if ext.variadic {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::TypeMismatch {
                                func: ext.name.clone(),
                                block: "<trap_handler>".into(),
                                detail: "`trap_handler` cannot target a variadic `extern fn`"
                                    .into(),
                            },
                            site,
                        });
                    } else if ext.param_attrs.iter().any(|a| {
                        matches!(a, Some(ParamAttr::ByVal { .. } | ParamAttr::SRet { .. }))
                    }) {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::TypeMismatch {
                                func: ext.name.clone(),
                                block: "<trap_handler>".into(),
                                detail:
                                    "`trap_handler` cannot use `byval`/`sret` parameter attributes"
                                        .into(),
                            },
                            site,
                        });
                    } else if ext.params.as_slice() != WANT_PARAMS || !ext.rets.is_empty() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::TypeMismatch {
                                func: ext.name.clone(),
                                block: "<trap_handler>".into(),
                                detail: format!(
                                    "`trap_handler` must have signature `(ptr, u64, ptr, u64, u32, u32) -> void`, got `({:?}) -> {:?}`",
                                    ext.params, ext.rets
                                ),
                            },
                            site,
                        });
                    }
                }
            },
        }
    }

    // Validate static data relocation targets now that all symbols are registered.
    for (di, d) in module.data.iter().enumerate() {
        let site = Some(VerifySite::Data(DataId(di as u32)));
        for item in &d.items {
            if let DataInit::SymAddr { target, .. } = *item {
                match target {
                    DataRelocTarget::Data(did) => {
                        let Some(target_data) = module.data_decl(did) else {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::InvalidDataDecl {
                                    name: d.name.clone(),
                                    detail: format!("unknown data relocation target #{did:?}"),
                                },
                                site,
                            });
                            continue;
                        };
                        if target_data.thread_local {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::InvalidDataDecl {
                                    name: d.name.clone(),
                                    detail: format!(
                                        "static data relocation cannot reference thread-local data `@{}`",
                                        target_data.name
                                    ),
                                },
                                site,
                            });
                        }
                    }
                    DataRelocTarget::Func(fid) => {
                        let Some(f) = module.functions.get(fid.0 as usize) else {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::InvalidDataDecl {
                                    name: d.name.clone(),
                                    detail: format!("unknown func relocation target #{fid:?}"),
                                },
                                site,
                            });
                            continue;
                        };
                        if f.is_tail {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::InvalidDataDecl {
                                    name: d.name.clone(),
                                    detail: format!(
                                        "`func @{}` relocation cannot target `tail fn` (use `tail_func`)",
                                        f.name
                                    ),
                                },
                                site,
                            });
                        }
                    }
                    DataRelocTarget::TailFunc(fid) => {
                        let Some(f) = module.functions.get(fid.0 as usize) else {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::InvalidDataDecl {
                                    name: d.name.clone(),
                                    detail: format!("unknown tail_func relocation target #{fid:?}"),
                                },
                                site,
                            });
                            continue;
                        };
                        if !f.is_tail {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::InvalidDataDecl {
                                    name: d.name.clone(),
                                    detail: format!(
                                        "`tail_func @{}` relocation requires `tail fn` (use `func`)",
                                        f.name
                                    ),
                                },
                                site,
                            });
                        }
                    }
                    DataRelocTarget::Extern(eid) => {
                        if module.externs.get(eid.0 as usize).is_none() {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::InvalidDataDecl {
                                    name: d.name.clone(),
                                    detail: format!("unknown extern relocation target #{eid:?}"),
                                },
                                site,
                            });
                        }
                    }
                }
            }
        }
    }

    for (fi, func) in module.functions.iter().enumerate() {
        verify_function_all(module, FuncId(fi as u32), func, &mut errors);
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Verifies cross-module symbol linkage & ABI signature compatibility across a set of modules:
/// - Rejects duplicate `export fn` / `export data` linker symbols across modules;
/// - Ensures every `extern fn` matching an `export fn` in another module agrees on parameter types,
///   return types, C-ABI parameter attributes (`byval`/`sret`), non-variadic status, and calling convention;
/// - Ensures every `extern data` matching an `export data` agrees on thread-local (`tls`) status.
pub fn verify_modules_link(modules: &[(&str, &Module)]) -> Result<(), Vec<VerifyError>> {
    let mut errors = Vec::new();

    struct ExportedFn<'a> {
        mod_name: &'a str,
        linkage: FnLinkage,
        params: Vec<Type>,
        param_attrs: &'a [Option<ParamAttr>],
        rets: &'a [Type],
        is_tail: bool,
    }
    struct ExportedData<'a> {
        mod_name: &'a str,
        linkage: DataLinkage,
        thread_local: bool,
        writable: bool,
    }

    let mut exported_fns: HashMap<String, ExportedFn<'_>> = HashMap::new();
    let mut exported_data: HashMap<&str, ExportedData<'_>> = HashMap::new();

    for &(mod_name, module) in modules {
        for f in &module.functions {
            if matches!(f.linkage, FnLinkage::Export | FnLinkage::LinkOnce) || f.name == "main" {
                let sym = f.linker_symbol();
                let params: Vec<Type> = f
                    .params
                    .iter()
                    .map(|v| f.value_type(*v).unwrap_or(Type::Void))
                    .collect();
                if let Some(prev) = exported_fns.get_mut(&sym) {
                    let both_strong =
                        prev.linkage == FnLinkage::Export && f.linkage == FnLinkage::Export;
                    if both_strong {
                        errors.push(VerifyError::LinkMismatch {
                            detail: format!(
                                "duplicate exported function `@{}` (symbol `{sym}`) defined in both `{}` and `{}`",
                                f.name, prev.mod_name, mod_name
                            ),
                        });
                    } else {
                        // Multiple `linkonce` (or `export` + `linkonce`) definitions are legal iff their ABI matches.
                        let attrs_match = (0..params.len().max(prev.params.len())).all(|i| {
                            f.param_attrs.get(i).copied().flatten()
                                == prev.param_attrs.get(i).copied().flatten()
                        });
                        if params != prev.params
                            || f.rets.as_slice() != prev.rets
                            || f.is_tail != prev.is_tail
                            || !attrs_match
                        {
                            errors.push(VerifyError::LinkMismatch {
                                detail: format!(
                                    "conflicting signatures for linkonce/exported function `@{}` (symbol `{sym}`) between `{}` and `{}`",
                                    f.name, prev.mod_name, mod_name
                                ),
                            });
                        }
                        if f.linkage == FnLinkage::Export {
                            prev.linkage = FnLinkage::Export;
                            prev.mod_name = mod_name;
                        }
                    }
                } else if let Some(prev) = exported_data.get(sym.as_str()) {
                    errors.push(VerifyError::LinkMismatch {
                        detail: format!(
                            "symbol `{sym}` exported as data in `{}` and as function `@{}` in `{}`",
                            prev.mod_name, f.name, mod_name
                        ),
                    });
                } else {
                    exported_fns.insert(
                        sym,
                        ExportedFn {
                            mod_name,
                            linkage: if f.name == "main" {
                                FnLinkage::Export
                            } else {
                                f.linkage
                            },
                            params,
                            param_attrs: &f.param_attrs,
                            rets: &f.rets,
                            is_tail: f.is_tail,
                        },
                    );
                }
            }
        }
        for d in &module.data {
            if matches!(d.linkage, DataLinkage::Export | DataLinkage::LinkOnce) {
                if let Some(prev) = exported_data.get_mut(d.symbol.as_str()) {
                    let both_strong =
                        prev.linkage == DataLinkage::Export && d.linkage == DataLinkage::Export;
                    if both_strong {
                        errors.push(VerifyError::LinkMismatch {
                            detail: format!(
                                "duplicate exported data symbol `{}` defined in both `{}` and `{}`",
                                d.symbol, prev.mod_name, mod_name
                            ),
                        });
                    } else {
                        if d.thread_local != prev.thread_local || d.writable != prev.writable {
                            errors.push(VerifyError::LinkMismatch {
                                detail: format!(
                                    "conflicting tls/mutability for linkonce/exported data symbol `{}` between `{}` and `{}`",
                                    d.symbol, prev.mod_name, mod_name
                                ),
                            });
                        }
                        if d.linkage == DataLinkage::Export {
                            prev.linkage = DataLinkage::Export;
                            prev.mod_name = mod_name;
                        }
                    }
                } else if let Some(prev) = exported_fns.get(d.symbol.as_str()) {
                    errors.push(VerifyError::LinkMismatch {
                        detail: format!(
                            "symbol `{}` exported as function in `{}` and as data in `{}`",
                            d.symbol, prev.mod_name, mod_name
                        ),
                    });
                } else {
                    exported_data.insert(
                        d.symbol.as_str(),
                        ExportedData {
                            mod_name,
                            linkage: d.linkage,
                            thread_local: d.thread_local,
                            writable: d.writable,
                        },
                    );
                }
            }
        }
    }

    let mut seen_extern_fns: HashMap<&str, (&str, &crate::ir::ExternFn)> = HashMap::new();
    let mut seen_extern_data: HashMap<&str, (&str, &crate::ir::DataDecl)> = HashMap::new();

    for &(mod_name, module) in modules {
        for ext in &module.externs {
            if let Some(&(prev_mod, prev_ext)) = seen_extern_fns.get(ext.symbol.as_str()) {
                let attrs_match = (0..ext.params.len().max(prev_ext.params.len())).all(|i| {
                    ext.param_attrs.get(i).copied().flatten()
                        == prev_ext.param_attrs.get(i).copied().flatten()
                });
                if ext.params != prev_ext.params
                    || ext.rets != prev_ext.rets
                    || ext.variadic != prev_ext.variadic
                    || !attrs_match
                {
                    errors.push(VerifyError::LinkMismatch {
                        detail: format!(
                            "conflicting `extern fn` declarations for symbol `{}` between `{prev_mod}` and `{mod_name}`",
                            ext.symbol
                        ),
                    });
                }
            } else if let Some(&(prev_mod, _)) = seen_extern_data.get(ext.symbol.as_str()) {
                errors.push(VerifyError::LinkMismatch {
                    detail: format!(
                        "symbol `{}` declared as `extern data` in `{prev_mod}` and as `extern fn` in `{mod_name}`",
                        ext.symbol
                    ),
                });
            } else {
                seen_extern_fns.insert(ext.symbol.as_str(), (mod_name, ext));
            }
            if let Some(exp) = exported_fns.get(ext.symbol.as_str()) {
                if exp.is_tail {
                    errors.push(VerifyError::LinkMismatch {
                        detail: format!(
                            "`{mod_name}` declares C-ABI `extern fn @{}` (symbol `{}`), but `{}` exports it as `tail fn`",
                            ext.name, ext.symbol, exp.mod_name
                        ),
                    });
                }
                if ext.variadic {
                    errors.push(VerifyError::LinkMismatch {
                        detail: format!(
                            "`{mod_name}` declares variadic `extern fn @{}` (symbol `{}`), but `{}` exports a non-variadic Bedrock function",
                            ext.name, ext.symbol, exp.mod_name
                        ),
                    });
                }
                let attrs_match = (0..ext.params.len().max(exp.params.len())).all(|i| {
                    ext.param_attrs.get(i).copied().flatten()
                        == exp.param_attrs.get(i).copied().flatten()
                });
                if ext.params != exp.params || ext.rets.as_slice() != exp.rets || !attrs_match {
                    errors.push(VerifyError::LinkMismatch {
                        detail: format!(
                            "`{mod_name}` declares `extern fn @{}` (symbol `{}`) as `({:?}) -> {:?}`, but `{}` exports it as `({:?}) -> {:?}`",
                            ext.name, ext.symbol, ext.params, ext.rets, exp.mod_name, exp.params, exp.rets
                        ),
                    });
                }
            } else if let Some(exp_d) = exported_data.get(ext.symbol.as_str()) {
                errors.push(VerifyError::LinkMismatch {
                    detail: format!(
                        "`{mod_name}` declares `extern fn @{}` (symbol `{}`), but `{}` exports `{}` as `data`",
                        ext.name, ext.symbol, exp_d.mod_name, ext.symbol
                    ),
                });
            }
        }
        for d in &module.data {
            if d.linkage == DataLinkage::Extern {
                if let Some(&(prev_mod, prev_d)) = seen_extern_data.get(d.symbol.as_str()) {
                    if d.thread_local != prev_d.thread_local {
                        errors.push(VerifyError::LinkMismatch {
                            detail: format!(
                                "conflicting `extern data` tls attribute for symbol `{}` between `{prev_mod}` and `{mod_name}`",
                                d.symbol
                            ),
                        });
                    }
                    if d.writable != prev_d.writable {
                        errors.push(VerifyError::LinkMismatch {
                            detail: format!(
                                "conflicting `extern data` mutability for symbol `{}` between `{prev_mod}` and `{mod_name}`",
                                d.symbol
                            ),
                        });
                    }
                } else if let Some(&(prev_mod, _)) = seen_extern_fns.get(d.symbol.as_str()) {
                    errors.push(VerifyError::LinkMismatch {
                        detail: format!(
                            "symbol `{}` declared as `extern fn` in `{prev_mod}` and as `extern data` in `{mod_name}`",
                            d.symbol
                        ),
                    });
                } else {
                    seen_extern_data.insert(d.symbol.as_str(), (mod_name, d));
                }
                if let Some(exp) = exported_data.get(d.symbol.as_str()) {
                    if d.thread_local != exp.thread_local {
                        errors.push(VerifyError::LinkMismatch {
                            detail: format!(
                                "`{mod_name}` declares `extern data @{}` (symbol `{}`) with tls={}, but `{}` exports it with tls={}",
                                d.name, d.symbol, d.thread_local, exp.mod_name, exp.thread_local
                            ),
                        });
                    }
                    if d.writable && !exp.writable {
                        errors.push(VerifyError::LinkMismatch {
                            detail: format!(
                                "`{mod_name}` declares mutable `extern data mut @{}` (symbol `{}`), but `{}` exports it as read-only",
                                d.name, d.symbol, exp.mod_name
                            ),
                        });
                    }
                } else if let Some(exp_f) = exported_fns.get(d.symbol.as_str()) {
                    errors.push(VerifyError::LinkMismatch {
                        detail: format!(
                            "`{mod_name}` declares `extern data @{}` (symbol `{}`), but `{}` exports `{}` as a function",
                            d.name, d.symbol, exp_f.mod_name, d.symbol
                        ),
                    });
                }
            }
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn verify_function_all(
    module: &Module,
    fid: FuncId,
    func: &Function,
    errors: &mut Vec<LocatedVerifyError>,
) {
    let fn_site = Some(VerifySite::Func(fid));
    for detail in &func.deferred_ssa_errors {
        errors.push(LocatedVerifyError {
            error: VerifyError::SsaConstruction {
                func: func.name.clone(),
                detail: detail.clone(),
            },
            site: fn_site,
        });
    }

    if func.value_types.len() != func.value_names.len() {
        errors.push(LocatedVerifyError {
            error: VerifyError::ValueTableMismatch {
                func: func.name.clone(),
                types: func.value_types.len(),
                names: func.value_names.len(),
            },
            site: fn_site,
        });
        return;
    }

    if func.blocks.is_empty() {
        errors.push(LocatedVerifyError {
            error: VerifyError::EmptyFunction {
                name: func.name.clone(),
            },
            site: fn_site,
        });
        return;
    }

    if !func.blocks[0].params.is_empty() {
        errors.push(LocatedVerifyError {
            error: VerifyError::EntryBlockHasParams {
                func: func.name.clone(),
                block: func.blocks[0].name.clone(),
            },
            site: Some(VerifySite::Block(fid, BlockId(0))),
        });
    }

    let mut block_names = HashSet::new();
    for (bi, b) in func.blocks.iter().enumerate() {
        let bsite = Some(VerifySite::Block(fid, BlockId(bi as u32)));
        if !is_valid_c_ident(&b.name) {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidSymbol(b.name.clone()),
                site: bsite,
            });
        }
        if !block_names.insert(b.name.clone()) {
            errors.push(LocatedVerifyError {
                error: VerifyError::DuplicateBlockName {
                    func: func.name.clone(),
                    block: b.name.clone(),
                },
                site: bsite,
            });
        }
    }

    for (bi, block) in func.blocks.iter().enumerate() {
        let bid = BlockId(bi as u32);
        if block.inst_locs.len() > block.insts.len() {
            errors.push(LocatedVerifyError {
                error: VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: block.name.clone(),
                    detail: format!(
                        "`inst_locs` length ({}) exceeds `insts` length ({})",
                        block.inst_locs.len(),
                        block.insts.len()
                    ),
                },
                site: Some(VerifySite::Block(fid, bid)),
            });
        }
    }

    let mut def_loc: HashMap<ValueId, (usize, usize)> = HashMap::new();
    let mut structural_fatal = false;

    let mut record_def = |v: ValueId,
                          loc: (usize, usize),
                          allow_stream: bool,
                          allow_region: bool,
                          site: Option<VerifySite>| {
        let Some(ty) = func.value_type(v) else {
            errors.push(LocatedVerifyError {
                error: VerifyError::ValueOutOfBounds {
                    func: func.name.clone(),
                    val: v.0,
                },
                site,
            });
            structural_fatal = true;
            return;
        };
        if !ty.is_value_type()
            || (!allow_stream && matches!(ty, Type::Stream(_)))
            || (!allow_region && matches!(ty, Type::Region))
        {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidValueType {
                    func: func.name.clone(),
                    val: func.display_value(v),
                    ty,
                },
                site,
            });
        }
        if let Type::Soa(sid) = ty {
            if module.soa_schema(sid).is_none() {
                errors.push(LocatedVerifyError {
                    error: VerifyError::InvalidValueType {
                        func: func.name.clone(),
                        val: func.display_value(v),
                        ty,
                    },
                    site,
                });
            }
        }
        if def_loc.insert(v, loc).is_some() {
            errors.push(LocatedVerifyError {
                error: VerifyError::DuplicateValueDef {
                    func: func.name.clone(),
                    val: func.display_value(v),
                },
                site,
            });
        }
    };

    for &p in &func.params {
        record_def(p, (0, 0), false, false, fn_site);
    }

    for (bi, block) in func.blocks.iter().enumerate() {
        let bid = BlockId(bi as u32);
        for &p in &block.params {
            record_def(p, (bi, 0), false, false, Some(VerifySite::Block(fid, bid)));
        }
        for (ii, inst) in block.insts.iter().enumerate() {
            let allow_stream = matches!(
                inst,
                Inst::StreamSlice { .. }
                    | Inst::StreamSoa { .. }
                    | Inst::StreamRange { .. }
                    | Inst::StreamMap { .. }
                    | Inst::StreamFilter { .. }
            );
            let allow_region = matches!(inst, Inst::RegionEnter { .. });
            for &dst in inst.results() {
                record_def(
                    dst,
                    (bi, ii + 1),
                    allow_stream,
                    allow_region,
                    Some(VerifySite::Inst(fid, bid, ii)),
                );
            }
        }
    }

    let num_blocks = func.blocks.len();
    for (bi, block) in func.blocks.iter().enumerate() {
        let bid = BlockId(bi as u32);
        let mut invalid_target = None;
        block.term.visit_successors(|target| {
            if target.0 as usize >= num_blocks && invalid_target.is_none() {
                invalid_target = Some(target.0);
            }
        });
        if let Some(target) = invalid_target {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidTargetBlock {
                    func: func.name.clone(),
                    block: block.name.clone(),
                    target,
                },
                site: Some(VerifySite::Term(fid, bid)),
            });
            structural_fatal = true;
        }
    }

    if structural_fatal {
        return;
    }

    let cfg = CfgInfo::compute(func);

    let unreachable_reaches = |src: usize, dst: usize| -> bool {
        let mut visited = vec![false; func.blocks.len()];
        let mut stack = vec![src];
        visited[src] = true;
        while let Some(b) = stack.pop() {
            let mut found = false;
            func.blocks[b].term.visit_successors(|succ| {
                let s = succ.0 as usize;
                if s == dst {
                    found = true;
                } else if s < func.blocks.len() && !visited[s] {
                    visited[s] = true;
                    stack.push(s);
                }
            });
            if found {
                return true;
            }
        }
        false
    };

    let check_use = |v: ValueId, use_bi: usize, use_pos: usize| -> Result<Type, VerifyError> {
        let ty = func.value_type(v).ok_or(VerifyError::ValueOutOfBounds {
            func: func.name.clone(),
            val: v.0,
        })?;
        let Some(&(def_bi, def_pos)) = def_loc.get(&v) else {
            return Err(VerifyError::UseNotDominated {
                func: func.name.clone(),
                block: func.blocks[use_bi].name.clone(),
                val: func.display_value(v),
            });
        };
        let dominated = if !cfg.reachable[use_bi] {
            if def_bi == use_bi {
                def_pos < use_pos
            } else {
                def_bi == 0 || cfg.reachable[def_bi] || unreachable_reaches(def_bi, use_bi)
            }
        } else if def_bi == use_bi {
            def_pos < use_pos
        } else {
            cfg.dominates(def_bi, use_bi)
        };
        if !dominated {
            return Err(VerifyError::UseNotDominated {
                func: func.name.clone(),
                block: func.blocks[use_bi].name.clone(),
                val: func.display_value(v),
            });
        }
        Ok(ty)
    };

    let mut had_oob_use = false;
    for (bi, block) in func.blocks.iter().enumerate() {
        let bid = BlockId(bi as u32);
        for (ii, inst) in block.insts.iter().enumerate() {
            if let Err(error) = verify_inst(module, func, bi, ii, inst, &check_use) {
                if matches!(error, VerifyError::ValueOutOfBounds { .. }) {
                    had_oob_use = true;
                }
                errors.push(LocatedVerifyError {
                    error,
                    site: Some(VerifySite::Inst(fid, bid, ii)),
                });
            }
        }
        if let Err(error) = verify_term(module, func, bi, &block.term, &check_use) {
            if matches!(error, VerifyError::ValueOutOfBounds { .. }) {
                had_oob_use = true;
            }
            errors.push(LocatedVerifyError {
                error,
                site: Some(VerifySite::Term(fid, bid)),
            });
        }
        if let Some(hint) = block.loop_hint {
            if let Err(error) = verify_loop_hint(&func.name, &block.name, &block.term, hint) {
                errors.push(LocatedVerifyError {
                    error,
                    site: Some(VerifySite::Term(fid, bid)),
                });
            }
        }
    }
    if let Err(error) = verify_fn_attrs(&func.name, "<fn>", func.attrs, &func.rets, false) {
        errors.push(LocatedVerifyError {
            error,
            site: fn_site,
        });
    }

    // Validate `debug_vars` metadata (`dbg_var` bindings).
    for dv in &func.debug_vars {
        match func.value_type(dv.value) {
            None => {
                errors.push(LocatedVerifyError {
                    error: VerifyError::ValueOutOfBounds {
                        func: func.name.clone(),
                        val: dv.value.0,
                    },
                    site: fn_site,
                });
            }
            Some(ty) => {
                if !is_valid_non_stream_type(module, ty) {
                    errors.push(LocatedVerifyError {
                        error: VerifyError::InvalidValueType {
                            func: func.name.clone(),
                            val: func.display_value(dv.value),
                            ty,
                        },
                        site: fn_site,
                    });
                } else if !def_loc.contains_key(&dv.value) {
                    errors.push(LocatedVerifyError {
                        error: VerifyError::UseNotDominated {
                            func: func.name.clone(),
                            block: "<dbg_var>".into(),
                            val: func.display_value(dv.value),
                        },
                        site: fn_site,
                    });
                }
            }
        }
        if let Some(arg_idx) = dv.arg_index {
            if arg_idx == 0 || (arg_idx as usize) > func.params.len() || arg_idx > u16::MAX as u32 {
                errors.push(LocatedVerifyError {
                    error: VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: "<dbg_var>".into(),
                        detail: format!(
                            "`dbg_var \"{}\"` arg index {arg_idx} out of range 1..={}",
                            dv.name,
                            func.params.len().min(u16::MAX as usize)
                        ),
                    },
                    site: fn_site,
                });
            }
        }
        if let Some(tid) = dv.dbg_type {
            if (tid.0 as usize) >= module.debug_types.len() {
                errors.push(LocatedVerifyError {
                    error: VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: "<dbg_var>".into(),
                        detail: format!(
                            "`dbg_var \"{}\"` references out-of-bounds dbg_type #{}",
                            dv.name, tid.0
                        ),
                    },
                    site: fn_site,
                });
            }
        }
    }

    // Disallow `Type::Region` in function parameters, block parameters, and returns;
    // run compile-time scoped region lifetime & escape verification whenever regions appear.
    for &p in &func.params {
        if func.value_type(p) == Some(Type::Region) {
            errors.push(LocatedVerifyError {
                error: VerifyError::RegionEscape {
                    func: func.name.clone(),
                    block: "<signature>".into(),
                    detail: "`region` handles are lexical and cannot be function parameters".into(),
                },
                site: fn_site,
            });
        }
    }
    for (bi, b) in func.blocks.iter().enumerate() {
        for &p in &b.params {
            if func.value_type(p) == Some(Type::Region) {
                errors.push(LocatedVerifyError {
                    error: VerifyError::RegionEscape {
                        func: func.name.clone(),
                        block: b.name.clone(),
                        detail: "`region` handles cannot be passed as block parameters".into(),
                    },
                    site: Some(VerifySite::Block(fid, BlockId(bi as u32))),
                });
            }
        }
    }
    let has_regions = func.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            matches!(
                i,
                Inst::RegionEnter { .. } | Inst::RegionAlloc { .. } | Inst::RegionExit { .. }
            )
        })
    });
    if has_regions && !had_oob_use {
        verify_scoped_regions(fid, func, &cfg, errors);
    }

    // Reject `stack_alloc`-derived pointers escaping into `musttail` calls in `tail fn`.
    if func.is_tail && !had_oob_use {
        let has_stack_alloc = func
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| matches!(i, Inst::StackAlloc { .. })));
        if has_stack_alloc {
            if let Err(err) = verify_musttail_stack_escape(module, fid, func, &cfg) {
                errors.push(err);
            }
        }
    }
}

fn verify_inst<F>(
    module: &Module,
    func: &Function,
    bi: usize,
    ii: usize,
    inst: &Inst,
    check_use: &F,
) -> Result<(), VerifyError>
where
    F: Fn(ValueId, usize, usize) -> Result<Type, VerifyError>,
{
    let bname = &func.blocks[bi].name;
    let pos = ii + 1;
    match inst {
        Inst::IConst { dst, ty, value } => {
            let dst_ty = func.value_type(*dst).unwrap();
            if !(ty.is_int_or_ptr() || *ty == Type::Bool) || dst_ty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("invalid iconst `{ty}` (dst `{dst_ty}`)"),
                });
            }
            if !int_lit_fits_type(*ty, *value) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`iconst {ty}` literal `{value}` is out of range for `{ty}`"),
                });
            }
        }
        Inst::FConst { dst, ty, bits } => {
            let dst_ty = func.value_type(*dst).unwrap();
            if !ty.is_float() || dst_ty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("invalid fconst `{ty}` (dst `{dst_ty}`)"),
                });
            }
            if *ty == Type::F32 && (*bits >> 32) != 0 {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`fconst f32` must have zero upper 32 bits, got `0x{bits:016x}`"
                    ),
                });
            }
        }
        Inst::IntBin {
            dst,
            op,
            lhs,
            rhs,
            flags,
        } => {
            let lty = check_use(*lhs, bi, pos)?;
            let rty = check_use(*rhs, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let bool_ok = lty == Type::Bool
                && matches!(
                    op,
                    crate::ir::IntBinOp::And | crate::ir::IntBinOp::Or | crate::ir::IntBinOp::Xor
                );
            let ok_ty = lty.is_int() || bool_ok || (lty.is_int_vec() && op.supports_vec());
            if !ok_ty || lty != rty || dty != lty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`{op}` requires matching int/int-SIMD (or bool for and/or/xor) types (got `{lty}`, `{rty}` -> `{dty}`)"
                            ),
                        });
            }
            if !flags.is_empty()
                && !matches!(
                    op,
                    crate::ir::IntBinOp::Add
                        | crate::ir::IntBinOp::Sub
                        | crate::ir::IntBinOp::Mul
                        | crate::ir::IntBinOp::Shl
                )
            {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`nsw`/`nuw` flags are only valid on add/sub/mul/shl, not `{op}`"
                    ),
                });
            }
        }
        Inst::IntOverflow { dsts, op, lhs, rhs } => {
            let lty = check_use(*lhs, bi, pos)?;
            let rty = check_use(*rhs, bi, pos)?;
            let r0ty = func.value_type(dsts[0]).unwrap();
            let r1ty = func.value_type(dsts[1]).unwrap();
            if !lty.is_int() || lty != rty || r0ty != lty || r1ty != Type::Bool {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`{op}` requires matching scalar int operands -> (T, bool), got (`{lty}`, `{rty}`) -> (`{r0ty}`, `{r1ty}`)"
                            ),
                        });
            }
        }
        Inst::FloatUnary { dst, op, val, .. } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !vty.is_float_or_float_vec() || dty != vty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`{op}` requires float/float-SIMD type with matching dst, got `{vty}` -> `{dty}`"
                            ),
                        });
            }
        }
        Inst::FloatBin {
            dst, op, lhs, rhs, ..
        } => {
            let lty = check_use(*lhs, bi, pos)?;
            let rty = check_use(*rhs, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !lty.is_float_or_float_vec() || lty != rty || dty != lty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`{op}` requires matching float/float-SIMD types (got `{lty}`, `{rty}` -> `{dty}`)"
                            ),
                        });
            }
        }
        Inst::Fma { dst, a, b, c, .. } => {
            let aty = check_use(*a, bi, pos)?;
            let bty = check_use(*b, bi, pos)?;
            let cty = check_use(*c, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !aty.is_float_or_float_vec() || bty != aty || cty != aty || dty != aty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`fma` requires matching float/float-SIMD types (got `{aty}`, `{bty}`, `{cty}` -> `{dty}`)"
                            ),
                        });
            }
        }
        Inst::VReduceAdd { dst, val, fmf } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !vty.is_vec() || vty.vec_elem() != Some(dty) {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`vreduce_add` requires SIMD vector -> element scalar, got `{vty}` -> `{dty}`"
                            ),
                        });
            }
            if !fmf.is_empty() && !vty.is_float_vec() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`vreduce_add` fast-math flags are only valid on float SIMD vectors, got `{vty}`"
                    ),
                });
            }
        }
        Inst::HalfConvert { dst, op, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok = match op {
                HalfConvertOp::Bf16ToF32 => matches!(
                    (vty, dty),
                    (Type::U16, Type::F32)
                        | (Type::V16U8, Type::V8F32)
                        | (Type::V8U16, Type::V8F32)
                        | (Type::V32U8, Type::V16F32)
                ),
                HalfConvertOp::F16ToF32 => (vty, dty) == (Type::U16, Type::F32),
                HalfConvertOp::F32ToF16 => (vty, dty) == (Type::F32, Type::U16),
                HalfConvertOp::F32ToBf16 => matches!(
                    (vty, dty),
                    (Type::F32, Type::U16)
                        | (Type::V8F32, Type::V8U16)
                        | (Type::V16F32, Type::V32U8)
                ),
            };
            if !ok {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`{op}` invalid conversion types `{vty}` -> `{dty}`"),
                });
            }
        }
        Inst::TrapIf { cond, .. } => {
            let cty = check_use(*cond, bi, pos)?;
            if cty != Type::Bool {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`trap_if` condition must be `bool`, got `{cty}`"),
                });
            }
        }
        Inst::Assume { cond } => {
            let cty = check_use(*cond, bi, pos)?;
            if cty != Type::Bool {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`assume` condition must be `bool`, got `{cty}`"),
                });
            }
        }
        Inst::VScale { dst, ty } => {
            let dty = func.value_type(*dst).unwrap();
            if !matches!(ty, Type::I32 | Type::U32 | Type::I64 | Type::U64) || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`vscale` requires `i32`/`u32`/`i64`/`u64` with matching dst, got `{ty}` -> `{dty}`"
                    ),
                });
            }
        }
        Inst::InlineAsm {
            dsts,
            template,
            constraints,
            args,
            ret_tys,
            ..
        } => {
            if template.as_bytes().contains(&0) || constraints.as_bytes().contains(&0) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`asm` template and constraints cannot contain NUL bytes".into(),
                });
            }
            if dsts.len() != ret_tys.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`asm` dst count ({}) does not match return type count ({})",
                        dsts.len(),
                        ret_tys.len()
                    ),
                });
            }
            for (idx, (&d, &rt)) in dsts.iter().zip(ret_tys.iter()).enumerate() {
                let dty = func.value_type(d).unwrap();
                if !is_valid_extern_type(rt) || dty != rt {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`asm` result #{idx} invalid type (expected `{rt}`, dst `{dty}`)"
                        ),
                    });
                }
            }
            for (idx, &arg) in args.iter().enumerate() {
                let aty = check_use(arg, bi, pos)?;
                if !is_valid_extern_type(aty) {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`asm` operand #{idx} has unsupported type `{aty}`"),
                    });
                }
            }
        }
        Inst::Icmp { dst, op, lhs, rhs } => {
            let lty = check_use(*lhs, bi, pos)?;
            let rty = check_use(*rhs, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if lty.is_int_vec() {
                if rty != lty || dty != lty {
                    return Err(VerifyError::TypeMismatch {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "SIMD `icmp {op}` requires matching vector types (got `{lty}`, `{rty}` -> `{dty}`)"
                                ),
                            });
                }
            } else if !(lty.is_int_or_ptr() || lty == Type::Bool) || lty != rty || dty != Type::Bool
            {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`icmp {op}` requires matching int/ptr/bool -> bool (got `{lty}`, `{rty}` -> `{dty}`)"
                            ),
                        });
            }
        }
        Inst::Fcmp {
            dst, op, lhs, rhs, ..
        } => {
            let lty = check_use(*lhs, bi, pos)?;
            let rty = check_use(*rhs, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if let Some(mask_ty) = lty.float_vec_mask() {
                if rty != lty || dty != mask_ty {
                    return Err(VerifyError::TypeMismatch {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "SIMD `fcmp {op}` requires matching float SIMD -> `{mask_ty}` mask (got `{lty}`, `{rty}` -> `{dty}`)"
                                ),
                            });
                }
            } else if !lty.is_float() || lty != rty || dty != Type::Bool {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`fcmp {op}` requires matching float operands -> bool (got `{lty}`, `{rty}` -> `{dty}`)"
                            ),
                        });
            }
        }
        Inst::Select {
            dst,
            cond,
            then_val,
            else_val,
        } => {
            let cty = check_use(*cond, bi, pos)?;
            let tty = check_use(*then_val, bi, pos)?;
            let ety = check_use(*else_val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if cty != Type::Bool
                || !is_valid_non_stream_type(module, tty)
                || tty != ety
                || dty != tty
            {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`select` mismatch (cond `{cty}`, then `{tty}`, else `{ety}`, dst `{dty}`)"
                    ),
                });
            }
        }
        Inst::Zext { dst, ty, val } | Inst::Sext { dst, ty, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let valid_src = vty.is_int() || vty == Type::Bool;
            if !valid_src || !ty.is_int() || dty != *ty || ty.bit_width() <= vty.bit_width() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("invalid int extension `{vty}` -> `{ty}` (dst `{dty}`)"),
                });
            }
        }
        Inst::Trunc { dst, ty, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let valid_dst = ty.is_int() || *ty == Type::Bool;
            if !vty.is_int() || !valid_dst || dty != *ty || ty.bit_width() >= vty.bit_width() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("invalid int truncation `{vty}` -> `{ty}` (dst `{dty}`)"),
                });
            }
        }
        Inst::IntToFloat { dst, ty, val, .. } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !vty.is_int() || !ty.is_float() || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("invalid int-to-float `{vty}` -> `{ty}` (dst `{dty}`)"),
                });
            }
        }
        Inst::FloatToInt { dst, ty, val, .. } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !vty.is_float() || !ty.is_int() || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("invalid float-to-int `{vty}` -> `{ty}` (dst `{dty}`)"),
                });
            }
        }
        Inst::FpExt { dst, ty, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok = matches!(
                (vty, *ty),
                (Type::F32, Type::F64) | (Type::V4F32, Type::V4F64)
            );
            if !ok || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`fpext` requires `f32` -> `f64` or `v4f32` -> `v4f64`, got `{vty}` -> `{ty}` (dst `{dty}`)"
                            ),
                        });
            }
        }
        Inst::FpTrunc { dst, ty, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok = matches!(
                (vty, *ty),
                (Type::F64, Type::F32) | (Type::V4F64, Type::V4F32)
            );
            if !ok || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`fptrunc` requires `f64` -> `f32` or `v4f64` -> `v4f32`, got `{vty}` -> `{ty}` (dst `{dty}`)"
                            ),
                        });
            }
        }
        Inst::Bitcast { dst, ty, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let disallowed = |t: Type| {
                matches!(
                    t,
                    Type::Void
                        | Type::Bool
                        | Type::Ptr
                        | Type::Soa(_)
                        | Type::Stream(_)
                        | Type::Region
                )
            };
            let same_scalable = vty.is_scalable_vec()
                && ty.is_scalable_vec()
                && vty.min_byte_size() == ty.min_byte_size();
            let same_fixed = !vty.is_scalable_vec()
                && !ty.is_scalable_vec()
                && vty.byte_size().is_some()
                && vty.byte_size() == ty.byte_size();
            if disallowed(vty) || disallowed(*ty) || !(same_fixed || same_scalable) || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`bitcast` requires equal-width non-ptr/non-bool value types, got `{vty}` -> `{ty}` (dst `{dty}`)"
                            ),
                        });
            }
        }
        Inst::PtrToInt { dst, ty, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if vty != Type::Ptr || !matches!(ty, Type::I64 | Type::U64) || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`ptr_to_int` requires `ptr` -> `i64`/`u64`, got `{vty}` -> `{ty}` (dst `{dty}`)"
                            ),
                        });
            }
        }
        Inst::IntToPtr { dst, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !matches!(vty, Type::I64 | Type::U64) || dty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`int_to_ptr` requires `i64`/`u64` -> `ptr`, got `{vty}` -> `{dty}`"
                    ),
                });
            }
        }
        Inst::Bswap { dst, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !matches!(
                vty,
                Type::I16
                    | Type::U16
                    | Type::I32
                    | Type::U32
                    | Type::I64
                    | Type::U64
                    | Type::I128
                    | Type::U128
            ) || dty != vty
            {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`bswap` requires 16/32/64/128-bit integer with matching dst, got `{vty}` -> `{dty}`"
                            ),
                        });
            }
        }
        Inst::VSplat { dst, ty, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if ty.vec_elem() != Some(vty) || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`vsplat {ty}` mismatch (got `{vty}` -> `{dty}`)"),
                });
            }
        }
        Inst::VBitmask { dst, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if vty.bitmask_type() != Some(dty) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`vbitmask` requires matching int SIMD -> i32/u64, got `{vty}` -> `{dty}`"
                    ),
                });
            }
        }
        Inst::VExtract { dst, vec, lane } => {
            let vty = check_use(*vec, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok = vty.vec_elem() == Some(dty) && vty.vec_min_lanes().is_some_and(|n| *lane < n);
            if !ok {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`vextract` lane {lane} invalid for `{vty}` -> `{dty}`"),
                });
            }
        }
        Inst::VInsert {
            dst,
            vec,
            val,
            lane,
        } => {
            let vty = check_use(*vec, bi, pos)?;
            let ety = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok = vty.vec_elem() == Some(ety)
                && dty == vty
                && vty.vec_min_lanes().is_some_and(|n| *lane < n);
            if !ok {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`vinsert` lane {lane} invalid for (`{vty}`, `{ety}`) -> `{dty}`"
                    ),
                });
            }
        }
        Inst::VShuffle { dst, a, b, lanes } => {
            let aty = check_use(*a, bi, pos)?;
            let bty = check_use(*b, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok = aty.is_fixed_vec()
                && bty == aty
                && dty == aty
                && aty
                    .vec_lanes()
                    .is_some_and(|n| lanes.len() == n as usize && lanes.iter().all(|&l| l < 2 * n));
            if !ok {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`vshuffle` invalid for (`{aty}`, `{bty}`) with {} lanes -> `{dty}`",
                        lanes.len()
                    ),
                });
            }
        }
        Inst::VSelect {
            dst,
            mask,
            then_val,
            else_val,
        } => {
            let mty = check_use(*mask, bi, pos)?;
            let tty = check_use(*then_val, bi, pos)?;
            let ety = check_use(*else_val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok = mty.is_int_vec()
                && tty.is_vec()
                && ety == tty
                && dty == tty
                && mty.is_scalable_vec() == tty.is_scalable_vec()
                && mty.vec_min_lanes() == tty.vec_min_lanes();
            if !ok {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`vselect` requires int-vec mask matching lane count of vector operands, got (`{mty}`, `{tty}`, `{ety}`) -> `{dty}`"
                            ),
                        });
            }
        }
        Inst::Popcnt { dst, val } | Inst::Ctz { dst, val } | Inst::Clz { dst, val } => {
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if !vty.is_int() || dty != vty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "bitop requires scalar integer type with matching dst, got `{vty}` -> `{dty}`"
                            ),
                        });
            }
        }
        Inst::StackAlloc { dst, size, align } => {
            let dty = func.value_type(*dst).unwrap();
            if dty != Type::Ptr || *size == 0 || *align == 0 || !align.is_power_of_two() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("invalid `stack_alloc {size}, align {align}` (dst `{dty}`)"),
                });
            }
        }
        Inst::DataAddr { dst, data } => {
            if module.data_decl(*data).is_none() {
                return Err(VerifyError::InvalidDataRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    data: *data,
                });
            }
            let dty = func.value_type(*dst).unwrap();
            if dty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`data_addr` must return `ptr`, got `{dty}`"),
                });
            }
        }
        Inst::FuncAddr { dst, callee } => {
            match *callee {
                Callee::Func(target_fn) => {
                    let Some(target) = module.functions.get(target_fn.0 as usize) else {
                        return Err(VerifyError::InvalidFuncRef {
                            func: func.name.clone(),
                            block: bname.clone(),
                            target: target_fn,
                        });
                    };
                    if target.is_tail {
                        return Err(VerifyError::TypeMismatch {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "`func_addr` cannot target `tail fn @{}` (incompatible with C-ABI `call_indirect`)",
                                        target.name
                                    ),
                                });
                    }
                }
                Callee::Extern(eid) => {
                    if module.externs.get(eid.0 as usize).is_none() {
                        return Err(VerifyError::InvalidCallee {
                            func: func.name.clone(),
                            block: bname.clone(),
                            callee: *callee,
                        });
                    }
                }
            }
            let dty = func.value_type(*dst).unwrap();
            if dty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`func_addr` must return `ptr`, got `{dty}`"),
                });
            }
        }
        Inst::TailFuncAddr {
            dst,
            func: target_fn,
        } => {
            let Some(target) = module.functions.get(target_fn.0 as usize) else {
                return Err(VerifyError::InvalidFuncRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    target: *target_fn,
                });
            };
            if !target.is_tail {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`tail_func_addr` requires a `tail fn`, got regular `fn @{}`",
                        target.name
                    ),
                });
            }
            let dty = func.value_type(*dst).unwrap();
            if dty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`tail_func_addr` must return `ptr`, got `{dty}`"),
                });
            }
        }
        Inst::PtrAdd {
            dst, base, offset, ..
        } => {
            let bty = check_use(*base, bi, pos)?;
            let oty = check_use(*offset, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if bty != Type::Ptr || !matches!(oty, Type::U64 | Type::I64) || dty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`ptr_add` requires (ptr, u64|i64) -> ptr, got ({bty}, {oty}) -> {dty}"
                    ),
                });
            }
        }
        Inst::Load {
            dst,
            ty,
            addr,
            attrs,
        } => {
            let aty = check_use(*addr, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if aty != Type::Ptr || !is_valid_non_stream_type(module, *ty) || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`load` mismatch (addr `{aty}`, load `{ty}`, dst `{dty}`)"),
                });
            }
            if attrs.readonly && attrs.volatile {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail:
                        "`load` cannot combine contradictory `readonly` and `volatile` attributes"
                            .into(),
                });
            }
            if let Some(a) = attrs.align {
                if a == 0 || !a.is_power_of_two() {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`load` align must be a positive power of two, got `{a}`"),
                    });
                }
            }
            if attrs.nonnull && *ty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`load` `nonnull` attribute requires `ptr` type, got `{ty}`"),
                });
            }
            if let Some((lo, hi)) = attrs.range {
                if !ty.is_int() {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`load` `range` attribute requires scalar integer type, got `{ty}`"
                        ),
                    });
                }
                if lo == hi || !int_lit_fits_type(*ty, lo) || !int_lit_fits_type(*ty, hi) {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`load` `range={lo}..{hi}` invalid for `{ty}` (bounds must differ and fit in `{ty}`)"
                        ),
                    });
                }
            }
            if let Some(tid) = attrs.tbaa {
                if module.tbaa_type(tid).is_none() {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`load` references unknown tbaa type #{}", tid.0),
                    });
                }
            }
        }
        Inst::Store {
            ty,
            addr,
            val,
            attrs,
        } => {
            let aty = check_use(*addr, bi, pos)?;
            let vty = check_use(*val, bi, pos)?;
            if aty != Type::Ptr || !is_valid_non_stream_type(module, *ty) || vty != *ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`store` mismatch (addr `{aty}`, store `{ty}`, val `{vty}`)"),
                });
            }
            if attrs.readonly {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`store` cannot carry the `readonly` memory attribute".into(),
                });
            }
            if attrs.nonnull {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`store` cannot carry the `nonnull` memory attribute".into(),
                });
            }
            if attrs.range.is_some() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`store` cannot carry the `range` memory attribute".into(),
                });
            }
            if let Some(a) = attrs.align {
                if a == 0 || !a.is_power_of_two() {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`store` align must be a positive power of two, got `{a}`"),
                    });
                }
            }
            if let Some(tid) = attrs.tbaa {
                if module.tbaa_type(tid).is_none() {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`store` references unknown tbaa type #{}", tid.0),
                    });
                }
            }
        }
        Inst::Memcpy { dst, src, len } | Inst::Memmove { dst, src, len } => {
            let dty = check_use(*dst, bi, pos)?;
            let sty = check_use(*src, bi, pos)?;
            let lty = check_use(*len, bi, pos)?;
            if dty != Type::Ptr || sty != Type::Ptr || lty != Type::U64 {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`memcpy`/`memmove` requires (ptr, ptr, u64), got ({dty}, {sty}, {lty})"
                    ),
                });
            }
        }
        Inst::Memset { dst, val, len } => {
            let dty = check_use(*dst, bi, pos)?;
            let vty = check_use(*val, bi, pos)?;
            let lty = check_use(*len, bi, pos)?;
            if dty != Type::Ptr || vty != Type::U8 || lty != Type::U64 {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`memset` requires (ptr, u8, u64), got ({dty}, {vty}, {lty})"),
                });
            }
        }
        Inst::AtomicLoad {
            dst,
            ty,
            addr,
            order,
        } => {
            let aty = check_use(*addr, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if aty != Type::Ptr || !is_atomic_int_or_ptr(*ty) || dty != *ty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`atomic_load` requires ptr -> 8..=64-bit int|ptr, got ({aty}, {ty}) -> {dty}"
                            ),
                        });
            }
            if matches!(order, MemOrder::Release | MemOrder::AcqRel) {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`atomic_load` ordering cannot be `{order}` (use relaxed, acquire, or seq_cst)"
                            ),
                        });
            }
        }
        Inst::AtomicStore {
            ty,
            addr,
            val,
            order,
        } => {
            let aty = check_use(*addr, bi, pos)?;
            let vty = check_use(*val, bi, pos)?;
            if aty != Type::Ptr || !is_atomic_int_or_ptr(*ty) || vty != *ty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`atomic_store` requires (ptr, 8..=64-bit int|ptr), got ({aty}, {ty}, {vty})"
                            ),
                        });
            }
            if matches!(order, MemOrder::Acquire | MemOrder::AcqRel) {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`atomic_store` ordering cannot be `{order}` (use relaxed, release, or seq_cst)"
                            ),
                        });
            }
        }
        Inst::AtomicRmw {
            dst,
            op,
            addr,
            val,
            order: _,
        } => {
            let aty = check_use(*addr, bi, pos)?;
            let vty = check_use(*val, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            let ok_ty = is_atomic_scalar_int(vty) || (*op == AtomicRmwOp::Xchg && vty == Type::Ptr);
            if aty != Type::Ptr || !ok_ty || dty != vty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`atomic_rmw {op}` requires (ptr, 8..=64-bit int) -> matching type, got ({aty}, {vty}) -> {dty}"
                            ),
                        });
            }
        }
        Inst::AtomicCmpxchg {
            dsts,
            addr,
            expected,
            desired,
            success,
            failure,
        } => {
            let aty = check_use(*addr, bi, pos)?;
            let ety = check_use(*expected, bi, pos)?;
            let vty = check_use(*desired, bi, pos)?;
            let r0ty = func.value_type(dsts[0]).unwrap();
            let r1ty = func.value_type(dsts[1]).unwrap();
            if aty != Type::Ptr
                || !is_atomic_int_or_ptr(ety)
                || vty != ety
                || r0ty != ety
                || r1ty != Type::Bool
            {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`atomic_cmpxchg` requires (ptr, T, T) -> (T, bool) for 8..=64-bit int|ptr, got ({aty}, {ety}, {vty}) -> ({r0ty}, {r1ty})"
                            ),
                        });
            }
            let valid_fail = match (success, failure) {
                (_, MemOrder::Release | MemOrder::AcqRel) => false,
                (MemOrder::Relaxed | MemOrder::Release, MemOrder::Relaxed) => true,
                (MemOrder::Acquire | MemOrder::AcqRel, MemOrder::Relaxed | MemOrder::Acquire) => {
                    true
                }
                (MemOrder::SeqCst, MemOrder::Relaxed | MemOrder::Acquire | MemOrder::SeqCst) => {
                    true
                }
                _ => false,
            };
            if !valid_fail {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`atomic_cmpxchg` failure ordering `{failure}` is invalid for success ordering `{success}`"
                            ),
                        });
            }
        }
        Inst::Fence { order } => {
            if *order == MemOrder::Relaxed {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`fence` ordering cannot be `relaxed`".into(),
                });
            }
        }
        Inst::Call {
            dsts,
            callee,
            args,
            arg_attrs,
        } => {
            let (cname, param_tys, ret_tys) =
                module
                    .callee_signature(*callee)
                    .ok_or(VerifyError::InvalidCallee {
                        func: func.name.clone(),
                        block: bname.clone(),
                        callee: *callee,
                    })?;
            let is_variadic = match *callee {
                Callee::Extern(eid) => module.externs[eid.0 as usize].variadic,
                Callee::Func(_) => false,
            };
            if !arg_attrs.is_empty() && arg_attrs.len() != args.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "call `@{cname}` arg_attrs len ({}) must match args len ({})",
                        arg_attrs.len(),
                        args.len()
                    ),
                });
            }
            if is_variadic {
                if args.len() < param_tys.len() {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "variadic call `@{cname}` expected at least {} args, got {}",
                            param_tys.len(),
                            args.len()
                        ),
                    });
                }
                for (idx, (&arg, &expected)) in args.iter().zip(param_tys.iter()).enumerate() {
                    let actual = check_use(arg, bi, pos)?;
                    if actual != expected {
                        return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "call `@{cname}` arg #{idx}: expected `{expected}`, got `{actual}`"
                            ),
                        });
                    }
                    if let Some(Some(attr)) = arg_attrs.get(idx) {
                        return Err(VerifyError::TypeMismatch {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "call `@{cname}` fixed arg #{idx} cannot specify call-site `{attr}` (declare it on the `extern fn` signature)"
                                    ),
                                });
                    }
                }
                for (idx, &arg) in args.iter().enumerate().skip(param_tys.len()) {
                    let actual = check_use(arg, bi, pos)?;
                    if !is_valid_extern_type(actual) {
                        return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "variadic call `@{cname}` arg #{idx}: invalid type `{actual}`"
                            ),
                        });
                    }
                    if let Some(Some(attr)) = arg_attrs.get(idx) {
                        match attr {
                            ParamAttr::ByVal { size, align } => {
                                if actual != Type::Ptr {
                                    return Err(VerifyError::TypeMismatch {
                                                func: func.name.clone(),
                                                block: bname.clone(),
                                                detail: format!(
                                                    "variadic call `@{cname}` arg #{idx} `byval` requires `ptr`, got `{actual}`"
                                                ),
                                            });
                                }
                                if *size == 0 || *align == 0 || !align.is_power_of_two() {
                                    return Err(VerifyError::TypeMismatch {
                                                func: func.name.clone(),
                                                block: bname.clone(),
                                                detail: format!(
                                                    "variadic call `@{cname}` arg #{idx} invalid `byval({size}, {align})`"
                                                ),
                                            });
                                }
                            }
                            other => {
                                return Err(VerifyError::TypeMismatch {
                                            func: func.name.clone(),
                                            block: bname.clone(),
                                            detail: format!(
                                                "variadic call `@{cname}` arg #{idx} only supports `byval(...)`, got `{other}`"
                                            ),
                                        });
                            }
                        }
                    }
                }
            } else {
                if arg_attrs.iter().any(Option::is_some) {
                    return Err(VerifyError::TypeMismatch {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "call-site argument attributes are only allowed on variadic `extern fn` calls (not `@{cname}`)"
                                ),
                            });
                }
                if args.len() != param_tys.len() {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "call `@{cname}` expected {} args, got {}",
                            param_tys.len(),
                            args.len()
                        ),
                    });
                }
                for (idx, (&arg, &expected)) in args.iter().zip(param_tys.iter()).enumerate() {
                    let actual = check_use(arg, bi, pos)?;
                    if actual != expected {
                        return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "call `@{cname}` arg #{idx}: expected `{expected}`, got `{actual}`"
                            ),
                        });
                    }
                }
            }
            if dsts.len() != ret_tys.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "call `@{cname}` returns {} value(s), bound {}",
                        ret_tys.len(),
                        dsts.len()
                    ),
                });
            }
            for (idx, (&d, &r)) in dsts.iter().zip(ret_tys.iter()).enumerate() {
                let dty = func.value_type(d).unwrap();
                if dty != r {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "call `@{cname}` return #{idx}: expected `{r}`, dst is `{dty}`"
                        ),
                    });
                }
            }
        }
        Inst::CallIndirect {
            dsts,
            callee_ptr,
            param_tys,
            param_attrs,
            ret_tys,
            args,
        } => {
            verify_param_attrs(&func.name, bname, param_tys, param_attrs, ret_tys)?;
            let pty = check_use(*callee_ptr, bi, pos)?;
            if pty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`call_indirect` callee must be `ptr`, got `{pty}`"),
                });
            }
            for &expected in param_tys {
                if !is_valid_non_stream_type(module, expected) {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`call_indirect` invalid param type `{expected}`"),
                    });
                }
            }
            for &expected in ret_tys {
                if !is_valid_non_stream_type(module, expected) {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`call_indirect` invalid return type `{expected}`"),
                    });
                }
            }
            if args.len() != param_tys.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`call_indirect` expected {} args, got {}",
                        param_tys.len(),
                        args.len()
                    ),
                });
            }
            for (idx, (&arg, &expected)) in args.iter().zip(param_tys.iter()).enumerate() {
                let actual = check_use(arg, bi, pos)?;
                if actual != expected {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`call_indirect` arg #{idx}: expected `{expected}`, got `{actual}`"
                        ),
                    });
                }
            }
            if dsts.len() != ret_tys.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`call_indirect` returns {} value(s), bound {}",
                        ret_tys.len(),
                        dsts.len()
                    ),
                });
            }
            for (idx, (&d, &r)) in dsts.iter().zip(ret_tys.iter()).enumerate() {
                let dty = func.value_type(d).unwrap();
                if dty != r {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`call_indirect` return #{idx}: expected `{r}`, dst is `{dty}`"
                        ),
                    });
                }
            }
        }
        Inst::SoaAlloc {
            dst,
            schema,
            count,
            allocator,
        } => {
            if module.soa_schema(*schema).is_none() {
                return Err(VerifyError::InvalidSoaRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    schema: *schema,
                    field: 0,
                });
            }
            let cty = check_use(*count, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if cty != Type::U64 || dty != Type::Soa(*schema) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`soa_alloc` requires (u64) -> soa, got ({cty}) -> {dty}"),
                });
            }
            if let Some(alloc_fn) = allocator {
                let aty = check_use(*alloc_fn, bi, pos)?;
                if aty != Type::Ptr {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`soa_alloc` optional allocator must be `ptr`, got `{aty}`"
                        ),
                    });
                }
            }
        }
        Inst::SoaFree { table, deallocator } => {
            let tty = check_use(*table, bi, pos)?;
            if !matches!(tty, Type::Soa(_)) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`soa_free` requires `soa` handle, got `{tty}`"),
                });
            }
            if let Some(dealloc_fn) = deallocator {
                let dty = check_use(*dealloc_fn, bi, pos)?;
                if dty != Type::Ptr {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`soa_free` optional deallocator must be `ptr`, got `{dty}`"
                        ),
                    });
                }
            }
        }
        Inst::SoaLoad {
            dst,
            schema,
            field,
            table,
            index,
        } => {
            let soa = module
                .soa_schema(*schema)
                .ok_or(VerifyError::InvalidSoaRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    schema: *schema,
                    field: *field,
                })?;
            let fdef = soa
                .fields
                .get(*field as usize)
                .ok_or(VerifyError::InvalidSoaRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    schema: *schema,
                    field: *field,
                })?;
            let tty = check_use(*table, bi, pos)?;
            let ity = check_use(*index, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if tty != Type::Soa(*schema) || ity != Type::U64 || dty != fdef.ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`soa_load @{}.{}` mismatch", soa.name, fdef.name),
                });
            }
        }
        Inst::SoaStore {
            schema,
            field,
            table,
            index,
            val,
        } => {
            let soa = module
                .soa_schema(*schema)
                .ok_or(VerifyError::InvalidSoaRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    schema: *schema,
                    field: *field,
                })?;
            let fdef = soa
                .fields
                .get(*field as usize)
                .ok_or(VerifyError::InvalidSoaRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    schema: *schema,
                    field: *field,
                })?;
            let tty = check_use(*table, bi, pos)?;
            let ity = check_use(*index, bi, pos)?;
            let vty = check_use(*val, bi, pos)?;
            if tty != Type::Soa(*schema) || ity != Type::U64 || vty != fdef.ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`soa_store @{}.{}` mismatch", soa.name, fdef.name),
                });
            }
        }
        Inst::StreamSlice {
            dst,
            elem,
            base,
            len,
            ..
        } => {
            let bty = check_use(*base, bi, pos)?;
            let lty = check_use(*len, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if bty != Type::Ptr || lty != Type::U64 || dty != Type::Stream(*elem) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_slice {elem}` mismatch"),
                });
            }
        }
        Inst::StreamSoa {
            dst,
            schema,
            field,
            table,
            len,
        } => {
            let soa = module
                .soa_schema(*schema)
                .ok_or(VerifyError::InvalidSoaRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    schema: *schema,
                    field: *field,
                })?;
            let fdef = soa
                .fields
                .get(*field as usize)
                .ok_or(VerifyError::InvalidSoaRef {
                    func: func.name.clone(),
                    block: bname.clone(),
                    schema: *schema,
                    field: *field,
                })?;
            let Some(elem) = StreamElem::from_type(fdef.ty) else {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`stream_soa @{}.{}` field not streamable",
                        soa.name, fdef.name
                    ),
                });
            };
            let tty = check_use(*table, bi, pos)?;
            let lty = check_use(*len, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if tty != Type::Soa(*schema) || lty != Type::U64 || dty != Type::Stream(elem) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_soa @{}.{}` mismatch", soa.name, fdef.name),
                });
            }
        }
        Inst::StreamRange { dst, start, end } => {
            let sty = check_use(*start, bi, pos)?;
            let ety = check_use(*end, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if sty != Type::U64 || ety != Type::U64 || dty != Type::Stream(StreamElem::U64) {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`stream_range` requires (u64, u64) -> stream<u64>".into(),
                });
            }
        }
        Inst::StreamMap {
            dst,
            stream,
            func: map_fn,
            env,
        } => {
            let sty = check_use(*stream, bi, pos)?;
            let Some(in_elem) = sty.stream_elem() else {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_map` requires stream, got `{sty}`"),
                });
            };
            let mut env_tys = Vec::with_capacity(env.len());
            for &e in env {
                env_tys.push(check_use(e, bi, pos)?);
            }
            let (fname, p_tys, ret_tys) = module.callee_signature(Callee::Func(*map_fn)).ok_or(
                VerifyError::InvalidCallee {
                    func: func.name.clone(),
                    block: bname.clone(),
                    callee: Callee::Func(*map_fn),
                },
            )?;
            let callee_fn = &module.functions[map_fn.0 as usize];
            if callee_fn.is_tail {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_map @{fname}` callback cannot be a `tail fn`"),
                });
            }
            if callee_fn.param_attrs.iter().any(Option::is_some) {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`stream_map @{fname}` callback cannot use `byval`/`sret` parameter attributes"
                            ),
                        });
            }
            let ret_ty = ret_tys.first().copied().unwrap_or(Type::Void);
            let Some(out_elem) = StreamElem::from_type(ret_ty) else {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_map @{fname}` return `{ret_ty}` not streamable"),
                });
            };
            let dty = func.value_type(*dst).unwrap();
            let env_ok = p_tys.len() == 1 + env_tys.len() && p_tys[1..] == env_tys[..];
            if !env_ok || ret_tys.len() != 1 || p_tys[0] != in_elem || dty != Type::Stream(out_elem)
            {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`stream_map @{fname}` signature mismatch: expected `({in_elem}, env={env_tys:?}) -> {out_elem}`, got `{p_tys:?} -> {ret_tys:?}` (dst `{dty}`)"
                            ),
                        });
            }
        }
        Inst::StreamFilter {
            dst,
            stream,
            pred,
            env,
        } => {
            let sty = check_use(*stream, bi, pos)?;
            let Some(in_elem) = sty.stream_elem() else {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_filter` requires stream, got `{sty}`"),
                });
            };
            let mut env_tys = Vec::with_capacity(env.len());
            for &e in env {
                env_tys.push(check_use(e, bi, pos)?);
            }
            let (fname, p_tys, ret_tys) =
                module
                    .callee_signature(Callee::Func(*pred))
                    .ok_or(VerifyError::InvalidCallee {
                        func: func.name.clone(),
                        block: bname.clone(),
                        callee: Callee::Func(*pred),
                    })?;
            let callee_fn = &module.functions[pred.0 as usize];
            if callee_fn.is_tail {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_filter @{fname}` predicate cannot be a `tail fn`"),
                });
            }
            if callee_fn.param_attrs.iter().any(Option::is_some) {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`stream_filter @{fname}` predicate cannot use `byval`/`sret` parameter attributes"
                            ),
                        });
            }
            let dty = func.value_type(*dst).unwrap();
            let env_ok = p_tys.len() == 1 + env_tys.len() && p_tys[1..] == env_tys[..];
            if !env_ok || ret_tys.as_slice() != [Type::Bool] || p_tys[0] != in_elem || dty != sty {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`stream_filter @{fname}` signature mismatch: expected `({in_elem}, env={env_tys:?}) -> bool`, got `{p_tys:?} -> {ret_tys:?}` (dst `{dty}`)"
                            ),
                        });
            }
        }
        Inst::StreamReduce {
            dst,
            stream,
            init,
            func: step_fn,
            env,
        } => {
            let sty = check_use(*stream, bi, pos)?;
            let Some(in_elem) = sty.stream_elem() else {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_reduce` requires stream, got `{sty}`"),
                });
            };
            let ity = check_use(*init, bi, pos)?;
            let mut env_tys = Vec::with_capacity(env.len());
            for &e in env {
                env_tys.push(check_use(e, bi, pos)?);
            }
            let (fname, p_tys, ret_tys) = module.callee_signature(Callee::Func(*step_fn)).ok_or(
                VerifyError::InvalidCallee {
                    func: func.name.clone(),
                    block: bname.clone(),
                    callee: Callee::Func(*step_fn),
                },
            )?;
            let callee_fn = &module.functions[step_fn.0 as usize];
            if callee_fn.is_tail {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`stream_reduce @{fname}` step callback cannot be a `tail fn`"),
                });
            }
            if callee_fn.param_attrs.iter().any(Option::is_some) {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`stream_reduce @{fname}` step callback cannot use `byval`/`sret` parameter attributes"
                            ),
                        });
            }
            let dty = func.value_type(*dst).unwrap();
            let env_ok = p_tys.len() == 2 + env_tys.len() && p_tys[2..] == env_tys[..];
            if !env_ok
                || ret_tys.as_slice() != [ity]
                || p_tys[0] != ity
                || p_tys[1] != in_elem
                || dty != ity
            {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`stream_reduce @{fname}` signature mismatch: expected `({ity}, {in_elem}, env={env_tys:?}) -> {ity}`, got `{p_tys:?} -> {ret_tys:?}` (dst `{dty}`)"
                            ),
                        });
            }
        }
        Inst::StreamCountEq {
            dst,
            stream,
            needle,
        }
        | Inst::StreamFindEq {
            dst,
            stream,
            needle,
        } => {
            let sty = check_use(*stream, bi, pos)?;
            let Some(in_elem) = sty.stream_elem() else {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("stream search op requires stream, got `{sty}`"),
                });
            };
            let nty = check_use(*needle, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if nty != in_elem || dty != Type::U64 {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "stream search op requires needle `{in_elem}` -> `u64`, got `{nty}` -> `{dty}`"
                            ),
                        });
            }
        }
        Inst::RegionEnter {
            dst,
            allocator,
            deallocator,
        } => {
            let dty = func.value_type(*dst).unwrap();
            if dty != Type::Region {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`region_enter` must return `region`, got `{dty}`"),
                });
            }
            if allocator.is_some() != deallocator.is_some() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`region_enter` custom allocator and deallocator hooks must both be provided (pass `iconst ptr null` to use libc fallback for either)".into(),
                });
            }
            if let Some(alloc_fn) = allocator {
                let aty = check_use(*alloc_fn, bi, pos)?;
                if aty != Type::Ptr {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`region_enter` optional allocator must be `ptr`, got `{aty}`"
                        ),
                    });
                }
            }
            if let Some(dealloc_fn) = deallocator {
                let fty = check_use(*dealloc_fn, bi, pos)?;
                if fty != Type::Ptr {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`region_enter` optional deallocator must be `ptr`, got `{fty}`"
                        ),
                    });
                }
            }
        }
        Inst::RegionAlloc {
            dst,
            region,
            size,
            align,
        } => {
            let rty = check_use(*region, bi, pos)?;
            let sty = check_use(*size, bi, pos)?;
            let dty = func.value_type(*dst).unwrap();
            if rty != Type::Region
                || sty != Type::U64
                || dty != Type::Ptr
                || *align == 0
                || !align.is_power_of_two()
            {
                return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "invalid `region_alloc` (region `{rty}`, size `{sty}`, align {align}) -> `{dty}`"
                            ),
                        });
            }
        }
        Inst::RegionExit { region } => {
            let rty = check_use(*region, bi, pos)?;
            if rty != Type::Region {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`region_exit` requires `region`, got `{rty}`"),
                });
            }
        }
    }
    Ok(())
}

fn verify_term<F>(
    module: &Module,
    func: &Function,
    bi: usize,
    term: &Term,
    check_use: &F,
) -> Result<(), VerifyError>
where
    F: Fn(ValueId, usize, usize) -> Result<Type, VerifyError>,
{
    let block = &func.blocks[bi];
    let bname = &block.name;
    let term_pos = block.insts.len() + 1;
    match term {
        Term::Br(target) => {
            verify_branch_target(func, bi, term_pos, target, &check_use)?;
        }
        Term::BrIf {
            cond,
            then_target,
            else_target,
        } => {
            let cty = check_use(*cond, bi, term_pos)?;
            if cty != Type::Bool {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`br_if` condition must be `bool`, got `{cty}`"),
                });
            }
            verify_branch_target(func, bi, term_pos, then_target, &check_use)?;
            verify_branch_target(func, bi, term_pos, else_target, &check_use)?;
        }
        Term::Switch {
            scrutinee,
            default,
            cases,
        } => {
            let sty = check_use(*scrutinee, bi, term_pos)?;
            if !sty.is_int() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`switch` scrutinee must be an integer, got `{sty}`"),
                });
            }
            verify_branch_target(func, bi, term_pos, default, &check_use)?;
            let mut seen_cases: HashSet<u64> = HashSet::with_capacity(cases.len());
            for (val, target) in cases {
                if !int_lit_fits_type(sty, *val as i128) {
                    return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`switch` case value `{val}` is out of range for scrutinee type `{sty}`"
                            ),
                        });
                }
                let norm = match sty {
                    Type::I8 | Type::U8 => (*val as u8) as u64,
                    Type::I16 | Type::U16 => (*val as u16) as u64,
                    Type::I32 | Type::U32 => (*val as u32) as u64,
                    Type::I64 | Type::U64 | Type::I128 | Type::U128 => *val as u64,
                    _ => unreachable!(),
                };
                if !seen_cases.insert(norm) {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`switch` has duplicate case value `{val}` for type `{sty}`"
                        ),
                    });
                }
                verify_branch_target(func, bi, term_pos, target, &check_use)?;
            }
        }
        Term::Ret(vals) => {
            if vals.len() != func.rets.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`ret` expected {} value(s), got {}",
                        func.rets.len(),
                        vals.len()
                    ),
                });
            }
            for (idx, (&v, &expected)) in vals.iter().zip(func.rets.iter()).enumerate() {
                let actual = check_use(v, bi, term_pos)?;
                if actual != expected {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`ret` value #{idx}: expected `{expected}`, got `{actual}`"
                        ),
                    });
                }
            }
        }
        Term::TailCall { callee, args } => {
            match *callee {
                Callee::Extern(eid) => {
                    if let Some(ext) = module.externs.get(eid.0 as usize) {
                        if ext.variadic {
                            return Err(VerifyError::TypeMismatch {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "`tail_call` cannot target variadic extern `@{}`",
                                    ext.name
                                ),
                            });
                        }
                        if ext.param_attrs.iter().any(Option::is_some) {
                            return Err(VerifyError::TypeMismatch {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "`tail_call` cannot target extern `@{}` with `byval`/`sret` parameter attributes",
                                        ext.name
                                    ),
                                });
                        }
                    }
                }
                Callee::Func(target_fid) => {
                    if let Some(target_fn) = module.functions.get(target_fid.0 as usize) {
                        if target_fn.param_attrs.iter().any(Option::is_some) {
                            return Err(VerifyError::TypeMismatch {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "`tail_call` cannot target `@{}` with `byval`/`sret` parameter attributes",
                                        target_fn.name
                                    ),
                                });
                        }
                    }
                }
            }
            let (cname, param_tys, ret_tys) =
                module
                    .callee_signature(*callee)
                    .ok_or(VerifyError::InvalidCallee {
                        func: func.name.clone(),
                        block: bname.clone(),
                        callee: *callee,
                    })?;
            if ret_tys != func.rets {
                return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`tail_call @{cname}` returns `{ret_tys:?}`, enclosing function returns `{:?}`",
                            func.rets
                        ),
                    });
            }
            if args.len() != param_tys.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`tail_call @{cname}` expected {} args, got {}",
                        param_tys.len(),
                        args.len()
                    ),
                });
            }
            for (idx, (&arg, &expected)) in args.iter().zip(param_tys.iter()).enumerate() {
                let actual = check_use(arg, bi, term_pos)?;
                if actual != expected {
                    return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`tail_call @{cname}` arg #{idx}: expected `{expected}`, got `{actual}`"
                            ),
                        });
                }
            }
        }
        Term::TailCallIndirect {
            callee_ptr,
            param_tys,
            ret_tys,
            args,
        } => {
            if !func.is_tail {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: "`tail_call_indirect` is only permitted inside a `tail fn`".into(),
                });
            }
            let pty = check_use(*callee_ptr, bi, term_pos)?;
            if pty != Type::Ptr {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!("`tail_call_indirect` callee must be `ptr`, got `{pty}`"),
                });
            }
            for &expected in param_tys {
                if !is_valid_non_stream_type(module, expected) {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`tail_call_indirect` invalid param type `{expected}`"),
                    });
                }
            }
            for &expected in ret_tys {
                if !is_valid_non_stream_type(module, expected) {
                    return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!("`tail_call_indirect` invalid return type `{expected}`"),
                    });
                }
            }
            if *ret_tys != func.rets {
                return Err(VerifyError::TypeMismatch {
                        func: func.name.clone(),
                        block: bname.clone(),
                        detail: format!(
                            "`tail_call_indirect` returns `{ret_tys:?}`, enclosing function returns `{:?}`",
                            func.rets
                        ),
                    });
            }
            if args.len() != param_tys.len() {
                return Err(VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: bname.clone(),
                    detail: format!(
                        "`tail_call_indirect` expected {} args, got {}",
                        param_tys.len(),
                        args.len()
                    ),
                });
            }
            for (idx, (&arg, &expected)) in args.iter().zip(param_tys.iter()).enumerate() {
                let actual = check_use(arg, bi, term_pos)?;
                if actual != expected {
                    return Err(VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "`tail_call_indirect` arg #{idx}: expected `{expected}`, got `{actual}`"
                            ),
                        });
                }
            }
        }
        Term::Trap { .. } | Term::Unreachable => {}
        Term::Unterminated => {
            return Err(VerifyError::UnterminatedBlock {
                func: func.name.clone(),
                block: bname.clone(),
            });
        }
    }
    Ok(())
}

/// Compile-time lifetime & escape verifier for lexical `region_enter` / `region_alloc` / `region_exit` scopes.
///
/// Tracks per-allocation points-to sets (`alloc_prov`) alongside region provenance (`prov`) so:
/// - Storing a region pointer `%p1` into sibling allocation `%p2` in the same region only taints
///   loads (including type-punned integer/byte loads, atomic loads/rmws/cmpxchg, and streams) from
///   `%p2`, while clean scalar loads from `%p1` (even after reloading `%p1` from `%p2`) remain
///   untainted and returnable;
/// - Any load/atomic/stream read from an allocation that may contain stored region pointers
///   propagates region provenance directly into `prov` (zero unguarded `maybe_punned` leaks);
/// - Active region scopes follow strict LIFO lexical nesting (`Vec<ValueId>` stack).
fn verify_scoped_regions(
    fid: FuncId,
    func: &Function,
    cfg: &CfgInfo,
    errors: &mut Vec<LocatedVerifyError>,
) {
    let nvals = func.value_types.len();
    // Region handle(s) (`region_enter` ValueId) that each value is derived from.
    let mut prov: Vec<HashSet<ValueId>> = vec![HashSet::new(); nvals];
    // Specific `region_alloc` allocation(s) that a pointer value may point into.
    // Empty `alloc_prov` with non-empty `prov` means "unknown allocation within those region(s)".
    let mut alloc_prov: Vec<HashSet<ValueId>> = vec![HashSet::new(); nvals];
    // Allocations (`region_alloc` dst) that have had a region-tainted value stored into them.
    let mut alloc_has_stored_ptrs: HashSet<ValueId> = HashSet::new();
    // For each allocation `a` in `alloc_has_stored_ptrs`, which specific allocations were stored
    // into `a`, and whether any stored pointer had unknown allocation identity.
    let mut stored_targets: HashMap<ValueId, HashSet<ValueId>> = HashMap::new();
    let mut alloc_stored_unknown: HashSet<ValueId> = HashSet::new();
    // Regions where a region-tainted value was stored through a pointer with unknown `alloc_prov`
    // (or into any allocation in that region, used when loading through an unknown-alloc pointer).
    let mut region_any_stored_ptrs: HashSet<ValueId> = HashSet::new();
    let mut region_unknown_store: HashSet<ValueId> = HashSet::new();

    // Helper: does loading from `addr` potentially read a stored region pointer?
    let addr_may_hold_region_ptrs = |addr: ValueId,
                                     prov: &[HashSet<ValueId>],
                                     alloc_prov: &[HashSet<ValueId>],
                                     alloc_has_stored_ptrs: &HashSet<ValueId>,
                                     region_any_stored_ptrs: &HashSet<ValueId>,
                                     region_unknown_store: &HashSet<ValueId>|
     -> Vec<ValueId> {
        let mut out = Vec::new();
        for &r in &prov[addr.0 as usize] {
            let unknown_addr_alloc = alloc_prov[addr.0 as usize].is_empty();
            let hit = region_unknown_store.contains(&r)
                || (unknown_addr_alloc && region_any_stored_ptrs.contains(&r))
                || alloc_prov[addr.0 as usize]
                    .iter()
                    .any(|a| alloc_has_stored_ptrs.contains(a));
            if hit {
                out.push(r);
            }
        }
        out
    };

    // 1. Fixed-point region & allocation provenance propagation across all instructions and block args.
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, block) in func.blocks.iter().enumerate() {
            if !cfg.reachable[bi] {
                continue;
            }
            for inst in &block.insts {
                match inst {
                    Inst::RegionAlloc { dst, region, .. } => {
                        if prov[dst.0 as usize].insert(*region) {
                            changed = true;
                        }
                        if alloc_prov[dst.0 as usize].insert(*dst) {
                            changed = true;
                        }
                    }
                    Inst::Store { addr, val, .. }
                    | Inst::AtomicStore { addr, val, .. }
                    | Inst::AtomicRmw { addr, val, .. } => {
                        if !prov[val.0 as usize].is_empty()
                            && prov[val.0 as usize].len() == 1
                            && prov[addr.0 as usize] == prov[val.0 as usize]
                        {
                            let r = *prov[val.0 as usize].iter().next().unwrap();
                            if region_any_stored_ptrs.insert(r) {
                                changed = true;
                            }
                            if alloc_prov[addr.0 as usize].is_empty() {
                                if region_unknown_store.insert(r) {
                                    changed = true;
                                }
                            } else {
                                let dst_allocs: Vec<ValueId> =
                                    alloc_prov[addr.0 as usize].iter().copied().collect();
                                let val_allocs: Vec<ValueId> =
                                    alloc_prov[val.0 as usize].iter().copied().collect();
                                for a in dst_allocs {
                                    if alloc_has_stored_ptrs.insert(a) {
                                        changed = true;
                                    }
                                    if val_allocs.is_empty() {
                                        if alloc_stored_unknown.insert(a) {
                                            changed = true;
                                        }
                                    } else {
                                        let entry = stored_targets.entry(a).or_default();
                                        for &va in &val_allocs {
                                            if entry.insert(va) {
                                                changed = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // `AtomicRmw` also loads the previous contents at `addr` into `dst`!
                        if let Inst::AtomicRmw { dst, .. } = inst {
                            let tainted = addr_may_hold_region_ptrs(
                                *addr,
                                &prov,
                                &alloc_prov,
                                &alloc_has_stored_ptrs,
                                &region_any_stored_ptrs,
                                &region_unknown_store,
                            );
                            for r in tainted {
                                if prov[dst.0 as usize].insert(r) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    Inst::AtomicCmpxchg {
                        dsts,
                        addr,
                        desired,
                        ..
                    } => {
                        if !prov[desired.0 as usize].is_empty()
                            && prov[desired.0 as usize].len() == 1
                            && prov[addr.0 as usize] == prov[desired.0 as usize]
                        {
                            let r = *prov[desired.0 as usize].iter().next().unwrap();
                            if region_any_stored_ptrs.insert(r) {
                                changed = true;
                            }
                            if alloc_prov[addr.0 as usize].is_empty() {
                                if region_unknown_store.insert(r) {
                                    changed = true;
                                }
                            } else {
                                let dst_allocs: Vec<ValueId> =
                                    alloc_prov[addr.0 as usize].iter().copied().collect();
                                let val_allocs: Vec<ValueId> =
                                    alloc_prov[desired.0 as usize].iter().copied().collect();
                                for a in dst_allocs {
                                    if alloc_has_stored_ptrs.insert(a) {
                                        changed = true;
                                    }
                                    if val_allocs.is_empty() {
                                        if alloc_stored_unknown.insert(a) {
                                            changed = true;
                                        }
                                    } else {
                                        let entry = stored_targets.entry(a).or_default();
                                        for &va in &val_allocs {
                                            if entry.insert(va) {
                                                changed = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // `AtomicCmpxchg` loads old value into `dsts[0]`!
                        let tainted = addr_may_hold_region_ptrs(
                            *addr,
                            &prov,
                            &alloc_prov,
                            &alloc_has_stored_ptrs,
                            &region_any_stored_ptrs,
                            &region_unknown_store,
                        );
                        for r in tainted {
                            if prov[dsts[0].0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                    }
                    Inst::Memcpy { dst, src, .. } | Inst::Memmove { dst, src, .. } => {
                        let tainted = addr_may_hold_region_ptrs(
                            *src,
                            &prov,
                            &alloc_prov,
                            &alloc_has_stored_ptrs,
                            &region_any_stored_ptrs,
                            &region_unknown_store,
                        );
                        if !tainted.is_empty()
                            && prov[src.0 as usize].len() == 1
                            && prov[dst.0 as usize] == prov[src.0 as usize]
                        {
                            let r = tainted[0];
                            if region_any_stored_ptrs.insert(r) {
                                changed = true;
                            }
                            if alloc_prov[dst.0 as usize].is_empty() {
                                if region_unknown_store.insert(r) {
                                    changed = true;
                                }
                            } else {
                                let dst_allocs: Vec<ValueId> =
                                    alloc_prov[dst.0 as usize].iter().copied().collect();
                                for a in dst_allocs {
                                    if alloc_has_stored_ptrs.insert(a) {
                                        changed = true;
                                    }
                                    if alloc_stored_unknown.insert(a) {
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    Inst::Load { dst, ty, addr, .. } | Inst::AtomicLoad { dst, ty, addr, .. } => {
                        let tainted = addr_may_hold_region_ptrs(
                            *addr,
                            &prov,
                            &alloc_prov,
                            &alloc_has_stored_ptrs,
                            &region_any_stored_ptrs,
                            &region_unknown_store,
                        );
                        for r in tainted {
                            if prov[dst.0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                        // For typed `ptr` loads from known allocations whose stored pointees are
                        // all known, propagate the exact pointee allocations so subsequent scalar
                        // loads from the pointed-to allocation stay precise (no false positives).
                        if *ty == Type::Ptr
                            && !alloc_prov[addr.0 as usize].is_empty()
                            && !prov[addr.0 as usize]
                                .iter()
                                .any(|r| region_unknown_store.contains(r))
                        {
                            let any_unknown = alloc_prov[addr.0 as usize]
                                .iter()
                                .any(|a| alloc_stored_unknown.contains(a));
                            if !any_unknown {
                                let mut targets = Vec::new();
                                for a in &alloc_prov[addr.0 as usize] {
                                    if let Some(ts) = stored_targets.get(a) {
                                        targets.extend(ts.iter().copied());
                                    }
                                }
                                for t in targets {
                                    if alloc_prov[dst.0 as usize].insert(t) {
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    Inst::PtrAdd {
                        dst, base, offset, ..
                    } => {
                        let mut merged: Vec<ValueId> =
                            prov[base.0 as usize].iter().copied().collect();
                        merged.extend(prov[offset.0 as usize].iter().copied());
                        for r in merged {
                            if prov[dst.0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                        if prov[offset.0 as usize].is_empty() {
                            let allocs: Vec<ValueId> =
                                alloc_prov[base.0 as usize].iter().copied().collect();
                            for a in allocs {
                                if alloc_prov[dst.0 as usize].insert(a) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    Inst::IntToPtr { dst, val } => {
                        let merged: Vec<ValueId> = prov[val.0 as usize].iter().copied().collect();
                        for r in merged {
                            if prov[dst.0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                    }
                    Inst::Select {
                        dst,
                        then_val,
                        else_val,
                        ..
                    } => {
                        let mut p_merged: Vec<ValueId> =
                            prov[then_val.0 as usize].iter().copied().collect();
                        p_merged.extend(prov[else_val.0 as usize].iter().copied());
                        for r in p_merged {
                            if prov[dst.0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                        if !alloc_prov[then_val.0 as usize].is_empty()
                            && !alloc_prov[else_val.0 as usize].is_empty()
                        {
                            let mut a_merged: Vec<ValueId> =
                                alloc_prov[then_val.0 as usize].iter().copied().collect();
                            a_merged.extend(alloc_prov[else_val.0 as usize].iter().copied());
                            for a in a_merged {
                                if alloc_prov[dst.0 as usize].insert(a) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    Inst::StreamSlice { dst, base, .. } => {
                        let src: Vec<ValueId> = prov[base.0 as usize].iter().copied().collect();
                        for r in src {
                            if prov[dst.0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                        let src_a: Vec<ValueId> =
                            alloc_prov[base.0 as usize].iter().copied().collect();
                        for a in src_a {
                            if alloc_prov[dst.0 as usize].insert(a) {
                                changed = true;
                            }
                        }
                    }
                    Inst::StreamMap {
                        dst, stream, env, ..
                    }
                    | Inst::StreamFilter {
                        dst, stream, env, ..
                    } => {
                        let mut merged: Vec<ValueId> =
                            prov[stream.0 as usize].iter().copied().collect();
                        for &e in env {
                            merged.extend(prov[e.0 as usize].iter().copied());
                        }
                        for r in merged {
                            if prov[dst.0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                        let src_a: Vec<ValueId> =
                            alloc_prov[stream.0 as usize].iter().copied().collect();
                        for a in src_a {
                            if alloc_prov[dst.0 as usize].insert(a) {
                                changed = true;
                            }
                        }
                    }
                    Inst::StreamReduce { dst, stream, .. } => {
                        // If a stream reads from an allocation holding stored region pointers,
                        // conservatively taint `dst` as well (in addition to rejecting in Pass 2).
                        let tainted = addr_may_hold_region_ptrs(
                            *stream,
                            &prov,
                            &alloc_prov,
                            &alloc_has_stored_ptrs,
                            &region_any_stored_ptrs,
                            &region_unknown_store,
                        );
                        for r in tainted {
                            if prov[dst.0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                    }
                    Inst::Icmp { .. }
                    | Inst::Fcmp { .. }
                    | Inst::RegionEnter { .. }
                    | Inst::RegionExit { .. }
                    | Inst::SoaLoad { .. }
                    | Inst::StreamCountEq { .. }
                    | Inst::StreamFindEq { .. }
                    | Inst::Call { .. }
                    | Inst::CallIndirect { .. }
                    | Inst::Memset { .. }
                    | Inst::Fence { .. }
                    | Inst::TrapIf { .. }
                    | Inst::Assume { .. }
                    | Inst::VScale { .. }
                    | Inst::SoaAlloc { .. }
                    | Inst::SoaFree { .. }
                    | Inst::SoaStore { .. }
                    | Inst::StreamSoa { .. }
                    | Inst::StreamRange { .. } => {}
                    _ => {
                        // All other pure dataflow ops (IntBin, IntOverflow, Bitcast, PtrToInt,
                        // Zext/Sext/Trunc, Bswap, BitCount, SIMD lane ops, float ops, etc.):
                        // conservatively propagate provenance from every operand to every result.
                        let dsts = inst.results();
                        if !dsts.is_empty() {
                            let mut p_merged: Vec<ValueId> = Vec::new();
                            inst.visit_uses(|u| {
                                p_merged.extend(prov[u.0 as usize].iter().copied());
                            });
                            for &d in dsts {
                                for &r in &p_merged {
                                    if prov[d.0 as usize].insert(r) {
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let mut propagate_target = |t: &BranchTarget| {
                let dest = &func.blocks[t.block.0 as usize];
                for (&arg, &param) in t.args.iter().zip(dest.params.iter()) {
                    let src_p: Vec<ValueId> = prov[arg.0 as usize].iter().copied().collect();
                    for r in src_p {
                        if prov[param.0 as usize].insert(r) {
                            changed = true;
                        }
                    }
                    let src_a: Vec<ValueId> = alloc_prov[arg.0 as usize].iter().copied().collect();
                    for a in src_a {
                        if alloc_prov[param.0 as usize].insert(a) {
                            changed = true;
                        }
                    }
                }
            };
            match &block.term {
                Term::Br(t) => propagate_target(t),
                Term::BrIf {
                    then_target,
                    else_target,
                    ..
                } => {
                    propagate_target(then_target);
                    propagate_target(else_target);
                }
                Term::Switch { default, cases, .. } => {
                    propagate_target(default);
                    for (_, t) in cases {
                        propagate_target(t);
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
    }

    // 2. Forward active-region LIFO stack dataflow checking enter/exit balance, nesting,
    //    use-after-exit, and no-escape (collecting all errors).
    let mut live_in: Vec<Option<Vec<ValueId>>> = vec![None; func.blocks.len()];
    live_in[0] = Some(Vec::new());
    let mut worklist = vec![0usize];

    while let Some(bi) = worklist.pop() {
        let mut active = live_in[bi].clone().unwrap();
        let block = &func.blocks[bi];
        let bid = BlockId(bi as u32);
        let bname = &block.name;

        for (ii, inst) in block.insts.iter().enumerate() {
            let inst_site = Some(VerifySite::Inst(fid, bid, ii));
            // Check every operand with region provenance refers ONLY to currently active regions.
            let mut reported_uaf = HashSet::new();
            inst.visit_uses(|u| {
                for &r in &prov[u.0 as usize] {
                    if !active.contains(&r) && reported_uaf.insert((u, r)) {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "value {} derived from region {} used after `region_exit`",
                                    func.display_value(u),
                                    func.display_value(r)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
            });

            match inst {
                Inst::RegionEnter { dst, .. } => {
                    if active.contains(dst) {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region {} entered while already active",
                                    func.display_value(*dst)
                                ),
                            },
                            site: inst_site,
                        });
                    } else {
                        active.push(*dst);
                    }
                }
                Inst::RegionAlloc { region, .. } => {
                    if !active.contains(region) {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "`region_alloc` on exited or inactive region {}",
                                    func.display_value(*region)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::RegionExit { region } => {
                    if active.last() == Some(region) {
                        active.pop();
                    } else if let Some(pos) = active.iter().position(|r| r == region) {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "non-LIFO `region_exit` of outer region {} while inner region {} is still active",
                                    func.display_value(*region),
                                    func.display_value(*active.last().unwrap())
                                ),
                            },
                            site: inst_site,
                        });
                        active.remove(pos);
                    } else {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "`region_exit` on already-exited or inactive region {}",
                                    func.display_value(*region)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::Store { ty, addr, val, .. } => {
                    if !prov[val.0 as usize].is_empty() {
                        // Storing a region-derived pointer is only safe as a typed `ptr` into memory belonging strictly to the same region.
                        let same_region = *ty == Type::Ptr
                            && prov[val.0 as usize].len() == 1
                            && prov[addr.0 as usize] == prov[val.0 as usize];
                        if !same_region {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::RegionEscape {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "region-allocated pointer {} cannot escape via `store` into non-region/outer memory {}",
                                        func.display_value(*val),
                                        func.display_value(*addr)
                                    ),
                                },
                                site: inst_site,
                            });
                        }
                    }
                }
                Inst::Memcpy { dst, src, .. } | Inst::Memmove { dst, src, .. } => {
                    let src_has_stored = !addr_may_hold_region_ptrs(
                        *src,
                        &prov,
                        &alloc_prov,
                        &alloc_has_stored_ptrs,
                        &region_any_stored_ptrs,
                        &region_unknown_store,
                    )
                    .is_empty();
                    if src_has_stored {
                        let same_region = prov[src.0 as usize].len() == 1
                            && prov[dst.0 as usize] == prov[src.0 as usize];
                        if !same_region {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::RegionEscape {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "cannot `memcpy`/`memmove` from region memory {} containing region pointers into outer memory {}",
                                        func.display_value(*src),
                                        func.display_value(*dst)
                                    ),
                                },
                                site: inst_site,
                            });
                        }
                    }
                }
                Inst::SoaAlloc {
                    allocator: Some(a), ..
                } => {
                    if !prov[a.0 as usize].is_empty() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region-allocated value {} cannot be passed as `soa_alloc` allocator",
                                    func.display_value(*a)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::SoaFree {
                    deallocator: Some(d),
                    ..
                } => {
                    if !prov[d.0 as usize].is_empty() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region-allocated value {} cannot be passed as `soa_free` deallocator",
                                    func.display_value(*d)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::SoaStore { val, .. } => {
                    if !prov[val.0 as usize].is_empty() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region-allocated value {} cannot escape via `soa_store`",
                                    func.display_value(*val)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::Call { args, .. } | Inst::CallIndirect { args, .. } => {
                    for &a in args {
                        if !prov[a.0 as usize].is_empty() {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::RegionEscape {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "region-allocated value {} cannot escape via function call",
                                        func.display_value(a)
                                    ),
                                },
                                site: inst_site,
                            });
                        }
                    }
                }
                Inst::StreamMap { stream, env, .. } | Inst::StreamFilter { stream, env, .. } => {
                    for &e in env {
                        if !prov[e.0 as usize].is_empty() {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::RegionEscape {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "region-allocated value {} cannot be captured in stream stage environment",
                                        func.display_value(e)
                                    ),
                                },
                                site: inst_site,
                            });
                        }
                    }
                    if !addr_may_hold_region_ptrs(
                        *stream,
                        &prov,
                        &alloc_prov,
                        &alloc_has_stored_ptrs,
                        &region_any_stored_ptrs,
                        &region_unknown_store,
                    )
                    .is_empty()
                    {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "stream {} over region memory containing stored region pointers cannot pass elements to stage callback",
                                    func.display_value(*stream)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::StreamReduce {
                    stream, init, env, ..
                } => {
                    if !prov[init.0 as usize].is_empty() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region-allocated value {} cannot escape via `stream_reduce` init",
                                    func.display_value(*init)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                    for &e in env {
                        if !prov[e.0 as usize].is_empty() {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::RegionEscape {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "region-allocated value {} cannot be captured in `stream_reduce` environment",
                                        func.display_value(e)
                                    ),
                                },
                                site: inst_site,
                            });
                        }
                    }
                    if !addr_may_hold_region_ptrs(
                        *stream,
                        &prov,
                        &alloc_prov,
                        &alloc_has_stored_ptrs,
                        &region_any_stored_ptrs,
                        &region_unknown_store,
                    )
                    .is_empty()
                    {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "stream {} over region memory containing stored region pointers cannot pass elements to `stream_reduce` callback",
                                    func.display_value(*stream)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::AtomicStore { val, .. } | Inst::AtomicRmw { val, .. } => {
                    if !prov[val.0 as usize].is_empty() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region-allocated pointer {} cannot escape through atomic store/rmw",
                                    func.display_value(*val)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::AtomicCmpxchg { desired, .. } if !prov[desired.0 as usize].is_empty() => {
                    errors.push(LocatedVerifyError {
                        error: VerifyError::RegionEscape {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "region-allocated pointer {} cannot escape through `atomic_cmpxchg`",
                                func.display_value(*desired)
                            ),
                        },
                        site: inst_site,
                    });
                }
                _ => {}
            }
        }

        let term_site = Some(VerifySite::Term(fid, bid));
        // Check terminator uses and escape/leak rules.
        let mut reported_term_uaf = HashSet::new();
        block.term.visit_uses(|u| {
            for &r in &prov[u.0 as usize] {
                if !active.contains(&r) && reported_term_uaf.insert((u, r)) {
                    errors.push(LocatedVerifyError {
                        error: VerifyError::RegionEscape {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "value {} derived from region {} used in terminator after `region_exit`",
                                func.display_value(u),
                                func.display_value(r)
                            ),
                        },
                        site: term_site,
                    });
                }
            }
        });

        match &block.term {
            Term::Ret(vals) => {
                for &v in vals {
                    if !prov[v.0 as usize].is_empty() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region-allocated pointer {} cannot be returned",
                                    func.display_value(v)
                                ),
                            },
                            site: term_site,
                        });
                    }
                }
                if !active.is_empty() {
                    errors.push(LocatedVerifyError {
                        error: VerifyError::RegionEscape {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "{} scoped region(s) still active at `ret` (missing `region_exit`)",
                                active.len()
                            ),
                        },
                        site: term_site,
                    });
                }
            }
            Term::TailCall { args, .. } | Term::TailCallIndirect { args, .. } => {
                for &a in args {
                    if !prov[a.0 as usize].is_empty() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region-allocated pointer {} cannot escape via tail call",
                                    func.display_value(a)
                                ),
                            },
                            site: term_site,
                        });
                    }
                }
                if !active.is_empty() {
                    errors.push(LocatedVerifyError {
                        error: VerifyError::RegionEscape {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "{} scoped region(s) still active at tail call (missing `region_exit`)",
                                active.len()
                            ),
                        },
                        site: term_site,
                    });
                }
            }
            Term::Trap { .. } | Term::Unreachable | Term::Unterminated => {
                // Trapping/unreachable aborts; open regions do not leak past a trap.
            }
            Term::Br(_) | Term::BrIf { .. } | Term::Switch { .. } => {
                let mut succs = Vec::new();
                block.term.visit_successors(|s| succs.push(s.0 as usize));
                for sbi in succs {
                    match &live_in[sbi] {
                        None => {
                            live_in[sbi] = Some(active.clone());
                            worklist.push(sbi);
                        }
                        Some(existing) if existing != &active => {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::RegionEscape {
                                    func: func.name.clone(),
                                    block: func.blocks[sbi].name.clone(),
                                    detail: "inconsistent active scoped regions across control-flow merge".into(),
                                },
                                site: Some(VerifySite::Block(fid, BlockId(sbi as u32))),
                            });
                        }
                        Some(_) => {}
                    }
                }
            }
        }
    }
}

/// Rejects passing `stack_alloc`-derived pointers into `musttail` calls in `tail fn`s,
/// which would become dangling stack pointers once the caller frame is reused.
fn verify_musttail_stack_escape(
    module: &Module,
    fid: FuncId,
    func: &Function,
    cfg: &CfgInfo,
) -> Result<(), LocatedVerifyError> {
    let mut stack_prov = vec![false; func.value_types.len()];
    let mut mem_has_stack_ptr = false;
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, block) in func.blocks.iter().enumerate() {
            if !cfg.reachable[bi] {
                continue;
            }
            for inst in &block.insts {
                match inst {
                    Inst::StackAlloc { dst, .. } => {
                        if !stack_prov[dst.0 as usize] {
                            stack_prov[dst.0 as usize] = true;
                            changed = true;
                        }
                    }
                    Inst::Store { val, .. } | Inst::AtomicStore { val, .. } => {
                        if stack_prov[val.0 as usize] && !mem_has_stack_ptr {
                            mem_has_stack_ptr = true;
                            changed = true;
                        }
                    }
                    Inst::AtomicRmw { dst, val, .. } => {
                        if stack_prov[val.0 as usize] && !mem_has_stack_ptr {
                            mem_has_stack_ptr = true;
                            changed = true;
                        }
                        if mem_has_stack_ptr && !stack_prov[dst.0 as usize] {
                            stack_prov[dst.0 as usize] = true;
                            changed = true;
                        }
                    }
                    Inst::AtomicCmpxchg { dsts, desired, .. } => {
                        if stack_prov[desired.0 as usize] && !mem_has_stack_ptr {
                            mem_has_stack_ptr = true;
                            changed = true;
                        }
                        if mem_has_stack_ptr && !stack_prov[dsts[0].0 as usize] {
                            stack_prov[dsts[0].0 as usize] = true;
                            changed = true;
                        }
                    }
                    Inst::Load { dst, .. } | Inst::AtomicLoad { dst, .. } => {
                        if mem_has_stack_ptr && !stack_prov[dst.0 as usize] {
                            stack_prov[dst.0 as usize] = true;
                            changed = true;
                        }
                    }
                    Inst::Icmp { .. }
                    | Inst::Fcmp { .. }
                    | Inst::Call { .. }
                    | Inst::CallIndirect { .. }
                    | Inst::SoaLoad { .. } => {}
                    _ => {
                        let mut any = false;
                        inst.visit_uses(|u| {
                            if stack_prov[u.0 as usize] {
                                any = true;
                            }
                        });
                        if any {
                            for &d in inst.results() {
                                if !stack_prov[d.0 as usize] {
                                    stack_prov[d.0 as usize] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
            let mut prop = |t: &BranchTarget| {
                let dest = &func.blocks[t.block.0 as usize];
                for (&arg, &param) in t.args.iter().zip(dest.params.iter()) {
                    if stack_prov[arg.0 as usize] && !stack_prov[param.0 as usize] {
                        stack_prov[param.0 as usize] = true;
                        changed = true;
                    }
                }
            };
            match &block.term {
                Term::Br(t) => prop(t),
                Term::BrIf {
                    then_target,
                    else_target,
                    ..
                } => {
                    prop(then_target);
                    prop(else_target);
                }
                Term::Switch { default, cases, .. } => {
                    prop(default);
                    for (_, t) in cases {
                        prop(t);
                    }
                }
                _ => {}
            }
        }
    }

    for (bi, block) in func.blocks.iter().enumerate() {
        if !cfg.reachable[bi] {
            continue;
        }
        let bid = BlockId(bi as u32);
        let is_musttail_args: Option<&[ValueId]> = match &block.term {
            Term::TailCall { callee, args } => {
                let callee_is_tail = match *callee {
                    Callee::Func(cfid) => module
                        .functions
                        .get(cfid.0 as usize)
                        .is_some_and(|f| f.is_tail),
                    Callee::Extern(_) => false,
                };
                if callee_is_tail {
                    Some(args.as_slice())
                } else {
                    None
                }
            }
            Term::TailCallIndirect { args, .. } => Some(args.as_slice()),
            _ => None,
        };
        if let Some(args) = is_musttail_args {
            for &a in args {
                if stack_prov[a.0 as usize] {
                    return Err(LocatedVerifyError {
                        error: VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: block.name.clone(),
                            detail: format!(
                                "`stack_alloc`-derived pointer {} cannot escape into a `musttail` call",
                                func.display_value(a)
                            ),
                        },
                        site: Some(VerifySite::Term(fid, bid)),
                    });
                }
            }
        }
    }
    Ok(())
}

fn verify_branch_target<F>(
    func: &Function,
    bi: usize,
    term_pos: usize,
    target: &BranchTarget,
    check_use: &F,
) -> Result<(), VerifyError>
where
    F: Fn(ValueId, usize, usize) -> Result<Type, VerifyError>,
{
    let dest = &func.blocks[target.block.0 as usize];
    if target.args.len() != dest.params.len() {
        return Err(VerifyError::TypeMismatch {
            func: func.name.clone(),
            block: func.blocks[bi].name.clone(),
            detail: format!(
                "branch to `{}` expected {} args, got {}",
                dest.name,
                dest.params.len(),
                target.args.len()
            ),
        });
    }
    for (idx, (&arg, &param)) in target.args.iter().zip(dest.params.iter()).enumerate() {
        let actual = check_use(arg, bi, term_pos)?;
        let expected = func.value_type(param).unwrap();
        if actual != expected {
            return Err(VerifyError::TypeMismatch {
                func: func.name.clone(),
                block: func.blocks[bi].name.clone(),
                detail: format!(
                    "branch to `{}` arg #{idx}: expected `{expected}`, got `{actual}`",
                    dest.name,
                ),
            });
        }
    }
    Ok(())
}

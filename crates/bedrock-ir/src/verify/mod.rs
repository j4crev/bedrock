mod inst;
mod regions;

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use thiserror::Error;

use crate::cfg::CfgInfo;
use crate::ir::{
    BlockId, Callee, DataId, DataInit, DataLinkage, DataRelocTarget, DebugTypeKind, DebugTypeRef,
    ExternId, FnAttrs, FnLinkage, FuncId, Function, InlineHint, Inst, LoopHint, Module, ParamAttr,
    SoaId, Term, Type, UnrollHint, ValueId,
};
use crate::parser::{ParseSpans, TextLoc};

use self::inst::{verify_inst, verify_term};
use self::regions::{verify_musttail_stack_escape, verify_scoped_regions};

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

pub(super) fn is_valid_non_stream_type(module: &Module, ty: Type) -> bool {
    if !ty.is_value_type() || matches!(ty, Type::Stream(_) | Type::Region) {
        return false;
    }
    if let Type::Soa(sid) = ty {
        return module.soa_schema(sid).is_some();
    }
    true
}

pub(super) fn is_valid_extern_type(ty: Type) -> bool {
    ty.is_value_type() && !matches!(ty, Type::Stream(_) | Type::Region | Type::Soa(_))
}

pub(super) fn int_lit_fits_type(ty: Type, value: i128) -> bool {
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

pub(super) fn is_atomic_scalar_int(ty: Type) -> bool {
    matches!(
        ty,
        Type::I8 | Type::U8 | Type::I16 | Type::U16 | Type::I32 | Type::U32 | Type::I64 | Type::U64
    )
}

pub(super) fn is_atomic_int_or_ptr(ty: Type) -> bool {
    is_atomic_scalar_int(ty) || ty == Type::Ptr
}

pub(super) fn verify_param_attrs(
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
            ParamAttr::NoAlias {
                readonly,
                writeonly,
                ..
            }
            | ParamAttr::NoCapture {
                readonly,
                writeonly,
                ..
            } => {
                if readonly && writeonly {
                    return Err(VerifyError::TypeMismatch {
                        func: fn_name.to_string(),
                        block: block_name.to_string(),
                        detail: format!(
                            "parameter #{idx} attribute `{attr}` cannot combine `readonly` and `writeonly`"
                        ),
                    });
                }
                continue;
            }
            ParamAttr::NoUndef => continue,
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

pub(super) fn verify_fn_attrs(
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

pub(super) fn verify_loop_hint(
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
    let mut seen_names: HashSet<&str> = HashSet::new();
    let mut seen_linker_syms: HashSet<Cow<'_, str>> = HashSet::new();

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
        if !seen_names.insert(d.name.as_str()) {
            errors.push(LocatedVerifyError {
                error: VerifyError::DuplicateSymbol(d.name.clone()),
                site,
            });
        }
        if !seen_linker_syms.insert(Cow::Borrowed(d.symbol.as_str())) {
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
        if d.unnamed_addr && (d.writable || d.thread_local || d.linkage == DataLinkage::Extern) {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidDataDecl {
                    name: d.name.clone(),
                    detail: "`unnamed_addr` is only valid on defined read-only non-TLS data".into(),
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
        if !seen_names.insert(schema.name.as_str()) {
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
        let mut fnames: HashSet<&str> = HashSet::new();
        for f in &schema.fields {
            if !is_valid_c_ident(&f.name)
                || !fnames.insert(f.name.as_str())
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
    let mut seen_dbg_types: HashSet<&str> = HashSet::new();
    for (di, dt) in module.debug_types.iter().enumerate() {
        if !is_valid_ir_symbol(&dt.name) {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidSymbol(dt.name.clone()),
                site: None,
            });
        }
        if !seen_dbg_types.insert(dt.name.as_str()) {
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
    let mut seen_tbaa_types: HashSet<&str> = HashSet::new();
    for (ti, tb) in module.tbaa_types.iter().enumerate() {
        if !is_valid_ir_symbol(&tb.name) {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidSymbol(tb.name.clone()),
                site: None,
            });
        }
        if !seen_tbaa_types.insert(tb.name.as_str()) {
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
        if !seen_names.insert(ext.name.as_str()) {
            errors.push(LocatedVerifyError {
                error: VerifyError::DuplicateSymbol(ext.name.clone()),
                site,
            });
        }
        if !seen_linker_syms.insert(Cow::Borrowed(ext.symbol.as_str())) {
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
        if !seen_names.insert(func.name.as_str()) {
            errors.push(LocatedVerifyError {
                error: VerifyError::DuplicateSymbol(func.name.clone()),
                site,
            });
        }
        let fn_linker_sym: Cow<'_, str> = if func.name.contains('.') {
            Cow::Owned(func.linker_symbol())
        } else {
            Cow::Borrowed(func.name.as_str())
        };
        if !seen_linker_syms.insert(fn_linker_sym.clone()) {
            errors.push(LocatedVerifyError {
                error: VerifyError::DuplicateLinkerSymbol(fn_linker_sym.into_owned()),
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

    let mut block_names: HashSet<&str> = HashSet::new();
    for (bi, b) in func.blocks.iter().enumerate() {
        let bsite = Some(VerifySite::Block(fid, BlockId(bi as u32)));
        if !is_valid_c_ident(&b.name) {
            errors.push(LocatedVerifyError {
                error: VerifyError::InvalidSymbol(b.name.clone()),
                site: bsite,
            });
        }
        if !block_names.insert(b.name.as_str()) {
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

    let mut def_loc: Vec<Option<(usize, usize)>> = vec![None; func.value_types.len()];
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
        let slot = &mut def_loc[v.0 as usize];
        if slot.replace(loc).is_some() {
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
        let Some((def_bi, def_pos)) = def_loc[v.0 as usize] else {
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
        if block.branch_hint.is_some() && !matches!(block.term, Term::BrIf { .. }) {
            errors.push(LocatedVerifyError {
                error: VerifyError::TypeMismatch {
                    func: func.name.clone(),
                    block: block.name.clone(),
                    detail: "`[likely]`/`[unlikely]` hints are only valid on `br_if` terminators"
                        .into(),
                },
                site: Some(VerifySite::Term(fid, bid)),
            });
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
                } else if def_loc[dv.value.0 as usize].is_none() {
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

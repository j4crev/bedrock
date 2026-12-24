//! C ABI library (`libbedrock`) for embedding the Bedrock compiler toolkit
//! in non-Rust host compilers (C, C++, Go, Zig, Python, Swift, etc.).
//!
//! See `include/bedrock.h` for the canonical C99 header.

use std::ffi::{c_char, CStr, CString};
use std::fmt::Write as _;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::ptr;
use std::slice;
use std::sync::OnceLock;

use bedrock_ir::{
    format_module, parse_module_recovering, verify_module_all, verify_modules_link, FnLinkage,
    Module, ModuleBuilder, ParamAttr, ParseSpans, Type,
};
use bedrock_sdk::{
    compile_modules_with_stats_preverified, declare_c_extern, declare_c_variadic_extern,
    define_c_fn, diagnostics_to_json, emit_c_call, emit_c_call_variadic, emit_c_ret,
    emit_ir_text_preverified, emit_llvm_text_with_config_preverified, json_quote,
    lower_c_signature, parse_error_to_diagnostic, unpack_c_params, verify_error_to_diagnostic,
    verify_error_to_diagnostic_with_spans, BuildConfig, CAbi, CAbiPassMode, CArgValue, CType,
    Diagnostic, DriverError, LayoutEngine, LayoutType, LinkerKind, LtoMode, OptLevel, OutputKind,
    PgoMode, SourceMap, TargetSpec,
};

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
static SPEC_CSTR: OnceLock<CString> = OnceLock::new();

/// Result status codes matching `enum BedrockStatus` in `bedrock.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BedrockStatus {
    Ok = 0,
    ErrInvalidArg = 1,
    ErrParse = 2,
    ErrVerify = 3,
    ErrBackend = 4,
    ErrIo = 5,
    ErrInternal = 6,
}

/// Output artifact kinds matching `enum BedrockOutputKind` in `bedrock.h`.
pub const BEDROCK_OUTPUT_EXECUTABLE: u32 = 0;
pub const BEDROCK_OUTPUT_OBJECT: u32 = 1;
pub const BEDROCK_OUTPUT_STATIC_LIB: u32 = 2;
pub const BEDROCK_OUTPUT_SHARED_LIB: u32 = 3;

/// LTO modes matching `enum BedrockLtoMode` in `bedrock.h`.
pub const BEDROCK_LTO_NONE: u32 = 0;
pub const BEDROCK_LTO_THIN: u32 = 1;
pub const BEDROCK_LTO_FULL: u32 = 2;

/// PGO modes matching `enum BedrockPgoMode` in `bedrock.h`.
pub const BEDROCK_PGO_NONE: u32 = 0;
pub const BEDROCK_PGO_GENERATE: u32 = 1;
pub const BEDROCK_PGO_USE: u32 = 2;

/// Optimization level overrides matching `enum BedrockOptLevel` in `bedrock.h`.
pub const BEDROCK_OPT_DEFAULT: u32 = 0;
pub const BEDROCK_OPT_NONE: u32 = 1;
pub const BEDROCK_OPT_O1: u32 = 2;
pub const BEDROCK_OPT_O2: u32 = 3;
pub const BEDROCK_OPT_SPEED: u32 = 4;
pub const BEDROCK_OPT_SIZE: u32 = 5;
pub const BEDROCK_OPT_SIZE_MIN: u32 = 6;

/// Target C ABI selectors matching `enum BedrockCAbi` in `bedrock.h`.
pub const BEDROCK_CABI_HOST: u32 = 0;
pub const BEDROCK_CABI_SYSV64: u32 = 1;
pub const BEDROCK_CABI_AAPCS64: u32 = 2;
pub const BEDROCK_CABI_AAPCS64_DARWIN: u32 = 3;

/// In-memory `.brir` module descriptor matching `struct BedrockModuleInput` in `bedrock.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BedrockModuleInput {
    pub name: *const c_char,
    pub source: *const c_char,
    pub source_len: usize,
}

/// Build configuration matching `struct BedrockBuildOptions` in `bedrock.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct BedrockBuildOptions {
    pub struct_size: u32,
    pub optimize: bool,
    pub debug_info: bool,
    pub output_kind: u32,
    pub lto: u32,
    pub target_triple: *const c_char,
    pub cpu: *const c_char,
    pub features: *const *const c_char,
    pub features_count: usize,
    pub linker: *const c_char,
    pub cache_dir: *const c_char,
    pub extra_link_args: *const *const c_char,
    pub extra_link_args_count: usize,
    pub opt_level: u32,
    pub pgo_mode: u32,
    pub pgo_path: *const c_char,
    pub strip: bool,
}

/// Incremental build statistics matching `struct BedrockBuildStats` in `bedrock.h`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct BedrockBuildStats {
    pub compiled: usize,
    pub cached: usize,
}

struct ApiError {
    status: BedrockStatus,
    diags: Vec<Diagnostic>,
    sources: SourceMap,
}

impl ApiError {
    fn simple(status: BedrockStatus, code: &str, msg: impl Into<String>) -> Self {
        Self {
            status,
            diags: vec![Diagnostic::error(msg).with_code(code)],
            sources: SourceMap::new(),
        }
    }

    fn many(status: BedrockStatus, diags: Vec<Diagnostic>, sources: SourceMap) -> Self {
        Self {
            status,
            diags,
            sources,
        }
    }

    fn from_driver(err: DriverError) -> Self {
        match err {
            DriverError::Verify(ve) => Self {
                status: BedrockStatus::ErrVerify,
                diags: vec![verify_error_to_diagnostic(&ve)],
                sources: SourceMap::new(),
            },
            DriverError::VerifyAll(ves) => Self {
                status: BedrockStatus::ErrVerify,
                diags: ves.iter().map(verify_error_to_diagnostic).collect(),
                sources: SourceMap::new(),
            },
            DriverError::PostOptVerify(ve) => {
                let diag = verify_error_to_diagnostic(&ve)
                    .with_note("internal post-optimization verification failure");
                Self {
                    status: BedrockStatus::ErrVerify,
                    diags: vec![diag],
                    sources: SourceMap::new(),
                }
            }
            DriverError::PostOptVerifyAll(ves) => Self {
                status: BedrockStatus::ErrVerify,
                diags: ves
                    .iter()
                    .map(|ve| {
                        verify_error_to_diagnostic(ve)
                            .with_note("internal post-optimization verification failure")
                    })
                    .collect(),
                sources: SourceMap::new(),
            },
            DriverError::Io(msg) => Self::simple(BedrockStatus::ErrIo, "E_IO", msg),
            DriverError::Config(msg) => Self::simple(BedrockStatus::ErrInvalidArg, "E_CONFIG", msg),
            other => Self::simple(BedrockStatus::ErrBackend, "E_BACKEND", other.to_string()),
        }
    }

    fn to_json_payload(&self) -> String {
        let arr = diagnostics_to_json(&self.diags, &self.sources);
        format!("{{\"ok\":false,\"diagnostics\":{arr}}}")
    }
}

struct ParsedModule {
    display_name: String,
    module_name: String,
    file_id: u32,
    module: Module,
    spans: ParseSpans,
}

fn into_c_string_ptr(s: String) -> *mut c_char {
    // Sanitize unexpected embedded NULs so FFI string allocation can never panic.
    let bytes = if s.as_bytes().contains(&0) {
        s.replace('\0', "\\u0000").into_bytes()
    } else {
        s.into_bytes()
    };
    let cstr = CString::new(bytes).expect("NUL bytes were stripped");
    cstr.into_raw()
}

unsafe fn init_out_ptr<T>(out: *mut *mut T) {
    if !out.is_null() {
        *out = ptr::null_mut();
    }
}

unsafe fn write_out_string(out: *mut *mut c_char, value: String) {
    if !out.is_null() {
        *out = into_c_string_ptr(value);
    }
}

unsafe fn read_optional_cstr(ptr: *const c_char, field: &str) -> Result<Option<String>, ApiError> {
    if ptr.is_null() {
        return Ok(None);
    }
    let s = CStr::from_ptr(ptr).to_str().map_err(|_| {
        ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_INVALID_ARG",
            format!("`{field}` is not valid UTF-8"),
        )
    })?;
    Ok(Some(s.to_string()))
}

unsafe fn read_required_cstr(ptr: *const c_char, field: &str) -> Result<String, ApiError> {
    read_optional_cstr(ptr, field)?.ok_or_else(|| {
        ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_INVALID_ARG",
            format!("`{field}` must not be NULL"),
        )
    })
}

unsafe fn checked_raw_slice<'a, T>(
    ptr: *const T,
    count: usize,
    field: &str,
) -> Result<&'a [T], ApiError> {
    if count == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_INVALID_ARG",
            format!("`{field}` is NULL while count is {count}"),
        ));
    }
    if !(ptr as usize).is_multiple_of(std::mem::align_of::<T>()) {
        return Err(ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_INVALID_ARG",
            format!("`{field}` pointer is not properly aligned"),
        ));
    }
    let byte_len = count.checked_mul(std::mem::size_of::<T>());
    if byte_len.is_none_or(|n| n > isize::MAX as usize) {
        return Err(ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_INVALID_ARG",
            format!("`{field}` length {count} exceeds maximum addressable slice size"),
        ));
    }
    Ok(slice::from_raw_parts(ptr, count))
}

unsafe fn read_string_array(
    arr: *const *const c_char,
    count: usize,
    field: &str,
) -> Result<Vec<String>, ApiError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let ptrs = checked_raw_slice(arr, count, field)?;
    let mut out = Vec::new();
    out.try_reserve_exact(count).map_err(|_| {
        ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_INVALID_ARG",
            format!("`{field}` count {count} exceeds available memory"),
        )
    })?;
    for (idx, &p) in ptrs.iter().enumerate() {
        let s = read_required_cstr(p, &format!("{field}[{idx}]"))?;
        out.push(s);
    }
    Ok(out)
}

unsafe fn read_module_input(
    input: &BedrockModuleInput,
    index: usize,
) -> Result<(String, String, String), ApiError> {
    if input.source.is_null() {
        return Err(ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_INVALID_ARG",
            format!("modules[{index}].source must not be NULL"),
        ));
    }
    let src = if input.source_len == 0 {
        CStr::from_ptr(input.source)
            .to_str()
            .map_err(|_| {
                ApiError::simple(
                    BedrockStatus::ErrInvalidArg,
                    "E_INVALID_ARG",
                    format!("modules[{index}].source is not valid UTF-8"),
                )
            })?
            .to_string()
    } else {
        let bytes = checked_raw_slice(
            input.source as *const u8,
            input.source_len,
            &format!("modules[{index}].source"),
        )?;
        std::str::from_utf8(bytes)
            .map_err(|_| {
                ApiError::simple(
                    BedrockStatus::ErrInvalidArg,
                    "E_INVALID_ARG",
                    format!("modules[{index}].source is not valid UTF-8"),
                )
            })?
            .to_string()
    };

    let display_name = match read_optional_cstr(input.name, &format!("modules[{index}].name"))? {
        Some(n) if !n.is_empty() => n,
        _ => format!("module_{index}.brir"),
    };
    let module_name = Path::new(&display_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("bedrock_module")
        .to_string();

    Ok((display_name, module_name, src))
}

unsafe fn parse_and_verify_inputs(
    modules: *const BedrockModuleInput,
    module_count: usize,
) -> Result<Vec<ParsedModule>, ApiError> {
    if module_count == 0 {
        return Err(ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_INVALID_ARG",
            "at least one module input is required",
        ));
    }
    if modules.is_null() {
        return Err(ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_INVALID_ARG",
            "`modules` must not be NULL",
        ));
    }

    let inputs = checked_raw_slice(modules, module_count, "modules")?;
    let mut sources = SourceMap::new();
    let mut parsed = Vec::new();
    parsed.try_reserve_exact(module_count).map_err(|_| {
        ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_INVALID_ARG",
            format!("`module_count` {module_count} exceeds available memory"),
        )
    })?;
    let mut diags: Vec<Diagnostic> = Vec::new();
    let mut had_parse_err = false;

    for (idx, input) in inputs.iter().enumerate() {
        let (display_name, module_name, src) = read_module_input(input, idx)?;
        let file_id = sources.add_file(&display_name, &src);
        let (module, spans, parse_errs) = parse_module_recovering(&src);
        if !parse_errs.is_empty() {
            had_parse_err = true;
            for err in &parse_errs {
                diags.push(parse_error_to_diagnostic(err, file_id, &sources));
            }
        }
        parsed.push(ParsedModule {
            display_name,
            module_name,
            file_id,
            module,
            spans,
        });
    }

    for p in &parsed {
        if let Err(errs) = verify_module_all(&p.module) {
            for err in errs {
                diags.push(verify_error_to_diagnostic_with_spans(
                    &err, p.file_id, &p.spans, &sources,
                ));
            }
        }
    }
    if parsed.len() > 1 {
        let refs: Vec<(&str, &Module)> = parsed
            .iter()
            .map(|p| (p.display_name.as_str(), &p.module))
            .collect();
        if let Err(link_errs) = verify_modules_link(&refs) {
            for err in link_errs {
                diags.push(verify_error_to_diagnostic(&err));
            }
        }
    }

    if !diags.is_empty() {
        let status = if had_parse_err {
            BedrockStatus::ErrParse
        } else {
            BedrockStatus::ErrVerify
        };
        return Err(ApiError::many(status, diags, sources));
    }

    Ok(parsed)
}

unsafe fn options_to_build_config(
    options: *const BedrockBuildOptions,
    default_module_name: &str,
) -> Result<BuildConfig, ApiError> {
    let mut cfg = BuildConfig {
        module_name: default_module_name.to_string(),
        ..BuildConfig::default()
    };

    if options.is_null() {
        return Ok(cfg);
    }
    if !(options as usize).is_multiple_of(std::mem::align_of::<BedrockBuildOptions>()) {
        return Err(ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_INVALID_ARG",
            "`options` pointer is not properly aligned",
        ));
    }

    // Read ONLY the leading `struct_size` field before touching the rest of the struct so an
    // ABI-mismatched caller passing an older, smaller struct never triggers an OOB read or UB.
    let struct_size = ptr::read(ptr::addr_of!((*options).struct_size));
    let expected_size = std::mem::size_of::<BedrockBuildOptions>() as u32;
    if struct_size != 0 && struct_size != expected_size {
        return Err(ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_INVALID_ARG",
            format!(
                "BedrockBuildOptions.struct_size mismatch: expected {expected_size} (or 0), got {struct_size}"
            ),
        ));
    }

    // Read `bool` fields via raw `u8` so a C caller passing a non-0/1 byte cannot cause Rust `bool` UB.
    let read_c_bool = |p: *const bool| -> bool { ptr::read(p.cast::<u8>()) != 0 };
    cfg.optimize = read_c_bool(ptr::addr_of!((*options).optimize));
    let opt_level = ptr::read(ptr::addr_of!((*options).opt_level));
    cfg.opt_level = match opt_level {
        BEDROCK_OPT_DEFAULT => None,
        BEDROCK_OPT_NONE => Some(OptLevel::None),
        BEDROCK_OPT_O1 => Some(OptLevel::O1),
        BEDROCK_OPT_O2 => Some(OptLevel::O2),
        BEDROCK_OPT_SPEED => Some(OptLevel::Speed),
        BEDROCK_OPT_SIZE => Some(OptLevel::Size),
        BEDROCK_OPT_SIZE_MIN => Some(OptLevel::SizeMin),
        other => {
            return Err(ApiError::simple(
                BedrockStatus::ErrInvalidArg,
                "E_INVALID_ARG",
                format!("unknown BedrockOptLevel value: {other}"),
            ));
        }
    };
    cfg.debug_info = read_c_bool(ptr::addr_of!((*options).debug_info));
    cfg.strip = read_c_bool(ptr::addr_of!((*options).strip));

    let output_kind = ptr::read(ptr::addr_of!((*options).output_kind));
    cfg.output_kind = match output_kind {
        BEDROCK_OUTPUT_EXECUTABLE => OutputKind::Executable,
        BEDROCK_OUTPUT_OBJECT => OutputKind::Object,
        BEDROCK_OUTPUT_STATIC_LIB => OutputKind::StaticLib,
        BEDROCK_OUTPUT_SHARED_LIB => OutputKind::SharedLib,
        other => {
            return Err(ApiError::simple(
                BedrockStatus::ErrInvalidArg,
                "E_INVALID_ARG",
                format!("unknown BedrockOutputKind value: {other}"),
            ));
        }
    };

    let lto = ptr::read(ptr::addr_of!((*options).lto));
    cfg.lto = match lto {
        BEDROCK_LTO_NONE => LtoMode::None,
        BEDROCK_LTO_THIN => LtoMode::Thin,
        BEDROCK_LTO_FULL => LtoMode::Full,
        other => {
            return Err(ApiError::simple(
                BedrockStatus::ErrInvalidArg,
                "E_INVALID_ARG",
                format!("unknown BedrockLtoMode value: {other}"),
            ));
        }
    };

    let pgo_path_ptr = ptr::read(ptr::addr_of!((*options).pgo_path));
    let pgo_mode = ptr::read(ptr::addr_of!((*options).pgo_mode));
    let pgo_path = read_optional_cstr(pgo_path_ptr, "options.pgo_path")?;
    cfg.pgo = match pgo_mode {
        BEDROCK_PGO_NONE => PgoMode::None,
        BEDROCK_PGO_GENERATE => match pgo_path {
            Some(p) if !p.is_empty() => PgoMode::Generate(Some(PathBuf::from(p))),
            _ => PgoMode::Generate(None),
        },
        BEDROCK_PGO_USE => match pgo_path {
            Some(p) if !p.is_empty() => PgoMode::Use(PathBuf::from(p)),
            _ => {
                return Err(ApiError::simple(
                    BedrockStatus::ErrInvalidArg,
                    "E_INVALID_ARG",
                    "`options.pgo_path` must be non-empty when `pgo_mode == BEDROCK_PGO_USE`",
                ));
            }
        },
        other => {
            return Err(ApiError::simple(
                BedrockStatus::ErrInvalidArg,
                "E_INVALID_ARG",
                format!("unknown BedrockPgoMode value: {other}"),
            ));
        }
    };

    let target_triple_ptr = ptr::read(ptr::addr_of!((*options).target_triple));
    let cpu_ptr = ptr::read(ptr::addr_of!((*options).cpu));
    let features_ptr = ptr::read(ptr::addr_of!((*options).features));
    let features_count = ptr::read(ptr::addr_of!((*options).features_count));
    let linker_ptr = ptr::read(ptr::addr_of!((*options).linker));
    let cache_dir_ptr = ptr::read(ptr::addr_of!((*options).cache_dir));
    let extra_link_args_ptr = ptr::read(ptr::addr_of!((*options).extra_link_args));
    let extra_link_args_count = ptr::read(ptr::addr_of!((*options).extra_link_args_count));

    let triple = read_optional_cstr(target_triple_ptr, "options.target_triple")?;
    let mut target = match triple {
        Some(t) if !t.is_empty() => TargetSpec::cross(t),
        _ => TargetSpec::portable_host(),
    };
    if let Some(cpu) = read_optional_cstr(cpu_ptr, "options.cpu")? {
        if !cpu.is_empty() {
            target.cpu = Some(cpu);
        }
    }
    target.features = read_string_array(features_ptr, features_count, "options.features")?;
    cfg.target = target;

    if let Some(linker) = read_optional_cstr(linker_ptr, "options.linker")? {
        if !linker.is_empty() {
            cfg.linker = match linker.as_str() {
                "default" => LinkerKind::Default,
                "lld" => LinkerKind::Lld,
                "mold" => LinkerKind::Mold,
                other => LinkerKind::Custom(other.to_string()),
            };
        }
    }

    if let Some(cache_dir) = read_optional_cstr(cache_dir_ptr, "options.cache_dir")? {
        if !cache_dir.is_empty() {
            cfg.cache_dir = Some(PathBuf::from(cache_dir));
        }
    }

    cfg.extra_link_args = read_string_array(
        extra_link_args_ptr,
        extra_link_args_count,
        "options.extra_link_args",
    )?;

    Ok(cfg)
}

unsafe fn run_ffi(
    out_diagnostics_json: *mut *mut c_char,
    f: impl FnOnce() -> Result<(), ApiError>,
) -> BedrockStatus {
    init_out_ptr(out_diagnostics_json);
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => BedrockStatus::Ok,
        Ok(Err(err)) => {
            write_out_string(out_diagnostics_json, err.to_json_payload());
            err.status
        }
        Err(_) => {
            let err = ApiError::simple(
                BedrockStatus::ErrInternal,
                "E_INTERNAL",
                "internal panic inside libbedrock",
            );
            write_out_string(out_diagnostics_json, err.to_json_payload());
            BedrockStatus::ErrInternal
        }
    }
}

/// Returns a static NUL-terminated version string (e.g. `"0.1.0"`). Do NOT free.
#[no_mangle]
pub extern "C" fn bedrock_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

/// Returns the static NUL-terminated canonical `.brir` specification. Do NOT free.
#[no_mangle]
pub extern "C" fn bedrock_spec() -> *const c_char {
    SPEC_CSTR
        .get_or_init(|| {
            CString::new(bedrock_ir::BRIR_SPEC.as_bytes())
                .expect("BRIR_SPEC must not contain interior NUL bytes")
        })
        .as_ptr()
}

/// Returns default build options matching `BedrockBuildOptions` in `bedrock.h`.
#[no_mangle]
pub extern "C" fn bedrock_build_options_default() -> BedrockBuildOptions {
    BedrockBuildOptions {
        struct_size: std::mem::size_of::<BedrockBuildOptions>() as u32,
        optimize: true,
        debug_info: false,
        output_kind: BEDROCK_OUTPUT_EXECUTABLE,
        lto: BEDROCK_LTO_NONE,
        target_triple: ptr::null(),
        cpu: ptr::null(),
        features: ptr::null(),
        features_count: 0,
        linker: ptr::null(),
        cache_dir: ptr::null(),
        extra_link_args: ptr::null(),
        extra_link_args_count: 0,
        opt_level: BEDROCK_OPT_DEFAULT,
        pgo_mode: BEDROCK_PGO_NONE,
        pgo_path: ptr::null(),
        strip: false,
    }
}

/// Frees a heap string returned by any `bedrock_*` function. `NULL` is a safe no-op.
///
/// # Safety
/// `str` must be `NULL` or a pointer previously allocated by `libbedrock` via an `out_*` parameter,
/// and must not be freed more than once.
#[no_mangle]
pub unsafe extern "C" fn bedrock_string_free(str: *mut c_char) {
    if !str.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(CString::from_raw(str));
        }));
    }
}

/// Parses and verifies one or more in-memory `.brir` modules (including cross-module link checks).
///
/// # Safety
/// - `modules` must point to `module_count` valid `BedrockModuleInput` entries.
/// - `out_diagnostics_json` may be `NULL`, or a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn bedrock_check(
    modules: *const BedrockModuleInput,
    module_count: usize,
    out_diagnostics_json: *mut *mut c_char,
) -> BedrockStatus {
    run_ffi(out_diagnostics_json, || {
        let _parsed = parse_and_verify_inputs(modules, module_count)?;
        Ok(())
    })
}

/// Parses, verifies, optionally optimizes, and formats a single `.brir` module.
///
/// # Safety
/// - `module` must be a valid non-NULL pointer to a `BedrockModuleInput`.
/// - `out_ir` must be a valid non-NULL writable pointer.
/// - `out_diagnostics_json` may be `NULL`, or a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn bedrock_emit_ir(
    module: *const BedrockModuleInput,
    optimize: bool,
    out_ir: *mut *mut c_char,
    out_diagnostics_json: *mut *mut c_char,
) -> BedrockStatus {
    init_out_ptr(out_ir);
    run_ffi(out_diagnostics_json, || {
        if out_ir.is_null() {
            return Err(ApiError::simple(
                BedrockStatus::ErrInvalidArg,
                "E_INVALID_ARG",
                "`out_ir` must not be NULL",
            ));
        }
        let mut parsed = parse_and_verify_inputs(module, 1)?;
        let item = parsed.pop().unwrap();
        let ir_text =
            emit_ir_text_preverified(item.module, optimize).map_err(ApiError::from_driver)?;
        write_out_string(out_ir, ir_text);
        Ok(())
    })
}

/// Parses, verifies, lowers High IR, and emits LLVM `.ll` text for a single `.brir` module.
///
/// # Safety
/// - `module` must be a valid non-NULL pointer to a `BedrockModuleInput`.
/// - `options` may be `NULL` (defaults), or a valid pointer to `BedrockBuildOptions`.
/// - `out_llvm` must be a valid non-NULL writable pointer.
/// - `out_diagnostics_json` may be `NULL`, or a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn bedrock_emit_llvm(
    module: *const BedrockModuleInput,
    options: *const BedrockBuildOptions,
    out_llvm: *mut *mut c_char,
    out_diagnostics_json: *mut *mut c_char,
) -> BedrockStatus {
    init_out_ptr(out_llvm);
    run_ffi(out_diagnostics_json, || {
        if out_llvm.is_null() {
            return Err(ApiError::simple(
                BedrockStatus::ErrInvalidArg,
                "E_INVALID_ARG",
                "`out_llvm` must not be NULL",
            ));
        }
        let mut parsed = parse_and_verify_inputs(module, 1)?;
        let item = parsed.pop().unwrap();
        let cfg = options_to_build_config(options, &item.module_name)?;
        let ll = emit_llvm_text_with_config_preverified(item.module, &cfg)
            .map_err(ApiError::from_driver)?;
        write_out_string(out_llvm, ll);
        Ok(())
    })
}

/// Compiles and links one or more in-memory `.brir` modules into a native artifact at `output_path`.
///
/// # Safety
/// - `modules` must point to `module_count` valid `BedrockModuleInput` entries.
/// - `output_path` must be a valid NUL-terminated UTF-8 path string.
/// - `options`, `out_stats`, and `out_diagnostics_json` may be `NULL` or valid pointers.
#[no_mangle]
pub unsafe extern "C" fn bedrock_build(
    modules: *const BedrockModuleInput,
    module_count: usize,
    output_path: *const c_char,
    options: *const BedrockBuildOptions,
    out_stats: *mut BedrockBuildStats,
    out_diagnostics_json: *mut *mut c_char,
) -> BedrockStatus {
    if !out_stats.is_null() {
        *out_stats = BedrockBuildStats::default();
    }
    run_ffi(out_diagnostics_json, || {
        let out_path_str = read_required_cstr(output_path, "output_path")?;
        if out_path_str.is_empty() {
            return Err(ApiError::simple(
                BedrockStatus::ErrInvalidArg,
                "E_INVALID_ARG",
                "`output_path` must not be empty",
            ));
        }
        let parsed = parse_and_verify_inputs(modules, module_count)?;
        let cfg = options_to_build_config(options, &parsed[0].module_name)?;
        let owned: Vec<(String, Module)> = parsed
            .into_iter()
            .map(|p| (p.module_name, p.module))
            .collect();
        let stats = compile_modules_with_stats_preverified(owned, Path::new(&out_path_str), &cfg)
            .map_err(ApiError::from_driver)?;
        if !out_stats.is_null() {
            *out_stats = BedrockBuildStats {
                compiled: stats.compiled,
                cached: stats.cached,
            };
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// C ABI Layout, Signature Lowering, and FFI Wrapper Generation (`bedrock_c_*`)
// ---------------------------------------------------------------------------

fn decode_cabi(abi: u32) -> Result<CAbi, ApiError> {
    match abi {
        BEDROCK_CABI_HOST => Ok(CAbi::host()),
        BEDROCK_CABI_SYSV64 => Ok(CAbi::SysV64),
        BEDROCK_CABI_AAPCS64 => Ok(CAbi::Aapcs64),
        BEDROCK_CABI_AAPCS64_DARWIN => Ok(CAbi::Aapcs64Darwin),
        other => Err(ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_INVALID_ARG",
            format!("unknown BedrockCAbi value: {other}"),
        )),
    }
}

fn ctype_scalar_ir(ct: &CType) -> Option<Type> {
    match ct {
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
        CType::Array(_, _) | CType::Struct(_) | CType::PackedStruct(_) | CType::Union(_) => None,
    }
}

fn validate_ir_name(name: &str, field: &str) -> Result<(), ApiError> {
    let bytes = name.as_bytes();
    let ok = !bytes.is_empty()
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.');
    if !ok {
        return Err(ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_INVALID_ARG",
            format!("`{field}` (`{name}`) is not a valid Bedrock symbol name"),
        ));
    }
    Ok(())
}

fn validate_c_sym_name(sym: &str, field: &str) -> Result<(), ApiError> {
    let bytes = sym.as_bytes();
    let ok = !bytes.is_empty()
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_');
    if !ok {
        return Err(ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_INVALID_ARG",
            format!("`{field}` (`{sym}`) is not a valid C linker symbol"),
        ));
    }
    Ok(())
}

struct TypeSpecParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> TypeSpecParser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn skip_ws(&mut self) {
        let bytes = self.src.as_bytes();
        while self.pos < bytes.len() && bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.as_bytes().get(self.pos).copied()
    }

    fn err(&self, msg: impl Into<String>) -> ApiError {
        ApiError::simple(
            BedrockStatus::ErrInvalidArg,
            "E_TYPE_SPEC",
            format!("type spec error at byte {}: {}", self.pos, msg.into()),
        )
    }

    fn expect_byte(&mut self, b: u8) -> Result<(), ApiError> {
        self.skip_ws();
        if self.src.as_bytes().get(self.pos) == Some(&b) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.err(format!("expected `{}`", b as char)))
        }
    }

    fn parse_ident(&mut self) -> Result<&'a str, ApiError> {
        self.skip_ws();
        let bytes = self.src.as_bytes();
        let start = self.pos;
        if start >= bytes.len() || !(bytes[start].is_ascii_alphabetic() || bytes[start] == b'_') {
            return Err(self.err("expected type keyword"));
        }
        self.pos += 1;
        while self.pos < bytes.len()
            && (bytes[self.pos].is_ascii_alphanumeric() || bytes[self.pos] == b'_')
        {
            self.pos += 1;
        }
        Ok(&self.src[start..self.pos])
    }

    fn parse_u32(&mut self) -> Result<u32, ApiError> {
        self.skip_ws();
        let bytes = self.src.as_bytes();
        let start = self.pos;
        while self.pos < bytes.len() && bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(self.err("expected unsigned integer"));
        }
        self.src[start..self.pos]
            .parse::<u32>()
            .map_err(|_| self.err("integer out of u32 range"))
    }

    fn parse_scalar_ir_type(ident: &str) -> Option<Type> {
        match ident {
            "bool" => Some(Type::Bool),
            "i8" => Some(Type::I8),
            "u8" => Some(Type::U8),
            "i16" => Some(Type::I16),
            "u16" => Some(Type::U16),
            "i32" => Some(Type::I32),
            "u32" => Some(Type::U32),
            "i64" => Some(Type::I64),
            "u64" => Some(Type::U64),
            "i128" => Some(Type::I128),
            "u128" => Some(Type::U128),
            "f32" => Some(Type::F32),
            "f64" => Some(Type::F64),
            "ptr" => Some(Type::Ptr),
            "v16u8" => Some(Type::V16U8),
            "v32u8" => Some(Type::V32U8),
            "v64u8" => Some(Type::V64U8),
            "v8i16" => Some(Type::V8I16),
            "v8u16" => Some(Type::V8U16),
            "v4i32" => Some(Type::V4I32),
            "v8i32" => Some(Type::V8I32),
            "v16i32" => Some(Type::V16I32),
            "v2i64" => Some(Type::V2I64),
            "v4i64" => Some(Type::V4I64),
            "v4f32" => Some(Type::V4F32),
            "v8f32" => Some(Type::V8F32),
            "v16f32" => Some(Type::V16F32),
            "v2f64" => Some(Type::V2F64),
            "v4f64" => Some(Type::V4F64),
            _ => None,
        }
    }

    fn parse_layout_type(&mut self, depth: usize) -> Result<LayoutType, ApiError> {
        if depth > 32 {
            return Err(self.err("type nesting exceeds maximum depth"));
        }
        if self.peek() == Some(b'[') {
            self.pos += 1;
            let elem = self.parse_layout_type(depth + 1)?;
            self.expect_byte(b';')?;
            let len = self.parse_u32()?;
            self.expect_byte(b']')?;
            return Ok(LayoutType::Array(Box::new(elem), len));
        }
        let kw = self.parse_ident()?;
        match kw {
            "struct" => Ok(LayoutType::Struct(self.parse_layout_brace_list(depth + 1)?)),
            "packed" => {
                let next = self.parse_ident()?;
                if next != "struct" {
                    return Err(self.err(format!("expected `struct` after `packed`, got `{next}`")));
                }
                Ok(LayoutType::PackedStruct(
                    self.parse_layout_brace_list(depth + 1)?,
                ))
            }
            "union" => Ok(LayoutType::Union(self.parse_layout_brace_list(depth + 1)?)),
            "align" => {
                self.expect_byte(b'(')?;
                let align = self.parse_u32()?;
                self.expect_byte(b')')?;
                let inner = self.parse_layout_type(depth + 1)?;
                Ok(LayoutType::Aligned(Box::new(inner), align))
            }
            "enum" => {
                let tag = if self.peek() == Some(b'(') {
                    self.pos += 1;
                    let tname = self.parse_ident()?;
                    let ty = Self::parse_scalar_ir_type(tname)
                        .ok_or_else(|| self.err(format!("unknown enum tag type `{tname}`")))?;
                    self.expect_byte(b')')?;
                    Some(ty)
                } else {
                    None
                };
                self.expect_byte(b'{')?;
                let mut variants = Vec::new();
                while self.peek() != Some(b'}') {
                    self.expect_byte(b'(')?;
                    let mut fields = Vec::new();
                    while self.peek() != Some(b')') {
                        fields.push(self.parse_layout_type(depth + 1)?);
                        if self.peek() == Some(b',') {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    self.expect_byte(b')')?;
                    variants.push(fields);
                    if self.peek() == Some(b',') {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                self.expect_byte(b'}')?;
                Ok(LayoutType::Enum { tag, variants })
            }
            other => {
                let ty = Self::parse_scalar_ir_type(other)
                    .ok_or_else(|| self.err(format!("unknown type `{other}`")))?;
                Ok(LayoutType::Scalar(ty))
            }
        }
    }

    fn parse_layout_brace_list(&mut self, depth: usize) -> Result<Vec<LayoutType>, ApiError> {
        self.expect_byte(b'{')?;
        let mut out = Vec::new();
        while self.peek() != Some(b'}') {
            out.push(self.parse_layout_type(depth)?);
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else {
                break;
            }
        }
        self.expect_byte(b'}')?;
        Ok(out)
    }

    fn parse_c_type(&mut self, depth: usize) -> Result<CType, ApiError> {
        if depth > 32 {
            return Err(self.err("type nesting exceeds maximum depth"));
        }
        if self.peek() == Some(b'[') {
            self.pos += 1;
            let elem = self.parse_c_type(depth + 1)?;
            self.expect_byte(b';')?;
            let len = self.parse_u32()?;
            self.expect_byte(b']')?;
            return Ok(CType::Array(Box::new(elem), len));
        }
        let kw = self.parse_ident()?;
        match kw {
            "bool" => Ok(CType::Bool),
            "i8" => Ok(CType::I8),
            "u8" => Ok(CType::U8),
            "i16" => Ok(CType::I16),
            "u16" => Ok(CType::U16),
            "i32" => Ok(CType::I32),
            "u32" => Ok(CType::U32),
            "i64" => Ok(CType::I64),
            "u64" => Ok(CType::U64),
            "i128" => Ok(CType::I128),
            "u128" => Ok(CType::U128),
            "f32" => Ok(CType::F32),
            "f64" => Ok(CType::F64),
            "ptr" => Ok(CType::Ptr),
            "struct" => Ok(CType::Struct(self.parse_c_brace_list(depth + 1)?)),
            "packed" => {
                let next = self.parse_ident()?;
                if next != "struct" {
                    return Err(self.err(format!("expected `struct` after `packed`, got `{next}`")));
                }
                Ok(CType::PackedStruct(self.parse_c_brace_list(depth + 1)?))
            }
            "union" => Ok(CType::Union(self.parse_c_brace_list(depth + 1)?)),
            other => Err(self.err(format!("unknown C ABI type `{other}`"))),
        }
    }

    fn parse_c_brace_list(&mut self, depth: usize) -> Result<Vec<CType>, ApiError> {
        self.expect_byte(b'{')?;
        let mut out = Vec::new();
        while self.peek() != Some(b'}') {
            out.push(self.parse_c_type(depth)?);
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else {
                break;
            }
        }
        self.expect_byte(b'}')?;
        Ok(out)
    }

    fn expect_eof(&mut self) -> Result<(), ApiError> {
        if self.peek().is_some() {
            Err(self.err("unexpected trailing characters"))
        } else {
            Ok(())
        }
    }
}

fn parse_c_type_list(spec: Option<&str>) -> Result<Vec<CType>, ApiError> {
    let Some(s) = spec else {
        return Ok(Vec::new());
    };
    let mut p = TypeSpecParser::new(s);
    if p.peek().is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    loop {
        out.push(p.parse_c_type(0)?);
        if p.peek() == Some(b',') {
            p.pos += 1;
            if p.peek().is_none() {
                break;
            }
        } else {
            break;
        }
    }
    p.expect_eof()?;
    Ok(out)
}

fn parse_c_ret_type(spec: Option<&str>) -> Result<Option<CType>, ApiError> {
    let Some(s) = spec else {
        return Ok(None);
    };
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed == "void" {
        return Ok(None);
    }
    let mut p = TypeSpecParser::new(trimmed);
    let ct = p.parse_c_type(0)?;
    p.expect_eof()?;
    Ok(Some(ct))
}

fn format_fields_json(fields: &[bedrock_sdk::FieldLayout]) -> String {
    let mut out = String::from("[");
    for (i, f) in fields.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"offset\":{},\"size\":{},\"align\":{}}}",
            f.offset, f.size, f.align
        );
    }
    out.push(']');
    out
}

fn format_pass_mode_json(mode: &CAbiPassMode) -> String {
    match mode {
        CAbiPassMode::Ignore => "{\"mode\":\"ignore\"}".to_string(),
        CAbiPassMode::Direct(tys) => {
            let parts: Vec<String> = tys.iter().map(|t| json_quote(&t.to_string())).collect();
            format!("{{\"mode\":\"direct\",\"types\":[{}]}}", parts.join(","))
        }
        CAbiPassMode::Indirect(ParamAttr::ByVal { size, align }) => {
            format!("{{\"mode\":\"byval\",\"size\":{size},\"align\":{align}}}")
        }
        CAbiPassMode::Indirect(ParamAttr::SRet { size, align }) => {
            format!("{{\"mode\":\"sret\",\"size\":{size},\"align\":{align}}}")
        }
        CAbiPassMode::Indirect(ParamAttr::NoAlias { .. }) => "{\"mode\":\"noalias\"}".to_string(),
        CAbiPassMode::Indirect(ParamAttr::NoCapture { .. }) => {
            "{\"mode\":\"nocapture\"}".to_string()
        }
        CAbiPassMode::Indirect(ParamAttr::NoUndef) => "{\"mode\":\"noundef\"}".to_string(),
        CAbiPassMode::IndirectCopy { size, align } => {
            format!("{{\"mode\":\"indirect_copy\",\"size\":{size},\"align\":{align}}}")
        }
        CAbiPassMode::IndirectPadded { attr, pad_regs } => {
            let pads: Vec<String> = pad_regs
                .iter()
                .map(|t| json_quote(&t.to_string()))
                .collect();
            let (size, align) = match attr {
                ParamAttr::ByVal { size, align } | ParamAttr::SRet { size, align } => {
                    (*size, *align)
                }
                ParamAttr::NoAlias { .. } | ParamAttr::NoCapture { .. } | ParamAttr::NoUndef => {
                    (0, 1)
                }
            };
            format!(
                "{{\"mode\":\"indirect_padded\",\"size\":{size},\"align\":{align},\"pad_regs\":[{}]}}",
                pads.join(",")
            )
        }
    }
}

fn format_param_attr_json(attr: Option<ParamAttr>) -> String {
    match attr {
        None => "null".to_string(),
        Some(ParamAttr::ByVal { size, align }) => {
            format!("{{\"kind\":\"byval\",\"size\":{size},\"align\":{align}}}")
        }
        Some(ParamAttr::SRet { size, align }) => {
            format!("{{\"kind\":\"sret\",\"size\":{size},\"align\":{align}}}")
        }
        Some(ParamAttr::NoAlias { .. }) => "{\"kind\":\"noalias\"}".to_string(),
        Some(ParamAttr::NoCapture { .. }) => "{\"kind\":\"nocapture\"}".to_string(),
        Some(ParamAttr::NoUndef) => "{\"kind\":\"noundef\"}".to_string(),
    }
}

/// Computes exact target-ABI layout (size, align, field offsets, array stride, or enum tag/payload
/// offsets) for a type specification string, returning structured JSON in `*out_json`.
///
/// # Safety
/// - `type_spec` must be a valid NUL-terminated UTF-8 string.
/// - `out_json` must be a valid non-NULL writable pointer.
/// - `out_diagnostics_json` may be `NULL`, or a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn bedrock_c_layout(
    abi: u32,
    type_spec: *const c_char,
    out_json: *mut *mut c_char,
    out_diagnostics_json: *mut *mut c_char,
) -> BedrockStatus {
    init_out_ptr(out_json);
    run_ffi(out_diagnostics_json, || {
        if out_json.is_null() {
            return Err(ApiError::simple(
                BedrockStatus::ErrInvalidArg,
                "E_INVALID_ARG",
                "`out_json` must not be NULL",
            ));
        }
        let cabi = decode_cabi(abi)?;
        let spec = read_required_cstr(type_spec, "type_spec")?;
        let mut parser = TypeSpecParser::new(&spec);
        let lt = parser.parse_layout_type(0)?;
        parser.expect_eof()?;

        let le = LayoutEngine::new(cabi);
        let map_le = |e: bedrock_sdk::LayoutError| {
            ApiError::simple(BedrockStatus::ErrInvalidArg, "E_LAYOUT", e.to_string())
        };
        let json = match &lt {
            LayoutType::Struct(fields) => {
                let sl = le.struct_layout(fields).map_err(map_le)?;
                format!(
                    "{{\"kind\":\"struct\",\"size\":{},\"align\":{},\"fields\":{}}}",
                    sl.size,
                    sl.align,
                    format_fields_json(&sl.fields)
                )
            }
            LayoutType::PackedStruct(fields) => {
                let sl = le.packed_struct_layout(fields).map_err(map_le)?;
                format!(
                    "{{\"kind\":\"packed_struct\",\"size\":{},\"align\":{},\"fields\":{}}}",
                    sl.size,
                    sl.align,
                    format_fields_json(&sl.fields)
                )
            }
            LayoutType::Union(fields) => {
                let ul = le.union_layout(fields).map_err(map_le)?;
                format!(
                    "{{\"kind\":\"union\",\"size\":{},\"align\":{},\"fields\":{}}}",
                    ul.size,
                    ul.align,
                    format_fields_json(&ul.fields)
                )
            }
            LayoutType::Array(elem, len) => {
                let al = le.array_layout(elem, *len).map_err(map_le)?;
                format!(
                    "{{\"kind\":\"array\",\"size\":{},\"align\":{},\"elem_size\":{},\"stride\":{},\"len\":{}}}",
                    al.size, al.align, al.elem_size, al.stride, al.len
                )
            }
            LayoutType::Enum { tag, variants } => {
                let el = le.enum_layout(*tag, variants).map_err(map_le)?;
                let mut vjson = String::from("[");
                for (i, v) in el.variants.iter().enumerate() {
                    if i > 0 {
                        vjson.push(',');
                    }
                    let _ = write!(
                        vjson,
                        "{{\"size\":{},\"align\":{},\"fields\":{}}}",
                        v.size,
                        v.align,
                        format_fields_json(&v.fields)
                    );
                }
                vjson.push(']');
                format!(
                    "{{\"kind\":\"enum\",\"size\":{},\"align\":{},\"tag_type\":{},\"tag_offset\":{},\"payload_offset\":{},\"variants\":{vjson}}}",
                    el.size,
                    el.align,
                    json_quote(&el.tag_type.to_string()),
                    el.tag_offset,
                    el.payload_offset
                )
            }
            LayoutType::Scalar(_) | LayoutType::Aligned(_, _) => {
                let info = le.layout_of(&lt).map_err(map_le)?;
                let kind = if matches!(lt, LayoutType::Scalar(_)) {
                    "scalar"
                } else {
                    "aligned"
                };
                format!(
                    "{{\"kind\":\"{kind}\",\"size\":{},\"align\":{}}}",
                    info.size, info.align
                )
            }
        };
        write_out_string(out_json, json);
        Ok(())
    })
}

/// Lowers a C function signature under `abi` and returns a structured JSON description of its
/// flattened `.brir` parameters, `byval`/`sret` attributes, return types, and pass modes.
///
/// # Safety
/// - `params_spec` and `ret_spec` may be `NULL` or valid NUL-terminated UTF-8 strings.
/// - `out_json` must be a valid non-NULL writable pointer.
/// - `out_diagnostics_json` may be `NULL`, or a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn bedrock_c_lower_sig(
    abi: u32,
    params_spec: *const c_char,
    ret_spec: *const c_char,
    variadic: bool,
    out_json: *mut *mut c_char,
    out_diagnostics_json: *mut *mut c_char,
) -> BedrockStatus {
    init_out_ptr(out_json);
    run_ffi(out_diagnostics_json, || {
        if out_json.is_null() {
            return Err(ApiError::simple(
                BedrockStatus::ErrInvalidArg,
                "E_INVALID_ARG",
                "`out_json` must not be NULL",
            ));
        }
        let cabi = decode_cabi(abi)?;
        let params_s = read_optional_cstr(params_spec, "params_spec")?;
        let ret_s = read_optional_cstr(ret_spec, "ret_spec")?;
        let params = parse_c_type_list(params_s.as_deref())?;
        let ret = parse_c_ret_type(ret_s.as_deref())?;

        // Validate layouts won't overflow u32 before classifying.
        for p in &params {
            if p.checked_layout(cabi).is_none() {
                return Err(ApiError::simple(
                    BedrockStatus::ErrInvalidArg,
                    "E_LAYOUT",
                    "parameter C type layout overflows u32",
                ));
            }
        }
        if let Some(ref r) = ret {
            if r.checked_layout(cabi).is_none() {
                return Err(ApiError::simple(
                    BedrockStatus::ErrInvalidArg,
                    "E_LAYOUT",
                    "return C type layout overflows u32",
                ));
            }
        }

        let sig = lower_c_signature(&params, ret.as_ref(), cabi);
        let ir_params: Vec<String> = sig
            .params
            .iter()
            .map(|t| json_quote(&t.to_string()))
            .collect();
        let ir_attrs: Vec<String> = (0..sig.params.len())
            .map(|i| format_param_attr_json(sig.param_attrs.get(i).copied().flatten()))
            .collect();
        let ir_rets: Vec<String> = sig
            .rets
            .iter()
            .map(|t| json_quote(&t.to_string()))
            .collect();
        let pmodes: Vec<String> = sig.param_modes.iter().map(format_pass_mode_json).collect();
        let rmode = format_pass_mode_json(&sig.ret_mode);
        let abi_name = match cabi {
            CAbi::SysV64 => "sysv64",
            CAbi::Aapcs64 => "aapcs64",
            CAbi::Aapcs64Darwin => "aapcs64_darwin",
        };
        let json = format!(
            "{{\"abi\":\"{abi_name}\",\"variadic\":{variadic},\"params\":[{}],\"param_attrs\":[{}],\"rets\":[{}],\"param_modes\":[{}],\"ret_mode\":{rmode}}}",
            ir_params.join(","),
            ir_attrs.join(","),
            ir_rets.join(","),
            pmodes.join(","),
        );
        write_out_string(out_json, json);
        Ok(())
    })
}

/// Emits a verified `.brir` module defining an exported uniform wrapper `@wrapper_name` that
/// invokes external C function `c_symbol` with full SysV64/AAPCS64 ABI lowering and optional
/// variadic promotions.
///
/// # Safety
/// - `wrapper_name` and `c_symbol` must be valid non-NULL NUL-terminated UTF-8 strings.
/// - `params_spec`, `ret_spec`, `variadic_arg_specs`, and `out_diagnostics_json` may be `NULL`.
/// - `out_brir` must be a valid non-NULL writable pointer.
#[no_mangle]
pub unsafe extern "C" fn bedrock_c_emit_extern_wrapper(
    abi: u32,
    wrapper_name: *const c_char,
    c_symbol: *const c_char,
    params_spec: *const c_char,
    ret_spec: *const c_char,
    variadic_arg_specs: *const c_char,
    out_brir: *mut *mut c_char,
    out_diagnostics_json: *mut *mut c_char,
) -> BedrockStatus {
    init_out_ptr(out_brir);
    run_ffi(out_diagnostics_json, || {
        if out_brir.is_null() {
            return Err(ApiError::simple(
                BedrockStatus::ErrInvalidArg,
                "E_INVALID_ARG",
                "`out_brir` must not be NULL",
            ));
        }
        let cabi = decode_cabi(abi)?;
        let wname = read_required_cstr(wrapper_name, "wrapper_name")?;
        let csym = read_required_cstr(c_symbol, "c_symbol")?;
        validate_ir_name(&wname, "wrapper_name")?;
        validate_c_sym_name(&csym, "c_symbol")?;

        let params_s = read_optional_cstr(params_spec, "params_spec")?;
        let ret_s = read_optional_cstr(ret_spec, "ret_spec")?;
        let varargs_s = read_optional_cstr(variadic_arg_specs, "variadic_arg_specs")?;

        let fixed_params = parse_c_type_list(params_s.as_deref())?;
        let ret_ty = parse_c_ret_type(ret_s.as_deref())?;
        let var_params = match varargs_s.as_deref() {
            Some(vs) => Some(parse_c_type_list(Some(vs))?),
            None => None,
        };

        for t in fixed_params
            .iter()
            .chain(var_params.iter().flatten())
            .chain(ret_ty.iter())
        {
            if t.checked_layout(cabi).is_none() {
                return Err(ApiError::simple(
                    BedrockStatus::ErrInvalidArg,
                    "E_LAYOUT",
                    "C type layout overflows u32",
                ));
            }
        }

        let mut mb = ModuleBuilder::new();
        let ext_ir_name = format!("__bedrock_cabi_ext_{csym}");
        let ext_id = if var_params.is_some() {
            declare_c_variadic_extern(
                &mut mb,
                &ext_ir_name,
                &csym,
                &fixed_params,
                ret_ty.as_ref(),
                cabi,
            )
            .0
        } else {
            declare_c_extern(
                &mut mb,
                &ext_ir_name,
                &csym,
                &fixed_params,
                ret_ty.as_ref(),
                cabi,
            )
            .0
        };

        let ret_is_agg = ret_ty
            .as_ref()
            .is_some_and(|r| ctype_scalar_ir(r).is_none());
        let wrapper_ret_ty = match ret_ty.as_ref() {
            None => Type::Void,
            Some(r) => ctype_scalar_ir(r).unwrap_or(Type::Void),
        };

        {
            let mut b = mb.begin_ir_builder(&wname, wrapper_ret_ty);
            b.set_exported();

            let mut fixed_args = Vec::with_capacity(fixed_params.len());
            for (i, ct) in fixed_params.iter().enumerate() {
                if let Some(st) = ctype_scalar_ir(ct) {
                    let v = b.add_param(format!("p{i}"), st);
                    fixed_args.push(CArgValue::Scalar(v));
                } else {
                    let v = b.add_param(format!("p{i}"), Type::Ptr);
                    fixed_args.push(CArgValue::AggregatePtr(v));
                }
            }

            let mut var_args = Vec::new();
            if let Some(ref vts) = var_params {
                for (j, vt) in vts.iter().enumerate() {
                    if let Some(st) = ctype_scalar_ir(vt) {
                        let v = b.add_param(format!("v{j}"), st);
                        var_args.push((vt.clone(), CArgValue::Scalar(v)));
                    } else {
                        let v = b.add_param(format!("v{j}"), Type::Ptr);
                        var_args.push((vt.clone(), CArgValue::AggregatePtr(v)));
                    }
                }
            }

            let ret_out_ptr = if ret_is_agg {
                Some(b.add_param("out_ret", Type::Ptr))
            } else {
                None
            };

            let _entry = b.create_and_switch("entry");
            let call_res = if var_params.is_some() {
                emit_c_call_variadic(
                    &mut b,
                    ext_id,
                    &fixed_params,
                    ret_ty.as_ref(),
                    &fixed_args,
                    &var_args,
                    ret_out_ptr,
                    cabi,
                )
            } else {
                emit_c_call(
                    &mut b,
                    ext_id,
                    &fixed_params,
                    ret_ty.as_ref(),
                    &fixed_args,
                    ret_out_ptr,
                    cabi,
                )
            };

            if ret_is_agg || ret_ty.is_none() {
                b.ret_void();
            } else {
                b.ret(call_res.expect("scalar C return must produce a ValueId"));
            }
        }

        let module = mb.finish();
        if let Err(errs) = verify_module_all(&module) {
            let diags = errs
                .iter()
                .map(|e| verify_error_to_diagnostic(&e.error))
                .collect();
            return Err(ApiError::many(
                BedrockStatus::ErrVerify,
                diags,
                SourceMap::new(),
            ));
        }

        write_out_string(out_brir, format_module(&module));
        Ok(())
    })
}

/// Emits a verified `.brir` module exporting a true C-ABI function `@export_c_symbol` that unpacks
/// C struct/union/scalar arguments under `abi` and forwards to a uniform Bedrock function
/// `@internal_fn_name`.
///
/// # Safety
/// - `export_c_symbol` and `internal_fn_name` must be valid non-NULL NUL-terminated UTF-8 strings.
/// - `params_spec`, `ret_spec`, and `out_diagnostics_json` may be `NULL`.
/// - `out_brir` must be a valid non-NULL writable pointer.
#[no_mangle]
pub unsafe extern "C" fn bedrock_c_emit_export_wrapper(
    abi: u32,
    export_c_symbol: *const c_char,
    internal_fn_name: *const c_char,
    params_spec: *const c_char,
    ret_spec: *const c_char,
    out_brir: *mut *mut c_char,
    out_diagnostics_json: *mut *mut c_char,
) -> BedrockStatus {
    init_out_ptr(out_brir);
    run_ffi(out_diagnostics_json, || {
        if out_brir.is_null() {
            return Err(ApiError::simple(
                BedrockStatus::ErrInvalidArg,
                "E_INVALID_ARG",
                "`out_brir` must not be NULL",
            ));
        }
        let cabi = decode_cabi(abi)?;
        let csym = read_required_cstr(export_c_symbol, "export_c_symbol")?;
        let internal = read_required_cstr(internal_fn_name, "internal_fn_name")?;
        validate_c_sym_name(&csym, "export_c_symbol")?;
        validate_ir_name(&internal, "internal_fn_name")?;
        if csym == internal {
            return Err(ApiError::simple(
                BedrockStatus::ErrInvalidArg,
                "E_INVALID_ARG",
                "`export_c_symbol` and `internal_fn_name` must be distinct symbols",
            ));
        }

        let params_s = read_optional_cstr(params_spec, "params_spec")?;
        let ret_s = read_optional_cstr(ret_spec, "ret_spec")?;
        let params = parse_c_type_list(params_s.as_deref())?;
        let ret_ty = parse_c_ret_type(ret_s.as_deref())?;

        for t in params.iter().chain(ret_ty.iter()) {
            if t.checked_layout(cabi).is_none() {
                return Err(ApiError::simple(
                    BedrockStatus::ErrInvalidArg,
                    "E_LAYOUT",
                    "C type layout overflows u32",
                ));
            }
        }

        let ret_is_agg = ret_ty
            .as_ref()
            .is_some_and(|r| ctype_scalar_ir(r).is_none());
        let mut internal_param_tys: Vec<Type> = params
            .iter()
            .map(|ct| ctype_scalar_ir(ct).unwrap_or(Type::Ptr))
            .collect();
        if ret_is_agg {
            internal_param_tys.push(Type::Ptr);
        }
        let internal_ret_ty = match ret_ty.as_ref() {
            None => Type::Void,
            Some(r) => ctype_scalar_ir(r).unwrap_or(Type::Void),
        };

        let mut mb = ModuleBuilder::new();
        let internal_ext = mb.declare_extern(&internal, internal_param_tys, internal_ret_ty);
        let (fid, sig, raw_params) = define_c_fn(
            &mut mb,
            &csym,
            FnLinkage::Export,
            &params,
            ret_ty.as_ref(),
            cabi,
        );

        {
            let mut b = mb.ir_builder(fid);
            let _entry = b.create_and_switch("entry");
            let (sret_ptr, unpacked) = unpack_c_params(&mut b, &params, &sig, &raw_params, cabi);
            let mut call_args = Vec::with_capacity(params.len() + usize::from(ret_is_agg));
            for val_opt in unpacked {
                call_args.push(val_opt.unwrap_or_else(|| b.null_ptr()));
            }

            if ret_is_agg {
                let rt = ret_ty.as_ref().unwrap();
                if let Some(sp) = sret_ptr {
                    call_args.push(sp);
                    b.call(internal_ext, call_args);
                    b.ret_void();
                } else {
                    let layout = rt.layout(cabi);
                    let slot = b.stack_alloc(layout.size.max(1), layout.align.max(1));
                    call_args.push(slot);
                    b.call(internal_ext, call_args);
                    emit_c_ret(
                        &mut b,
                        Some(rt),
                        Some(CArgValue::AggregatePtr(slot)),
                        None,
                        &sig,
                        cabi,
                    );
                }
            } else if let Some(rt) = ret_ty.as_ref() {
                let rv = b
                    .call(internal_ext, call_args)
                    .expect("scalar internal fn must return a ValueId");
                emit_c_ret(
                    &mut b,
                    Some(rt),
                    Some(CArgValue::Scalar(rv)),
                    None,
                    &sig,
                    cabi,
                );
            } else {
                b.call(internal_ext, call_args);
                b.ret_void();
            }
        }

        let module = mb.finish();
        if let Err(errs) = verify_module_all(&module) {
            let diags = errs
                .iter()
                .map(|e| verify_error_to_diagnostic(&e.error))
                .collect();
            return Err(ApiError::many(
                BedrockStatus::ErrVerify,
                diags,
                SourceMap::new(),
            ));
        }

        write_out_string(out_brir, format_module(&module));
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::process::Command;

    const HELLO_BRIR: &str = r#"
data @msg = "hello from libbedrock\0"
extern fn @puts(ptr) -> i32

fn @main() -> i32 {
  entry:
    %p = data_addr @msg
    _ = call @puts(%p)
    %z = iconst i32 0
    ret %z
}
"#;

    unsafe fn take_cstr(p: *mut c_char) -> Option<String> {
        if p.is_null() {
            return None;
        }
        let s = CStr::from_ptr(p).to_string_lossy().into_owned();
        bedrock_string_free(p);
        Some(s)
    }

    #[test]
    fn version_and_spec_are_valid_c_strings() {
        unsafe {
            let ver = CStr::from_ptr(bedrock_version()).to_str().unwrap();
            assert_eq!(ver, env!("CARGO_PKG_VERSION"));
            let spec = CStr::from_ptr(bedrock_spec()).to_str().unwrap();
            assert!(spec.contains("Bedrock IR"));
        }
    }

    #[test]
    fn check_reports_parse_and_verify_json_diagnostics() {
        unsafe {
            // 1. Valid module (using explicit source_len without NUL terminator)
            let name = CString::new("ok.brir").unwrap();
            let input = BedrockModuleInput {
                name: name.as_ptr(),
                source: HELLO_BRIR.as_ptr() as *const c_char,
                source_len: HELLO_BRIR.len(),
            };
            let mut diag = ptr::null_mut();
            assert_eq!(bedrock_check(&input, 1, &mut diag), BedrockStatus::Ok);
            assert!(diag.is_null());

            // 2. Parse error
            let bad_parse = CString::new("fn @broken( { }").unwrap();
            let bad_input = BedrockModuleInput {
                name: name.as_ptr(),
                source: bad_parse.as_ptr(),
                source_len: 0,
            };
            assert_eq!(
                bedrock_check(&bad_input, 1, &mut diag),
                BedrockStatus::ErrParse
            );
            let json = take_cstr(diag).expect("expected parse diagnostic JSON");
            assert!(json.contains("\"ok\":false"), "{json}");
            assert!(json.contains("\"code\":\"E_PARSE\""), "{json}");

            // 3. Verify error (type mismatch)
            let bad_verify = CString::new(
                "fn @bad() -> i32 {\n  entry:\n    %x = iconst i64 1\n    ret %x\n}\n",
            )
            .unwrap();
            let bad_v_input = BedrockModuleInput {
                name: name.as_ptr(),
                source: bad_verify.as_ptr(),
                source_len: 0,
            };
            assert_eq!(
                bedrock_check(&bad_v_input, 1, &mut diag),
                BedrockStatus::ErrVerify
            );
            let json = take_cstr(diag).expect("expected verify diagnostic JSON");
            assert!(json.contains("\"ok\":false"), "{json}");
            assert!(json.contains("ok.brir"), "{json}");
        }
    }

    #[test]
    fn emit_ir_and_llvm_work_via_capi() {
        unsafe {
            let src = CString::new(HELLO_BRIR).unwrap();
            let input = BedrockModuleInput {
                name: ptr::null(),
                source: src.as_ptr(),
                source_len: 0,
            };
            let mut ir_ptr = ptr::null_mut();
            let mut diag = ptr::null_mut();
            assert_eq!(
                bedrock_emit_ir(&input, true, &mut ir_ptr, &mut diag),
                BedrockStatus::Ok
            );
            assert!(diag.is_null());
            let ir = take_cstr(ir_ptr).unwrap();
            assert!(ir.contains("fn @main() -> i32"), "{ir}");

            let mut opts = bedrock_build_options_default();
            opts.debug_info = true;
            let mut ll_ptr = ptr::null_mut();
            assert_eq!(
                bedrock_emit_llvm(&input, &opts, &mut ll_ptr, &mut diag),
                BedrockStatus::Ok
            );
            assert!(diag.is_null());
            let ll = take_cstr(ll_ptr).unwrap();
            assert!(ll.contains("define dso_local i32 @main("), "{ll}");
            assert!(ll.contains("!DICompileUnit"), "{ll}");
        }
    }

    #[test]
    fn build_multi_module_with_incremental_cache_and_run() {
        unsafe {
            let helper_src = CString::new(
                "export fn @add_nums(%a: i32, %b: i32) -> i32 {\n  entry:\n    %s = add %a, %b\n    ret %s\n}\n",
            )
            .unwrap();
            let main_src = CString::new(
                "extern fn @add_nums(i32, i32) -> i32\nfn @main() -> i32 {\n  entry:\n    %a = iconst i32 19\n    %b = iconst i32 23\n    %r = call @add_nums(%a, %b)\n    ret %r\n}\n",
            )
            .unwrap();
            let helper_name = CString::new("helper.brir").unwrap();
            let main_name = CString::new("main.brir").unwrap();
            let inputs = [
                BedrockModuleInput {
                    name: helper_name.as_ptr(),
                    source: helper_src.as_ptr(),
                    source_len: 0,
                },
                BedrockModuleInput {
                    name: main_name.as_ptr(),
                    source: main_src.as_ptr(),
                    source_len: 0,
                },
            ];

            let out_dir =
                std::env::temp_dir().join(format!("bedrock-capi-test-{}", std::process::id()));
            let _ = fs::remove_dir_all(&out_dir);
            fs::create_dir_all(&out_dir).unwrap();
            let cache_dir = out_dir.join("cache");
            let bin_path = out_dir.join("prog");

            let cache_c = CString::new(cache_dir.to_str().unwrap()).unwrap();
            let bin_c = CString::new(bin_path.to_str().unwrap()).unwrap();
            let mut opts = bedrock_build_options_default();
            opts.cache_dir = cache_c.as_ptr();

            let mut stats = BedrockBuildStats::default();
            let mut diag = ptr::null_mut();
            let st1 = bedrock_build(
                inputs.as_ptr(),
                inputs.len(),
                bin_c.as_ptr(),
                &opts,
                &mut stats,
                &mut diag,
            );
            assert_eq!(st1, BedrockStatus::Ok, "diag={:?}", take_cstr(diag));
            assert_eq!(stats.compiled, 2);
            assert_eq!(stats.cached, 0);

            // Second build hits incremental cache for both modules
            let st2 = bedrock_build(
                inputs.as_ptr(),
                inputs.len(),
                bin_c.as_ptr(),
                &opts,
                &mut stats,
                &mut diag,
            );
            assert_eq!(st2, BedrockStatus::Ok, "diag={:?}", take_cstr(diag));
            assert_eq!(stats.compiled, 0);
            assert_eq!(stats.cached, 2);

            let run = Command::new(&bin_path).output().unwrap();
            assert_eq!(run.status.code(), Some(42));

            let _ = fs::remove_dir_all(&out_dir);
        }
    }

    #[test]
    fn invalid_args_return_clean_errors() {
        unsafe {
            let mut diag = ptr::null_mut();
            assert_eq!(
                bedrock_check(ptr::null(), 0, &mut diag),
                BedrockStatus::ErrInvalidArg
            );
            assert!(take_cstr(diag).unwrap().contains("E_INVALID_ARG"));

            let mut bad_opts = bedrock_build_options_default();
            bad_opts.struct_size = 9999;
            let src = CString::new(HELLO_BRIR).unwrap();
            let input = BedrockModuleInput {
                name: ptr::null(),
                source: src.as_ptr(),
                source_len: 0,
            };
            let mut ll = ptr::null_mut();
            assert_eq!(
                bedrock_emit_llvm(&input, &bad_opts, &mut ll, &mut diag),
                BedrockStatus::ErrInvalidArg
            );
            assert!(ll.is_null());
            assert!(take_cstr(diag).unwrap().contains("struct_size"));

            // Freeing NULL is a safe no-op
            bedrock_string_free(ptr::null_mut());
        }
    }

    #[test]
    fn c_layout_lower_sig_and_real_c_struct_variadic_export_interop() {
        unsafe {
            // 1. `bedrock_c_layout` for struct, packed struct, union, array, and tagged enum
            let mut out = ptr::null_mut();
            let mut diag = ptr::null_mut();
            let mixed_spec = CString::new("struct { i32, f32, f64 }").unwrap();
            assert_eq!(
                bedrock_c_layout(
                    BEDROCK_CABI_SYSV64,
                    mixed_spec.as_ptr(),
                    &mut out,
                    &mut diag
                ),
                BedrockStatus::Ok,
                "diag={:?}",
                take_cstr(diag)
            );
            let mixed_json = take_cstr(out).unwrap();
            assert!(
                mixed_json.contains("\"size\":16,\"align\":8"),
                "{mixed_json}"
            );
            assert!(mixed_json.contains("\"offset\":4"), "{mixed_json}");
            assert!(mixed_json.contains("\"offset\":8"), "{mixed_json}");

            let enum_spec = CString::new("enum { (), (i64, i32) }").unwrap();
            assert_eq!(
                bedrock_c_layout(BEDROCK_CABI_HOST, enum_spec.as_ptr(), &mut out, &mut diag),
                BedrockStatus::Ok
            );
            let enum_json = take_cstr(out).unwrap();
            assert!(enum_json.contains("\"tag_type\":\"u8\""), "{enum_json}");
            assert!(enum_json.contains("\"payload_offset\":8"), "{enum_json}");

            // 2. `bedrock_c_lower_sig` for large struct (byval + sret)
            let big3 = CString::new("struct { i64, i64, i64 }").unwrap();
            assert_eq!(
                bedrock_c_lower_sig(
                    BEDROCK_CABI_SYSV64,
                    big3.as_ptr(),
                    big3.as_ptr(),
                    false,
                    &mut out,
                    &mut diag
                ),
                BedrockStatus::Ok
            );
            let sig_json = take_cstr(out).unwrap();
            assert!(sig_json.contains("\"mode\":\"sret\""), "{sig_json}");
            assert!(sig_json.contains("\"mode\":\"byval\""), "{sig_json}");

            // 3. End-to-end real C struct-by-value + variadic + exported C-ABI callback via libbedrock!
            let c_src = r#"
#include <stdint.h>
#include <stdio.h>

struct Mixed { int32_t a; float b; double c; };
struct Big3  { int64_t a, b, c; };

/* Defined in Bedrock via bedrock_c_emit_export_wrapper! */
extern struct Mixed bedrock_make_mixed(int32_t a, double c);

struct Big3 c_combine_big3(struct Big3 x, struct Big3 y) {
    struct Big3 out = { x.a + y.a, x.b + y.b, x.c + y.c };
    return out;
}

int32_t c_call_bedrock_export(void) {
    struct Mixed m = bedrock_make_mixed(10, 5.0);
    return m.a + (int32_t)(m.b * 2.0f) + (int32_t)m.c; /* 10 + 3 + 5 = 18 */
}
"#;
            let out_dir =
                std::env::temp_dir().join(format!("bedrock-capi-ffi-{}", std::process::id()));
            let _ = fs::remove_dir_all(&out_dir);
            fs::create_dir_all(&out_dir).unwrap();
            let c_file = out_dir.join("ffi_lib.c");
            let obj_file = out_dir.join("ffi_lib.o");
            let bin_file = out_dir.join("ffi_app");
            fs::write(&c_file, c_src).unwrap();

            let cc = Command::new("clang")
                .args([
                    "-O2",
                    "-fPIC",
                    "-c",
                    c_file.to_str().unwrap(),
                    "-o",
                    obj_file.to_str().unwrap(),
                ])
                .output()
                .expect("clang must be available");
            assert!(
                cc.status.success(),
                "clang failed:\n{}",
                String::from_utf8_lossy(&cc.stderr)
            );

            // Emit extern wrapper for `c_combine_big3(struct Big3, struct Big3) -> struct Big3`
            let mut w_big3_ptr = ptr::null_mut();
            let w_big3_name = CString::new("wrap_combine_big3").unwrap();
            let c_big3_sym = CString::new("c_combine_big3").unwrap();
            let big3_params =
                CString::new("struct { i64, i64, i64 }, struct { i64, i64, i64 }").unwrap();
            assert_eq!(
                bedrock_c_emit_extern_wrapper(
                    BEDROCK_CABI_HOST,
                    w_big3_name.as_ptr(),
                    c_big3_sym.as_ptr(),
                    big3_params.as_ptr(),
                    big3.as_ptr(),
                    ptr::null(),
                    &mut w_big3_ptr,
                    &mut diag
                ),
                BedrockStatus::Ok,
                "diag={:?}",
                take_cstr(diag)
            );
            let w_big3_brir = take_cstr(w_big3_ptr).unwrap();

            // Emit variadic extern wrapper for `snprintf(ptr, u64, ptr, f32)` (auto f32 -> f64 promotion!)
            let mut w_snp_ptr = ptr::null_mut();
            let w_snp_name = CString::new("wrap_snprintf_f32").unwrap();
            let c_snp_sym = CString::new("snprintf").unwrap();
            let snp_fixed = CString::new("ptr, u64, ptr").unwrap();
            let snp_ret = CString::new("i32").unwrap();
            let snp_var = CString::new("f32").unwrap();
            assert_eq!(
                bedrock_c_emit_extern_wrapper(
                    BEDROCK_CABI_HOST,
                    w_snp_name.as_ptr(),
                    c_snp_sym.as_ptr(),
                    snp_fixed.as_ptr(),
                    snp_ret.as_ptr(),
                    snp_var.as_ptr(),
                    &mut w_snp_ptr,
                    &mut diag
                ),
                BedrockStatus::Ok,
                "diag={:?}",
                take_cstr(diag)
            );
            let w_snp_brir = take_cstr(w_snp_ptr).unwrap();

            // Emit export wrapper for `bedrock_make_mixed(i32, f64) -> struct Mixed`
            let mut w_exp_ptr = ptr::null_mut();
            let exp_sym = CString::new("bedrock_make_mixed").unwrap();
            let int_name = CString::new("internal_make_mixed").unwrap();
            let exp_params = CString::new("i32, f64").unwrap();
            assert_eq!(
                bedrock_c_emit_export_wrapper(
                    BEDROCK_CABI_HOST,
                    exp_sym.as_ptr(),
                    int_name.as_ptr(),
                    exp_params.as_ptr(),
                    mixed_spec.as_ptr(),
                    &mut w_exp_ptr,
                    &mut diag
                ),
                BedrockStatus::Ok,
                "diag={:?}",
                take_cstr(diag)
            );
            let w_exp_brir = take_cstr(w_exp_ptr).unwrap();

            // User frontend `.brir` uses ONLY uniform scalars & pointers (zero ABI logic!)
            let main_brir = r#"
data @fmt = "%.1f\0"
extern fn @wrap_combine_big3(ptr, ptr, ptr) -> void
extern fn @wrap_snprintf_f32(ptr, u64, ptr, f32) -> i32
extern fn @c_call_bedrock_export() -> i32

export fn @internal_make_mixed(%a: i32, %c: f64, %out: ptr) -> void {
  entry:
    store i32 %out, %a
    %off4 = iconst u64 4
    %pb = ptr_add %out, %off4
    %b = fconst f32 1.5
    store f32 %pb, %b
    %off8 = iconst u64 8
    %pc = ptr_add %out, %off8
    store f64 %pc, %c
    ret
}

fn @main() -> i32 {
  entry:
    %x = stack_alloc 24, align 8
    %y = stack_alloc 24, align 8
    %z = stack_alloc 24, align 8
    %o8 = iconst u64 8
    %o16 = iconst u64 16
    %c1 = iconst i64 1
    %c2 = iconst i64 2
    %c3 = iconst i64 3
    %c4 = iconst i64 4
    %c5 = iconst i64 5
    %c6 = iconst i64 6
    store i64 %x, %c1
    %x1 = ptr_add %x, %o8
    store i64 %x1, %c2
    %x2 = ptr_add %x, %o16
    store i64 %x2, %c3
    store i64 %y, %c4
    %y1 = ptr_add %y, %o8
    store i64 %y1, %c5
    %y2 = ptr_add %y, %o16
    store i64 %y2, %c6
    call @wrap_combine_big3(%x, %y, %z)
    %za = load i64 %z
    %z1 = ptr_add %z, %o8
    %zb = load i64 %z1
    %z2 = ptr_add %z, %o16
    %zc = load i64 %z2
    %s1 = add %za, %zb
    %s2 = add %s1, %zc
    %s32 = trunc i32 %s2 ; 5 + 7 + 9 = 21

    %buf = stack_alloc 32, align 1
    %blen = iconst u64 32
    %fp = data_addr @fmt
    %fval = fconst f32 3.5
    %nw = call @wrap_snprintf_f32(%buf, %blen, %fp, %fval) ; "3.5" -> len 3

    %from_c = call @c_call_bedrock_export() ; 18

    %t1 = add %s32, %nw
    %total = add %t1, %from_c ; 21 + 3 + 18 = 42
    ret %total
}
"#;
            let n0 = CString::new("w_big3.brir").unwrap();
            let n1 = CString::new("w_snp.brir").unwrap();
            let n2 = CString::new("w_exp.brir").unwrap();
            let n3 = CString::new("main.brir").unwrap();
            let s0 = CString::new(w_big3_brir).unwrap();
            let s1 = CString::new(w_snp_brir).unwrap();
            let s2 = CString::new(w_exp_brir).unwrap();
            let s3 = CString::new(main_brir).unwrap();

            let modules = [
                BedrockModuleInput {
                    name: n0.as_ptr(),
                    source: s0.as_ptr(),
                    source_len: 0,
                },
                BedrockModuleInput {
                    name: n1.as_ptr(),
                    source: s1.as_ptr(),
                    source_len: 0,
                },
                BedrockModuleInput {
                    name: n2.as_ptr(),
                    source: s2.as_ptr(),
                    source_len: 0,
                },
                BedrockModuleInput {
                    name: n3.as_ptr(),
                    source: s3.as_ptr(),
                    source_len: 0,
                },
            ];

            let obj_c = CString::new(obj_file.to_str().unwrap()).unwrap();
            let extra = [obj_c.as_ptr()];
            let mut opts = bedrock_build_options_default();
            opts.opt_level = BEDROCK_OPT_O2;
            opts.extra_link_args = extra.as_ptr();
            opts.extra_link_args_count = extra.len();

            let bin_c = CString::new(bin_file.to_str().unwrap()).unwrap();
            let st = bedrock_build(
                modules.as_ptr(),
                modules.len(),
                bin_c.as_ptr(),
                &opts,
                ptr::null_mut(),
                &mut diag,
            );
            assert_eq!(st, BedrockStatus::Ok, "diag={:?}", take_cstr(diag));

            let run = Command::new(&bin_file).output().unwrap();
            assert_eq!(run.status.code(), Some(42));

            let _ = fs::remove_dir_all(&out_dir);
        }
    }

    #[test]
    fn capi_variadic_struct_register_exhaustion_matches_clang_o0_and_o3() {
        let clang = std::env::var("BEDROCK_CLANG").unwrap_or_else(|_| "clang".to_string());
        let out_dir =
            std::env::temp_dir().join(format!("bedrock_capi_var_spill_{}", std::process::id()));
        let _ = fs::remove_dir_all(&out_dir);
        fs::create_dir_all(&out_dir).unwrap();

        let c_file = out_dir.join("var_callee.c");
        let obj_file = out_dir.join("var_callee.o");
        fs::write(
            &c_file,
            r#"
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
typedef struct { int64_t a; int64_t b; } Pair;
int32_t check_var_pair(int64_t f0, int64_t f1, int64_t f2, int64_t f3, int64_t f4, ...) {
    va_list ap;
    va_start(ap, f4);
    Pair p = va_arg(ap, Pair);
    int64_t tail = va_arg(ap, int64_t);
    va_end(ap);
    printf("%lld,%lld,%lld\n", (long long)p.a, (long long)p.b, (long long)tail);
    if (f0 + f1 + f2 + f3 + f4 != 15) return 10;
    if (p.a != 11 || p.b != 22 || tail != 33) return 20;
    return 0;
}
"#,
        )
        .unwrap();

        let compile_c = Command::new(&clang)
            .args(["-O2", "-fPIC", "-c"])
            .arg(&c_file)
            .arg("-o")
            .arg(&obj_file)
            .output()
            .unwrap();
        assert!(compile_c.status.success());

        unsafe {
            let mut diag: *mut c_char = ptr::null_mut();
            let mut wrap_out: *mut c_char = ptr::null_mut();
            let wname = CString::new("wrap_check_var_pair").unwrap();
            let csym = CString::new("check_var_pair").unwrap();
            let fixed = CString::new("i64, i64, i64, i64, i64").unwrap();
            let var = CString::new("struct { i64, i64 }, i64").unwrap();
            let ret = CString::new("i32").unwrap();

            assert_eq!(
                bedrock_c_emit_extern_wrapper(
                    BEDROCK_CABI_HOST,
                    wname.as_ptr(),
                    csym.as_ptr(),
                    fixed.as_ptr(),
                    ret.as_ptr(),
                    var.as_ptr(),
                    &mut wrap_out,
                    &mut diag,
                ),
                BedrockStatus::Ok,
                "diag={:?}",
                take_cstr(diag)
            );
            let wrap_brir = take_cstr(wrap_out).unwrap();

            let main_brir = r#"
extern fn @wrap_check_var_pair(i64, i64, i64, i64, i64, ptr, i64) -> i32

fn @main() -> i32 {
  entry:
    %p = stack_alloc 16, align 8
    %c11 = iconst i64 11
    %c22 = iconst i64 22
    %c33 = iconst i64 33
    %o8 = iconst u64 8
    store i64 %p, %c11
    %p1 = ptr_add %p, %o8
    store i64 %p1, %c22
    %f0 = iconst i64 1
    %f1 = iconst i64 2
    %f2 = iconst i64 3
    %f3 = iconst i64 4
    %f4 = iconst i64 5
    %rc = call @wrap_check_var_pair(%f0, %f1, %f2, %f3, %f4, %p, %c33)
    ret %rc
}
"#;
            let n0 = CString::new("wrap.brir").unwrap();
            let n1 = CString::new("main.brir").unwrap();
            let s0 = CString::new(wrap_brir).unwrap();
            let s1 = CString::new(main_brir).unwrap();
            let modules = [
                BedrockModuleInput {
                    name: n0.as_ptr(),
                    source: s0.as_ptr(),
                    source_len: 0,
                },
                BedrockModuleInput {
                    name: n1.as_ptr(),
                    source: s1.as_ptr(),
                    source_len: 0,
                },
            ];
            let obj_c = CString::new(obj_file.to_str().unwrap()).unwrap();
            let extra = [obj_c.as_ptr()];

            for (opt_level, tag) in [(BEDROCK_OPT_NONE, "o0"), (BEDROCK_OPT_SPEED, "o3")] {
                let bin_file = out_dir.join(format!("var_spill_{tag}"));
                let bin_c = CString::new(bin_file.to_str().unwrap()).unwrap();
                let mut opts = bedrock_build_options_default();
                opts.opt_level = opt_level;
                opts.optimize = opt_level != BEDROCK_OPT_NONE;
                opts.extra_link_args = extra.as_ptr();
                opts.extra_link_args_count = extra.len();

                let st = bedrock_build(
                    modules.as_ptr(),
                    modules.len(),
                    bin_c.as_ptr(),
                    &opts,
                    ptr::null_mut(),
                    &mut diag,
                );
                assert_eq!(st, BedrockStatus::Ok, "diag={:?}", take_cstr(diag));

                let run = Command::new(&bin_file).output().unwrap();
                assert_eq!(
                    run.status.code(),
                    Some(0),
                    "variadic struct spill failed at {tag}, stdout={}",
                    String::from_utf8_lossy(&run.stdout)
                );
                assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "11,22,33");
            }

            // Also verify BEDROCK_CABI_AAPCS64_DARWIN and i128 layout
            let mut out: *mut c_char = ptr::null_mut();
            let i128_spec = CString::new("struct { i8, i128 }").unwrap();
            assert_eq!(
                bedrock_c_layout(
                    BEDROCK_CABI_AAPCS64_DARWIN,
                    i128_spec.as_ptr(),
                    &mut out,
                    &mut diag
                ),
                BedrockStatus::Ok
            );
            let layout_json = take_cstr(out).unwrap();
            assert!(layout_json.contains("\"size\":32"));
            assert!(layout_json.contains("\"align\":16"));

            let _ = fs::remove_dir_all(&out_dir);
        }
    }

    #[test]
    fn capi_full_lto_and_pgo_options_validation() {
        let out_dir =
            std::env::temp_dir().join(format!("bedrock_capi_lto_pgo_{}", std::process::id()));
        let _ = fs::remove_dir_all(&out_dir);
        fs::create_dir_all(&out_dir).unwrap();

        let src =
            CString::new("fn @main() -> i32 {\n entry:\n %z = iconst i32 0\n ret %z\n}\n").unwrap();
        let name = CString::new("main.brir").unwrap();
        let modules = [BedrockModuleInput {
            name: name.as_ptr(),
            source: src.as_ptr(),
            source_len: 0,
        }];
        let bin = out_dir.join("app_full_lto");
        let bin_c = CString::new(bin.to_str().unwrap()).unwrap();

        unsafe {
            let mut diag: *mut c_char = ptr::null_mut();

            // 1. BEDROCK_PGO_USE without pgo_path must fail with ErrInvalidArg
            let mut bad_opts = bedrock_build_options_default();
            bad_opts.pgo_mode = BEDROCK_PGO_USE;
            bad_opts.pgo_path = ptr::null();
            let st_bad = bedrock_build(
                modules.as_ptr(),
                modules.len(),
                bin_c.as_ptr(),
                &bad_opts,
                ptr::null_mut(),
                &mut diag,
            );
            assert_eq!(st_bad, BedrockStatus::ErrInvalidArg);
            let _ = take_cstr(diag);

            // 2. BEDROCK_LTO_FULL builds and executes cleanly
            let mut lto_opts = bedrock_build_options_default();
            lto_opts.opt_level = BEDROCK_OPT_SPEED;
            lto_opts.lto = BEDROCK_LTO_FULL;
            diag = ptr::null_mut();
            let st_ok = bedrock_build(
                modules.as_ptr(),
                modules.len(),
                bin_c.as_ptr(),
                &lto_opts,
                ptr::null_mut(),
                &mut diag,
            );
            assert_eq!(st_ok, BedrockStatus::Ok, "diag={:?}", take_cstr(diag));
            let run = Command::new(&bin).output().unwrap();
            assert!(run.status.success());
        }

        let _ = fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn security_capi_guards_small_struct_size_slice_bounds_and_zero_sized_array_dos() {
        let src =
            CString::new("export fn @f() -> i32 {\n entry:\n %z = iconst i32 0\n ret %z\n}\n")
                .unwrap();
        let name = CString::new("ok.brir").unwrap();
        let mod_in = BedrockModuleInput {
            name: name.as_ptr(),
            source: src.as_ptr(),
            source_len: 0,
        };

        unsafe {
            // 1. Small heap-allocated 8-byte aligned buffer with struct_size=8 must fail BEFORE reading 104 bytes.
            #[repr(C, align(8))]
            struct SmallOpts {
                struct_size: u32,
                _pad: u32,
            }
            let small_buf = Box::new(SmallOpts {
                struct_size: 8,
                _pad: 0,
            });
            let small_ptr = (&*small_buf as *const SmallOpts).cast::<BedrockBuildOptions>();
            let mut out_ll: *mut c_char = ptr::null_mut();
            let mut diag: *mut c_char = ptr::null_mut();
            let st = bedrock_emit_llvm(&mod_in, small_ptr, &mut out_ll, &mut diag);
            assert_eq!(st, BedrockStatus::ErrInvalidArg);
            assert!(out_ll.is_null());
            let msg = take_cstr(diag).unwrap_or_default();
            assert!(msg.contains("struct_size mismatch"), "{msg}");

            // 2. Oversized `source_len > isize::MAX` must be rejected cleanly without UB.
            let huge_in = BedrockModuleInput {
                name: name.as_ptr(),
                source: src.as_ptr(),
                source_len: (isize::MAX as usize).saturating_add(1),
            };
            diag = ptr::null_mut();
            let st2 = bedrock_check(&huge_in, 1, &mut diag);
            assert_eq!(st2, BedrockStatus::ErrInvalidArg);
            let _ = take_cstr(diag);

            // 3. Nested zero-sized array C ABI spec must finish in O(1) without hanging.
            let dos_spec =
                CString::new("struct { [[struct {}; 4294967295]; 4294967295], i32 }").unwrap();
            let ret_spec = CString::new("void").unwrap();
            let mut out_json: *mut c_char = ptr::null_mut();
            diag = ptr::null_mut();
            let st3 = bedrock_c_lower_sig(
                BEDROCK_CABI_SYSV64,
                dos_spec.as_ptr(),
                ret_spec.as_ptr(),
                false,
                &mut out_json,
                &mut diag,
            );
            assert_eq!(st3, BedrockStatus::Ok, "diag={:?}", take_cstr(diag));
            assert!(take_cstr(out_json).unwrap().contains("\"params\""));
        }
    }
}

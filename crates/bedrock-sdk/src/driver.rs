use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;

use bedrock_backend::{
    emit_llvm_ir_with_options, find_clang, find_llvm_profdata, sanitize_filename_component,
    validate_target_spec, BackendError, CompileOptions, CompiledObject, LlvmBackend, LtoMode,
    OptLevel, PgoMode, TargetSpec, TempDir,
};
use bedrock_ir::{
    format_module, parse_module_recovering, verify_module_all, verify_modules_link,
    LocatedVerifyError, Module, ParseError, ParseSpans, VerifyError,
};
use bedrock_opt::{optimize_module, optimize_module_with_trace, OptConfig};
use thiserror::Error;

use crate::diagnostics::{Diagnostic, SourceMap};

/// Parsed `.brir` input module registered in a [`SourceMap`] alongside token spans.
pub struct ParsedSourceModule {
    pub display_name: String,
    pub module_name: String,
    pub file_id: u32,
    pub module: Module,
    pub spans: ParseSpans,
}

/// Failure payload returned by [`parse_and_verify_brir_sources`].
pub struct ParseVerifyFailure {
    pub had_parse_error: bool,
    pub diagnostics: Vec<Diagnostic>,
    pub sources: SourceMap,
}

/// Parses (with error recovery), verifies every module, and runs cross-module link verification
/// across `(display_name, module_name, source_text)` inputs in one pass.
pub fn parse_and_verify_brir_sources(
    inputs: &[(String, String, String)],
) -> Result<(Vec<ParsedSourceModule>, SourceMap), ParseVerifyFailure> {
    let mut sources = SourceMap::new();
    let mut parsed = Vec::with_capacity(inputs.len());
    let mut diags = Vec::new();
    let mut had_parse_error = false;

    for (display_name, module_name, src) in inputs {
        let file_id = sources.add_file(display_name.clone(), src.clone());
        let (module, spans, parse_errs) = parse_module_recovering(src);
        if !parse_errs.is_empty() {
            had_parse_error = true;
            for err in &parse_errs {
                diags.push(parse_error_to_diagnostic(err, file_id, &sources));
            }
        }
        parsed.push(ParsedSourceModule {
            display_name: display_name.clone(),
            module_name: module_name.clone(),
            file_id,
            module,
            spans,
        });
    }

    for item in &parsed {
        if let Err(errs) = verify_module_all(&item.module) {
            for err in &errs {
                diags.push(verify_error_to_diagnostic_with_spans(
                    err,
                    item.file_id,
                    &item.spans,
                    &sources,
                ));
            }
        }
    }

    if parsed.len() > 1 {
        let link_inputs: Vec<(&str, &Module)> = parsed
            .iter()
            .map(|p| (p.display_name.as_str(), &p.module))
            .collect();
        if let Err(errs) = verify_modules_link(&link_inputs) {
            for err in &errs {
                diags.push(verify_error_to_diagnostic(err));
            }
        }
    }

    if !diags.is_empty() {
        return Err(ParseVerifyFailure {
            had_parse_error,
            diagnostics: diags,
            sources,
        });
    }
    Ok((parsed, sources))
}

static CACHE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static CACHED_ARCHIVER: OnceLock<String> = OnceLock::new();
static CACHED_HAS_LLD: OnceLock<bool> = OnceLock::new();
static CACHED_HAS_MOLD: OnceLock<bool> = OnceLock::new();
static CACHED_NATIVE_CPU_ID: OnceLock<Vec<u8>> = OnceLock::new();

/// Artifact type produced by the Bedrock build driver.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum OutputKind {
    /// Standalone native executable binary.
    #[default]
    Executable,
    /// Relocatable native object file (`.o`).
    Object,
    /// Static archive library (`.a`) via `ar` / `llvm-ar`.
    StaticLib,
    /// Dynamic shared library (`.so` / `.dylib`) via `clang -shared`.
    SharedLib,
}

/// System linker selection forwarded to `clang -fuse-ld=...`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LinkerKind {
    /// Use the system `clang` default linker.
    #[default]
    Default,
    /// Use LLVM's `lld` (`-fuse-ld=lld`).
    Lld,
    /// Use `mold` (`-fuse-ld=mold`).
    Mold,
    /// Explicit linker name passed to `-fuse-ld=<name>` (e.g. `"bfd"`, `"gold"`).
    Custom(String),
}

impl LinkerKind {
    /// Parses a linker flag value (`"default"`, `"clang"`, `""`, `"lld"`, `"mold"`, or a custom
    /// linker name) into a [`LinkerKind`].
    pub fn parse(val: &str) -> Self {
        match val {
            "default" | "clang" | "" => LinkerKind::Default,
            "lld" => LinkerKind::Lld,
            "mold" => LinkerKind::Mold,
            other => LinkerKind::Custom(other.to_string()),
        }
    }
}

/// Summary of fresh compilations vs incremental `.o` cache hits during a build.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct BuildStats {
    pub compiled: usize,
    pub cached: usize,
}

/// Configuration for building Bedrock `Module`(s) into native objects, libraries, or executables.
#[derive(Clone, Debug)]
pub struct BuildConfig {
    pub module_name: String,
    pub optimize: bool,
    /// Optional explicit optimization level (`-O0`/`-O1`/`-O2`/`-O3`/`-Os`). When `None`,
    /// falls back to `optimize` (`true` -> `OptLevel::Speed`, `false` -> `OptLevel::None`).
    pub opt_level: Option<OptLevel>,
    pub target: TargetSpec,
    pub debug_info: bool,
    pub lto: LtoMode,
    /// Profile-Guided Optimization mode (`None`, `Generate`, or `Use`).
    pub pgo: PgoMode,
    pub output_kind: OutputKind,
    pub linker: LinkerKind,
    /// Strip symbol tables and debug sections from linked executables/shared libraries
    /// (`-Wl,-s` on ELF, `-Wl,-S` on macOS; ignored when `debug_info` is true).
    pub strip: bool,
    /// Optional directory for content-hashed incremental `.o` caching (and ThinLTO cache).
    pub cache_dir: Option<PathBuf>,
    /// Additional flags forwarded to the system linker (e.g. `["-lm", "-lpthread", "-lz"]`).
    pub extra_link_args: Vec<String>,
}

impl Default for BuildConfig {
    fn default() -> Self {
        Self {
            module_name: "bedrock_module".to_string(),
            optimize: true,
            opt_level: None,
            target: TargetSpec::portable_host(),
            debug_info: false,
            lto: LtoMode::None,
            pgo: PgoMode::None,
            output_kind: OutputKind::Executable,
            linker: LinkerKind::Default,
            strip: false,
            cache_dir: None,
            extra_link_args: Vec::new(),
        }
    }
}

impl BuildConfig {
    /// Release build tuned for the current host CPU (`-march=native` / `-mcpu=native`) with ThinLTO.
    pub fn release_native() -> Self {
        Self {
            optimize: true,
            opt_level: Some(OptLevel::Speed),
            target: TargetSpec::native_host(),
            debug_info: false,
            lto: LtoMode::Thin,
            ..Self::default()
        }
    }

    /// Portable release build (`x86-64-v2` / `generic` aarch64) with ThinLTO for multi-module linking.
    pub fn release_portable() -> Self {
        Self {
            optimize: true,
            opt_level: Some(OptLevel::Speed),
            target: TargetSpec::portable_host(),
            debug_info: false,
            lto: LtoMode::Thin,
            ..Self::default()
        }
    }

    /// Resolves the effective [`OptLevel`] honoring `opt_level` if set, otherwise `optimize`.
    pub fn effective_opt_level(&self) -> OptLevel {
        self.opt_level.unwrap_or(if self.optimize {
            OptLevel::Speed
        } else {
            OptLevel::None
        })
    }

    /// Returns `true` if optimization passes should run.
    pub fn should_optimize(&self) -> bool {
        self.effective_opt_level().is_optimized()
    }

    /// Builds `CompileOptions` for a specific module name from this `BuildConfig`.
    pub fn compile_options(&self, module_name: impl Into<String>) -> CompileOptions {
        CompileOptions {
            module_name: module_name.into(),
            opt_level: self.effective_opt_level(),
            target: self.target.clone(),
            debug_info: self.debug_info,
            lto: self.lto,
            pgo: self.pgo.clone(),
            dso_local: self.output_kind == OutputKind::Executable,
        }
    }
}

fn format_verify_error_list(errs: &[VerifyError]) -> String {
    let mut out = format!("{} errors:", errs.len());
    for err in errs {
        out.push_str("\n  - ");
        out.push_str(&err.to_string());
    }
    out
}

#[derive(Debug, Error)]
pub enum DriverError {
    #[error("IR verification failed: {0}")]
    Verify(#[from] VerifyError),
    #[error("IR verification failed with {}", format_verify_error_list(.0))]
    VerifyAll(Vec<VerifyError>),
    #[error("post-optimization IR verification failed: {0}")]
    PostOptVerify(VerifyError),
    #[error("post-optimization IR verification failed with {}", format_verify_error_list(.0))]
    PostOptVerifyAll(Vec<VerifyError>),
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),
    #[error("I/O error: {0}")]
    Io(String),
    #[error("linker `{linker}` failed:\n{stderr}")]
    Linker { linker: String, stderr: String },
    #[error("archiver `{archiver}` failed:\n{stderr}")]
    Archiver { archiver: String, stderr: String },
    #[error("invalid build configuration: {0}")]
    Config(String),
}

impl DriverError {
    /// Returns all [`VerifyError`]s carried by this error (empty for non-verification errors).
    pub fn verify_errors(&self) -> Vec<&VerifyError> {
        match self {
            DriverError::Verify(e) | DriverError::PostOptVerify(e) => vec![e],
            DriverError::VerifyAll(es) | DriverError::PostOptVerifyAll(es) => es.iter().collect(),
            _ => Vec::new(),
        }
    }

    /// Converts this `DriverError` into structured [`Diagnostic`]s (preserving individual
    /// [`VerifyError`] codes/hints and annotating post-opt verification failures).
    pub fn to_diagnostics(&self, fallback_code: &str) -> Vec<Diagnostic> {
        let is_post_opt = matches!(
            self,
            DriverError::PostOptVerify(_) | DriverError::PostOptVerifyAll(_)
        );
        let verrs = self.verify_errors();
        if !verrs.is_empty() {
            verrs
                .into_iter()
                .map(|e| {
                    let d = verify_error_to_diagnostic(e);
                    if is_post_opt {
                        d.with_note("internal post-optimization verification failure")
                    } else {
                        d
                    }
                })
                .collect()
        } else {
            vec![Diagnostic::error(self.to_string()).with_code(fallback_code)]
        }
    }

    fn from_verify_errors(errs: Vec<VerifyError>, post_opt: bool) -> Self {
        if errs.len() == 1 {
            let e = errs.into_iter().next().unwrap();
            if post_opt {
                DriverError::PostOptVerify(e)
            } else {
                DriverError::Verify(e)
            }
        } else if post_opt {
            DriverError::PostOptVerifyAll(errs)
        } else {
            DriverError::VerifyAll(errs)
        }
    }
}

fn verify_for_driver(module: &Module, post_opt: bool) -> Result<(), DriverError> {
    if let Err(errs) = verify_module_all(module) {
        return Err(DriverError::from_verify_errors(
            errs.into_iter().map(|e| e.error).collect(),
            post_opt,
        ));
    }
    Ok(())
}

/// Runs `bedrock-opt` lowering/optimization passes on a `Module` that has already passed
/// `verify_module_all` (skipping redundant pre-opt verification while still verifying post-opt IR).
pub fn prepare_module_preverified(
    module: &mut Module,
    optimize: bool,
    force_lower_hir: bool,
) -> Result<(), DriverError> {
    if optimize || force_lower_hir {
        let opt_cfg = if optimize {
            OptConfig::default()
        } else {
            OptConfig {
                lower_pipelines: force_lower_hir,
                lower_soa: force_lower_hir,
                lower_regions: force_lower_hir,
                inline: false,
                elim_bounds_checks: false,
                const_fold: false,
                dce: false,
                verify_each_pass: cfg!(debug_assertions),
            }
        };
        optimize_module(module, &opt_cfg);
        verify_for_driver(module, true)?;
    }
    Ok(())
}

/// Verifies and runs `bedrock-opt` lowering/optimization passes on a `Module`.
pub fn prepare_module(
    module: &mut Module,
    optimize: bool,
    force_lower_hir: bool,
) -> Result<(), DriverError> {
    verify_for_driver(module, false)?;
    prepare_module_preverified(module, optimize, force_lower_hir)
}

/// Converts a [`VerifyError`] into a structured [`Diagnostic`] populated with a stable error code,
/// IR location note, and actionable fix hint (compatible with `--diagnostics=json`).
pub fn verify_error_to_diagnostic(err: &VerifyError) -> Diagnostic {
    let mut diag = Diagnostic::error(err.to_string()).with_code(err.code());
    if let Some(loc) = err.location_hint() {
        diag = diag.with_note(format!("in {loc}"));
    }
    if let Some(hint) = err.fix_hint() {
        diag = diag.with_fix_hint(hint);
    }
    diag
}

/// Converts a [`LocatedVerifyError`] into a [`Diagnostic`] with exact `.brir` source span
/// resolved from [`ParseSpans`].
pub fn verify_error_to_diagnostic_with_spans(
    err: &LocatedVerifyError,
    file_id: u32,
    spans: &ParseSpans,
    sources: &SourceMap,
) -> Diagnostic {
    let mut diag = verify_error_to_diagnostic(&err.error);
    if let Some(loc) = err.site.and_then(|s| s.resolve_in(spans)) {
        if let Some(file) = sources.file(file_id) {
            diag = diag.with_span(file.span_at_line_col_len(file_id, loc.line, loc.col, loc.len));
        }
    }
    diag
}

/// Converts a `.brir` [`ParseError`] into a spanned [`Diagnostic`] (propagating `fix_hint`).
pub fn parse_error_to_diagnostic(
    err: &ParseError,
    file_id: u32,
    sources: &SourceMap,
) -> Diagnostic {
    let mut diag = Diagnostic::error(err.message.clone()).with_code("E_PARSE");
    if let Some(file) = sources.file(file_id) {
        diag = diag.with_span(file.span_at_line_col_len(file_id, err.line, err.col, err.len));
    }
    if let Some(ref hint) = err.fix_hint {
        diag = diag.with_fix_hint(hint.clone());
    }
    diag
}

/// Runs `bedrock-opt` on a pre-verified owned `Module`, capturing canonical `.brir` after every
/// pass, verifies the final IR, and returns a human-readable pass-by-pass dump.
pub fn emit_opt_pass_dump_preverified(mut module: Module) -> Result<String, DriverError> {
    let trace = optimize_module_with_trace(&mut module, &OptConfig::default());
    verify_for_driver(&module, true)?;

    let mut out = String::new();
    for (idx, snap) in trace.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(&format!("; === pass: {} ===\n", snap.pass));
        out.push_str(&snap.ir);
    }
    Ok(out)
}

/// Verifies `module`, runs `bedrock-opt` capturing canonical `.brir` after every pass, verifies
/// the final IR, and returns a human-readable pass-by-pass dump.
pub fn emit_opt_pass_dump(module: &Module) -> Result<String, DriverError> {
    verify_for_driver(module, false)?;
    emit_opt_pass_dump_preverified(module.clone())
}

/// Prepares a pre-verified owned `Module` and returns canonical `.brir` text.
pub fn emit_ir_text_preverified(mut module: Module, optimize: bool) -> Result<String, DriverError> {
    prepare_module_preverified(&mut module, optimize, false)?;
    Ok(format_module(&module))
}

/// Prepares a module and returns canonical `.brir` text.
pub fn emit_ir_text(module: &Module, optimize: bool) -> Result<String, DriverError> {
    verify_for_driver(module, false)?;
    emit_ir_text_preverified(module.clone(), optimize)
}

/// Prepares a module (lowering High IR) and returns modern LLVM `.ll` text using default target options.
pub fn emit_llvm_text(module: &Module, optimize: bool) -> Result<String, DriverError> {
    let cfg = BuildConfig {
        optimize,
        ..BuildConfig::default()
    };
    emit_llvm_text_with_config(module, &cfg)
}

/// Prepares a pre-verified owned `Module` (lowering High IR) and returns modern LLVM `.ll` text
/// honoring `cfg`.
pub fn emit_llvm_text_with_config_preverified(
    mut module: Module,
    cfg: &BuildConfig,
) -> Result<String, DriverError> {
    prepare_module_preverified(&mut module, cfg.should_optimize(), true)?;
    let opts = cfg.compile_options(&cfg.module_name);
    Ok(emit_llvm_ir_with_options(&module, &opts)?)
}

/// Prepares a module (lowering High IR) and returns modern LLVM `.ll` text honoring `cfg`
/// (target triple, debug info, optimization level).
pub fn emit_llvm_text_with_config(
    module: &Module,
    cfg: &BuildConfig,
) -> Result<String, DriverError> {
    verify_for_driver(module, false)?;
    emit_llvm_text_with_config_preverified(module.clone(), cfg)
}

/// Compiles a single `Module` into a relocatable native `.o` object file (honoring `cfg.cache_dir`
/// when configured).
pub fn compile_to_object(
    module: &Module,
    cfg: &BuildConfig,
) -> Result<CompiledObject, DriverError> {
    let pgo_digest = precompute_pgo_digest(&cfg.pgo);
    let temp_dir =
        TempDir::new("obj").map_err(|e| DriverError::Io(format!("creating temp dir: {e}")))?;
    let safe_name = sanitize_filename_component(&cfg.module_name);
    let fallback_path = temp_dir.path().join(format!("{safe_name}.o"));
    let (obj_path, _) = compile_module_to_obj_path(
        module.clone(),
        false,
        cfg,
        &fallback_path,
        pgo_digest.as_ref(),
    )?;
    let bytes = fs::read(&obj_path)
        .map_err(|e| DriverError::Io(format!("reading `{}`: {e}", obj_path.display())))?;
    Ok(CompiledObject { bytes })
}

fn compile_module_to_obj_path(
    mut module: Module,
    preverified: bool,
    cfg: &BuildConfig,
    out_obj_path: &Path,
    pgo_digest: Option<&[u8; 32]>,
) -> Result<(PathBuf, bool), DriverError> {
    if preverified {
        prepare_module_preverified(&mut module, cfg.should_optimize(), true)?;
    } else {
        prepare_module(&mut module, cfg.should_optimize(), true)?;
    }

    let opts = cfg.compile_options(&cfg.module_name);
    validate_target_spec(&opts.target)?;

    let ll_text = emit_llvm_ir_with_options(&module, &opts)?;

    if let Some(ref cache_dir) = cfg.cache_dir {
        let key = compute_cache_key(&ll_text, &opts, pgo_digest);
        let safe_name = sanitize_filename_component(&opts.module_name);
        let cache_path = cache_dir.join(format!("{safe_name}_{key}.o"));
        if cache_path.is_file() {
            return Ok((cache_path, true));
        }

        fs::create_dir_all(cache_dir).map_err(|e| {
            DriverError::Io(format!("creating cache dir `{}`: {e}", cache_dir.display()))
        })?;
        // Reserve an exclusively created (`O_EXCL`) temp path to prevent symlink overwrites.
        let mut tmp_path = None;
        for _ in 0..64 {
            let seq = CACHE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let cand = cache_dir.join(format!(".tmp_{}_{}_{}.o", std::process::id(), seq, key));
            match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&cand)
            {
                Ok(_) => {
                    tmp_path = Some(cand);
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(DriverError::Io(format!("creating cache temp file: {e}"))),
            }
        }
        let tmp_path = tmp_path.ok_or_else(|| {
            DriverError::Io("failed to create unique cache temp file after 64 attempts".into())
        })?;
        if let Err(e) = LlvmBackend::new().compile_ll_text_to_path(&ll_text, &opts, &tmp_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(DriverError::Backend(e));
        }
        if let Err(e) = fs::rename(&tmp_path, &cache_path) {
            let _ = fs::remove_file(&tmp_path);
            if !cache_path.is_file() {
                return Err(DriverError::Io(format!("committing cache object: {e}")));
            }
        }
        return Ok((cache_path, false));
    }

    LlvmBackend::new().compile_ll_text_to_path(&ll_text, &opts, out_obj_path)?;
    Ok((out_obj_path.to_path_buf(), false))
}

/// Detects an available archiver (`BEDROCK_AR`, `llvm-ar`, or `ar`), returning `None` if none can be spawned.
pub fn detect_archiver() -> Option<String> {
    if let Ok(explicit) = env::var("BEDROCK_AR") {
        if !explicit.is_empty() {
            return Some(explicit);
        }
    }
    if Command::new("llvm-ar")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        return Some("llvm-ar".to_string());
    }
    // Note: BSD/macOS `/usr/bin/ar` rejects `--version` with exit code 1, so only check spawnability.
    if Command::new("ar").arg("-V").output().is_ok() {
        return Some("ar".to_string());
    }
    None
}

fn find_archiver() -> String {
    if let Ok(explicit) = env::var("BEDROCK_AR") {
        if !explicit.is_empty() {
            return explicit;
        }
    }
    CACHED_ARCHIVER
        .get_or_init(|| detect_archiver().unwrap_or_else(|| "ar".to_string()))
        .clone()
}

fn safe_ar_path(path: &Path) -> std::ffi::OsString {
    let s = path.as_os_str();
    if path
        .to_str()
        .is_some_and(|t| t.starts_with('-') || t.starts_with('@'))
    {
        let mut out = std::ffi::OsString::from("./");
        out.push(s);
        out
    } else {
        s.to_os_string()
    }
}

/// Returns `true` if `ld.lld` is available on `PATH`.
pub fn has_lld_on_path() -> bool {
    *CACHED_HAS_LLD.get_or_init(|| {
        Command::new("ld.lld")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    })
}

/// Returns `true` if `mold` is available on `PATH`.
pub fn has_mold_on_path() -> bool {
    *CACHED_HAS_MOLD.get_or_init(|| {
        Command::new("mold")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    })
}

fn validate_linker_flag(linker: &LinkerKind) -> Result<Option<String>, DriverError> {
    match linker {
        LinkerKind::Default => Ok(None),
        LinkerKind::Lld => Ok(Some("-fuse-ld=lld".to_string())),
        LinkerKind::Mold => Ok(Some("-fuse-ld=mold".to_string())),
        LinkerKind::Custom(name) => {
            let valid = !name.is_empty()
                && !name.starts_with('-')
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'));
            if !valid {
                return Err(DriverError::Config(format!(
                    "invalid linker name `{name}` (must contain only ASCII letters, digits, `_`, or `-`)"
                )));
            }
            Ok(Some(format!("-fuse-ld={name}")))
        }
    }
}

/// Compiles one or more Bedrock `Module`s (in parallel when multiple modules are provided, with
/// optional content-hashed `.o` caching via `cfg.cache_dir`) and packages them according to
/// `cfg.output_kind` (`Executable`, `Object`, `StaticLib`, or `SharedLib`).
pub fn compile_modules_with_stats(
    modules: &[(&str, &Module)],
    output_path: &Path,
    cfg: &BuildConfig,
) -> Result<BuildStats, DriverError> {
    if modules.is_empty() {
        return Err(DriverError::Config(
            "at least one module is required".into(),
        ));
    }
    validate_target_spec(&cfg.target)?;

    if modules.len() > 1 {
        if let Err(link_errs) = verify_modules_link(modules) {
            return Err(DriverError::from_verify_errors(link_errs, false));
        }
    }

    let owned: Vec<(String, Module)> = modules
        .iter()
        .map(|&(name, m)| (name.to_string(), m.clone()))
        .collect();
    compile_modules_owned(owned, false, output_path, cfg)
}

/// Compiles one or more already-verified owned Bedrock `Module`s (having passed both
/// `verify_module_all` and `verify_modules_link`) without redundant verification or `Module::clone`.
pub fn compile_modules_with_stats_preverified(
    modules: Vec<(String, Module)>,
    output_path: &Path,
    cfg: &BuildConfig,
) -> Result<BuildStats, DriverError> {
    if modules.is_empty() {
        return Err(DriverError::Config(
            "at least one module is required".into(),
        ));
    }
    validate_target_spec(&cfg.target)?;
    compile_modules_owned(modules, true, output_path, cfg)
}

fn compile_modules_owned(
    mut modules: Vec<(String, Module)>,
    preverified: bool,
    output_path: &Path,
    cfg: &BuildConfig,
) -> Result<BuildStats, DriverError> {
    let pgo_digest = precompute_pgo_digest(&cfg.pgo);

    if cfg.output_kind == OutputKind::Object {
        if modules.len() != 1 {
            return Err(DriverError::Config(
                "`OutputKind::Object` accepts a single module".into(),
            ));
        }
        let (name, module) = modules.pop().unwrap();
        let mut mod_cfg = cfg.clone();
        mod_cfg.module_name = name;
        let (obj_path, was_cached) = compile_module_to_obj_path(
            module,
            preverified,
            &mod_cfg,
            output_path,
            pgo_digest.as_ref(),
        )?;
        if obj_path != output_path {
            fs::copy(&obj_path, output_path).map_err(|e| {
                DriverError::Io(format!("writing `{}`: {e}", output_path.display()))
            })?;
        }
        return Ok(BuildStats {
            compiled: usize::from(!was_cached),
            cached: usize::from(was_cached),
        });
    }

    let temp_dir =
        TempDir::new("link").map_err(|e| DriverError::Io(format!("creating temp dir: {e}")))?;

    let compile_slot = |idx: usize, name: String, module: Module, temp_path: &Path| {
        let mut mod_cfg = cfg.clone();
        mod_cfg.module_name = name.clone();
        let safe_name = sanitize_filename_component(&name);
        let out_obj = temp_path.join(format!("mod_{idx}_{safe_name}.o"));
        compile_module_to_obj_path(module, preverified, &mod_cfg, &out_obj, pgo_digest.as_ref())
    };

    // Compile modules directly to `.o` paths (bounded worker pool when > 1 module).
    let n_mods = modules.len();
    let compiled_results: Vec<Result<(PathBuf, bool), DriverError>> = if n_mods == 1 {
        let (name, module) = modules.pop().unwrap();
        vec![compile_slot(0, name, module, temp_dir.path())]
    } else {
        type CompileResult = Result<(PathBuf, bool), DriverError>;
        let slots: Vec<std::sync::Mutex<Option<(String, Module)>>> = modules
            .into_iter()
            .map(|item| std::sync::Mutex::new(Some(item)))
            .collect();
        let results: Vec<std::sync::Mutex<Option<CompileResult>>> =
            (0..n_mods).map(|_| std::sync::Mutex::new(None)).collect();
        let next_idx = AtomicUsize::new(0);
        let max_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, n_mods);

        let panicked = std::thread::scope(|s| {
            let handles: Vec<_> = (0..max_workers)
                .map(|_| {
                    let slots = &slots;
                    let results = &results;
                    let next_idx = &next_idx;
                    let temp_path = temp_dir.path();
                    let compile_slot = &compile_slot;
                    s.spawn(move || loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= n_mods {
                            break;
                        }
                        let (name, module) = slots[idx].lock().unwrap().take().unwrap();
                        let res = compile_slot(idx, name, module, temp_path);
                        *results[idx].lock().unwrap() = Some(res);
                    })
                })
                .collect();

            handles.into_iter().any(|h| h.join().is_err())
        });
        if panicked {
            vec![Err(DriverError::Io(
                "worker compilation thread panicked".into(),
            ))]
        } else {
            results
                .into_iter()
                .map(|r| {
                    r.into_inner()
                        .unwrap()
                        .unwrap_or_else(|| Err(DriverError::Io("missing worker result".into())))
                })
                .collect()
        }
    };

    let mut obj_paths = Vec::with_capacity(n_mods);
    let mut stats = BuildStats::default();

    for res in compiled_results {
        let (obj_path, was_cached) = res?;
        if was_cached {
            stats.cached += 1;
        } else {
            stats.compiled += 1;
        }
        obj_paths.push(obj_path);
    }

    match cfg.output_kind {
        OutputKind::Object => unreachable!(),
        OutputKind::StaticLib => {
            // Remove existing archive so stale object members never linger.
            if output_path.exists() {
                let _ = fs::remove_file(output_path);
            }
            let archiver = find_archiver();
            let mut cmd = Command::new(&archiver);
            // Do not pass `--` after `rcs`: BSD/macOS `ar` treats `--` as the archive filename.
            cmd.arg("rcs").arg(safe_ar_path(output_path));
            for p in &obj_paths {
                cmd.arg(safe_ar_path(p));
            }
            // Include any extra native `.o` object files passed alongside Bedrock modules.
            for arg in &cfg.extra_link_args {
                if !arg.starts_with('-') && arg.to_ascii_lowercase().ends_with(".o") {
                    cmd.arg(safe_ar_path(Path::new(arg)));
                }
            }
            let out = cmd
                .output()
                .map_err(|e| DriverError::Io(format!("invoking archiver `{archiver}`: {e}")))?;
            if !out.status.success() {
                return Err(DriverError::Archiver {
                    archiver,
                    stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
                });
            }
        }
        OutputKind::Executable | OutputKind::SharedLib => {
            let linker = find_clang()
                .or_else(|| env::var("CC").ok().filter(|s| !s.is_empty()))
                .unwrap_or_else(|| "cc".to_string());
            let mut cmd = Command::new(&linker);
            let target_is_macos = cfg.target.is_macos();
            if cfg.output_kind == OutputKind::SharedLib {
                cmd.arg("-shared");
                if target_is_macos
                    && !cfg
                        .extra_link_args
                        .iter()
                        .any(|a| a.contains("-install_name"))
                {
                    if let Some(fname) = output_path.file_name().and_then(|s| s.to_str()) {
                        // Use `-Xlinker` instead of `-Wl,` so commas in filenames cannot inject
                        // extra linker flags.
                        cmd.args(["-Xlinker", "-install_name", "-Xlinker"])
                            .arg(format!("@rpath/{fname}"));
                    }
                }
            }
            if let Some(ref triple) = cfg.target.triple {
                cmd.arg(format!("--target={triple}"));
            }
            let target_is_elf =
                !target_is_macos && !cfg.target.is_windows() && !cfg.target.is_wasm();

            let mut using_lld = false;
            let mut using_mold = false;
            if let Some(ld_flag) = validate_linker_flag(&cfg.linker)? {
                using_lld = ld_flag == "-fuse-ld=lld";
                using_mold = ld_flag == "-fuse-ld=mold";
                cmd.arg(ld_flag);
            } else if target_is_elf {
                if cfg.lto != LtoMode::None {
                    // On Linux, GNU ld requires LLVMgold.so for LTO; auto-select lld when present.
                    if has_lld_on_path() {
                        cmd.arg("-fuse-ld=lld");
                        using_lld = true;
                    }
                } else if has_mold_on_path() {
                    // Auto-prefer mold -> lld on ELF for fast dev & release links.
                    cmd.arg("-fuse-ld=mold");
                    using_mold = true;
                } else if has_lld_on_path() {
                    cmd.arg("-fuse-ld=lld");
                    using_lld = true;
                }
            }
            match cfg.lto {
                LtoMode::None => {}
                LtoMode::Thin => {
                    cmd.arg("-flto=thin");
                }
                LtoMode::Full => {
                    cmd.arg("-flto=full");
                }
            }
            if cfg.lto != LtoMode::None {
                cmd.arg(cfg.effective_opt_level().clang_flag());
                if let Some(ref cpu) = cfg.target.cpu {
                    if cfg.target.is_x86() {
                        cmd.arg(format!("-march={cpu}"));
                    } else {
                        cmd.arg(format!("-mcpu={cpu}"));
                    }
                }
            }
            if cfg.lto == LtoMode::Thin {
                if let Some(ref cache_dir) = cfg.cache_dir {
                    let thinlto_dir = cache_dir.join("thinlto");
                    if fs::create_dir_all(&thinlto_dir).is_ok() {
                        if target_is_macos {
                            // Use `-Xlinker` so commas in `cache_dir` cannot inject linker flags.
                            cmd.args(["-Xlinker", "-cache_path_lto", "-Xlinker"])
                                .arg(thinlto_dir.as_os_str());
                        } else if target_is_elf && using_lld {
                            let mut arg = OsString::from("--thinlto-cache-dir=");
                            arg.push(thinlto_dir.as_os_str());
                            cmd.arg("-Xlinker").arg(arg);
                        }
                    }
                }
            }
            match &cfg.pgo {
                PgoMode::Generate(None) => {
                    cmd.arg("-fprofile-generate");
                }
                PgoMode::Generate(Some(dir)) => {
                    let mut arg = OsString::from("-fprofile-generate=");
                    arg.push(dir.as_os_str());
                    cmd.arg(arg);
                }
                PgoMode::None | PgoMode::Use(_) => {}
            }
            if cfg.output_kind == OutputKind::Executable && cfg.effective_opt_level().is_optimized()
            {
                if target_is_macos {
                    cmd.arg("-Wl,-dead_strip");
                } else if target_is_elf {
                    cmd.arg("-Wl,--gc-sections");
                }
            }
            if cfg.effective_opt_level().is_optimized()
                && target_is_elf
                && (using_lld || using_mold)
            {
                cmd.arg("-Wl,--icf=safe");
            }
            if cfg.strip && !cfg.debug_info {
                if target_is_macos {
                    cmd.arg("-Wl,-S");
                } else if target_is_elf {
                    cmd.arg("-Wl,-s");
                }
            }
            for p in &obj_paths {
                cmd.arg(p);
            }
            let needs_libm = match cfg.target.triple.as_deref() {
                Some(t) => target_is_elf && !t.contains("-none"),
                None => cfg!(unix) && !cfg!(target_os = "macos"),
            };
            if needs_libm {
                // Only record `DT_NEEDED: libm` when math symbols are actually referenced,
                // avoiding an unnecessary shared-library load on CLI/TUI startup.
                cmd.args(["-Wl,--as-needed", "-lm", "-Wl,--no-as-needed"]);
            }
            for arg in &cfg.extra_link_args {
                cmd.arg(arg);
            }
            cmd.arg("-o").arg(output_path);

            let link_out = cmd
                .output()
                .map_err(|e| DriverError::Io(format!("invoking linker `{linker}`: {e}")))?;

            if !link_out.status.success() {
                return Err(DriverError::Linker {
                    linker,
                    stderr: String::from_utf8_lossy(&link_out.stderr).into_owned(),
                });
            }

            // On macOS, Mach-O `ld` does not copy DWARF sections into linked binaries; it
            // records `N_OSO` debug-map pointers to the input `.o` files. Run `dsymutil`
            // before `temp_dir` is dropped so debuggers and `dwarfdump` get a `.dSYM` bundle.
            if cfg.debug_info && target_is_macos && cfg!(target_os = "macos") {
                if let Ok(dsym_out) = Command::new("dsymutil")
                    .arg(safe_ar_path(output_path))
                    .output()
                {
                    if !dsym_out.status.success() {
                        return Err(DriverError::Linker {
                            linker: "dsymutil".to_string(),
                            stderr: String::from_utf8_lossy(&dsym_out.stderr).into_owned(),
                        });
                    }
                }
            }
        }
    }

    Ok(stats)
}

/// Compiles one or more Bedrock `Module`s into `.o` files and packages/links them according to `cfg`.
pub fn compile_modules_and_link(
    modules: &[(&str, &Module)],
    output_path: &Path,
    cfg: &BuildConfig,
) -> Result<(), DriverError> {
    compile_modules_with_stats(modules, output_path, cfg)?;
    Ok(())
}

/// Compiles a single Bedrock `Module` into an executable or library at `output_path`.
pub fn compile_and_link(
    module: &Module,
    output_path: &Path,
    cfg: &BuildConfig,
) -> Result<(), DriverError> {
    compile_modules_and_link(&[(cfg.module_name.as_str(), module)], output_path, cfg)
}

fn compile_and_run_temp<T>(
    cfg: &BuildConfig,
    args: &[String],
    compile: impl FnOnce(&Path, &BuildConfig) -> Result<(), DriverError>,
    run: impl FnOnce(&mut Command) -> std::io::Result<T>,
) -> Result<T, DriverError> {
    let temp_dir =
        TempDir::new("run").map_err(|e| DriverError::Io(format!("creating temp dir: {e}")))?;
    let exe_path = temp_dir.path().join("bedrock_run_bin");
    let mut exe_cfg = cfg.clone();
    exe_cfg.output_kind = OutputKind::Executable;
    compile(&exe_path, &exe_cfg)?;

    let mut cmd = Command::new(&exe_path);
    cmd.args(args);
    run(&mut cmd).map_err(|e| DriverError::Io(format!("failed to execute compiled binary: {e}")))
}

/// Compiles `module` into a temporary standalone executable, runs it with `args`, and captures output.
pub fn compile_and_run_captured(
    module: &Module,
    cfg: &BuildConfig,
    args: &[String],
) -> Result<Output, DriverError> {
    compile_and_run_temp(
        cfg,
        args,
        |exe, c| compile_and_link(module, exe, c),
        Command::output,
    )
}

/// Compiles `module` into a temporary standalone executable and runs it inheriting stdio.
pub fn compile_and_run_inherit(
    module: &Module,
    cfg: &BuildConfig,
    args: &[String],
) -> Result<std::process::ExitStatus, DriverError> {
    compile_and_run_temp(
        cfg,
        args,
        |exe, c| compile_and_link(module, exe, c),
        Command::status,
    )
}

/// Compiles multiple Bedrock `Module`s into a temporary executable, runs it with `args`, and captures output.
pub fn compile_modules_and_run_captured(
    modules: &[(&str, &Module)],
    cfg: &BuildConfig,
    args: &[String],
) -> Result<Output, DriverError> {
    compile_and_run_temp(
        cfg,
        args,
        |exe, c| compile_modules_and_link(modules, exe, c),
        Command::output,
    )
}

/// Compiles multiple Bedrock `Module`s into a temporary executable and runs it inheriting stdio.
pub fn compile_modules_and_run_inherit(
    modules: &[(&str, &Module)],
    cfg: &BuildConfig,
    args: &[String],
) -> Result<std::process::ExitStatus, DriverError> {
    compile_and_run_temp(
        cfg,
        args,
        |exe, c| compile_modules_and_link(modules, exe, c),
        Command::status,
    )
}

/// Compiles multiple pre-verified owned Bedrock `Module`s into a temporary executable and runs it
/// inheriting stdio without duplicate verification or `Module::clone`.
pub fn compile_modules_and_run_inherit_preverified(
    modules: Vec<(String, Module)>,
    cfg: &BuildConfig,
    args: &[String],
) -> Result<std::process::ExitStatus, DriverError> {
    compile_and_run_temp(
        cfg,
        args,
        |exe, c| compile_modules_with_stats_preverified(modules, exe, c).map(|_| ()),
        Command::status,
    )
}

/// Merges one or more raw PGO `.profraw` profile files into an indexed `.profdata` file
/// using `llvm-profdata merge`, ready to pass to `PgoMode::Use`.
pub fn merge_pgo_profiles<P: AsRef<Path>>(inputs: &[P], output: &Path) -> Result<(), DriverError> {
    if inputs.is_empty() {
        return Err(DriverError::Config(
            "at least one `.profraw` input file is required for PGO profile merging".into(),
        ));
    }
    let profdata = find_llvm_profdata().ok_or_else(|| {
        DriverError::Backend(BackendError::ToolMissing(
            "merging PGO profiles requires `llvm-profdata` on PATH (or set BEDROCK_LLVM_PROFDATA)"
                .into(),
        ))
    })?;
    let mut out_arg = OsString::from("-output=");
    out_arg.push(output.as_os_str());
    let mut cmd = Command::new(&profdata);
    cmd.arg("merge").arg(out_arg);
    for p in inputs {
        cmd.arg(safe_ar_path(p.as_ref()));
    }
    let out = cmd
        .output()
        .map_err(|e| DriverError::Io(format!("invoking `{profdata}`: {e}")))?;
    if !out.status.success() {
        return Err(DriverError::Backend(BackendError::Emit(format!(
            "`{profdata} merge` failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ))));
    }
    Ok(())
}

// --- Pure-Rust SHA-256 for zero-dependency incremental `.o` cache keying ---

fn precompute_pgo_digest(pgo: &PgoMode) -> Option<[u8; 32]> {
    let PgoMode::Use(path) = pgo else {
        return None;
    };
    let bytes = fs::read(path).ok()?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Some(h.finalize())
}

fn host_native_cpu_fingerprint() -> &'static [u8] {
    CACHED_NATIVE_CPU_ID
        .get_or_init(|| {
            let mut out = Vec::new();
            out.extend_from_slice(std::env::consts::ARCH.as_bytes());
            if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
                if let Some(flags_line) = cpuinfo
                    .lines()
                    .find(|l| l.starts_with("flags") || l.starts_with("Features"))
                {
                    out.extend_from_slice(flags_line.as_bytes());
                }
            } else if cfg!(target_os = "macos") {
                if let Ok(cmd_out) = Command::new("sysctl")
                    .args(["-n", "machdep.cpu.brand_string"])
                    .output()
                {
                    if cmd_out.status.success() {
                        out.extend_from_slice(&cmd_out.stdout);
                    }
                }
            }
            out
        })
        .as_slice()
}

fn compute_cache_key(
    ll_text: &str,
    opts: &CompileOptions,
    pgo_digest: Option<&[u8; 32]>,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"bedrock-obj-cache-v4\0");
    hasher.update(env!("CARGO_PKG_VERSION").as_bytes());
    hasher.update(b"\0");
    hasher.update(opts.opt_level.cache_tag());
    hasher.update(if opts.debug_info { b"g1\0" } else { b"g0\0" });
    hasher.update(if opts.dso_local { b"dso1\0" } else { b"dso0\0" });
    hasher.update(match opts.lto {
        LtoMode::None => b"ltonone\0",
        LtoMode::Thin => b"ltothin\0",
        LtoMode::Full => b"ltofull\0",
    });
    match &opts.pgo {
        PgoMode::None => hasher.update(b"pgonone\0"),
        PgoMode::Generate(dir) => {
            hasher.update(b"pgogen:");
            if let Some(d) = dir {
                hasher.update(d.to_string_lossy().as_bytes());
            }
            hasher.update(b"\0");
        }
        PgoMode::Use(path) => {
            hasher.update(b"pgouse:");
            hasher.update(path.to_string_lossy().as_bytes());
            hasher.update(b":");
            if let Some(digest) = pgo_digest {
                hasher.update(digest);
            } else if let Ok(bytes) = fs::read(path) {
                hasher.update(&bytes);
            }
            hasher.update(b"\0");
        }
    }
    match opts.target.triple.as_deref() {
        Some(t) => hasher.update(t.as_bytes()),
        None => {
            hasher.update(b"host:");
            hasher.update(std::env::consts::ARCH.as_bytes());
            hasher.update(b"-");
            hasher.update(std::env::consts::OS.as_bytes());
        }
    }
    hasher.update(b"\0");
    if let Some(ref c) = opts.target.cpu {
        hasher.update(c.as_bytes());
        if c == "native" {
            // Mix host CPU identity so shared cache directories never mix `--cpu=native` objects across machines.
            hasher.update(b":");
            hasher.update(host_native_cpu_fingerprint());
        }
    }
    hasher.update(b"\0");
    for f in &opts.target.features {
        if f.starts_with('+') || f.starts_with('-') {
            hasher.update(f.as_bytes());
        } else {
            hasher.update(b"+");
            hasher.update(f.as_bytes());
        }
        hasher.update(b",");
    }
    hasher.update(b"\0");
    if let Some(clang) = find_clang() {
        hasher.update(clang.as_bytes());
    }
    hasher.update(b"\0");
    if let Some(ver) = bedrock_backend::clang_version_string() {
        hasher.update(ver.as_bytes());
    }
    hasher.update(b"\0");
    hasher.update(ll_text.as_bytes());
    let digest = hasher.finalize();
    // 16 hex bytes (128 bits) is collision-resistant while keeping cache filenames compact.
    let mut hex = String::with_capacity(32);
    for b in &digest[..16] {
        use std::fmt::Write;
        write!(&mut hex, "{b:02x}").unwrap();
    }
    hex
}

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (&k, &wi) in Self::K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (dst, add) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *dst = dst.wrapping_add(add);
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = 64 - self.buf_len;
            self.update(&vec![0u8; pad]);
        }
        let zeros = 56 - self.buf_len;
        if zeros > 0 {
            self.update(&vec![0u8; zeros]);
        }
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

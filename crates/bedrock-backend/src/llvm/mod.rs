mod dwarf;
mod func;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::env;
use std::ffi::OsString;
use std::fmt::{self, Write};
use std::fs;
use std::io::Write as IoWrite;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};

use bedrock_ir::{
    AtomicRmwOp, BlockId, BranchHint, CfgInfo, DataDecl, DataInit, DataLinkage, DataRelocTarget,
    FastMathFlags, FloatBinOp, FloatUnaryOp, FnAttrs, Function, InlineHint, Inst, IntBinOp,
    MemOrder, MemoryEffect, Module, OverflowOp, ParamAttr, SourceLoc, TbaaTypeId, Term, Type,
    UnrollHint, ValueId,
};

use crate::{
    sanitize_filename_component, validate_c_symbol, validate_target_spec, Backend, BackendError,
    CompileOptions, CompiledObject, LtoMode, PgoMode, TempDir,
};

use self::dwarf::{escape_md_str, DwarfBuilder};
use self::func::{emit_llvm_function, ll_callee_info};

/// Release AOT backend that emits modern opaque-pointer LLVM IR (`.ll`) with
/// `!alias.scope`/`!noalias`, `musttail`, multi-value returns, floats, and SIMD ops,
/// then compiles via `clang`.
#[derive(Default, Debug)]
pub struct LlvmBackend;

impl LlvmBackend {
    pub fn new() -> Self {
        Self
    }

    /// Compiles pre-emitted LLVM IR text (`.ll`) directly to a native object (or LTO bitcode)
    /// at `obj_path` without reading the resulting object file back into memory.
    pub fn compile_ll_text_to_path(
        &self,
        ll_text: &str,
        opts: &CompileOptions,
        obj_path: &Path,
    ) -> Result<(), BackendError> {
        validate_target_spec(&opts.target)?;
        let clang = find_clang().ok_or_else(|| {
            BackendError::ToolMissing(
                "LLVM backend requires `clang` on PATH (or set BEDROCK_CLANG).".into(),
            )
        })?;

        let opt_flag = opts.opt_level.clang_flag();

        let mut cmd = Command::new(&clang);
        cmd.args([opt_flag, "-fPIC", "-Wno-override-module", "-c", "-x", "ir"]);
        let target_is_elf = match opts.target.triple.as_deref() {
            Some(t) => {
                !t.contains("darwin")
                    && !t.contains("macos")
                    && !t.contains("windows")
                    && !t.contains("msvc")
                    && !t.contains("wasm")
            }
            None => cfg!(target_os = "linux") || cfg!(target_os = "freebsd"),
        };
        if opts.opt_level.is_optimized() && target_is_elf {
            cmd.args(["-ffunction-sections", "-fdata-sections"]);
        }
        if let Some(ref triple) = opts.target.triple {
            cmd.arg(format!("--target={triple}"));
        }
        if let Some(ref cpu) = opts.target.cpu {
            if opts.target.is_x86() {
                cmd.arg(format!("-march={cpu}"));
            } else {
                cmd.arg(format!("-mcpu={cpu}"));
            }
        }
        for feat in &opts.target.features {
            let tf = if feat.starts_with('+') || feat.starts_with('-') {
                feat.clone()
            } else {
                format!("+{feat}")
            };
            cmd.args(["-Xclang", "-target-feature", "-Xclang", &tf]);
        }
        if opts.debug_info {
            cmd.arg("-g");
        }
        match opts.lto {
            LtoMode::None => {}
            LtoMode::Thin => {
                cmd.arg("-flto=thin");
            }
            LtoMode::Full => {
                cmd.arg("-flto=full");
            }
        }
        match &opts.pgo {
            PgoMode::None => {}
            PgoMode::Generate(None) => {
                cmd.arg("-fprofile-generate");
            }
            PgoMode::Generate(Some(dir)) => {
                let mut arg = OsString::from("-fprofile-generate=");
                arg.push(dir.as_os_str());
                cmd.arg(arg);
            }
            PgoMode::Use(path) => {
                if path.as_os_str().is_empty() {
                    return Err(BackendError::Config(
                        "PGO profile path for `PgoMode::Use` must not be empty".into(),
                    ));
                }
                let mut arg = OsString::from("-fprofile-use=");
                arg.push(path.as_os_str());
                cmd.arg(arg);
                cmd.args([
                    "-Wno-profile-instr-unprofiled",
                    "-Wno-profile-instr-out-of-date",
                ]);
            }
        }
        cmd.arg("-")
            .arg("-o")
            .arg(obj_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| BackendError::Emit(format!("failed to invoke `{clang}`: {e}")))?;

        if let Some(mut stdin) = child.stdin.take() {
            // Ignore BrokenPipe here so clang's stderr diagnostic is surfaced cleanly below.
            if let Err(e) = stdin.write_all(ll_text.as_bytes()) {
                if e.kind() != std::io::ErrorKind::BrokenPipe {
                    let _ = child.wait();
                    return Err(BackendError::Emit(format!(
                        "failed writing LLVM IR to `{clang}` stdin: {e}"
                    )));
                }
            }
        }

        let output = child
            .wait_with_output()
            .map_err(|e| BackendError::Emit(format!("failed waiting on `{clang}`: {e}")))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(BackendError::Emit(format!(
                "`{clang}` failed compiling LLVM IR:\n{stderr}"
            )));
        }

        Ok(())
    }

    /// Compiles pre-emitted LLVM IR text (`.ll`) directly to a native object (or ThinLTO bitcode)
    /// without re-emitting `.ll` from `Module`.
    pub fn compile_ll_text(
        &self,
        ll_text: &str,
        opts: &CompileOptions,
    ) -> Result<CompiledObject, BackendError> {
        let temp_dir = TempDir::new("llvm-obj").map_err(|e| BackendError::Emit(e.to_string()))?;
        let safe_name = sanitize_filename_component(&opts.module_name);
        let obj_path = temp_dir.path().join(format!("{safe_name}.o"));
        self.compile_ll_text_to_path(ll_text, opts, &obj_path)?;
        let bytes = fs::read(&obj_path).map_err(|e| BackendError::Emit(e.to_string()))?;
        Ok(CompiledObject { bytes })
    }
}

impl Backend for LlvmBackend {
    fn name(&self) -> &'static str {
        "llvm"
    }

    fn compile(
        &self,
        module: &Module,
        opts: &CompileOptions,
    ) -> Result<CompiledObject, BackendError> {
        validate_target_spec(&opts.target)?;
        let ll_text = emit_llvm_ir_with_options(module, opts)?;
        self.compile_ll_text(&ll_text, opts)
    }
}

static CACHED_CLANG: OnceLock<Option<String>> = OnceLock::new();
static CACHED_CLANG_VERSIONS: OnceLock<Mutex<HashMap<String, Option<String>>>> = OnceLock::new();
static CACHED_LLVM_PROFDATA: OnceLock<Option<String>> = OnceLock::new();

pub fn find_clang() -> Option<String> {
    if let Ok(explicit) = env::var("BEDROCK_CLANG") {
        if !explicit.is_empty() {
            return Some(explicit);
        }
    }
    CACHED_CLANG
        .get_or_init(|| {
            for candidate in ["clang", "clang-20", "clang-19", "clang-18", "clang-17"] {
                if Command::new(candidate)
                    .arg("--version")
                    .output()
                    .map(|o| o.status.success())
                    .unwrap_or(false)
                {
                    return Some(candidate.to_string());
                }
            }
            None
        })
        .clone()
}

/// Locates `llvm-profdata` for merging PGO `.profraw` profiles into `.profdata`.
pub fn find_llvm_profdata() -> Option<String> {
    if let Ok(explicit) = env::var("BEDROCK_LLVM_PROFDATA") {
        if !explicit.is_empty() {
            return Some(explicit);
        }
    }
    CACHED_LLVM_PROFDATA
        .get_or_init(|| {
            // Prefer `llvm-profdata` from clang's own InstalledDir so its profile
            // format version always matches the active clang toolchain.
            if let Some(clang) = find_clang() {
                if let Ok(out) = Command::new(&clang).arg("--version").output() {
                    if out.status.success() {
                        let text = String::from_utf8_lossy(&out.stdout);
                        for line in text.lines() {
                            if let Some(dir) = line.strip_prefix("InstalledDir:") {
                                let p = Path::new(dir.trim()).join("llvm-profdata");
                                if p.is_file() {
                                    return Some(p.to_string_lossy().into_owned());
                                }
                            }
                        }
                    }
                }
            }
            for candidate in [
                "llvm-profdata",
                "llvm-profdata-20",
                "llvm-profdata-19",
                "llvm-profdata-18",
                "llvm-profdata-17",
            ] {
                if Command::new(candidate)
                    .arg("--version")
                    .output()
                    .map(|o| o.status.success())
                    .unwrap_or(false)
                {
                    return Some(candidate.to_string());
                }
            }
            if cfg!(target_os = "macos") {
                if let Ok(out) = Command::new("xcrun")
                    .args(["--find", "llvm-profdata"])
                    .output()
                {
                    if out.status.success() {
                        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                        if !s.is_empty() {
                            return Some(s);
                        }
                    }
                }
            }
            None
        })
        .clone()
}

static CACHED_HOST_BF16_CAPS: OnceLock<(bool, bool)> = OnceLock::new();

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Bf16DotMode {
    Portable,
    X86Avx512Bf16 { has_vl: bool },
    AArch64Bf16,
}

fn host_x86_bf16_caps() -> (bool, bool) {
    *CACHED_HOST_BF16_CAPS.get_or_init(|| {
        #[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "x86")))]
        {
            if let Ok(info) = fs::read_to_string("/proc/cpuinfo") {
                if let Some(line) = info.lines().find(|l| l.starts_with("flags")) {
                    let mut has_bf16 = false;
                    let mut has_vl = false;
                    for tok in line.split_whitespace() {
                        if tok == "avx512_bf16" {
                            has_bf16 = true;
                        } else if tok == "avx512vl" {
                            has_vl = true;
                        }
                    }
                    return (has_bf16, has_vl);
                }
            }
        }
        (false, false)
    })
}

fn resolve_bf16_dot_mode(target: &crate::TargetSpec) -> Bf16DotMode {
    if target.is_x86() {
        let mut explicit_bf16: Option<bool> = None;
        let mut explicit_vl: Option<bool> = None;
        for feat in &target.features {
            match feat.as_str() {
                "avx512bf16" | "+avx512bf16" => explicit_bf16 = Some(true),
                "-avx512bf16" => explicit_bf16 = Some(false),
                "avx512vl" | "+avx512vl" => explicit_vl = Some(true),
                "-avx512vl" => explicit_vl = Some(false),
                _ => {}
            }
        }
        if explicit_bf16 == Some(false) {
            return Bf16DotMode::Portable;
        }
        let is_native = target.cpu.as_deref() == Some("native")
            && target
                .triple
                .as_deref()
                .is_none_or(|t| t.starts_with("x86_64") || t.starts_with("amd64"));
        let (host_bf16, host_vl) = if is_native {
            host_x86_bf16_caps()
        } else {
            (false, false)
        };
        if explicit_bf16 == Some(true) || host_bf16 {
            let has_vl = explicit_vl.unwrap_or(host_vl);
            return Bf16DotMode::X86Avx512Bf16 { has_vl };
        }
        Bf16DotMode::Portable
    } else {
        let is_aarch64 = match target.triple.as_deref() {
            Some(t) => t.starts_with("aarch64") || t.starts_with("arm64"),
            None => cfg!(target_arch = "aarch64"),
        };
        if !is_aarch64 {
            return Bf16DotMode::Portable;
        }
        let mut explicit_bf16: Option<bool> = None;
        for feat in &target.features {
            match feat.as_str() {
                "bf16" | "+bf16" => explicit_bf16 = Some(true),
                "-bf16" => explicit_bf16 = Some(false),
                _ => {}
            }
        }
        if explicit_bf16 == Some(true) {
            Bf16DotMode::AArch64Bf16
        } else {
            Bf16DotMode::Portable
        }
    }
}

/// Returns the first line of `<clang> --version` for cache keying and LLVM version detection.
pub fn clang_version_string() -> Option<String> {
    let clang = find_clang()?;
    let cache = CACHED_CLANG_VERSIONS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(cached) = guard.get(&clang) {
            return cached.clone();
        }
    }
    let probed = query_clang_version(&clang);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(clang, probed.clone());
    }
    probed
}

fn query_clang_version(clang: &str) -> Option<String> {
    let out = Command::new(clang).arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines().next().map(|l| l.trim().to_string())
}

fn parse_clang_major_version(line: &str) -> Option<u32> {
    let after = line.split("version ").nth(1)?;
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u32>().ok()
}

/// Parses the major LLVM/clang version from `clang_version_string()`, if detectable.
pub fn clang_major_version() -> Option<u32> {
    let line = clang_version_string()?;
    parse_clang_major_version(&line)
}

fn use_dbg_record_syntax() -> bool {
    let Some(line) = clang_version_string() else {
        return true;
    };
    let Some(major) = parse_clang_major_version(&line) else {
        return true;
    };
    if line.contains("Apple clang") {
        major >= 17
    } else {
        major >= 19
    }
}

/// Validates emitted LLVM IR (`.ll`) text by compiling it through `clang` at both `-O0` and `-O3`.
///
/// `clang -x ir -c` runs LLVM's full IR parser, Verifier pass, optimization pipeline, and codegen,
/// catching malformed `.ll` syntax, invalid types/attributes, or broken CFG/PHI invariants early.
pub fn verify_llvm_ir(ll_text: &str) -> Result<(), BackendError> {
    let clang = find_clang().ok_or_else(|| {
        BackendError::ToolMissing(
            "LLVM IR verification requires `clang` on PATH (or set BEDROCK_CLANG).".into(),
        )
    })?;

    let temp_dir = TempDir::new("llvm-verify").map_err(|e| BackendError::Emit(e.to_string()))?;
    let ll_path = temp_dir.path().join("verify.ll");
    fs::write(&ll_path, ll_text).map_err(|e| BackendError::Emit(e.to_string()))?;

    for (opt_flag, obj_name) in [("-O0", "verify_o0.o"), ("-O3", "verify_o3.o")] {
        let obj_path = temp_dir.path().join(obj_name);
        let output = Command::new(&clang)
            .args([opt_flag, "-fPIC", "-c", "-x", "ir"])
            .arg(&ll_path)
            .arg("-o")
            .arg(&obj_path)
            .output()
            .map_err(|e| BackendError::Emit(format!("failed to invoke `{clang}`: {e}")))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(BackendError::Emit(format!(
                "LLVM IR verification failed at {opt_flag} (`{clang}`):\n{stderr}"
            )));
        }
    }

    Ok(())
}

fn validate_ll_ident(sym: &str) -> Result<(), BackendError> {
    let bytes = sym.as_bytes();
    let valid = !bytes.is_empty()
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes[1..]
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.');
    if !valid {
        return Err(BackendError::Config(format!(
            "invalid LLVM identifier `{sym}`"
        )));
    }
    Ok(())
}

pub(super) fn format_trap_line(message: &str, loc: Option<&SourceLoc>) -> String {
    let m = if message.is_empty() { "trap" } else { message };
    if let Some(l) = loc {
        if !l.file.is_empty() && l.line > 0 {
            return format!("[bedrock trap] {}:{}:{}: {m}\n", l.file, l.line, l.col);
        }
    }
    format!("[bedrock trap] {m}\n")
}

pub(super) fn write_ll_cbytes(bytes: &[u8], out: &mut String) {
    for &b in bytes {
        if (0x20..=0x7e).contains(&b) && b != b'"' && b != b'\\' {
            out.push(b as char);
        } else {
            write!(out, "\\{b:02X}").unwrap();
        }
    }
}

/// Lowers a verified Low-IR `Module` into canonical modern LLVM IR (`.ll`) text using default options.
pub fn emit_llvm_ir(module: &Module) -> Result<String, BackendError> {
    emit_llvm_ir_with_options(module, &CompileOptions::default())
}

/// Lowers a verified Low-IR `Module` into canonical modern LLVM IR (`.ll`) text with target triple
/// and optional DWARF debug metadata controlled by `opts`.
pub fn emit_llvm_ir_with_options(
    module: &Module,
    opts: &CompileOptions,
) -> Result<String, BackendError> {
    validate_target_spec(&opts.target)?;
    let total_insts: usize = module
        .functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .map(|b| b.insts.len() + 1)
        .sum();
    let est_cap = 1024 + total_insts * (if opts.debug_info { 96 } else { 56 });
    let mut out = String::with_capacity(est_cap);
    writeln!(out, "; Generated by bedrock LLVM backend").unwrap();
    if let Some(dl) = opts.target.datalayout() {
        writeln!(out, "target datalayout = \"{dl}\"").unwrap();
    }
    if let Some(ref triple) = opts.target.triple {
        writeln!(out, "target triple = \"{triple}\"").unwrap();
    } else {
        writeln!(out, "; Target: host default (opaque pointers)").unwrap();
    }
    writeln!(out).unwrap();

    // Scan used LLVM intrinsics, helpers, trap strings, and disjoint alias regions.
    let mut intrinsics: BTreeSet<String> = BTreeSet::new();
    let mut uses_trap = false;
    let mut uses_memcmp = false;
    let custom_trap_handler = module.trap_handler;
    let mut trap_strings: HashMap<String, (String, usize)> = HashMap::new();
    let mut trap_string_order: Vec<(String, String, bool)> = Vec::new();
    let mut intern_trap_raw = |raw: &str, nul_terminated: bool| {
        if !trap_strings.contains_key(raw) {
            let sym = format!("@.br_trap_{}", trap_string_order.len());
            trap_strings.insert(raw.to_string(), (sym.clone(), raw.len()));
            trap_string_order.push((sym, raw.to_string(), nul_terminated));
        }
    };
    let mut intern_trap = |msg: &str, loc: Option<&SourceLoc>| {
        if custom_trap_handler.is_some() {
            intern_trap_raw(msg, true);
            let file = loc.map(|l| l.file.as_str()).unwrap_or("");
            intern_trap_raw(file, true);
        } else {
            let formatted = format_trap_line(msg, loc);
            intern_trap_raw(&formatted, false);
        }
    };
    let bf16_dot_mode = resolve_bf16_dot_mode(&opts.target);
    let mut func_regions: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); module.functions.len()];

    for (fi, func) in module.functions.iter().enumerate() {
        for (bi, block) in func.blocks.iter().enumerate() {
            for (ii, inst) in block.insts.iter().enumerate() {
                match inst {
                    Inst::IntBin {
                        op: IntBinOp::Rotl,
                        dst,
                        ..
                    } => {
                        let lt = ll_type(func.value_type(*dst).unwrap())?;
                        intrinsics
                            .insert(format!("declare {lt} @llvm.fshl.{lt}({lt}, {lt}, {lt})"));
                    }
                    Inst::IntBin {
                        op: IntBinOp::Rotr,
                        dst,
                        ..
                    } => {
                        let lt = ll_type(func.value_type(*dst).unwrap())?;
                        intrinsics
                            .insert(format!("declare {lt} @llvm.fshr.{lt}({lt}, {lt}, {lt})"));
                    }
                    Inst::IntOverflow { dsts, op, .. } => {
                        let lt = ll_type(func.value_type(dsts[0]).unwrap())?;
                        let name = ll_overflow_name(*op);
                        intrinsics.insert(format!(
                            "declare {{ {lt}, i1 }} @llvm.{name}.with.overflow.{lt}({lt}, {lt})"
                        ));
                    }
                    Inst::FloatUnary {
                        dst,
                        op: FloatUnaryOp::Fabs,
                        ..
                    } => {
                        let ty = func.value_type(*dst).unwrap();
                        let lt = ll_type(ty)?;
                        let sfx = ll_float_intrinsic_suffix(ty);
                        intrinsics.insert(format!("declare {lt} @llvm.fabs.{sfx}({lt})"));
                    }
                    Inst::FloatUnary {
                        dst,
                        op: FloatUnaryOp::Fsqrt,
                        ..
                    } => {
                        let ty = func.value_type(*dst).unwrap();
                        let lt = ll_type(ty)?;
                        let sfx = ll_float_intrinsic_suffix(ty);
                        intrinsics.insert(format!("declare {lt} @llvm.sqrt.{sfx}({lt})"));
                    }
                    Inst::FloatBin {
                        dst,
                        op: FloatBinOp::Fmin,
                        ..
                    } => {
                        let ty = func.value_type(*dst).unwrap();
                        let lt = ll_type(ty)?;
                        let sfx = ll_float_intrinsic_suffix(ty);
                        intrinsics.insert(format!("declare {lt} @llvm.minnum.{sfx}({lt}, {lt})"));
                    }
                    Inst::FloatBin {
                        dst,
                        op: FloatBinOp::Fmax,
                        ..
                    } => {
                        let ty = func.value_type(*dst).unwrap();
                        let lt = ll_type(ty)?;
                        let sfx = ll_float_intrinsic_suffix(ty);
                        intrinsics.insert(format!("declare {lt} @llvm.maxnum.{sfx}({lt}, {lt})"));
                    }
                    Inst::Bswap { val, .. } => {
                        let lt = ll_type(func.value_type(*val).unwrap())?;
                        intrinsics.insert(format!("declare {lt} @llvm.bswap.{lt}({lt})"));
                    }
                    Inst::Popcnt { val, .. } => {
                        let lt = ll_type(func.value_type(*val).unwrap())?;
                        intrinsics.insert(format!("declare {lt} @llvm.ctpop.{lt}({lt})"));
                    }
                    Inst::Ctz { val, .. } => {
                        let lt = ll_type(func.value_type(*val).unwrap())?;
                        intrinsics.insert(format!("declare {lt} @llvm.cttz.{lt}({lt}, i1 immarg)"));
                    }
                    Inst::Clz { val, .. } => {
                        let lt = ll_type(func.value_type(*val).unwrap())?;
                        intrinsics.insert(format!("declare {lt} @llvm.ctlz.{lt}({lt}, i1 immarg)"));
                    }
                    Inst::Fma { a, .. } => {
                        let ty = func.value_type(*a).unwrap();
                        let lt = ll_type(ty)?;
                        let sfx = ll_float_intrinsic_suffix(ty);
                        intrinsics
                            .insert(format!("declare {lt} @llvm.fma.{sfx}({lt}, {lt}, {lt})"));
                    }
                    Inst::Bf16Dot { acc, .. } => {
                        let ty = func.value_type(*acc).unwrap();
                        match (bf16_dot_mode, ty) {
                            (Bf16DotMode::X86Avx512Bf16 { .. }, Type::V16F32) => {
                                intrinsics.insert(
                                    "declare <16 x float> @llvm.x86.avx512bf16.dpbf16ps.512(<16 x float>, <32 x bfloat>, <32 x bfloat>)"
                                        .to_string(),
                                );
                            }
                            (Bf16DotMode::X86Avx512Bf16 { has_vl: true }, Type::V8F32) => {
                                intrinsics.insert(
                                    "declare <8 x float> @llvm.x86.avx512bf16.dpbf16ps.256(<8 x float>, <16 x bfloat>, <16 x bfloat>)"
                                        .to_string(),
                                );
                            }
                            (Bf16DotMode::X86Avx512Bf16 { has_vl: true }, Type::V4F32) => {
                                intrinsics.insert(
                                    "declare <4 x float> @llvm.x86.avx512bf16.dpbf16ps.128(<4 x float>, <8 x bfloat>, <8 x bfloat>)"
                                        .to_string(),
                                );
                            }
                            (Bf16DotMode::AArch64Bf16, Type::V4F32) => {
                                intrinsics.insert(
                                    "declare <4 x float> @llvm.aarch64.neon.bfdot.v4f32.v8bf16(<4 x float>, <8 x bfloat>, <8 x bfloat>)"
                                        .to_string(),
                                );
                            }
                            _ => {
                                // Portable fallback uses pure inline `fpext` + `fmul` + `fadd`
                                // (no `@llvm.fma` libcall overhead on non-FMA generic x86-64).
                            }
                        }
                    }
                    Inst::VReduceAdd { val, .. } => {
                        let ty = func.value_type(*val).unwrap();
                        let lt = ll_type(ty)?;
                        let elt = ll_type(ty.vec_elem().unwrap())?;
                        if ty.is_float_vec() {
                            let sfx = ll_float_intrinsic_suffix(ty);
                            intrinsics.insert(format!(
                                "declare {elt} @llvm.vector.reduce.fadd.{sfx}({elt}, {lt})"
                            ));
                        } else {
                            let sfx = ll_int_vec_intrinsic_suffix(ty);
                            intrinsics.insert(format!(
                                "declare {elt} @llvm.vector.reduce.add.{sfx}({lt})"
                            ));
                        }
                    }
                    Inst::Memcpy { .. } => {
                        intrinsics.insert(
                            "declare void @llvm.memcpy.p0.p0.i64(ptr noalias writeonly, ptr noalias readonly, i64, i1 immarg)"
                                .to_string(),
                        );
                    }
                    Inst::Memmove { .. } => {
                        intrinsics.insert(
                            "declare void @llvm.memmove.p0.p0.i64(ptr writeonly, ptr readonly, i64, i1 immarg)"
                                .to_string(),
                        );
                    }
                    Inst::StackAlloc { .. } => {
                        if !func.is_tail {
                            intrinsics.insert(
                                "declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture)"
                                    .to_string(),
                            );
                            intrinsics.insert(
                                "declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture)"
                                    .to_string(),
                            );
                        }
                    }
                    Inst::Memset { .. } => {
                        intrinsics.insert(
                            "declare void @llvm.memset.p0.i64(ptr writeonly, i8, i64, i1 immarg)"
                                .to_string(),
                        );
                    }
                    Inst::Memcmp { .. } | Inst::Memeq { .. } => {
                        uses_memcmp = true;
                    }
                    Inst::Assume { .. } => {
                        intrinsics.insert("declare void @llvm.assume(i1 noundef)".to_string());
                    }
                    Inst::VScale { ty, .. } => {
                        let lt = ll_type(*ty)?;
                        intrinsics.insert(format!("declare {lt} @llvm.vscale.{lt}()"));
                    }
                    Inst::TrapIf { message, loc, .. } => {
                        uses_trap = true;
                        let eff_loc = loc
                            .as_ref()
                            .or_else(|| func.inst_loc(BlockId(bi as u32), ii))
                            .or(func.source_loc.as_ref());
                        intern_trap(message, eff_loc);
                    }
                    Inst::Load { attrs, .. } | Inst::Store { attrs, .. } => {
                        if let Some(r) = attrs.alias_region {
                            func_regions[fi].insert(r);
                        }
                    }
                    Inst::SoaAlloc { .. }
                    | Inst::SoaFree { .. }
                    | Inst::SoaLoad { .. }
                    | Inst::SoaStore { .. }
                    | Inst::StreamSlice { .. }
                    | Inst::StreamSoa { .. }
                    | Inst::StreamRange { .. }
                    | Inst::StreamMap { .. }
                    | Inst::StreamFilter { .. }
                    | Inst::StreamReduce { .. }
                    | Inst::StreamCountEq { .. }
                    | Inst::StreamFindEq { .. }
                    | Inst::StreamFindAny { .. }
                    | Inst::RegionEnter { .. }
                    | Inst::RegionAlloc { .. }
                    | Inst::RegionExit { .. } => {
                        return Err(BackendError::Codegen {
                            func: func.name.clone(),
                            message: "unlowered high-level `soa`/`stream`/`region` instruction reached LLVM backend".into(),
                        });
                    }
                    _ => {}
                }
            }
            if let Term::Trap { message, loc } = &block.term {
                uses_trap = true;
                let eff_loc = loc
                    .as_ref()
                    .or(block.term_loc.as_ref())
                    .or(func.source_loc.as_ref());
                intern_trap(message, eff_loc);
            }
        }
    }

    // Validate identifiers up front to prevent LLVM IR injection.
    let mut used_syms: HashSet<String> = HashSet::new();
    for d in &module.data {
        validate_ll_ident(&d.name)?;
        validate_c_symbol(&d.symbol)?;
        used_syms.insert(d.symbol.clone());
    }
    for ext in &module.externs {
        validate_c_symbol(&ext.symbol)?;
        used_syms.insert(ext.symbol.clone());
    }
    for func in &module.functions {
        validate_ll_ident(&func.name)?;
        let fn_sym = func.linker_symbol();
        validate_c_symbol(&fn_sym)?;
        used_syms.insert(fn_sym);
        for block in &func.blocks {
            validate_ll_ident(&block.name)?;
        }
    }

    let pick_helper_sym = |base: &str, used: &mut HashSet<String>| -> String {
        if used.insert(base.to_string()) {
            return base.to_string();
        }
        let mut n = 0usize;
        loop {
            let cand = format!("{base}_{n}");
            if used.insert(cand.clone()) {
                return cand;
            }
            n += 1;
        }
    };
    let trap_helper_sym = if uses_trap {
        pick_helper_sym("__bedrock_trap", &mut used_syms)
    } else {
        String::new()
    };

    // Emit static `.rodata` / `.data` / `.bss` globals and extern data declarations.
    for d in &module.data {
        emit_ll_data_decl(module, d, opts.dso_local, &mut out);
    }
    if !module.data.is_empty() {
        writeln!(out).unwrap();
    }

    // Emit private formatted/raw trap diagnostic strings.
    for (sym, text, nul_term) in &trap_string_order {
        let len = text.len() + usize::from(*nul_term);
        write!(
            out,
            "{sym} = private unnamed_addr constant [{len} x i8] c\""
        )
        .unwrap();
        write_ll_cbytes(text.as_bytes(), &mut out);
        if *nul_term {
            out.push_str("\\00");
        }
        writeln!(out, "\", align 1").unwrap();
    }
    if !trap_string_order.is_empty() {
        writeln!(out).unwrap();
    }

    // Build per-function LLVM metadata IDs for disjoint alias regions, TBAA, load `!range`,
    // and `!llvm.loop` / `!llvm.access.group` hints.
    let mut func_scope_list_md: Vec<HashMap<u32, usize>> =
        Vec::with_capacity(module.functions.len());
    let mut func_noalias_list_md: Vec<HashMap<u32, usize>> =
        Vec::with_capacity(module.functions.len());
    let mut md_lines: Vec<String> = Vec::new();
    md_lines.push("!0 = !{}".to_string());
    let mut next_md = 1usize;
    let uses_likely_hint = module.functions.iter().any(|f| {
        f.blocks
            .iter()
            .any(|b| b.branch_hint == Some(BranchHint::Likely))
    });
    let uses_unlikely_hint = module.functions.iter().any(|f| {
        f.blocks
            .iter()
            .any(|b| b.branch_hint == Some(BranchHint::Unlikely))
    });
    let trap_prof_md = if uses_trap || uses_unlikely_hint {
        let id = next_md;
        next_md += 1;
        md_lines.push(format!("!{id} = !{{!\"branch_weights\", i32 1, i32 2000}}"));
        Some(id)
    } else {
        None
    };
    let likely_prof_md = if uses_likely_hint {
        let id = next_md;
        next_md += 1;
        md_lines.push(format!("!{id} = !{{!\"branch_weights\", i32 2000, i32 1}}"));
        Some(id)
    } else {
        None
    };

    // Module-level TBAA hierarchy and per-type access tags.
    let mut tbaa_access_md: HashMap<TbaaTypeId, usize> = HashMap::new();
    let mut tbaa_const_access_md: HashMap<TbaaTypeId, usize> = HashMap::new();
    if !module.tbaa_types.is_empty() {
        let root_id = next_md;
        next_md += 1;
        md_lines.push(format!("!{root_id} = !{{!\"bedrock TBAA\"}}"));
        let type_ids: Vec<usize> = (0..module.tbaa_types.len())
            .map(|_| {
                let id = next_md;
                next_md += 1;
                id
            })
            .collect();
        for (ti, tb) in module.tbaa_types.iter().enumerate() {
            let tid = type_ids[ti];
            let parent_md = tb
                .parent
                .and_then(|p| type_ids.get(p.0 as usize).copied())
                .unwrap_or(root_id);
            let esc = escape_md_str(&tb.name);
            md_lines.push(format!("!{tid} = !{{!\"{esc}\", !{parent_md}, i64 0}}"));
        }
        for (ti, &tid) in type_ids.iter().enumerate() {
            let acc_id = next_md;
            next_md += 1;
            md_lines.push(format!("!{acc_id} = !{{!{tid}, !{tid}, i64 0}}"));
            tbaa_access_md.insert(TbaaTypeId(ti as u32), acc_id);

            let cacc_id = next_md;
            next_md += 1;
            md_lines.push(format!("!{cacc_id} = !{{!{tid}, !{tid}, i64 0, i64 1}}"));
            tbaa_const_access_md.insert(TbaaTypeId(ti as u32), cacc_id);
        }
    }

    // Intern `!range` metadata nodes for loads carrying explicit integer ranges.
    let mut range_md: HashMap<(Type, i128, i128), usize> = HashMap::new();
    for func in &module.functions {
        for block in &func.blocks {
            for inst in &block.insts {
                if let Inst::Load { ty, attrs, .. } = inst {
                    if let Some((lo, hi)) = attrs.range {
                        let key = (*ty, lo, hi);
                        if let std::collections::hash_map::Entry::Vacant(e) = range_md.entry(key) {
                            let lt = ll_type(*ty)?;
                            let id = next_md;
                            next_md += 1;
                            let (lo_s, hi_s) = if *ty == Type::U128 {
                                (format!("{}", lo as u128), format!("{}", hi as u128))
                            } else {
                                (format!("{lo}"), format!("{hi}"))
                            };
                            md_lines.push(format!("!{id} = !{{{lt} {lo_s}, {lt} {hi_s}}}"));
                            e.insert(id);
                        }
                    }
                }
            }
        }
    }

    // Build per-function `!llvm.loop` and `!llvm.access.group` metadata for loop hints.
    let mut func_loop_md: Vec<HashMap<usize, usize>> = Vec::with_capacity(module.functions.len());
    let mut func_block_access_groups: Vec<HashMap<usize, usize>> =
        Vec::with_capacity(module.functions.len());
    for func in &module.functions {
        let mut loop_md_map: HashMap<usize, usize> = HashMap::new();
        let mut block_groups_list: HashMap<usize, Vec<usize>> = HashMap::new();
        let has_any_hint = func
            .blocks
            .iter()
            .any(|b| b.loop_hint.is_some_and(|h| !h.is_empty()));
        if has_any_hint {
            let cfg = CfgInfo::compute(func);
            for (bi, block) in func.blocks.iter().enumerate() {
                if !cfg.reachable[bi] {
                    continue;
                }
                let Some(hint) = block.loop_hint.filter(|h| !h.is_empty()) else {
                    continue;
                };
                let loop_id = next_md;
                next_md += 1;
                let mut entries: Vec<String> = vec![format!("!{loop_id}")];
                if let Some(vec_en) = hint.vectorize {
                    let nid = next_md;
                    next_md += 1;
                    let b = if vec_en { "true" } else { "false" };
                    md_lines.push(format!(
                        "!{nid} = !{{!\"llvm.loop.vectorize.enable\", i1 {b}}}"
                    ));
                    entries.push(format!("!{nid}"));
                }
                if let Some(w) = hint.vectorize_width {
                    let nid = next_md;
                    next_md += 1;
                    md_lines.push(format!(
                        "!{nid} = !{{!\"llvm.loop.vectorize.width\", i32 {w}}}"
                    ));
                    entries.push(format!("!{nid}"));
                }
                if let Some(ic) = hint.interleave_count {
                    let nid = next_md;
                    next_md += 1;
                    md_lines.push(format!(
                        "!{nid} = !{{!\"llvm.loop.interleave.count\", i32 {ic}}}"
                    ));
                    entries.push(format!("!{nid}"));
                }
                if let Some(u) = hint.unroll {
                    let nid = next_md;
                    next_md += 1;
                    match u {
                        UnrollHint::Disable => {
                            md_lines.push(format!("!{nid} = !{{!\"llvm.loop.unroll.disable\"}}"));
                        }
                        UnrollHint::Full => {
                            md_lines.push(format!("!{nid} = !{{!\"llvm.loop.unroll.full\"}}"));
                        }
                        UnrollHint::Count(n) => {
                            md_lines.push(format!(
                                "!{nid} = !{{!\"llvm.loop.unroll.count\", i32 {n}}}"
                            ));
                        }
                    }
                    entries.push(format!("!{nid}"));
                }
                if hint.parallel {
                    let gid = next_md;
                    next_md += 1;
                    md_lines.push(format!("!{gid} = distinct !{{}}"));
                    let pid = next_md;
                    next_md += 1;
                    md_lines.push(format!(
                        "!{pid} = !{{!\"llvm.loop.parallel_accesses\", !{gid}}}"
                    ));
                    entries.push(format!("!{pid}"));

                    // Collect natural loop blocks for any back-edge target dominated by header.
                    let mut loop_blocks: HashSet<usize> = HashSet::new();
                    let mut found_backedge = false;
                    block.term.visit_successors(|succ| {
                        let hdr = succ.0 as usize;
                        if cfg.dominates(hdr, bi) {
                            found_backedge = true;
                            loop_blocks.insert(hdr);
                            if loop_blocks.insert(bi) {
                                let mut work = vec![bi];
                                while let Some(cur) = work.pop() {
                                    if cur == hdr {
                                        continue;
                                    }
                                    for &p in &cfg.preds[cur] {
                                        if cfg.reachable[p] && loop_blocks.insert(p) {
                                            work.push(p);
                                        }
                                    }
                                }
                            }
                        }
                    });
                    if !found_backedge {
                        loop_blocks.insert(bi);
                    }
                    for lb in loop_blocks {
                        block_groups_list.entry(lb).or_default().push(gid);
                    }
                }
                md_lines.push(format!("!{loop_id} = distinct !{{{}}}", entries.join(", ")));
                loop_md_map.insert(bi, loop_id);
            }
        }
        let mut block_access_group_md: HashMap<usize, usize> = HashMap::new();
        for (bi, mut groups) in block_groups_list {
            groups.sort_unstable();
            groups.dedup();
            if groups.len() == 1 {
                block_access_group_md.insert(bi, groups[0]);
            } else if groups.len() > 1 {
                let list_id = next_md;
                next_md += 1;
                let items: Vec<String> = groups.iter().map(|g| format!("!{g}")).collect();
                md_lines.push(format!("!{list_id} = !{{{}}}", items.join(", ")));
                block_access_group_md.insert(bi, list_id);
            }
        }
        func_loop_md.push(loop_md_map);
        func_block_access_groups.push(block_access_group_md);
    }

    for (fi, regions) in func_regions.iter().enumerate() {
        let mut scope_list_md = HashMap::new();
        let mut noalias_list_md = HashMap::new();
        if !regions.is_empty() {
            let fn_sym = module.functions[fi].linker_symbol();
            let domain_id = next_md;
            next_md += 1;
            md_lines.push(format!(
                "!{domain_id} = distinct !{{!{domain_id}, !\"bedrock_regions_{fn_sym}\"}}"
            ));
            let mut region_scope_id: HashMap<u32, usize> = HashMap::new();
            for &r in regions {
                let sid = next_md;
                next_md += 1;
                md_lines.push(format!(
                    "!{sid} = distinct !{{!{sid}, !{domain_id}, !\"region_{r}\"}}"
                ));
                region_scope_id.insert(r, sid);
            }
            for &r in regions {
                let lid = next_md;
                next_md += 1;
                let sid = region_scope_id[&r];
                md_lines.push(format!("!{lid} = !{{!{sid}}}"));
                scope_list_md.insert(r, lid);

                let others: Vec<String> = regions
                    .iter()
                    .filter(|&&other| other != r)
                    .map(|other| format!("!{}", region_scope_id[other]))
                    .collect();
                if !others.is_empty() {
                    let nid = next_md;
                    next_md += 1;
                    md_lines.push(format!("!{nid} = !{{{}}}", others.join(", ")));
                    noalias_list_md.insert(r, nid);
                }
            }
        }
        func_scope_list_md.push(scope_list_md);
        func_noalias_list_md.push(noalias_list_md);
    }

    let mut dwarf = if opts.debug_info {
        let primary_file = module
            .functions
            .iter()
            .find_map(|f| f.source_loc.as_ref().map(|l| l.file.as_str()))
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("{}.brir", sanitize_filename_component(&opts.module_name)));
        Some(DwarfBuilder::new(
            next_md,
            &primary_file,
            opts.opt_level.is_optimized(),
        ))
    } else {
        None
    };

    let use_dbg_records = opts.debug_info && use_dbg_record_syntax();
    if dwarf.is_some() && !use_dbg_records {
        intrinsics.insert("declare void @llvm.dbg.value(metadata, metadata, metadata)".to_string());
        intrinsics
            .insert("declare void @llvm.dbg.declare(metadata, metadata, metadata)".to_string());
    }

    // Determine whether 64-bit POSIX `write(2, msg, len)` + `_exit(101)` is safe and portable
    // for `@__bedrock_trap` on this target without colliding with user definitions.
    let target_is_posix64 = match opts.target.triple.as_deref() {
        Some(t) => {
            let is_64 = t.starts_with("x86_64")
                || t.starts_with("amd64")
                || t.starts_with("aarch64")
                || t.starts_with("arm64")
                || t.starts_with("riscv64");
            let is_posix = t.contains("linux")
                || t.contains("darwin")
                || t.contains("macos")
                || t.contains("freebsd")
                || t.contains("netbsd")
                || t.contains("openbsd");
            is_64
                && is_posix
                && !t.contains("none")
                && !t.contains("windows")
                && !t.contains("msvc")
        }
        None => cfg!(all(unix, target_pointer_width = "64")),
    };
    let has_user_fn_or_data = |sym: &str| {
        module.functions.iter().any(|f| f.linker_symbol() == sym)
            || module.data.iter().any(|d| d.symbol == sym)
    };
    let ext_matches = |sym: &str, params: &[Type], rets: &[Type]| -> Option<bool> {
        module.externs.iter().find(|e| e.symbol == sym).map(|e| {
            !e.variadic
                && e.param_attrs.iter().all(Option::is_none)
                && e.params.as_slice() == params
                && e.rets.as_slice() == rets
        })
    };
    let write_ok = !has_user_fn_or_data("write")
        && match module.externs.iter().find(|e| e.symbol == "write") {
            None => true,
            Some(e) => {
                !e.variadic
                    && e.param_attrs.iter().all(Option::is_none)
                    && e.params.len() == 3
                    && e.params[0] == Type::I32
                    && e.params[1] == Type::Ptr
                    && matches!(e.params[2], Type::U64 | Type::I64)
                    && matches!(e.rets.as_slice(), [Type::I64] | [Type::U64])
            }
        };
    let exit_ok =
        !has_user_fn_or_data("_exit") && ext_matches("_exit", &[Type::I32], &[]).unwrap_or(true);
    let use_posix_trap =
        uses_trap && custom_trap_handler.is_none() && target_is_posix64 && write_ok && exit_ok;
    if uses_trap && (custom_trap_handler.is_some() || !use_posix_trap) {
        intrinsics.insert("declare void @llvm.trap()".to_string());
    }

    // Declare intrinsics.
    for decl in &intrinsics {
        writeln!(out, "{decl}").unwrap();
    }
    let declared_extern_syms: HashSet<&str> =
        module.externs.iter().map(|e| e.symbol.as_str()).collect();
    if use_posix_trap {
        if !declared_extern_syms.contains("write") {
            writeln!(out, "declare i64 @write(i32, ptr, i64)").unwrap();
        }
        if !declared_extern_syms.contains("_exit") {
            writeln!(out, "declare void @_exit(i32) noreturn").unwrap();
        }
    }
    if uses_memcmp && !declared_extern_syms.contains("memcmp") {
        writeln!(
            out,
            "declare i32 @memcmp(ptr nocapture readonly, ptr nocapture readonly, i64) nounwind readonly willreturn"
        )
        .unwrap();
    }

    // Declare extern functions.
    for ext in &module.externs {
        write!(
            out,
            "declare {}{} @{}(",
            ll_ret_attr(&ext.rets, ext.attrs.ret_noundef),
            ll_ret_type(&ext.rets)?,
            ext.symbol
        )
        .unwrap();
        for (i, &p) in ext.params.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(ll_type(p)?);
            format_ll_param_attrs(p, ext.param_attr(i), &mut out);
        }
        if ext.variadic {
            if !ext.params.is_empty() {
                out.push_str(", ");
            }
            out.push_str("...");
        }
        out.push(')');
        format_ll_fn_attrs(ext.attrs, &mut out);
        out.push('\n');
    }
    if !module.externs.is_empty() || !intrinsics.is_empty() || uses_trap || uses_memcmp {
        writeln!(out).unwrap();
    }

    if uses_trap {
        if let Some(handler_callee) = custom_trap_handler {
            let info = ll_callee_info(module, handler_callee);
            let h_sym = &info.sym;
            let handler_param_tys = [
                Type::Ptr,
                Type::U64,
                Type::Ptr,
                Type::U64,
                Type::U32,
                Type::U32,
            ];
            let handler_arg_names = ["%msg", "%msg_len", "%file", "%file_len", "%line", "%col"];
            let mut call_args = String::new();
            for (i, (&ty, &aname)) in handler_param_tys
                .iter()
                .zip(handler_arg_names.iter())
                .enumerate()
            {
                if i > 0 {
                    call_args.push_str(", ");
                }
                call_args.push_str(ll_type(ty)?);
                format_ll_param_attrs(
                    ty,
                    info.param_attrs.get(i).copied().flatten(),
                    &mut call_args,
                );
                write!(call_args, " {aname}").unwrap();
            }
            writeln!(
                out,
                "define internal void @{trap_helper_sym}(ptr %msg, i64 %msg_len, ptr %file, i64 %file_len, i32 %line, i32 %col) noreturn cold nounwind {{\n\
                 entry:\n\
                   call void @{h_sym}({call_args})\n\
                   call void @llvm.trap()\n\
                   unreachable\n\
                 }}\n"
            )
            .unwrap();
        } else if use_posix_trap {
            writeln!(
                out,
                "define internal void @{trap_helper_sym}(ptr %msg, i64 %len) noreturn cold nounwind {{\n\
                 entry:\n\
                   %written = call i64 @write(i32 2, ptr %msg, i64 %len)\n\
                   call void @_exit(i32 101)\n\
                   unreachable\n\
                 }}\n"
            )
            .unwrap();
        } else {
            writeln!(
                out,
                "define internal void @{trap_helper_sym}(ptr %msg, i64 %len) noreturn cold nounwind {{\n\
                 entry:\n\
                   call void @llvm.trap()\n\
                   unreachable\n\
                 }}\n"
            )
            .unwrap();
        }
    }

    // Build optional function attribute group `#0` carrying `"target-cpu"` / `"target-features"`
    // so ThinLTO bitcode preserves TargetSpec CPU & feature flags through LTO link-time codegen.
    let mut target_attrs: Vec<String> = Vec::new();
    if let Some(ref cpu) = opts.target.cpu {
        if cpu != "native" {
            target_attrs.push(format!("\"target-cpu\"=\"{cpu}\""));
        }
    }
    if !opts.target.features.is_empty() {
        let normalized: Vec<String> = opts
            .target
            .features
            .iter()
            .map(|f| {
                if f.starts_with('+') || f.starts_with('-') {
                    f.clone()
                } else {
                    format!("+{f}")
                }
            })
            .collect();
        target_attrs.push(format!("\"target-features\"=\"{}\"", normalized.join(",")));
    }
    let has_target_attr_group = !target_attrs.is_empty();

    for (fi, func) in module.functions.iter().enumerate() {
        if fi > 0 {
            writeln!(out).unwrap();
        }
        emit_llvm_function(
            module,
            func,
            &func_scope_list_md[fi],
            &func_noalias_list_md[fi],
            &tbaa_access_md,
            &tbaa_const_access_md,
            &range_md,
            &func_loop_md[fi],
            &func_block_access_groups[fi],
            &trap_strings,
            &trap_helper_sym,
            trap_prof_md,
            likely_prof_md,
            use_dbg_records,
            has_target_attr_group,
            opts.dso_local,
            bf16_dot_mode,
            dwarf.as_mut(),
            &mut out,
        )?;
    }

    if has_target_attr_group {
        writeln!(out, "\nattributes #0 = {{ {} }}", target_attrs.join(" ")).unwrap();
    }

    writeln!(out).unwrap();
    for line in md_lines {
        writeln!(out, "{line}").unwrap();
    }
    if let Some(dw) = dwarf {
        for line in dw.finish_lines() {
            writeln!(out, "{line}").unwrap();
        }
    }

    Ok(out)
}

pub(super) fn ll_overflow_name(op: OverflowOp) -> &'static str {
    match op {
        OverflowOp::Sadd => "sadd",
        OverflowOp::Uadd => "uadd",
        OverflowOp::Ssub => "ssub",
        OverflowOp::Usub => "usub",
        OverflowOp::Smul => "smul",
        OverflowOp::Umul => "umul",
    }
}

pub(super) fn ll_float_intrinsic_suffix(ty: Type) -> &'static str {
    match ty {
        Type::F32 => "f32",
        Type::F64 => "f64",
        Type::V4F32 => "v4f32",
        Type::V8F32 => "v8f32",
        Type::V16F32 => "v16f32",
        Type::V2F64 => "v2f64",
        Type::V4F64 => "v4f64",
        Type::NxV4F32 => "nxv4f32",
        Type::NxV2F64 => "nxv2f64",
        _ => unreachable!(),
    }
}

pub(super) fn ll_int_vec_intrinsic_suffix(ty: Type) -> &'static str {
    match ty {
        Type::V16U8 => "v16i8",
        Type::V32U8 => "v32i8",
        Type::V64U8 => "v64i8",
        Type::V8I16 | Type::V8U16 => "v8i16",
        Type::V4I32 => "v4i32",
        Type::V8I32 => "v8i32",
        Type::V16I32 => "v16i32",
        Type::V2I64 => "v2i64",
        Type::V4I64 => "v4i64",
        Type::NxV16U8 => "nxv16i8",
        Type::NxV8I16 | Type::NxV8U16 => "nxv8i16",
        Type::NxV4I32 => "nxv4i32",
        Type::NxV2I64 => "nxv2i64",
        _ => unreachable!(),
    }
}

pub(super) fn ll_mem_order(order: MemOrder) -> &'static str {
    match order {
        MemOrder::Relaxed => "monotonic",
        MemOrder::Acquire => "acquire",
        MemOrder::Release => "release",
        MemOrder::AcqRel => "acq_rel",
        MemOrder::SeqCst => "seq_cst",
    }
}

pub(super) fn ll_atomic_rmw_op(op: AtomicRmwOp) -> &'static str {
    match op {
        AtomicRmwOp::Xchg => "xchg",
        AtomicRmwOp::Add => "add",
        AtomicRmwOp::Sub => "sub",
        AtomicRmwOp::And => "and",
        AtomicRmwOp::Or => "or",
        AtomicRmwOp::Xor => "xor",
        AtomicRmwOp::Smin => "min",
        AtomicRmwOp::Smax => "max",
        AtomicRmwOp::Umin => "umin",
        AtomicRmwOp::Umax => "umax",
    }
}

pub(super) fn format_ll_param_attrs(ty: Type, attr: Option<ParamAttr>, out: &mut String) {
    match ty {
        Type::Bool | Type::U8 | Type::U16 => out.push_str(" zeroext"),
        Type::I8 | Type::I16 => out.push_str(" signext"),
        _ => {}
    }
    match attr {
        None => {}
        Some(ParamAttr::ByVal { size, align }) => {
            write!(out, " byval([{size} x i8]) align {align}").unwrap();
        }
        Some(ParamAttr::SRet { size, align }) => {
            write!(out, " sret([{size} x i8]) align {align} noalias nonnull").unwrap();
        }
        Some(ParamAttr::NoAlias {
            readonly,
            writeonly,
            nocapture,
            nonnull,
            dereferenceable,
        }) => {
            out.push_str(" noalias");
            if readonly {
                out.push_str(" readonly");
            }
            if writeonly {
                out.push_str(" writeonly");
            }
            if nocapture {
                out.push_str(" nocapture");
            }
            if nonnull {
                out.push_str(" nonnull");
            }
            if dereferenceable > 0 {
                write!(out, " dereferenceable({dereferenceable})").unwrap();
            }
        }
        Some(ParamAttr::NoCapture {
            readonly,
            writeonly,
            nonnull,
            dereferenceable,
        }) => {
            out.push_str(" nocapture");
            if readonly {
                out.push_str(" readonly");
            }
            if writeonly {
                out.push_str(" writeonly");
            }
            if nonnull {
                out.push_str(" nonnull");
            }
            if dereferenceable > 0 {
                write!(out, " dereferenceable({dereferenceable})").unwrap();
            }
        }
        Some(ParamAttr::NoUndef) => {
            out.push_str(" noundef");
        }
    }
}

pub(super) fn format_ll_fn_attrs(attrs: FnAttrs, out: &mut String) {
    match attrs.memory {
        MemoryEffect::Default => {}
        MemoryEffect::None => out.push_str(" memory(none)"),
        MemoryEffect::Read => out.push_str(" memory(read)"),
        MemoryEffect::ArgMemRead => out.push_str(" memory(argmem: read)"),
        MemoryEffect::ArgMemReadWrite => out.push_str(" memory(argmem: readwrite)"),
    }
    if attrs.willreturn {
        out.push_str(" willreturn");
    }
    if attrs.speculatable {
        out.push_str(" speculatable");
    }
    match attrs.inline {
        InlineHint::Default => {}
        InlineHint::NoInline => out.push_str(" noinline"),
        InlineHint::AlwaysInline => out.push_str(" alwaysinline"),
    }
    if attrs.cold {
        out.push_str(" cold");
    }
}

pub(super) fn ll_fmf_prefix(fmf: FastMathFlags) -> String {
    if fmf.is_empty() {
        String::new()
    } else {
        format!("{} ", fmf.format_tokens())
    }
}

pub(super) fn ll_fmf_infix(fmf: FastMathFlags) -> String {
    if fmf.is_empty() {
        String::new()
    } else {
        format!(" {}", fmf.format_tokens())
    }
}

pub(super) fn ll_ret_attr(rets: &[Type], ret_noundef: bool) -> String {
    let mut s = String::new();
    if ret_noundef && !rets.is_empty() {
        s.push_str("noundef ");
    }
    if rets.len() == 1 {
        match rets[0] {
            Type::Bool | Type::U8 | Type::U16 => s.push_str("zeroext "),
            Type::I8 | Type::I16 => s.push_str("signext "),
            _ => {}
        }
    }
    s
}

fn emit_ll_data_decl(module: &Module, d: &DataDecl, dso_local: bool, out: &mut String) {
    let kind = if d.writable { "global" } else { "constant" };
    let tls = if d.thread_local { "thread_local " } else { "" };
    if d.linkage == DataLinkage::Extern {
        writeln!(out, "@{} = external {tls}{kind} i8", d.symbol).unwrap();
        return;
    }
    let linkage = match d.linkage {
        DataLinkage::Local => "internal ",
        DataLinkage::Export => "",
        DataLinkage::LinkOnce => "linkonce_odr ",
        DataLinkage::Extern => unreachable!(),
    };
    let dso = if dso_local && d.linkage != DataLinkage::Local {
        "dso_local "
    } else {
        ""
    };
    let ua = if d.unnamed_addr && !d.writable && !d.thread_local {
        "unnamed_addr "
    } else {
        ""
    };
    let align = d.align;

    // Filter out 0-byte items.
    let non_empty: Vec<&DataInit> = d
        .items
        .iter()
        .filter(|it| match it {
            DataInit::Bytes(b) => !b.is_empty(),
            DataInit::Zero(n) => *n > 0,
            DataInit::SymAddr { .. } => true,
        })
        .collect();

    if non_empty.is_empty() {
        writeln!(
            out,
            "@{} = {linkage}{dso}{tls}{ua}{kind} [1 x i8] zeroinitializer, align {align}",
            d.symbol
        )
        .unwrap();
        return;
    }

    if non_empty.len() == 1 {
        match non_empty[0] {
            DataInit::Bytes(bytes) => {
                write!(
                    out,
                    "@{} = {linkage}{dso}{tls}{ua}{kind} [{} x i8] c\"",
                    d.symbol,
                    bytes.len()
                )
                .unwrap();
                write_ll_cbytes(bytes, out);
                writeln!(out, "\", align {align}").unwrap();
                return;
            }
            DataInit::Zero(n) => {
                writeln!(
                    out,
                    "@{} = {linkage}{dso}{tls}{ua}{kind} [{n} x i8] zeroinitializer, align {align}",
                    d.symbol
                )
                .unwrap();
                return;
            }
            DataInit::SymAddr { target, addend } => {
                let expr = format_ll_reloc_expr(module, *target, *addend);
                writeln!(
                    out,
                    "@{} = {linkage}{dso}{tls}{ua}{kind} ptr {expr}, align {align}",
                    d.symbol
                )
                .unwrap();
                return;
            }
        }
    }

    // Multi-item packed literal struct `<{ ... }>` guarantees exact byte layout without hidden padding.
    let mut field_tys = Vec::with_capacity(non_empty.len());
    let mut field_vals = Vec::with_capacity(non_empty.len());
    for item in non_empty {
        match item {
            DataInit::Bytes(bytes) => {
                let ty = format!("[{} x i8]", bytes.len());
                let mut val = format!("{ty} c\"");
                write_ll_cbytes(bytes, &mut val);
                val.push('"');
                field_tys.push(ty);
                field_vals.push(val);
            }
            DataInit::Zero(n) => {
                let ty = format!("[{n} x i8]");
                let val = format!("{ty} zeroinitializer");
                field_tys.push(ty);
                field_vals.push(val);
            }
            DataInit::SymAddr { target, addend } => {
                let expr = format_ll_reloc_expr(module, *target, *addend);
                field_tys.push("ptr".to_string());
                field_vals.push(format!("ptr {expr}"));
            }
        }
    }
    writeln!(
        out,
        "@{} = {linkage}{dso}{tls}{ua}{kind} <{{ {} }}> <{{ {} }}>, align {align}",
        d.symbol,
        field_tys.join(", "),
        field_vals.join(", ")
    )
    .unwrap();
}

fn format_ll_reloc_expr(module: &Module, target: DataRelocTarget, addend: i64) -> String {
    let sym = match target {
        DataRelocTarget::Data(did) => module.data[did.0 as usize].symbol.clone(),
        DataRelocTarget::Func(fid) | DataRelocTarget::TailFunc(fid) => {
            module.functions[fid.0 as usize].linker_symbol()
        }
        DataRelocTarget::Extern(eid) => module.externs[eid.0 as usize].symbol.clone(),
    };
    if addend == 0 {
        format!("@{sym}")
    } else {
        format!("getelementptr (i8, ptr @{sym}, i64 {addend})")
    }
}

pub(super) fn ll_type(ty: Type) -> Result<&'static str, BackendError> {
    match ty {
        Type::Void => Ok("void"),
        Type::Bool => Ok("i1"),
        Type::I8 | Type::U8 => Ok("i8"),
        Type::I16 | Type::U16 => Ok("i16"),
        Type::I32 | Type::U32 => Ok("i32"),
        Type::I64 | Type::U64 => Ok("i64"),
        Type::I128 | Type::U128 => Ok("i128"),
        Type::F32 => Ok("float"),
        Type::F64 => Ok("double"),
        Type::Ptr => Ok("ptr"),
        Type::V16U8 => Ok("<16 x i8>"),
        Type::V32U8 => Ok("<32 x i8>"),
        Type::V64U8 => Ok("<64 x i8>"),
        Type::V8I16 | Type::V8U16 => Ok("<8 x i16>"),
        Type::V4I32 => Ok("<4 x i32>"),
        Type::V8I32 => Ok("<8 x i32>"),
        Type::V16I32 => Ok("<16 x i32>"),
        Type::V2I64 => Ok("<2 x i64>"),
        Type::V4I64 => Ok("<4 x i64>"),
        Type::V4F32 => Ok("<4 x float>"),
        Type::V8F32 => Ok("<8 x float>"),
        Type::V16F32 => Ok("<16 x float>"),
        Type::V2F64 => Ok("<2 x double>"),
        Type::V4F64 => Ok("<4 x double>"),
        Type::NxV16U8 => Ok("<vscale x 16 x i8>"),
        Type::NxV8I16 | Type::NxV8U16 => Ok("<vscale x 8 x i16>"),
        Type::NxV4I32 => Ok("<vscale x 4 x i32>"),
        Type::NxV2I64 => Ok("<vscale x 2 x i64>"),
        Type::NxV4F32 => Ok("<vscale x 4 x float>"),
        Type::NxV2F64 => Ok("<vscale x 2 x double>"),
        Type::Soa(_) | Type::Stream(_) | Type::Region => Err(BackendError::Config(
            "unlowered high-level `soa`/`stream`/`region` type reached LLVM backend".into(),
        )),
    }
}

pub(super) fn ll_ret_type(rets: &[Type]) -> Result<String, BackendError> {
    match rets.len() {
        0 => Ok("void".to_string()),
        1 => Ok(ll_type(rets[0])?.to_string()),
        _ => {
            let mut parts = Vec::with_capacity(rets.len());
            for &r in rets {
                parts.push(ll_type(r)?);
            }
            Ok(format!("{{ {} }}", parts.join(", ")))
        }
    }
}

#[derive(Copy, Clone)]
pub(super) struct LlVal(ValueId);

impl fmt::Display for LlVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%v{}", self.0 .0)
    }
}

pub(super) fn ll_val(v: ValueId) -> LlVal {
    LlVal(v)
}

#[derive(Copy, Clone)]
pub(super) struct LlBlock<'a>(usize, &'a str);

impl fmt::Display for LlBlock<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bb{}_{}", self.0, self.1)
    }
}

pub(super) fn ll_block(func: &Function, bi: usize) -> LlBlock<'_> {
    LlBlock(bi, func.blocks[bi].name.as_str())
}

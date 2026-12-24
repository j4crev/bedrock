pub mod llvm;

use std::env;
use std::fs::{self, DirBuilder};
use std::io;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use bedrock_ir::Module;
use thiserror::Error;

pub use llvm::{
    clang_major_version, clang_version_string, emit_llvm_ir, emit_llvm_ir_with_options, find_clang,
    find_llvm_profdata, verify_llvm_ir, LlvmBackend,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// RAII temporary directory created exclusively with owner-only permissions (`0700` on Unix)
/// and automatically cleaned up on drop (including on error paths).
#[derive(Debug)]
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub fn new(tag: &str) -> io::Result<Self> {
        let base = env::temp_dir();
        let pid = process::id();
        let safe_tag = sanitize_filename_component(tag);
        for _ in 0..64 {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = base.join(format!("bedrock-{safe_tag}-{pid}-{nanos}-{seq}"));
            let mut builder = DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&dir) {
                Ok(()) => return Ok(Self { path: dir }),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "failed to create unique temporary directory after 64 attempts",
        ))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Sanitizes an untrusted module/file stem so it cannot perform path traversal or flag injection.
pub fn sanitize_filename_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len().min(64));
    for ch in s.chars() {
        if out.len() >= 64 {
            break;
        }
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_start_matches(['-', '_']);
    if trimmed.is_empty() {
        "module".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Validates that a symbol name is a strict ASCII C/linker identifier (`[A-Za-z_][A-Za-z0-9_]*`).
pub fn validate_c_symbol(sym: &str) -> Result<(), BackendError> {
    if !bedrock_ir::is_valid_c_ident(sym) {
        return Err(BackendError::Config(format!(
            "invalid linker symbol `{sym}` (must match `[A-Za-z_][A-Za-z0-9_]*`)"
        )));
    }
    Ok(())
}

/// Optimization profile requested from the backend.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum OptLevel {
    /// `-O0`: no optimization (fastest compilation).
    None,
    /// `-O1`: basic optimizations with fast compile times.
    O1,
    /// `-O2`: balanced production optimizations.
    O2,
    /// `-O3`: aggressive speed optimizations (default).
    Speed,
    /// `-Os`: optimize for binary size.
    Size,
    /// `-Oz`: aggressively minimize binary size.
    SizeMin,
}

impl OptLevel {
    /// Returns `true` if any optimization passes should run (`!= OptLevel::None`).
    pub const fn is_optimized(self) -> bool {
        !matches!(self, OptLevel::None)
    }

    /// Returns the corresponding `clang` optimization flag (`-O0`, `-O1`, `-O2`, `-O3`, `-Os`, `-Oz`).
    pub const fn clang_flag(self) -> &'static str {
        match self {
            OptLevel::None => "-O0",
            OptLevel::O1 => "-O1",
            OptLevel::O2 => "-O2",
            OptLevel::Speed => "-O3",
            OptLevel::Size => "-Os",
            OptLevel::SizeMin => "-Oz",
        }
    }

    /// Returns a NUL-terminated cache-key tag for incremental `.o` caching.
    pub const fn cache_tag(self) -> &'static [u8] {
        match self {
            OptLevel::None => b"O0\0",
            OptLevel::O1 => b"O1\0",
            OptLevel::O2 => b"O2\0",
            OptLevel::Speed => b"O3\0",
            OptLevel::Size => b"Os\0",
            OptLevel::SizeMin => b"Oz\0",
        }
    }
}

/// Link-Time Optimization mode for LLVM object emission.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LtoMode {
    #[default]
    None,
    Thin,
    Full,
}

/// Profile-Guided Optimization (PGO) mode forwarded to `clang`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PgoMode {
    #[default]
    None,
    /// Emit instrumented binaries (`-fprofile-generate[=<dir>]`) that write `.profraw` profiles.
    Generate(Option<PathBuf>),
    /// Optimize using a merged indexed profile file (`-fprofile-use=<file.profdata>`).
    Use(PathBuf),
}

/// Target architecture, CPU microarchitecture, and feature flags for AOT codegen.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TargetSpec {
    /// Optional LLVM target triple (e.g. `"x86_64-unknown-linux-gnu"`, `"aarch64-unknown-linux-gnu"`).
    /// `None` targets the host architecture detected by `clang`.
    pub triple: Option<String>,
    /// Optional CPU target (e.g. `"x86-64-v2"`, `"x86-64-v3"`, `"generic"`, `"native"`).
    /// Defaults to a portable baseline (`"x86-64-v2"` on x86_64, `"generic"` on aarch64).
    pub cpu: Option<String>,
    /// Optional target features (e.g. `"avx2"`, `"fma"`, `"-sse4.2"`).
    pub features: Vec<String>,
}

impl TargetSpec {
    /// Portable baseline CPU for the current host architecture (safe to distribute without `SIGILL`).
    pub fn portable_host() -> Self {
        let default_cpu = if cfg!(target_arch = "x86_64") {
            Some("x86-64-v2".to_string())
        } else if cfg!(target_arch = "aarch64") {
            Some("generic".to_string())
        } else {
            None
        };
        Self {
            triple: None,
            cpu: default_cpu,
            features: Vec::new(),
        }
    }

    /// Tunes codegen for the exact host CPU (`-march=native` / `-mcpu=native`).
    pub fn native_host() -> Self {
        Self {
            triple: None,
            cpu: Some("native".to_string()),
            features: Vec::new(),
        }
    }

    /// Targets an explicit LLVM target triple for cross-compilation (e.g. `"aarch64-unknown-linux-gnu"`).
    pub fn cross(triple: impl Into<String>) -> Self {
        let triple = triple.into();
        let cpu = if triple.starts_with("x86_64") || triple.starts_with("amd64") {
            Some("x86-64-v2".to_string())
        } else if triple.starts_with("aarch64") || triple.starts_with("arm64") {
            Some("generic".to_string())
        } else {
            None
        };
        Self {
            triple: Some(triple),
            cpu,
            features: Vec::new(),
        }
    }

    /// Returns the canonical LLVM `target datalayout` string for supported Linux and macOS
    /// 64-bit targets (`x86_64` / `aarch64`), compatible with LLVM 17+.
    pub fn datalayout(&self) -> Option<&'static str> {
        let is_x86_64 = match self.triple.as_deref() {
            Some(t) => t.starts_with("x86_64") || t.starts_with("amd64"),
            None => cfg!(target_arch = "x86_64"),
        };
        if is_x86_64 && self.is_linux() {
            Some("e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128")
        } else if is_x86_64 && self.is_macos() {
            Some("e-m:o-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128")
        } else if self.is_aarch64() && self.is_linux() {
            Some("e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128")
        } else if self.is_aarch64() && self.is_macos() {
            Some("e-m:o-i64:64-i128:128-n32:64-S128")
        } else {
            None
        }
    }

    /// Returns `true` if this spec targets an x86 / x86_64 architecture.
    pub fn is_x86(&self) -> bool {
        match self.triple.as_deref() {
            Some(t) => {
                t.starts_with("x86_64")
                    || t.starts_with("i386")
                    || t.starts_with("i686")
                    || t.starts_with("amd64")
            }
            None => cfg!(any(target_arch = "x86_64", target_arch = "x86")),
        }
    }

    /// Returns `true` if this spec targets an AArch64 / arm64 architecture.
    pub fn is_aarch64(&self) -> bool {
        match self.triple.as_deref() {
            Some(t) => t.starts_with("aarch64") || t.starts_with("arm64"),
            None => cfg!(target_arch = "aarch64"),
        }
    }

    /// Returns `true` if this spec targets macOS / Darwin.
    pub fn is_macos(&self) -> bool {
        match self.triple.as_deref() {
            Some(t) => t.contains("darwin") || t.contains("macos"),
            None => cfg!(target_os = "macos"),
        }
    }

    /// Returns `true` if this spec targets Linux.
    pub fn is_linux(&self) -> bool {
        match self.triple.as_deref() {
            Some(t) => t.contains("linux"),
            None => cfg!(target_os = "linux"),
        }
    }

    /// Returns `true` if this spec targets Windows.
    pub fn is_windows(&self) -> bool {
        match self.triple.as_deref() {
            Some(t) => t.contains("windows") || t.contains("msvc"),
            None => cfg!(target_os = "windows"),
        }
    }

    /// Returns `true` if this spec targets WebAssembly.
    pub fn is_wasm(&self) -> bool {
        self.triple.as_deref().is_some_and(|t| t.contains("wasm"))
    }

    /// Returns `true` if this spec targets an ELF platform (Linux/BSD/etc.).
    pub fn is_elf(&self) -> bool {
        match self.triple.as_deref() {
            Some(_) => !self.is_macos() && !self.is_windows() && !self.is_wasm(),
            None => cfg!(target_os = "linux") || cfg!(target_os = "freebsd"),
        }
    }

    /// Returns the conventional shared library file extension for this target (`"dylib"`, `"dll"`, or `"so"`).
    pub fn shared_lib_ext(&self) -> &'static str {
        if self.is_macos() {
            "dylib"
        } else if self.is_windows() {
            "dll"
        } else {
            "so"
        }
    }

    /// Returns target features normalized with an explicit leading `+` or `-`.
    pub fn normalized_features(&self) -> Vec<String> {
        self.features
            .iter()
            .map(|f| {
                if f.starts_with('+') || f.starts_with('-') {
                    f.clone()
                } else {
                    format!("+{f}")
                }
            })
            .collect()
    }
}

impl Default for TargetSpec {
    fn default() -> Self {
        Self::portable_host()
    }
}

/// Validates a `TargetSpec` to prevent LLVM IR or CLI flag injection.
pub fn validate_target_spec(spec: &TargetSpec) -> Result<(), BackendError> {
    let check_ident = |kind: &str, s: &str, allow_leading_sign: bool| -> Result<(), BackendError> {
        let bytes = s.as_bytes();
        let first_ok = !bytes.is_empty()
            && (bytes[0].is_ascii_alphanumeric()
                || bytes[0] == b'_'
                || (allow_leading_sign
                    && (bytes[0] == b'+' || bytes[0] == b'-')
                    && bytes.len() > 1));
        let rest_ok = bytes
            .iter()
            .skip(1)
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
        if !first_ok || !rest_ok {
            return Err(BackendError::Config(format!("invalid target {kind} `{s}`")));
        }
        Ok(())
    };
    if let Some(ref triple) = spec.triple {
        check_ident("triple", triple, false)?;
    }
    if let Some(ref cpu) = spec.cpu {
        check_ident("cpu", cpu, false)?;
    }
    for feat in &spec.features {
        check_ident("feature", feat, true)?;
    }
    Ok(())
}

/// Target compilation options for AOT LLVM `.ll` codegen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompileOptions {
    pub module_name: String,
    pub opt_level: OptLevel,
    pub target: TargetSpec,
    pub debug_info: bool,
    pub lto: LtoMode,
    pub pgo: PgoMode,
    /// Emit `dso_local` on defined non-internal functions and globals (safe for executables,
    /// avoids PLT/GOT indirection and cuts dynamic relocations at startup).
    pub dso_local: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            module_name: "bedrock_module".to_string(),
            opt_level: OptLevel::Speed,
            target: TargetSpec::portable_host(),
            debug_info: false,
            lto: LtoMode::None,
            pgo: PgoMode::None,
            dso_local: false,
        }
    }
}

/// Compiled native object artifact ready for linking into an executable or library.
#[derive(Clone, Debug)]
pub struct CompiledObject {
    pub bytes: Vec<u8>,
}

#[derive(Debug, Error)]
pub enum BackendError {
    #[error("unsupported host target: {0}")]
    UnsupportedHost(String),
    #[error("required external tool not found: {0}")]
    ToolMissing(String),
    #[error("backend configuration error: {0}")]
    Config(String),
    #[error("codegen error in function `@{func}`: {message}")]
    Codegen { func: String, message: String },
    #[error("object emission error: {0}")]
    Emit(String),
}

/// Pluggable AOT codegen boundary (implemented by `LlvmBackend`).
pub trait Backend {
    fn name(&self) -> &'static str;
    fn compile(
        &self,
        module: &Module,
        opts: &CompileOptions,
    ) -> Result<CompiledObject, BackendError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use bedrock_ir::{parse_module, verify_module};

    fn is_llvm_bitcode(bytes: &[u8]) -> bool {
        if bytes.starts_with(b"BC\xc0\xde") {
            return true;
        }
        // Darwin/Mach-O bitcode wrapper header (20 bytes):
        // magic = 0x0B17C0DE (LE: DE C0 17 0B), with raw `BC\xc0\xde` payload at `offset`.
        if bytes.len() >= 20 && bytes.starts_with(b"\xde\xc0\x17\x0b") {
            let offset = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            return offset.checked_add(4).and_then(|end| bytes.get(offset..end))
                == Some(b"BC\xc0\xde");
        }
        false
    }

    #[test]
    fn llvm_emitter_emits_simd_alias_scopes_and_musttail() {
        let src = r#"
tail fn @step(%n: u64, %acc: u64) -> u64 {
  entry:
    %z = iconst u64 0
    %done = icmp eq %n, %z
    br_if %done, end(), next()

  end:
    ret %acc

  next:
    %one = iconst u64 1
    %n1 = sub %n, %one
    %a1 = add %acc, %n
    tail_call @step(%n1, %a1)
}

fn @simd_scan(%p: ptr, %dst: ptr, %needle: u8) -> i32 {
  entry:
    %splat = vsplat v16u8 %needle
    %chunk = load v16u8 %p [region=1, readonly]
    %cmp = icmp eq %chunk, %splat
    %mask = vbitmask %cmp
    %cnt = popcnt %mask
    store i32 %dst, %cnt [region=2]
    ret %cnt
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let ll = emit_llvm_ir(&m).unwrap();

        assert!(ll.contains("define internal tailcc i64 @step("), "{ll}");
        assert!(ll.contains("musttail call tailcc i64 @step("), "{ll}");
        assert!(ll.contains("declare i32 @llvm.ctpop.i32(i32)"), "{ll}");
        assert!(ll.contains("load <16 x i8>, ptr"), "{ll}");
        assert!(ll.contains("!alias.scope !"), "{ll}");
        assert!(ll.contains("!noalias !"), "{ll}");
        assert!(ll.contains("!invariant.load !0"), "{ll}");
        assert!(ll.contains("bitcast <16 x i1>"), "{ll}");
        verify_llvm_ir(&ll).expect("emitted LLVM IR must pass clang verifier");
    }

    #[test]
    fn llvm_emitter_phase2_passes_clang_ir_verifier() {
        let src = r#"
data tls mut @local_tls align 8 = zero 8
export data tls mut @pub_tls align 8 = [ u64 99 ]
extern data tls mut @ext_tls = "external_tls_sym"

extern fn @snprintf(ptr, u64, ptr, ...) -> i32
extern fn @c_op(ptr sret(24, 8), ptr byval(24, 8), i64) -> void

export fn @br_op(%out: ptr sret(24, 8), %inp: ptr byval(24, 8)) -> void {
  entry:
    %v = load i64 %inp [volatile]
    store i64 %out, %v [volatile]
    ret
}

fn @phase2_ir(%p: ptr, %fmt: ptr, %fp: ptr) -> u64 {
  entry:
    %tp = data_addr @local_tls
    %one = iconst u64 1
    atomic_store u64 %tp, %one, release
    %cur = atomic_load u64 %tp, acquire
    %old = atomic_rmw add %tp, %one, acq_rel
    %oldp = atomic_rmw xchg %p, %tp, seq_cst
    %cas_v, %cas_ok = atomic_cmpxchg %tp, %cur, %one, acq_rel, acquire
    fence seq_cst

    %buf = stack_alloc 32, align 8
    %len = iconst u64 32
    %w = call @snprintf(%buf, %len, %fmt, %old)

    %s_in = stack_alloc 24, align 8
    %s_out = stack_alloc 24, align 8
    %k = iconst i64 5
    call @c_op(%s_out, %s_in, %k)
    call_indirect %fp(%s_out, %s_in) : (ptr sret(24, 8), ptr byval(24, 8)) -> void

    %sum = add %old, %cas_v
    ret %sum
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let ll = emit_llvm_ir(&m).unwrap();

        assert!(
            ll.contains("internal thread_local global [8 x i8] zeroinitializer, align 8"),
            "{ll}"
        );
        assert!(
            ll.contains("@pub_tls = thread_local global [8 x i8]"),
            "{ll}"
        );
        assert!(
            ll.contains("@external_tls_sym = external thread_local global i8"),
            "{ll}"
        );
        assert!(
            ll.contains("declare i32 @snprintf(ptr, i64, ptr, ...)"),
            "{ll}"
        );
        assert!(ll.contains("declare void @c_op(ptr sret([24 x i8]) align 8 noalias nonnull, ptr byval([24 x i8]) align 8, i64)"), "{ll}");
        assert!(ll.contains("define void @br_op(ptr sret([24 x i8]) align 8 noalias nonnull %v0, ptr byval([24 x i8]) align 8 %v1)"), "{ll}");
        assert!(ll.contains("load volatile i64, ptr"), "{ll}");
        assert!(ll.contains("store volatile i64"), "{ll}");
        assert!(ll.contains("store atomic i64"), "{ll}");
        assert!(ll.contains("load atomic i64"), "{ll}");
        assert!(ll.contains("atomicrmw add ptr"), "{ll}");
        assert!(ll.contains("atomicrmw xchg ptr"), "{ll}");
        assert!(ll.contains("cmpxchg ptr"), "{ll}");
        assert!(ll.contains("fence seq_cst"), "{ll}");
        assert!(
            ll.contains("call i32 (ptr, i64, ptr, ...) @snprintf("),
            "{ll}"
        );

        // Must verify cleanly through clang at both -O0 and -O3.
        verify_llvm_ir(&ll).expect("Phase 2 LLVM IR must pass clang -O0 and -O3 verifier");

        // Sanity check: malformed LLVM IR must be rejected by verify_llvm_ir.
        assert!(verify_llvm_ir("define i32 @broken() { entry: ret i64 0 }\n").is_err());
    }

    #[test]
    fn llvm_emitter_dwarf_cross_target_and_thin_lto_work() {
        let src = r#"
export fn @compute(%x: i64, %y: i64) -> i64 @loc("src/math.lang":10:1) {
  entry:
    %sum = add %x, %y @loc("src/math.lang":11:5)
    %c2 = iconst i64 2 @loc("src/math.lang":12:5)
    %prod = mul %sum, %c2 @loc("src/math.lang":12:12)
    ret %prod
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();

        // 1. DWARF metadata emission passes clang verifier at both -O0 and -O3
        let dbg_opts = CompileOptions {
            module_name: "math".to_string(),
            opt_level: OptLevel::None,
            target: TargetSpec::portable_host(),
            debug_info: true,
            lto: LtoMode::None,
            pgo: PgoMode::None,
            ..CompileOptions::default()
        };
        let ll = emit_llvm_ir_with_options(&m, &dbg_opts).unwrap();
        assert!(ll.contains("!llvm.dbg.cu = !{"), "{ll}");
        assert!(ll.contains("!DICompileUnit("), "{ll}");
        assert!(
            ll.contains("!DIFile(filename: \"math.lang\", directory: \"src\")"),
            "{ll}"
        );
        assert!(ll.contains("!DISubprogram(name: \"compute\""), "{ll}");
        assert!(ll.contains("!DILocation(line: 12, column: 12"), "{ll}");
        assert!(
            ll.contains("#dbg_value(i64 ") || ll.contains("@llvm.dbg.value(metadata i64 "),
            "{ll}"
        );
        verify_llvm_ir(&ll).expect("DWARF LLVM IR must pass clang -O0 and -O3 verifier");

        // 2. Cross-compile to aarch64-unknown-linux-gnu ELF object (EM_AARCH64 = 183)
        let cross_opts = CompileOptions {
            module_name: "math_arm64".to_string(),
            opt_level: OptLevel::Speed,
            target: TargetSpec::cross("aarch64-unknown-linux-gnu"),
            debug_info: true,
            lto: LtoMode::None,
            pgo: PgoMode::None,
            ..CompileOptions::default()
        };
        let arm_obj = LlvmBackend::new().compile(&m, &cross_opts).unwrap();
        assert!(arm_obj.bytes.len() > 64);
        assert_eq!(&arm_obj.bytes[0..4], b"\x7fELF", "must be ELF object");
        let e_machine = u16::from_le_bytes([arm_obj.bytes[18], arm_obj.bytes[19]]);
        assert_eq!(e_machine, 183, "expected EM_AARCH64 (183), got {e_machine}");

        // 3. ThinLTO bitcode emission produces raw LLVM bitcode (`BC\xc0\xde`) or a
        // Darwin/Mach-O bitcode wrapper (`0x0B17C0DE` LE -> `BC\xc0\xde` at header offset).
        let lto_opts = CompileOptions {
            module_name: "math_lto".to_string(),
            opt_level: OptLevel::Speed,
            target: TargetSpec::portable_host(),
            debug_info: false,
            lto: LtoMode::Thin,
            pgo: PgoMode::None,
            ..CompileOptions::default()
        };
        let lto_obj = LlvmBackend::new().compile(&m, &lto_opts).unwrap();
        assert!(
            is_llvm_bitcode(&lto_obj.bytes),
            "ThinLTO object should start with LLVM bitcode or wrapper magic, got {:?}",
            &lto_obj.bytes[..lto_obj.bytes.len().min(24)]
        );

        // 4. TargetSpec validation rejects flag/IR injection
        let bad_target = TargetSpec {
            triple: Some("x86_64-linux-gnu\" ; evil".to_string()),
            cpu: None,
            features: vec![],
        };
        assert!(validate_target_spec(&bad_target).is_err());
        let bad_cpu = TargetSpec {
            triple: None,
            cpu: Some("-evil-flag".to_string()),
            features: vec![],
        };
        assert!(validate_target_spec(&bad_cpu).is_err());
    }

    #[test]
    fn llvm_emitter_phase5_wide_simd_passes_clang_verifier() {
        let src = r#"
export fn @simd_p5(%a: v4f64, %b: v4f64, %mi: v4i32, %ma: v4i32, %x16: i16, %x32: i32) -> f64 {
  entry:
    %v8s = vsplat v8i16 %x16
    %v8i = vsplat v8i32 %x32
    %v16i = vsplat v16i32 %x32
    %bm1 = vbitmask %v8s
    %bm2 = vbitmask %v8i
    %bm3 = vbitmask %v16i

    %lane0 = vextract %a, 0
    %a1 = vinsert %a, %lane0, 3
    %sh = vshuffle %a1, %b, [0, 5, 2, 7]
    %cmp = icmp sgt %mi, %ma
    %sel = vselect %cmp, %sh, %b
    %sum = vreduce_add fast %sel
    %v2 = vsplat v2f64 %sum
    %r2 = vreduce_add %v2
    ret %r2
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let ll = emit_llvm_ir(&m).unwrap();
        assert!(ll.contains("extractelement <4 x double>"), "{ll}");
        assert!(ll.contains("insertelement <4 x double>"), "{ll}");
        assert!(ll.contains("shufflevector <4 x double>"), "{ll}");
        assert!(ll.contains("select <4 x i1>"), "{ll}");
        assert!(ll.contains("@llvm.vector.reduce.fadd.v4f64"), "{ll}");
        assert!(ll.contains("@llvm.vector.reduce.fadd.v2f64"), "{ll}");
        verify_llvm_ir(&ll).expect("Phase 5 SIMD LLVM IR must pass clang -O0 and -O3 verifier");
    }

    #[test]
    fn llvm_emitter_dx_fpext_fptrunc_extern_func_addr_unreachable_and_term_dbg() {
        let src = r#"
extern fn @puts(ptr) -> i32

export fn @dx_backend(%x: f32, %v: v4f32, %ok: bool) -> (f64, ptr) @loc("dx.src":1:1) {
  dbg_var "input_x" = %x arg 1 @loc("dx.src":1:15)
  dbg_var "wide_x" = %d @loc("dx.src":3:5)

  entry:
    %d = fpext f64 %x @loc("dx.src":3:5)
    %t = fptrunc f32 %d @loc("dx.src":4:5)
    %vd = fpext v4f64 %v @loc("dx.src":5:5)
    %vt = fptrunc v4f32 %vd @loc("dx.src":6:5)
    %fp = func_addr @puts @loc("dx.src":7:5)
    br_if %ok, done(%d, %fp), trap_dead() @loc("dx.src":8:5)

  done(%out_d: f64, %out_fp: ptr):
    ret %out_d, %out_fp @loc("dx.src":10:5)

  trap_dead:
    unreachable @loc("dx.src":12:5)
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let opts = CompileOptions {
            module_name: "dx_mod".to_string(),
            opt_level: OptLevel::None,
            target: TargetSpec::portable_host(),
            debug_info: true,
            lto: LtoMode::None,
            pgo: PgoMode::None,
            ..CompileOptions::default()
        };
        let ll = emit_llvm_ir_with_options(&m, &opts).unwrap();
        assert!(ll.contains("fpext float"), "{ll}");
        assert!(ll.contains("fptrunc double"), "{ll}");
        assert!(ll.contains("fpext <4 x float>"), "{ll}");
        assert!(ll.contains("fptrunc <4 x double>"), "{ll}");
        assert!(ll.contains("@puts"), "{ll}");
        assert!(ll.contains("  unreachable, !dbg !"), "{ll}");
        assert!(ll.contains("!DILocation(line: 10, column: 5"), "{ll}");
        assert!(ll.contains("!DILocalVariable(name: \"wide_x\""), "{ll}");
        verify_llvm_ir(&ll).expect("DX LLVM IR with DWARF must pass clang -O0 and -O3 verifier");
    }

    #[test]
    fn phase0_posix_trap_works_when_user_declares_write_with_i64_len() {
        let src = r#"
extern fn @write(i32, ptr, i64) -> i64

export fn @boom() -> void {
  entry:
    trap "boom"
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let ll = emit_llvm_ir(&m).unwrap();
        assert!(
            ll.contains("call i64 @write("),
            "expected POSIX write-based trap helper even with i64 len:\n{ll}"
        );
        verify_llvm_ir(&ll).unwrap();
    }

    #[test]
    fn phase4_datalayout_thinlto_cpu_attrs_and_upgraded_dwarf() {
        let src = r#"
export fn @dbg_fn(%x: i64, %v: v4f32) -> i64 @loc("mod.lang":1:1) {
  dbg_var "x" = %x arg 1 @loc("mod.lang":1:10)
  dbg_var "acc" = %a1 @loc("mod.lang":2:5)
  dbg_var "acc" = %a2 @loc("mod.lang":3:5)
  dbg_var "vec" = %v arg 2 @loc("mod.lang":1:20)
  dbg_var "slot" = %s @loc("other.lang":4:5)

  entry:
    %s = stack_alloc 8, align 8 @loc("other.lang":4:5)
    %c1 = iconst i64 1
    %a1 = add %x, %c1 @loc("mod.lang":2:5)
    %a2 = add %a1, %c1 @loc("mod.lang":3:5)
    store i64 %s, %a2
    %out = load i64 %s
    ret %out @loc("mod.lang":5:5)
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let mut target = TargetSpec::cross("x86_64-unknown-linux-gnu");
        target.features.push("avx2".into());
        let opts = CompileOptions {
            module_name: "p4_mod".into(),
            opt_level: OptLevel::Speed,
            target,
            debug_info: true,
            lto: LtoMode::Thin,
            pgo: PgoMode::None,
            ..CompileOptions::default()
        };
        let ll = emit_llvm_ir_with_options(&m, &opts).unwrap();
        assert!(ll.contains("target datalayout = \"e-m:e-"), "{ll}");
        assert!(ll.contains("\"target-cpu\"=\"x86-64-v2\""), "{ll}");
        assert!(ll.contains("\"target-features\"=\"+avx2\""), "{ll}");
        assert!(
            ll.contains("DIFlagVector"),
            "vector DWARF type missing:\n{ll}"
        );
        assert!(
            ll.contains("#dbg_declare(") || ll.contains("@llvm.dbg.declare("),
            "stack_alloc should emit dbg_declare:\n{ll}"
        );
        assert!(
            ll.contains("filename: \"other.lang\""),
            "dv.loc.file missing:\n{ll}"
        );
        // Deduplicated `!DILocalVariable(name: "acc", ...)` must appear only once despite 2 bindings!
        assert_eq!(
            ll.matches("!DILocalVariable(name: \"acc\"").count(),
            1,
            "reassigned variable `acc` should share one !DILocalVariable:\n{ll}"
        );
        verify_llvm_ir(&ll)
            .expect("Phase 4 upgraded DWARF + datalayout + attrs must verify in clang");
    }

    #[test]
    fn phase5_per_function_alias_domains_and_simd_fcmp_int_vreduce() {
        let src = r#"
export fn @f1(%p: ptr, %q: ptr) -> u64 {
  entry:
    %a = load u64 %p [region=1]
    store u64 %q, %a [region=2]
    ret %a
}

export fn @f2(%p: ptr, %q: ptr) -> u64 {
  entry:
    %a = load u64 %p [region=1]
    store u64 %q, %a [region=2]
    ret %a
}

export fn @simd_new(%a: v4f64, %b: v4f64, %iv: v4i64, %bv: v16u8) -> (f64, i64, u8) {
  entry:
    %m = fcmp lt %a, %b
    %s = vselect %m, %a, %b
    %fs = vreduce_add %s
    %is = vreduce_add %iv
    %bs = vreduce_add %bv
    ret %fs, %is, %bs
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let ll = emit_llvm_ir(&m).unwrap();
        assert!(
            ll.contains("bedrock_regions_f1"),
            "missing f1 domain:\n{ll}"
        );
        assert!(
            ll.contains("bedrock_regions_f2"),
            "missing f2 domain:\n{ll}"
        );
        assert!(ll.contains("fcmp olt <4 x double>"), "{ll}");
        assert!(ll.contains("@llvm.vector.reduce.add.v4i64"), "{ll}");
        assert!(ll.contains("@llvm.vector.reduce.add.v16i8"), "{ll}");
        verify_llvm_ir(&ll)
            .expect("Phase 5 per-fn alias domains + SIMD fcmp/int vreduce must verify");
    }

    #[test]
    fn llvm_emits_align_inbounds_nsw_nuw_nounwind_noalias_prof_and_lifetimes() {
        let src = r#"
export fn @opt_hints(%dst: ptr noalias(nonnull, deref=16), %src: ptr noalias(readonly, nonnull), %idx: i64, %len: u64) -> i64 {
  entry:
    %tmp = stack_alloc 64, align 8
    %u = bitcast u64 %idx
    %oob = icmp uge %u, %len
    trap_if %oob, "oob"
    %c1 = iconst i64 1
    %c8 = iconst u64 8
    %inc = add nsw %idx, %c1
    %off = mul nuw %u, %c8
    %p = ptr_add inbounds %src, %off
    %v = load i64 %p [readonly, align=8]
    store i64 %tmp, %v [align=8]
    %v2 = load i64 %tmp [align=8]
    store i64 %dst, %v2 [align=8]
    %res = add nsw %v2, %inc
    ret %res
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let ll = emit_llvm_ir(&m).unwrap();
        assert!(ll.contains("noalias nonnull dereferenceable(16)"), "{ll}");
        assert!(ll.contains("noalias readonly nonnull"), "{ll}");
        assert!(ll.contains(") nounwind #0 {"), "{ll}");
        assert!(ll.contains("noreturn cold nounwind"), "{ll}");
        assert!(
            ll.contains("call void @llvm.lifetime.start.p0(i64 64,"),
            "{ll}"
        );
        assert!(
            ll.contains("call void @llvm.lifetime.end.p0(i64 64,"),
            "{ll}"
        );
        assert!(ll.contains("add nsw i64"), "{ll}");
        assert!(ll.contains("mul nuw i64"), "{ll}");
        assert!(ll.contains("getelementptr inbounds i8,"), "{ll}");
        assert!(ll.contains(", align 8"), "{ll}");
        assert!(ll.contains(", !prof !1"), "{ll}");
        assert!(
            ll.contains("!1 = !{!\"branch_weights\", i32 1, i32 2000}"),
            "{ll}"
        );
        verify_llvm_ir(&ll)
            .expect("optimization-annotated LLVM IR must pass clang -O0 and -O3 verifier");
    }

    #[test]
    fn llvm_emitter_bf16_uses_native_bfloat_widen_and_inline_trunc() {
        let src = r#"
export fn @bf16_all(%p: ptr, %x: f32) -> f32 {
  entry:
    %sb = f32_to_bf16 %x
    %sf = bf16_to_f32 %sb

    %b8 = load v16u8 %p
    %f8a = bf16_to_f32 %b8
    %u8 = f32_to_bf16 %f8a
    %f8b = bf16_to_f32 %u8
    %s8 = vreduce_add fast %f8b

    %b16 = load v32u8 %p
    %f16a = bf16_to_f32 %b16
    %u16 = f32_to_bf16 %f16a
    %f16b = bf16_to_f32 %u16
    %s16 = vreduce_add fast %f16b

    %sum0 = fadd fast %sf, %s8
    %sum1 = fadd fast %sum0, %s16
    ret %sum1
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let ll = emit_llvm_ir(&m).unwrap();
        assert!(
            !ll.contains("__bedrock_f32_to_bf16"),
            "f32_to_bf16 must be emitted inline:\n{ll}"
        );
        assert!(ll.contains("bitcast i16"), "{ll}");
        assert!(ll.contains("fpext bfloat"), "{ll}");
        assert!(
            ll.contains("bitcast <16 x i8>") && ll.contains("to <8 x bfloat>"),
            "{ll}"
        );
        assert!(
            ll.contains("bitcast <8 x i16>") && ll.contains("fpext <8 x bfloat>"),
            "{ll}"
        );
        assert!(
            ll.contains("bitcast <32 x i8>") && ll.contains("to <16 x bfloat>"),
            "{ll}"
        );
        assert!(ll.contains("fpext <16 x bfloat>"), "{ll}");
        assert!(
            ll.contains("trunc <8 x i32>") && ll.contains("to <8 x i16>"),
            "{ll}"
        );
        assert!(
            ll.contains("trunc <16 x i32>") && ll.contains("to <16 x i16>"),
            "{ll}"
        );
        verify_llvm_ir(&ll).expect("bf16 LLVM IR must pass clang -O0 and -O3 verifier");
    }

    #[test]
    fn llvm_emits_purity_range_nonnull_assume_tbaa_loop_fmf_and_inline_asm() {
        let src = r#"
tbaa @root
tbaa @int : @root
tbaa @f64 : @root

extern fn @ext_pure(i64 noundef) -> i64 [pure, willreturn, speculatable, noundef]
extern fn @ext_argmem(ptr noalias(readonly, nonnull)) -> i32 [argmem_read, willreturn]

export fn @full_opt_ir(%p: ptr noalias(nonnull), %q: ptr noalias(nonnull), %n: u64 noundef) -> f64 [argmem_readwrite, willreturn, noundef] {
  entry:
    %z = iconst u64 0
    %pos = icmp ugt %n, %z
    assume %pos
    %pp = load ptr %p [align=8, nonnull, tbaa=@root]
    %tag = load u8 %pp [align=1, range=0..3, tbaa=@int]
    asm sideeffect "", "~{memory}" ()
    %init = fconst f64 0.0
    %one = iconst u64 1
    br hdr(%z, %init)

  hdr(%i: u64, %acc: f64):
    %cond = icmp ult %i, %n
    br_if %cond, body(), done(%acc)

  body:
    %c8 = iconst u64 8
    %off = mul nuw %i, %c8
    %ep = ptr_add inbounds %q, %off
    %v = load f64 %ep [align=8, tbaa=@f64]
    %sq = fsqrt nnan ninf %v
    %acc2 = fadd reassoc contract %acc, %sq
    store f64 %ep, %acc2 [align=8, tbaa=@f64]
    %i2 = add nuw %i, %one
    br hdr(%i2, %acc2) [loop(vectorize, vectorize_width=4, interleave=2, unroll=4, parallel)]

  done(%res: f64):
    ret %res
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let ll = emit_llvm_ir(&m).unwrap();

        assert!(
            ll.contains(
                "declare noundef i64 @ext_pure(i64 noundef) memory(none) willreturn speculatable"
            ),
            "{ll}"
        );
        assert!(
            ll.contains(
                "declare i32 @ext_argmem(ptr noalias readonly nonnull) memory(argmem: read) willreturn"
            ),
            "{ll}"
        );
        assert!(
            ll.contains("define noundef double @full_opt_ir(")
                && ll.contains("nounwind memory(argmem: readwrite) willreturn"),
            "{ll}"
        );
        assert!(ll.contains("call void @llvm.assume(i1 "), "{ll}");
        assert!(ll.contains(", !nonnull !0"), "{ll}");
        assert!(ll.contains(", !range !"), "{ll}");
        assert!(ll.contains("!{i8 0, i8 3}"), "{ll}");
        assert!(ll.contains(", !tbaa !"), "{ll}");
        assert!(ll.contains("!\"bedrock TBAA\""), "{ll}");
        assert!(ll.contains(", !llvm.access.group !"), "{ll}");
        assert!(
            ll.contains("!\"llvm.loop.vectorize.enable\", i1 true"),
            "{ll}"
        );
        assert!(ll.contains("!\"llvm.loop.vectorize.width\", i32 4"), "{ll}");
        assert!(
            ll.contains("!\"llvm.loop.interleave.count\", i32 2"),
            "{ll}"
        );
        assert!(ll.contains("!\"llvm.loop.unroll.count\", i32 4"), "{ll}");
        assert!(ll.contains("!\"llvm.loop.parallel_accesses\""), "{ll}");
        assert!(ll.contains("call nnan ninf double @llvm.sqrt.f64"), "{ll}");
        assert!(ll.contains("fadd contract reassoc double"), "{ll}");
        assert!(
            ll.contains("call void asm sideeffect \"\", \"~{memory}\"()"),
            "{ll}"
        );

        verify_llvm_ir(&ll).expect("all new optimization LLVM IR must pass clang -O0 and -O3");
    }

    #[test]
    fn llvm_emits_scalable_vectors_for_aarch64_sve_and_full_lto_bitcode() {
        let src = r#"
export fn @sve_dot(%x: f32, %y: f32, %k: i32) -> (f32, i32, u64) [pure, willreturn] {
  entry:
    %vs = vscale u64
    %va = vsplat nxv4f32 %x
    %vb = vsplat nxv4f32 %y
    %vc = fma reassoc contract %va, %vb, %va
    %mask = fcmp nnan gt %vc, %vb
    %sel = vselect %mask, %vc, %vb
    %fsum = vreduce_add reassoc %sel
    %vi = vsplat nxv4i32 %k
    %isum = vreduce_add %vi
    ret %fsum, %isum, %vs
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();

        let mut sve_target = TargetSpec::cross("aarch64-unknown-linux-gnu");
        sve_target.features.push("sve".into());
        let sve_opts = CompileOptions {
            module_name: "sve_mod".into(),
            opt_level: OptLevel::Speed,
            target: sve_target,
            debug_info: false,
            lto: LtoMode::None,
            pgo: PgoMode::None,
            ..CompileOptions::default()
        };
        let ll = emit_llvm_ir_with_options(&m, &sve_opts).unwrap();
        assert!(ll.contains("call i64 @llvm.vscale.i64()"), "{ll}");
        assert!(ll.contains("<vscale x 4 x float>"), "{ll}");
        assert!(ll.contains("@llvm.fma.nxv4f32"), "{ll}");
        assert!(ll.contains("@llvm.vector.reduce.fadd.nxv4f32"), "{ll}");
        assert!(ll.contains("@llvm.vector.reduce.add.nxv4i32"), "{ll}");

        let arm_obj = LlvmBackend::new().compile(&m, &sve_opts).unwrap();
        assert_eq!(&arm_obj.bytes[0..4], b"\x7fELF", "must be ELF object");
        let e_machine = u16::from_le_bytes([arm_obj.bytes[18], arm_obj.bytes[19]]);
        assert_eq!(e_machine, 183, "expected EM_AARCH64 (183), got {e_machine}");

        // Full LTO bitcode emission
        let simple =
            parse_module("export fn @id(%x: i64) -> i64 {\n entry:\n ret %x\n}\n").unwrap();
        let full_lto_opts = CompileOptions {
            module_name: "full_lto_mod".into(),
            opt_level: OptLevel::Speed,
            target: TargetSpec::portable_host(),
            debug_info: false,
            lto: LtoMode::Full,
            pgo: PgoMode::None,
            ..CompileOptions::default()
        };
        let lto_obj = LlvmBackend::new().compile(&simple, &full_lto_opts).unwrap();
        assert!(
            is_llvm_bitcode(&lto_obj.bytes),
            "Full LTO object should start with LLVM bitcode magic"
        );
    }

    #[test]
    fn llvm_emits_inline_cold_attrs_and_custom_trap_handler() {
        let src = r#"
extern fn @ext_panic(ptr, u64, ptr, u64, u32, u32) -> void [noinline, cold]

trap_handler @ext_panic

fn @hot_fn(%x: i64) -> i64 [pure, willreturn, alwaysinline] {
  entry:
    ret %x
}

fn @cold_fn(%x: i64) -> i64 [noinline, cold] {
  entry:
    %z = iconst i64 0
    %bad = icmp slt %x, %z
    trap_if %bad, "negative input" @loc("math.ml":19:3)
    ret %x
}

export fn @run(%x: i64) -> i64 {
  entry:
    %a = call @hot_fn(%x)
    %b = call @cold_fn(%a)
    ret %b
}
"#;
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let ll = emit_llvm_ir(&m).unwrap();

        assert!(
            ll.contains("declare void @ext_panic(ptr, i64, ptr, i64, i32, i32) noinline cold"),
            "{ll}"
        );
        assert!(ll.contains("alwaysinline"), "{ll}");
        assert!(ll.contains("noinline cold"), "{ll}");
        assert!(
            ll.contains("define internal void @__bedrock_trap(ptr %msg, i64 %msg_len, ptr %file, i64 %file_len, i32 %line, i32 %col) noreturn cold nounwind"),
            "{ll}"
        );
        assert!(
            ll.contains("call void @ext_panic(ptr %msg, i64 %msg_len, ptr %file, i64 %file_len, i32 %line, i32 %col)"),
            "{ll}"
        );
        assert!(ll.contains("call void @llvm.trap()"), "{ll}");
        assert!(
            !ll.contains("declare i64 @write(") && !ll.contains("declare void @_exit("),
            "custom trap_handler must not emit default POSIX write/_exit:\n{ll}"
        );
        assert!(ll.contains("c\"negative input\\00\""), "{ll}");
        assert!(ll.contains("c\"math.ml\\00\""), "{ll}");
        assert!(ll.contains("i32 19, i32 3)"), "{ll}");

        verify_llvm_ir(&ll).expect("inline/cold + custom trap_handler LLVM IR must verify");
    }
}

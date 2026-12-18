use std::collections::{BTreeSet, HashMap, HashSet};
use std::env;
use std::ffi::OsString;
use std::fmt::{self, Write};
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

use bedrock_ir::{
    AtomicRmwOp, BlockId, Callee, CfgInfo, DataDecl, DataInit, DataLinkage, DataRelocTarget,
    DebugTypeId, DebugTypeKind, DebugTypeRef, DebugVar, FastMathFlags, FcmpOp, FloatBinOp,
    FloatUnaryOp, FnAttrs, FnLinkage, Function, HalfConvertOp, IcmpOp, InlineHint, Inst, IntBinOp,
    MemAttrs, MemOrder, MemoryEffect, Module, OverflowOp, ParamAttr, SourceLoc, TbaaTypeId, Term,
    Type, UnrollHint, ValueId,
};

use crate::{
    sanitize_filename_component, validate_c_symbol, validate_target_spec, Backend, BackendError,
    CompileOptions, CompiledObject, LtoMode, PgoMode, TempDir,
};

/// Release AOT backend that emits modern opaque-pointer LLVM IR (`.ll`) with
/// `!alias.scope`/`!noalias`, `musttail`, multi-value returns, floats, and SIMD ops,
/// then compiles via `clang`.
#[derive(Default, Debug)]
pub struct LlvmBackend;

impl LlvmBackend {
    pub fn new() -> Self {
        Self
    }

    /// Compiles pre-emitted LLVM IR text (`.ll`) directly to a native object (or ThinLTO bitcode)
    /// without re-emitting `.ll` from `Module`.
    pub fn compile_ll_text(
        &self,
        ll_text: &str,
        opts: &CompileOptions,
    ) -> Result<CompiledObject, BackendError> {
        validate_target_spec(&opts.target)?;
        let clang = find_clang().ok_or_else(|| {
            BackendError::ToolMissing(
                "LLVM backend requires `clang` on PATH (or set BEDROCK_CLANG).".into(),
            )
        })?;

        let temp_dir = TempDir::new("llvm").map_err(|e| BackendError::Emit(e.to_string()))?;
        let safe_name = sanitize_filename_component(&opts.module_name);
        let ll_path = temp_dir.path().join(format!("{safe_name}.ll"));
        let obj_path = temp_dir.path().join(format!("{safe_name}.o"));

        fs::write(&ll_path, ll_text).map_err(|e| BackendError::Emit(e.to_string()))?;

        let opt_flag = opts.opt_level.clang_flag();

        let mut cmd = Command::new(&clang);
        cmd.args([opt_flag, "-fPIC", "-Wno-override-module", "-c", "-x", "ir"]);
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
        cmd.arg(&ll_path).arg("-o").arg(&obj_path);

        let output = cmd
            .output()
            .map_err(|e| BackendError::Emit(format!("failed to invoke `{clang}`: {e}")))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(BackendError::Emit(format!(
                "`{clang}` failed compiling LLVM IR:\n{stderr}"
            )));
        }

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
static CACHED_CLANG_VERSION: OnceLock<Option<String>> = OnceLock::new();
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

/// Returns the first line of `<clang> --version` for cache keying and LLVM version detection.
pub fn clang_version_string() -> Option<String> {
    if let Ok(explicit) = env::var("BEDROCK_CLANG") {
        if !explicit.is_empty() {
            return query_clang_version(&explicit);
        }
    }
    CACHED_CLANG_VERSION
        .get_or_init(|| find_clang().and_then(|c| query_clang_version(&c)))
        .clone()
}

fn query_clang_version(clang: &str) -> Option<String> {
    let out = Command::new(clang).arg("--version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines().next().map(|l| l.trim().to_string())
}

/// Parses the major LLVM/clang version from `clang_version_string()`, if detectable.
pub fn clang_major_version() -> Option<u32> {
    let line = clang_version_string()?;
    let after = line.split("version ").nth(1)?;
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u32>().ok()
}

fn use_dbg_record_syntax() -> bool {
    let Some(line) = clang_version_string() else {
        return true;
    };
    let Some(major) = clang_major_version() else {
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

fn format_trap_line(message: &str, loc: Option<&SourceLoc>) -> String {
    let m = if message.is_empty() { "trap" } else { message };
    if let Some(l) = loc {
        if !l.file.is_empty() && l.line > 0 {
            return format!("[bedrock trap] {}:{}:{}: {m}\n", l.file, l.line, l.col);
        }
    }
    format!("[bedrock trap] {m}\n")
}

fn write_ll_cbytes(bytes: &[u8], out: &mut String) {
    for &b in bytes {
        if (0x20..=0x7e).contains(&b) && b != b'"' && b != b'\\' {
            out.push(b as char);
        } else {
            write!(out, "\\{b:02X}").unwrap();
        }
    }
}

fn escape_md_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if (0x20..=0x7e).contains(&b) && b != b'"' && b != b'\\' {
            out.push(b as char);
        } else {
            write!(out, "\\{b:02X}").unwrap();
        }
    }
    out
}

fn split_dir_file(path: &str) -> (String, String) {
    let p = Path::new(path);
    let fname = p
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(path)
        .to_string();
    let dir = p
        .parent()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(".")
        .to_string();
    (dir, fname)
}

struct DwarfBuilder {
    next_md: usize,
    md_lines: Vec<String>,
    cu_id: usize,
    default_file_id: usize,
    subroutine_ty_id: usize,
    dwarf_ver_id: usize,
    dbg_info_ver_id: usize,
    files: HashMap<(String, String), usize>,
    types: HashMap<Type, usize>,
    debug_types: HashMap<DebugTypeId, usize>,
    file_blocks: HashMap<(usize, usize), usize>,
    locations: HashMap<(usize, u32, u32), usize>,
    local_vars: HashMap<(usize, String, Option<u32>, usize), usize>,
}

impl DwarfBuilder {
    fn new(start_md: usize, primary_file: &str, optimized: bool) -> Self {
        let mut b = Self {
            next_md: start_md,
            md_lines: Vec::new(),
            cu_id: 0,
            default_file_id: 0,
            subroutine_ty_id: 0,
            dwarf_ver_id: 0,
            dbg_info_ver_id: 0,
            files: HashMap::new(),
            types: HashMap::new(),
            debug_types: HashMap::new(),
            file_blocks: HashMap::new(),
            locations: HashMap::new(),
            local_vars: HashMap::new(),
        };
        let default_file_id = b.intern_file(primary_file);
        b.default_file_id = default_file_id;
        let cu_id = b.alloc_md(format!(
            "distinct !DICompileUnit(language: DW_LANG_C99, file: !{default_file_id}, producer: \"bedrock\", isOptimized: {}, runtimeVersion: 0, emissionKind: FullDebug)",
            if optimized { "true" } else { "false" }
        ));
        b.cu_id = cu_id;
        b.dwarf_ver_id = b.alloc_md("!{i32 7, !\"Dwarf Version\", i32 4}".to_string());
        b.dbg_info_ver_id = b.alloc_md("!{i32 2, !\"Debug Info Version\", i32 3}".to_string());
        let empty_types = b.alloc_md("!{null}".to_string());
        b.subroutine_ty_id = b.alloc_md(format!("!DISubroutineType(types: !{empty_types})"));
        b
    }

    fn alloc_md(&mut self, rhs: String) -> usize {
        let id = self.next_md;
        self.next_md += 1;
        self.md_lines.push(format!("!{id} = {rhs}"));
        id
    }

    fn reserve_md(&mut self) -> usize {
        let id = self.next_md;
        self.next_md += 1;
        id
    }

    fn define_md(&mut self, id: usize, rhs: String) {
        self.md_lines.push(format!("!{id} = {rhs}"));
    }

    fn intern_file(&mut self, path: &str) -> usize {
        let key = split_dir_file(path);
        if let Some(&id) = self.files.get(&key) {
            return id;
        }
        let f_esc = escape_md_str(&key.1);
        let d_esc = escape_md_str(&key.0);
        let id = self.alloc_md(format!(
            "!DIFile(filename: \"{f_esc}\", directory: \"{d_esc}\")"
        ));
        self.files.insert(key, id);
        id
    }

    fn intern_type(&mut self, ty: Type) -> Option<usize> {
        if let Some(&id) = self.types.get(&ty) {
            return Some(id);
        }
        let rhs = match ty {
            Type::Bool => {
                "!DIBasicType(name: \"bool\", size: 8, encoding: DW_ATE_boolean)".to_string()
            }
            Type::I8 => "!DIBasicType(name: \"i8\", size: 8, encoding: DW_ATE_signed)".to_string(),
            Type::U8 => {
                "!DIBasicType(name: \"u8\", size: 8, encoding: DW_ATE_unsigned)".to_string()
            }
            Type::I16 => {
                "!DIBasicType(name: \"i16\", size: 16, encoding: DW_ATE_signed)".to_string()
            }
            Type::U16 => {
                "!DIBasicType(name: \"u16\", size: 16, encoding: DW_ATE_unsigned)".to_string()
            }
            Type::I32 => {
                "!DIBasicType(name: \"i32\", size: 32, encoding: DW_ATE_signed)".to_string()
            }
            Type::U32 => {
                "!DIBasicType(name: \"u32\", size: 32, encoding: DW_ATE_unsigned)".to_string()
            }
            Type::I64 => {
                "!DIBasicType(name: \"i64\", size: 64, encoding: DW_ATE_signed)".to_string()
            }
            Type::U64 => {
                "!DIBasicType(name: \"u64\", size: 64, encoding: DW_ATE_unsigned)".to_string()
            }
            Type::I128 => {
                "!DIBasicType(name: \"i128\", size: 128, encoding: DW_ATE_signed)".to_string()
            }
            Type::U128 => {
                "!DIBasicType(name: \"u128\", size: 128, encoding: DW_ATE_unsigned)".to_string()
            }
            Type::F32 => {
                "!DIBasicType(name: \"f32\", size: 32, encoding: DW_ATE_float)".to_string()
            }
            Type::F64 => {
                "!DIBasicType(name: \"f64\", size: 64, encoding: DW_ATE_float)".to_string()
            }
            Type::Ptr => {
                "!DIDerivedType(tag: DW_TAG_pointer_type, baseType: null, size: 64)".to_string()
            }
            other if other.is_fixed_vec() => {
                let elem = other.vec_elem()?;
                let lanes = other.vec_lanes()?;
                let bits = other.byte_size()? * 8;
                let elem_id = self.intern_type(elem)?;
                let subrange = self.alloc_md(format!("!DISubrange(count: {lanes})"));
                let elems = self.alloc_md(format!("!{{!{subrange}}}"));
                let id = self.alloc_md(format!(
                    "!DICompositeType(tag: DW_TAG_array_type, baseType: !{elem_id}, size: {bits}, flags: DIFlagVector, elements: !{elems})"
                ));
                self.types.insert(ty, id);
                return Some(id);
            }
            _ => return None,
        };
        let id = self.alloc_md(rhs);
        self.types.insert(ty, id);
        Some(id)
    }

    fn debug_type_ref_size_bits(module: &Module, r: &DebugTypeRef) -> u64 {
        match r {
            DebugTypeRef::Primitive(ty) => u64::from(ty.byte_size().unwrap_or(0)) * 8,
            DebugTypeRef::Named(tid) => match module.debug_type(*tid).map(|d| &d.kind) {
                Some(
                    DebugTypeKind::Struct { size_bytes, .. }
                    | DebugTypeKind::Union { size_bytes, .. }
                    | DebugTypeKind::Array { size_bytes, .. },
                ) => u64::from(*size_bytes) * 8,
                Some(DebugTypeKind::Pointer { .. }) => 64,
                None => 0,
            },
        }
    }

    fn intern_debug_type_ref(&mut self, module: &Module, r: &DebugTypeRef) -> Option<usize> {
        match r {
            DebugTypeRef::Primitive(ty) => self.intern_type(*ty),
            DebugTypeRef::Named(tid) => self.intern_debug_type(module, *tid),
        }
    }

    fn intern_debug_type(&mut self, module: &Module, tid: DebugTypeId) -> Option<usize> {
        if let Some(&id) = self.debug_types.get(&tid) {
            return Some(id);
        }
        let decl = module.debug_type(tid)?;
        let n_esc = escape_md_str(&decl.name);
        match &decl.kind {
            DebugTypeKind::Struct {
                size_bytes,
                align_bytes,
                fields,
            }
            | DebugTypeKind::Union {
                size_bytes,
                align_bytes,
                fields,
            } => {
                let tag = if matches!(decl.kind, DebugTypeKind::Struct { .. }) {
                    "DW_TAG_structure_type"
                } else {
                    "DW_TAG_union_type"
                };
                // Reserve metadata ID before recursing on fields so self-referential pointer cycles resolve cleanly.
                let comp_id = self.reserve_md();
                self.debug_types.insert(tid, comp_id);
                let mut member_ids = Vec::with_capacity(fields.len());
                for f in fields {
                    let Some(fty_id) = self.intern_debug_type_ref(module, &f.ty) else {
                        continue;
                    };
                    let f_esc = escape_md_str(&f.name);
                    let f_bits = Self::debug_type_ref_size_bits(module, &f.ty);
                    let off_bits = u64::from(f.offset_bytes) * 8;
                    let mid = self.alloc_md(format!(
                        "!DIDerivedType(tag: DW_TAG_member, name: \"{f_esc}\", scope: !{comp_id}, file: !{}, baseType: !{fty_id}, size: {f_bits}, offset: {off_bits})",
                        self.default_file_id
                    ));
                    member_ids.push(format!("!{mid}"));
                }
                let elems_id = self.alloc_md(format!("!{{{}}}", member_ids.join(", ")));
                let size_bits = u64::from(*size_bytes) * 8;
                let align_bits = u64::from(*align_bytes) * 8;
                self.define_md(
                    comp_id,
                    format!(
                        "distinct !DICompositeType(tag: {tag}, name: \"{n_esc}\", file: !{}, size: {size_bits}, align: {align_bits}, elements: !{elems_id})",
                        self.default_file_id
                    ),
                );
                Some(comp_id)
            }
            DebugTypeKind::Array {
                elem,
                count,
                size_bytes,
                align_bytes,
            } => {
                let elem_id = self.intern_debug_type_ref(module, elem)?;
                let subrange = self.alloc_md(format!("!DISubrange(count: {count})"));
                let elems = self.alloc_md(format!("!{{!{subrange}}}"));
                let size_bits = u64::from(*size_bytes) * 8;
                let align_bits = u64::from(*align_bytes) * 8;
                let id = self.alloc_md(format!(
                    "!DICompositeType(tag: DW_TAG_array_type, baseType: !{elem_id}, size: {size_bits}, align: {align_bits}, elements: !{elems})"
                ));
                self.debug_types.insert(tid, id);
                Some(id)
            }
            DebugTypeKind::Pointer { pointee } => {
                let ptr_id = self.reserve_md();
                self.debug_types.insert(tid, ptr_id);
                let base_part = match self.intern_debug_type_ref(module, pointee) {
                    Some(pid) => format!("!{pid}"),
                    None => "null".to_string(),
                };
                self.define_md(
                    ptr_id,
                    format!(
                        "!DIDerivedType(tag: DW_TAG_pointer_type, baseType: {base_part}, size: 64)"
                    ),
                );
                Some(ptr_id)
            }
        }
    }

    fn build_subroutine_type(&mut self, module: &Module, func: &Function) -> usize {
        let mut type_entries: Vec<String> = Vec::with_capacity(1 + func.params.len());
        if func.rets.len() == 1 {
            if let Some(rt_id) = self.intern_type(func.rets[0]) {
                type_entries.push(format!("!{rt_id}"));
            } else {
                type_entries.push("null".to_string());
            }
        } else {
            type_entries.push("null".to_string());
        }
        for (idx, &p) in func.params.iter().enumerate() {
            let arg_no = (idx + 1) as u32;
            let override_tid = func
                .debug_vars
                .iter()
                .find(|dv| dv.arg_index == Some(arg_no) || dv.value == p)
                .and_then(|dv| dv.dbg_type);
            let pty_md = if let Some(tid) = override_tid {
                self.intern_debug_type(module, tid)
            } else {
                func.value_type(p).and_then(|ty| self.intern_type(ty))
            };
            if let Some(pid) = pty_md {
                type_entries.push(format!("!{pid}"));
            }
        }
        if type_entries.len() == 1 && type_entries[0] == "null" {
            return self.subroutine_ty_id;
        }
        let list_id = self.alloc_md(format!("!{{{}}}", type_entries.join(", ")));
        self.alloc_md(format!("!DISubroutineType(types: !{list_id})"))
    }

    fn add_subprogram(
        &mut self,
        module: &Module,
        func: &Function,
        is_local: bool,
    ) -> (usize, usize, u32) {
        let (file_id, line) = match func.source_loc.as_ref() {
            Some(l) if !l.file.is_empty() => (self.intern_file(&l.file), l.line.max(1)),
            Some(l) => (self.default_file_id, l.line.max(1)),
            None => (self.default_file_id, 1),
        };
        let sp_flags = if is_local {
            "DISPFlagLocalToUnit | DISPFlagDefinition"
        } else {
            "DISPFlagDefinition"
        };
        let sub_ty_id = self.build_subroutine_type(module, func);
        let n_esc = escape_md_str(&func.name);
        let sp_id = self.alloc_md(format!(
            "distinct !DISubprogram(name: \"{n_esc}\", scope: !{file_id}, file: !{file_id}, line: {line}, type: !{sub_ty_id}, scopeLine: {line}, spFlags: {sp_flags}, unit: !{})",
            self.cu_id
        ));
        (sp_id, file_id, line)
    }

    fn intern_loc(
        &mut self,
        sp_id: usize,
        sp_file_id: usize,
        loc: Option<&SourceLoc>,
        fallback_line: u32,
    ) -> usize {
        let (scope_id, line, col) = match loc {
            Some(l) => {
                let scope = if !l.file.is_empty() {
                    let fid = self.intern_file(&l.file);
                    if fid == sp_file_id {
                        sp_id
                    } else {
                        *self.file_blocks.entry((sp_id, fid)).or_insert_with(|| {
                            let id = self.next_md;
                            self.next_md += 1;
                            self.md_lines.push(format!(
                                "!{id} = !DILexicalBlockFile(scope: !{sp_id}, file: !{fid}, discriminator: 0)"
                            ));
                            id
                        })
                    }
                } else {
                    sp_id
                };
                (scope, l.line.max(1), l.col.min(u16::MAX as u32))
            }
            None => (sp_id, fallback_line.max(1), 1),
        };
        let key = (scope_id, line, col);
        if let Some(&id) = self.locations.get(&key) {
            return id;
        }
        let id = self.alloc_md(format!(
            "!DILocation(line: {line}, column: {col}, scope: !{scope_id})"
        ));
        self.locations.insert(key, id);
        id
    }

    fn add_local_var(
        &mut self,
        module: &Module,
        name: &str,
        arg_index: Option<u32>,
        sp_id: usize,
        file_id: usize,
        line: u32,
        ty: Type,
        dbg_type: Option<DebugTypeId>,
    ) -> Option<usize> {
        let ty_id = match dbg_type {
            Some(tid) => self.intern_debug_type(module, tid)?,
            None => self.intern_type(ty)?,
        };
        let key = (sp_id, name.to_string(), arg_index, ty_id);
        if let Some(&existing) = self.local_vars.get(&key) {
            return Some(existing);
        }
        let n_esc = escape_md_str(name);
        let arg_part = match arg_index {
            Some(idx) if idx > 0 && idx <= u16::MAX as u32 => format!(", arg: {idx}"),
            _ => String::new(),
        };
        let id = self.alloc_md(format!(
            "!DILocalVariable(name: \"{n_esc}\"{arg_part}, scope: !{sp_id}, file: !{file_id}, line: {}, type: !{ty_id})",
            line.max(1)
        ));
        self.local_vars.insert(key, id);
        Some(id)
    }

    fn finish_lines(self) -> Vec<String> {
        let mut lines = Vec::with_capacity(self.md_lines.len() + 2);
        lines.push(format!("!llvm.dbg.cu = !{{!{}}}", self.cu_id));
        lines.push(format!(
            "!llvm.module.flags = !{{!{}, !{}}}",
            self.dwarf_ver_id, self.dbg_info_ver_id
        ));
        lines.extend(self.md_lines);
        lines
    }
}

fn append_dbg_to_range(out: &mut String, start_len: usize, loc_id: usize) {
    if out.len() <= start_len {
        return;
    }
    let tail = out[start_len..].to_string();
    out.truncate(start_len);
    for line in tail.split_inclusive('\n') {
        let trimmed = line.trim_end_matches('\n');
        let skip = trimmed.is_empty()
            || trimmed.ends_with(':')
            || trimmed.starts_with("  #dbg_")
            || trimmed.starts_with("  switch ")
            || trimmed.starts_with("    ");
        if skip {
            out.push_str(line);
        } else {
            out.push_str(trimmed);
            write!(out, ", !dbg !{loc_id}").unwrap();
            if line.ends_with('\n') {
                out.push('\n');
            }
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
    let mut out = String::new();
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
        emit_ll_data_decl(module, d, &mut out);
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
    let trap_prof_md = if uses_trap {
        let id = next_md;
        next_md += 1;
        md_lines.push(format!("!{id} = !{{!\"branch_weights\", i32 1, i32 2000}}"));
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
                        if !range_md.contains_key(&key) {
                            let lt = ll_type(*ty)?;
                            let id = next_md;
                            next_md += 1;
                            let (lo_s, hi_s) = if *ty == Type::U128 {
                                (format!("{}", lo as u128), format!("{}", hi as u128))
                            } else {
                                (format!("{lo}"), format!("{hi}"))
                            };
                            md_lines.push(format!("!{id} = !{{{lt} {lo_s}, {lt} {hi_s}}}"));
                            range_md.insert(key, id);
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

    let use_dbg_records = use_dbg_record_syntax();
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
    if !module.externs.is_empty() || !intrinsics.is_empty() || uses_trap {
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
            use_dbg_records,
            has_target_attr_group,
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

fn ll_overflow_name(op: OverflowOp) -> &'static str {
    match op {
        OverflowOp::Sadd => "sadd",
        OverflowOp::Uadd => "uadd",
        OverflowOp::Ssub => "ssub",
        OverflowOp::Usub => "usub",
        OverflowOp::Smul => "smul",
        OverflowOp::Umul => "umul",
    }
}

fn ll_float_intrinsic_suffix(ty: Type) -> &'static str {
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

fn ll_int_vec_intrinsic_suffix(ty: Type) -> &'static str {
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

fn ll_mem_order(order: MemOrder) -> &'static str {
    match order {
        MemOrder::Relaxed => "monotonic",
        MemOrder::Acquire => "acquire",
        MemOrder::Release => "release",
        MemOrder::AcqRel => "acq_rel",
        MemOrder::SeqCst => "seq_cst",
    }
}

fn ll_atomic_rmw_op(op: AtomicRmwOp) -> &'static str {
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

fn format_ll_param_attrs(ty: Type, attr: Option<ParamAttr>, out: &mut String) {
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
            nonnull,
            dereferenceable,
        }) => {
            out.push_str(" noalias");
            if readonly {
                out.push_str(" readonly");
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

fn format_ll_fn_attrs(attrs: FnAttrs, out: &mut String) {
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

fn ll_fmf_prefix(fmf: FastMathFlags) -> String {
    if fmf.is_empty() {
        String::new()
    } else {
        format!("{} ", fmf.format_tokens())
    }
}

fn ll_fmf_infix(fmf: FastMathFlags) -> String {
    if fmf.is_empty() {
        String::new()
    } else {
        format!(" {}", fmf.format_tokens())
    }
}

fn ll_ret_attr(rets: &[Type], ret_noundef: bool) -> String {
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

fn emit_ll_dbg_value(
    out: &mut String,
    use_dbg_records: bool,
    ll_ty: &str,
    val: ValueId,
    var_id: usize,
    vloc: usize,
) {
    if use_dbg_records {
        writeln!(
            out,
            "  #dbg_value({ll_ty} {}, !{var_id}, !DIExpression(), !{vloc})",
            ll_val(val)
        )
        .unwrap();
    } else {
        writeln!(
            out,
            "  call void @llvm.dbg.value(metadata {ll_ty} {}, metadata !{var_id}, metadata !DIExpression()), !dbg !{vloc}",
            ll_val(val)
        )
        .unwrap();
    }
}

fn emit_ll_dbg_declare(
    out: &mut String,
    use_dbg_records: bool,
    val: ValueId,
    var_id: usize,
    vloc: usize,
) {
    if use_dbg_records {
        writeln!(
            out,
            "  #dbg_declare(ptr {}, !{var_id}, !DIExpression(), !{vloc})",
            ll_val(val)
        )
        .unwrap();
    } else {
        writeln!(
            out,
            "  call void @llvm.dbg.declare(metadata ptr {}, metadata !{var_id}, metadata !DIExpression()), !dbg !{vloc}",
            ll_val(val)
        )
        .unwrap();
    }
}

fn emit_ll_data_decl(module: &Module, d: &DataDecl, out: &mut String) {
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
            "@{} = {linkage}{tls}{kind} [1 x i8] zeroinitializer, align {align}",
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
                    "@{} = {linkage}{tls}{kind} [{} x i8] c\"",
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
                    "@{} = {linkage}{tls}{kind} [{n} x i8] zeroinitializer, align {align}",
                    d.symbol
                )
                .unwrap();
                return;
            }
            DataInit::SymAddr { target, addend } => {
                let expr = format_ll_reloc_expr(module, *target, *addend);
                writeln!(
                    out,
                    "@{} = {linkage}{tls}{kind} ptr {expr}, align {align}",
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
        "@{} = {linkage}{tls}{kind} <{{ {} }}> <{{ {} }}>, align {align}",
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

fn ll_type(ty: Type) -> Result<&'static str, BackendError> {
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

fn ll_ret_type(rets: &[Type]) -> Result<String, BackendError> {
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
struct LlVal(ValueId);

impl fmt::Display for LlVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%v{}", self.0 .0)
    }
}

fn ll_val(v: ValueId) -> LlVal {
    LlVal(v)
}

fn ll_block(func: &Function, bi: usize) -> String {
    format!("bb{bi}_{}", func.blocks[bi].name)
}

struct LlCalleeInfo<'a> {
    sym: String,
    is_tail: bool,
    rets: &'a [Type],
    ret_noundef: bool,
    fixed_params: Option<&'a [Type]>,
    param_attrs: &'a [Option<ParamAttr>],
    variadic: bool,
}

fn ll_callee_info(module: &Module, callee: Callee) -> LlCalleeInfo<'_> {
    match callee {
        Callee::Extern(id) => {
            let e = &module.externs[id.0 as usize];
            LlCalleeInfo {
                sym: e.symbol.clone(),
                is_tail: false,
                rets: e.rets.as_slice(),
                ret_noundef: e.attrs.ret_noundef,
                fixed_params: Some(e.params.as_slice()),
                param_attrs: e.param_attrs.as_slice(),
                variadic: e.variadic,
            }
        }
        Callee::Func(id) => {
            let f = &module.functions[id.0 as usize];
            LlCalleeInfo {
                sym: f.linker_symbol(),
                is_tail: f.is_tail,
                rets: f.rets.as_slice(),
                ret_noundef: f.attrs.ret_noundef,
                fixed_params: None,
                param_attrs: f.param_attrs.as_slice(),
                variadic: false,
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn format_ll_mem_md(
    ty: Type,
    attrs: MemAttrs,
    is_load: bool,
    scope_list_md: &HashMap<u32, usize>,
    noalias_list_md: &HashMap<u32, usize>,
    tbaa_access_md: &HashMap<TbaaTypeId, usize>,
    tbaa_const_access_md: &HashMap<TbaaTypeId, usize>,
    range_md: &HashMap<(Type, i128, i128), usize>,
    access_group_md: Option<usize>,
) -> String {
    let mut s = String::new();
    if let Some(r) = attrs.alias_region {
        if let Some(&lid) = scope_list_md.get(&r) {
            write!(s, ", !alias.scope !{lid}").unwrap();
        }
        if let Some(&nid) = noalias_list_md.get(&r) {
            write!(s, ", !noalias !{nid}").unwrap();
        }
    }
    if let Some(tid) = attrs.tbaa {
        let map = if is_load && attrs.readonly {
            tbaa_const_access_md
        } else {
            tbaa_access_md
        };
        if let Some(&md) = map.get(&tid) {
            write!(s, ", !tbaa !{md}").unwrap();
        }
    }
    if is_load && attrs.readonly && !attrs.volatile {
        s.push_str(", !invariant.load !0");
    }
    if is_load && attrs.nonnull {
        s.push_str(", !nonnull !0");
    }
    if is_load {
        if let Some((lo, hi)) = attrs.range {
            if let Some(&rmd) = range_md.get(&(ty, lo, hi)) {
                write!(s, ", !range !{rmd}").unwrap();
            }
        }
    }
    if let Some(gid) = access_group_md {
        write!(s, ", !llvm.access.group !{gid}").unwrap();
    }
    s
}

fn emit_ll_trap_call(
    message: &str,
    loc: Option<&SourceLoc>,
    custom_trap_handler: bool,
    trap_strings: &HashMap<String, (String, usize)>,
    trap_helper_sym: &str,
    out: &mut String,
) {
    if custom_trap_handler {
        let (msg_sym, msg_len) = &trap_strings[message];
        let (file, line, col) = match loc {
            Some(l) => (l.file.as_str(), l.line, l.col),
            None => ("", 0, 0),
        };
        let (file_sym, file_len) = &trap_strings[file];
        writeln!(
            out,
            "  call void @{trap_helper_sym}(ptr {msg_sym}, i64 {msg_len}, ptr {file_sym}, i64 {file_len}, i32 {line}, i32 {col})"
        )
        .unwrap();
        writeln!(out, "  unreachable").unwrap();
    } else {
        let key = format_trap_line(message, loc);
        let (sym, len) = &trap_strings[&key];
        writeln!(out, "  call void @{trap_helper_sym}(ptr {sym}, i64 {len})").unwrap();
        writeln!(out, "  unreachable").unwrap();
    }
}

#[allow(clippy::too_many_arguments)]
fn ll_i32_const(lanes: usize, val: u32) -> String {
    if lanes == 1 {
        val.to_string()
    } else {
        let mut s = String::from("<");
        for i in 0..lanes {
            if i > 0 {
                s.push_str(", ");
            }
            write!(s, "i32 {val}").unwrap();
        }
        s.push('>');
        s
    }
}

fn emit_f32_to_bf16_inline(
    out: &mut String,
    next_tmp: &mut impl FnMut() -> String,
    src_val: impl std::fmt::Display,
    dst_val: impl std::fmt::Display,
    lanes: usize,
    pack_as_bytes: bool,
) {
    let (flt_ty, i32_ty, i1_ty, i16_ty) = if lanes == 1 {
        (
            "float".to_string(),
            "i32".to_string(),
            "i1".to_string(),
            "i16".to_string(),
        )
    } else {
        (
            format!("<{lanes} x float>"),
            format!("<{lanes} x i32>"),
            format!("<{lanes} x i1>"),
            format!("<{lanes} x i16>"),
        )
    };
    let bits = next_tmp();
    let abs = next_tmp();
    let is_nan = next_tmp();
    let shr = next_tmp();
    let nan_bits = next_tmp();
    let lsb = next_tmp();
    let bias = next_tmp();
    let rounded = next_tmp();
    let rshr = next_tmp();
    let sel = next_tmp();

    let c_abs = ll_i32_const(lanes, 0x7fff_ffff);
    let c_inf = ll_i32_const(lanes, 0x7f80_0000);
    let c_16 = ll_i32_const(lanes, 16);
    let c_qnan = ll_i32_const(lanes, 64);
    let c_1 = ll_i32_const(lanes, 1);
    let c_bias = ll_i32_const(lanes, 0x7fff);

    writeln!(out, "  {bits} = bitcast {flt_ty} {src_val} to {i32_ty}").unwrap();
    writeln!(out, "  {abs} = and {i32_ty} {bits}, {c_abs}").unwrap();
    writeln!(out, "  {is_nan} = icmp ugt {i32_ty} {abs}, {c_inf}").unwrap();
    writeln!(out, "  {shr} = lshr {i32_ty} {bits}, {c_16}").unwrap();
    writeln!(out, "  {nan_bits} = or {i32_ty} {shr}, {c_qnan}").unwrap();
    writeln!(out, "  {lsb} = and {i32_ty} {shr}, {c_1}").unwrap();
    writeln!(out, "  {bias} = add {i32_ty} {lsb}, {c_bias}").unwrap();
    writeln!(out, "  {rounded} = add {i32_ty} {bits}, {bias}").unwrap();
    writeln!(out, "  {rshr} = lshr {i32_ty} {rounded}, {c_16}").unwrap();
    writeln!(
        out,
        "  {sel} = select {i1_ty} {is_nan}, {i32_ty} {nan_bits}, {i32_ty} {rshr}"
    )
    .unwrap();
    if pack_as_bytes {
        let trunc = next_tmp();
        let byte_lanes = lanes * 2;
        writeln!(out, "  {trunc} = trunc {i32_ty} {sel} to {i16_ty}").unwrap();
        writeln!(
            out,
            "  {dst_val} = bitcast {i16_ty} {trunc} to <{byte_lanes} x i8>"
        )
        .unwrap();
    } else {
        writeln!(out, "  {dst_val} = trunc {i32_ty} {sel} to {i16_ty}").unwrap();
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_llvm_function(
    module: &Module,
    func: &Function,
    scope_list_md: &HashMap<u32, usize>,
    noalias_list_md: &HashMap<u32, usize>,
    tbaa_access_md: &HashMap<TbaaTypeId, usize>,
    tbaa_const_access_md: &HashMap<TbaaTypeId, usize>,
    range_md: &HashMap<(Type, i128, i128), usize>,
    loop_md_map: &HashMap<usize, usize>,
    block_access_group_md: &HashMap<usize, usize>,
    trap_strings: &HashMap<String, (String, usize)>,
    trap_helper_sym: &str,
    trap_prof_md: Option<usize>,
    use_dbg_records: bool,
    has_target_attr_group: bool,
    mut dwarf: Option<&mut DwarfBuilder>,
    out: &mut String,
) -> Result<(), BackendError> {
    let is_local = func.linkage == FnLinkage::Local && func.name != "main";
    let linkage = if func.name == "main" {
        ""
    } else {
        match func.linkage {
            FnLinkage::Local => "internal ",
            FnLinkage::Export => "",
            FnLinkage::LinkOnce => "linkonce_odr ",
        }
    };
    let cc = if func.is_tail { "tailcc " } else { "" };
    let fn_ret_lt = ll_ret_type(&func.rets)?;
    let fn_ret_attr = ll_ret_attr(&func.rets, func.attrs.ret_noundef);
    let fn_sym = func.linker_symbol();

    let fn_dbg = dwarf
        .as_deref_mut()
        .map(|dw| dw.add_subprogram(module, func, is_local));

    write!(
        out,
        "define {linkage}{cc}{fn_ret_attr}{fn_ret_lt} @{fn_sym}("
    )
    .unwrap();
    for (i, &p) in func.params.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let ty = func.value_type(p).unwrap();
        out.push_str(ll_type(ty)?);
        format_ll_param_attrs(ty, func.param_attr(i), out);
        write!(out, " {}", ll_val(p)).unwrap();
    }
    let mut fn_attrs_str = String::from(" nounwind");
    format_ll_fn_attrs(func.attrs, &mut fn_attrs_str);
    if has_target_attr_group {
        fn_attrs_str.push_str(" #0");
    }
    if let Some((sp_id, _, _)) = fn_dbg {
        writeln!(out, "){fn_attrs_str} !dbg !{sp_id} {{").unwrap();
    } else {
        writeln!(out, "){fn_attrs_str} {{").unwrap();
    }

    // Prepare per-value DWARF variable bindings (explicit `debug_vars` or auto-derived from named params/locals).
    // Tuple: (val, ty, var_id, vloc, is_alloca_declare)
    let mut entry_dbg_vars: Vec<(ValueId, Type, usize, usize, bool)> = Vec::new();
    let mut inst_dbg_vars: HashMap<ValueId, Vec<(Type, usize, Option<SourceLoc>)>> = HashMap::new();
    let mut fn_default_loc_id: Option<usize> = None;

    let cfg = CfgInfo::compute(func);
    let reachable = &cfg.reachable;

    // Hoist all `stack_alloc`s to the function entry block so slots inside loops never grow the stack.
    let mut hoisted_allocas: Vec<(ValueId, u32, u32)> = Vec::new();
    let mut hoisted_set: HashSet<ValueId> = HashSet::new();
    for (bi, block) in func.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        for inst in &block.insts {
            if let Inst::StackAlloc { dst, size, align } = *inst {
                hoisted_allocas.push((dst, size, align));
                hoisted_set.insert(dst);
            }
        }
    }

    if let (Some(dw), Some((sp_id, sp_file_id, fn_line))) = (dwarf.as_deref_mut(), fn_dbg) {
        let def_loc = dw.intern_loc(sp_id, sp_file_id, func.source_loc.as_ref(), fn_line);
        fn_default_loc_id = Some(def_loc);

        let param_set: HashSet<ValueId> = func.params.iter().copied().collect();
        let vars_to_emit: Vec<DebugVar> = if !func.debug_vars.is_empty() {
            func.debug_vars.clone()
        } else {
            let mut auto = Vec::new();
            for (idx, &p) in func.params.iter().enumerate() {
                if let Some(name) = func.value_name(p) {
                    auto.push(DebugVar {
                        name: name.to_string(),
                        value: p,
                        arg_index: Some((idx + 1) as u32),
                        loc: func.source_loc.clone(),
                        dbg_type: None,
                    });
                }
            }
            for (vid, opt_name) in func.value_names.iter().enumerate() {
                let v = ValueId(vid as u32);
                if param_set.contains(&v) {
                    continue;
                }
                if let Some(name) = opt_name {
                    auto.push(DebugVar {
                        name: name.clone(),
                        value: v,
                        arg_index: None,
                        loc: None,
                        dbg_type: None,
                    });
                }
            }
            auto
        };

        for dv in vars_to_emit {
            let Some(ty) = func.value_type(dv.value) else {
                continue;
            };
            let vline = dv.loc.as_ref().map(|l| l.line).unwrap_or(fn_line);
            let vfile_id = match dv.loc.as_ref() {
                Some(l) if !l.file.is_empty() => dw.intern_file(&l.file),
                _ => sp_file_id,
            };
            let Some(var_id) = dw.add_local_var(
                module,
                &dv.name,
                dv.arg_index,
                sp_id,
                vfile_id,
                vline,
                ty,
                dv.dbg_type,
            ) else {
                continue;
            };
            let is_alloca = hoisted_set.contains(&dv.value);
            if param_set.contains(&dv.value) || is_alloca {
                let vloc = dw.intern_loc(
                    sp_id,
                    sp_file_id,
                    dv.loc.as_ref().or(func.source_loc.as_ref()),
                    fn_line,
                );
                entry_dbg_vars.push((dv.value, ty, var_id, vloc, is_alloca));
            } else {
                inst_dbg_vars
                    .entry(dv.value)
                    .or_default()
                    .push((ty, var_id, dv.loc));
            }
        }
    }

    let final_block_labels: Vec<String> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(bi, b)| {
            let n_traps = b
                .insts
                .iter()
                .filter(|i| matches!(i, Inst::TrapIf { .. }))
                .count();
            if n_traps == 0 {
                ll_block(func, bi)
            } else {
                format!("{}_t{n_traps}", ll_block(func, bi))
            }
        })
        .collect();

    // Collect incoming edges as `(pred_label, args)`. When a `br_if` or `switch` targets the same
    // parameterized block multiple times, split duplicate edges via tiny trampoline blocks so LLVM PHIs stay valid.
    let mut incoming: Vec<Vec<(String, Vec<ValueId>)>> = vec![Vec::new(); func.blocks.len()];
    let mut switch_edges: HashMap<usize, Vec<(String, Option<String>)>> = HashMap::new();
    for (bi, block) in func.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        let pred_lbl = &final_block_labels[bi];
        match &block.term {
            Term::Br(t) => incoming[t.block.0 as usize].push((pred_lbl.clone(), t.args.clone())),
            Term::BrIf {
                then_target,
                else_target,
                ..
            } => {
                if then_target.block == else_target.block {
                    incoming[then_target.block.0 as usize]
                        .push((pred_lbl.clone(), then_target.args.clone()));
                    if then_target.args != else_target.args {
                        let tramp = format!("{pred_lbl}_else_edge");
                        incoming[else_target.block.0 as usize]
                            .push((tramp, else_target.args.clone()));
                    }
                } else {
                    incoming[then_target.block.0 as usize]
                        .push((pred_lbl.clone(), then_target.args.clone()));
                    incoming[else_target.block.0 as usize]
                        .push((pred_lbl.clone(), else_target.args.clone()));
                }
            }
            Term::Switch { default, cases, .. } => {
                let mut seen_blocks: HashSet<usize> = HashSet::new();
                let def_bi = default.block.0 as usize;
                seen_blocks.insert(def_bi);
                incoming[def_bi].push((pred_lbl.clone(), default.args.clone()));

                let mut case_edge_list = Vec::with_capacity(cases.len());
                for (ci, (_, target)) in cases.iter().enumerate() {
                    let tbi = target.block.0 as usize;
                    let real_lbl = ll_block(func, tbi);
                    if seen_blocks.insert(tbi) {
                        incoming[tbi].push((pred_lbl.clone(), target.args.clone()));
                        case_edge_list.push((real_lbl, None));
                    } else if func.blocks[tbi].params.is_empty() {
                        case_edge_list.push((real_lbl, None));
                    } else {
                        let tramp = format!("{pred_lbl}_sw{ci}");
                        incoming[tbi].push((tramp.clone(), target.args.clone()));
                        case_edge_list.push((tramp, Some(real_lbl)));
                    }
                }
                switch_edges.insert(bi, case_edge_list);
            }
            Term::Ret(_)
            | Term::TailCall { .. }
            | Term::TailCallIndirect { .. }
            | Term::Trap { .. }
            | Term::Unreachable
            | Term::Unterminated => {}
        }
    }

    let emit_lifetimes = !func.is_tail && !hoisted_allocas.is_empty();
    // LLVM forbids predecessors on the entry block; emit a synthetic prologue if block 0 has back-edges.
    let needs_prologue = !incoming.is_empty() && !incoming[0].is_empty();
    if needs_prologue {
        writeln!(out, "br_entry_prologue:").unwrap();
        for &(dst, size, align) in &hoisted_allocas {
            writeln!(
                out,
                "  {} = alloca [{size} x i8], align {align}",
                ll_val(dst)
            )
            .unwrap();
        }
        if emit_lifetimes {
            for &(dst, size, _) in &hoisted_allocas {
                writeln!(
                    out,
                    "  call void @llvm.lifetime.start.p0(i64 {size}, ptr {})",
                    ll_val(dst)
                )
                .unwrap();
            }
        }
        for &(val, ty, var_id, vloc, is_alloca) in &entry_dbg_vars {
            if is_alloca {
                emit_ll_dbg_declare(out, use_dbg_records, val, var_id, vloc);
            } else {
                emit_ll_dbg_value(out, use_dbg_records, ll_type(ty)?, val, var_id, vloc);
            }
        }
        if let Some(def_loc) = fn_default_loc_id {
            writeln!(out, "  br label %{}, !dbg !{def_loc}", ll_block(func, 0)).unwrap();
        } else {
            writeln!(out, "  br label %{}", ll_block(func, 0)).unwrap();
        }
    }

    let mut tmp_counter = 0u32;
    let mut next_tmp = || -> String {
        let id = tmp_counter;
        tmp_counter += 1;
        format!("%t{id}")
    };

    for (bi, block) in func.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        writeln!(out, "{}:", ll_block(func, bi)).unwrap();

        if bi == 0 && !needs_prologue {
            for &(dst, size, align) in &hoisted_allocas {
                writeln!(
                    out,
                    "  {} = alloca [{size} x i8], align {align}",
                    ll_val(dst)
                )
                .unwrap();
            }
            if emit_lifetimes {
                for &(dst, size, _) in &hoisted_allocas {
                    writeln!(
                        out,
                        "  call void @llvm.lifetime.start.p0(i64 {size}, ptr {})",
                        ll_val(dst)
                    )
                    .unwrap();
                }
            }
        }

        for (p_idx, &param) in block.params.iter().enumerate() {
            let pty = func.value_type(param).unwrap();
            write!(out, "  {} = phi {} ", ll_val(param), ll_type(pty)?).unwrap();
            for (ei, (pred_lbl, args)) in incoming[bi].iter().enumerate() {
                if ei > 0 {
                    out.push_str(", ");
                }
                write!(out, "[ {}, %{pred_lbl} ]", ll_val(args[p_idx])).unwrap();
            }
            out.push('\n');
        }

        if bi == 0 && !needs_prologue {
            for &(val, ty, var_id, vloc, is_alloca) in &entry_dbg_vars {
                if is_alloca {
                    emit_ll_dbg_declare(out, use_dbg_records, val, var_id, vloc);
                } else {
                    emit_ll_dbg_value(out, use_dbg_records, ll_type(ty)?, val, var_id, vloc);
                }
            }
        }

        // Emit `#dbg_value` for any block parameters bound to debug variables.
        if let (Some(dw), Some((sp_id, sp_file_id, fn_line))) = (dwarf.as_deref_mut(), fn_dbg) {
            for &param in &block.params {
                if let Some(dvs) = inst_dbg_vars.get(&param) {
                    for (ty, var_id, vloc_opt) in dvs {
                        let vloc = dw.intern_loc(
                            sp_id,
                            sp_file_id,
                            vloc_opt.as_ref().or(func.source_loc.as_ref()),
                            fn_line,
                        );
                        emit_ll_dbg_value(
                            out,
                            use_dbg_records,
                            ll_type(*ty)?,
                            param,
                            *var_id,
                            vloc,
                        );
                    }
                }
            }
        }

        let mut last_block_loc_id = fn_default_loc_id;
        let mut trap_sub_idx = 0usize;
        for (ii, inst) in block.insts.iter().enumerate() {
            let inst_start_len = out.len();
            let inst_loc_id = if let (Some(dw), Some((sp_id, sp_file_id, fn_line))) =
                (dwarf.as_deref_mut(), fn_dbg)
            {
                let src_loc = match inst {
                    Inst::TrapIf { loc, .. } => loc.as_ref().or(func.source_loc.as_ref()),
                    _ => func
                        .inst_loc(BlockId(bi as u32), ii)
                        .or(func.source_loc.as_ref()),
                };
                let lid = dw.intern_loc(sp_id, sp_file_id, src_loc, fn_line);
                last_block_loc_id = Some(lid);
                Some(lid)
            } else {
                None
            };
            match inst {
                Inst::IConst { dst, ty, value } => {
                    let lt = ll_type(*ty)?;
                    match ty {
                        Type::Ptr => {
                            writeln!(out, "  {} = inttoptr i64 {value} to ptr", ll_val(*dst))
                                .unwrap()
                        }
                        Type::Bool => {
                            let b = if *value != 0 { 1 } else { 0 };
                            writeln!(out, "  {} = or i1 false, {b}", ll_val(*dst)).unwrap();
                        }
                        _ => writeln!(out, "  {} = add {lt} 0, {value}", ll_val(*dst)).unwrap(),
                    }
                }
                Inst::FConst { dst, ty, bits } => match ty {
                    Type::F32 => {
                        let b32 = *bits as u32;
                        writeln!(out, "  {} = bitcast i32 {b32} to float", ll_val(*dst)).unwrap();
                    }
                    Type::F64 => {
                        writeln!(out, "  {} = bitcast i64 {bits} to double", ll_val(*dst)).unwrap();
                    }
                    _ => unreachable!(),
                },
                Inst::IntBin {
                    dst,
                    op,
                    lhs,
                    rhs,
                    flags,
                } => {
                    let ty = func.value_type(*dst).unwrap();
                    let lt = ll_type(ty)?;
                    match op {
                        IntBinOp::Rotl => {
                            writeln!(
                                out,
                                "  {} = call {lt} @llvm.fshl.{lt}({lt} {}, {lt} {}, {lt} {})",
                                ll_val(*dst),
                                ll_val(*lhs),
                                ll_val(*lhs),
                                ll_val(*rhs)
                            )
                            .unwrap();
                        }
                        IntBinOp::Rotr => {
                            writeln!(
                                out,
                                "  {} = call {lt} @llvm.fshr.{lt}({lt} {}, {lt} {}, {lt} {})",
                                ll_val(*dst),
                                ll_val(*lhs),
                                ll_val(*lhs),
                                ll_val(*rhs)
                            )
                            .unwrap();
                        }
                        _ => {
                            let ll_op = match op {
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
                                IntBinOp::Ushr => "lshr",
                                IntBinOp::Sshr => "ashr",
                                IntBinOp::Rotl | IntBinOp::Rotr => unreachable!(),
                            };
                            let nuw = if flags.nuw { " nuw" } else { "" };
                            let nsw = if flags.nsw { " nsw" } else { "" };
                            writeln!(
                                out,
                                "  {} = {ll_op}{nuw}{nsw} {lt} {}, {}",
                                ll_val(*dst),
                                ll_val(*lhs),
                                ll_val(*rhs)
                            )
                            .unwrap();
                        }
                    }
                }
                Inst::IntOverflow { dsts, op, lhs, rhs } => {
                    let ty = func.value_type(dsts[0]).unwrap();
                    let lt = ll_type(ty)?;
                    let name = ll_overflow_name(*op);
                    let agg = next_tmp();
                    writeln!(
                        out,
                        "  {agg} = call {{ {lt}, i1 }} @llvm.{name}.with.overflow.{lt}({lt} {}, {lt} {})",
                        ll_val(*lhs),
                        ll_val(*rhs)
                    )
                    .unwrap();
                    writeln!(
                        out,
                        "  {} = extractvalue {{ {lt}, i1 }} {agg}, 0",
                        ll_val(dsts[0])
                    )
                    .unwrap();
                    writeln!(
                        out,
                        "  {} = extractvalue {{ {lt}, i1 }} {agg}, 1",
                        ll_val(dsts[1])
                    )
                    .unwrap();
                }
                Inst::FloatUnary { dst, op, val, fmf } => {
                    let ty = func.value_type(*dst).unwrap();
                    let lt = ll_type(ty)?;
                    match op {
                        FloatUnaryOp::Fneg => {
                            let fm = ll_fmf_infix(*fmf);
                            writeln!(out, "  {} = fneg{fm} {lt} {}", ll_val(*dst), ll_val(*val))
                                .unwrap();
                        }
                        FloatUnaryOp::Fabs => {
                            let fm = ll_fmf_prefix(*fmf);
                            let sfx = ll_float_intrinsic_suffix(ty);
                            writeln!(
                                out,
                                "  {} = call {fm}{lt} @llvm.fabs.{sfx}({lt} {})",
                                ll_val(*dst),
                                ll_val(*val)
                            )
                            .unwrap();
                        }
                        FloatUnaryOp::Fsqrt => {
                            let fm = ll_fmf_prefix(*fmf);
                            let sfx = ll_float_intrinsic_suffix(ty);
                            writeln!(
                                out,
                                "  {} = call {fm}{lt} @llvm.sqrt.{sfx}({lt} {})",
                                ll_val(*dst),
                                ll_val(*val)
                            )
                            .unwrap();
                        }
                    }
                }
                Inst::FloatBin {
                    dst,
                    op,
                    lhs,
                    rhs,
                    fmf,
                } => {
                    let ty = func.value_type(*dst).unwrap();
                    let lt = ll_type(ty)?;
                    match op {
                        FloatBinOp::Fmin | FloatBinOp::Fmax => {
                            let fm = ll_fmf_prefix(*fmf);
                            let sfx = ll_float_intrinsic_suffix(ty);
                            let name = if *op == FloatBinOp::Fmin {
                                "minnum"
                            } else {
                                "maxnum"
                            };
                            writeln!(
                                out,
                                "  {} = call {fm}{lt} @llvm.{name}.{sfx}({lt} {}, {lt} {})",
                                ll_val(*dst),
                                ll_val(*lhs),
                                ll_val(*rhs)
                            )
                            .unwrap();
                        }
                        _ => {
                            let fm = ll_fmf_infix(*fmf);
                            writeln!(
                                out,
                                "  {} = {op}{fm} {lt} {}, {}",
                                ll_val(*dst),
                                ll_val(*lhs),
                                ll_val(*rhs)
                            )
                            .unwrap();
                        }
                    }
                }
                Inst::Fma { dst, a, b, c, fmf } => {
                    let ty = func.value_type(*dst).unwrap();
                    let lt = ll_type(ty)?;
                    let suffix = ll_float_intrinsic_suffix(ty);
                    let fm = ll_fmf_prefix(*fmf);
                    writeln!(
                        out,
                        "  {} = call {fm}{lt} @llvm.fma.{suffix}({lt} {}, {lt} {}, {lt} {})",
                        ll_val(*dst),
                        ll_val(*a),
                        ll_val(*b),
                        ll_val(*c)
                    )
                    .unwrap();
                }
                Inst::VReduceAdd { dst, val, fmf } => {
                    let vty = func.value_type(*val).unwrap();
                    let vlt = ll_type(vty)?;
                    let elt = ll_type(vty.vec_elem().unwrap())?;
                    if vty.is_float_vec() {
                        let fm = ll_fmf_prefix(*fmf);
                        let suffix = ll_float_intrinsic_suffix(vty);
                        writeln!(
                            out,
                            "  {} = call {fm}{elt} @llvm.vector.reduce.fadd.{suffix}({elt} -0.0, {vlt} {})",
                            ll_val(*dst),
                            ll_val(*val)
                        )
                        .unwrap();
                    } else {
                        let suffix = ll_int_vec_intrinsic_suffix(vty);
                        writeln!(
                            out,
                            "  {} = call {elt} @llvm.vector.reduce.add.{suffix}({vlt} {})",
                            ll_val(*dst),
                            ll_val(*val)
                        )
                        .unwrap();
                    }
                }
                Inst::HalfConvert { dst, op, val } => match op {
                    HalfConvertOp::F16ToF32 => {
                        let h = next_tmp();
                        writeln!(out, "  {h} = bitcast i16 {} to half", ll_val(*val)).unwrap();
                        writeln!(out, "  {} = fpext half {h} to float", ll_val(*dst)).unwrap();
                    }
                    HalfConvertOp::F32ToF16 => {
                        let h = next_tmp();
                        writeln!(out, "  {h} = fptrunc float {} to half", ll_val(*val)).unwrap();
                        writeln!(out, "  {} = bitcast half {h} to i16", ll_val(*dst)).unwrap();
                    }
                    HalfConvertOp::Bf16ToF32 => match func.value_type(*val).unwrap() {
                        Type::U16 => {
                            let bf = next_tmp();
                            writeln!(out, "  {bf} = bitcast i16 {} to bfloat", ll_val(*val))
                                .unwrap();
                            writeln!(out, "  {} = fpext bfloat {bf} to float", ll_val(*dst))
                                .unwrap();
                        }
                        Type::V16U8 => {
                            let bf = next_tmp();
                            writeln!(
                                out,
                                "  {bf} = bitcast <16 x i8> {} to <8 x bfloat>",
                                ll_val(*val)
                            )
                            .unwrap();
                            writeln!(
                                out,
                                "  {} = fpext <8 x bfloat> {bf} to <8 x float>",
                                ll_val(*dst)
                            )
                            .unwrap();
                        }
                        Type::V8U16 => {
                            let bf = next_tmp();
                            writeln!(
                                out,
                                "  {bf} = bitcast <8 x i16> {} to <8 x bfloat>",
                                ll_val(*val)
                            )
                            .unwrap();
                            writeln!(
                                out,
                                "  {} = fpext <8 x bfloat> {bf} to <8 x float>",
                                ll_val(*dst)
                            )
                            .unwrap();
                        }
                        Type::V32U8 => {
                            let bf = next_tmp();
                            writeln!(
                                out,
                                "  {bf} = bitcast <32 x i8> {} to <16 x bfloat>",
                                ll_val(*val)
                            )
                            .unwrap();
                            writeln!(
                                out,
                                "  {} = fpext <16 x bfloat> {bf} to <16 x float>",
                                ll_val(*dst)
                            )
                            .unwrap();
                        }
                        _ => unreachable!(),
                    },
                    HalfConvertOp::F32ToBf16 => match func.value_type(*val).unwrap() {
                        Type::F32 => {
                            emit_f32_to_bf16_inline(
                                out,
                                &mut next_tmp,
                                ll_val(*val),
                                ll_val(*dst),
                                1,
                                false,
                            );
                        }
                        Type::V8F32 => {
                            emit_f32_to_bf16_inline(
                                out,
                                &mut next_tmp,
                                ll_val(*val),
                                ll_val(*dst),
                                8,
                                false,
                            );
                        }
                        Type::V16F32 => {
                            emit_f32_to_bf16_inline(
                                out,
                                &mut next_tmp,
                                ll_val(*val),
                                ll_val(*dst),
                                16,
                                true,
                            );
                        }
                        _ => unreachable!(),
                    },
                },
                Inst::TrapIf { cond, message, loc } => {
                    let base = ll_block(func, bi);
                    let trap_lbl = format!("{base}_trap{trap_sub_idx}");
                    trap_sub_idx += 1;
                    let cont_lbl = format!("{base}_t{trap_sub_idx}");
                    if let Some(pid) = trap_prof_md {
                        writeln!(
                            out,
                            "  br i1 {}, label %{trap_lbl}, label %{cont_lbl}, !prof !{pid}",
                            ll_val(*cond)
                        )
                        .unwrap();
                    } else {
                        writeln!(
                            out,
                            "  br i1 {}, label %{trap_lbl}, label %{cont_lbl}",
                            ll_val(*cond)
                        )
                        .unwrap();
                    }
                    writeln!(out, "{trap_lbl}:").unwrap();
                    emit_ll_trap_call(
                        message,
                        loc.as_ref()
                            .or_else(|| func.inst_loc(BlockId(bi as u32), ii))
                            .or(func.source_loc.as_ref()),
                        module.trap_handler.is_some(),
                        trap_strings,
                        trap_helper_sym,
                        out,
                    );
                    writeln!(out, "{cont_lbl}:").unwrap();
                }
                Inst::Assume { cond } => {
                    writeln!(out, "  call void @llvm.assume(i1 {})", ll_val(*cond)).unwrap();
                }
                Inst::VScale { dst, ty } => {
                    let lt = ll_type(*ty)?;
                    writeln!(out, "  {} = call {lt} @llvm.vscale.{lt}()", ll_val(*dst)).unwrap();
                }
                Inst::InlineAsm {
                    dsts,
                    template,
                    constraints,
                    args,
                    ret_tys,
                    side_effects,
                    align_stack,
                    intel_dialect,
                } => {
                    let ret_lt = ll_ret_type(ret_tys)?;
                    let mut flags = String::new();
                    if *side_effects {
                        flags.push_str(" sideeffect");
                    }
                    if *align_stack {
                        flags.push_str(" alignstack");
                    }
                    if *intel_dialect {
                        flags.push_str(" inteldialect");
                    }
                    let mut tpl_esc = String::new();
                    write_ll_cbytes(template.as_bytes(), &mut tpl_esc);
                    let mut cons_esc = String::new();
                    write_ll_cbytes(constraints.as_bytes(), &mut cons_esc);
                    let mut arg_str = String::new();
                    for (i, &a) in args.iter().enumerate() {
                        if i > 0 {
                            arg_str.push_str(", ");
                        }
                        let aty = func.value_type(a).unwrap();
                        write!(arg_str, "{} {}", ll_type(aty)?, ll_val(a)).unwrap();
                    }
                    match dsts.len() {
                        0 => writeln!(
                            out,
                            "  call void asm{flags} \"{tpl_esc}\", \"{cons_esc}\"({arg_str})"
                        )
                        .unwrap(),
                        1 => writeln!(
                            out,
                            "  {} = call {ret_lt} asm{flags} \"{tpl_esc}\", \"{cons_esc}\"({arg_str})",
                            ll_val(dsts[0])
                        )
                        .unwrap(),
                        _ => {
                            let agg = next_tmp();
                            writeln!(
                                out,
                                "  {agg} = call {ret_lt} asm{flags} \"{tpl_esc}\", \"{cons_esc}\"({arg_str})"
                            )
                            .unwrap();
                            for (idx, &d) in dsts.iter().enumerate() {
                                writeln!(
                                    out,
                                    "  {} = extractvalue {ret_lt} {agg}, {idx}",
                                    ll_val(d)
                                )
                                .unwrap();
                            }
                        }
                    }
                }
                Inst::Icmp { dst, op, lhs, rhs } => {
                    let lty = func.value_type(*lhs).unwrap();
                    let pred = match op {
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
                    let lt = ll_type(lty)?;
                    if lty.is_vec() {
                        let cmp_tmp = next_tmp();
                        let lanes = lty.vec_min_lanes().unwrap();
                        let mask_i1_ty = if lty.is_scalable_vec() {
                            format!("<vscale x {lanes} x i1>")
                        } else {
                            format!("<{lanes} x i1>")
                        };
                        writeln!(
                            out,
                            "  {cmp_tmp} = icmp {pred} {lt} {}, {}",
                            ll_val(*lhs),
                            ll_val(*rhs)
                        )
                        .unwrap();
                        writeln!(
                            out,
                            "  {} = sext {mask_i1_ty} {cmp_tmp} to {lt}",
                            ll_val(*dst)
                        )
                        .unwrap();
                    } else {
                        writeln!(
                            out,
                            "  {} = icmp {pred} {lt} {}, {}",
                            ll_val(*dst),
                            ll_val(*lhs),
                            ll_val(*rhs)
                        )
                        .unwrap();
                    }
                }
                Inst::Fcmp {
                    dst,
                    op,
                    lhs,
                    rhs,
                    fmf,
                } => {
                    let lty = func.value_type(*lhs).unwrap();
                    let pred = match op {
                        FcmpOp::Eq => "oeq",
                        FcmpOp::Ne => "une",
                        FcmpOp::Lt => "olt",
                        FcmpOp::Le => "ole",
                        FcmpOp::Gt => "ogt",
                        FcmpOp::Ge => "oge",
                    };
                    let fm = ll_fmf_infix(*fmf);
                    let lt = ll_type(lty)?;
                    if let Some(mask_ty) = lty.float_vec_mask() {
                        let cmp_tmp = next_tmp();
                        let lanes = lty.vec_min_lanes().unwrap();
                        let mask_i1_ty = if lty.is_scalable_vec() {
                            format!("<vscale x {lanes} x i1>")
                        } else {
                            format!("<{lanes} x i1>")
                        };
                        let mlt = ll_type(mask_ty)?;
                        writeln!(
                            out,
                            "  {cmp_tmp} = fcmp{fm} {pred} {lt} {}, {}",
                            ll_val(*lhs),
                            ll_val(*rhs)
                        )
                        .unwrap();
                        writeln!(
                            out,
                            "  {} = sext {mask_i1_ty} {cmp_tmp} to {mlt}",
                            ll_val(*dst)
                        )
                        .unwrap();
                    } else {
                        writeln!(
                            out,
                            "  {} = fcmp{fm} {pred} {lt} {}, {}",
                            ll_val(*dst),
                            ll_val(*lhs),
                            ll_val(*rhs)
                        )
                        .unwrap();
                    }
                }
                Inst::Select {
                    dst,
                    cond,
                    then_val,
                    else_val,
                } => {
                    let lt = ll_type(func.value_type(*dst).unwrap())?;
                    writeln!(
                        out,
                        "  {} = select i1 {}, {lt} {}, {lt} {}",
                        ll_val(*dst),
                        ll_val(*cond),
                        ll_val(*then_val),
                        ll_val(*else_val)
                    )
                    .unwrap();
                }
                Inst::Zext { dst, ty, val } => {
                    let st = ll_type(func.value_type(*val).unwrap())?;
                    let dt = ll_type(*ty)?;
                    if st == dt {
                        writeln!(out, "  {} = add {dt} 0, {}", ll_val(*dst), ll_val(*val)).unwrap();
                    } else {
                        writeln!(
                            out,
                            "  {} = zext {st} {} to {dt}",
                            ll_val(*dst),
                            ll_val(*val)
                        )
                        .unwrap();
                    }
                }
                Inst::Sext { dst, ty, val } => {
                    let st = ll_type(func.value_type(*val).unwrap())?;
                    let dt = ll_type(*ty)?;
                    if st == dt {
                        writeln!(out, "  {} = add {dt} 0, {}", ll_val(*dst), ll_val(*val)).unwrap();
                    } else {
                        writeln!(
                            out,
                            "  {} = sext {st} {} to {dt}",
                            ll_val(*dst),
                            ll_val(*val)
                        )
                        .unwrap();
                    }
                }
                Inst::Trunc { dst, ty, val } => {
                    let st = ll_type(func.value_type(*val).unwrap())?;
                    let dt = ll_type(*ty)?;
                    if st == dt {
                        writeln!(out, "  {} = add {dt} 0, {}", ll_val(*dst), ll_val(*val)).unwrap();
                    } else {
                        writeln!(
                            out,
                            "  {} = trunc {st} {} to {dt}",
                            ll_val(*dst),
                            ll_val(*val)
                        )
                        .unwrap();
                    }
                }
                Inst::IntToFloat {
                    dst,
                    ty,
                    val,
                    signed,
                } => {
                    let st = ll_type(func.value_type(*val).unwrap())?;
                    let dt = ll_type(*ty)?;
                    let op = if *signed { "sitofp" } else { "uitofp" };
                    writeln!(
                        out,
                        "  {} = {op} {st} {} to {dt}",
                        ll_val(*dst),
                        ll_val(*val)
                    )
                    .unwrap();
                }
                Inst::FloatToInt {
                    dst,
                    ty,
                    val,
                    signed,
                } => {
                    let st = ll_type(func.value_type(*val).unwrap())?;
                    let dt = ll_type(*ty)?;
                    let op = if *signed { "fptosi" } else { "fptoui" };
                    writeln!(
                        out,
                        "  {} = {op} {st} {} to {dt}",
                        ll_val(*dst),
                        ll_val(*val)
                    )
                    .unwrap();
                }
                Inst::FpExt { dst, ty, val } => {
                    let st = ll_type(func.value_type(*val).unwrap())?;
                    let dt = ll_type(*ty)?;
                    writeln!(
                        out,
                        "  {} = fpext {st} {} to {dt}",
                        ll_val(*dst),
                        ll_val(*val)
                    )
                    .unwrap();
                }
                Inst::FpTrunc { dst, ty, val } => {
                    let st = ll_type(func.value_type(*val).unwrap())?;
                    let dt = ll_type(*ty)?;
                    writeln!(
                        out,
                        "  {} = fptrunc {st} {} to {dt}",
                        ll_val(*dst),
                        ll_val(*val)
                    )
                    .unwrap();
                }
                Inst::Bitcast { dst, ty, val } => {
                    let st = ll_type(func.value_type(*val).unwrap())?;
                    let dt = ll_type(*ty)?;
                    writeln!(
                        out,
                        "  {} = bitcast {st} {} to {dt}",
                        ll_val(*dst),
                        ll_val(*val)
                    )
                    .unwrap();
                }
                Inst::PtrToInt { dst, ty, val } => {
                    let dt = ll_type(*ty)?;
                    writeln!(
                        out,
                        "  {} = ptrtoint ptr {} to {dt}",
                        ll_val(*dst),
                        ll_val(*val)
                    )
                    .unwrap();
                }
                Inst::IntToPtr { dst, val } => {
                    let st = ll_type(func.value_type(*val).unwrap())?;
                    writeln!(
                        out,
                        "  {} = inttoptr {st} {} to ptr",
                        ll_val(*dst),
                        ll_val(*val)
                    )
                    .unwrap();
                }
                Inst::Bswap { dst, val } => {
                    let lt = ll_type(func.value_type(*val).unwrap())?;
                    writeln!(
                        out,
                        "  {} = call {lt} @llvm.bswap.{lt}({lt} {})",
                        ll_val(*dst),
                        ll_val(*val)
                    )
                    .unwrap();
                }
                Inst::VSplat { dst, ty, val } => {
                    let vty = ll_type(*ty)?;
                    let ety = ll_type(ty.vec_elem().unwrap())?;
                    let lanes = ty.vec_min_lanes().unwrap();
                    let mask_ty = if ty.is_scalable_vec() {
                        format!("<vscale x {lanes} x i32>")
                    } else {
                        format!("<{lanes} x i32>")
                    };
                    let ins = next_tmp();
                    writeln!(
                        out,
                        "  {ins} = insertelement {vty} poison, {ety} {}, i32 0",
                        ll_val(*val)
                    )
                    .unwrap();
                    writeln!(
                        out,
                        "  {} = shufflevector {vty} {ins}, {vty} poison, {mask_ty} zeroinitializer",
                        ll_val(*dst)
                    )
                    .unwrap();
                }
                Inst::VBitmask { dst, val } => {
                    let vty = func.value_type(*val).unwrap();
                    let ll_vty = ll_type(vty)?;
                    let lanes = vty.vec_lanes().unwrap();
                    let mask_i1_ty = format!("<{lanes} x i1>");
                    let int_bits_ty = format!("i{lanes}");
                    let dst_ll_ty = ll_type(vty.bitmask_type().unwrap())?;
                    let msb = next_tmp();
                    writeln!(
                        out,
                        "  {msb} = icmp slt {ll_vty} {}, zeroinitializer",
                        ll_val(*val)
                    )
                    .unwrap();
                    if int_bits_ty == dst_ll_ty {
                        writeln!(
                            out,
                            "  {} = bitcast {mask_i1_ty} {msb} to {dst_ll_ty}",
                            ll_val(*dst)
                        )
                        .unwrap();
                    } else {
                        let packed = next_tmp();
                        writeln!(
                            out,
                            "  {packed} = bitcast {mask_i1_ty} {msb} to {int_bits_ty}"
                        )
                        .unwrap();
                        writeln!(
                            out,
                            "  {} = zext {int_bits_ty} {packed} to {dst_ll_ty}",
                            ll_val(*dst)
                        )
                        .unwrap();
                    }
                }
                Inst::VExtract { dst, vec, lane } => {
                    let vlt = ll_type(func.value_type(*vec).unwrap())?;
                    writeln!(
                        out,
                        "  {} = extractelement {vlt} {}, i32 {lane}",
                        ll_val(*dst),
                        ll_val(*vec)
                    )
                    .unwrap();
                }
                Inst::VInsert {
                    dst,
                    vec,
                    val,
                    lane,
                } => {
                    let vty = func.value_type(*vec).unwrap();
                    let vlt = ll_type(vty)?;
                    let elt = ll_type(vty.vec_elem().unwrap())?;
                    writeln!(
                        out,
                        "  {} = insertelement {vlt} {}, {elt} {}, i32 {lane}",
                        ll_val(*dst),
                        ll_val(*vec),
                        ll_val(*val)
                    )
                    .unwrap();
                }
                Inst::VShuffle { dst, a, b, lanes } => {
                    let vlt = ll_type(func.value_type(*a).unwrap())?;
                    let n = lanes.len();
                    let mut mask_str = String::new();
                    for (i, &l) in lanes.iter().enumerate() {
                        if i > 0 {
                            mask_str.push_str(", ");
                        }
                        write!(mask_str, "i32 {l}").unwrap();
                    }
                    writeln!(
                        out,
                        "  {} = shufflevector {vlt} {}, {vlt} {}, <{n} x i32> <{mask_str}>",
                        ll_val(*dst),
                        ll_val(*a),
                        ll_val(*b)
                    )
                    .unwrap();
                }
                Inst::VSelect {
                    dst,
                    mask,
                    then_val,
                    else_val,
                } => {
                    let mty = func.value_type(*mask).unwrap();
                    let mlt = ll_type(mty)?;
                    let vlt = ll_type(func.value_type(*then_val).unwrap())?;
                    let lanes = mty.vec_min_lanes().unwrap();
                    let mask_i1_ty = if mty.is_scalable_vec() {
                        format!("<vscale x {lanes} x i1>")
                    } else {
                        format!("<{lanes} x i1>")
                    };
                    let m1 = next_tmp();
                    writeln!(
                        out,
                        "  {m1} = icmp slt {mlt} {}, zeroinitializer",
                        ll_val(*mask)
                    )
                    .unwrap();
                    writeln!(
                        out,
                        "  {} = select {mask_i1_ty} {m1}, {vlt} {}, {vlt} {}",
                        ll_val(*dst),
                        ll_val(*then_val),
                        ll_val(*else_val)
                    )
                    .unwrap();
                }
                Inst::Popcnt { dst, val } => {
                    let lt = ll_type(func.value_type(*val).unwrap())?;
                    writeln!(
                        out,
                        "  {} = call {lt} @llvm.ctpop.{lt}({lt} {})",
                        ll_val(*dst),
                        ll_val(*val)
                    )
                    .unwrap();
                }
                Inst::Ctz { dst, val } => {
                    let lt = ll_type(func.value_type(*val).unwrap())?;
                    writeln!(
                        out,
                        "  {} = call {lt} @llvm.cttz.{lt}({lt} {}, i1 false)",
                        ll_val(*dst),
                        ll_val(*val)
                    )
                    .unwrap();
                }
                Inst::Clz { dst, val } => {
                    let lt = ll_type(func.value_type(*val).unwrap())?;
                    writeln!(
                        out,
                        "  {} = call {lt} @llvm.ctlz.{lt}({lt} {}, i1 false)",
                        ll_val(*dst),
                        ll_val(*val)
                    )
                    .unwrap();
                }
                Inst::StackAlloc { .. } => {
                    // Already hoisted into the function entry block.
                }
                Inst::DataAddr { dst, data } => {
                    let sym = &module.data[data.0 as usize].symbol;
                    writeln!(
                        out,
                        "  {} = getelementptr inbounds i8, ptr @{sym}, i64 0",
                        ll_val(*dst)
                    )
                    .unwrap();
                }
                Inst::FuncAddr { dst, callee } => {
                    let sym = ll_callee_info(module, *callee).sym;
                    writeln!(
                        out,
                        "  {} = getelementptr i8, ptr @{sym}, i64 0",
                        ll_val(*dst)
                    )
                    .unwrap();
                }
                Inst::TailFuncAddr { dst, func: fid } => {
                    let fname = module.functions[fid.0 as usize].linker_symbol();
                    writeln!(
                        out,
                        "  {} = getelementptr i8, ptr @{fname}, i64 0",
                        ll_val(*dst)
                    )
                    .unwrap();
                }
                Inst::PtrAdd {
                    dst,
                    base,
                    offset,
                    inbounds,
                } => {
                    let ib = if *inbounds { " inbounds" } else { "" };
                    writeln!(
                        out,
                        "  {} = getelementptr{ib} i8, ptr {}, i64 {}",
                        ll_val(*dst),
                        ll_val(*base),
                        ll_val(*offset)
                    )
                    .unwrap();
                }
                Inst::Load {
                    dst,
                    ty,
                    addr,
                    attrs,
                } => {
                    let lt = ll_type(*ty)?;
                    let vol = if attrs.volatile { "volatile " } else { "" };
                    let align = attrs.align.unwrap_or(1);
                    let md = format_ll_mem_md(
                        *ty,
                        *attrs,
                        true,
                        scope_list_md,
                        noalias_list_md,
                        tbaa_access_md,
                        tbaa_const_access_md,
                        range_md,
                        block_access_group_md.get(&bi).copied(),
                    );
                    writeln!(
                        out,
                        "  {} = load {vol}{lt}, ptr {}, align {align}{md}",
                        ll_val(*dst),
                        ll_val(*addr)
                    )
                    .unwrap();
                }
                Inst::Store {
                    ty,
                    addr,
                    val,
                    attrs,
                } => {
                    let lt = ll_type(*ty)?;
                    let vol = if attrs.volatile { "volatile " } else { "" };
                    let align = attrs.align.unwrap_or(1);
                    let md = format_ll_mem_md(
                        *ty,
                        *attrs,
                        false,
                        scope_list_md,
                        noalias_list_md,
                        tbaa_access_md,
                        tbaa_const_access_md,
                        range_md,
                        block_access_group_md.get(&bi).copied(),
                    );
                    writeln!(
                        out,
                        "  store {vol}{lt} {}, ptr {}, align {align}{md}",
                        ll_val(*val),
                        ll_val(*addr)
                    )
                    .unwrap();
                }
                Inst::Memcpy { dst, src, len } => {
                    writeln!(
                        out,
                        "  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)",
                        ll_val(*dst),
                        ll_val(*src),
                        ll_val(*len)
                    )
                    .unwrap();
                }
                Inst::Memmove { dst, src, len } => {
                    writeln!(
                        out,
                        "  call void @llvm.memmove.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)",
                        ll_val(*dst),
                        ll_val(*src),
                        ll_val(*len)
                    )
                    .unwrap();
                }
                Inst::Memset { dst, val, len } => {
                    writeln!(
                        out,
                        "  call void @llvm.memset.p0.i64(ptr {}, i8 {}, i64 {}, i1 false)",
                        ll_val(*dst),
                        ll_val(*val),
                        ll_val(*len)
                    )
                    .unwrap();
                }
                Inst::AtomicLoad {
                    dst,
                    ty,
                    addr,
                    order,
                } => {
                    let lt = ll_type(*ty)?;
                    let ord = ll_mem_order(*order);
                    let align = ty.byte_size().unwrap();
                    writeln!(
                        out,
                        "  {} = load atomic {lt}, ptr {} {ord}, align {align}",
                        ll_val(*dst),
                        ll_val(*addr)
                    )
                    .unwrap();
                }
                Inst::AtomicStore {
                    ty,
                    addr,
                    val,
                    order,
                } => {
                    let lt = ll_type(*ty)?;
                    let ord = ll_mem_order(*order);
                    let align = ty.byte_size().unwrap();
                    writeln!(
                        out,
                        "  store atomic {lt} {}, ptr {} {ord}, align {align}",
                        ll_val(*val),
                        ll_val(*addr)
                    )
                    .unwrap();
                }
                Inst::AtomicRmw {
                    dst,
                    op,
                    addr,
                    val,
                    order,
                } => {
                    let ty = func.value_type(*val).unwrap();
                    let lt = ll_type(ty)?;
                    let ll_op = ll_atomic_rmw_op(*op);
                    let ord = ll_mem_order(*order);
                    let align = ty.byte_size().unwrap();
                    writeln!(
                        out,
                        "  {} = atomicrmw {ll_op} ptr {}, {lt} {} {ord}, align {align}",
                        ll_val(*dst),
                        ll_val(*addr),
                        ll_val(*val)
                    )
                    .unwrap();
                }
                Inst::AtomicCmpxchg {
                    dsts,
                    addr,
                    expected,
                    desired,
                    success,
                    failure,
                } => {
                    let ty = func.value_type(*expected).unwrap();
                    let lt = ll_type(ty)?;
                    let succ = ll_mem_order(*success);
                    let fail = ll_mem_order(*failure);
                    let align = ty.byte_size().unwrap();
                    let agg = next_tmp();
                    writeln!(
                        out,
                        "  {agg} = cmpxchg ptr {}, {lt} {}, {lt} {} {succ} {fail}, align {align}",
                        ll_val(*addr),
                        ll_val(*expected),
                        ll_val(*desired)
                    )
                    .unwrap();
                    writeln!(
                        out,
                        "  {} = extractvalue {{ {lt}, i1 }} {agg}, 0",
                        ll_val(dsts[0])
                    )
                    .unwrap();
                    writeln!(
                        out,
                        "  {} = extractvalue {{ {lt}, i1 }} {agg}, 1",
                        ll_val(dsts[1])
                    )
                    .unwrap();
                }
                Inst::Fence { order } => {
                    writeln!(out, "  fence {}", ll_mem_order(*order)).unwrap();
                }
                Inst::Call {
                    dsts,
                    callee,
                    args,
                    arg_attrs,
                } => {
                    let info = ll_callee_info(module, *callee);
                    let cc_str = if info.is_tail { "tailcc " } else { "" };
                    let ret_lt = ll_ret_type(info.rets)?;
                    let ret_attr = ll_ret_attr(info.rets, info.ret_noundef);
                    let mut arg_str = String::new();
                    for (i, &a) in args.iter().enumerate() {
                        if i > 0 {
                            arg_str.push_str(", ");
                        }
                        let aty = func.value_type(a).unwrap();
                        arg_str.push_str(ll_type(aty)?);
                        let attr = info
                            .param_attrs
                            .get(i)
                            .copied()
                            .flatten()
                            .or_else(|| arg_attrs.get(i).copied().flatten());
                        format_ll_param_attrs(aty, attr, &mut arg_str);
                        write!(arg_str, " {}", ll_val(a)).unwrap();
                    }
                    let call_sig = if info.variadic {
                        let fixed = info.fixed_params.unwrap_or(&[]);
                        let mut sig = String::from("(");
                        for (i, &p) in fixed.iter().enumerate() {
                            if i > 0 {
                                sig.push_str(", ");
                            }
                            sig.push_str(ll_type(p)?);
                        }
                        if !fixed.is_empty() {
                            sig.push_str(", ");
                        }
                        sig.push_str("...) ");
                        sig
                    } else {
                        String::new()
                    };
                    let sym = &info.sym;
                    match dsts.len() {
                        0 => writeln!(out, "  call {cc_str}void {call_sig}@{sym}({arg_str})")
                            .unwrap(),
                        1 => writeln!(
                            out,
                            "  {} = call {cc_str}{ret_attr}{ret_lt} {call_sig}@{sym}({arg_str})",
                            ll_val(dsts[0])
                        )
                        .unwrap(),
                        _ => {
                            let agg = next_tmp();
                            writeln!(
                                out,
                                "  {agg} = call {cc_str}{ret_lt} {call_sig}@{sym}({arg_str})"
                            )
                            .unwrap();
                            for (idx, &d) in dsts.iter().enumerate() {
                                writeln!(
                                    out,
                                    "  {} = extractvalue {ret_lt} {agg}, {idx}",
                                    ll_val(d)
                                )
                                .unwrap();
                            }
                        }
                    }
                }
                Inst::CallIndirect {
                    dsts,
                    callee_ptr,
                    param_tys: _,
                    param_attrs,
                    ret_tys,
                    args,
                } => {
                    let ret_lt = ll_ret_type(ret_tys)?;
                    let ret_attr = ll_ret_attr(ret_tys, false);
                    let mut arg_str = String::new();
                    for (i, &a) in args.iter().enumerate() {
                        if i > 0 {
                            arg_str.push_str(", ");
                        }
                        let aty = func.value_type(a).unwrap();
                        arg_str.push_str(ll_type(aty)?);
                        format_ll_param_attrs(
                            aty,
                            param_attrs.get(i).copied().flatten(),
                            &mut arg_str,
                        );
                        write!(arg_str, " {}", ll_val(a)).unwrap();
                    }
                    let fp = ll_val(*callee_ptr);
                    match dsts.len() {
                        0 => writeln!(out, "  call void {fp}({arg_str})").unwrap(),
                        1 => writeln!(
                            out,
                            "  {} = call {ret_attr}{ret_lt} {fp}({arg_str})",
                            ll_val(dsts[0])
                        )
                        .unwrap(),
                        _ => {
                            let agg = next_tmp();
                            writeln!(out, "  {agg} = call {ret_lt} {fp}({arg_str})").unwrap();
                            for (idx, &d) in dsts.iter().enumerate() {
                                writeln!(
                                    out,
                                    "  {} = extractvalue {ret_lt} {agg}, {idx}",
                                    ll_val(d)
                                )
                                .unwrap();
                            }
                        }
                    }
                }
                _ => {
                    return Err(BackendError::Codegen {
                        func: func.name.clone(),
                        message: "unlowered high-level instruction reached LLVM backend".into(),
                    });
                }
            }
            if let Some(lid) = inst_loc_id {
                append_dbg_to_range(out, inst_start_len, lid);
                for &res in inst.results() {
                    if let Some(dvs) = inst_dbg_vars.get(&res) {
                        for (ty, var_id, vloc_opt) in dvs {
                            let vloc =
                                if let (Some(dw), Some((sp_id, sp_file_id, fn_line)), Some(vl)) =
                                    (dwarf.as_deref_mut(), fn_dbg, vloc_opt.as_ref())
                                {
                                    dw.intern_loc(sp_id, sp_file_id, Some(vl), fn_line)
                                } else {
                                    lid
                                };
                            emit_ll_dbg_value(
                                out,
                                use_dbg_records,
                                ll_type(*ty)?,
                                res,
                                *var_id,
                                vloc,
                            );
                        }
                    }
                }
            }
        }

        let term_start_len = out.len();
        let term_loc_id = if let (Some(dw), Some((sp_id, sp_file_id, fn_line))) =
            (dwarf.as_deref_mut(), fn_dbg)
        {
            let explicit_loc = match &block.term {
                Term::Trap { loc: Some(l), .. } => Some(l),
                _ => block.term_loc.as_ref(),
            };
            if let Some(l) = explicit_loc {
                Some(dw.intern_loc(sp_id, sp_file_id, Some(l), fn_line))
            } else {
                last_block_loc_id
            }
        } else {
            None
        };
        let loop_suffix = match loop_md_map.get(&bi) {
            Some(&lid) => format!(", !llvm.loop !{lid}"),
            None => String::new(),
        };
        match &block.term {
            Term::Br(t) => writeln!(
                out,
                "  br label %{}{loop_suffix}",
                ll_block(func, t.block.0 as usize)
            )
            .unwrap(),
            Term::BrIf {
                cond,
                then_target,
                else_target,
            } => {
                let then_lbl = ll_block(func, then_target.block.0 as usize);
                let else_lbl = ll_block(func, else_target.block.0 as usize);
                if then_target.block == else_target.block {
                    if then_target.args == else_target.args {
                        writeln!(out, "  br label %{then_lbl}{loop_suffix}").unwrap();
                    } else {
                        let tramp = format!("{}_else_edge", final_block_labels[bi]);
                        writeln!(
                            out,
                            "  br i1 {}, label %{then_lbl}, label %{tramp}{loop_suffix}",
                            ll_val(*cond)
                        )
                        .unwrap();
                        writeln!(out, "{tramp}:").unwrap();
                        writeln!(out, "  br label %{else_lbl}").unwrap();
                    }
                } else {
                    writeln!(
                        out,
                        "  br i1 {}, label %{then_lbl}, label %{else_lbl}{loop_suffix}",
                        ll_val(*cond)
                    )
                    .unwrap();
                }
            }
            Term::Switch {
                scrutinee,
                default,
                cases,
            } => {
                let sty = func.value_type(*scrutinee).unwrap();
                let slt = ll_type(sty)?;
                let def_lbl = ll_block(func, default.block.0 as usize);
                let edge_list = &switch_edges[&bi];
                writeln!(
                    out,
                    "  switch {slt} {}, label %{def_lbl} [",
                    ll_val(*scrutinee)
                )
                .unwrap();
                for ((val, _), (edge_lbl, _)) in cases.iter().zip(edge_list.iter()) {
                    let norm_val: i64 = match sty {
                        Type::I8 | Type::U8 => (*val as i8) as i64,
                        Type::I16 | Type::U16 => (*val as i16) as i64,
                        Type::I32 | Type::U32 => (*val as i32) as i64,
                        Type::I64 | Type::U64 | Type::I128 | Type::U128 => *val,
                        _ => unreachable!(),
                    };
                    writeln!(out, "    {slt} {norm_val}, label %{edge_lbl}").unwrap();
                }
                writeln!(out, "  ]").unwrap();
                for (tramp_lbl, maybe_real) in edge_list {
                    if let Some(real_lbl) = maybe_real {
                        writeln!(out, "{tramp_lbl}:").unwrap();
                        writeln!(out, "  br label %{real_lbl}").unwrap();
                    }
                }
            }
            Term::Ret(vals) => {
                if emit_lifetimes {
                    for &(dst, size, _) in &hoisted_allocas {
                        writeln!(
                            out,
                            "  call void @llvm.lifetime.end.p0(i64 {size}, ptr {})",
                            ll_val(dst)
                        )
                        .unwrap();
                    }
                }
                match vals.len() {
                    0 => writeln!(out, "  ret void").unwrap(),
                    1 => writeln!(out, "  ret {} {}", ll_type(func.rets[0])?, ll_val(vals[0]))
                        .unwrap(),
                    _ => {
                        let mut cur = "poison".to_string();
                        for (idx, (&v, &rty)) in vals.iter().zip(func.rets.iter()).enumerate() {
                            let nxt = next_tmp();
                            writeln!(
                                out,
                                "  {nxt} = insertvalue {fn_ret_lt} {cur}, {} {}, {idx}",
                                ll_type(rty)?,
                                ll_val(v)
                            )
                            .unwrap();
                            cur = nxt;
                        }
                        writeln!(out, "  ret {fn_ret_lt} {cur}").unwrap();
                    }
                }
            }
            Term::TailCall { callee, args } => {
                let info = ll_callee_info(module, *callee);
                let sym = &info.sym;
                let caller_has_byval = func
                    .param_attrs
                    .iter()
                    .any(|a| matches!(a, Some(ParamAttr::ByVal { .. })));
                let must = if func.is_tail && info.is_tail {
                    "musttail "
                } else if hoisted_allocas.is_empty() && !caller_has_byval {
                    "tail "
                } else {
                    ""
                };
                let cc_str = if info.is_tail { "tailcc " } else { "" };
                let ret_lt = ll_ret_type(info.rets)?;
                let ret_attr = ll_ret_attr(info.rets, info.ret_noundef);
                let mut arg_str = String::new();
                for (i, &a) in args.iter().enumerate() {
                    if i > 0 {
                        arg_str.push_str(", ");
                    }
                    let aty = func.value_type(a).unwrap();
                    arg_str.push_str(ll_type(aty)?);
                    format_ll_param_attrs(
                        aty,
                        info.param_attrs.get(i).copied().flatten(),
                        &mut arg_str,
                    );
                    write!(arg_str, " {}", ll_val(a)).unwrap();
                }
                if info.rets.is_empty() {
                    writeln!(out, "  {must}call {cc_str}void @{sym}({arg_str})").unwrap();
                    if emit_lifetimes {
                        for &(dst, size, _) in &hoisted_allocas {
                            writeln!(
                                out,
                                "  call void @llvm.lifetime.end.p0(i64 {size}, ptr {})",
                                ll_val(dst)
                            )
                            .unwrap();
                        }
                    }
                    writeln!(out, "  ret void").unwrap();
                } else {
                    let res = next_tmp();
                    writeln!(
                        out,
                        "  {res} = {must}call {cc_str}{ret_attr}{ret_lt} @{sym}({arg_str})"
                    )
                    .unwrap();
                    if emit_lifetimes {
                        for &(dst, size, _) in &hoisted_allocas {
                            writeln!(
                                out,
                                "  call void @llvm.lifetime.end.p0(i64 {size}, ptr {})",
                                ll_val(dst)
                            )
                            .unwrap();
                        }
                    }
                    writeln!(out, "  ret {ret_lt} {res}").unwrap();
                }
            }
            Term::TailCallIndirect {
                callee_ptr,
                param_tys: _,
                ret_tys,
                args,
            } => {
                let caller_has_byval = func
                    .param_attrs
                    .iter()
                    .any(|a| matches!(a, Some(ParamAttr::ByVal { .. })));
                let must = if func.is_tail {
                    "musttail "
                } else if hoisted_allocas.is_empty() && !caller_has_byval {
                    "tail "
                } else {
                    ""
                };
                let ret_lt = ll_ret_type(ret_tys)?;
                let ret_attr = ll_ret_attr(ret_tys, false);
                let mut arg_str = String::new();
                for (i, &a) in args.iter().enumerate() {
                    if i > 0 {
                        arg_str.push_str(", ");
                    }
                    let aty = func.value_type(a).unwrap();
                    arg_str.push_str(ll_type(aty)?);
                    format_ll_param_attrs(aty, None, &mut arg_str);
                    write!(arg_str, " {}", ll_val(a)).unwrap();
                }
                let fp = ll_val(*callee_ptr);
                if ret_tys.is_empty() {
                    writeln!(out, "  {must}call tailcc void {fp}({arg_str})").unwrap();
                    if emit_lifetimes {
                        for &(dst, size, _) in &hoisted_allocas {
                            writeln!(
                                out,
                                "  call void @llvm.lifetime.end.p0(i64 {size}, ptr {})",
                                ll_val(dst)
                            )
                            .unwrap();
                        }
                    }
                    writeln!(out, "  ret void").unwrap();
                } else {
                    let res = next_tmp();
                    writeln!(
                        out,
                        "  {res} = {must}call tailcc {ret_attr}{ret_lt} {fp}({arg_str})"
                    )
                    .unwrap();
                    if emit_lifetimes {
                        for &(dst, size, _) in &hoisted_allocas {
                            writeln!(
                                out,
                                "  call void @llvm.lifetime.end.p0(i64 {size}, ptr {})",
                                ll_val(dst)
                            )
                            .unwrap();
                        }
                    }
                    writeln!(out, "  ret {ret_lt} {res}").unwrap();
                }
            }
            Term::Trap { message, loc } => {
                emit_ll_trap_call(
                    message,
                    loc.as_ref()
                        .or(block.term_loc.as_ref())
                        .or(func.source_loc.as_ref()),
                    module.trap_handler.is_some(),
                    trap_strings,
                    trap_helper_sym,
                    out,
                );
            }
            Term::Unreachable => {
                writeln!(out, "  unreachable").unwrap();
            }
            Term::Unterminated => {
                return Err(BackendError::Codegen {
                    func: func.name.clone(),
                    message: format!("unterminated block `{}` reached LLVM backend", block.name),
                });
            }
        }
        if let Some(lid) = term_loc_id {
            append_dbg_to_range(out, term_start_len, lid);
        }
    }

    writeln!(out, "}}").unwrap();
    Ok(())
}

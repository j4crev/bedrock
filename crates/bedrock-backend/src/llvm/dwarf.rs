use std::collections::HashMap;
use std::fmt::Write;
use std::path::Path;

use bedrock_ir::{
    DebugTypeId, DebugTypeKind, DebugTypeRef, Function, Module, SourceLoc, Type, ValueId,
};

use super::ll_val;

pub(super) fn escape_md_str(s: &str) -> String {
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

pub(super) struct DwarfBuilder {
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
    pub(super) fn new(start_md: usize, primary_file: &str, optimized: bool) -> Self {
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

    pub(super) fn alloc_md(&mut self, rhs: String) -> usize {
        let id = self.next_md;
        self.next_md += 1;
        self.md_lines.push(format!("!{id} = {rhs}"));
        id
    }

    pub(super) fn reserve_md(&mut self) -> usize {
        let id = self.next_md;
        self.next_md += 1;
        id
    }

    pub(super) fn define_md(&mut self, id: usize, rhs: String) {
        self.md_lines.push(format!("!{id} = {rhs}"));
    }

    pub(super) fn intern_file(&mut self, path: &str) -> usize {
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

    pub(super) fn intern_type(&mut self, ty: Type) -> Option<usize> {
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

    pub(super) fn debug_type_ref_size_bits(module: &Module, r: &DebugTypeRef) -> u64 {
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

    pub(super) fn intern_debug_type_ref(
        &mut self,
        module: &Module,
        r: &DebugTypeRef,
    ) -> Option<usize> {
        match r {
            DebugTypeRef::Primitive(ty) => self.intern_type(*ty),
            DebugTypeRef::Named(tid) => self.intern_debug_type(module, *tid),
        }
    }

    pub(super) fn intern_debug_type(&mut self, module: &Module, tid: DebugTypeId) -> Option<usize> {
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

    pub(super) fn build_subroutine_type(&mut self, module: &Module, func: &Function) -> usize {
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

    pub(super) fn add_subprogram(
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

    pub(super) fn intern_loc(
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn add_local_var(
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

    pub(super) fn finish_lines(self) -> Vec<String> {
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

pub(super) fn append_dbg_to_range(
    out: &mut String,
    start_len: usize,
    loc_id: usize,
    scratch: &mut String,
) {
    if out.len() <= start_len {
        return;
    }
    scratch.clear();
    scratch.push_str(&out[start_len..]);
    out.truncate(start_len);
    for line in scratch.split_inclusive('\n') {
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

pub(super) fn emit_ll_dbg_value(
    out: &mut String,
    use_dbg_records: bool,
    ll_ty: &str,
    val: impl std::fmt::Display,
    var_id: usize,
    vloc: usize,
) {
    if use_dbg_records {
        writeln!(
            out,
            "  #dbg_value({ll_ty} {val}, !{var_id}, !DIExpression(), !{vloc})",
        )
        .unwrap();
    } else {
        writeln!(
            out,
            "  call void @llvm.dbg.value(metadata {ll_ty} {val}, metadata !{var_id}, metadata !DIExpression()), !dbg !{vloc}",
        )
        .unwrap();
    }
}

pub(super) fn emit_ll_dbg_declare(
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

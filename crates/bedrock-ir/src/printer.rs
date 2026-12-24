use std::fmt::Write;

use crate::ir::{
    BlockId, BranchHint, BranchTarget, Callee, DataDecl, DataInit, DataLinkage, DataRelocTarget,
    DebugTypeDecl, DebugTypeKind, DebugTypeRef, FastMathFlags, FnAttrs, FnLinkage, Function,
    InlineHint, Inst, LoopHint, MemAttrs, MemoryEffect, Module, SourceLoc, TbaaTypeDecl, Term,
    Type, UnrollHint, ValueId,
};

fn format_escaped_bytes(bytes: &[u8], out: &mut String) {
    out.push('"');
    for &b in bytes {
        match b {
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            b'\0' => out.push_str("\\0"),
            0x20..=0x7e => out.push(b as char),
            other => write!(out, "\\x{other:02x}").unwrap(),
        }
    }
    out.push('"');
}

fn format_escaped_str(s: &str, out: &mut String) {
    format_escaped_bytes(s.as_bytes(), out);
}

fn format_opt_loc(loc: Option<&SourceLoc>, out: &mut String) {
    if let Some(l) = loc {
        out.push_str(" @loc(");
        format_escaped_str(&l.file, out);
        write!(out, ":{}:{})", l.line, l.col).unwrap();
    }
}

/// Formats a Bedrock IR module into canonical `.brir` text.
pub fn format_module(module: &Module) -> String {
    let mut out = String::new();

    for d in &module.data {
        format_data_decl(module, d, &mut out);
    }
    if !module.data.is_empty()
        && (!module.soas.is_empty()
            || !module.debug_types.is_empty()
            || !module.tbaa_types.is_empty()
            || !module.externs.is_empty()
            || !module.functions.is_empty())
    {
        out.push('\n');
    }

    for soa in &module.soas {
        write!(out, "soa @{} {{ ", soa.name).unwrap();
        for (i, field) in soa.fields.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            write!(out, "{}: ", field.name).unwrap();
            format_type(module, field.ty, &mut out);
        }
        writeln!(out, " }}").unwrap();
    }

    if !module.soas.is_empty()
        && (!module.debug_types.is_empty()
            || !module.tbaa_types.is_empty()
            || !module.externs.is_empty()
            || !module.functions.is_empty())
    {
        out.push('\n');
    }

    for dt in &module.debug_types {
        format_debug_type_decl(module, dt, &mut out);
    }

    if !module.debug_types.is_empty()
        && (!module.tbaa_types.is_empty()
            || !module.externs.is_empty()
            || !module.functions.is_empty())
    {
        out.push('\n');
    }

    for tb in &module.tbaa_types {
        format_tbaa_decl(module, tb, &mut out);
    }

    if !module.tbaa_types.is_empty() && (!module.externs.is_empty() || !module.functions.is_empty())
    {
        out.push('\n');
    }

    for ext in &module.externs {
        write!(out, "extern fn @{}", ext.name).unwrap();
        let default_sym = Module::default_extern_symbol(&ext.name);
        if ext.symbol != default_sym {
            out.push_str(" = ");
            format_escaped_str(&ext.symbol, &mut out);
        }
        out.push('(');
        for (i, &ty) in ext.params.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            format_type(module, ty, &mut out);
            if let Some(attr) = ext.param_attr(i) {
                write!(out, " {attr}").unwrap();
            }
        }
        if ext.variadic {
            if !ext.params.is_empty() {
                out.push_str(", ");
            }
            out.push_str("...");
        }
        out.push_str(") -> ");
        format_ret_types(module, &ext.rets, &mut out);
        format_fn_attrs(ext.attrs, &mut out);
        out.push('\n');
    }

    if !module.externs.is_empty() && (module.trap_handler.is_some() || !module.functions.is_empty())
    {
        out.push('\n');
    }

    if let Some(handler) = module.trap_handler {
        let hname = match handler {
            Callee::Func(id) => module
                .functions
                .get(id.0 as usize)
                .map(|f| f.name.as_str())
                .unwrap_or("?"),
            Callee::Extern(id) => module
                .externs
                .get(id.0 as usize)
                .map(|e| e.name.as_str())
                .unwrap_or("?"),
        };
        writeln!(out, "trap_handler @{hname}").unwrap();
        if !module.functions.is_empty() {
            out.push('\n');
        }
    }

    for (fi, func) in module.functions.iter().enumerate() {
        if fi > 0 {
            out.push('\n');
        }
        format_function(module, func, &mut out);
    }

    out
}

fn format_data_decl(module: &Module, d: &DataDecl, out: &mut String) {
    let tls_kw = if d.thread_local { "tls " } else { "" };
    let mut_kw = if d.writable { "mut " } else { "" };
    let ua_kw = if d.unnamed_addr { "unnamed_addr " } else { "" };
    match d.linkage {
        DataLinkage::Local => write!(out, "data {tls_kw}{mut_kw}{ua_kw}@{}", d.name).unwrap(),
        DataLinkage::Export => {
            write!(out, "export data {tls_kw}{mut_kw}{ua_kw}@{}", d.name).unwrap()
        }
        DataLinkage::LinkOnce => {
            write!(out, "linkonce data {tls_kw}{mut_kw}{ua_kw}@{}", d.name).unwrap()
        }
        DataLinkage::Extern => {
            write!(out, "extern data {tls_kw}{mut_kw}{ua_kw}@{}", d.name).unwrap();
            let default_sym = DataDecl::default_symbol(&d.name, DataLinkage::Extern);
            if d.symbol != default_sym {
                out.push_str(" = ");
                format_escaped_str(&d.symbol, out);
            }
            out.push('\n');
            return;
        }
    }
    if d.align != 1 {
        write!(out, " align {}", d.align).unwrap();
    }
    out.push_str(" = ");
    match d.items.as_slice() {
        [DataInit::Bytes(bytes)] => format_escaped_bytes(bytes, out),
        [DataInit::Zero(n)] => write!(out, "zero {n}").unwrap(),
        items => {
            out.push_str("[ ");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                match item {
                    DataInit::Bytes(bytes) => format_escaped_bytes(bytes, out),
                    DataInit::Zero(n) => write!(out, "zero {n}").unwrap(),
                    DataInit::SymAddr { target, addend } => {
                        match *target {
                            DataRelocTarget::Data(id) => {
                                let name = module
                                    .data
                                    .get(id.0 as usize)
                                    .map(|x| x.name.as_str())
                                    .unwrap_or("?");
                                write!(out, "data @{name}").unwrap();
                            }
                            DataRelocTarget::Func(id) => {
                                let name = module
                                    .functions
                                    .get(id.0 as usize)
                                    .map(|x| x.name.as_str())
                                    .unwrap_or("?");
                                write!(out, "func @{name}").unwrap();
                            }
                            DataRelocTarget::TailFunc(id) => {
                                let name = module
                                    .functions
                                    .get(id.0 as usize)
                                    .map(|x| x.name.as_str())
                                    .unwrap_or("?");
                                write!(out, "tail_func @{name}").unwrap();
                            }
                            DataRelocTarget::Extern(id) => {
                                let name = module
                                    .externs
                                    .get(id.0 as usize)
                                    .map(|x| x.name.as_str())
                                    .unwrap_or("?");
                                write!(out, "extern @{name}").unwrap();
                            }
                        }
                        if *addend > 0 {
                            write!(out, " + {addend}").unwrap();
                        } else if *addend < 0 {
                            write!(out, " - {}", addend.unsigned_abs()).unwrap();
                        }
                    }
                }
            }
            out.push_str(" ]");
        }
    }
    out.push('\n');
}

fn format_type(module: &Module, ty: Type, out: &mut String) {
    match ty {
        Type::Soa(id) => {
            if let Some(s) = module.soa_schema(id) {
                write!(out, "soa<@{}>", s.name).unwrap();
            } else {
                write!(out, "{ty}").unwrap();
            }
        }
        other => write!(out, "{other}").unwrap(),
    }
}

fn format_ret_types(module: &Module, rets: &[Type], out: &mut String) {
    match rets.len() {
        0 => out.push_str("void"),
        1 => format_type(module, rets[0], out),
        _ => {
            out.push('(');
            for (i, &ty) in rets.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                format_type(module, ty, out);
            }
            out.push(')');
        }
    }
}

fn format_tbaa_decl(module: &Module, tb: &TbaaTypeDecl, out: &mut String) {
    write!(out, "tbaa @{}", tb.name).unwrap();
    if let Some(pid) = tb.parent {
        if let Some(parent) = module.tbaa_type(pid) {
            write!(out, " : @{}", parent.name).unwrap();
        } else {
            write!(out, " : @tbaa#{}", pid.0).unwrap();
        }
    }
    out.push('\n');
}

fn format_fn_attrs(attrs: FnAttrs, out: &mut String) {
    if attrs.is_default() {
        return;
    }
    out.push_str(" [");
    let mut first = true;
    let mut push = |tok: &str, out: &mut String| {
        if !first {
            out.push_str(", ");
        }
        out.push_str(tok);
        first = false;
    };
    match attrs.memory {
        MemoryEffect::Default => {}
        MemoryEffect::None => push("pure", out),
        MemoryEffect::Read => push("readonly", out),
        MemoryEffect::ArgMemRead => push("argmem_read", out),
        MemoryEffect::ArgMemReadWrite => push("argmem_readwrite", out),
    }
    if attrs.willreturn {
        push("willreturn", out);
    }
    if attrs.speculatable {
        push("speculatable", out);
    }
    if attrs.ret_noundef {
        push("noundef", out);
    }
    match attrs.inline {
        InlineHint::Default => {}
        InlineHint::NoInline => push("noinline", out),
        InlineHint::AlwaysInline => push("alwaysinline", out),
    }
    if attrs.cold {
        push("cold", out);
    }
    out.push(']');
}

fn format_fmf_suffix(fmf: FastMathFlags, out: &mut String) {
    if !fmf.is_empty() {
        out.push(' ');
        out.push_str(&fmf.format_tokens());
    }
}

fn format_loop_hint(hint: Option<LoopHint>, out: &mut String) {
    let Some(h) = hint else {
        return;
    };
    if h.is_empty() {
        return;
    }
    out.push_str(" [loop(");
    let mut first = true;
    let mut sep = |out: &mut String| {
        if !first {
            out.push_str(", ");
        }
        first = false;
    };
    if let Some(v) = h.vectorize {
        sep(out);
        if v {
            out.push_str("vectorize");
        } else {
            out.push_str("vectorize=false");
        }
    }
    if let Some(w) = h.vectorize_width {
        sep(out);
        write!(out, "vectorize_width={w}").unwrap();
    }
    if let Some(ic) = h.interleave_count {
        sep(out);
        write!(out, "interleave={ic}").unwrap();
    }
    if let Some(u) = h.unroll {
        sep(out);
        match u {
            UnrollHint::Disable => out.push_str("unroll=disable"),
            UnrollHint::Full => out.push_str("unroll=full"),
            UnrollHint::Count(n) => write!(out, "unroll={n}").unwrap(),
        }
    }
    if h.parallel {
        sep(out);
        out.push_str("parallel");
    }
    out.push_str(")]");
}

fn format_mem_attrs(module: &Module, attrs: MemAttrs, out: &mut String) {
    if attrs.is_default() {
        return;
    }
    out.push_str(" [");
    let mut first = true;
    let mut sep = |out: &mut String| {
        if !first {
            out.push_str(", ");
        }
        first = false;
    };
    if let Some(r) = attrs.alias_region {
        sep(out);
        write!(out, "region={r}").unwrap();
    }
    if attrs.readonly {
        sep(out);
        out.push_str("readonly");
    }
    if attrs.volatile {
        sep(out);
        out.push_str("volatile");
    }
    if let Some(a) = attrs.align {
        sep(out);
        write!(out, "align={a}").unwrap();
    }
    if attrs.nonnull {
        sep(out);
        out.push_str("nonnull");
    }
    if let Some((lo, hi)) = attrs.range {
        sep(out);
        write!(out, "range={lo}..{hi}").unwrap();
    }
    if let Some(tid) = attrs.tbaa {
        sep(out);
        if let Some(tb) = module.tbaa_type(tid) {
            write!(out, "tbaa=@{}", tb.name).unwrap();
        } else {
            write!(out, "tbaa=@tbaa#{}", tid.0).unwrap();
        }
    }
    out.push(']');
}

fn compute_val_names(func: &Function) -> Vec<String> {
    let mut explicit_used: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut names = vec![String::new(); func.value_types.len()];

    // Reserve unique explicit names first so unnamed values never collide with them.
    for (idx, opt_name) in func.value_names.iter().enumerate() {
        if let Some(name) = opt_name {
            if explicit_used.insert(name.as_str()) {
                let mut s = String::with_capacity(name.len() + 1);
                s.push('%');
                s.push_str(name);
                names[idx] = s;
            }
        }
    }
    let mut extra_used: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (idx, slot) in names.iter_mut().enumerate() {
        if !slot.is_empty() {
            continue;
        }
        let candidate = format!("v{idx}");
        if !explicit_used.contains(candidate.as_str()) && !extra_used.contains(&candidate) {
            let mut s = String::with_capacity(candidate.len() + 1);
            s.push('%');
            s.push_str(&candidate);
            *slot = s;
            continue;
        }
        let mut suffix = 0u32;
        loop {
            let cand = format!("v{idx}_{suffix}");
            if !explicit_used.contains(cand.as_str()) && extra_used.insert(cand.clone()) {
                let mut s = String::with_capacity(cand.len() + 1);
                s.push('%');
                s.push_str(&cand);
                *slot = s;
                break;
            }
            suffix += 1;
        }
    }
    names
}

fn val_name(names: &[String], v: ValueId) -> &str {
    names.get(v.0 as usize).map(String::as_str).unwrap_or("%?")
}

fn callee_name(module: &Module, callee: Callee) -> &str {
    match callee {
        Callee::Func(id) => module
            .functions
            .get(id.0 as usize)
            .map(|f| f.name.as_str())
            .unwrap_or("?"),
        Callee::Extern(id) => module
            .externs
            .get(id.0 as usize)
            .map(|e| e.name.as_str())
            .unwrap_or("?"),
    }
}

fn format_target(func: &Function, names: &[String], target: &BranchTarget, out: &mut String) {
    let bname = func
        .blocks
        .get(target.block.0 as usize)
        .map(|b| b.name.as_str())
        .unwrap_or("?");
    out.push_str(bname);
    out.push('(');
    for (i, &arg) in target.args.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(val_name(names, arg));
    }
    out.push(')');
}

fn format_dsts(names: &[String], dsts: &[ValueId], out: &mut String) {
    if !dsts.is_empty() {
        for (i, &d) in dsts.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(val_name(names, d));
        }
        out.push_str(" = ");
    }
}

fn format_debug_type_ref(module: &Module, ty: &DebugTypeRef, out: &mut String) {
    match ty {
        DebugTypeRef::Primitive(t) => format_type(module, *t, out),
        DebugTypeRef::Named(id) => {
            if let Some(d) = module.debug_type(*id) {
                write!(out, "@{}", d.name).unwrap();
            } else {
                write!(out, "@dbg_type#{}", id.0).unwrap();
            }
        }
    }
}

fn format_debug_type_decl(module: &Module, dt: &DebugTypeDecl, out: &mut String) {
    write!(out, "dbg_type @{} = ", dt.name).unwrap();
    match &dt.kind {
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
            let kw = if matches!(dt.kind, DebugTypeKind::Struct { .. }) {
                "struct"
            } else {
                "union"
            };
            write!(out, "{kw} size {size_bytes} align {align_bytes} {{ ").unwrap();
            for (i, f) in fields.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write!(out, "{}: ", f.name).unwrap();
                format_debug_type_ref(module, &f.ty, out);
                write!(out, " offset {}", f.offset_bytes).unwrap();
            }
            writeln!(out, " }}").unwrap();
        }
        DebugTypeKind::Array {
            elem,
            count,
            size_bytes,
            align_bytes,
        } => {
            out.push_str("array ");
            format_debug_type_ref(module, elem, out);
            writeln!(out, "[{count}] size {size_bytes} align {align_bytes}").unwrap();
        }
        DebugTypeKind::Pointer { pointee } => {
            out.push_str("ptr ");
            format_debug_type_ref(module, pointee, out);
            out.push('\n');
        }
    }
}

fn format_function(module: &Module, func: &Function, out: &mut String) {
    let names = compute_val_names(func);
    match func.linkage {
        FnLinkage::Export if func.name != "main" => out.push_str("export "),
        FnLinkage::LinkOnce => out.push_str("linkonce "),
        _ => {}
    }
    if func.is_tail {
        out.push_str("tail ");
    }
    write!(out, "fn @{}(", func.name).unwrap();
    for (i, &param) in func.params.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let ty = func.value_type(param).unwrap_or(Type::Void);
        write!(out, "{}: ", val_name(&names, param)).unwrap();
        format_type(module, ty, out);
        if let Some(attr) = func.param_attr(i) {
            write!(out, " {attr}").unwrap();
        }
    }
    out.push_str(") -> ");
    format_ret_types(module, &func.rets, out);
    format_fn_attrs(func.attrs, out);
    format_opt_loc(func.source_loc.as_ref(), out);
    writeln!(out, " {{").unwrap();

    for dv in &func.debug_vars {
        out.push_str("  dbg_var ");
        format_escaped_str(&dv.name, out);
        write!(out, " = {}", val_name(&names, dv.value)).unwrap();
        if let Some(tid) = dv.dbg_type {
            if let Some(dt) = module.debug_type(tid) {
                write!(out, " : @{}", dt.name).unwrap();
            } else {
                write!(out, " : @dbg_type#{}", tid.0).unwrap();
            }
        }
        if let Some(arg_idx) = dv.arg_index {
            write!(out, " arg {arg_idx}").unwrap();
        }
        format_opt_loc(dv.loc.as_ref(), out);
        out.push('\n');
    }

    for (bi, block) in func.blocks.iter().enumerate() {
        if bi > 0 {
            out.push('\n');
        }
        write!(out, "  {}", block.name).unwrap();
        if !block.params.is_empty() {
            out.push('(');
            for (i, &p) in block.params.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let ty = func.value_type(p).unwrap_or(Type::Void);
                write!(out, "{}: ", val_name(&names, p)).unwrap();
                format_type(module, ty, out);
            }
            out.push(')');
        }
        writeln!(out, ":").unwrap();

        for (ii, inst) in block.insts.iter().enumerate() {
            let line_start = out.len();
            out.push_str("    ");
            match inst {
                Inst::IConst { dst, ty, value } => {
                    write!(out, "{} = iconst ", val_name(&names, *dst)).unwrap();
                    format_type(module, *ty, out);
                    if *ty == Type::U128 {
                        writeln!(out, " {}", *value as u128).unwrap();
                    } else {
                        writeln!(out, " {value}").unwrap();
                    }
                }
                Inst::FConst { dst, ty, bits } => {
                    let val_str = match ty {
                        Type::F32 => {
                            let v = f32::from_bits(*bits as u32);
                            if v.is_nan() {
                                if v.is_sign_negative() {
                                    "-nan".to_string()
                                } else {
                                    "nan".to_string()
                                }
                            } else if v.is_infinite() {
                                if v.is_sign_negative() {
                                    "-inf".to_string()
                                } else {
                                    "inf".to_string()
                                }
                            } else {
                                format!("{v:?}")
                            }
                        }
                        Type::F64 => {
                            let v = f64::from_bits(*bits);
                            if v.is_nan() {
                                if v.is_sign_negative() {
                                    "-nan".to_string()
                                } else {
                                    "nan".to_string()
                                }
                            } else if v.is_infinite() {
                                if v.is_sign_negative() {
                                    "-inf".to_string()
                                } else {
                                    "inf".to_string()
                                }
                            } else {
                                format!("{v:?}")
                            }
                        }
                        _ => "0.0".to_string(),
                    };
                    writeln!(out, "{} = fconst {ty} {val_str}", val_name(&names, *dst)).unwrap();
                }
                Inst::IntBin {
                    dst,
                    op,
                    lhs,
                    rhs,
                    flags,
                } => {
                    let nsw = if flags.nsw { " nsw" } else { "" };
                    let nuw = if flags.nuw { " nuw" } else { "" };
                    writeln!(
                        out,
                        "{} = {op}{nsw}{nuw} {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *lhs),
                        val_name(&names, *rhs)
                    )
                    .unwrap();
                }
                Inst::IntOverflow { dsts, op, lhs, rhs } => {
                    writeln!(
                        out,
                        "{}, {} = {op} {}, {}",
                        val_name(&names, dsts[0]),
                        val_name(&names, dsts[1]),
                        val_name(&names, *lhs),
                        val_name(&names, *rhs)
                    )
                    .unwrap();
                }
                Inst::FloatUnary { dst, op, val, fmf } => {
                    write!(out, "{} = {op}", val_name(&names, *dst)).unwrap();
                    format_fmf_suffix(*fmf, out);
                    writeln!(out, " {}", val_name(&names, *val)).unwrap();
                }
                Inst::FloatBin {
                    dst,
                    op,
                    lhs,
                    rhs,
                    fmf,
                } => {
                    write!(out, "{} = {op}", val_name(&names, *dst)).unwrap();
                    format_fmf_suffix(*fmf, out);
                    writeln!(
                        out,
                        " {}, {}",
                        val_name(&names, *lhs),
                        val_name(&names, *rhs)
                    )
                    .unwrap();
                }
                Inst::Fma { dst, a, b, c, fmf } => {
                    write!(out, "{} = fma", val_name(&names, *dst)).unwrap();
                    format_fmf_suffix(*fmf, out);
                    writeln!(
                        out,
                        " {}, {}, {}",
                        val_name(&names, *a),
                        val_name(&names, *b),
                        val_name(&names, *c)
                    )
                    .unwrap();
                }
                Inst::Bf16Dot { dst, acc, a, b } => {
                    writeln!(
                        out,
                        "{} = bf16_dot {}, {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *acc),
                        val_name(&names, *a),
                        val_name(&names, *b)
                    )
                    .unwrap();
                }
                Inst::VReduceAdd { dst, val, fmf } => {
                    write!(out, "{} = vreduce_add", val_name(&names, *dst)).unwrap();
                    format_fmf_suffix(*fmf, out);
                    writeln!(out, " {}", val_name(&names, *val)).unwrap();
                }
                Inst::HalfConvert { dst, op, val } => {
                    writeln!(
                        out,
                        "{} = {op} {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::TrapIf { cond, message, loc } => {
                    write!(out, "trap_if {}, ", val_name(&names, *cond)).unwrap();
                    format_escaped_str(message, out);
                    let eff_loc = loc
                        .as_ref()
                        .or_else(|| func.inst_loc(BlockId(bi as u32), ii));
                    format_opt_loc(eff_loc, out);
                    out.push('\n');
                }
                Inst::Assume { cond } => {
                    writeln!(out, "assume {}", val_name(&names, *cond)).unwrap();
                }
                Inst::VScale { dst, ty } => {
                    writeln!(out, "{} = vscale {ty}", val_name(&names, *dst)).unwrap();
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
                    format_dsts(&names, dsts, out);
                    out.push_str("asm");
                    if *side_effects {
                        out.push_str(" sideeffect");
                    }
                    if *align_stack {
                        out.push_str(" alignstack");
                    }
                    if *intel_dialect {
                        out.push_str(" inteldialect");
                    }
                    out.push(' ');
                    format_escaped_str(template, out);
                    out.push_str(", ");
                    format_escaped_str(constraints, out);
                    out.push_str(" (");
                    for (i, &arg) in args.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        out.push_str(val_name(&names, arg));
                    }
                    out.push(')');
                    if !ret_tys.is_empty() {
                        out.push_str(" -> ");
                        format_ret_types(module, ret_tys, out);
                    }
                    out.push('\n');
                }
                Inst::Icmp { dst, op, lhs, rhs } => {
                    writeln!(
                        out,
                        "{} = icmp {op} {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *lhs),
                        val_name(&names, *rhs)
                    )
                    .unwrap();
                }
                Inst::Fcmp {
                    dst,
                    op,
                    lhs,
                    rhs,
                    fmf,
                } => {
                    write!(out, "{} = fcmp", val_name(&names, *dst)).unwrap();
                    format_fmf_suffix(*fmf, out);
                    writeln!(
                        out,
                        " {op} {}, {}",
                        val_name(&names, *lhs),
                        val_name(&names, *rhs)
                    )
                    .unwrap();
                }
                Inst::Select {
                    dst,
                    cond,
                    then_val,
                    else_val,
                } => {
                    writeln!(
                        out,
                        "{} = select {}, {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *cond),
                        val_name(&names, *then_val),
                        val_name(&names, *else_val)
                    )
                    .unwrap();
                }
                Inst::Zext { dst, ty, val } => {
                    writeln!(
                        out,
                        "{} = zext {ty} {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::Sext { dst, ty, val } => {
                    writeln!(
                        out,
                        "{} = sext {ty} {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::Trunc { dst, ty, val } => {
                    writeln!(
                        out,
                        "{} = trunc {ty} {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::IntToFloat {
                    dst,
                    ty,
                    val,
                    signed,
                } => {
                    let op = if *signed { "sitofp" } else { "uitofp" };
                    writeln!(
                        out,
                        "{} = {op} {ty} {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::FloatToInt {
                    dst,
                    ty,
                    val,
                    signed,
                } => {
                    let op = if *signed { "fptosi" } else { "fptoui" };
                    writeln!(
                        out,
                        "{} = {op} {ty} {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::FpExt { dst, ty, val } => {
                    writeln!(
                        out,
                        "{} = fpext {ty} {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::FpTrunc { dst, ty, val } => {
                    writeln!(
                        out,
                        "{} = fptrunc {ty} {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::Bitcast { dst, ty, val } => {
                    writeln!(
                        out,
                        "{} = bitcast {ty} {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::PtrToInt { dst, ty, val } => {
                    writeln!(
                        out,
                        "{} = ptr_to_int {ty} {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::IntToPtr { dst, val } => {
                    writeln!(
                        out,
                        "{} = int_to_ptr {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::Bswap { dst, val } => {
                    writeln!(
                        out,
                        "{} = bswap {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::VSplat { dst, ty, val } => {
                    writeln!(
                        out,
                        "{} = vsplat {ty} {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::VBitmask { dst, val } => {
                    writeln!(
                        out,
                        "{} = vbitmask {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::VExtract { dst, vec, lane } => {
                    writeln!(
                        out,
                        "{} = vextract {}, {lane}",
                        val_name(&names, *dst),
                        val_name(&names, *vec)
                    )
                    .unwrap();
                }
                Inst::VInsert {
                    dst,
                    vec,
                    val,
                    lane,
                } => {
                    writeln!(
                        out,
                        "{} = vinsert {}, {}, {lane}",
                        val_name(&names, *dst),
                        val_name(&names, *vec),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::VShuffle { dst, a, b, lanes } => {
                    write!(
                        out,
                        "{} = vshuffle {}, {}, [",
                        val_name(&names, *dst),
                        val_name(&names, *a),
                        val_name(&names, *b)
                    )
                    .unwrap();
                    for (i, &l) in lanes.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        write!(out, "{l}").unwrap();
                    }
                    writeln!(out, "]").unwrap();
                }
                Inst::VSelect {
                    dst,
                    mask,
                    then_val,
                    else_val,
                } => {
                    writeln!(
                        out,
                        "{} = vselect {}, {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *mask),
                        val_name(&names, *then_val),
                        val_name(&names, *else_val)
                    )
                    .unwrap();
                }
                Inst::Popcnt { dst, val } => {
                    writeln!(
                        out,
                        "{} = popcnt {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::Ctz { dst, val } => {
                    writeln!(
                        out,
                        "{} = ctz {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::Clz { dst, val } => {
                    writeln!(
                        out,
                        "{} = clz {}",
                        val_name(&names, *dst),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::StackAlloc { dst, size, align } => {
                    writeln!(
                        out,
                        "{} = stack_alloc {size}, align {align}",
                        val_name(&names, *dst)
                    )
                    .unwrap();
                }
                Inst::DataAddr { dst, data } => {
                    let dname = module
                        .data
                        .get(data.0 as usize)
                        .map(|d| d.name.as_str())
                        .unwrap_or("?");
                    writeln!(out, "{} = data_addr @{dname}", val_name(&names, *dst)).unwrap();
                }
                Inst::FuncAddr { dst, callee } => {
                    let fname = callee_name(module, *callee);
                    writeln!(out, "{} = func_addr @{fname}", val_name(&names, *dst)).unwrap();
                }
                Inst::TailFuncAddr { dst, func: fid } => {
                    let fname = module
                        .functions
                        .get(fid.0 as usize)
                        .map(|f| f.name.as_str())
                        .unwrap_or("?");
                    writeln!(out, "{} = tail_func_addr @{fname}", val_name(&names, *dst)).unwrap();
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
                        "{} = ptr_add{ib} {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *base),
                        val_name(&names, *offset)
                    )
                    .unwrap();
                }
                Inst::Load {
                    dst,
                    ty,
                    addr,
                    attrs,
                } => {
                    write!(out, "{} = load ", val_name(&names, *dst)).unwrap();
                    format_type(module, *ty, out);
                    write!(out, " {}", val_name(&names, *addr)).unwrap();
                    format_mem_attrs(module, *attrs, out);
                    out.push('\n');
                }
                Inst::Store {
                    ty,
                    addr,
                    val,
                    attrs,
                } => {
                    out.push_str("store ");
                    format_type(module, *ty, out);
                    write!(
                        out,
                        " {}, {}",
                        val_name(&names, *addr),
                        val_name(&names, *val)
                    )
                    .unwrap();
                    format_mem_attrs(module, *attrs, out);
                    out.push('\n');
                }
                Inst::Memcpy { dst, src, len } => {
                    writeln!(
                        out,
                        "memcpy {}, {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *src),
                        val_name(&names, *len)
                    )
                    .unwrap();
                }
                Inst::Memmove { dst, src, len } => {
                    writeln!(
                        out,
                        "memmove {}, {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *src),
                        val_name(&names, *len)
                    )
                    .unwrap();
                }
                Inst::Memset { dst, val, len } => {
                    writeln!(
                        out,
                        "memset {}, {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *val),
                        val_name(&names, *len)
                    )
                    .unwrap();
                }
                Inst::Memcmp { dst, lhs, rhs, len } => {
                    writeln!(
                        out,
                        "{} = memcmp {}, {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *lhs),
                        val_name(&names, *rhs),
                        val_name(&names, *len)
                    )
                    .unwrap();
                }
                Inst::Memeq { dst, lhs, rhs, len } => {
                    writeln!(
                        out,
                        "{} = memeq {}, {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *lhs),
                        val_name(&names, *rhs),
                        val_name(&names, *len)
                    )
                    .unwrap();
                }
                Inst::AtomicLoad {
                    dst,
                    ty,
                    addr,
                    order,
                } => {
                    write!(out, "{} = atomic_load ", val_name(&names, *dst)).unwrap();
                    format_type(module, *ty, out);
                    writeln!(out, " {}, {order}", val_name(&names, *addr)).unwrap();
                }
                Inst::AtomicStore {
                    ty,
                    addr,
                    val,
                    order,
                } => {
                    out.push_str("atomic_store ");
                    format_type(module, *ty, out);
                    writeln!(
                        out,
                        " {}, {}, {order}",
                        val_name(&names, *addr),
                        val_name(&names, *val)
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
                    writeln!(
                        out,
                        "{} = atomic_rmw {op} {}, {}, {order}",
                        val_name(&names, *dst),
                        val_name(&names, *addr),
                        val_name(&names, *val)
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
                    writeln!(
                        out,
                        "{}, {} = atomic_cmpxchg {}, {}, {}, {success}, {failure}",
                        val_name(&names, dsts[0]),
                        val_name(&names, dsts[1]),
                        val_name(&names, *addr),
                        val_name(&names, *expected),
                        val_name(&names, *desired)
                    )
                    .unwrap();
                }
                Inst::Fence { order } => {
                    writeln!(out, "fence {order}").unwrap();
                }
                Inst::Call {
                    dsts,
                    callee,
                    args,
                    arg_attrs,
                } => {
                    format_dsts(&names, dsts, out);
                    write!(out, "call @{}(", callee_name(module, *callee)).unwrap();
                    for (i, &arg) in args.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        out.push_str(val_name(&names, arg));
                        if let Some(attr) = arg_attrs.get(i).copied().flatten() {
                            write!(out, " {attr}").unwrap();
                        }
                    }
                    writeln!(out, ")").unwrap();
                }
                Inst::CallIndirect {
                    dsts,
                    callee_ptr,
                    param_tys,
                    param_attrs,
                    ret_tys,
                    args,
                } => {
                    format_dsts(&names, dsts, out);
                    write!(out, "call_indirect {}(", val_name(&names, *callee_ptr)).unwrap();
                    for (i, &arg) in args.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        out.push_str(val_name(&names, arg));
                    }
                    out.push_str(") : (");
                    for (i, &pty) in param_tys.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        format_type(module, pty, out);
                        if let Some(attr) = param_attrs.get(i).copied().flatten() {
                            write!(out, " {attr}").unwrap();
                        }
                    }
                    out.push_str(") -> ");
                    format_ret_types(module, ret_tys, out);
                    out.push('\n');
                }
                Inst::SoaAlloc {
                    dst,
                    schema,
                    count,
                    allocator,
                } => {
                    let sname = module
                        .soas
                        .get(schema.0 as usize)
                        .map(|s| s.name.as_str())
                        .unwrap_or("?");
                    write!(
                        out,
                        "{} = soa_alloc @{sname}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *count)
                    )
                    .unwrap();
                    if let Some(a) = allocator {
                        write!(out, ", {}", val_name(&names, *a)).unwrap();
                    }
                    out.push('\n');
                }
                Inst::SoaFree { table, deallocator } => {
                    write!(out, "soa_free {}", val_name(&names, *table)).unwrap();
                    if let Some(d) = deallocator {
                        write!(out, ", {}", val_name(&names, *d)).unwrap();
                    }
                    out.push('\n');
                }
                Inst::SoaLoad {
                    dst,
                    schema,
                    field,
                    table,
                    index,
                } => {
                    let (sname, fname) = module
                        .soas
                        .get(schema.0 as usize)
                        .map(|s| {
                            (
                                s.name.as_str(),
                                s.fields
                                    .get(*field as usize)
                                    .map(|f| f.name.as_str())
                                    .unwrap_or("?"),
                            )
                        })
                        .unwrap_or(("?", "?"));
                    writeln!(
                        out,
                        "{} = soa_load @{sname}.{fname} {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *table),
                        val_name(&names, *index)
                    )
                    .unwrap();
                }
                Inst::SoaStore {
                    schema,
                    field,
                    table,
                    index,
                    val,
                } => {
                    let (sname, fname) = module
                        .soas
                        .get(schema.0 as usize)
                        .map(|s| {
                            (
                                s.name.as_str(),
                                s.fields
                                    .get(*field as usize)
                                    .map(|f| f.name.as_str())
                                    .unwrap_or("?"),
                            )
                        })
                        .unwrap_or(("?", "?"));
                    writeln!(
                        out,
                        "soa_store @{sname}.{fname} {}, {}, {}",
                        val_name(&names, *table),
                        val_name(&names, *index),
                        val_name(&names, *val)
                    )
                    .unwrap();
                }
                Inst::StreamSlice {
                    dst,
                    elem,
                    base,
                    len,
                    alias_region,
                    align,
                } => {
                    write!(
                        out,
                        "{} = stream_slice {elem} {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *base),
                        val_name(&names, *len)
                    )
                    .unwrap();
                    if alias_region.is_some() || align.is_some() {
                        out.push_str(" [");
                        let mut first = true;
                        if let Some(r) = alias_region {
                            write!(out, "region={r}").unwrap();
                            first = false;
                        }
                        if let Some(a) = align {
                            if !first {
                                out.push_str(", ");
                            }
                            write!(out, "align={a}").unwrap();
                        }
                        out.push(']');
                    }
                    out.push('\n');
                }
                Inst::StreamSoa {
                    dst,
                    schema,
                    field,
                    table,
                    len,
                } => {
                    let (sname, fname) = module
                        .soas
                        .get(schema.0 as usize)
                        .map(|s| {
                            (
                                s.name.as_str(),
                                s.fields
                                    .get(*field as usize)
                                    .map(|f| f.name.as_str())
                                    .unwrap_or("?"),
                            )
                        })
                        .unwrap_or(("?", "?"));
                    writeln!(
                        out,
                        "{} = stream_soa @{sname}.{fname} {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *table),
                        val_name(&names, *len)
                    )
                    .unwrap();
                }
                Inst::StreamRange { dst, start, end } => {
                    writeln!(
                        out,
                        "{} = stream_range {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *start),
                        val_name(&names, *end)
                    )
                    .unwrap();
                }
                Inst::StreamMap {
                    dst,
                    stream,
                    func: map_fn,
                    env,
                } => {
                    let fname = module
                        .functions
                        .get(map_fn.0 as usize)
                        .map(|f| f.name.as_str())
                        .unwrap_or("?");
                    write!(
                        out,
                        "{} = stream_map {}, @{fname}",
                        val_name(&names, *dst),
                        val_name(&names, *stream)
                    )
                    .unwrap();
                    if !env.is_empty() {
                        out.push('(');
                        for (i, &e) in env.iter().enumerate() {
                            if i > 0 {
                                out.push_str(", ");
                            }
                            out.push_str(val_name(&names, e));
                        }
                        out.push(')');
                    }
                    out.push('\n');
                }
                Inst::StreamFilter {
                    dst,
                    stream,
                    pred,
                    env,
                } => {
                    let fname = module
                        .functions
                        .get(pred.0 as usize)
                        .map(|f| f.name.as_str())
                        .unwrap_or("?");
                    write!(
                        out,
                        "{} = stream_filter {}, @{fname}",
                        val_name(&names, *dst),
                        val_name(&names, *stream)
                    )
                    .unwrap();
                    if !env.is_empty() {
                        out.push('(');
                        for (i, &e) in env.iter().enumerate() {
                            if i > 0 {
                                out.push_str(", ");
                            }
                            out.push_str(val_name(&names, e));
                        }
                        out.push(')');
                    }
                    out.push('\n');
                }
                Inst::StreamReduce {
                    dst,
                    stream,
                    init,
                    func: step_fn,
                    env,
                } => {
                    let fname = module
                        .functions
                        .get(step_fn.0 as usize)
                        .map(|f| f.name.as_str())
                        .unwrap_or("?");
                    write!(
                        out,
                        "{} = stream_reduce {}, {}, @{fname}",
                        val_name(&names, *dst),
                        val_name(&names, *stream),
                        val_name(&names, *init)
                    )
                    .unwrap();
                    if !env.is_empty() {
                        out.push('(');
                        for (i, &e) in env.iter().enumerate() {
                            if i > 0 {
                                out.push_str(", ");
                            }
                            out.push_str(val_name(&names, e));
                        }
                        out.push(')');
                    }
                    out.push('\n');
                }
                Inst::StreamCountEq {
                    dst,
                    stream,
                    needle,
                } => {
                    writeln!(
                        out,
                        "{} = stream_count_eq {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *stream),
                        val_name(&names, *needle)
                    )
                    .unwrap();
                }
                Inst::StreamFindEq {
                    dst,
                    stream,
                    needle,
                } => {
                    writeln!(
                        out,
                        "{} = stream_find_eq {}, {}",
                        val_name(&names, *dst),
                        val_name(&names, *stream),
                        val_name(&names, *needle)
                    )
                    .unwrap();
                }
                Inst::StreamFindAny {
                    dst,
                    stream,
                    needles,
                } => {
                    write!(
                        out,
                        "{} = stream_find_any {}",
                        val_name(&names, *dst),
                        val_name(&names, *stream)
                    )
                    .unwrap();
                    for n in needles {
                        write!(out, ", {}", val_name(&names, *n)).unwrap();
                    }
                    out.push('\n');
                }
                Inst::RegionEnter {
                    dst,
                    allocator,
                    deallocator,
                } => match (allocator, deallocator) {
                    (Some(a), Some(d)) => {
                        writeln!(
                            out,
                            "{} = region_enter({}, {})",
                            val_name(&names, *dst),
                            val_name(&names, *a),
                            val_name(&names, *d)
                        )
                        .unwrap();
                    }
                    _ => {
                        writeln!(out, "{} = region_enter", val_name(&names, *dst)).unwrap();
                    }
                },
                Inst::RegionAlloc {
                    dst,
                    region,
                    size,
                    align,
                } => {
                    writeln!(
                        out,
                        "{} = region_alloc {}, {}, align {align}",
                        val_name(&names, *dst),
                        val_name(&names, *region),
                        val_name(&names, *size)
                    )
                    .unwrap();
                }
                Inst::RegionExit { region } => {
                    writeln!(out, "region_exit {}", val_name(&names, *region)).unwrap();
                }
            }
            if !matches!(inst, Inst::TrapIf { .. }) {
                if let Some(loc) = func.inst_loc(BlockId(bi as u32), ii) {
                    if out.len() > line_start && out.ends_with('\n') {
                        out.pop();
                        format_opt_loc(Some(loc), out);
                        out.push('\n');
                    }
                }
            }
        }

        let term_line_start = out.len();
        out.push_str("    ");
        match &block.term {
            Term::Br(target) => {
                out.push_str("br ");
                format_target(func, &names, target, out);
                format_loop_hint(block.loop_hint, out);
                out.push('\n');
            }
            Term::BrIf {
                cond,
                then_target,
                else_target,
            } => {
                write!(out, "br_if {}, ", val_name(&names, *cond)).unwrap();
                format_target(func, &names, then_target, out);
                out.push_str(", ");
                format_target(func, &names, else_target, out);
                if let Some(bh) = block.branch_hint {
                    match bh {
                        BranchHint::Likely => out.push_str(" [likely]"),
                        BranchHint::Unlikely => out.push_str(" [unlikely]"),
                    }
                }
                format_loop_hint(block.loop_hint, out);
                out.push('\n');
            }
            Term::Switch {
                scrutinee,
                default,
                cases,
            } => {
                write!(out, "switch {}, default ", val_name(&names, *scrutinee)).unwrap();
                format_target(func, &names, default, out);
                out.push_str(", [");
                for (i, (val, target)) in cases.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write!(out, "{val} => ").unwrap();
                    format_target(func, &names, target, out);
                }
                out.push_str("]\n");
            }
            Term::Ret(vals) => {
                out.push_str("ret");
                if !vals.is_empty() {
                    out.push(' ');
                    for (i, &v) in vals.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        out.push_str(val_name(&names, v));
                    }
                }
                out.push('\n');
            }
            Term::TailCall { callee, args } => {
                write!(out, "tail_call @{}(", callee_name(module, *callee)).unwrap();
                for (i, &arg) in args.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(val_name(&names, arg));
                }
                writeln!(out, ")").unwrap();
            }
            Term::TailCallIndirect {
                callee_ptr,
                param_tys,
                ret_tys,
                args,
            } => {
                write!(out, "tail_call_indirect {}(", val_name(&names, *callee_ptr)).unwrap();
                for (i, &arg) in args.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(val_name(&names, arg));
                }
                out.push_str(") : (");
                for (i, &pty) in param_tys.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    format_type(module, pty, out);
                }
                out.push_str(") -> ");
                format_ret_types(module, ret_tys, out);
                out.push('\n');
            }
            Term::Trap { message, loc } => {
                out.push_str("trap ");
                format_escaped_str(message, out);
                format_opt_loc(loc.as_ref().or(block.term_loc.as_ref()), out);
                out.push('\n');
            }
            Term::Unreachable => {
                out.push_str("unreachable\n");
            }
            Term::Unterminated => {
                out.push_str("; <unterminated>\n");
            }
        }
        if !matches!(block.term, Term::Trap { .. } | Term::Unterminated) {
            if let Some(loc) = block.term_loc.as_ref() {
                if out.len() > term_line_start && out.ends_with('\n') {
                    out.pop();
                    format_opt_loc(Some(loc), out);
                    out.push('\n');
                }
            }
        }
    }

    writeln!(out, "}}").unwrap();
}

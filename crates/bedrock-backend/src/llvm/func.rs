use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use bedrock_ir::{
    BlockId, BranchHint, Callee, CfgInfo, DebugVar, FcmpOp, FloatBinOp, FloatUnaryOp, FnLinkage,
    Function, HalfConvertOp, IcmpOp, Inst, IntBinOp, MemAttrs, Module, ParamAttr, SourceLoc,
    TbaaTypeId, Term, Type, ValueId,
};

use super::dwarf::{append_dbg_to_range, emit_ll_dbg_declare, emit_ll_dbg_value, DwarfBuilder};
use super::{
    format_ll_fn_attrs, format_ll_param_attrs, format_trap_line, ll_atomic_rmw_op, ll_block,
    ll_float_intrinsic_suffix, ll_fmf_infix, ll_fmf_prefix, ll_int_vec_intrinsic_suffix,
    ll_mem_order, ll_overflow_name, ll_ret_attr, ll_ret_type, ll_type, ll_val, write_ll_cbytes,
    Bf16DotMode,
};
use crate::BackendError;

pub(super) struct LlCalleeInfo<'a> {
    pub(super) sym: String,
    pub(super) is_tail: bool,
    pub(super) rets: &'a [Type],
    pub(super) ret_noundef: bool,
    pub(super) fixed_params: Option<&'a [Type]>,
    pub(super) param_attrs: &'a [Option<ParamAttr>],
    pub(super) variadic: bool,
}

pub(super) fn ll_callee_info(module: &Module, callee: Callee) -> LlCalleeInfo<'_> {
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

#[derive(Copy, Clone)]
struct LlTmp(u32);

impl std::fmt::Display for LlTmp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "%t{}", self.0)
    }
}

#[derive(Copy, Clone)]
enum LlOperand<'a> {
    Reg(ValueId),
    Inline(&'a str),
}

impl std::fmt::Display for LlOperand<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            LlOperand::Reg(v) => write!(f, "%v{}", v.0),
            LlOperand::Inline(s) => f.write_str(s),
        }
    }
}

#[derive(Copy, Clone)]
struct LlFinalLabel<'a> {
    bi: usize,
    name: &'a str,
    n_traps: usize,
}

impl std::fmt::Display for LlFinalLabel<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.n_traps == 0 {
            write!(f, "bb{}_{}", self.bi, self.name)
        } else {
            write!(f, "bb{}_{}_t{}", self.bi, self.name, self.n_traps)
        }
    }
}

#[derive(Clone)]
enum PredLabel {
    Block(usize),
    Trampoline(String),
}

#[allow(clippy::too_many_arguments)]
fn write_ll_mem_md(
    ty: Type,
    attrs: MemAttrs,
    is_load: bool,
    scope_list_md: &HashMap<u32, usize>,
    noalias_list_md: &HashMap<u32, usize>,
    tbaa_access_md: &HashMap<TbaaTypeId, usize>,
    tbaa_const_access_md: &HashMap<TbaaTypeId, usize>,
    range_md: &HashMap<(Type, i128, i128), usize>,
    access_group_md: Option<usize>,
    out: &mut String,
) {
    if let Some(r) = attrs.alias_region {
        if let Some(&lid) = scope_list_md.get(&r) {
            write!(out, ", !alias.scope !{lid}").unwrap();
        }
        if let Some(&nid) = noalias_list_md.get(&r) {
            write!(out, ", !noalias !{nid}").unwrap();
        }
    }
    if let Some(tid) = attrs.tbaa {
        let map = if is_load && attrs.readonly {
            tbaa_const_access_md
        } else {
            tbaa_access_md
        };
        if let Some(&md) = map.get(&tid) {
            write!(out, ", !tbaa !{md}").unwrap();
        }
    }
    if is_load && attrs.readonly && !attrs.volatile {
        out.push_str(", !invariant.load !0");
    }
    if is_load && attrs.nonnull {
        out.push_str(", !nonnull !0");
    }
    if is_load {
        if let Some((lo, hi)) = attrs.range {
            if let Some(&rmd) = range_md.get(&(ty, lo, hi)) {
                write!(out, ", !range !{rmd}").unwrap();
            }
        }
    }
    if let Some(gid) = access_group_md {
        write!(out, ", !llvm.access.group !{gid}").unwrap();
    }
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
    next_tmp: &mut impl FnMut() -> LlTmp,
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
pub(super) fn emit_llvm_function(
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
    likely_prof_md: Option<usize>,
    use_dbg_records: bool,
    has_target_attr_group: bool,
    dso_local: bool,
    bf16_dot_mode: Bf16DotMode,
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
    let dso = if dso_local && !is_local {
        "dso_local "
    } else {
        ""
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
        "define {linkage}{dso}{cc}{fn_ret_attr}{fn_ret_lt} @{fn_sym}("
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

    // Pre-collect constants and global symbol addresses that can be inlined directly at use sites,
    // avoiding dummy materializing instructions (`add 0`, `or false`, `bitcast`, zero-offset GEP).
    let mut inline_ops: Vec<Option<String>> = vec![None; func.value_types.len()];
    for (bi, block) in func.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        for inst in &block.insts {
            match inst {
                Inst::IConst { dst, ty, value } => {
                    let lit = match ty {
                        Type::Ptr => {
                            if *value == 0 {
                                "null".to_string()
                            } else {
                                format!("inttoptr (i64 {value} to ptr)")
                            }
                        }
                        Type::Bool => {
                            if *value != 0 {
                                "true".to_string()
                            } else {
                                "false".to_string()
                            }
                        }
                        _ => value.to_string(),
                    };
                    inline_ops[dst.0 as usize] = Some(lit);
                }
                Inst::FConst { dst, ty, bits } => match ty {
                    Type::F32 => {
                        let b32 = *bits as u32;
                        let f = f32::from_bits(b32);
                        if !f.is_nan() {
                            let d_bits = (f as f64).to_bits();
                            inline_ops[dst.0 as usize] = Some(format!("0x{d_bits:016X}"));
                        }
                    }
                    Type::F64 => {
                        let f = f64::from_bits(*bits);
                        if !f.is_nan() {
                            inline_ops[dst.0 as usize] = Some(format!("0x{bits:016X}"));
                        }
                    }
                    _ => {}
                },
                Inst::DataAddr { dst, data } => {
                    let sym = &module.data[data.0 as usize].symbol;
                    inline_ops[dst.0 as usize] = Some(format!("@{sym}"));
                }
                Inst::FuncAddr { dst, callee } => {
                    let sym = ll_callee_info(module, *callee).sym;
                    inline_ops[dst.0 as usize] = Some(format!("@{sym}"));
                }
                Inst::TailFuncAddr { dst, func: fid } => {
                    let fname = module.functions[fid.0 as usize].linker_symbol();
                    inline_ops[dst.0 as usize] = Some(format!("@{fname}"));
                }
                _ => {}
            }
        }
    }
    let op_val = |v: ValueId| -> LlOperand<'_> {
        match inline_ops.get(v.0 as usize).and_then(Option::as_deref) {
            Some(s) => LlOperand::Inline(s),
            None => LlOperand::Reg(v),
        }
    };

    let block_trap_counts: Vec<usize> = func
        .blocks
        .iter()
        .map(|b| {
            b.insts
                .iter()
                .filter(|i| matches!(i, Inst::TrapIf { .. }))
                .count()
        })
        .collect();
    let final_label = |bi: usize| LlFinalLabel {
        bi,
        name: func.blocks[bi].name.as_str(),
        n_traps: block_trap_counts[bi],
    };

    // Collect incoming edges as `(pred_label, args)`. When a `br_if` or `switch` targets the same
    // parameterized block multiple times, split duplicate edges via tiny trampoline blocks so LLVM PHIs stay valid.
    let mut incoming: Vec<Vec<(PredLabel, Vec<ValueId>)>> = vec![Vec::new(); func.blocks.len()];
    let mut switch_edges: HashMap<usize, Vec<(String, Option<usize>)>> = HashMap::new();
    for (bi, block) in func.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        match &block.term {
            Term::Br(t) => {
                incoming[t.block.0 as usize].push((PredLabel::Block(bi), t.args.clone()))
            }
            Term::BrIf {
                then_target,
                else_target,
                ..
            } => {
                if then_target.block == else_target.block {
                    incoming[then_target.block.0 as usize]
                        .push((PredLabel::Block(bi), then_target.args.clone()));
                    if then_target.args != else_target.args {
                        let tramp = format!("{}_else_edge", final_label(bi));
                        incoming[else_target.block.0 as usize]
                            .push((PredLabel::Trampoline(tramp), else_target.args.clone()));
                    }
                } else {
                    incoming[then_target.block.0 as usize]
                        .push((PredLabel::Block(bi), then_target.args.clone()));
                    incoming[else_target.block.0 as usize]
                        .push((PredLabel::Block(bi), else_target.args.clone()));
                }
            }
            Term::Switch { default, cases, .. } => {
                let mut seen_blocks: HashSet<usize> = HashSet::new();
                let def_bi = default.block.0 as usize;
                seen_blocks.insert(def_bi);
                incoming[def_bi].push((PredLabel::Block(bi), default.args.clone()));

                let mut case_edge_list = Vec::with_capacity(cases.len());
                for (ci, (_, target)) in cases.iter().enumerate() {
                    let tbi = target.block.0 as usize;
                    if seen_blocks.insert(tbi) {
                        incoming[tbi].push((PredLabel::Block(bi), target.args.clone()));
                        case_edge_list.push((ll_block(func, tbi).to_string(), None));
                    } else if func.blocks[tbi].params.is_empty() {
                        case_edge_list.push((ll_block(func, tbi).to_string(), None));
                    } else {
                        let tramp = format!("{}_sw{ci}", final_label(bi));
                        incoming[tbi]
                            .push((PredLabel::Trampoline(tramp.clone()), target.args.clone()));
                        case_edge_list.push((tramp, Some(tbi)));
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
                emit_ll_dbg_value(
                    out,
                    use_dbg_records,
                    ll_type(ty)?,
                    op_val(val),
                    var_id,
                    vloc,
                );
            }
        }
        if let Some(def_loc) = fn_default_loc_id {
            writeln!(out, "  br label %{}, !dbg !{def_loc}", ll_block(func, 0)).unwrap();
        } else {
            writeln!(out, "  br label %{}", ll_block(func, 0)).unwrap();
        }
    }

    let mut tmp_counter = 0u32;
    let mut next_tmp = || -> LlTmp {
        let id = tmp_counter;
        tmp_counter += 1;
        LlTmp(id)
    };
    let mut dbg_scratch = String::new();
    let mut arg_str = String::new();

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
                match pred_lbl {
                    PredLabel::Block(pbi) => {
                        write!(out, "[ {}, %{} ]", op_val(args[p_idx]), final_label(*pbi)).unwrap();
                    }
                    PredLabel::Trampoline(lbl) => {
                        write!(out, "[ {}, %{lbl} ]", op_val(args[p_idx])).unwrap();
                    }
                }
            }
            out.push('\n');
        }

        if bi == 0 && !needs_prologue {
            for &(val, ty, var_id, vloc, is_alloca) in &entry_dbg_vars {
                if is_alloca {
                    emit_ll_dbg_declare(out, use_dbg_records, val, var_id, vloc);
                } else {
                    emit_ll_dbg_value(
                        out,
                        use_dbg_records,
                        ll_type(ty)?,
                        op_val(val),
                        var_id,
                        vloc,
                    );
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
                            op_val(param),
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
                Inst::IConst { dst, .. } if inline_ops[dst.0 as usize].is_some() => {
                    // Inlined directly at operand use sites.
                }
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
                Inst::FConst { dst, .. } if inline_ops[dst.0 as usize].is_some() => {
                    // Inlined directly at operand use sites.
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
                                op_val(*lhs),
                                op_val(*lhs),
                                op_val(*rhs)
                            )
                            .unwrap();
                        }
                        IntBinOp::Rotr => {
                            writeln!(
                                out,
                                "  {} = call {lt} @llvm.fshr.{lt}({lt} {}, {lt} {}, {lt} {})",
                                ll_val(*dst),
                                op_val(*lhs),
                                op_val(*lhs),
                                op_val(*rhs)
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
                                op_val(*lhs),
                                op_val(*rhs)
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
                        op_val(*lhs),
                        op_val(*rhs)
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
                            writeln!(out, "  {} = fneg{fm} {lt} {}", ll_val(*dst), op_val(*val))
                                .unwrap();
                        }
                        FloatUnaryOp::Fabs => {
                            let fm = ll_fmf_prefix(*fmf);
                            let sfx = ll_float_intrinsic_suffix(ty);
                            writeln!(
                                out,
                                "  {} = call {fm}{lt} @llvm.fabs.{sfx}({lt} {})",
                                ll_val(*dst),
                                op_val(*val)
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
                                op_val(*val)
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
                                op_val(*lhs),
                                op_val(*rhs)
                            )
                            .unwrap();
                        }
                        _ => {
                            let fm = ll_fmf_infix(*fmf);
                            writeln!(
                                out,
                                "  {} = {op}{fm} {lt} {}, {}",
                                ll_val(*dst),
                                op_val(*lhs),
                                op_val(*rhs)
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
                        op_val(*a),
                        op_val(*b),
                        op_val(*c)
                    )
                    .unwrap();
                }
                Inst::Bf16Dot { dst, acc, a, b } => {
                    let ty = func.value_type(*dst).unwrap();
                    let (n_f32, byte_lt, bf_lt, f32_lt) = match ty {
                        Type::V16F32 => (16usize, "<64 x i8>", "<32 x bfloat>", "<16 x float>"),
                        Type::V8F32 => (8, "<32 x i8>", "<16 x bfloat>", "<8 x float>"),
                        Type::V4F32 => (4, "<16 x i8>", "<8 x bfloat>", "<4 x float>"),
                        _ => unreachable!(),
                    };
                    let ab = next_tmp();
                    let bb = next_tmp();
                    writeln!(out, "  {ab} = bitcast {byte_lt} {} to {bf_lt}", op_val(*a)).unwrap();
                    writeln!(out, "  {bb} = bitcast {byte_lt} {} to {bf_lt}", op_val(*b)).unwrap();
                    match (bf16_dot_mode, ty) {
                        (Bf16DotMode::X86Avx512Bf16 { .. }, Type::V16F32) => {
                            writeln!(
                                out,
                                "  {} = call {f32_lt} @llvm.x86.avx512bf16.dpbf16ps.512({f32_lt} {}, {bf_lt} {ab}, {bf_lt} {bb})",
                                ll_val(*dst),
                                op_val(*acc)
                            )
                            .unwrap();
                        }
                        (Bf16DotMode::X86Avx512Bf16 { has_vl: true }, Type::V8F32) => {
                            writeln!(
                                out,
                                "  {} = call {f32_lt} @llvm.x86.avx512bf16.dpbf16ps.256({f32_lt} {}, {bf_lt} {ab}, {bf_lt} {bb})",
                                ll_val(*dst),
                                op_val(*acc)
                            )
                            .unwrap();
                        }
                        (Bf16DotMode::X86Avx512Bf16 { has_vl: true }, Type::V4F32) => {
                            writeln!(
                                out,
                                "  {} = call {f32_lt} @llvm.x86.avx512bf16.dpbf16ps.128({f32_lt} {}, {bf_lt} {ab}, {bf_lt} {bb})",
                                ll_val(*dst),
                                op_val(*acc)
                            )
                            .unwrap();
                        }
                        (Bf16DotMode::AArch64Bf16, Type::V4F32) => {
                            writeln!(
                                out,
                                "  {} = call {f32_lt} @llvm.aarch64.neon.bfdot.v4f32.v8bf16({f32_lt} {}, {bf_lt} {ab}, {bf_lt} {bb})",
                                ll_val(*dst),
                                op_val(*acc)
                            )
                            .unwrap();
                        }
                        _ => {
                            // Little-endian bit-exact widening without `bfloat` legalization overhead:
                            // each i32 packs `(odd_bf16 << 16) | even_bf16`, so `shl 16` yields exact
                            // `f32(even_bf16)` and `and 0xffff0000` yields exact `f32(odd_bf16)`.
                            let i32_lt = format!("<{n_f32} x i32>");
                            let sh16_vec = format!(
                                "<{}>",
                                (0..n_f32).map(|_| "i32 16").collect::<Vec<_>>().join(", ")
                            );
                            let hi_mask_vec = format!(
                                "<{}>",
                                (0..n_f32)
                                    .map(|_| "i32 -65536")
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            );
                            let aw = next_tmp();
                            let bw = next_tmp();
                            let a_ev_i = next_tmp();
                            let a_od_i = next_tmp();
                            let b_ev_i = next_tmp();
                            let b_od_i = next_tmp();
                            let fa_ev = next_tmp();
                            let fa_od = next_tmp();
                            let fb_ev = next_tmp();
                            let fb_od = next_tmp();
                            let m0 = next_tmp();
                            let p0 = next_tmp();
                            let m1 = next_tmp();
                            writeln!(out, "  {aw} = bitcast {byte_lt} {} to {i32_lt}", op_val(*a))
                                .unwrap();
                            writeln!(out, "  {bw} = bitcast {byte_lt} {} to {i32_lt}", op_val(*b))
                                .unwrap();
                            writeln!(out, "  {a_ev_i} = shl {i32_lt} {aw}, {sh16_vec}").unwrap();
                            writeln!(out, "  {a_od_i} = and {i32_lt} {aw}, {hi_mask_vec}").unwrap();
                            writeln!(out, "  {b_ev_i} = shl {i32_lt} {bw}, {sh16_vec}").unwrap();
                            writeln!(out, "  {b_od_i} = and {i32_lt} {bw}, {hi_mask_vec}").unwrap();
                            writeln!(out, "  {fa_ev} = bitcast {i32_lt} {a_ev_i} to {f32_lt}")
                                .unwrap();
                            writeln!(out, "  {fa_od} = bitcast {i32_lt} {a_od_i} to {f32_lt}")
                                .unwrap();
                            writeln!(out, "  {fb_ev} = bitcast {i32_lt} {b_ev_i} to {f32_lt}")
                                .unwrap();
                            writeln!(out, "  {fb_od} = bitcast {i32_lt} {b_od_i} to {f32_lt}")
                                .unwrap();
                            writeln!(out, "  {m0} = fmul contract {f32_lt} {fa_ev}, {fb_ev}")
                                .unwrap();
                            writeln!(
                                out,
                                "  {p0} = fadd contract {f32_lt} {}, {m0}",
                                op_val(*acc)
                            )
                            .unwrap();
                            writeln!(out, "  {m1} = fmul contract {f32_lt} {fa_od}, {fb_od}")
                                .unwrap();
                            writeln!(
                                out,
                                "  {} = fadd contract {f32_lt} {p0}, {m1}",
                                ll_val(*dst)
                            )
                            .unwrap();
                        }
                    }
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
                            op_val(*val)
                        )
                        .unwrap();
                    } else {
                        let suffix = ll_int_vec_intrinsic_suffix(vty);
                        writeln!(
                            out,
                            "  {} = call {elt} @llvm.vector.reduce.add.{suffix}({vlt} {})",
                            ll_val(*dst),
                            op_val(*val)
                        )
                        .unwrap();
                    }
                }
                Inst::HalfConvert { dst, op, val } => match op {
                    HalfConvertOp::F16ToF32 => {
                        let h = next_tmp();
                        writeln!(out, "  {h} = bitcast i16 {} to half", op_val(*val)).unwrap();
                        writeln!(out, "  {} = fpext half {h} to float", ll_val(*dst)).unwrap();
                    }
                    HalfConvertOp::F32ToF16 => {
                        let h = next_tmp();
                        writeln!(out, "  {h} = fptrunc float {} to half", op_val(*val)).unwrap();
                        writeln!(out, "  {} = bitcast half {h} to i16", ll_val(*dst)).unwrap();
                    }
                    HalfConvertOp::Bf16ToF32 => match func.value_type(*val).unwrap() {
                        Type::U16 => {
                            let bf = next_tmp();
                            writeln!(out, "  {bf} = bitcast i16 {} to bfloat", op_val(*val))
                                .unwrap();
                            writeln!(out, "  {} = fpext bfloat {bf} to float", ll_val(*dst))
                                .unwrap();
                        }
                        Type::V16U8 => {
                            let bf = next_tmp();
                            writeln!(
                                out,
                                "  {bf} = bitcast <16 x i8> {} to <8 x bfloat>",
                                op_val(*val)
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
                                op_val(*val)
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
                                op_val(*val)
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
                                op_val(*val),
                                ll_val(*dst),
                                1,
                                false,
                            );
                        }
                        Type::V8F32 => {
                            emit_f32_to_bf16_inline(
                                out,
                                &mut next_tmp,
                                op_val(*val),
                                ll_val(*dst),
                                8,
                                false,
                            );
                        }
                        Type::V16F32 => {
                            emit_f32_to_bf16_inline(
                                out,
                                &mut next_tmp,
                                op_val(*val),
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
                    let trap_idx = trap_sub_idx;
                    trap_sub_idx += 1;
                    if let Some(pid) = trap_prof_md {
                        writeln!(
                            out,
                            "  br i1 {}, label %{base}_trap{trap_idx}, label %{base}_t{trap_sub_idx}, !prof !{pid}",
                            op_val(*cond)
                        )
                        .unwrap();
                    } else {
                        writeln!(
                            out,
                            "  br i1 {}, label %{base}_trap{trap_idx}, label %{base}_t{trap_sub_idx}",
                            op_val(*cond)
                        )
                        .unwrap();
                    }
                    writeln!(out, "{base}_trap{trap_idx}:").unwrap();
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
                    writeln!(out, "{base}_t{trap_sub_idx}:").unwrap();
                }
                Inst::Assume { cond } => {
                    writeln!(out, "  call void @llvm.assume(i1 {})", op_val(*cond)).unwrap();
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
                    arg_str.clear();
                    for (i, &a) in args.iter().enumerate() {
                        if i > 0 {
                            arg_str.push_str(", ");
                        }
                        let aty = func.value_type(a).unwrap();
                        write!(arg_str, "{} {}", ll_type(aty)?, op_val(a)).unwrap();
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
                            op_val(*lhs),
                            op_val(*rhs)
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
                            op_val(*lhs),
                            op_val(*rhs)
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
                            op_val(*lhs),
                            op_val(*rhs)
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
                            op_val(*lhs),
                            op_val(*rhs)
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
                        op_val(*cond),
                        op_val(*then_val),
                        op_val(*else_val)
                    )
                    .unwrap();
                }
                Inst::Zext { dst, ty, val } => {
                    let st = ll_type(func.value_type(*val).unwrap())?;
                    let dt = ll_type(*ty)?;
                    if st == dt {
                        writeln!(out, "  {} = add {dt} 0, {}", ll_val(*dst), op_val(*val)).unwrap();
                    } else {
                        writeln!(
                            out,
                            "  {} = zext {st} {} to {dt}",
                            ll_val(*dst),
                            op_val(*val)
                        )
                        .unwrap();
                    }
                }
                Inst::Sext { dst, ty, val } => {
                    let st = ll_type(func.value_type(*val).unwrap())?;
                    let dt = ll_type(*ty)?;
                    if st == dt {
                        writeln!(out, "  {} = add {dt} 0, {}", ll_val(*dst), op_val(*val)).unwrap();
                    } else {
                        writeln!(
                            out,
                            "  {} = sext {st} {} to {dt}",
                            ll_val(*dst),
                            op_val(*val)
                        )
                        .unwrap();
                    }
                }
                Inst::Trunc { dst, ty, val } => {
                    let st = ll_type(func.value_type(*val).unwrap())?;
                    let dt = ll_type(*ty)?;
                    if st == dt {
                        writeln!(out, "  {} = add {dt} 0, {}", ll_val(*dst), op_val(*val)).unwrap();
                    } else {
                        writeln!(
                            out,
                            "  {} = trunc {st} {} to {dt}",
                            ll_val(*dst),
                            op_val(*val)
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
                        op_val(*val)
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
                        op_val(*val)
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
                        op_val(*val)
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
                        op_val(*val)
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
                        op_val(*val)
                    )
                    .unwrap();
                }
                Inst::PtrToInt { dst, ty, val } => {
                    let dt = ll_type(*ty)?;
                    writeln!(
                        out,
                        "  {} = ptrtoint ptr {} to {dt}",
                        ll_val(*dst),
                        op_val(*val)
                    )
                    .unwrap();
                }
                Inst::IntToPtr { dst, val } => {
                    let st = ll_type(func.value_type(*val).unwrap())?;
                    writeln!(
                        out,
                        "  {} = inttoptr {st} {} to ptr",
                        ll_val(*dst),
                        op_val(*val)
                    )
                    .unwrap();
                }
                Inst::Bswap { dst, val } => {
                    let lt = ll_type(func.value_type(*val).unwrap())?;
                    writeln!(
                        out,
                        "  {} = call {lt} @llvm.bswap.{lt}({lt} {})",
                        ll_val(*dst),
                        op_val(*val)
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
                        op_val(*val)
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
                        op_val(*val)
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
                        op_val(*vec)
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
                        op_val(*vec),
                        op_val(*val)
                    )
                    .unwrap();
                }
                Inst::VShuffle { dst, a, b, lanes } => {
                    let vlt = ll_type(func.value_type(*a).unwrap())?;
                    let n = lanes.len();
                    write!(
                        out,
                        "  {} = shufflevector {vlt} {}, {vlt} {}, <{n} x i32> <",
                        ll_val(*dst),
                        op_val(*a),
                        op_val(*b)
                    )
                    .unwrap();
                    for (i, &l) in lanes.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        write!(out, "i32 {l}").unwrap();
                    }
                    writeln!(out, ">").unwrap();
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
                        op_val(*mask)
                    )
                    .unwrap();
                    writeln!(
                        out,
                        "  {} = select {mask_i1_ty} {m1}, {vlt} {}, {vlt} {}",
                        ll_val(*dst),
                        op_val(*then_val),
                        op_val(*else_val)
                    )
                    .unwrap();
                }
                Inst::Popcnt { dst, val } => {
                    let lt = ll_type(func.value_type(*val).unwrap())?;
                    writeln!(
                        out,
                        "  {} = call {lt} @llvm.ctpop.{lt}({lt} {})",
                        ll_val(*dst),
                        op_val(*val)
                    )
                    .unwrap();
                }
                Inst::Ctz { dst, val } => {
                    let lt = ll_type(func.value_type(*val).unwrap())?;
                    writeln!(
                        out,
                        "  {} = call {lt} @llvm.cttz.{lt}({lt} {}, i1 false)",
                        ll_val(*dst),
                        op_val(*val)
                    )
                    .unwrap();
                }
                Inst::Clz { dst, val } => {
                    let lt = ll_type(func.value_type(*val).unwrap())?;
                    writeln!(
                        out,
                        "  {} = call {lt} @llvm.ctlz.{lt}({lt} {}, i1 false)",
                        ll_val(*dst),
                        op_val(*val)
                    )
                    .unwrap();
                }
                Inst::StackAlloc { .. }
                | Inst::DataAddr { .. }
                | Inst::FuncAddr { .. }
                | Inst::TailFuncAddr { .. } => {
                    // Hoisted alloca or global symbol inlined directly at use sites.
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
                        op_val(*base),
                        op_val(*offset)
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
                    write!(
                        out,
                        "  {} = load {vol}{lt}, ptr {}, align {align}",
                        ll_val(*dst),
                        op_val(*addr)
                    )
                    .unwrap();
                    write_ll_mem_md(
                        *ty,
                        *attrs,
                        true,
                        scope_list_md,
                        noalias_list_md,
                        tbaa_access_md,
                        tbaa_const_access_md,
                        range_md,
                        block_access_group_md.get(&bi).copied(),
                        out,
                    );
                    out.push('\n');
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
                    write!(
                        out,
                        "  store {vol}{lt} {}, ptr {}, align {align}",
                        op_val(*val),
                        op_val(*addr)
                    )
                    .unwrap();
                    write_ll_mem_md(
                        *ty,
                        *attrs,
                        false,
                        scope_list_md,
                        noalias_list_md,
                        tbaa_access_md,
                        tbaa_const_access_md,
                        range_md,
                        block_access_group_md.get(&bi).copied(),
                        out,
                    );
                    out.push('\n');
                }
                Inst::Memcpy { dst, src, len } => {
                    writeln!(
                        out,
                        "  call void @llvm.memcpy.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)",
                        op_val(*dst),
                        op_val(*src),
                        op_val(*len)
                    )
                    .unwrap();
                }
                Inst::Memmove { dst, src, len } => {
                    writeln!(
                        out,
                        "  call void @llvm.memmove.p0.p0.i64(ptr {}, ptr {}, i64 {}, i1 false)",
                        op_val(*dst),
                        op_val(*src),
                        op_val(*len)
                    )
                    .unwrap();
                }
                Inst::Memset { dst, val, len } => {
                    writeln!(
                        out,
                        "  call void @llvm.memset.p0.i64(ptr {}, i8 {}, i64 {}, i1 false)",
                        op_val(*dst),
                        op_val(*val),
                        op_val(*len)
                    )
                    .unwrap();
                }
                Inst::Memcmp { dst, lhs, rhs, len } => {
                    writeln!(
                        out,
                        "  {} = call i32 @memcmp(ptr {}, ptr {}, i64 {})",
                        ll_val(*dst),
                        op_val(*lhs),
                        op_val(*rhs),
                        op_val(*len)
                    )
                    .unwrap();
                }
                Inst::Memeq { dst, lhs, rhs, len } => {
                    let cmp_res = next_tmp();
                    writeln!(
                        out,
                        "  {cmp_res} = call i32 @memcmp(ptr {}, ptr {}, i64 {})",
                        op_val(*lhs),
                        op_val(*rhs),
                        op_val(*len)
                    )
                    .unwrap();
                    writeln!(out, "  {} = icmp eq i32 {cmp_res}, 0", ll_val(*dst)).unwrap();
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
                        op_val(*addr)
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
                        op_val(*val),
                        op_val(*addr)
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
                        op_val(*addr),
                        op_val(*val)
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
                        op_val(*addr),
                        op_val(*expected),
                        op_val(*desired)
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
                    arg_str.clear();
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
                        write!(arg_str, " {}", op_val(a)).unwrap();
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
                    arg_str.clear();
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
                        write!(arg_str, " {}", op_val(a)).unwrap();
                    }
                    let fp = op_val(*callee_ptr);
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
                append_dbg_to_range(out, inst_start_len, lid, &mut dbg_scratch);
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
                                op_val(res),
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
        let loop_md_id = loop_md_map.get(&bi).copied();
        let branch_prof_md = match block.branch_hint {
            Some(BranchHint::Likely) => likely_prof_md,
            Some(BranchHint::Unlikely) => trap_prof_md,
            None => None,
        };
        let write_loop_md = |out: &mut String| {
            if let Some(lid) = loop_md_id {
                write!(out, ", !llvm.loop !{lid}").unwrap();
            }
        };
        let write_br_if_md = |out: &mut String| {
            if let Some(pid) = branch_prof_md {
                write!(out, ", !prof !{pid}").unwrap();
            }
            if let Some(lid) = loop_md_id {
                write!(out, ", !llvm.loop !{lid}").unwrap();
            }
        };
        match &block.term {
            Term::Br(t) => {
                write!(out, "  br label %{}", ll_block(func, t.block.0 as usize)).unwrap();
                write_loop_md(out);
                out.push('\n');
            }
            Term::BrIf {
                cond,
                then_target,
                else_target,
            } => {
                let then_lbl = ll_block(func, then_target.block.0 as usize);
                let else_lbl = ll_block(func, else_target.block.0 as usize);
                if then_target.block == else_target.block {
                    if then_target.args == else_target.args {
                        write!(out, "  br label %{then_lbl}").unwrap();
                        write_loop_md(out);
                        out.push('\n');
                    } else {
                        let fl = final_label(bi);
                        write!(
                            out,
                            "  br i1 {}, label %{then_lbl}, label %{fl}_else_edge",
                            op_val(*cond)
                        )
                        .unwrap();
                        write_br_if_md(out);
                        out.push('\n');
                        writeln!(out, "{fl}_else_edge:").unwrap();
                        writeln!(out, "  br label %{else_lbl}").unwrap();
                    }
                } else {
                    write!(
                        out,
                        "  br i1 {}, label %{then_lbl}, label %{else_lbl}",
                        op_val(*cond)
                    )
                    .unwrap();
                    write_br_if_md(out);
                    out.push('\n');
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
                    op_val(*scrutinee)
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
                    if let Some(real_bi) = maybe_real {
                        writeln!(out, "{tramp_lbl}:").unwrap();
                        writeln!(out, "  br label %{}", ll_block(func, *real_bi)).unwrap();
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
                    1 => writeln!(out, "  ret {} {}", ll_type(func.rets[0])?, op_val(vals[0]))
                        .unwrap(),
                    _ => {
                        let mut cur: Option<LlTmp> = None;
                        for (idx, (&v, &rty)) in vals.iter().zip(func.rets.iter()).enumerate() {
                            let nxt = next_tmp();
                            match cur {
                                None => writeln!(
                                    out,
                                    "  {nxt} = insertvalue {fn_ret_lt} poison, {} {}, {idx}",
                                    ll_type(rty)?,
                                    op_val(v)
                                )
                                .unwrap(),
                                Some(prev) => writeln!(
                                    out,
                                    "  {nxt} = insertvalue {fn_ret_lt} {prev}, {} {}, {idx}",
                                    ll_type(rty)?,
                                    op_val(v)
                                )
                                .unwrap(),
                            }
                            cur = Some(nxt);
                        }
                        writeln!(out, "  ret {fn_ret_lt} {}", cur.unwrap()).unwrap();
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
                arg_str.clear();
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
                    write!(arg_str, " {}", op_val(a)).unwrap();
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
                arg_str.clear();
                for (i, &a) in args.iter().enumerate() {
                    if i > 0 {
                        arg_str.push_str(", ");
                    }
                    let aty = func.value_type(a).unwrap();
                    arg_str.push_str(ll_type(aty)?);
                    format_ll_param_attrs(aty, None, &mut arg_str);
                    write!(arg_str, " {}", op_val(a)).unwrap();
                }
                let fp = op_val(*callee_ptr);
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
            append_dbg_to_range(out, term_start_len, lid, &mut dbg_scratch);
        }
    }

    writeln!(out, "}}").unwrap();
    Ok(())
}

use std::collections::{HashMap, HashSet};

use crate::ir::{
    Block, BlockId, BranchTarget, Callee, DataId, DebugVar, FuncId, Function, HalfConvertOp, Inst,
    SoaId, SoaSchema, StreamElem, Term, Type, ValueId,
};

use super::lexer::{locate_symbol_in_line, suggest_closest, DISCARD_DST};
use super::raw::{ParsedFuncRaw, RawBlock, RawInst, RawTarget, RawTerm};
use super::{ParseError, ParseSpans, TextLoc};

fn resolve_soa_field(
    schema_field: &str,
    soas: &[SoaSchema],
    soa_names: &HashMap<String, SoaId>,
    line: usize,
    col: usize,
) -> Result<(SoaId, u32, Type), ParseError> {
    let Some((sname, fname)) = schema_field.rsplit_once('.') else {
        return Err(ParseError::new(
            line,
            col,
            format!("expected `@Schema.field`, got `@{schema_field}`"),
        ));
    };
    let &sid = soa_names.get(sname).ok_or_else(|| {
        let mut err = ParseError::new(line, col, format!("unknown soa schema `@{sname}`"));
        if let Some(sug) = suggest_closest(sname, soa_names.keys().map(String::as_str)) {
            err = err.with_hint(format!("did you mean `@{sug}`?"));
        }
        err
    })?;
    let schema = &soas[sid.0 as usize];
    let fidx = schema.field_index(fname).ok_or_else(|| {
        let mut err = ParseError::new(
            line,
            col,
            format!("unknown field `{fname}` on soa `@{sname}`"),
        );
        if let Some(sug) = suggest_closest(fname, schema.fields.iter().map(|f| f.name.as_str())) {
            err = err.with_hint(format!("did you mean `{sug}`?"));
        }
        err
    })?;
    Ok((sid, fidx as u32, schema.fields[fidx].ty))
}

enum ResolveErr {
    Poisoned,
    Err(ParseError),
}

impl From<ParseError> for ResolveErr {
    fn from(e: ParseError) -> Self {
        ResolveErr::Err(e)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_raw_func_recovering(
    fid: FuncId,
    raw: ParsedFuncRaw,
    symbols: &HashMap<String, (Callee, Vec<Type>)>,
    soas: &[SoaSchema],
    soa_names: &HashMap<String, SoaId>,
    data_names: &HashMap<String, DataId>,
    spans: &mut ParseSpans,
    src_lines: &[&str],
    errors: &mut Vec<ParseError>,
) -> Function {
    let mut func = Function::new_multi(raw.name, raw.rets);
    func.linkage = raw.linkage;
    func.is_tail = raw.is_tail;
    func.source_loc = raw.source_loc;
    func.param_attrs = raw.param_attrs;
    func.attrs = raw.attrs;
    let mut vals: HashMap<String, ValueId> = HashMap::new();
    let mut poisoned_vals: HashSet<String> = HashSet::new();
    let mut block_map: HashMap<String, BlockId> = HashMap::new();

    for (bi, b) in raw.blocks.iter().enumerate() {
        let bid = BlockId(bi as u32);
        spans.blocks.insert(
            (fid, bid),
            TextLoc::with_len(b.line, b.col, b.name.chars().count()),
        );
        if block_map.insert(b.name.clone(), bid).is_some() {
            errors.push(
                ParseError::new(b.line, b.col, format!("duplicate block `{}`", b.name))
                    .with_len(b.name.chars().count()),
            );
        }
    }

    for (pname, pty) in raw.params {
        if vals.contains_key(&pname) {
            let (scol, slen) =
                locate_symbol_in_line(src_lines, raw.loc.line, raw.loc.col, &format!("%{pname}"));
            errors.push(
                ParseError::new(
                    raw.loc.line,
                    scol,
                    format!("duplicate parameter SSA value `%{pname}`"),
                )
                .with_len(slen),
            );
            continue;
        }
        let id = func.alloc_value(pty, Some(pname.clone()));
        vals.insert(pname, id);
        func.params.push(id);
    }

    let mut block_params: Vec<Vec<ValueId>> = Vec::with_capacity(raw.blocks.len());
    for b in &raw.blocks {
        let mut ps = Vec::with_capacity(b.params.len());
        for (pname, pty) in &b.params {
            if vals.contains_key(pname) {
                let (scol, slen) =
                    locate_symbol_in_line(src_lines, b.line, b.col, &format!("%{pname}"));
                errors.push(
                    ParseError::new(b.line, scol, format!("duplicate SSA value `%{pname}`"))
                        .with_len(slen),
                );
                continue;
            }
            let id = func.alloc_value(*pty, Some(pname.clone()));
            vals.insert(pname.clone(), id);
            ps.push(id);
        }
        block_params.push(ps);
    }

    // Compute RPO visit order over raw blocks so valid non-RPO SSA defs are lowered before uses.
    let num_blocks = raw.blocks.len();
    let mut visit_order = Vec::with_capacity(num_blocks);
    if num_blocks > 0 {
        let mut visited = vec![false; num_blocks];
        let mut postorder = Vec::with_capacity(num_blocks);
        let mut stack: Vec<(usize, bool)> = vec![(0, false)];
        while let Some((bi, expanded)) = stack.pop() {
            if expanded {
                postorder.push(bi);
                continue;
            }
            if visited[bi] {
                continue;
            }
            visited[bi] = true;
            stack.push((bi, true));
            let mut succs = Vec::new();
            match &raw.blocks[bi].term {
                RawTerm::Br(t) => {
                    if let Some(&id) = block_map.get(&t.block) {
                        succs.push(id.0 as usize);
                    }
                }
                RawTerm::BrIf {
                    then_target,
                    else_target,
                    ..
                } => {
                    if let Some(&id) = block_map.get(&then_target.block) {
                        succs.push(id.0 as usize);
                    }
                    if let Some(&id) = block_map.get(&else_target.block) {
                        succs.push(id.0 as usize);
                    }
                }
                RawTerm::Switch { default, cases, .. } => {
                    if let Some(&id) = block_map.get(&default.block) {
                        succs.push(id.0 as usize);
                    }
                    for (_, t) in cases {
                        if let Some(&id) = block_map.get(&t.block) {
                            succs.push(id.0 as usize);
                        }
                    }
                }
                RawTerm::Ret { .. }
                | RawTerm::TailCall { .. }
                | RawTerm::TailCallIndirect { .. }
                | RawTerm::Trap { .. }
                | RawTerm::Unreachable
                | RawTerm::Recovered => {}
            }
            for s in succs.into_iter().rev() {
                if !visited[s] {
                    stack.push((s, false));
                }
            }
        }
        postorder.reverse();
        visit_order.extend(postorder);
        for (bi, &v) in visited.iter().enumerate() {
            if !v {
                visit_order.push(bi);
            }
        }
    }

    let resolve_val = |vals: &HashMap<String, ValueId>,
                       poisoned: &HashSet<String>,
                       name: &str,
                       line: usize,
                       col: usize|
     -> Result<ValueId, ResolveErr> {
        if let Some(&id) = vals.get(name) {
            return Ok(id);
        }
        if poisoned.contains(name) {
            return Err(ResolveErr::Poisoned);
        }
        let needle = format!("%{name}");
        let (scol, slen) = locate_symbol_in_line(src_lines, line, col, &needle);
        let mut err =
            ParseError::new(line, scol, format!("undefined SSA value `%{name}`")).with_len(slen);
        if let Some(sug) = suggest_closest(name, vals.keys().map(String::as_str)) {
            err = err.with_hint(format!("did you mean `%{sug}`?"));
        }
        Err(ResolveErr::Err(err))
    };

    let mut raw_slots: Vec<Option<RawBlock>> = raw.blocks.into_iter().map(Some).collect();
    let mut lowered_slots: Vec<Option<Block>> = vec![None; num_blocks];
    for bi in visit_order {
        let bid = BlockId(bi as u32);
        let b = raw_slots[bi].take().unwrap();
        let mut block = Block {
            name: b.name,
            params: std::mem::take(&mut block_params[bi]),
            insts: Vec::with_capacity(b.insts.len()),
            inst_locs: Vec::new(),
            term: Term::Unterminated,
            term_loc: b.term_loc,
            loop_hint: b.loop_hint,
            branch_hint: b.branch_hint,
        };
        spans.terms.insert((fid, bid), b.term_span);
        for (ri, inst_loc, inst_span) in b.insts {
            let dst_names: Vec<String> = ri
                .dst_names()
                .into_iter()
                .filter(|&d| d != DISCARD_DST)
                .map(str::to_string)
                .collect();
            let pre_len = block.insts.len();
            let insts = &mut block.insts;
            let res: Result<(), ResolveErr> = (|| {
                let resolve_val =
                    |vals: &HashMap<String, ValueId>, name: &str, line: usize, col: usize| {
                        resolve_val(vals, &poisoned_vals, name, line, col)
                    };
                match ri {
                    RawInst::IConst {
                        dst,
                        ty,
                        value,
                        line,
                        col,
                    } => {
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::IConst { dst: id, ty, value });
                    }
                    RawInst::FConst {
                        dst,
                        ty,
                        bits,
                        line,
                        col,
                    } => {
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::FConst { dst: id, ty, bits });
                    }
                    RawInst::IntBin {
                        dst,
                        op,
                        lhs,
                        rhs,
                        flags,
                        line,
                        col,
                    } => {
                        let lhs_id = resolve_val(&vals, &lhs, line, col)?;
                        let rhs_id = resolve_val(&vals, &rhs, line, col)?;
                        let ty = func.value_type(lhs_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::IntBin {
                            dst: id,
                            op,
                            lhs: lhs_id,
                            rhs: rhs_id,
                            flags,
                        });
                    }
                    RawInst::IntOverflow {
                        dsts,
                        op,
                        lhs,
                        rhs,
                        line,
                        col,
                    } => {
                        let lhs_id = resolve_val(&vals, &lhs, line, col)?;
                        let rhs_id = resolve_val(&vals, &rhs, line, col)?;
                        let ty = func.value_type(lhs_id).unwrap();
                        let [d0, d1] = dsts;
                        let r0 = define_val(&mut func, &mut vals, d0, ty, line, col)?;
                        let r1 = define_val(&mut func, &mut vals, d1, Type::Bool, line, col)?;
                        insts.push(Inst::IntOverflow {
                            dsts: [r0, r1],
                            op,
                            lhs: lhs_id,
                            rhs: rhs_id,
                        });
                    }
                    RawInst::FloatUnary {
                        dst,
                        op,
                        val,
                        fmf,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let ty = func.value_type(val_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::FloatUnary {
                            dst: id,
                            op,
                            val: val_id,
                            fmf,
                        });
                    }
                    RawInst::FloatBin {
                        dst,
                        op,
                        lhs,
                        rhs,
                        fmf,
                        line,
                        col,
                    } => {
                        let lhs_id = resolve_val(&vals, &lhs, line, col)?;
                        let rhs_id = resolve_val(&vals, &rhs, line, col)?;
                        let ty = func.value_type(lhs_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::FloatBin {
                            dst: id,
                            op,
                            lhs: lhs_id,
                            rhs: rhs_id,
                            fmf,
                        });
                    }
                    RawInst::Fma {
                        dst,
                        a,
                        b,
                        c,
                        fmf,
                        line,
                        col,
                    } => {
                        let a_id = resolve_val(&vals, &a, line, col)?;
                        let b_id = resolve_val(&vals, &b, line, col)?;
                        let c_id = resolve_val(&vals, &c, line, col)?;
                        let ty = func.value_type(a_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Fma {
                            dst: id,
                            a: a_id,
                            b: b_id,
                            c: c_id,
                            fmf,
                        });
                    }
                    RawInst::Bf16Dot {
                        dst,
                        acc,
                        a,
                        b,
                        line,
                        col,
                    } => {
                        let acc_id = resolve_val(&vals, &acc, line, col)?;
                        let a_id = resolve_val(&vals, &a, line, col)?;
                        let b_id = resolve_val(&vals, &b, line, col)?;
                        let ty = func.value_type(acc_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Bf16Dot {
                            dst: id,
                            acc: acc_id,
                            a: a_id,
                            b: b_id,
                        });
                    }
                    RawInst::VReduceAdd {
                        dst,
                        val,
                        fmf,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let out_ty = func
                            .value_type(val_id)
                            .and_then(Type::vec_elem)
                            .unwrap_or(Type::F32);
                        let id = define_val(&mut func, &mut vals, dst, out_ty, line, col)?;
                        insts.push(Inst::VReduceAdd {
                            dst: id,
                            val: val_id,
                            fmf,
                        });
                    }
                    RawInst::HalfConvert {
                        dst,
                        op,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let vty = func.value_type(val_id).unwrap();
                        let out_ty = match (op, vty) {
                            (HalfConvertOp::Bf16ToF32, Type::V16U8 | Type::V8U16) => Type::V8F32,
                            (HalfConvertOp::Bf16ToF32, Type::V32U8) => Type::V16F32,
                            (HalfConvertOp::F32ToBf16, Type::V8F32) => Type::V8U16,
                            (HalfConvertOp::F32ToBf16, Type::V16F32) => Type::V32U8,
                            (HalfConvertOp::F16ToF32 | HalfConvertOp::Bf16ToF32, _) => Type::F32,
                            (HalfConvertOp::F32ToF16 | HalfConvertOp::F32ToBf16, _) => Type::U16,
                        };
                        let id = define_val(&mut func, &mut vals, dst, out_ty, line, col)?;
                        insts.push(Inst::HalfConvert {
                            dst: id,
                            op,
                            val: val_id,
                        });
                    }
                    RawInst::TrapIf {
                        cond,
                        message,
                        loc,
                        line,
                        col,
                    } => {
                        let cond_id = resolve_val(&vals, &cond, line, col)?;
                        insts.push(Inst::TrapIf {
                            cond: cond_id,
                            message,
                            loc,
                        });
                    }
                    RawInst::Assume { cond, line, col } => {
                        let cond_id = resolve_val(&vals, &cond, line, col)?;
                        insts.push(Inst::Assume { cond: cond_id });
                    }
                    RawInst::VScale { dst, ty, line, col } => {
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::VScale { dst: id, ty });
                    }
                    RawInst::InlineAsm {
                        dsts,
                        template,
                        constraints,
                        args,
                        ret_tys,
                        side_effects,
                        align_stack,
                        intel_dialect,
                        line,
                        col,
                    } => {
                        let mut arg_ids = Vec::with_capacity(args.len());
                        for a in args {
                            arg_ids.push(resolve_val(&vals, &a, line, col)?);
                        }
                        if dsts.len() != ret_tys.len() {
                            return Err(ResolveErr::Err(ParseError::new(
                                line,
                                col,
                                format!(
                                    "`asm` returns {} values, but {} bindings were provided",
                                    ret_tys.len(),
                                    dsts.len()
                                ),
                            )));
                        }
                        let mut dst_ids = Vec::with_capacity(dsts.len());
                        for (d, &rt) in dsts.into_iter().zip(ret_tys.iter()) {
                            dst_ids.push(define_val(&mut func, &mut vals, d, rt, line, col)?);
                        }
                        insts.push(Inst::InlineAsm {
                            dsts: dst_ids,
                            template,
                            constraints,
                            args: arg_ids,
                            ret_tys,
                            side_effects,
                            align_stack,
                            intel_dialect,
                        });
                    }
                    RawInst::Icmp {
                        dst,
                        op,
                        lhs,
                        rhs,
                        line,
                        col,
                    } => {
                        let lhs_id = resolve_val(&vals, &lhs, line, col)?;
                        let rhs_id = resolve_val(&vals, &rhs, line, col)?;
                        let lty = func.value_type(lhs_id).unwrap();
                        let res_ty = if lty.is_vec() { lty } else { Type::Bool };
                        let id = define_val(&mut func, &mut vals, dst, res_ty, line, col)?;
                        insts.push(Inst::Icmp {
                            dst: id,
                            op,
                            lhs: lhs_id,
                            rhs: rhs_id,
                        });
                    }
                    RawInst::Fcmp {
                        dst,
                        op,
                        lhs,
                        rhs,
                        fmf,
                        line,
                        col,
                    } => {
                        let lhs_id = resolve_val(&vals, &lhs, line, col)?;
                        let rhs_id = resolve_val(&vals, &rhs, line, col)?;
                        let lty = func.value_type(lhs_id).unwrap();
                        let res_ty = lty.float_vec_mask().unwrap_or(Type::Bool);
                        let id = define_val(&mut func, &mut vals, dst, res_ty, line, col)?;
                        insts.push(Inst::Fcmp {
                            dst: id,
                            op,
                            lhs: lhs_id,
                            rhs: rhs_id,
                            fmf,
                        });
                    }
                    RawInst::Select {
                        dst,
                        cond,
                        then_val,
                        else_val,
                        line,
                        col,
                    } => {
                        let cond_id = resolve_val(&vals, &cond, line, col)?;
                        let then_id = resolve_val(&vals, &then_val, line, col)?;
                        let else_id = resolve_val(&vals, &else_val, line, col)?;
                        let ty = func.value_type(then_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Select {
                            dst: id,
                            cond: cond_id,
                            then_val: then_id,
                            else_val: else_id,
                        });
                    }
                    RawInst::Zext {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Zext {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::Sext {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Sext {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::Trunc {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Trunc {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::IntToFloat {
                        dst,
                        ty,
                        val,
                        signed,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::IntToFloat {
                            dst: id,
                            ty,
                            val: val_id,
                            signed,
                        });
                    }
                    RawInst::FloatToInt {
                        dst,
                        ty,
                        val,
                        signed,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::FloatToInt {
                            dst: id,
                            ty,
                            val: val_id,
                            signed,
                        });
                    }
                    RawInst::FpExt {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::FpExt {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::FpTrunc {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::FpTrunc {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::Bitcast {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Bitcast {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::PtrToInt {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::PtrToInt {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::IntToPtr {
                        dst,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, Type::Ptr, line, col)?;
                        insts.push(Inst::IntToPtr {
                            dst: id,
                            val: val_id,
                        });
                    }
                    RawInst::Bswap {
                        dst,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let ty = func.value_type(val_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Bswap {
                            dst: id,
                            val: val_id,
                        });
                    }
                    RawInst::VSplat {
                        dst,
                        ty,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::VSplat {
                            dst: id,
                            ty,
                            val: val_id,
                        });
                    }
                    RawInst::VBitmask {
                        dst,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let vty = func.value_type(val_id).unwrap();
                        let mask_ty = vty.bitmask_type().unwrap_or(Type::I32);
                        let id = define_val(&mut func, &mut vals, dst, mask_ty, line, col)?;
                        insts.push(Inst::VBitmask {
                            dst: id,
                            val: val_id,
                        });
                    }
                    RawInst::VExtract {
                        dst,
                        vec,
                        lane,
                        line,
                        col,
                    } => {
                        let vec_id = resolve_val(&vals, &vec, line, col)?;
                        let elem_ty = func
                            .value_type(vec_id)
                            .and_then(Type::vec_elem)
                            .unwrap_or(Type::I32);
                        let id = define_val(&mut func, &mut vals, dst, elem_ty, line, col)?;
                        insts.push(Inst::VExtract {
                            dst: id,
                            vec: vec_id,
                            lane,
                        });
                    }
                    RawInst::VInsert {
                        dst,
                        vec,
                        val,
                        lane,
                        line,
                        col,
                    } => {
                        let vec_id = resolve_val(&vals, &vec, line, col)?;
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let vty = func.value_type(vec_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, vty, line, col)?;
                        insts.push(Inst::VInsert {
                            dst: id,
                            vec: vec_id,
                            val: val_id,
                            lane,
                        });
                    }
                    RawInst::VShuffle {
                        dst,
                        a,
                        b,
                        lanes,
                        line,
                        col,
                    } => {
                        let a_id = resolve_val(&vals, &a, line, col)?;
                        let b_id = resolve_val(&vals, &b, line, col)?;
                        let vty = func.value_type(a_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, vty, line, col)?;
                        insts.push(Inst::VShuffle {
                            dst: id,
                            a: a_id,
                            b: b_id,
                            lanes,
                        });
                    }
                    RawInst::VSelect {
                        dst,
                        mask,
                        then_val,
                        else_val,
                        line,
                        col,
                    } => {
                        let mask_id = resolve_val(&vals, &mask, line, col)?;
                        let then_id = resolve_val(&vals, &then_val, line, col)?;
                        let else_id = resolve_val(&vals, &else_val, line, col)?;
                        let vty = func.value_type(then_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, vty, line, col)?;
                        insts.push(Inst::VSelect {
                            dst: id,
                            mask: mask_id,
                            then_val: then_id,
                            else_val: else_id,
                        });
                    }
                    RawInst::Popcnt {
                        dst,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let ty = func.value_type(val_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Popcnt {
                            dst: id,
                            val: val_id,
                        });
                    }
                    RawInst::Ctz {
                        dst,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let ty = func.value_type(val_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Ctz {
                            dst: id,
                            val: val_id,
                        });
                    }
                    RawInst::Clz {
                        dst,
                        val,
                        line,
                        col,
                    } => {
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let ty = func.value_type(val_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Clz {
                            dst: id,
                            val: val_id,
                        });
                    }
                    RawInst::StackAlloc {
                        dst,
                        size,
                        align,
                        line,
                        col,
                    } => {
                        let id = define_val(&mut func, &mut vals, dst, Type::Ptr, line, col)?;
                        insts.push(Inst::StackAlloc {
                            dst: id,
                            size,
                            align,
                        });
                    }
                    RawInst::DataAddr {
                        dst,
                        data,
                        line,
                        col,
                    } => {
                        let &did = data_names.get(&data).ok_or_else(|| {
                            let mut err = ParseError::new(
                                line,
                                col,
                                format!("unknown data symbol `@{data}`"),
                            );
                            if let Some(sug) =
                                suggest_closest(&data, data_names.keys().map(String::as_str))
                            {
                                err = err.with_hint(format!("did you mean `@{sug}`?"));
                            }
                            err
                        })?;
                        let id = define_val(&mut func, &mut vals, dst, Type::Ptr, line, col)?;
                        insts.push(Inst::DataAddr { dst: id, data: did });
                    }
                    RawInst::FuncAddr {
                        dst,
                        func: fname,
                        line,
                        col,
                    } => {
                        let &(callee_ref, _) = symbols.get(&fname).ok_or_else(|| {
                            let mut err =
                                ParseError::new(line, col, format!("unknown function `@{fname}`"));
                            if let Some(sug) =
                                suggest_closest(&fname, symbols.keys().map(String::as_str))
                            {
                                err = err.with_hint(format!("did you mean `@{sug}`?"));
                            }
                            err
                        })?;
                        let id = define_val(&mut func, &mut vals, dst, Type::Ptr, line, col)?;
                        insts.push(Inst::FuncAddr {
                            dst: id,
                            callee: callee_ref,
                        });
                    }
                    RawInst::TailFuncAddr {
                        dst,
                        func: fname,
                        line,
                        col,
                    } => {
                        let &(callee_ref, _) = symbols.get(&fname).ok_or_else(|| {
                            let mut err =
                                ParseError::new(line, col, format!("unknown function `@{fname}`"));
                            if let Some(sug) =
                                suggest_closest(&fname, symbols.keys().map(String::as_str))
                            {
                                err = err.with_hint(format!("did you mean `@{sug}`?"));
                            }
                            err
                        })?;
                        let Callee::Func(fid) = callee_ref else {
                            return Err(ParseError::new(
                            line,
                            col,
                            format!("`tail_func_addr` requires a defined `tail fn`, got extern `@{fname}`"),
                        )
                        .into());
                        };
                        let id = define_val(&mut func, &mut vals, dst, Type::Ptr, line, col)?;
                        insts.push(Inst::TailFuncAddr { dst: id, func: fid });
                    }
                    RawInst::PtrAdd {
                        dst,
                        base,
                        offset,
                        inbounds,
                        line,
                        col,
                    } => {
                        let base_id = resolve_val(&vals, &base, line, col)?;
                        let offset_id = resolve_val(&vals, &offset, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, Type::Ptr, line, col)?;
                        insts.push(Inst::PtrAdd {
                            dst: id,
                            base: base_id,
                            offset: offset_id,
                            inbounds,
                        });
                    }
                    RawInst::Load {
                        dst,
                        ty,
                        addr,
                        attrs,
                        line,
                        col,
                    } => {
                        let addr_id = resolve_val(&vals, &addr, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::Load {
                            dst: id,
                            ty,
                            addr: addr_id,
                            attrs,
                        });
                    }
                    RawInst::Store {
                        ty,
                        addr,
                        val,
                        attrs,
                        line,
                        col,
                    } => {
                        let addr_id = resolve_val(&vals, &addr, line, col)?;
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        insts.push(Inst::Store {
                            ty,
                            addr: addr_id,
                            val: val_id,
                            attrs,
                        });
                    }
                    RawInst::Memcpy {
                        dst,
                        src,
                        len,
                        line,
                        col,
                    } => {
                        let dst_id = resolve_val(&vals, &dst, line, col)?;
                        let src_id = resolve_val(&vals, &src, line, col)?;
                        let len_id = resolve_val(&vals, &len, line, col)?;
                        insts.push(Inst::Memcpy {
                            dst: dst_id,
                            src: src_id,
                            len: len_id,
                        });
                    }
                    RawInst::Memmove {
                        dst,
                        src,
                        len,
                        line,
                        col,
                    } => {
                        let dst_id = resolve_val(&vals, &dst, line, col)?;
                        let src_id = resolve_val(&vals, &src, line, col)?;
                        let len_id = resolve_val(&vals, &len, line, col)?;
                        insts.push(Inst::Memmove {
                            dst: dst_id,
                            src: src_id,
                            len: len_id,
                        });
                    }
                    RawInst::Memset {
                        dst,
                        val,
                        len,
                        line,
                        col,
                    } => {
                        let dst_id = resolve_val(&vals, &dst, line, col)?;
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let len_id = resolve_val(&vals, &len, line, col)?;
                        insts.push(Inst::Memset {
                            dst: dst_id,
                            val: val_id,
                            len: len_id,
                        });
                    }
                    RawInst::Memcmp {
                        dst,
                        lhs,
                        rhs,
                        len,
                        line,
                        col,
                    } => {
                        let lhs_id = resolve_val(&vals, &lhs, line, col)?;
                        let rhs_id = resolve_val(&vals, &rhs, line, col)?;
                        let len_id = resolve_val(&vals, &len, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, Type::I32, line, col)?;
                        insts.push(Inst::Memcmp {
                            dst: id,
                            lhs: lhs_id,
                            rhs: rhs_id,
                            len: len_id,
                        });
                    }
                    RawInst::Memeq {
                        dst,
                        lhs,
                        rhs,
                        len,
                        line,
                        col,
                    } => {
                        let lhs_id = resolve_val(&vals, &lhs, line, col)?;
                        let rhs_id = resolve_val(&vals, &rhs, line, col)?;
                        let len_id = resolve_val(&vals, &len, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, Type::Bool, line, col)?;
                        insts.push(Inst::Memeq {
                            dst: id,
                            lhs: lhs_id,
                            rhs: rhs_id,
                            len: len_id,
                        });
                    }
                    RawInst::AtomicLoad {
                        dst,
                        ty,
                        addr,
                        order,
                        line,
                        col,
                    } => {
                        let addr_id = resolve_val(&vals, &addr, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::AtomicLoad {
                            dst: id,
                            ty,
                            addr: addr_id,
                            order,
                        });
                    }
                    RawInst::AtomicStore {
                        ty,
                        addr,
                        val,
                        order,
                        line,
                        col,
                    } => {
                        let addr_id = resolve_val(&vals, &addr, line, col)?;
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        insts.push(Inst::AtomicStore {
                            ty,
                            addr: addr_id,
                            val: val_id,
                            order,
                        });
                    }
                    RawInst::AtomicRmw {
                        dst,
                        op,
                        addr,
                        val,
                        order,
                        line,
                        col,
                    } => {
                        let addr_id = resolve_val(&vals, &addr, line, col)?;
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        let ty = func.value_type(val_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, ty, line, col)?;
                        insts.push(Inst::AtomicRmw {
                            dst: id,
                            op,
                            addr: addr_id,
                            val: val_id,
                            order,
                        });
                    }
                    RawInst::AtomicCmpxchg {
                        dsts,
                        addr,
                        expected,
                        desired,
                        success,
                        failure,
                        line,
                        col,
                    } => {
                        let addr_id = resolve_val(&vals, &addr, line, col)?;
                        let expected_id = resolve_val(&vals, &expected, line, col)?;
                        let desired_id = resolve_val(&vals, &desired, line, col)?;
                        let ty = func.value_type(expected_id).unwrap();
                        let [d0, d1] = dsts;
                        let r0 = define_val(&mut func, &mut vals, d0, ty, line, col)?;
                        let r1 = define_val(&mut func, &mut vals, d1, Type::Bool, line, col)?;
                        insts.push(Inst::AtomicCmpxchg {
                            dsts: [r0, r1],
                            addr: addr_id,
                            expected: expected_id,
                            desired: desired_id,
                            success,
                            failure,
                        });
                    }
                    RawInst::Fence { order } => {
                        insts.push(Inst::Fence { order });
                    }
                    RawInst::Call {
                        dsts,
                        callee,
                        args,
                        arg_attrs,
                        line,
                        col,
                    } => {
                        let (callee_ref, ret_tys) = symbols.get(&callee).ok_or_else(|| {
                            let mut err =
                                ParseError::new(line, col, format!("unknown function `@{callee}`"));
                            if let Some(sug) =
                                suggest_closest(&callee, symbols.keys().map(String::as_str))
                            {
                                err = err.with_hint(format!("did you mean `@{sug}`?"));
                            }
                            err
                        })?;
                        let mut arg_ids = Vec::with_capacity(args.len());
                        for a in args {
                            arg_ids.push(resolve_val(&vals, &a, line, col)?);
                        }
                        if dsts.len() != ret_tys.len() {
                            let hint = if dsts.is_empty() && !ret_tys.is_empty() {
                                format!(
                                "bind the return value(s) or discard with `_ = call @{callee}(...)`"
                            )
                            } else {
                                format!(
                                "`@{callee}` returns {} value(s); match the left-hand side bindings",
                                ret_tys.len()
                            )
                            };
                            return Err(ParseError::new(
                                line,
                                col,
                                format!(
                                    "call `@{callee}` returns {} value(s), bound {}",
                                    ret_tys.len(),
                                    dsts.len()
                                ),
                            )
                            .with_hint(hint)
                            .into());
                        }
                        let mut dst_ids = Vec::with_capacity(dsts.len());
                        for (dname, &rty) in dsts.into_iter().zip(ret_tys.iter()) {
                            dst_ids.push(define_val(&mut func, &mut vals, dname, rty, line, col)?);
                        }
                        insts.push(Inst::Call {
                            dsts: dst_ids,
                            callee: *callee_ref,
                            args: arg_ids,
                            arg_attrs,
                        });
                    }
                    RawInst::CallIndirect {
                        dsts,
                        callee_ptr,
                        args,
                        param_tys,
                        param_attrs,
                        ret_tys,
                        line,
                        col,
                    } => {
                        let ptr_id = resolve_val(&vals, &callee_ptr, line, col)?;
                        let mut arg_ids = Vec::with_capacity(args.len());
                        for a in args {
                            arg_ids.push(resolve_val(&vals, &a, line, col)?);
                        }
                        if dsts.len() != ret_tys.len() {
                            return Err(ParseError::new(
                            line,
                            col,
                            format!(
                                "`call_indirect` returns {} value(s), bound {}",
                                ret_tys.len(),
                                dsts.len()
                            ),
                        )
                        .with_hint("match the left-hand side bindings to the `-> RetTy` signature (or use `_` to discard)")
                        .into());
                        }
                        let mut dst_ids = Vec::with_capacity(dsts.len());
                        for (dname, &rty) in dsts.into_iter().zip(ret_tys.iter()) {
                            dst_ids.push(define_val(&mut func, &mut vals, dname, rty, line, col)?);
                        }
                        insts.push(Inst::CallIndirect {
                            dsts: dst_ids,
                            callee_ptr: ptr_id,
                            param_tys,
                            param_attrs,
                            ret_tys,
                            args: arg_ids,
                        });
                    }
                    RawInst::SoaAlloc {
                        dst,
                        schema,
                        count,
                        allocator,
                        line,
                        col,
                    } => {
                        let &sid = soa_names.get(&schema).ok_or_else(|| {
                            ParseError::new(line, col, format!("unknown soa schema `@{schema}`"))
                        })?;
                        let count_id = resolve_val(&vals, &count, line, col)?;
                        let alloc_id = match allocator {
                            Some(a) => Some(resolve_val(&vals, &a, line, col)?),
                            None => None,
                        };
                        let id = define_val(&mut func, &mut vals, dst, Type::Soa(sid), line, col)?;
                        insts.push(Inst::SoaAlloc {
                            dst: id,
                            schema: sid,
                            count: count_id,
                            allocator: alloc_id,
                        });
                    }
                    RawInst::SoaFree {
                        table,
                        deallocator,
                        line,
                        col,
                    } => {
                        let table_id = resolve_val(&vals, &table, line, col)?;
                        let dealloc_id = match deallocator {
                            Some(d) => Some(resolve_val(&vals, &d, line, col)?),
                            None => None,
                        };
                        insts.push(Inst::SoaFree {
                            table: table_id,
                            deallocator: dealloc_id,
                        });
                    }
                    RawInst::SoaLoad {
                        dst,
                        schema_field,
                        table,
                        index,
                        line,
                        col,
                    } => {
                        let (sid, fidx, fty) =
                            resolve_soa_field(&schema_field, soas, soa_names, line, col)?;
                        let table_id = resolve_val(&vals, &table, line, col)?;
                        let index_id = resolve_val(&vals, &index, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, fty, line, col)?;
                        insts.push(Inst::SoaLoad {
                            dst: id,
                            schema: sid,
                            field: fidx,
                            table: table_id,
                            index: index_id,
                        });
                    }
                    RawInst::SoaStore {
                        schema_field,
                        table,
                        index,
                        val,
                        line,
                        col,
                    } => {
                        let (sid, fidx, _) =
                            resolve_soa_field(&schema_field, soas, soa_names, line, col)?;
                        let table_id = resolve_val(&vals, &table, line, col)?;
                        let index_id = resolve_val(&vals, &index, line, col)?;
                        let val_id = resolve_val(&vals, &val, line, col)?;
                        insts.push(Inst::SoaStore {
                            schema: sid,
                            field: fidx,
                            table: table_id,
                            index: index_id,
                            val: val_id,
                        });
                    }
                    RawInst::StreamSlice {
                        dst,
                        elem,
                        base,
                        len,
                        alias_region,
                        align,
                        line,
                        col,
                    } => {
                        let base_id = resolve_val(&vals, &base, line, col)?;
                        let len_id = resolve_val(&vals, &len, line, col)?;
                        let id =
                            define_val(&mut func, &mut vals, dst, Type::Stream(elem), line, col)?;
                        insts.push(Inst::StreamSlice {
                            dst: id,
                            elem,
                            base: base_id,
                            len: len_id,
                            alias_region,
                            align,
                        });
                    }
                    RawInst::StreamSoa {
                        dst,
                        schema_field,
                        table,
                        len,
                        line,
                        col,
                    } => {
                        let (sid, fidx, fty) =
                            resolve_soa_field(&schema_field, soas, soa_names, line, col)?;
                        let elem =
                            StreamElem::from_type(fty).ok_or_else(|| {
                                ParseError::new(
                            line,
                            col,
                            format!("soa field `{schema_field}` has non-streamable type `{fty}`"),
                        )
                            })?;
                        let table_id = resolve_val(&vals, &table, line, col)?;
                        let len_id = resolve_val(&vals, &len, line, col)?;
                        let id =
                            define_val(&mut func, &mut vals, dst, Type::Stream(elem), line, col)?;
                        insts.push(Inst::StreamSoa {
                            dst: id,
                            schema: sid,
                            field: fidx,
                            table: table_id,
                            len: len_id,
                        });
                    }
                    RawInst::StreamRange {
                        dst,
                        start,
                        end,
                        line,
                        col,
                    } => {
                        let start_id = resolve_val(&vals, &start, line, col)?;
                        let end_id = resolve_val(&vals, &end, line, col)?;
                        let id = define_val(
                            &mut func,
                            &mut vals,
                            dst,
                            Type::Stream(StreamElem::U64),
                            line,
                            col,
                        )?;
                        insts.push(Inst::StreamRange {
                            dst: id,
                            start: start_id,
                            end: end_id,
                        });
                    }
                    RawInst::StreamMap {
                        dst,
                        stream,
                        func: fn_name,
                        env,
                        line,
                        col,
                    } => {
                        let stream_id = resolve_val(&vals, &stream, line, col)?;
                        let mut env_ids = Vec::with_capacity(env.len());
                        for e in env {
                            env_ids.push(resolve_val(&vals, &e, line, col)?);
                        }
                        let (callee_ref, ret_tys) = symbols.get(&fn_name).ok_or_else(|| {
                            ParseError::new(line, col, format!("unknown function `@{fn_name}`"))
                        })?;
                        let Callee::Func(fid) = *callee_ref else {
                            return Err(ParseError::new(
                                line,
                                col,
                                format!(
                                    "`stream_map` requires a defined `fn`, got extern `@{fn_name}`"
                                ),
                            )
                            .into());
                        };
                        let ret_ty = ret_tys.first().copied().unwrap_or(Type::Void);
                        let out_elem = StreamElem::from_type(ret_ty).ok_or_else(|| {
                        ParseError::new(
                            line,
                            col,
                            format!("`stream_map @{fn_name}` returns non-streamable type `{ret_ty}`"),
                        )
                    })?;
                        let id = define_val(
                            &mut func,
                            &mut vals,
                            dst,
                            Type::Stream(out_elem),
                            line,
                            col,
                        )?;
                        insts.push(Inst::StreamMap {
                            dst: id,
                            stream: stream_id,
                            func: fid,
                            env: env_ids,
                        });
                    }
                    RawInst::StreamFilter {
                        dst,
                        stream,
                        pred: pred_name,
                        env,
                        line,
                        col,
                    } => {
                        let stream_id = resolve_val(&vals, &stream, line, col)?;
                        let mut env_ids = Vec::with_capacity(env.len());
                        for e in env {
                            env_ids.push(resolve_val(&vals, &e, line, col)?);
                        }
                        let (callee_ref, _) = symbols.get(&pred_name).ok_or_else(|| {
                            ParseError::new(line, col, format!("unknown function `@{pred_name}`"))
                        })?;
                        let Callee::Func(fid) = *callee_ref else {
                            return Err(ParseError::new(
                            line,
                            col,
                            format!("`stream_filter` requires a defined `fn`, got extern `@{pred_name}`"),
                        )
                        .into());
                        };
                        let st = func.value_type(stream_id).unwrap();
                        let id = define_val(&mut func, &mut vals, dst, st, line, col)?;
                        insts.push(Inst::StreamFilter {
                            dst: id,
                            stream: stream_id,
                            pred: fid,
                            env: env_ids,
                        });
                    }
                    RawInst::StreamReduce {
                        dst,
                        stream,
                        init,
                        func: fn_name,
                        env,
                        line,
                        col,
                    } => {
                        let stream_id = resolve_val(&vals, &stream, line, col)?;
                        let init_id = resolve_val(&vals, &init, line, col)?;
                        let mut env_ids = Vec::with_capacity(env.len());
                        for e in env {
                            env_ids.push(resolve_val(&vals, &e, line, col)?);
                        }
                        let (callee_ref, ret_tys) = symbols.get(&fn_name).ok_or_else(|| {
                            ParseError::new(line, col, format!("unknown function `@{fn_name}`"))
                        })?;
                        let Callee::Func(fid) = *callee_ref else {
                            return Err(ParseError::new(
                            line,
                            col,
                            format!("`stream_reduce` requires a defined `fn`, got extern `@{fn_name}`"),
                        )
                        .into());
                        };
                        let ret_ty = ret_tys.first().copied().unwrap_or(Type::Void);
                        let id = define_val(&mut func, &mut vals, dst, ret_ty, line, col)?;
                        insts.push(Inst::StreamReduce {
                            dst: id,
                            stream: stream_id,
                            init: init_id,
                            func: fid,
                            env: env_ids,
                        });
                    }
                    RawInst::StreamCountEq {
                        dst,
                        stream,
                        needle,
                        line,
                        col,
                    } => {
                        let stream_id = resolve_val(&vals, &stream, line, col)?;
                        let needle_id = resolve_val(&vals, &needle, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, Type::U64, line, col)?;
                        insts.push(Inst::StreamCountEq {
                            dst: id,
                            stream: stream_id,
                            needle: needle_id,
                        });
                    }
                    RawInst::StreamFindEq {
                        dst,
                        stream,
                        needle,
                        line,
                        col,
                    } => {
                        let stream_id = resolve_val(&vals, &stream, line, col)?;
                        let needle_id = resolve_val(&vals, &needle, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, Type::U64, line, col)?;
                        insts.push(Inst::StreamFindEq {
                            dst: id,
                            stream: stream_id,
                            needle: needle_id,
                        });
                    }
                    RawInst::StreamFindAny {
                        dst,
                        stream,
                        needles,
                        line,
                        col,
                    } => {
                        let stream_id = resolve_val(&vals, &stream, line, col)?;
                        let mut needle_ids = Vec::with_capacity(needles.len());
                        for n in needles {
                            needle_ids.push(resolve_val(&vals, &n, line, col)?);
                        }
                        let id = define_val(&mut func, &mut vals, dst, Type::U64, line, col)?;
                        insts.push(Inst::StreamFindAny {
                            dst: id,
                            stream: stream_id,
                            needles: needle_ids,
                        });
                    }
                    RawInst::RegionEnter {
                        dst,
                        allocator,
                        deallocator,
                        line,
                        col,
                    } => {
                        let alloc_id = match allocator {
                            Some(a) => Some(resolve_val(&vals, &a, line, col)?),
                            None => None,
                        };
                        let dealloc_id = match deallocator {
                            Some(d) => Some(resolve_val(&vals, &d, line, col)?),
                            None => None,
                        };
                        let id = define_val(&mut func, &mut vals, dst, Type::Region, line, col)?;
                        insts.push(Inst::RegionEnter {
                            dst: id,
                            allocator: alloc_id,
                            deallocator: dealloc_id,
                        });
                    }
                    RawInst::RegionAlloc {
                        dst,
                        region,
                        size,
                        align,
                        line,
                        col,
                    } => {
                        let reg_id = resolve_val(&vals, &region, line, col)?;
                        let size_id = resolve_val(&vals, &size, line, col)?;
                        let id = define_val(&mut func, &mut vals, dst, Type::Ptr, line, col)?;
                        insts.push(Inst::RegionAlloc {
                            dst: id,
                            region: reg_id,
                            size: size_id,
                            align,
                        });
                    }
                    RawInst::RegionExit { region, line, col } => {
                        let reg_id = resolve_val(&vals, &region, line, col)?;
                        insts.push(Inst::RegionExit { region: reg_id });
                    }
                }
                Ok(())
            })();
            match res {
                Ok(()) => {
                    spans.insts.insert((fid, bid, pre_len), inst_span);
                    if let Some(loc) = inst_loc {
                        block.set_inst_loc(pre_len, loc);
                    }
                }
                Err(ResolveErr::Err(err)) => {
                    errors.push(err);
                    for d in dst_names {
                        poisoned_vals.insert(d);
                    }
                }
                Err(ResolveErr::Poisoned) => {
                    for d in dst_names {
                        poisoned_vals.insert(d);
                    }
                }
            }
        }
        block.normalize_inst_locs();

        let term_res: Result<Term, ResolveErr> = (|| {
            let resolve_val =
                |vals: &HashMap<String, ValueId>, name: &str, line: usize, col: usize| {
                    resolve_val(vals, &poisoned_vals, name, line, col)
                };
            Ok(match b.term {
                RawTerm::Br(t) => Term::Br(lower_target(
                    &block_map,
                    &vals,
                    &poisoned_vals,
                    src_lines,
                    t,
                )?),
                RawTerm::BrIf {
                    cond,
                    then_target,
                    else_target,
                    line,
                    col,
                } => Term::BrIf {
                    cond: resolve_val(&vals, &cond, line, col)?,
                    then_target: lower_target(
                        &block_map,
                        &vals,
                        &poisoned_vals,
                        src_lines,
                        then_target,
                    )?,
                    else_target: lower_target(
                        &block_map,
                        &vals,
                        &poisoned_vals,
                        src_lines,
                        else_target,
                    )?,
                },
                RawTerm::Switch {
                    scrutinee,
                    default,
                    cases,
                    line,
                    col,
                } => {
                    let scrutinee_id = resolve_val(&vals, &scrutinee, line, col)?;
                    let def_t =
                        lower_target(&block_map, &vals, &poisoned_vals, src_lines, default)?;
                    let mut lowered_cases = Vec::with_capacity(cases.len());
                    for (v, t) in cases {
                        lowered_cases.push((
                            v,
                            lower_target(&block_map, &vals, &poisoned_vals, src_lines, t)?,
                        ));
                    }
                    Term::Switch {
                        scrutinee: scrutinee_id,
                        default: def_t,
                        cases: lowered_cases,
                    }
                }
                RawTerm::Ret {
                    vals: rvals,
                    line,
                    col,
                } => {
                    let mut ids = Vec::with_capacity(rvals.len());
                    for name in rvals {
                        ids.push(resolve_val(&vals, &name, line, col)?);
                    }
                    Term::Ret(ids)
                }
                RawTerm::TailCall {
                    callee,
                    args,
                    line,
                    col,
                } => {
                    let (callee_ref, _) = symbols.get(&callee).ok_or_else(|| {
                        let (scol, slen) =
                            locate_symbol_in_line(src_lines, line, col, &format!("@{callee}"));
                        let mut err =
                            ParseError::new(line, scol, format!("unknown function `@{callee}`"))
                                .with_len(slen);
                        if let Some(sug) =
                            suggest_closest(&callee, symbols.keys().map(String::as_str))
                        {
                            err = err.with_hint(format!("did you mean `@{sug}`?"));
                        }
                        err
                    })?;
                    let mut arg_ids = Vec::with_capacity(args.len());
                    for a in args {
                        arg_ids.push(resolve_val(&vals, &a, line, col)?);
                    }
                    Term::TailCall {
                        callee: *callee_ref,
                        args: arg_ids,
                    }
                }
                RawTerm::TailCallIndirect {
                    callee_ptr,
                    args,
                    param_tys,
                    ret_tys,
                    line,
                    col,
                } => {
                    let ptr_id = resolve_val(&vals, &callee_ptr, line, col)?;
                    let mut arg_ids = Vec::with_capacity(args.len());
                    for a in args {
                        arg_ids.push(resolve_val(&vals, &a, line, col)?);
                    }
                    Term::TailCallIndirect {
                        callee_ptr: ptr_id,
                        param_tys,
                        ret_tys,
                        args: arg_ids,
                    }
                }
                RawTerm::Trap { message, loc } => Term::Trap { message, loc },
                RawTerm::Unreachable | RawTerm::Recovered => Term::Unreachable,
            })
        })();

        block.term = match term_res {
            Ok(t) => t,
            Err(ResolveErr::Err(e)) => {
                errors.push(e);
                Term::Unreachable
            }
            Err(ResolveErr::Poisoned) => Term::Unreachable,
        };
        lowered_slots[bi] = Some(block);
    }

    for dv in raw.debug_vars {
        match resolve_val(&vals, &poisoned_vals, &dv.value, dv.line, dv.col) {
            Ok(value) => {
                func.add_debug_var(DebugVar {
                    name: dv.name,
                    value,
                    arg_index: dv.arg_index,
                    loc: dv.loc,
                    dbg_type: dv.dbg_type,
                });
            }
            Err(ResolveErr::Err(e)) => errors.push(e),
            Err(ResolveErr::Poisoned) => {}
        }
    }

    func.blocks = lowered_slots.into_iter().map(Option::unwrap).collect();
    func
}

fn define_val(
    func: &mut Function,
    vals: &mut HashMap<String, ValueId>,
    name: String,
    ty: Type,
    line: usize,
    col: usize,
) -> Result<ValueId, ParseError> {
    if name == DISCARD_DST {
        return Ok(func.alloc_value(ty, None));
    }
    if vals.contains_key(&name) {
        return Err(ParseError::new(
            line,
            col,
            format!("duplicate SSA value `%{name}`"),
        )
        .with_len(name.chars().count() + 1)
        .with_hint("SSA values must be unique within a function; use a fresh `%name` or a block parameter"));
    }
    let id = func.alloc_value(ty, Some(name.clone()));
    vals.insert(name, id);
    Ok(id)
}

fn lower_target(
    block_map: &HashMap<String, BlockId>,
    vals: &HashMap<String, ValueId>,
    poisoned: &HashSet<String>,
    src_lines: &[&str],
    t: RawTarget,
) -> Result<BranchTarget, ResolveErr> {
    let &block = block_map.get(&t.block).ok_or_else(|| {
        let mut err = ParseError::new(t.line, t.col, format!("unknown block `{}`", t.block))
            .with_len(t.block.chars().count());
        if let Some(sug) = suggest_closest(&t.block, block_map.keys().map(String::as_str)) {
            err = err.with_hint(format!("did you mean `{sug}`?"));
        }
        ResolveErr::Err(err)
    })?;
    let mut args = Vec::with_capacity(t.args.len());
    for a in t.args {
        if let Some(&id) = vals.get(&a) {
            args.push(id);
        } else if poisoned.contains(&a) {
            return Err(ResolveErr::Poisoned);
        } else {
            let (scol, slen) = locate_symbol_in_line(src_lines, t.line, t.col, &format!("%{a}"));
            let mut err =
                ParseError::new(t.line, scol, format!("undefined SSA value `%{a}`")).with_len(slen);
            if let Some(sug) = suggest_closest(&a, vals.keys().map(String::as_str)) {
                err = err.with_hint(format!("did you mean `%{sug}`?"));
            }
            return Err(ResolveErr::Err(err));
        }
    }
    Ok(BranchTarget { block, args })
}

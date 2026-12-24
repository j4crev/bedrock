use std::collections::{HashMap, HashSet};

use bedrock_ir::{
    Block, BlockId, BranchTarget, Callee, DataInit, DataRelocTarget, FnLinkage, Function,
    InlineHint, Inst, Module, ParamAttr, SourceLoc, Term, ValueId,
};

const MAX_INLINE_INSTS: usize = 24;

/// Returns `true` if `func` carries an ABI-layout parameter attribute (`byval`/`sret`) that
/// changes calling-convention semantics and prevents naive inlining / self-TCE without copying.
/// Optimization attributes like `noundef` and `noalias` are safe to inline / convert to loops.
fn has_inlining_blocking_param_attr(func: &Function) -> bool {
    func.param_attrs
        .iter()
        .any(|attr| matches!(attr, Some(ParamAttr::ByVal { .. } | ParamAttr::SRet { .. })))
}

/// General single-block function inlining pass (Tier 3.9).
///
/// Inlines small, non-recursive, local single-block helper functions directly at every `call`
/// site (supporting void, single, and multi-value returns!), eliminating call overhead across
/// the entire module—not just inside stream pipelines.
pub fn inline_small_functions(module: &mut Module) {
    // Collect directly called local functions so we only clone callees that are actually used.
    let mut direct_callees: Vec<bool> = vec![false; module.functions.len()];
    for (fi, func) in module.functions.iter().enumerate() {
        for block in &func.blocks {
            for inst in &block.insts {
                if let Inst::Call {
                    callee: Callee::Func(cid),
                    ..
                } = *inst
                {
                    let ci = cid.0 as usize;
                    if ci != fi && ci < direct_callees.len() {
                        direct_callees[ci] = true;
                    }
                }
            }
        }
    }

    // Only clone functions that are actually called and eligible for inlining.
    let snapshots: HashMap<usize, Function> = module
        .functions
        .iter()
        .enumerate()
        .filter(|(idx, f)| {
            direct_callees[*idx]
                && f.linkage == FnLinkage::Local
                && !f.is_tail
                && f.attrs.inline != InlineHint::NoInline
                && !f.attrs.cold
                && can_inline_single_block(f, MAX_INLINE_INSTS)
        })
        .map(|(idx, f)| (idx, f.clone()))
        .collect();

    if !snapshots.is_empty() {
        for fi in 0..module.functions.len() {
            let mut subst: Vec<Option<ValueId>> = Vec::new();
            let mut has_subst = false;
            let func = &mut module.functions[fi];

            for bi in 0..func.blocks.len() {
                let old = func.blocks[bi].take_insts_with_locs();
                let mut new_insts = Vec::with_capacity(old.len());
                let mut new_locs = Vec::with_capacity(old.len());

                for (mut inst, call_loc) in old {
                    if has_subst {
                        remap_inst_operands(&mut inst, &subst);
                    }
                    if let Inst::Call {
                        ref dsts,
                        callee: Callee::Func(callee_fid),
                        ref args,
                        ..
                    } = inst
                    {
                        let ci = callee_fid.0 as usize;
                        if ci != fi {
                            if let Some(callee) = snapshots.get(&ci) {
                                let ret_vals = inline_single_block_into(
                                    func,
                                    callee,
                                    args,
                                    call_loc.as_ref(),
                                    &mut new_insts,
                                    &mut new_locs,
                                );
                                for (&old_dst, new_val) in dsts.iter().zip(ret_vals) {
                                    let idx = old_dst.0 as usize;
                                    if idx >= subst.len() {
                                        subst.resize(idx + 1, None);
                                    }
                                    subst[idx] = Some(new_val);
                                    has_subst = true;
                                }
                                continue;
                            }
                        }
                    }
                    new_insts.push(inst);
                    new_locs.push(call_loc);
                }

                func.blocks[bi].set_insts_with_locs(new_insts, new_locs);
                if has_subst {
                    remap_term_operands(&mut func.blocks[bi].term, &subst);
                }
            }

            // Second pass guarantees all substituted values are rewritten even for out-of-order blocks.
            if has_subst {
                for block in &mut func.blocks {
                    for inst in &mut block.insts {
                        remap_inst_operands(inst, &subst);
                    }
                    remap_term_operands(&mut block.term, &subst);
                }
                for dv in &mut func.debug_vars {
                    dv.value = resolve_subst(dv.value, &subst);
                }
            }
        }
    }

    inline_tail_calls_and_eliminate_self_tail_calls(module);
}

/// Inlines small single-block local `tail fn` callees at `tail_call` sites, converts self-recursive
/// `tail_call` loops into direct SSA loops, and demotes local `tail fn`s that no longer participate in tail calls.
fn inline_tail_calls_and_eliminate_self_tail_calls(module: &mut Module) {
    // 1. Inline small single-block `tail fn` callees into `Term::TailCall` sites.
    let mut direct_tail_callees: Vec<bool> = vec![false; module.functions.len()];
    for (fi, func) in module.functions.iter().enumerate() {
        if !func.is_tail {
            continue;
        }
        for block in &func.blocks {
            if let Term::TailCall {
                callee: Callee::Func(cid),
                ..
            } = block.term
            {
                let ci = cid.0 as usize;
                if ci != fi && ci < direct_tail_callees.len() {
                    direct_tail_callees[ci] = true;
                }
            }
        }
    }

    let tail_snapshots: HashMap<usize, Function> = module
        .functions
        .iter()
        .enumerate()
        .filter(|(idx, f)| {
            direct_tail_callees[*idx]
                && f.linkage == FnLinkage::Local
                && f.is_tail
                && f.attrs.inline != InlineHint::NoInline
                && !f.attrs.cold
                && can_inline_single_block_tail(f, *idx, MAX_INLINE_INSTS)
        })
        .map(|(idx, f)| (idx, f.clone()))
        .collect();

    if !tail_snapshots.is_empty() {
        for fi in 0..module.functions.len() {
            let func = &mut module.functions[fi];
            if !func.is_tail {
                continue;
            }
            for bi in 0..func.blocks.len() {
                let maybe_inline = match &func.blocks[bi].term {
                    Term::TailCall {
                        callee: Callee::Func(cid),
                        args,
                    } => {
                        let ci = cid.0 as usize;
                        if ci != fi && tail_snapshots.contains_key(&ci) {
                            Some((ci, args.clone()))
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some((ci, args)) = maybe_inline {
                    let callee = &tail_snapshots[&ci];
                    let mut map: HashMap<ValueId, ValueId> = HashMap::new();
                    for (&p, &a) in callee.params.iter().zip(args.iter()) {
                        map.insert(p, a);
                    }
                    let caller_term_loc = func.blocks[bi].term_loc.clone();
                    let mut cloned_insts = Vec::with_capacity(callee.blocks[0].insts.len());
                    let mut cloned_locs = Vec::with_capacity(callee.blocks[0].insts.len());
                    for (ci_idx, inst) in callee.blocks[0].insts.iter().enumerate() {
                        let mut cloned = inst.clone();
                        cloned.visit_uses_mut(|v| *v = map[v]);
                        cloned.visit_defs_mut(|d| {
                            let old = *d;
                            let ty = callee.value_type(old).unwrap();
                            let new_id = func.alloc_value(ty, None);
                            map.insert(old, new_id);
                            *d = new_id;
                        });
                        cloned_insts.push(cloned);
                        let loc = callee.blocks[0]
                            .inst_loc(ci_idx)
                            .cloned()
                            .or_else(|| caller_term_loc.clone());
                        cloned_locs.push(loc);
                    }
                    let mut new_term = callee.blocks[0].term.clone();
                    new_term.visit_uses_mut(|v| *v = map[v]);
                    func.blocks[bi].extend_insts_with_locs(cloned_insts, cloned_locs);
                    func.blocks[bi].term = new_term;
                    func.blocks[bi].term_loc =
                        callee.blocks[0].term_loc.clone().or(caller_term_loc);
                    func.blocks[bi].loop_hint = callee.blocks[0].loop_hint;
                }
            }
        }
    }

    // 2. Convert self-recursive `Term::TailCall`s into a local SSA loop with a dedicated preheader.
    for fi in 0..module.functions.len() {
        let func = &mut module.functions[fi];
        let has_self_tc = func.blocks.iter().any(|b| {
            matches!(b.term, Term::TailCall { callee: Callee::Func(cid), .. } if cid.0 as usize == fi)
        });
        if !has_self_tc
            || func.blocks.is_empty()
            || !func.blocks[0].params.is_empty()
            || has_inlining_blocking_param_attr(func)
        {
            continue;
        }
        let has_stack_alloc = func
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| matches!(i, Inst::StackAlloc { .. })));
        if has_stack_alloc {
            continue;
        }

        let mut loop_params = Vec::with_capacity(func.params.len());
        let mut param_map: HashMap<ValueId, ValueId> = HashMap::with_capacity(func.params.len());
        for &p in &func.params.clone() {
            let ty = func.value_type(p).unwrap();
            let lp = func.alloc_value(ty, None);
            loop_params.push(lp);
            param_map.insert(p, lp);
        }

        let shift_target = |t: &mut BranchTarget| {
            if t.block == BlockId(0) {
                t.args = loop_params.clone();
            }
            t.block = BlockId(t.block.0 + 1);
        };

        // Rewrite uses of function params -> loop header block params, shift block ids by +1,
        // and replace self tail_calls with branches to the loop header (BlockId(1)).
        for block in &mut func.blocks {
            for inst in &mut block.insts {
                inst.visit_uses_mut(|v| {
                    if let Some(&lp) = param_map.get(v) {
                        *v = lp;
                    }
                });
            }
            block.term.visit_uses_mut(|v| {
                if let Some(&lp) = param_map.get(v) {
                    *v = lp;
                }
            });
            match &mut block.term {
                Term::Br(t) => shift_target(t),
                Term::BrIf {
                    then_target,
                    else_target,
                    ..
                } => {
                    shift_target(then_target);
                    shift_target(else_target);
                }
                Term::Switch { default, cases, .. } => {
                    shift_target(default);
                    for (_, t) in cases {
                        shift_target(t);
                    }
                }
                Term::TailCall {
                    callee: Callee::Func(cid),
                    args,
                } if cid.0 as usize == fi => {
                    let branch_args = std::mem::take(args);
                    block.term = Term::Br(BranchTarget {
                        block: BlockId(1),
                        args: branch_args,
                    });
                }
                _ => {}
            }
        }
        for dv in &mut func.debug_vars {
            if let Some(&lp) = param_map.get(&dv.value) {
                dv.value = lp;
            }
        }

        let existing_names: std::collections::HashSet<String> =
            func.blocks.iter().map(|b| b.name.clone()).collect();
        let entry_name = if !existing_names.contains("tce_entry") {
            "tce_entry".to_string()
        } else {
            let mut n = 1usize;
            loop {
                let cand = format!("tce_entry_{n}");
                if !existing_names.contains(&cand) {
                    break cand;
                }
                n += 1;
            }
        };

        func.blocks[0].params = loop_params;
        let entry_args = func.params.clone();
        func.blocks.insert(
            0,
            Block::with_parts(
                entry_name,
                Vec::new(),
                Vec::new(),
                Term::Br(BranchTarget {
                    block: BlockId(1),
                    args: entry_args,
                }),
            ),
        );
    }

    // 3. Demote local `tail fn`s that no longer participate in any direct, indirect, or static-data tail call.
    let mut tail_referenced: HashSet<usize> = HashSet::new();
    for d in &module.data {
        for item in &d.items {
            if let DataInit::SymAddr {
                target: DataRelocTarget::TailFunc(fid),
                ..
            } = *item
            {
                tail_referenced.insert(fid.0 as usize);
            }
        }
    }
    for func in &module.functions {
        for block in &func.blocks {
            for inst in &block.insts {
                if let Inst::TailFuncAddr { func: fid, .. } = inst {
                    tail_referenced.insert(fid.0 as usize);
                }
            }
            if let Term::TailCall {
                callee: Callee::Func(fid),
                ..
            } = block.term
            {
                tail_referenced.insert(fid.0 as usize);
            }
        }
    }
    for (fi, func) in module.functions.iter_mut().enumerate() {
        if func.linkage == FnLinkage::Local && func.is_tail && !tail_referenced.contains(&fi) {
            let executes_tail_call = func.blocks.iter().any(|b| {
                matches!(
                    b.term,
                    Term::TailCall { .. } | Term::TailCallIndirect { .. }
                )
            });
            if !executes_tail_call {
                func.is_tail = false;
            }
        }
    }
}

fn can_inline_single_block_tail(callee: &Function, callee_idx: usize, max_insts: usize) -> bool {
    if callee.blocks.len() != 1
        || !callee.blocks[0].params.is_empty()
        || callee.blocks[0].insts.len() > max_insts
    {
        return false;
    }
    match &callee.blocks[0].term {
        Term::Ret(_) | Term::TailCallIndirect { .. } => {}
        Term::TailCall {
            callee: Callee::Func(cid),
            ..
        } if cid.0 as usize != callee_idx => {}
        _ => return false,
    }
    !callee.blocks[0].insts.iter().any(|i| {
        matches!(
            i,
            Inst::StackAlloc { .. }
                | Inst::SoaAlloc { .. }
                | Inst::SoaFree { .. }
                | Inst::StreamSlice { .. }
                | Inst::StreamSoa { .. }
                | Inst::StreamRange { .. }
                | Inst::StreamMap { .. }
                | Inst::StreamFilter { .. }
                | Inst::StreamReduce { .. }
                | Inst::StreamCountEq { .. }
                | Inst::StreamFindEq { .. }
        )
    })
}

pub(crate) fn can_inline_single_block(callee: &Function, max_insts: usize) -> bool {
    if callee.attrs.inline == InlineHint::NoInline
        || callee.attrs.cold
        || callee.blocks.len() != 1
        || !callee.blocks[0].params.is_empty()
        || callee.blocks[0].insts.len() > max_insts
        || has_inlining_blocking_param_attr(callee)
    {
        return false;
    }
    if !matches!(callee.blocks[0].term, Term::Ret(_)) {
        return false;
    }
    !callee.blocks[0].insts.iter().any(|i| {
        matches!(
            i,
            Inst::StackAlloc { .. }
                | Inst::SoaAlloc { .. }
                | Inst::SoaFree { .. }
                | Inst::StreamSlice { .. }
                | Inst::StreamSoa { .. }
                | Inst::StreamRange { .. }
                | Inst::StreamMap { .. }
                | Inst::StreamFilter { .. }
                | Inst::StreamReduce { .. }
                | Inst::StreamCountEq { .. }
                | Inst::StreamFindEq { .. }
        )
    })
}

pub(crate) fn inline_single_block_into(
    caller: &mut Function,
    callee: &Function,
    args: &[ValueId],
    call_loc: Option<&SourceLoc>,
    out_insts: &mut Vec<Inst>,
    out_locs: &mut Vec<Option<SourceLoc>>,
) -> Vec<ValueId> {
    let mut map: HashMap<ValueId, ValueId> = HashMap::new();
    for (&p, &a) in callee.params.iter().zip(args.iter()) {
        map.insert(p, a);
    }

    for (idx, inst) in callee.blocks[0].insts.iter().enumerate() {
        let mut cloned = inst.clone();
        cloned.visit_uses_mut(|v| *v = map[v]);
        cloned.visit_defs_mut(|d| {
            let old = *d;
            let ty = callee.value_type(old).unwrap();
            let new_id = caller.alloc_value(ty, None);
            map.insert(old, new_id);
            *d = new_id;
        });
        out_insts.push(cloned);
        let loc = callee.blocks[0]
            .inst_loc(idx)
            .cloned()
            .or_else(|| call_loc.cloned());
        out_locs.push(loc);
    }

    match &callee.blocks[0].term {
        Term::Ret(vals) => vals.iter().map(|v| map[v]).collect(),
        _ => unreachable!(),
    }
}

fn resolve_subst(v: ValueId, subst: &[Option<ValueId>]) -> ValueId {
    let mut cur = v;
    while let Some(&Some(next)) = subst.get(cur.0 as usize) {
        if next == cur {
            break;
        }
        cur = next;
    }
    cur
}

fn remap_inst_operands(inst: &mut Inst, subst: &[Option<ValueId>]) {
    inst.visit_uses_mut(|v| *v = resolve_subst(*v, subst));
}

fn remap_term_operands(term: &mut Term, subst: &[Option<ValueId>]) {
    term.visit_uses_mut(|v| *v = resolve_subst(*v, subst));
}

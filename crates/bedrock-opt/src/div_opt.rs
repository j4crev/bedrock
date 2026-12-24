//! Loop-invariant 32-bit integer division/remainder strength reduction.
//!
//! For natural loops containing `sdiv`/`srem`/`udiv`/`urem` on `i32`/`u32` where:
//! - the divisor `d` is loop-invariant (strictly dominates the loop header) and not a compile-time
//!   constant (constant divisors are already lowered by LLVM), and
//! - the dividend `x` is provably in `[0, 2^31 - 1]` (e.g., a non-negative `i32` loop induction
//!   variable, a `zext` from `u8`/`u16`/`bool`, or a bit-masked/right-shifted value),
//!
//! this pass versions the loop with a preheader guard `2 <= d <= 2^31 - 1` (and optional trip-count
//! guard for dynamic loops) and replaces the division/remainder in the fast loop with a 32×32→64
//! Granlund–Montgomery reciprocal multiply-shift:
//!
//! ```text
//!   s     = 32 - clz32(d - 1)          // ceil(log2(d)), 1 <= s <= 31
//!   shift = 31 + s = 63 - clz32(d - 1) // 32 <= shift <= 62
//!   m     = floor(2^shift / d) + 1     // strictly fits in u32: 1 <= m <= 2^32 - 1
//!   q     = (u64(x) * u64(m)) >> shift // 100% exact for all x in [0, 2^31 - 1], d in [2, 2^31 - 1]
//!   r     = x - q * d
//! ```
//!
//! Because `d >= 2` is checked before computing `m`, the preheader `udiv` can never divide by zero
//! even on zero-trip loops, and any `d <= 1` (including negative `i32` divisors) falls back to the
//! unmodified original loop. Replacing scalar `idiv`/`div` with `zext + mul + ushr` also unlocks
//! LLVM AVX2/AVX-512/NEON auto-vectorization of the loop body.

use std::collections::{HashMap, HashSet};

use bedrock_ir::{
    Block, BlockId, BranchTarget, CfgInfo, Function, IcmpOp, Inst, IntBinOp, IntFlags, Module,
    Term, Type, ValueId,
};

const MAX_LOOP_BLOCKS: usize = 8;
const MAX_LOOP_INSTS: usize = 64;
const MAX_DIVISORS_PER_LOOP: usize = 4;
const MAX_TRANSFORMS_PER_FUNC: usize = 8;
const MIN_PROFITABLE_TRIPS: i128 = 4;
const PARAM_DEF_BLOCK: usize = usize::MAX;

/// Runs loop-invariant 32-bit division/remainder strength reduction across all functions in `module`.
pub fn strength_reduce_div_module(module: &mut Module) {
    for func in &mut module.functions {
        strength_reduce_div_func(func);
    }
}

#[derive(Clone, Copy, Debug)]
struct DivCandidate {
    block: usize,
    inst_idx: usize,
    op: IntBinOp,
    ty: Type,
    lhs: ValueId,
    rhs: ValueId,
    dst: ValueId,
}

#[derive(Clone, Debug)]
struct LoopPlan {
    header: usize,
    loop_blocks: Vec<usize>,
    in_loop: Vec<bool>,
    candidates: Vec<DivCandidate>,
    divisors: Vec<(ValueId, Type)>,
    live_outs: Vec<ValueId>,
    exit_block: Option<usize>,
    /// Optional dynamic trip-count guard: `(limit_val, ty)` -> require `limit >= MIN_PROFITABLE_TRIPS`.
    dyn_limit_guard: Option<(ValueId, Type)>,
}

pub fn strength_reduce_div_func(func: &mut Function) {
    if func.blocks.len() < 2 {
        return;
    }

    let mut skip_headers: HashSet<usize> = HashSet::new();
    for _ in 0..MAX_TRANSFORMS_PER_FUNC {
        let Some(plan) = find_next_loop_plan(func, &skip_headers) else {
            break;
        };
        let orig_header = plan.header;
        let fast_blocks = apply_loop_plan(func, &plan);
        skip_headers.insert(orig_header);
        for fb in fast_blocks {
            skip_headers.insert(fb);
        }
    }
}

struct NaturalLoop {
    header: usize,
    loop_blocks: Vec<usize>,
    in_loop: Vec<bool>,
    backedge_preds: Vec<usize>,
    outside_preds: Vec<usize>,
}

fn find_next_loop_plan(func: &Function, skip_headers: &HashSet<usize>) -> Option<LoopPlan> {
    let n = func.blocks.len();
    let cfg = CfgInfo::compute(func);

    // Precompute defining block, defining instruction, and constant value per ValueId.
    let nvals = func.value_types.len();
    let mut def_block: Vec<Option<usize>> = vec![None; nvals];
    let mut def_inst: Vec<Option<(usize, usize)>> = vec![None; nvals];
    let mut iconsts: Vec<Option<i128>> = vec![None; nvals];

    for &p in &func.params {
        if (p.0 as usize) < nvals {
            def_block[p.0 as usize] = Some(PARAM_DEF_BLOCK);
        }
    }
    for (bi, blk) in func.blocks.iter().enumerate() {
        for &p in &blk.params {
            if (p.0 as usize) < nvals {
                def_block[p.0 as usize] = Some(bi);
            }
        }
        for (ii, inst) in blk.insts.iter().enumerate() {
            for &d in inst.results() {
                let di = d.0 as usize;
                if di < nvals {
                    def_block[di] = Some(bi);
                    def_inst[di] = Some((bi, ii));
                }
            }
            if let Inst::IConst { dst, value, .. } = *inst {
                let di = dst.0 as usize;
                if di < nvals {
                    iconsts[di] = Some(value);
                }
            }
        }
    }

    // Discover single-entry natural loops and sort innermost-first (smallest block count first).
    let mut natural_loops: Vec<NaturalLoop> = Vec::new();
    for h in 1..n {
        if skip_headers.contains(&h) || !cfg.reachable[h] {
            continue;
        }
        let mut backedge_preds = Vec::new();
        let mut outside_preds = Vec::new();
        for &p in &cfg.preds[h] {
            if !cfg.reachable[p] {
                continue;
            }
            if cfg.dominates(h, p) {
                backedge_preds.push(p);
            } else {
                outside_preds.push(p);
            }
        }
        if backedge_preds.is_empty() || outside_preds.is_empty() {
            continue;
        }

        let mut in_loop = vec![false; n];
        in_loop[h] = true;
        let mut work = Vec::new();
        for &bp in &backedge_preds {
            if !in_loop[bp] {
                in_loop[bp] = true;
                work.push(bp);
            }
        }
        while let Some(b) = work.pop() {
            for &p in &cfg.preds[b] {
                if cfg.reachable[p] && !in_loop[p] {
                    in_loop[p] = true;
                    work.push(p);
                }
            }
        }

        let mut loop_blocks = Vec::new();
        loop_blocks.push(h);
        for (b, &inside) in in_loop.iter().enumerate() {
            if inside && b != h {
                loop_blocks.push(b);
            }
        }

        if loop_blocks.len() > MAX_LOOP_BLOCKS {
            continue;
        }

        // Require single-entry loop (no non-loop predecessor into any non-header block).
        let single_entry = loop_blocks.iter().skip(1).all(|&b| {
            cfg.preds[b]
                .iter()
                .all(|&p| !cfg.reachable[p] || in_loop[p])
        });
        if !single_entry {
            continue;
        }

        // Check total instruction count and reject forbidden instructions.
        let mut total_insts = 0usize;
        let mut forbidden = false;
        for &b in &loop_blocks {
            let blk = &func.blocks[b];
            total_insts += blk.insts.len();
            if matches!(blk.term, Term::Unterminated) {
                forbidden = true;
                break;
            }
            for inst in &blk.insts {
                if is_forbidden_in_cloned_loop(inst) {
                    forbidden = true;
                    break;
                }
            }
            if forbidden {
                break;
            }
        }
        if forbidden || total_insts > MAX_LOOP_INSTS {
            continue;
        }

        natural_loops.push(NaturalLoop {
            header: h,
            loop_blocks,
            in_loop,
            backedge_preds,
            outside_preds,
        });
    }

    natural_loops.sort_by_key(|nl| nl.loop_blocks.len());

    for nl in natural_loops {
        let NaturalLoop {
            header: h,
            loop_blocks,
            in_loop,
            backedge_preds,
            outside_preds,
        } = nl;
        let mut candidates = Vec::new();
        let mut divisors: Vec<(ValueId, Type)> = Vec::new();

        for &b in &loop_blocks {
            for (ii, inst) in func.blocks[b].insts.iter().enumerate() {
                let Inst::IntBin {
                    dst, op, lhs, rhs, ..
                } = *inst
                else {
                    continue;
                };
                if !matches!(
                    op,
                    IntBinOp::Sdiv | IntBinOp::Srem | IntBinOp::Udiv | IntBinOp::Urem
                ) {
                    continue;
                }
                let Some(ty) = func.value_type(dst) else {
                    continue;
                };
                if !matches!(ty, Type::I32 | Type::U32) {
                    continue;
                }
                // Constant divisors are already strength-reduced by LLVM.
                if iconsts.get(rhs.0 as usize).copied().flatten().is_some() {
                    continue;
                }
                // Divisor must be strictly loop-invariant (defined outside and dominating header).
                if !strictly_dominates_header(rhs, h, &in_loop, &def_block, &cfg) {
                    continue;
                }
                // Dividend must be provably in [0, 2^31 - 1].
                if !is_nonneg_u31(
                    func,
                    lhs,
                    h,
                    &in_loop,
                    &backedge_preds,
                    &outside_preds,
                    &def_inst,
                    &iconsts,
                    0,
                ) {
                    continue;
                }
                if !divisors.iter().any(|&(d, _)| d == rhs) {
                    if divisors.len() >= MAX_DIVISORS_PER_LOOP {
                        continue;
                    }
                    divisors.push((rhs, ty));
                }
                candidates.push(DivCandidate {
                    block: b,
                    inst_idx: ii,
                    op,
                    ty,
                    lhs,
                    rhs,
                    dst,
                });
            }
        }

        if candidates.is_empty() {
            continue;
        }

        // Check trip-count profitability if the header has a simple `iv < limit` branch.
        let mut dyn_limit_guard: Option<(ValueId, Type)> = None;
        if let Some(trip_info) = analyze_header_trip_count(
            func,
            h,
            &in_loop,
            &outside_preds,
            &def_block,
            &def_inst,
            &iconsts,
            &cfg,
        ) {
            match trip_info {
                TripInfo::KnownShort => continue,
                TripInfo::KnownProfitable => {}
                TripInfo::DynamicZeroInit { limit, ty } => {
                    dyn_limit_guard = Some((limit, ty));
                }
            }
        }

        // Live-out analysis: find all values defined inside `loop_blocks` used outside `loop_blocks`.
        let mut defined_in_loop = vec![false; nvals];
        for &b in &loop_blocks {
            for &p in &func.blocks[b].params {
                if (p.0 as usize) < nvals {
                    defined_in_loop[p.0 as usize] = true;
                }
            }
            for inst in &func.blocks[b].insts {
                for &d in inst.results() {
                    if (d.0 as usize) < nvals {
                        defined_in_loop[d.0 as usize] = true;
                    }
                }
            }
        }

        let mut live_outs: Vec<ValueId> = Vec::new();
        let mut live_out_seen = vec![false; nvals];
        for (bi, blk) in func.blocks.iter().enumerate() {
            if in_loop[bi] {
                continue;
            }
            let mut record = |v: ValueId| {
                let vi = v.0 as usize;
                if vi < nvals && defined_in_loop[vi] && !live_out_seen[vi] {
                    live_out_seen[vi] = true;
                    live_outs.push(v);
                }
            };
            for inst in &blk.insts {
                inst.visit_uses(&mut record);
            }
            blk.term.visit_uses(&mut record);
        }

        // Collect all distinct exit blocks targeted from inside the loop.
        let mut exits: Vec<usize> = Vec::new();
        for &b in &loop_blocks {
            func.blocks[b].term.visit_successors(|succ| {
                let si = succ.0 as usize;
                if si < n && !in_loop[si] && !exits.contains(&si) {
                    exits.push(si);
                }
            });
        }

        let exit_block = if live_outs.is_empty() {
            None
        } else {
            if exits.len() != 1 {
                continue;
            }
            let eb = exits[0];
            // Every predecessor of `eb` (even unreachable syntactic preds) must come from `loop_blocks`
            // so adding block params to `eb` preserves argument counts on every incoming edge.
            if !cfg.preds[eb].iter().all(|&p| in_loop[p]) {
                continue;
            }
            Some(eb)
        };

        return Some(LoopPlan {
            header: h,
            loop_blocks,
            in_loop,
            candidates,
            divisors,
            live_outs,
            exit_block,
            dyn_limit_guard,
        });
    }

    None
}

fn is_forbidden_in_cloned_loop(inst: &Inst) -> bool {
    matches!(
        inst,
        Inst::StackAlloc { .. }
            | Inst::RegionEnter { .. }
            | Inst::RegionExit { .. }
            | Inst::RegionAlloc { .. }
            | Inst::InlineAsm { .. }
            | Inst::SoaAlloc { .. }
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
    )
}

fn strictly_dominates_header(
    v: ValueId,
    header: usize,
    in_loop: &[bool],
    def_block: &[Option<usize>],
    cfg: &CfgInfo,
) -> bool {
    match def_block.get(v.0 as usize).copied().flatten() {
        Some(PARAM_DEF_BLOCK) => true,
        Some(db) => !in_loop[db] && cfg.dominates(db, header),
        None => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn is_nonneg_u31(
    func: &Function,
    v: ValueId,
    header: usize,
    in_loop: &[bool],
    backedge_preds: &[usize],
    outside_preds: &[usize],
    def_inst: &[Option<(usize, usize)>],
    iconsts: &[Option<i128>],
    depth: u8,
) -> bool {
    if depth > 3 {
        return false;
    }
    let vi = v.0 as usize;
    if let Some(c) = iconsts.get(vi).copied().flatten() {
        return (0..=0x7fff_ffff).contains(&c);
    }

    if let Some((bi, ii)) = def_inst.get(vi).copied().flatten() {
        match &func.blocks[bi].insts[ii] {
            Inst::Zext { val, .. } => {
                return matches!(
                    func.value_type(*val),
                    Some(Type::Bool | Type::U8 | Type::U16)
                );
            }
            Inst::IntBin {
                op: IntBinOp::And,
                lhs,
                rhs,
                ..
            } => {
                let lc = iconsts.get(lhs.0 as usize).copied().flatten();
                let rc = iconsts.get(rhs.0 as usize).copied().flatten();
                if lc.is_some_and(|c| ((c as u64) & 0x8000_0000) == 0)
                    || rc.is_some_and(|c| ((c as u64) & 0x8000_0000) == 0)
                {
                    return true;
                }
            }
            Inst::IntBin {
                op: IntBinOp::Ushr,
                rhs,
                ..
            } => {
                if let Some(s) = iconsts.get(rhs.0 as usize).copied().flatten() {
                    if (1..=31).contains(&s) {
                        return true;
                    }
                }
            }
            Inst::IntBin {
                op: IntBinOp::Add,
                flags,
                lhs,
                rhs,
                ..
            } => {
                if func.value_type(v) == Some(Type::I32)
                    && flags.nsw
                    && is_nonneg_u31(
                        func,
                        *lhs,
                        header,
                        in_loop,
                        backedge_preds,
                        outside_preds,
                        def_inst,
                        iconsts,
                        depth + 1,
                    )
                    && is_nonneg_u31(
                        func,
                        *rhs,
                        header,
                        in_loop,
                        backedge_preds,
                        outside_preds,
                        def_inst,
                        iconsts,
                        depth + 1,
                    )
                {
                    return true;
                }
            }
            Inst::IntBin {
                op: IntBinOp::Srem | IntBinOp::Urem,
                lhs,
                ..
            } => {
                return is_nonneg_u31(
                    func,
                    *lhs,
                    header,
                    in_loop,
                    backedge_preds,
                    outside_preds,
                    def_inst,
                    iconsts,
                    depth + 1,
                );
            }
            _ => {}
        }
    }

    // Check if `v` is a non-negative ascending loop induction variable on `header`.
    let Some(param_idx) = func.blocks[header].params.iter().position(|&p| p == v) else {
        return false;
    };
    let Some(ty) = func.value_type(v) else {
        return false;
    };
    if !matches!(ty, Type::I32 | Type::U32) {
        return false;
    }

    // 1. Every outside incoming edge must supply a non-negative value in [0, 2^31 - 1].
    let mut saw_outside = false;
    for &p in outside_preds {
        let mut ok = true;
        visit_targets_to(&func.blocks[p].term, BlockId(header as u32), |t| {
            saw_outside = true;
            match t.args.get(param_idx).copied() {
                Some(arg) if arg != v => {
                    if !is_nonneg_u31(
                        func,
                        arg,
                        header,
                        in_loop,
                        backedge_preds,
                        outside_preds,
                        def_inst,
                        iconsts,
                        depth + 1,
                    ) {
                        ok = false;
                    }
                }
                _ => ok = false,
            }
        });
        if !ok {
            return false;
        }
    }
    if !saw_outside {
        return false;
    }

    // 2. Every backedge must either keep `v` unchanged or add a positive constant step without
    //    wrapping past 2^31 - 1.
    let mut saw_step = false;
    for &p in backedge_preds {
        let mut ok = true;
        visit_targets_to(&func.blocks[p].term, BlockId(header as u32), |t| {
            let Some(arg) = t.args.get(param_idx).copied() else {
                ok = false;
                return;
            };
            if arg == v {
                return;
            }
            let Some((bi, ii)) = def_inst.get(arg.0 as usize).copied().flatten() else {
                ok = false;
                return;
            };
            let Inst::IntBin {
                op: IntBinOp::Add,
                flags,
                lhs,
                rhs,
                ..
            } = func.blocks[bi].insts[ii]
            else {
                ok = false;
                return;
            };
            let step_val = if lhs == v {
                rhs
            } else if rhs == v {
                lhs
            } else {
                ok = false;
                return;
            };
            let Some(step) = iconsts.get(step_val.0 as usize).copied().flatten() else {
                ok = false;
                return;
            };
            if !(1..=0x3fff_ffff).contains(&step) {
                ok = false;
                return;
            }
            let safe_no_wrap = match ty {
                Type::I32 => {
                    flags.nsw
                        || (step == 1 && header_has_slt_guard(func, header, v, in_loop, def_inst))
                }
                Type::U32 => header_has_ult_u31_guard(
                    func, header, v, step, flags.nuw, in_loop, def_inst, iconsts,
                ),
                _ => false,
            };
            if !safe_no_wrap {
                ok = false;
                return;
            }
            saw_step = true;
        });
        if !ok {
            return false;
        }
    }

    saw_step
}

fn header_has_slt_guard(
    func: &Function,
    header: usize,
    iv: ValueId,
    in_loop: &[bool],
    def_inst: &[Option<(usize, usize)>],
) -> bool {
    let Term::BrIf {
        cond,
        then_target,
        else_target,
    } = &func.blocks[header].term
    else {
        return false;
    };
    let t_in =
        (then_target.block.0 as usize) < in_loop.len() && in_loop[then_target.block.0 as usize];
    let e_in =
        (else_target.block.0 as usize) < in_loop.len() && in_loop[else_target.block.0 as usize];
    if !t_in || e_in {
        return false;
    }
    let Some((bi, ii)) = def_inst.get(cond.0 as usize).copied().flatten() else {
        return false;
    };
    matches!(
        func.blocks[bi].insts[ii],
        Inst::Icmp {
            op: IcmpOp::Slt,
            lhs,
            ..
        } if lhs == iv
    )
}

#[allow(clippy::too_many_arguments)]
fn header_has_ult_u31_guard(
    func: &Function,
    header: usize,
    iv: ValueId,
    step: i128,
    nuw: bool,
    in_loop: &[bool],
    def_inst: &[Option<(usize, usize)>],
    iconsts: &[Option<i128>],
) -> bool {
    let Term::BrIf {
        cond,
        then_target,
        else_target,
    } = &func.blocks[header].term
    else {
        return false;
    };
    let t_in =
        (then_target.block.0 as usize) < in_loop.len() && in_loop[then_target.block.0 as usize];
    let e_in =
        (else_target.block.0 as usize) < in_loop.len() && in_loop[else_target.block.0 as usize];
    if !t_in || e_in {
        return false;
    }
    let Some((bi, ii)) = def_inst.get(cond.0 as usize).copied().flatten() else {
        return false;
    };
    let Inst::Icmp {
        op: IcmpOp::Ult,
        lhs,
        rhs,
        ..
    } = func.blocks[bi].insts[ii]
    else {
        return false;
    };
    if lhs != iv {
        return false;
    }
    let Some(bound) = iconsts.get(rhs.0 as usize).copied().flatten() else {
        return false;
    };
    if !(0..=0x7fff_ffff).contains(&bound) {
        return false;
    }
    step == 1 || (nuw && bound <= 0x7fff_ffff - step)
}

enum TripInfo {
    KnownShort,
    KnownProfitable,
    DynamicZeroInit { limit: ValueId, ty: Type },
}

#[allow(clippy::too_many_arguments)]
fn analyze_header_trip_count(
    func: &Function,
    header: usize,
    in_loop: &[bool],
    outside_preds: &[usize],
    def_block: &[Option<usize>],
    def_inst: &[Option<(usize, usize)>],
    iconsts: &[Option<i128>],
    cfg: &CfgInfo,
) -> Option<TripInfo> {
    let Term::BrIf {
        cond,
        then_target,
        else_target,
    } = &func.blocks[header].term
    else {
        return None;
    };
    let t_in =
        (then_target.block.0 as usize) < in_loop.len() && in_loop[then_target.block.0 as usize];
    let e_in =
        (else_target.block.0 as usize) < in_loop.len() && in_loop[else_target.block.0 as usize];
    if !t_in || e_in {
        return None;
    }
    let (bi, ii) = def_inst.get(cond.0 as usize).copied().flatten()?;
    let Inst::Icmp { op, lhs, rhs, .. } = func.blocks[bi].insts[ii] else {
        return None;
    };
    if !matches!(op, IcmpOp::Slt | IcmpOp::Ult) {
        return None;
    }
    let param_idx = func.blocks[header].params.iter().position(|&p| p == lhs)?;
    let ty = func.value_type(lhs)?;
    if !matches!(ty, Type::I32 | Type::U32) {
        return None;
    }

    // Check whether every outside incoming edge passes the same non-negative constant initial value.
    let mut common_init: Option<i128> = None;
    for &p in outside_preds {
        let mut ok = true;
        visit_targets_to(&func.blocks[p].term, BlockId(header as u32), |t| {
            let Some(arg) = t.args.get(param_idx).copied() else {
                ok = false;
                return;
            };
            let Some(c) = iconsts.get(arg.0 as usize).copied().flatten() else {
                ok = false;
                return;
            };
            if c < 0 {
                ok = false;
                return;
            }
            match common_init {
                None => common_init = Some(c),
                Some(prev) if prev == c => {}
                _ => ok = false,
            }
        });
        if !ok {
            return None;
        }
    }
    let init = common_init?;

    if let Some(lim) = iconsts.get(rhs.0 as usize).copied().flatten() {
        if lim - init < MIN_PROFITABLE_TRIPS {
            return Some(TripInfo::KnownShort);
        }
        return Some(TripInfo::KnownProfitable);
    }

    if init == 0 && strictly_dominates_header(rhs, header, in_loop, def_block, cfg) {
        return Some(TripInfo::DynamicZeroInit { limit: rhs, ty });
    }
    None
}

fn visit_targets_to(term: &Term, target_blk: BlockId, mut f: impl FnMut(&BranchTarget)) {
    match term {
        Term::Br(t) => {
            if t.block == target_blk {
                f(t);
            }
        }
        Term::BrIf {
            then_target,
            else_target,
            ..
        } => {
            if then_target.block == target_blk {
                f(then_target);
            }
            if else_target.block == target_blk {
                f(else_target);
            }
        }
        Term::Switch { default, cases, .. } => {
            if default.block == target_blk {
                f(default);
            }
            for (_, t) in cases {
                if t.block == target_blk {
                    f(t);
                }
            }
        }
        _ => {}
    }
}

fn visit_targets_mut(term: &mut Term, mut f: impl FnMut(&mut BranchTarget)) {
    match term {
        Term::Br(t) => f(t),
        Term::BrIf {
            then_target,
            else_target,
            ..
        } => {
            f(then_target);
            f(else_target);
        }
        Term::Switch { default, cases, .. } => {
            f(default);
            for (_, t) in cases {
                f(t);
            }
        }
        _ => {}
    }
}

fn fresh_block_name(existing: &mut HashSet<String>, base: &str) -> String {
    if existing.insert(base.to_string()) {
        return base.to_string();
    }
    let mut i = 1u32;
    loop {
        let candidate = format!("{base}_{i}");
        if existing.insert(candidate.clone()) {
            return candidate;
        }
        i += 1;
    }
}

fn apply_loop_plan(func: &mut Function, plan: &LoopPlan) -> Vec<usize> {
    let orig_num_blocks = func.blocks.len();
    let orig_num_vals = func.value_types.len();
    let header_id = BlockId(plan.header as u32);
    let header_name = func.blocks[plan.header].name.clone();

    let mut existing_names: HashSet<String> = func.blocks.iter().map(|b| b.name.clone()).collect();

    // 1. Allocate `guard_blk` (receives outside entry edges) and `prep_blk` (computes reciprocals).
    let guard_name = fresh_block_name(&mut existing_names, &format!("{header_name}_div_guard"));
    let prep_name = fresh_block_name(&mut existing_names, &format!("{header_name}_div_prep"));

    let header_param_tys: Vec<Type> = func.blocks[plan.header]
        .params
        .iter()
        .map(|&p| func.value_type(p).unwrap())
        .collect();
    let guard_params: Vec<ValueId> = header_param_tys
        .iter()
        .map(|&ty| func.alloc_value(ty, None))
        .collect();

    let guard_blk_idx = func.blocks.len();
    let guard_blk_id = BlockId(guard_blk_idx as u32);
    func.blocks.push(Block::new(guard_name));

    let prep_blk_idx = func.blocks.len();
    let prep_blk_id = BlockId(prep_blk_idx as u32);
    func.blocks.push(Block::new(prep_name));

    // 2. Reserve cloned fast-loop blocks and build `block_map` + `val_map`.
    let mut block_map: HashMap<usize, BlockId> = HashMap::with_capacity(plan.loop_blocks.len());
    let mut fast_block_indices: Vec<usize> = Vec::with_capacity(plan.loop_blocks.len());
    let mut val_map: Vec<Option<ValueId>> = vec![None; orig_num_vals];

    for &orig_bi in &plan.loop_blocks {
        let orig_name = func.blocks[orig_bi].name.clone();
        let fast_name = fresh_block_name(&mut existing_names, &format!("{orig_name}_div_fast"));
        let fast_bi = func.blocks.len();
        let fast_id = BlockId(fast_bi as u32);
        block_map.insert(orig_bi, fast_id);
        fast_block_indices.push(fast_bi);

        let orig_params: Vec<ValueId> = func.blocks[orig_bi].params.clone();
        let mut fast_params = Vec::with_capacity(orig_params.len());
        for p in orig_params {
            let ty = func.value_type(p).unwrap();
            let np = func.alloc_value(ty, None);
            val_map[p.0 as usize] = Some(np);
            fast_params.push(np);
        }

        // Pre-allocate fresh destination ValueIds for every instruction in `orig_bi`.
        let orig_insts_len = func.blocks[orig_bi].insts.len();
        for ii in 0..orig_insts_len {
            let defs: Vec<ValueId> = func.blocks[orig_bi].insts[ii].results().to_vec();
            for d in defs {
                let ty = func.value_type(d).unwrap();
                let nd = func.alloc_value(ty, None);
                val_map[d.0 as usize] = Some(nd);
            }
        }

        let mut fast_blk = Block::new(fast_name);
        fast_blk.params = fast_params;
        func.blocks.push(fast_blk);
    }

    let fast_header_id = block_map[&plan.header];

    // 3. Emit `guard_blk`: verify `2 <= d <= 2^31 - 1` for every divisor (+ optional trip guard).
    let mut guard_insts = Vec::new();
    let mut fast_ok: Option<ValueId> = None;
    for &(d, ty) in &plan.divisors {
        let cond = match ty {
            Type::I32 => {
                let c2 = func.alloc_value(Type::I32, None);
                guard_insts.push(Inst::IConst {
                    dst: c2,
                    ty: Type::I32,
                    value: 2,
                });
                let cmp = func.alloc_value(Type::Bool, None);
                guard_insts.push(Inst::Icmp {
                    dst: cmp,
                    op: IcmpOp::Sge,
                    lhs: d,
                    rhs: c2,
                });
                cmp
            }
            Type::U32 => {
                // `(d - 2) <_u (2^31 - 2)` iff `2 <= d <= 2^31 - 1`.
                let c2 = func.alloc_value(Type::U32, None);
                guard_insts.push(Inst::IConst {
                    dst: c2,
                    ty: Type::U32,
                    value: 2,
                });
                let dm2 = func.alloc_value(Type::U32, None);
                guard_insts.push(Inst::IntBin {
                    dst: dm2,
                    op: IntBinOp::Sub,
                    flags: IntFlags::default(),
                    lhs: d,
                    rhs: c2,
                });
                let lim = func.alloc_value(Type::U32, None);
                guard_insts.push(Inst::IConst {
                    dst: lim,
                    ty: Type::U32,
                    value: 0x7fff_fffe,
                });
                let cmp = func.alloc_value(Type::Bool, None);
                guard_insts.push(Inst::Icmp {
                    dst: cmp,
                    op: IcmpOp::Ult,
                    lhs: dm2,
                    rhs: lim,
                });
                cmp
            }
            _ => unreachable!(),
        };
        fast_ok = Some(match fast_ok {
            None => cond,
            Some(prev) => {
                let combined = func.alloc_value(Type::Bool, None);
                guard_insts.push(Inst::IntBin {
                    dst: combined,
                    op: IntBinOp::And,
                    flags: IntFlags::default(),
                    lhs: prev,
                    rhs: cond,
                });
                combined
            }
        });
    }

    if let Some((limit, ty)) = plan.dyn_limit_guard {
        let cmin = func.alloc_value(ty, None);
        guard_insts.push(Inst::IConst {
            dst: cmin,
            ty,
            value: MIN_PROFITABLE_TRIPS,
        });
        let trip_ok = func.alloc_value(Type::Bool, None);
        let op = if ty == Type::I32 {
            IcmpOp::Sge
        } else {
            IcmpOp::Uge
        };
        guard_insts.push(Inst::Icmp {
            dst: trip_ok,
            op,
            lhs: limit,
            rhs: cmin,
        });
        let prev = fast_ok.unwrap();
        let combined = func.alloc_value(Type::Bool, None);
        guard_insts.push(Inst::IntBin {
            dst: combined,
            op: IntBinOp::And,
            flags: IntFlags::default(),
            lhs: prev,
            rhs: trip_ok,
        });
        fast_ok = Some(combined);
    }

    func.blocks[guard_blk_idx].params = guard_params.clone();
    func.blocks[guard_blk_idx].insts = guard_insts;
    func.blocks[guard_blk_idx].term = Term::BrIf {
        cond: fast_ok.unwrap(),
        then_target: BranchTarget::new(prep_blk_id),
        else_target: BranchTarget::with_args(header_id, guard_params.clone()),
    };

    // 4. Emit `prep_blk`: compute `(m64, sh64)` once per distinct divisor.
    let mut prep_insts = Vec::new();
    let mut recip_map: HashMap<ValueId, (ValueId, ValueId)> =
        HashMap::with_capacity(plan.divisors.len());

    let one64 = func.alloc_value(Type::U64, None);
    prep_insts.push(Inst::IConst {
        dst: one64,
        ty: Type::U64,
        value: 1,
    });

    for &(d, ty) in &plan.divisors {
        let one_ty = func.alloc_value(ty, None);
        prep_insts.push(Inst::IConst {
            dst: one_ty,
            ty,
            value: 1,
        });
        let dm1 = func.alloc_value(ty, None);
        prep_insts.push(Inst::IntBin {
            dst: dm1,
            op: IntBinOp::Sub,
            flags: IntFlags::default(),
            lhs: d,
            rhs: one_ty,
        });
        let lz = func.alloc_value(ty, None);
        prep_insts.push(Inst::Clz { dst: lz, val: dm1 });
        let c63 = func.alloc_value(ty, None);
        prep_insts.push(Inst::IConst {
            dst: c63,
            ty,
            value: 63,
        });
        let sh_ty = func.alloc_value(ty, None);
        prep_insts.push(Inst::IntBin {
            dst: sh_ty,
            op: IntBinOp::Sub,
            flags: IntFlags::default(),
            lhs: c63,
            rhs: lz,
        });
        let sh64 = func.alloc_value(Type::U64, None);
        prep_insts.push(Inst::Zext {
            dst: sh64,
            ty: Type::U64,
            val: sh_ty,
        });
        let num64 = func.alloc_value(Type::U64, None);
        prep_insts.push(Inst::IntBin {
            dst: num64,
            op: IntBinOp::Shl,
            flags: IntFlags::default(),
            lhs: one64,
            rhs: sh64,
        });
        let d64 = func.alloc_value(Type::U64, None);
        prep_insts.push(Inst::Zext {
            dst: d64,
            ty: Type::U64,
            val: d,
        });
        let q64 = func.alloc_value(Type::U64, None);
        prep_insts.push(Inst::IntBin {
            dst: q64,
            op: IntBinOp::Udiv,
            flags: IntFlags::default(),
            lhs: num64,
            rhs: d64,
        });
        let m64_raw = func.alloc_value(Type::U64, None);
        prep_insts.push(Inst::IntBin {
            dst: m64_raw,
            op: IntBinOp::Add,
            flags: IntFlags::default(),
            lhs: q64,
            rhs: one64,
        });
        // Explicit `trunc u32 -> zext u64` exposes `m < 2^32` to LLVM `KnownBits` / vectorizers.
        let m32 = func.alloc_value(Type::U32, None);
        prep_insts.push(Inst::Trunc {
            dst: m32,
            ty: Type::U32,
            val: m64_raw,
        });
        let m64 = func.alloc_value(Type::U64, None);
        prep_insts.push(Inst::Zext {
            dst: m64,
            ty: Type::U64,
            val: m32,
        });
        recip_map.insert(d, (m64, sh64));
    }

    func.blocks[prep_blk_idx].insts = prep_insts;
    func.blocks[prep_blk_idx].term =
        Term::Br(BranchTarget::with_args(fast_header_id, guard_params));

    // 5. Index candidate divisions by `(block, inst_idx)` for fast lookup during cloning.
    let mut cand_map: HashMap<(usize, usize), DivCandidate> =
        HashMap::with_capacity(plan.candidates.len());
    for &c in &plan.candidates {
        cand_map.insert((c.block, c.inst_idx), c);
    }

    let remap_val = |v: ValueId, val_map: &[Option<ValueId>]| -> ValueId {
        val_map.get(v.0 as usize).copied().flatten().unwrap_or(v)
    };

    // 6. Populate cloned fast-loop blocks, replacing candidate divisions with multiply-shift.
    for (&orig_bi, &fast_bi) in plan.loop_blocks.iter().zip(fast_block_indices.iter()) {
        let orig_insts = func.blocks[orig_bi].insts.clone();
        let orig_locs = func.blocks[orig_bi].inst_locs.clone();
        let orig_term = func.blocks[orig_bi].term.clone();
        let orig_term_loc = func.blocks[orig_bi].term_loc.clone();
        let orig_loop_hint = func.blocks[orig_bi].loop_hint;
        let orig_branch_hint = func.blocks[orig_bi].branch_hint;
        let has_locs = !orig_locs.is_empty();

        let mut fast_insts = Vec::with_capacity(orig_insts.len() + 8);
        let mut fast_locs = if has_locs {
            Vec::with_capacity(orig_insts.len() + 8)
        } else {
            Vec::new()
        };

        for (ii, inst) in orig_insts.into_iter().enumerate() {
            let loc = if has_locs {
                orig_locs.get(ii).cloned().flatten()
            } else {
                None
            };
            if let Some(cand) = cand_map.get(&(orig_bi, ii)) {
                let x = remap_val(cand.lhs, &val_map);
                let d_val = cand.rhs;
                let dst_fast = remap_val(cand.dst, &val_map);
                let (m64, sh64) = recip_map[&d_val];

                let x64 = func.alloc_value(Type::U64, None);
                let prod = func.alloc_value(Type::U64, None);
                let q64 = func.alloc_value(Type::U64, None);

                let push_inst =
                    |inst: Inst,
                     fast_insts: &mut Vec<Inst>,
                     fast_locs: &mut Vec<Option<bedrock_ir::SourceLoc>>| {
                        fast_insts.push(inst);
                        if has_locs {
                            fast_locs.push(loc.clone());
                        }
                    };

                push_inst(
                    Inst::Zext {
                        dst: x64,
                        ty: Type::U64,
                        val: x,
                    },
                    &mut fast_insts,
                    &mut fast_locs,
                );
                push_inst(
                    Inst::IntBin {
                        dst: prod,
                        op: IntBinOp::Mul,
                        flags: IntFlags {
                            nuw: true,
                            nsw: false,
                        },
                        lhs: x64,
                        rhs: m64,
                    },
                    &mut fast_insts,
                    &mut fast_locs,
                );
                push_inst(
                    Inst::IntBin {
                        dst: q64,
                        op: IntBinOp::Ushr,
                        flags: IntFlags::default(),
                        lhs: prod,
                        rhs: sh64,
                    },
                    &mut fast_insts,
                    &mut fast_locs,
                );

                if matches!(cand.op, IntBinOp::Sdiv | IntBinOp::Udiv) {
                    push_inst(
                        Inst::Trunc {
                            dst: dst_fast,
                            ty: cand.ty,
                            val: q64,
                        },
                        &mut fast_insts,
                        &mut fast_locs,
                    );
                } else {
                    let q32 = func.alloc_value(cand.ty, None);
                    let qd = func.alloc_value(cand.ty, None);
                    push_inst(
                        Inst::Trunc {
                            dst: q32,
                            ty: cand.ty,
                            val: q64,
                        },
                        &mut fast_insts,
                        &mut fast_locs,
                    );
                    push_inst(
                        Inst::IntBin {
                            dst: qd,
                            op: IntBinOp::Mul,
                            flags: IntFlags::default(),
                            lhs: q32,
                            rhs: d_val,
                        },
                        &mut fast_insts,
                        &mut fast_locs,
                    );
                    push_inst(
                        Inst::IntBin {
                            dst: dst_fast,
                            op: IntBinOp::Sub,
                            flags: IntFlags::default(),
                            lhs: x,
                            rhs: qd,
                        },
                        &mut fast_insts,
                        &mut fast_locs,
                    );
                }
            } else {
                let mut cloned = inst;
                cloned.visit_uses_mut(|v| *v = remap_val(*v, &val_map));
                cloned.visit_defs_mut(|d| *d = remap_val(*d, &val_map));
                fast_insts.push(cloned);
                if has_locs {
                    fast_locs.push(loc);
                }
            }
        }

        let mut fast_term = orig_term;
        fast_term.visit_uses_mut(|v| *v = remap_val(*v, &val_map));
        visit_targets_mut(&mut fast_term, |t| {
            let ti = t.block.0 as usize;
            if let Some(&mapped_blk) = block_map.get(&ti) {
                t.block = mapped_blk;
            } else if plan.exit_block == Some(ti) {
                for &lv in &plan.live_outs {
                    t.args.push(remap_val(lv, &val_map));
                }
            }
        });

        func.blocks[fast_bi].insts = fast_insts;
        func.blocks[fast_bi].inst_locs = fast_locs;
        func.blocks[fast_bi].term = fast_term;
        func.blocks[fast_bi].term_loc = orig_term_loc;
        func.blocks[fast_bi].loop_hint = orig_loop_hint;
        func.blocks[fast_bi].branch_hint = orig_branch_hint;
    }

    // 7. Redirect outside predecessors of `header` to `guard_blk`.
    for bi in 0..orig_num_blocks {
        if plan.in_loop[bi] {
            continue;
        }
        visit_targets_mut(&mut func.blocks[bi].term, |t| {
            if t.block == header_id {
                t.block = guard_blk_id;
            }
        });
    }

    // 8. If any loop values are live outside the loop, merge them as block params on `exit_block`.
    if let Some(exit_bi) = plan.exit_block {
        let exit_id = BlockId(exit_bi as u32);
        let mut live_out_subst: Vec<Option<ValueId>> = vec![None; orig_num_vals];
        for &lv in &plan.live_outs {
            let ty = func.value_type(lv).unwrap();
            let merged = func.alloc_value(ty, None);
            func.blocks[exit_bi].params.push(merged);
            live_out_subst[lv.0 as usize] = Some(merged);
        }

        // Append original live-out values on every original loop exit edge.
        for &bi in &plan.loop_blocks {
            visit_targets_mut(&mut func.blocks[bi].term, |t| {
                if t.block == exit_id {
                    for &lv in &plan.live_outs {
                        t.args.push(lv);
                    }
                }
            });
        }

        // Rewrite outside uses of live-out values to the merged exit block params.
        for bi in 0..orig_num_blocks {
            if plan.in_loop[bi] {
                continue;
            }
            for inst in &mut func.blocks[bi].insts {
                inst.visit_uses_mut(|v| {
                    if let Some(m) = live_out_subst.get(v.0 as usize).copied().flatten() {
                        *v = m;
                    }
                });
            }
            func.blocks[bi].term.visit_uses_mut(|v| {
                if let Some(m) = live_out_subst.get(v.0 as usize).copied().flatten() {
                    *v = m;
                }
            });
        }
    }

    fast_block_indices
}

use std::collections::{HashMap, HashSet};

use crate::cfg::CfgInfo;
use crate::ir::{
    BlockId, BranchTarget, Callee, FuncId, Function, Inst, Module, Term, Type, ValueId,
};

use super::{LocatedVerifyError, VerifyError, VerifySite};

/// Compile-time lifetime & escape verifier for lexical `region_enter` / `region_alloc` / `region_exit` scopes.
///
/// Tracks per-allocation points-to sets (`alloc_prov`) alongside region provenance (`prov`) so:
/// - Storing a region pointer `%p1` into sibling allocation `%p2` in the same region only taints
///   loads (including type-punned integer/byte loads, atomic loads/rmws/cmpxchg, and streams) from
///   `%p2`, while clean scalar loads from `%p1` (even after reloading `%p1` from `%p2`) remain
///   untainted and returnable;
/// - Any load/atomic/stream read from an allocation that may contain stored region pointers
///   propagates region provenance directly into `prov` (zero unguarded `maybe_punned` leaks);
/// - Active region scopes follow strict LIFO lexical nesting (`Vec<ValueId>` stack).
pub(super) fn verify_scoped_regions(
    fid: FuncId,
    func: &Function,
    cfg: &CfgInfo,
    errors: &mut Vec<LocatedVerifyError>,
) {
    let nvals = func.value_types.len();
    // Region handle(s) (`region_enter` ValueId) that each value is derived from.
    let mut prov: Vec<HashSet<ValueId>> = vec![HashSet::new(); nvals];
    // Specific `region_alloc` allocation(s) that a pointer value may point into.
    // Empty `alloc_prov` with non-empty `prov` means "unknown allocation within those region(s)".
    let mut alloc_prov: Vec<HashSet<ValueId>> = vec![HashSet::new(); nvals];
    // Allocations (`region_alloc` dst) that have had a region-tainted value stored into them.
    let mut alloc_has_stored_ptrs: HashSet<ValueId> = HashSet::new();
    // For each allocation `a` in `alloc_has_stored_ptrs`, which specific allocations were stored
    // into `a`, and whether any stored pointer had unknown allocation identity.
    let mut stored_targets: HashMap<ValueId, HashSet<ValueId>> = HashMap::new();
    let mut alloc_stored_unknown: HashSet<ValueId> = HashSet::new();
    // Regions where a region-tainted value was stored through a pointer with unknown `alloc_prov`
    // (or into any allocation in that region, used when loading through an unknown-alloc pointer).
    let mut region_any_stored_ptrs: HashSet<ValueId> = HashSet::new();
    let mut region_unknown_store: HashSet<ValueId> = HashSet::new();

    // Helper: does loading from `addr` potentially read a stored region pointer?
    let addr_may_hold_region_ptrs = |addr: ValueId,
                                     prov: &[HashSet<ValueId>],
                                     alloc_prov: &[HashSet<ValueId>],
                                     alloc_has_stored_ptrs: &HashSet<ValueId>,
                                     region_any_stored_ptrs: &HashSet<ValueId>,
                                     region_unknown_store: &HashSet<ValueId>|
     -> Vec<ValueId> {
        let mut out = Vec::new();
        for &r in &prov[addr.0 as usize] {
            let unknown_addr_alloc = alloc_prov[addr.0 as usize].is_empty();
            let hit = region_unknown_store.contains(&r)
                || (unknown_addr_alloc && region_any_stored_ptrs.contains(&r))
                || alloc_prov[addr.0 as usize]
                    .iter()
                    .any(|a| alloc_has_stored_ptrs.contains(a));
            if hit {
                out.push(r);
            }
        }
        out
    };

    // 1. Fixed-point region & allocation provenance propagation across all instructions and block args.
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, block) in func.blocks.iter().enumerate() {
            if !cfg.reachable[bi] {
                continue;
            }
            for inst in &block.insts {
                match inst {
                    Inst::RegionAlloc { dst, region, .. } => {
                        if prov[dst.0 as usize].insert(*region) {
                            changed = true;
                        }
                        if alloc_prov[dst.0 as usize].insert(*dst) {
                            changed = true;
                        }
                    }
                    Inst::Store { addr, val, .. }
                    | Inst::AtomicStore { addr, val, .. }
                    | Inst::AtomicRmw { addr, val, .. } => {
                        if !prov[val.0 as usize].is_empty()
                            && prov[val.0 as usize].len() == 1
                            && prov[addr.0 as usize] == prov[val.0 as usize]
                        {
                            let r = *prov[val.0 as usize].iter().next().unwrap();
                            if region_any_stored_ptrs.insert(r) {
                                changed = true;
                            }
                            if alloc_prov[addr.0 as usize].is_empty() {
                                if region_unknown_store.insert(r) {
                                    changed = true;
                                }
                            } else {
                                let dst_allocs: Vec<ValueId> =
                                    alloc_prov[addr.0 as usize].iter().copied().collect();
                                let val_allocs: Vec<ValueId> =
                                    alloc_prov[val.0 as usize].iter().copied().collect();
                                for a in dst_allocs {
                                    if alloc_has_stored_ptrs.insert(a) {
                                        changed = true;
                                    }
                                    if val_allocs.is_empty() {
                                        if alloc_stored_unknown.insert(a) {
                                            changed = true;
                                        }
                                    } else {
                                        let entry = stored_targets.entry(a).or_default();
                                        for &va in &val_allocs {
                                            if entry.insert(va) {
                                                changed = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // `AtomicRmw` also loads the previous contents at `addr` into `dst`!
                        if let Inst::AtomicRmw { dst, .. } = inst {
                            let tainted = addr_may_hold_region_ptrs(
                                *addr,
                                &prov,
                                &alloc_prov,
                                &alloc_has_stored_ptrs,
                                &region_any_stored_ptrs,
                                &region_unknown_store,
                            );
                            for r in tainted {
                                if prov[dst.0 as usize].insert(r) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    Inst::AtomicCmpxchg {
                        dsts,
                        addr,
                        desired,
                        ..
                    } => {
                        if !prov[desired.0 as usize].is_empty()
                            && prov[desired.0 as usize].len() == 1
                            && prov[addr.0 as usize] == prov[desired.0 as usize]
                        {
                            let r = *prov[desired.0 as usize].iter().next().unwrap();
                            if region_any_stored_ptrs.insert(r) {
                                changed = true;
                            }
                            if alloc_prov[addr.0 as usize].is_empty() {
                                if region_unknown_store.insert(r) {
                                    changed = true;
                                }
                            } else {
                                let dst_allocs: Vec<ValueId> =
                                    alloc_prov[addr.0 as usize].iter().copied().collect();
                                let val_allocs: Vec<ValueId> =
                                    alloc_prov[desired.0 as usize].iter().copied().collect();
                                for a in dst_allocs {
                                    if alloc_has_stored_ptrs.insert(a) {
                                        changed = true;
                                    }
                                    if val_allocs.is_empty() {
                                        if alloc_stored_unknown.insert(a) {
                                            changed = true;
                                        }
                                    } else {
                                        let entry = stored_targets.entry(a).or_default();
                                        for &va in &val_allocs {
                                            if entry.insert(va) {
                                                changed = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // `AtomicCmpxchg` loads old value into `dsts[0]`!
                        let tainted = addr_may_hold_region_ptrs(
                            *addr,
                            &prov,
                            &alloc_prov,
                            &alloc_has_stored_ptrs,
                            &region_any_stored_ptrs,
                            &region_unknown_store,
                        );
                        for r in tainted {
                            if prov[dsts[0].0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                    }
                    Inst::Memcpy { dst, src, .. } | Inst::Memmove { dst, src, .. } => {
                        let tainted = addr_may_hold_region_ptrs(
                            *src,
                            &prov,
                            &alloc_prov,
                            &alloc_has_stored_ptrs,
                            &region_any_stored_ptrs,
                            &region_unknown_store,
                        );
                        if !tainted.is_empty()
                            && prov[src.0 as usize].len() == 1
                            && prov[dst.0 as usize] == prov[src.0 as usize]
                        {
                            let r = tainted[0];
                            if region_any_stored_ptrs.insert(r) {
                                changed = true;
                            }
                            if alloc_prov[dst.0 as usize].is_empty() {
                                if region_unknown_store.insert(r) {
                                    changed = true;
                                }
                            } else {
                                let dst_allocs: Vec<ValueId> =
                                    alloc_prov[dst.0 as usize].iter().copied().collect();
                                for a in dst_allocs {
                                    if alloc_has_stored_ptrs.insert(a) {
                                        changed = true;
                                    }
                                    if alloc_stored_unknown.insert(a) {
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    Inst::Load { dst, ty, addr, .. } | Inst::AtomicLoad { dst, ty, addr, .. } => {
                        let tainted = addr_may_hold_region_ptrs(
                            *addr,
                            &prov,
                            &alloc_prov,
                            &alloc_has_stored_ptrs,
                            &region_any_stored_ptrs,
                            &region_unknown_store,
                        );
                        for r in tainted {
                            if prov[dst.0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                        // For typed `ptr` loads from known allocations whose stored pointees are
                        // all known, propagate the exact pointee allocations so subsequent scalar
                        // loads from the pointed-to allocation stay precise (no false positives).
                        if *ty == Type::Ptr
                            && !alloc_prov[addr.0 as usize].is_empty()
                            && !prov[addr.0 as usize]
                                .iter()
                                .any(|r| region_unknown_store.contains(r))
                        {
                            let any_unknown = alloc_prov[addr.0 as usize]
                                .iter()
                                .any(|a| alloc_stored_unknown.contains(a));
                            if !any_unknown {
                                let mut targets = Vec::new();
                                for a in &alloc_prov[addr.0 as usize] {
                                    if let Some(ts) = stored_targets.get(a) {
                                        targets.extend(ts.iter().copied());
                                    }
                                }
                                for t in targets {
                                    if alloc_prov[dst.0 as usize].insert(t) {
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    Inst::PtrAdd {
                        dst, base, offset, ..
                    } => {
                        let mut merged: Vec<ValueId> =
                            prov[base.0 as usize].iter().copied().collect();
                        merged.extend(prov[offset.0 as usize].iter().copied());
                        for r in merged {
                            if prov[dst.0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                        if prov[offset.0 as usize].is_empty() {
                            let allocs: Vec<ValueId> =
                                alloc_prov[base.0 as usize].iter().copied().collect();
                            for a in allocs {
                                if alloc_prov[dst.0 as usize].insert(a) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    Inst::IntToPtr { dst, val } => {
                        let merged: Vec<ValueId> = prov[val.0 as usize].iter().copied().collect();
                        for r in merged {
                            if prov[dst.0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                    }
                    Inst::Select {
                        dst,
                        then_val,
                        else_val,
                        ..
                    } => {
                        let mut p_merged: Vec<ValueId> =
                            prov[then_val.0 as usize].iter().copied().collect();
                        p_merged.extend(prov[else_val.0 as usize].iter().copied());
                        for r in p_merged {
                            if prov[dst.0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                        if !alloc_prov[then_val.0 as usize].is_empty()
                            && !alloc_prov[else_val.0 as usize].is_empty()
                        {
                            let mut a_merged: Vec<ValueId> =
                                alloc_prov[then_val.0 as usize].iter().copied().collect();
                            a_merged.extend(alloc_prov[else_val.0 as usize].iter().copied());
                            for a in a_merged {
                                if alloc_prov[dst.0 as usize].insert(a) {
                                    changed = true;
                                }
                            }
                        }
                    }
                    Inst::StreamSlice { dst, base, .. } => {
                        let src: Vec<ValueId> = prov[base.0 as usize].iter().copied().collect();
                        for r in src {
                            if prov[dst.0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                        let src_a: Vec<ValueId> =
                            alloc_prov[base.0 as usize].iter().copied().collect();
                        for a in src_a {
                            if alloc_prov[dst.0 as usize].insert(a) {
                                changed = true;
                            }
                        }
                    }
                    Inst::StreamMap {
                        dst, stream, env, ..
                    }
                    | Inst::StreamFilter {
                        dst, stream, env, ..
                    } => {
                        let mut merged: Vec<ValueId> =
                            prov[stream.0 as usize].iter().copied().collect();
                        for &e in env {
                            merged.extend(prov[e.0 as usize].iter().copied());
                        }
                        for r in merged {
                            if prov[dst.0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                        let src_a: Vec<ValueId> =
                            alloc_prov[stream.0 as usize].iter().copied().collect();
                        for a in src_a {
                            if alloc_prov[dst.0 as usize].insert(a) {
                                changed = true;
                            }
                        }
                    }
                    Inst::StreamReduce { dst, stream, .. } => {
                        // If a stream reads from an allocation holding stored region pointers,
                        // conservatively taint `dst` as well (in addition to rejecting in Pass 2).
                        let tainted = addr_may_hold_region_ptrs(
                            *stream,
                            &prov,
                            &alloc_prov,
                            &alloc_has_stored_ptrs,
                            &region_any_stored_ptrs,
                            &region_unknown_store,
                        );
                        for r in tainted {
                            if prov[dst.0 as usize].insert(r) {
                                changed = true;
                            }
                        }
                    }
                    Inst::Icmp { .. }
                    | Inst::Fcmp { .. }
                    | Inst::RegionEnter { .. }
                    | Inst::RegionExit { .. }
                    | Inst::SoaLoad { .. }
                    | Inst::StreamCountEq { .. }
                    | Inst::StreamFindEq { .. }
                    | Inst::Call { .. }
                    | Inst::CallIndirect { .. }
                    | Inst::Memset { .. }
                    | Inst::Fence { .. }
                    | Inst::TrapIf { .. }
                    | Inst::Assume { .. }
                    | Inst::VScale { .. }
                    | Inst::SoaAlloc { .. }
                    | Inst::SoaFree { .. }
                    | Inst::SoaStore { .. }
                    | Inst::StreamSoa { .. }
                    | Inst::StreamRange { .. } => {}
                    _ => {
                        // All other pure dataflow ops (IntBin, IntOverflow, Bitcast, PtrToInt,
                        // Zext/Sext/Trunc, Bswap, BitCount, SIMD lane ops, float ops, etc.):
                        // conservatively propagate provenance from every operand to every result.
                        let dsts = inst.results();
                        if !dsts.is_empty() {
                            let mut p_merged: Vec<ValueId> = Vec::new();
                            inst.visit_uses(|u| {
                                p_merged.extend(prov[u.0 as usize].iter().copied());
                            });
                            for &d in dsts {
                                for &r in &p_merged {
                                    if prov[d.0 as usize].insert(r) {
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let mut propagate_target = |t: &BranchTarget| {
                let dest = &func.blocks[t.block.0 as usize];
                for (&arg, &param) in t.args.iter().zip(dest.params.iter()) {
                    let src_p: Vec<ValueId> = prov[arg.0 as usize].iter().copied().collect();
                    for r in src_p {
                        if prov[param.0 as usize].insert(r) {
                            changed = true;
                        }
                    }
                    let src_a: Vec<ValueId> = alloc_prov[arg.0 as usize].iter().copied().collect();
                    for a in src_a {
                        if alloc_prov[param.0 as usize].insert(a) {
                            changed = true;
                        }
                    }
                }
            };
            match &block.term {
                Term::Br(t) => propagate_target(t),
                Term::BrIf {
                    then_target,
                    else_target,
                    ..
                } => {
                    propagate_target(then_target);
                    propagate_target(else_target);
                }
                Term::Switch { default, cases, .. } => {
                    propagate_target(default);
                    for (_, t) in cases {
                        propagate_target(t);
                    }
                }
                Term::Ret(_)
                | Term::TailCall { .. }
                | Term::TailCallIndirect { .. }
                | Term::Trap { .. }
                | Term::Unreachable
                | Term::Unterminated => {}
            }
        }
    }

    // 2. Forward active-region LIFO stack dataflow checking enter/exit balance, nesting,
    //    use-after-exit, and no-escape (collecting all errors).
    let mut live_in: Vec<Option<Vec<ValueId>>> = vec![None; func.blocks.len()];
    live_in[0] = Some(Vec::new());
    let mut worklist = vec![0usize];

    let mut reported_uaf: HashSet<(ValueId, ValueId)> = HashSet::new();
    while let Some(bi) = worklist.pop() {
        let mut active = live_in[bi].clone().unwrap();
        let block = &func.blocks[bi];
        let bid = BlockId(bi as u32);
        let bname = &block.name;

        for (ii, inst) in block.insts.iter().enumerate() {
            let inst_site = Some(VerifySite::Inst(fid, bid, ii));
            // Check every operand with region provenance refers ONLY to currently active regions.
            reported_uaf.clear();
            inst.visit_uses(|u| {
                for &r in &prov[u.0 as usize] {
                    if !active.contains(&r) && reported_uaf.insert((u, r)) {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "value {} derived from region {} used after `region_exit`",
                                    func.display_value(u),
                                    func.display_value(r)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
            });

            match inst {
                Inst::RegionEnter { dst, .. } => {
                    if active.contains(dst) {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region {} entered while already active",
                                    func.display_value(*dst)
                                ),
                            },
                            site: inst_site,
                        });
                    } else {
                        active.push(*dst);
                    }
                }
                Inst::RegionAlloc { region, .. } => {
                    if !active.contains(region) {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "`region_alloc` on exited or inactive region {}",
                                    func.display_value(*region)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::RegionExit { region } => {
                    if active.last() == Some(region) {
                        active.pop();
                    } else if let Some(pos) = active.iter().position(|r| r == region) {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "non-LIFO `region_exit` of outer region {} while inner region {} is still active",
                                    func.display_value(*region),
                                    func.display_value(*active.last().unwrap())
                                ),
                            },
                            site: inst_site,
                        });
                        active.remove(pos);
                    } else {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "`region_exit` on already-exited or inactive region {}",
                                    func.display_value(*region)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::Store { ty, addr, val, .. } => {
                    if !prov[val.0 as usize].is_empty() {
                        // Storing a region-derived pointer is only safe as a typed `ptr` into memory belonging strictly to the same region.
                        let same_region = *ty == Type::Ptr
                            && prov[val.0 as usize].len() == 1
                            && prov[addr.0 as usize] == prov[val.0 as usize];
                        if !same_region {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::RegionEscape {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "region-allocated pointer {} cannot escape via `store` into non-region/outer memory {}",
                                        func.display_value(*val),
                                        func.display_value(*addr)
                                    ),
                                },
                                site: inst_site,
                            });
                        }
                    }
                }
                Inst::Memcpy { dst, src, .. } | Inst::Memmove { dst, src, .. } => {
                    let src_has_stored = !addr_may_hold_region_ptrs(
                        *src,
                        &prov,
                        &alloc_prov,
                        &alloc_has_stored_ptrs,
                        &region_any_stored_ptrs,
                        &region_unknown_store,
                    )
                    .is_empty();
                    if src_has_stored {
                        let same_region = prov[src.0 as usize].len() == 1
                            && prov[dst.0 as usize] == prov[src.0 as usize];
                        if !same_region {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::RegionEscape {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "cannot `memcpy`/`memmove` from region memory {} containing region pointers into outer memory {}",
                                        func.display_value(*src),
                                        func.display_value(*dst)
                                    ),
                                },
                                site: inst_site,
                            });
                        }
                    }
                }
                Inst::SoaAlloc {
                    allocator: Some(a), ..
                } => {
                    if !prov[a.0 as usize].is_empty() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region-allocated value {} cannot be passed as `soa_alloc` allocator",
                                    func.display_value(*a)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::SoaFree {
                    deallocator: Some(d),
                    ..
                } => {
                    if !prov[d.0 as usize].is_empty() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region-allocated value {} cannot be passed as `soa_free` deallocator",
                                    func.display_value(*d)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::SoaStore { val, .. } => {
                    if !prov[val.0 as usize].is_empty() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region-allocated value {} cannot escape via `soa_store`",
                                    func.display_value(*val)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::Call { args, .. } | Inst::CallIndirect { args, .. } => {
                    for &a in args {
                        if !prov[a.0 as usize].is_empty() {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::RegionEscape {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "region-allocated value {} cannot escape via function call",
                                        func.display_value(a)
                                    ),
                                },
                                site: inst_site,
                            });
                        }
                    }
                }
                Inst::StreamMap { stream, env, .. } | Inst::StreamFilter { stream, env, .. } => {
                    for &e in env {
                        if !prov[e.0 as usize].is_empty() {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::RegionEscape {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "region-allocated value {} cannot be captured in stream stage environment",
                                        func.display_value(e)
                                    ),
                                },
                                site: inst_site,
                            });
                        }
                    }
                    if !addr_may_hold_region_ptrs(
                        *stream,
                        &prov,
                        &alloc_prov,
                        &alloc_has_stored_ptrs,
                        &region_any_stored_ptrs,
                        &region_unknown_store,
                    )
                    .is_empty()
                    {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "stream {} over region memory containing stored region pointers cannot pass elements to stage callback",
                                    func.display_value(*stream)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::StreamReduce {
                    stream, init, env, ..
                } => {
                    if !prov[init.0 as usize].is_empty() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region-allocated value {} cannot escape via `stream_reduce` init",
                                    func.display_value(*init)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                    for &e in env {
                        if !prov[e.0 as usize].is_empty() {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::RegionEscape {
                                    func: func.name.clone(),
                                    block: bname.clone(),
                                    detail: format!(
                                        "region-allocated value {} cannot be captured in `stream_reduce` environment",
                                        func.display_value(e)
                                    ),
                                },
                                site: inst_site,
                            });
                        }
                    }
                    if !addr_may_hold_region_ptrs(
                        *stream,
                        &prov,
                        &alloc_prov,
                        &alloc_has_stored_ptrs,
                        &region_any_stored_ptrs,
                        &region_unknown_store,
                    )
                    .is_empty()
                    {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "stream {} over region memory containing stored region pointers cannot pass elements to `stream_reduce` callback",
                                    func.display_value(*stream)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::AtomicStore { val, .. } | Inst::AtomicRmw { val, .. } => {
                    if !prov[val.0 as usize].is_empty() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region-allocated pointer {} cannot escape through atomic store/rmw",
                                    func.display_value(*val)
                                ),
                            },
                            site: inst_site,
                        });
                    }
                }
                Inst::AtomicCmpxchg { desired, .. } if !prov[desired.0 as usize].is_empty() => {
                    errors.push(LocatedVerifyError {
                        error: VerifyError::RegionEscape {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "region-allocated pointer {} cannot escape through `atomic_cmpxchg`",
                                func.display_value(*desired)
                            ),
                        },
                        site: inst_site,
                    });
                }
                _ => {}
            }
        }

        let term_site = Some(VerifySite::Term(fid, bid));
        // Check terminator uses and escape/leak rules.
        let mut reported_term_uaf = HashSet::new();
        block.term.visit_uses(|u| {
            for &r in &prov[u.0 as usize] {
                if !active.contains(&r) && reported_term_uaf.insert((u, r)) {
                    errors.push(LocatedVerifyError {
                        error: VerifyError::RegionEscape {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "value {} derived from region {} used in terminator after `region_exit`",
                                func.display_value(u),
                                func.display_value(r)
                            ),
                        },
                        site: term_site,
                    });
                }
            }
        });

        match &block.term {
            Term::Ret(vals) => {
                for &v in vals {
                    if !prov[v.0 as usize].is_empty() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region-allocated pointer {} cannot be returned",
                                    func.display_value(v)
                                ),
                            },
                            site: term_site,
                        });
                    }
                }
                if !active.is_empty() {
                    errors.push(LocatedVerifyError {
                        error: VerifyError::RegionEscape {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "{} scoped region(s) still active at `ret` (missing `region_exit`)",
                                active.len()
                            ),
                        },
                        site: term_site,
                    });
                }
            }
            Term::TailCall { args, .. } | Term::TailCallIndirect { args, .. } => {
                for &a in args {
                    if !prov[a.0 as usize].is_empty() {
                        errors.push(LocatedVerifyError {
                            error: VerifyError::RegionEscape {
                                func: func.name.clone(),
                                block: bname.clone(),
                                detail: format!(
                                    "region-allocated pointer {} cannot escape via tail call",
                                    func.display_value(a)
                                ),
                            },
                            site: term_site,
                        });
                    }
                }
                if !active.is_empty() {
                    errors.push(LocatedVerifyError {
                        error: VerifyError::RegionEscape {
                            func: func.name.clone(),
                            block: bname.clone(),
                            detail: format!(
                                "{} scoped region(s) still active at tail call (missing `region_exit`)",
                                active.len()
                            ),
                        },
                        site: term_site,
                    });
                }
            }
            Term::Trap { .. } | Term::Unreachable | Term::Unterminated => {
                // Trapping/unreachable aborts; open regions do not leak past a trap.
            }
            Term::Br(_) | Term::BrIf { .. } | Term::Switch { .. } => {
                let mut succs = Vec::new();
                block.term.visit_successors(|s| succs.push(s.0 as usize));
                for sbi in succs {
                    match &live_in[sbi] {
                        None => {
                            live_in[sbi] = Some(active.clone());
                            worklist.push(sbi);
                        }
                        Some(existing) if existing != &active => {
                            errors.push(LocatedVerifyError {
                                error: VerifyError::RegionEscape {
                                    func: func.name.clone(),
                                    block: func.blocks[sbi].name.clone(),
                                    detail: "inconsistent active scoped regions across control-flow merge".into(),
                                },
                                site: Some(VerifySite::Block(fid, BlockId(sbi as u32))),
                            });
                        }
                        Some(_) => {}
                    }
                }
            }
        }
    }
}

/// Rejects passing `stack_alloc`-derived pointers into `musttail` calls in `tail fn`s,
/// which would become dangling stack pointers once the caller frame is reused.
pub(super) fn verify_musttail_stack_escape(
    module: &Module,
    fid: FuncId,
    func: &Function,
    cfg: &CfgInfo,
) -> Result<(), LocatedVerifyError> {
    let mut stack_prov = vec![false; func.value_types.len()];
    let mut mem_has_stack_ptr = false;
    let mut changed = true;
    while changed {
        changed = false;
        for (bi, block) in func.blocks.iter().enumerate() {
            if !cfg.reachable[bi] {
                continue;
            }
            for inst in &block.insts {
                match inst {
                    Inst::StackAlloc { dst, .. } => {
                        if !stack_prov[dst.0 as usize] {
                            stack_prov[dst.0 as usize] = true;
                            changed = true;
                        }
                    }
                    Inst::Store { val, .. } | Inst::AtomicStore { val, .. } => {
                        if stack_prov[val.0 as usize] && !mem_has_stack_ptr {
                            mem_has_stack_ptr = true;
                            changed = true;
                        }
                    }
                    Inst::AtomicRmw { dst, val, .. } => {
                        if stack_prov[val.0 as usize] && !mem_has_stack_ptr {
                            mem_has_stack_ptr = true;
                            changed = true;
                        }
                        if mem_has_stack_ptr && !stack_prov[dst.0 as usize] {
                            stack_prov[dst.0 as usize] = true;
                            changed = true;
                        }
                    }
                    Inst::AtomicCmpxchg { dsts, desired, .. } => {
                        if stack_prov[desired.0 as usize] && !mem_has_stack_ptr {
                            mem_has_stack_ptr = true;
                            changed = true;
                        }
                        if mem_has_stack_ptr && !stack_prov[dsts[0].0 as usize] {
                            stack_prov[dsts[0].0 as usize] = true;
                            changed = true;
                        }
                    }
                    Inst::Load { dst, .. } | Inst::AtomicLoad { dst, .. } => {
                        if mem_has_stack_ptr && !stack_prov[dst.0 as usize] {
                            stack_prov[dst.0 as usize] = true;
                            changed = true;
                        }
                    }
                    Inst::Icmp { .. }
                    | Inst::Fcmp { .. }
                    | Inst::Call { .. }
                    | Inst::CallIndirect { .. }
                    | Inst::SoaLoad { .. } => {}
                    _ => {
                        let mut any = false;
                        inst.visit_uses(|u| {
                            if stack_prov[u.0 as usize] {
                                any = true;
                            }
                        });
                        if any {
                            for &d in inst.results() {
                                if !stack_prov[d.0 as usize] {
                                    stack_prov[d.0 as usize] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
            let mut prop = |t: &BranchTarget| {
                let dest = &func.blocks[t.block.0 as usize];
                for (&arg, &param) in t.args.iter().zip(dest.params.iter()) {
                    if stack_prov[arg.0 as usize] && !stack_prov[param.0 as usize] {
                        stack_prov[param.0 as usize] = true;
                        changed = true;
                    }
                }
            };
            match &block.term {
                Term::Br(t) => prop(t),
                Term::BrIf {
                    then_target,
                    else_target,
                    ..
                } => {
                    prop(then_target);
                    prop(else_target);
                }
                Term::Switch { default, cases, .. } => {
                    prop(default);
                    for (_, t) in cases {
                        prop(t);
                    }
                }
                _ => {}
            }
        }
    }

    for (bi, block) in func.blocks.iter().enumerate() {
        if !cfg.reachable[bi] {
            continue;
        }
        let bid = BlockId(bi as u32);
        let is_musttail_args: Option<&[ValueId]> = match &block.term {
            Term::TailCall { callee, args } => {
                let callee_is_tail = match *callee {
                    Callee::Func(cfid) => module
                        .functions
                        .get(cfid.0 as usize)
                        .is_some_and(|f| f.is_tail),
                    Callee::Extern(_) => false,
                };
                if callee_is_tail {
                    Some(args.as_slice())
                } else {
                    None
                }
            }
            Term::TailCallIndirect { args, .. } => Some(args.as_slice()),
            _ => None,
        };
        if let Some(args) = is_musttail_args {
            for &a in args {
                if stack_prov[a.0 as usize] {
                    return Err(LocatedVerifyError {
                        error: VerifyError::TypeMismatch {
                            func: func.name.clone(),
                            block: block.name.clone(),
                            detail: format!(
                                "`stack_alloc`-derived pointer {} cannot escape into a `musttail` call",
                                func.display_value(a)
                            ),
                        },
                        site: Some(VerifySite::Term(fid, bid)),
                    });
                }
            }
        }
    }
    Ok(())
}

use std::collections::{HashMap, HashSet};

use bedrock_ir::{
    Block, BlockId, BranchHint, BranchTarget, Function, IcmpOp, Inst, IntBinOp, IntFlags, MemAttrs,
    Module, OverflowOp, Term, Type, ValueId,
};

use crate::{emit_libc_call, resolve_or_ensure_libc, LibcTarget};

const INLINE_STACK_BUF_BYTES: u32 = 1024;
const MIN_HEAP_CHUNK_BYTES: i64 = 4096;
const MAX_STACK_PROMOTE_REGION_BYTES: u64 = 4096;

/// Lowers verified lexical `region_enter` / `region_alloc` / `region_exit` instructions into
/// either direct zero-overhead `stack_alloc`s (when all allocations in a default-allocator
/// region have compile-time constant sizes outside inner loops totaling `<= 4096` bytes) or
/// pure-IR O(1) bump-pointer arenas (1024-byte stack fast-path + chained overflow chunks backed
/// by optional custom `(u64 /*align*/, u64 /*size*/) -> ptr` / `(ptr) -> void` hooks or libc
/// `malloc`/`free`, with zero hidden Bedrock runtime).
pub fn lower_regions_module(module: &mut Module) {
    let has_regions = module.functions.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                matches!(
                    i,
                    Inst::RegionEnter { .. } | Inst::RegionAlloc { .. } | Inst::RegionExit { .. }
                )
            })
        })
    });
    if !has_regions {
        return;
    }

    // First promote eligible small constant-size default-allocator regions directly to
    // `stack_alloc` (zero header, zero branches, zero `malloc`/`free`, unlocking LLVM SROA).
    for func in &mut module.functions {
        promote_small_regions_in_func(func);
    }

    let still_has_regions = module.functions.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                matches!(
                    i,
                    Inst::RegionEnter { .. } | Inst::RegionAlloc { .. } | Inst::RegionExit { .. }
                )
            })
        })
    });
    if !still_has_regions {
        return;
    }

    // Classify allocator/deallocator hooks so statically non-null `func_addr` callbacks
    // avoid introducing any libc `malloc`/`free` extern declarations at all.
    let mut needs_libc_malloc = false;
    let mut needs_libc_free = false;
    for f in &module.functions {
        let mut func_addr_vals = HashSet::new();
        for b in &f.blocks {
            for inst in &b.insts {
                if let Inst::FuncAddr { dst, .. } = inst {
                    func_addr_vals.insert(*dst);
                }
            }
        }
        for b in &f.blocks {
            for inst in &b.insts {
                if let Inst::RegionEnter {
                    allocator,
                    deallocator,
                    ..
                } = inst
                {
                    match allocator {
                        None => needs_libc_malloc = true,
                        Some(a) if !func_addr_vals.contains(a) => needs_libc_malloc = true,
                        Some(_) => {}
                    }
                    match deallocator {
                        None => needs_libc_free = true,
                        Some(d) if !func_addr_vals.contains(d) => needs_libc_free = true,
                        Some(_) => {}
                    }
                }
            }
        }
    }

    let malloc_target = if needs_libc_malloc {
        Some(resolve_or_ensure_libc(
            module,
            "malloc",
            &[Type::U64],
            Type::Ptr,
        ))
    } else {
        None
    };
    let free_target = if needs_libc_free {
        Some(resolve_or_ensure_libc(
            module,
            "free",
            &[Type::Ptr],
            Type::Void,
        ))
    } else {
        None
    };

    for func in &mut module.functions {
        lower_regions_in_func(func, malloc_target.as_ref(), free_target.as_ref());
    }
}

/// Returns `true` if `start_bi` can reach itself along a non-empty CFG path that never passes
/// through `barrier_bi` (meaning `start_bi` executes inside a loop nested within `barrier_bi`'s scope).
fn block_in_cycle_avoiding(func: &Function, start_bi: usize, barrier_bi: usize) -> bool {
    let mut visited = vec![false; func.blocks.len()];
    let mut stack: Vec<usize> = Vec::new();
    let mut hit_self = false;
    func.blocks[start_bi].term.visit_successors(|bid| {
        let s = bid.0 as usize;
        if s == start_bi {
            hit_self = true;
        } else if s != barrier_bi && s < visited.len() && !visited[s] {
            visited[s] = true;
            stack.push(s);
        }
    });
    if hit_self {
        return true;
    }
    while let Some(cur) = stack.pop() {
        func.blocks[cur].term.visit_successors(|bid| {
            let s = bid.0 as usize;
            if s == start_bi {
                hit_self = true;
            } else if s != barrier_bi && s < visited.len() && !visited[s] {
                visited[s] = true;
                stack.push(s);
            }
        });
        if hit_self {
            return true;
        }
    }
    false
}

/// Promotes default-allocator `region_enter` scopes whose `region_alloc`s all have constant sizes
/// outside inner loops (totaling `<= 4096` bytes) straight into `Inst::StackAlloc`s.
fn promote_small_regions_in_func(func: &mut Function) {
    if func.is_tail || func.blocks.is_empty() {
        return;
    }
    let mut candidates: Vec<(ValueId, usize)> = Vec::new();
    let mut const_sizes: HashMap<ValueId, u64> = HashMap::new();
    for (bi, block) in func.blocks.iter().enumerate() {
        for inst in &block.insts {
            match *inst {
                Inst::RegionEnter {
                    dst,
                    allocator: None,
                    deallocator: None,
                } => {
                    candidates.push((dst, bi));
                }
                Inst::IConst {
                    dst,
                    ty: Type::U64,
                    value,
                } if (0..=MAX_STACK_PROMOTE_REGION_BYTES as i128).contains(&value) => {
                    const_sizes.insert(dst, value as u64);
                }
                _ => {}
            }
        }
    }
    if candidates.is_empty() {
        return;
    }

    let cand_set: HashSet<ValueId> = candidates.iter().map(|&(r, _)| r).collect();
    let mut allocs_by_reg: HashMap<ValueId, Vec<(usize, Option<u64>, u32)>> = HashMap::new();
    let mut non_region_use: HashSet<ValueId> = HashSet::new();
    for (bi, block) in func.blocks.iter().enumerate() {
        for inst in &block.insts {
            match *inst {
                Inst::RegionAlloc {
                    region,
                    size,
                    align,
                    ..
                } if cand_set.contains(&region) => {
                    allocs_by_reg.entry(region).or_default().push((
                        bi,
                        const_sizes.get(&size).copied(),
                        align,
                    ));
                }
                Inst::RegionExit { region } if cand_set.contains(&region) => {}
                _ => {
                    inst.visit_uses(|v| {
                        if cand_set.contains(&v) {
                            non_region_use.insert(v);
                        }
                    });
                }
            }
        }
        block.term.visit_uses(|v| {
            if cand_set.contains(&v) {
                non_region_use.insert(v);
            }
        });
    }

    let mut promoted: HashSet<ValueId> = HashSet::new();
    for (reg, enter_bi) in candidates {
        if non_region_use.contains(&reg) {
            continue;
        }
        let allocs = allocs_by_reg.get(&reg).map(Vec::as_slice).unwrap_or(&[]);
        let mut total_bytes = 0u64;
        let mut ok = true;
        for &(alloc_bi, const_sz, align) in allocs {
            let Some(sz) = const_sz else {
                ok = false;
                break;
            };
            if align == 0 || !align.is_power_of_two() || align > 64 {
                ok = false;
                break;
            }
            if block_in_cycle_avoiding(func, alloc_bi, enter_bi) {
                ok = false;
                break;
            }
            total_bytes = total_bytes.saturating_add(sz.max(1));
            if total_bytes > MAX_STACK_PROMOTE_REGION_BYTES {
                ok = false;
                break;
            }
        }
        if ok {
            promoted.insert(reg);
        }
    }

    if promoted.is_empty() {
        return;
    }

    for bi in 0..func.blocks.len() {
        let old = func.blocks[bi].take_insts_with_locs();
        let mut new_insts = Vec::with_capacity(old.len());
        let mut new_locs = Vec::with_capacity(old.len());
        for (inst, loc) in old {
            match inst {
                Inst::RegionEnter { dst, .. } if promoted.contains(&dst) => {}
                Inst::RegionExit { region } if promoted.contains(&region) => {}
                Inst::RegionAlloc {
                    dst,
                    region,
                    size,
                    align,
                } if promoted.contains(&region) => {
                    let sz = const_sizes[&size].max(1) as u32;
                    new_insts.push(Inst::StackAlloc {
                        dst,
                        size: sz,
                        align,
                    });
                    new_locs.push(loc);
                }
                other => {
                    new_insts.push(other);
                    new_locs.push(loc);
                }
            }
        }
        func.blocks[bi].set_insts_with_locs(new_insts, new_locs);
    }
}

fn fresh_block_name(used: &mut HashSet<String>, base: String) -> String {
    if used.insert(base.clone()) {
        return base;
    }
    let mut n = 0u32;
    loop {
        let cand = format!("{base}_{n}");
        if used.insert(cand.clone()) {
            return cand;
        }
        n += 1;
    }
}

fn lower_regions_in_func(
    func: &mut Function,
    malloc_target: Option<&LibcTarget>,
    free_target: Option<&LibcTarget>,
) {
    let has_regions = func.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            matches!(
                i,
                Inst::RegionEnter { .. } | Inst::RegionAlloc { .. } | Inst::RegionExit { .. }
            )
        })
    });
    if !has_regions {
        return;
    }

    let mut used_names: HashSet<String> = func.blocks.iter().map(|b| b.name.clone()).collect();
    let mut func_addr_vals: HashSet<ValueId> = HashSet::new();
    let mut null_ptr_vals: HashSet<ValueId> = HashSet::new();
    for b in &func.blocks {
        for inst in &b.insts {
            match inst {
                Inst::FuncAddr { dst, .. } => {
                    func_addr_vals.insert(*dst);
                }
                Inst::IConst {
                    dst,
                    ty: Type::Ptr,
                    value: 0,
                } => {
                    null_ptr_vals.insert(*dst);
                }
                _ => {}
            }
        }
    }

    // 1. Rewrite every `RegionEnter { dst, allocator, deallocator }` in place to initialize a
    //    24-byte stack arena header `[chunk_head: ptr, cur: ptr, end: ptr]` backed initially by
    //    a 1024-byte stack fast-path buffer.
    let mut region_hdr_map: HashMap<ValueId, ValueId> = HashMap::new();
    let mut region_hooks: HashMap<ValueId, (Option<ValueId>, Option<ValueId>)> = HashMap::new();
    for bi in 0..func.blocks.len() {
        let old = func.blocks[bi].take_insts_with_locs();
        let mut new_insts = Vec::with_capacity(old.len());
        let mut new_locs = Vec::with_capacity(old.len());
        for (inst, loc) in old {
            if let Inst::RegionEnter {
                dst,
                allocator,
                deallocator,
            } = inst
            {
                // Reuse `dst` as the `ptr` to the 24-byte arena header!
                func.value_types[dst.0 as usize] = Type::Ptr;
                region_hdr_map.insert(dst, dst);
                region_hooks.insert(dst, (allocator, deallocator));

                let inline_buf = func.alloc_value(Type::Ptr, None);
                let null_p = func.alloc_value(Type::Ptr, None);
                let c8 = func.alloc_value(Type::U64, None);
                let c16 = func.alloc_value(Type::U64, None);
                let c_buf_sz = func.alloc_value(Type::U64, None);
                let buf_end = func.alloc_value(Type::Ptr, None);
                let p_cur = func.alloc_value(Type::Ptr, None);
                let p_end = func.alloc_value(Type::Ptr, None);
                let attrs = MemAttrs::new().with_align(8);

                let expanded = [
                    Inst::StackAlloc {
                        dst,
                        size: 24,
                        align: 8,
                    },
                    Inst::StackAlloc {
                        dst: inline_buf,
                        size: INLINE_STACK_BUF_BYTES,
                        align: 16,
                    },
                    Inst::IConst {
                        dst: null_p,
                        ty: Type::Ptr,
                        value: 0,
                    },
                    Inst::IConst {
                        dst: c8,
                        ty: Type::U64,
                        value: 8,
                    },
                    Inst::IConst {
                        dst: c16,
                        ty: Type::U64,
                        value: 16,
                    },
                    Inst::IConst {
                        dst: c_buf_sz,
                        ty: Type::U64,
                        value: INLINE_STACK_BUF_BYTES as i128,
                    },
                    Inst::PtrAdd {
                        dst: buf_end,
                        base: inline_buf,
                        offset: c_buf_sz,
                        inbounds: true,
                    },
                    Inst::PtrAdd {
                        dst: p_cur,
                        base: dst,
                        offset: c8,
                        inbounds: true,
                    },
                    Inst::PtrAdd {
                        dst: p_end,
                        base: dst,
                        offset: c16,
                        inbounds: true,
                    },
                    Inst::Store {
                        ty: Type::Ptr,
                        addr: dst,
                        val: null_p,
                        attrs,
                    },
                    Inst::Store {
                        ty: Type::Ptr,
                        addr: p_cur,
                        val: inline_buf,
                        attrs,
                    },
                    Inst::Store {
                        ty: Type::Ptr,
                        addr: p_end,
                        val: buf_end,
                        attrs,
                    },
                ];
                let n_exp = expanded.len();
                new_insts.extend(expanded);
                new_locs.extend(std::iter::repeat_with(|| loc.clone()).take(n_exp));
            } else {
                new_insts.push(inst);
                new_locs.push(loc);
            }
        }
        func.blocks[bi].set_insts_with_locs(new_insts, new_locs);
    }

    // 2. Lower every `RegionAlloc` and `RegionExit` by splitting blocks cleanly.
    let mut seq = 0u32;
    let mut search_bi = 0usize;
    loop {
        let next = find_next_region_op(func, search_bi);
        let Some((bi, ii, op)) = next else {
            break;
        };
        search_bi = bi;
        let tag = seq;
        seq += 1;

        match op {
            RegionOp::Alloc {
                dst,
                region,
                size,
                align,
            } => {
                let hdr = *region_hdr_map.get(&region).unwrap_or(&region);
                let allocator = region_hooks.get(&region).and_then(|h| h.0);
                lower_region_alloc(
                    func,
                    &mut used_names,
                    bi,
                    ii,
                    dst,
                    hdr,
                    size,
                    align,
                    allocator,
                    &func_addr_vals,
                    &null_ptr_vals,
                    malloc_target,
                    tag,
                );
            }
            RegionOp::Exit { region } => {
                let hdr = *region_hdr_map.get(&region).unwrap_or(&region);
                let deallocator = region_hooks.get(&region).and_then(|h| h.1);
                lower_region_exit(
                    func,
                    &mut used_names,
                    bi,
                    ii,
                    hdr,
                    deallocator,
                    &func_addr_vals,
                    &null_ptr_vals,
                    free_target,
                    tag,
                );
            }
        }
    }

    // Ensure no residual `Type::Region` remains anywhere in value_types.
    for ty in &mut func.value_types {
        if *ty == Type::Region {
            *ty = Type::Ptr;
        }
    }
}

enum RegionOp {
    Alloc {
        dst: ValueId,
        region: ValueId,
        size: ValueId,
        align: u32,
    },
    Exit {
        region: ValueId,
    },
}

fn find_next_region_op(func: &Function, start_bi: usize) -> Option<(usize, usize, RegionOp)> {
    for (bi, b) in func.blocks.iter().enumerate().skip(start_bi) {
        for (ii, inst) in b.insts.iter().enumerate() {
            match *inst {
                Inst::RegionAlloc {
                    dst,
                    region,
                    size,
                    align,
                } => {
                    return Some((
                        bi,
                        ii,
                        RegionOp::Alloc {
                            dst,
                            region,
                            size,
                            align,
                        },
                    ));
                }
                Inst::RegionExit { region } => {
                    return Some((bi, ii, RegionOp::Exit { region }));
                }
                _ => {}
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn lower_region_alloc(
    func: &mut Function,
    used_names: &mut HashSet<String>,
    bi: usize,
    ii: usize,
    dst: ValueId,
    hdr: ValueId,
    size: ValueId,
    align: u32,
    allocator: Option<ValueId>,
    func_addr_vals: &HashSet<ValueId>,
    null_ptr_vals: &HashSet<ValueId>,
    malloc_target: Option<&LibcTarget>,
    tag: u32,
) {
    let (after_insts, after_locs) = func.blocks[bi].split_off_insts(ii + 1);
    let alloc_loc = func.blocks[bi].pop_inst().and_then(|(_, l)| l);
    let old_term = std::mem::replace(&mut func.blocks[bi].term, Term::Ret(Vec::new()));
    let old_term_loc = func.blocks[bi].term_loc.take();
    let old_loop_hint = func.blocks[bi].loop_hint.take();
    let old_branch_hint = func.blocks[bi].branch_hint.take();

    let cont_id = BlockId(func.blocks.len() as u32);
    let fast_id = BlockId(cont_id.0 + 1);
    let slow_id = BlockId(cont_id.0 + 2);

    let cont_name = fresh_block_name(used_names, format!("reg{tag}_cont"));
    let fast_name = fresh_block_name(used_names, format!("reg{tag}_fast"));
    let slow_name = fresh_block_name(used_names, format!("reg{tag}_slow"));

    let attrs = MemAttrs::new().with_align(8);
    let align_u64 = align as i64;
    let align_m1 = (align - 1) as i64;
    let align_mask = !(align_m1);

    // Current block: load `cur`/`end`, align `cur`, check `aligned + size <= end` (overflow-safe).
    let c8 = func.alloc_value(Type::U64, None);
    let c16 = func.alloc_value(Type::U64, None);
    let p_cur = func.alloc_value(Type::Ptr, None);
    let p_end = func.alloc_value(Type::Ptr, None);
    let cur = func.alloc_value(Type::Ptr, None);
    let end = func.alloc_value(Type::Ptr, None);
    let cur_i = func.alloc_value(Type::U64, None);
    let end_i = func.alloc_value(Type::U64, None);
    let c_am1 = func.alloc_value(Type::U64, None);
    let c_amask = func.alloc_value(Type::U64, None);
    let cur_plus = func.alloc_value(Type::U64, None);
    let aligned_i = func.alloc_value(Type::U64, None);
    let align_no_ovf = func.alloc_value(Type::Bool, None);
    let next_i = func.alloc_value(Type::U64, None);
    let no_ovf = func.alloc_value(Type::Bool, None);
    let no_ovf_both = func.alloc_value(Type::Bool, None);
    let in_bounds = func.alloc_value(Type::Bool, None);
    let fits = func.alloc_value(Type::Bool, None);
    let align_delta = func.alloc_value(Type::U64, None);
    let aligned_p = func.alloc_value(Type::Ptr, None);
    let next_p = func.alloc_value(Type::Ptr, None);

    let check_insts = [
        Inst::IConst {
            dst: c8,
            ty: Type::U64,
            value: 8,
        },
        Inst::IConst {
            dst: c16,
            ty: Type::U64,
            value: 16,
        },
        Inst::PtrAdd {
            dst: p_cur,
            base: hdr,
            offset: c8,
            inbounds: true,
        },
        Inst::PtrAdd {
            dst: p_end,
            base: hdr,
            offset: c16,
            inbounds: true,
        },
        Inst::Load {
            dst: cur,
            ty: Type::Ptr,
            addr: p_cur,
            attrs,
        },
        Inst::Load {
            dst: end,
            ty: Type::Ptr,
            addr: p_end,
            attrs,
        },
        Inst::PtrToInt {
            dst: cur_i,
            ty: Type::U64,
            val: cur,
        },
        Inst::PtrToInt {
            dst: end_i,
            ty: Type::U64,
            val: end,
        },
        Inst::IConst {
            dst: c_am1,
            ty: Type::U64,
            value: align_m1 as i128,
        },
        Inst::IConst {
            dst: c_amask,
            ty: Type::U64,
            value: align_mask as i128,
        },
        Inst::IntBin {
            dst: cur_plus,
            op: IntBinOp::Add,
            lhs: cur_i,
            rhs: c_am1,
            flags: IntFlags::NONE,
        },
        Inst::IntBin {
            dst: aligned_i,
            op: IntBinOp::And,
            lhs: cur_plus,
            rhs: c_amask,
            flags: IntFlags::NONE,
        },
        Inst::Icmp {
            dst: align_no_ovf,
            op: IcmpOp::Uge,
            lhs: aligned_i,
            rhs: cur_i,
        },
        Inst::IntBin {
            dst: next_i,
            op: IntBinOp::Add,
            lhs: aligned_i,
            rhs: size,
            flags: IntFlags::NONE,
        },
        Inst::Icmp {
            dst: no_ovf,
            op: IcmpOp::Uge,
            lhs: next_i,
            rhs: aligned_i,
        },
        Inst::IntBin {
            dst: no_ovf_both,
            op: IntBinOp::And,
            lhs: align_no_ovf,
            rhs: no_ovf,
            flags: IntFlags::NONE,
        },
        Inst::Icmp {
            dst: in_bounds,
            op: IcmpOp::Ule,
            lhs: next_i,
            rhs: end_i,
        },
        Inst::IntBin {
            dst: fits,
            op: IntBinOp::And,
            lhs: no_ovf_both,
            rhs: in_bounds,
            flags: IntFlags::NONE,
        },
    ];
    for inst in check_insts {
        func.blocks[bi].push_inst(inst, alloc_loc.clone());
    }
    func.blocks[bi].term = Term::BrIf {
        cond: fits,
        then_target: BranchTarget {
            block: fast_id,
            args: vec![],
        },
        else_target: BranchTarget {
            block: slow_id,
            args: vec![],
        },
    };
    func.blocks[bi].term_loc = alloc_loc.clone();
    func.blocks[bi].branch_hint = Some(BranchHint::Likely);

    // cont_block(dst): original trailing instructions & terminator
    func.blocks.push(Block {
        name: cont_name,
        params: vec![dst],
        insts: after_insts,
        inst_locs: after_locs,
        term: old_term,
        term_loc: old_term_loc,
        loop_hint: old_loop_hint,
        branch_hint: old_branch_hint,
    });

    // fast_block: derive `aligned_p`/`next_p` via `ptr_add inbounds` (preserving provenance now
    // that `fits` proves `cur <= aligned <= next <= end`), store bumped cursor, and jump to cont.
    let fast_insts = vec![
        Inst::IntBin {
            dst: align_delta,
            op: IntBinOp::Sub,
            lhs: aligned_i,
            rhs: cur_i,
            flags: IntFlags::NUW,
        },
        Inst::PtrAdd {
            dst: aligned_p,
            base: cur,
            offset: align_delta,
            inbounds: true,
        },
        Inst::PtrAdd {
            dst: next_p,
            base: aligned_p,
            offset: size,
            inbounds: true,
        },
        Inst::Store {
            ty: Type::Ptr,
            addr: p_cur,
            val: next_p,
            attrs,
        },
    ];
    let fast_locs = vec![alloc_loc.clone(); fast_insts.len()];
    func.blocks.push(Block {
        name: fast_name,
        params: vec![],
        insts: fast_insts,
        inst_locs: fast_locs,
        term: Term::Br(BranchTarget {
            block: cont_id,
            args: vec![aligned_p],
        }),
        term_loc: alloc_loc.clone(),
        loop_hint: None,
        branch_hint: None,
    });

    // slow_block: allocate a new linked heap chunk of max(4096, size + 16 + align) bytes.
    let c_overhead = func.alloc_value(Type::U64, None);
    let need = func.alloc_value(Type::U64, None);
    let need_ovf = func.alloc_value(Type::Bool, None);
    let c_min_chunk = func.alloc_value(Type::U64, None);
    let use_min = func.alloc_value(Type::Bool, None);
    let chunk_sz = func.alloc_value(Type::U64, None);
    let chunk = func.alloc_value(Type::Ptr, None);
    let null_p = func.alloc_value(Type::Ptr, None);
    let is_oom = func.alloc_value(Type::Bool, None);
    let old_head = func.alloc_value(Type::Ptr, None);
    let data_raw = func.alloc_value(Type::Ptr, None);
    let data_i = func.alloc_value(Type::U64, None);
    let data_plus = func.alloc_value(Type::U64, None);
    let res_i = func.alloc_value(Type::U64, None);
    let res_align_ovf = func.alloc_value(Type::Bool, None);
    let res_delta = func.alloc_value(Type::U64, None);
    let res_p = func.alloc_value(Type::Ptr, None);
    let res_next = func.alloc_value(Type::Ptr, None);
    let chunk_end = func.alloc_value(Type::Ptr, None);

    let mut slow_insts = vec![
        Inst::IConst {
            dst: c_overhead,
            ty: Type::U64,
            value: (16 + align_u64) as i128,
        },
        Inst::IntOverflow {
            dsts: [need, need_ovf],
            op: OverflowOp::Uadd,
            lhs: size,
            rhs: c_overhead,
        },
        Inst::TrapIf {
            cond: need_ovf,
            message: "region_alloc size overflow".into(),
            loc: alloc_loc.clone(),
        },
        Inst::IConst {
            dst: c_min_chunk,
            ty: Type::U64,
            value: MIN_HEAP_CHUNK_BYTES as i128,
        },
        Inst::Icmp {
            dst: use_min,
            op: IcmpOp::Ult,
            lhs: need,
            rhs: c_min_chunk,
        },
        Inst::Select {
            dst: chunk_sz,
            cond: use_min,
            then_val: c_min_chunk,
            else_val: need,
        },
    ];

    let emit_custom_chunk_alloc = |func: &mut Function,
                                   alloc_fn: ValueId,
                                   raw_sz: ValueId,
                                   out_chunk: ValueId,
                                   insts: &mut Vec<Inst>|
     -> ValueId {
        let c15 = func.alloc_value(Type::U64, None);
        let c_mask16 = func.alloc_value(Type::U64, None);
        let c16_align = func.alloc_value(Type::U64, None);
        let plus15 = func.alloc_value(Type::U64, None);
        let plus15_ovf = func.alloc_value(Type::Bool, None);
        let aligned_sz = func.alloc_value(Type::U64, None);
        insts.extend([
            Inst::IConst {
                dst: c15,
                ty: Type::U64,
                value: 15,
            },
            Inst::IConst {
                dst: c_mask16,
                ty: Type::U64,
                value: (!15i64) as i128,
            },
            Inst::IConst {
                dst: c16_align,
                ty: Type::U64,
                value: 16,
            },
            Inst::IntOverflow {
                dsts: [plus15, plus15_ovf],
                op: OverflowOp::Uadd,
                lhs: raw_sz,
                rhs: c15,
            },
            Inst::TrapIf {
                cond: plus15_ovf,
                message: "region_alloc size overflow".into(),
                loc: alloc_loc.clone(),
            },
            Inst::IntBin {
                dst: aligned_sz,
                op: IntBinOp::And,
                lhs: plus15,
                rhs: c_mask16,
                flags: IntFlags::NONE,
            },
            Inst::CallIndirect {
                dsts: vec![out_chunk],
                callee_ptr: alloc_fn,
                param_tys: vec![Type::U64, Type::U64],
                param_attrs: Vec::new(),
                ret_tys: vec![Type::Ptr],
                args: vec![c16_align, aligned_sz],
            },
        ]);
        aligned_sz
    };

    let build_slow_tail = |chunk_val: ValueId, alloc_sz_val: ValueId| -> Vec<Inst> {
        vec![
            Inst::IConst {
                dst: null_p,
                ty: Type::Ptr,
                value: 0,
            },
            Inst::Icmp {
                dst: is_oom,
                op: IcmpOp::Eq,
                lhs: chunk_val,
                rhs: null_p,
            },
            Inst::TrapIf {
                cond: is_oom,
                message: "region_alloc out of memory".into(),
                loc: alloc_loc.clone(),
            },
            // Link chunk into header's singly linked list: chunk[0] = hdr[0]; hdr[0] = chunk
            Inst::Load {
                dst: old_head,
                ty: Type::Ptr,
                addr: hdr,
                attrs,
            },
            Inst::Store {
                ty: Type::Ptr,
                addr: chunk_val,
                val: old_head,
                attrs,
            },
            Inst::Store {
                ty: Type::Ptr,
                addr: hdr,
                val: chunk_val,
                attrs,
            },
            // Compute aligned payload pointer starting at chunk + 16
            Inst::PtrAdd {
                dst: data_raw,
                base: chunk_val,
                offset: c16,
                inbounds: true,
            },
            Inst::PtrToInt {
                dst: data_i,
                ty: Type::U64,
                val: data_raw,
            },
            Inst::IntBin {
                dst: data_plus,
                op: IntBinOp::Add,
                lhs: data_i,
                rhs: c_am1,
                flags: IntFlags::NONE,
            },
            Inst::IntBin {
                dst: res_i,
                op: IntBinOp::And,
                lhs: data_plus,
                rhs: c_amask,
                flags: IntFlags::NONE,
            },
            Inst::Icmp {
                dst: res_align_ovf,
                op: IcmpOp::Ult,
                lhs: res_i,
                rhs: data_i,
            },
            Inst::TrapIf {
                cond: res_align_ovf,
                message: "region_alloc pointer alignment overflow".into(),
                loc: alloc_loc.clone(),
            },
            Inst::IntBin {
                dst: res_delta,
                op: IntBinOp::Sub,
                lhs: res_i,
                rhs: data_i,
                flags: IntFlags::NUW,
            },
            Inst::PtrAdd {
                dst: res_p,
                base: data_raw,
                offset: res_delta,
                inbounds: true,
            },
            Inst::PtrAdd {
                dst: res_next,
                base: res_p,
                offset: size,
                inbounds: true,
            },
            Inst::PtrAdd {
                dst: chunk_end,
                base: chunk_val,
                offset: alloc_sz_val,
                inbounds: true,
            },
            Inst::Store {
                ty: Type::Ptr,
                addr: p_cur,
                val: res_next,
                attrs,
            },
            Inst::Store {
                ty: Type::Ptr,
                addr: p_end,
                val: chunk_end,
                attrs,
            },
        ]
    };

    match allocator {
        None => {
            emit_libc_call(
                func,
                malloc_target.unwrap(),
                vec![chunk_sz],
                Some(chunk),
                &mut slow_insts,
            );
            slow_insts.extend(build_slow_tail(chunk, chunk_sz));
            let slow_locs = vec![alloc_loc.clone(); slow_insts.len()];
            func.blocks.push(Block {
                name: slow_name,
                params: vec![],
                insts: slow_insts,
                inst_locs: slow_locs,
                term: Term::Br(BranchTarget {
                    block: cont_id,
                    args: vec![res_p],
                }),
                term_loc: alloc_loc,
                loop_hint: None,
                branch_hint: None,
            });
        }
        Some(alloc_fn) if null_ptr_vals.contains(&alloc_fn) => {
            emit_libc_call(
                func,
                malloc_target.unwrap(),
                vec![chunk_sz],
                Some(chunk),
                &mut slow_insts,
            );
            slow_insts.extend(build_slow_tail(chunk, chunk_sz));
            let slow_locs = vec![alloc_loc.clone(); slow_insts.len()];
            func.blocks.push(Block {
                name: slow_name,
                params: vec![],
                insts: slow_insts,
                inst_locs: slow_locs,
                term: Term::Br(BranchTarget {
                    block: cont_id,
                    args: vec![res_p],
                }),
                term_loc: alloc_loc,
                loop_hint: None,
                branch_hint: None,
            });
        }
        Some(alloc_fn) if func_addr_vals.contains(&alloc_fn) => {
            let aligned_sz =
                emit_custom_chunk_alloc(func, alloc_fn, chunk_sz, chunk, &mut slow_insts);
            slow_insts.extend(build_slow_tail(chunk, aligned_sz));
            let slow_locs = vec![alloc_loc.clone(); slow_insts.len()];
            func.blocks.push(Block {
                name: slow_name,
                params: vec![],
                insts: slow_insts,
                inst_locs: slow_locs,
                term: Term::Br(BranchTarget {
                    block: cont_id,
                    args: vec![res_p],
                }),
                term_loc: alloc_loc,
                loop_hint: None,
                branch_hint: None,
            });
        }
        Some(alloc_fn) => {
            // Dynamic allocator pointer: fall back to libc `malloc` if null at runtime.
            let libc_id = BlockId(slow_id.0 + 1);
            let custom_id = BlockId(slow_id.0 + 2);
            let merge_id = BlockId(slow_id.0 + 3);
            let libc_name = fresh_block_name(used_names, format!("reg{tag}_slow_libc"));
            let custom_name = fresh_block_name(used_names, format!("reg{tag}_slow_custom"));
            let merge_name = fresh_block_name(used_names, format!("reg{tag}_slow_merge"));

            let null_fn = func.alloc_value(Type::Ptr, None);
            let fn_is_null = func.alloc_value(Type::Bool, None);
            slow_insts.extend([
                Inst::IConst {
                    dst: null_fn,
                    ty: Type::Ptr,
                    value: 0,
                },
                Inst::Icmp {
                    dst: fn_is_null,
                    op: IcmpOp::Eq,
                    lhs: alloc_fn,
                    rhs: null_fn,
                },
            ]);
            let slow_locs = vec![alloc_loc.clone(); slow_insts.len()];
            func.blocks.push(Block {
                name: slow_name,
                params: vec![],
                insts: slow_insts,
                inst_locs: slow_locs,
                term: Term::BrIf {
                    cond: fn_is_null,
                    then_target: BranchTarget {
                        block: libc_id,
                        args: vec![],
                    },
                    else_target: BranchTarget {
                        block: custom_id,
                        args: vec![],
                    },
                },
                term_loc: alloc_loc.clone(),
                loop_hint: None,
                branch_hint: None,
            });

            let p_libc = func.alloc_value(Type::Ptr, None);
            let mut libc_insts = Vec::new();
            emit_libc_call(
                func,
                malloc_target.unwrap(),
                vec![chunk_sz],
                Some(p_libc),
                &mut libc_insts,
            );
            let libc_locs = vec![alloc_loc.clone(); libc_insts.len()];
            func.blocks.push(Block {
                name: libc_name,
                params: vec![],
                insts: libc_insts,
                inst_locs: libc_locs,
                term: Term::Br(BranchTarget {
                    block: merge_id,
                    args: vec![p_libc, chunk_sz],
                }),
                term_loc: alloc_loc.clone(),
                loop_hint: None,
                branch_hint: None,
            });

            let p_custom = func.alloc_value(Type::Ptr, None);
            let mut custom_insts = Vec::new();
            let aligned_sz =
                emit_custom_chunk_alloc(func, alloc_fn, chunk_sz, p_custom, &mut custom_insts);
            let custom_locs = vec![alloc_loc.clone(); custom_insts.len()];
            func.blocks.push(Block {
                name: custom_name,
                params: vec![],
                insts: custom_insts,
                inst_locs: custom_locs,
                term: Term::Br(BranchTarget {
                    block: merge_id,
                    args: vec![p_custom, aligned_sz],
                }),
                term_loc: alloc_loc.clone(),
                loop_hint: None,
                branch_hint: None,
            });

            let merged_sz = func.alloc_value(Type::U64, None);
            let merge_insts = build_slow_tail(chunk, merged_sz);
            let merge_locs = vec![alloc_loc.clone(); merge_insts.len()];
            func.blocks.push(Block {
                name: merge_name,
                params: vec![chunk, merged_sz],
                insts: merge_insts,
                inst_locs: merge_locs,
                term: Term::Br(BranchTarget {
                    block: cont_id,
                    args: vec![res_p],
                }),
                term_loc: alloc_loc,
                loop_hint: None,
                branch_hint: None,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_region_exit(
    func: &mut Function,
    used_names: &mut HashSet<String>,
    bi: usize,
    ii: usize,
    hdr: ValueId,
    deallocator: Option<ValueId>,
    func_addr_vals: &HashSet<ValueId>,
    null_ptr_vals: &HashSet<ValueId>,
    free_target: Option<&LibcTarget>,
    tag: u32,
) {
    let (after_insts, after_locs) = func.blocks[bi].split_off_insts(ii + 1);
    let exit_loc = func.blocks[bi].pop_inst().and_then(|(_, l)| l);
    let old_term = std::mem::replace(&mut func.blocks[bi].term, Term::Ret(Vec::new()));
    let old_term_loc = func.blocks[bi].term_loc.take();
    let old_loop_hint = func.blocks[bi].loop_hint.take();
    let old_branch_hint = func.blocks[bi].branch_hint.take();

    let cont_id = BlockId(func.blocks.len() as u32);
    let loop_id = BlockId(cont_id.0 + 1);
    let step_id = BlockId(cont_id.0 + 2);

    let cont_name = fresh_block_name(used_names, format!("reg_exit{tag}_cont"));
    let loop_name = fresh_block_name(used_names, format!("reg_exit{tag}_loop"));
    let step_name = fresh_block_name(used_names, format!("reg_exit{tag}_step"));

    let attrs = MemAttrs::new().with_align(8);
    let head = func.alloc_value(Type::Ptr, None);
    let null_p = func.alloc_value(Type::Ptr, None);
    for inst in [
        Inst::Load {
            dst: head,
            ty: Type::Ptr,
            addr: hdr,
            attrs,
        },
        Inst::IConst {
            dst: null_p,
            ty: Type::Ptr,
            value: 0,
        },
        Inst::Store {
            ty: Type::Ptr,
            addr: hdr,
            val: null_p,
            attrs,
        },
    ] {
        func.blocks[bi].push_inst(inst, exit_loc.clone());
    }
    func.blocks[bi].term = Term::Br(BranchTarget {
        block: loop_id,
        args: vec![head],
    });
    func.blocks[bi].term_loc = exit_loc.clone();

    func.blocks.push(Block {
        name: cont_name,
        params: vec![],
        insts: after_insts,
        inst_locs: after_locs,
        term: old_term,
        term_loc: old_term_loc,
        loop_hint: old_loop_hint,
        branch_hint: old_branch_hint,
    });

    let node = func.alloc_value(Type::Ptr, None);
    let is_null = func.alloc_value(Type::Bool, None);
    func.blocks.push(Block {
        name: loop_name,
        params: vec![node],
        insts: vec![Inst::Icmp {
            dst: is_null,
            op: IcmpOp::Eq,
            lhs: node,
            rhs: null_p,
        }],
        inst_locs: vec![exit_loc.clone()],
        term: Term::BrIf {
            cond: is_null,
            then_target: BranchTarget {
                block: cont_id,
                args: vec![],
            },
            else_target: BranchTarget {
                block: step_id,
                args: vec![],
            },
        },
        term_loc: exit_loc.clone(),
        loop_hint: None,
        branch_hint: None,
    });

    let prev = func.alloc_value(Type::Ptr, None);
    let mut step_insts = vec![Inst::Load {
        dst: prev,
        ty: Type::Ptr,
        addr: node,
        attrs,
    }];
    match deallocator {
        None => {
            emit_libc_call(
                func,
                free_target.unwrap(),
                vec![node],
                None,
                &mut step_insts,
            );
            let step_locs = vec![exit_loc.clone(); step_insts.len()];
            func.blocks.push(Block {
                name: step_name,
                params: vec![],
                insts: step_insts,
                inst_locs: step_locs,
                term: Term::Br(BranchTarget {
                    block: loop_id,
                    args: vec![prev],
                }),
                term_loc: exit_loc,
                loop_hint: None,
                branch_hint: None,
            });
        }
        Some(free_fn) if null_ptr_vals.contains(&free_fn) => {
            emit_libc_call(
                func,
                free_target.unwrap(),
                vec![node],
                None,
                &mut step_insts,
            );
            let step_locs = vec![exit_loc.clone(); step_insts.len()];
            func.blocks.push(Block {
                name: step_name,
                params: vec![],
                insts: step_insts,
                inst_locs: step_locs,
                term: Term::Br(BranchTarget {
                    block: loop_id,
                    args: vec![prev],
                }),
                term_loc: exit_loc,
                loop_hint: None,
                branch_hint: None,
            });
        }
        Some(free_fn) if func_addr_vals.contains(&free_fn) => {
            step_insts.push(Inst::CallIndirect {
                dsts: Vec::new(),
                callee_ptr: free_fn,
                param_tys: vec![Type::Ptr],
                param_attrs: Vec::new(),
                ret_tys: Vec::new(),
                args: vec![node],
            });
            let step_locs = vec![exit_loc.clone(); step_insts.len()];
            func.blocks.push(Block {
                name: step_name,
                params: vec![],
                insts: step_insts,
                inst_locs: step_locs,
                term: Term::Br(BranchTarget {
                    block: loop_id,
                    args: vec![prev],
                }),
                term_loc: exit_loc,
                loop_hint: None,
                branch_hint: None,
            });
        }
        Some(free_fn) => {
            // Dynamic deallocator pointer: fall back to libc `free` if null at runtime.
            let libc_id = BlockId(step_id.0 + 1);
            let custom_id = BlockId(step_id.0 + 2);
            let libc_name = fresh_block_name(used_names, format!("reg_exit{tag}_libc"));
            let custom_name = fresh_block_name(used_names, format!("reg_exit{tag}_custom"));

            let fn_is_null = func.alloc_value(Type::Bool, None);
            step_insts.push(Inst::Icmp {
                dst: fn_is_null,
                op: IcmpOp::Eq,
                lhs: free_fn,
                rhs: null_p,
            });
            let step_locs = vec![exit_loc.clone(); step_insts.len()];
            func.blocks.push(Block {
                name: step_name,
                params: vec![],
                insts: step_insts,
                inst_locs: step_locs,
                term: Term::BrIf {
                    cond: fn_is_null,
                    then_target: BranchTarget {
                        block: libc_id,
                        args: vec![],
                    },
                    else_target: BranchTarget {
                        block: custom_id,
                        args: vec![],
                    },
                },
                term_loc: exit_loc.clone(),
                loop_hint: None,
                branch_hint: None,
            });

            let mut libc_insts = Vec::new();
            emit_libc_call(
                func,
                free_target.unwrap(),
                vec![node],
                None,
                &mut libc_insts,
            );
            let libc_locs = vec![exit_loc.clone(); libc_insts.len()];
            func.blocks.push(Block {
                name: libc_name,
                params: vec![],
                insts: libc_insts,
                inst_locs: libc_locs,
                term: Term::Br(BranchTarget {
                    block: loop_id,
                    args: vec![prev],
                }),
                term_loc: exit_loc.clone(),
                loop_hint: None,
                branch_hint: None,
            });

            let custom_insts = vec![Inst::CallIndirect {
                dsts: Vec::new(),
                callee_ptr: free_fn,
                param_tys: vec![Type::Ptr],
                param_attrs: Vec::new(),
                ret_tys: Vec::new(),
                args: vec![node],
            }];
            let custom_locs = vec![exit_loc.clone()];
            func.blocks.push(Block {
                name: custom_name,
                params: vec![],
                insts: custom_insts,
                inst_locs: custom_locs,
                term: Term::Br(BranchTarget {
                    block: loop_id,
                    args: vec![prev],
                }),
                term_loc: exit_loc,
                loop_hint: None,
                branch_hint: None,
            });
        }
    }
}

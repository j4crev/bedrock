use std::collections::{HashMap, HashSet};

use bedrock_ir::{
    Block, BlockId, BranchTarget, Function, IcmpOp, Inst, IntBinOp, IntFlags, MemAttrs, Module,
    OverflowOp, Term, Type, ValueId,
};

use crate::{emit_libc_call, resolve_or_ensure_libc, LibcTarget};

const INLINE_STACK_BUF_BYTES: u32 = 1024;
const MIN_HEAP_CHUNK_BYTES: i64 = 4096;

/// Lowers verified lexical `region_enter` / `region_alloc` / `region_exit` instructions into
/// pure-IR O(1) bump-pointer arenas (1024-byte stack fast-path + chained libc `malloc`/`free`
/// overflow chunks, with zero hidden Bedrock runtime).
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

    let malloc_target = resolve_or_ensure_libc(module, "malloc", &[Type::U64], Type::Ptr);
    let free_target = resolve_or_ensure_libc(module, "free", &[Type::Ptr], Type::Void);

    for func in &mut module.functions {
        lower_regions_in_func(func, &malloc_target, &free_target);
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
    malloc_target: &LibcTarget,
    free_target: &LibcTarget,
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

    // 1. Rewrite every `RegionEnter { dst }` in place to initialize a 24-byte stack arena header
    //    `[chunk_head: ptr, cur: ptr, end: ptr]` backed initially by a 1024-byte stack fast-path buffer.
    let mut region_hdr_map: HashMap<ValueId, ValueId> = HashMap::new();
    for bi in 0..func.blocks.len() {
        let old = func.blocks[bi].take_insts_with_locs();
        let mut new_insts = Vec::with_capacity(old.len());
        let mut new_locs = Vec::with_capacity(old.len());
        for (inst, loc) in old {
            if let Inst::RegionEnter { dst } = inst {
                // Reuse `dst` as the `ptr` to the 24-byte arena header!
                func.value_types[dst.0 as usize] = Type::Ptr;
                region_hdr_map.insert(dst, dst);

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
    loop {
        let next = find_next_region_op(func);
        let Some((bi, ii, op)) = next else {
            break;
        };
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
                lower_region_alloc(
                    func,
                    &mut used_names,
                    bi,
                    ii,
                    dst,
                    hdr,
                    size,
                    align,
                    malloc_target,
                    tag,
                );
            }
            RegionOp::Exit { region } => {
                let hdr = *region_hdr_map.get(&region).unwrap_or(&region);
                lower_region_exit(func, &mut used_names, bi, ii, hdr, free_target, tag);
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

fn find_next_region_op(func: &Function) -> Option<(usize, usize, RegionOp)> {
    for (bi, b) in func.blocks.iter().enumerate() {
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
    malloc_target: &LibcTarget,
    tag: u32,
) {
    let (after_insts, after_locs) = func.blocks[bi].split_off_insts(ii + 1);
    let alloc_loc = func.blocks[bi].pop_inst().and_then(|(_, l)| l);
    let old_term = std::mem::replace(&mut func.blocks[bi].term, Term::Ret(Vec::new()));
    let old_term_loc = func.blocks[bi].term_loc.take();
    let old_loop_hint = func.blocks[bi].loop_hint.take();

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
        Inst::IntToPtr {
            dst: aligned_p,
            val: aligned_i,
        },
        Inst::IntToPtr {
            dst: next_p,
            val: next_i,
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

    // cont_block(dst): original trailing instructions & terminator
    func.blocks.push(Block {
        name: cont_name,
        params: vec![dst],
        insts: after_insts,
        inst_locs: after_locs,
        term: old_term,
        term_loc: old_term_loc,
        loop_hint: old_loop_hint,
    });

    // fast_block: store bumped cursor and jump to cont_block(aligned_p)
    func.blocks.push(Block {
        name: fast_name,
        params: vec![],
        insts: vec![Inst::Store {
            ty: Type::Ptr,
            addr: p_cur,
            val: next_p,
            attrs,
        }],
        inst_locs: vec![alloc_loc.clone()],
        term: Term::Br(BranchTarget {
            block: cont_id,
            args: vec![aligned_p],
        }),
        term_loc: alloc_loc.clone(),
        loop_hint: None,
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
    emit_libc_call(
        func,
        malloc_target,
        vec![chunk_sz],
        Some(chunk),
        &mut slow_insts,
    );
    slow_insts.extend([
        Inst::IConst {
            dst: null_p,
            ty: Type::Ptr,
            value: 0,
        },
        Inst::Icmp {
            dst: is_oom,
            op: IcmpOp::Eq,
            lhs: chunk,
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
            addr: chunk,
            val: old_head,
            attrs,
        },
        Inst::Store {
            ty: Type::Ptr,
            addr: hdr,
            val: chunk,
            attrs,
        },
        // Compute aligned payload pointer starting at chunk + 16
        Inst::PtrAdd {
            dst: data_raw,
            base: chunk,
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
        Inst::IntToPtr {
            dst: res_p,
            val: res_i,
        },
        Inst::PtrAdd {
            dst: res_next,
            base: res_p,
            offset: size,
            inbounds: true,
        },
        Inst::PtrAdd {
            dst: chunk_end,
            base: chunk,
            offset: chunk_sz,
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
    ]);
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
    });
}

fn lower_region_exit(
    func: &mut Function,
    used_names: &mut HashSet<String>,
    bi: usize,
    ii: usize,
    hdr: ValueId,
    free_target: &LibcTarget,
    tag: u32,
) {
    let (after_insts, after_locs) = func.blocks[bi].split_off_insts(ii + 1);
    let exit_loc = func.blocks[bi].pop_inst().and_then(|(_, l)| l);
    let old_term = std::mem::replace(&mut func.blocks[bi].term, Term::Ret(Vec::new()));
    let old_term_loc = func.blocks[bi].term_loc.take();
    let old_loop_hint = func.blocks[bi].loop_hint.take();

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
    });

    let prev = func.alloc_value(Type::Ptr, None);
    let mut step_insts = vec![Inst::Load {
        dst: prev,
        ty: Type::Ptr,
        addr: node,
        attrs,
    }];
    emit_libc_call(func, free_target, vec![node], None, &mut step_insts);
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
    });
}

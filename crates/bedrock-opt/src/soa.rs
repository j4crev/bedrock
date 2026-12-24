use std::collections::{BTreeSet, HashMap, HashSet};

use bedrock_ir::{
    Block, BlockId, BranchTarget, Callee, DataInit, DataRelocTarget, FnLinkage, IcmpOp, Inst,
    IntBinOp, IntFlags, MemAttrs, Module, SoaId, StreamElem, Term, Type, ValueId,
};

use crate::{emit_libc_call, resolve_or_ensure_libc};

const SOA_REGION_BASE: u32 = 1000;

fn existing_regions(module: &Module) -> HashSet<u32> {
    let mut used = HashSet::new();
    for func in &module.functions {
        for block in &func.blocks {
            for inst in &block.insts {
                if let Inst::Load { attrs, .. } | Inst::Store { attrs, .. } = inst {
                    if let Some(r) = attrs.alias_region {
                        used.insert(r);
                    }
                }
            }
        }
    }
    used
}

fn alloc_fresh_region(used: &mut HashSet<u32>, cursor: &mut u32) -> Option<u32> {
    let start = *cursor;
    loop {
        let cand = *cursor;
        *cursor = cursor.wrapping_add(1);
        if used.insert(cand) {
            return Some(cand);
        }
        if *cursor == start {
            return None;
        }
    }
}

/// Lowers high-level `soa` table operations (`soa_alloc`, `soa_free`, `soa_load`, `soa_store`)
/// into a single 64-byte-aligned contiguous allocation (header + 64-byte-aligned parallel columns)
/// backed by standard libc `aligned_alloc`/`free`, with:
/// 1. **Dead-column elimination:** fields that are never loaded anywhere are completely dropped
///    (zero allocation, zero stores; subsequent DCE also deletes dead value calculations).
/// 2. **Disjoint `AliasRegion` tagging:** every live column gets a unique alias region ID so
///    LLVM knows writes to column A never alias reads from column B.
pub fn lower_soa_module(module: &mut Module) {
    let has_soa_ops = module.functions.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.insts.iter().any(|i| {
                matches!(
                    i,
                    Inst::SoaAlloc { .. }
                        | Inst::SoaFree { .. }
                        | Inst::SoaLoad { .. }
                        | Inst::SoaStore { .. }
                        | Inst::StreamSoa { .. }
                )
            })
        })
    });

    if module.soas.is_empty() && !has_soa_ops {
        return;
    }

    // Defensively skip if any schema contains a non-sized field (e.g. unverified `Type::Region`).
    if module
        .soas
        .iter()
        .any(|s| s.fields.iter().any(|f| f.ty.byte_size().is_none()))
    {
        return;
    }

    // Step 1: Collect live (read) fields per SoA schema across the whole module.
    // If an SoA schema escapes across a module boundary (export/extern/indirect call/func_addr/memory/variadics),
    // mark all of its fields live so column layout stays ABI-consistent across modules.
    let mut live_sets: HashMap<SoaId, BTreeSet<u32>> = HashMap::new();
    let mut escaped_schemas: HashSet<SoaId> = HashSet::new();
    let mut addr_taken_funcs: HashSet<usize> = HashSet::new();
    for d in &module.data {
        for item in &d.items {
            if let DataInit::SymAddr {
                target: DataRelocTarget::Func(fid) | DataRelocTarget::TailFunc(fid),
                ..
            } = *item
            {
                addr_taken_funcs.insert(fid.0 as usize);
            }
        }
    }
    for func in &module.functions {
        for block in &func.blocks {
            for inst in &block.insts {
                match *inst {
                    Inst::FuncAddr {
                        callee: Callee::Func(fid),
                        ..
                    }
                    | Inst::TailFuncAddr { func: fid, .. } => {
                        addr_taken_funcs.insert(fid.0 as usize);
                    }
                    _ => {}
                }
            }
        }
    }
    for ext in &module.externs {
        for &ty in ext.params.iter().chain(ext.rets.iter()) {
            if let Type::Soa(sid) = ty {
                escaped_schemas.insert(sid);
            }
        }
    }
    for (fi, func) in module.functions.iter().enumerate() {
        if matches!(func.linkage, FnLinkage::Export | FnLinkage::LinkOnce)
            || addr_taken_funcs.contains(&fi)
        {
            for &p in &func.params {
                if let Some(Type::Soa(sid)) = func.value_type(p) {
                    escaped_schemas.insert(sid);
                }
            }
            for &ty in &func.rets {
                if let Type::Soa(sid) = ty {
                    escaped_schemas.insert(sid);
                }
            }
        }
        for block in &func.blocks {
            for inst in &block.insts {
                match inst {
                    Inst::SoaLoad { schema, field, .. } | Inst::StreamSoa { schema, field, .. } => {
                        live_sets.entry(*schema).or_default().insert(*field);
                    }
                    Inst::Load {
                        ty: Type::Soa(sid), ..
                    }
                    | Inst::Store {
                        ty: Type::Soa(sid), ..
                    } => {
                        escaped_schemas.insert(*sid);
                    }
                    Inst::Call {
                        callee: Callee::Extern(eid),
                        args,
                        ..
                    } => {
                        if module
                            .externs
                            .get(eid.0 as usize)
                            .is_some_and(|e| e.variadic)
                        {
                            for &a in args {
                                if let Some(Type::Soa(sid)) = func.value_type(a) {
                                    escaped_schemas.insert(sid);
                                }
                            }
                        }
                    }
                    Inst::CallIndirect {
                        param_tys, ret_tys, ..
                    } => {
                        for &ty in param_tys.iter().chain(ret_tys.iter()) {
                            if let Type::Soa(sid) = ty {
                                escaped_schemas.insert(sid);
                            }
                        }
                    }
                    _ => {}
                }
            }
            if let bedrock_ir::Term::TailCallIndirect {
                param_tys, ret_tys, ..
            } = &block.term
            {
                for &ty in param_tys.iter().chain(ret_tys.iter()) {
                    if let Type::Soa(sid) = ty {
                        escaped_schemas.insert(sid);
                    }
                }
            }
        }
    }
    for sid in escaped_schemas {
        if let Some(schema) = module.soas.get(sid.0 as usize) {
            let entry = live_sets.entry(sid).or_default();
            for fidx in 0..schema.fields.len() {
                entry.insert(fidx as u32);
            }
        }
    }

    // Map each live (SoaId, field) -> (header_slot_index, disjoint_alias_region_id), and assign
    // each schema's header pointer table its own disjoint alias_region so column writes cannot
    // alias header pointer loads in cross-function loops.
    let mut live_lists: HashMap<SoaId, Vec<u32>> = HashMap::new();
    let mut col_meta: HashMap<(SoaId, u32), (usize, Option<u32>)> = HashMap::new();
    let mut hdr_regions: HashMap<SoaId, Option<u32>> = HashMap::new();
    let mut used_regions = existing_regions(module);
    let mut region_cursor = SOA_REGION_BASE;

    for sid_idx in 0..module.soas.len() {
        let sid = SoaId(sid_idx as u32);
        let list: Vec<u32> = live_sets
            .get(&sid)
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        if !list.is_empty() {
            let hdr_rid = alloc_fresh_region(&mut used_regions, &mut region_cursor);
            hdr_regions.insert(sid, hdr_rid);
        }
        for (slot, &field_idx) in list.iter().enumerate() {
            let rid = alloc_fresh_region(&mut used_regions, &mut region_cursor);
            col_meta.insert((sid, field_idx), (slot, rid));
        }
        live_lists.insert(sid, list);
    }

    // Step 2: Classify allocator/deallocator values so statically non-null `func_addr` callbacks
    // avoid introducing any libc `aligned_alloc`/`free` extern declarations at all.
    let mut needs_libc_alloc = false;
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
                match inst {
                    Inst::SoaAlloc {
                        allocator: None, ..
                    } => needs_libc_alloc = true,
                    Inst::SoaAlloc {
                        allocator: Some(a), ..
                    } => {
                        if !func_addr_vals.contains(a) {
                            needs_libc_alloc = true;
                        }
                    }
                    Inst::SoaFree {
                        deallocator: None, ..
                    } => needs_libc_free = true,
                    Inst::SoaFree {
                        deallocator: Some(d),
                        ..
                    } if !func_addr_vals.contains(d) => needs_libc_free = true,
                    _ => {}
                }
            }
        }
    }
    let aligned_alloc_target = if needs_libc_alloc {
        Some(resolve_or_ensure_libc(
            module,
            "aligned_alloc",
            &[Type::U64, Type::U64],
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

    // Take ownership of SoA schemas directly instead of cloning and later clearing.
    let schemas = std::mem::take(&mut module.soas);

    // Step 3: Rewrite each function's SoA instructions into flat columnar pointer ops.
    for func in &mut module.functions {
        let mut local_cols: HashMap<(ValueId, u32), ValueId> = HashMap::new();
        let mut func_addr_vals: HashSet<ValueId> = HashSet::new();
        let mut null_ptr_vals: HashSet<ValueId> = HashSet::new();
        let mut used_block_names: HashSet<String> =
            func.blocks.iter().map(|b| b.name.clone()).collect();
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
        let mut split_tag = 0u32;
        let orig_block_count = func.blocks.len();

        for bi in 0..orig_block_count {
            let mut cur_bi = bi;
            let old = func.blocks[cur_bi].take_insts_with_locs();
            let mut new_insts = Vec::with_capacity(old.len());
            let mut new_locs = Vec::with_capacity(old.len());

            for (inst, loc) in old {
                let start_len = new_insts.len();
                match inst {
                    Inst::SoaAlloc {
                        dst,
                        schema,
                        count,
                        allocator,
                    } => {
                        let live = &live_lists[&schema];
                        let sdef = &schemas[schema.0 as usize];

                        // Single contiguous 64-byte-aligned block:
                        //   [0 .. hdr_bytes): column pointer header table (8B per live column)
                        //   [col_off_i ..):   each live column aligned to 64 bytes
                        let raw_hdr = live.len().max(1) * 8;
                        let hdr_bytes = ((raw_hdr + 63) & !63) as i64;
                        let mut total_bytes = func.alloc_value(Type::U64, None);
                        new_insts.push(Inst::IConst {
                            dst: total_bytes,
                            ty: Type::U64,
                            value: hdr_bytes as i128,
                        });
                        let c63 = func.alloc_value(Type::U64, None);
                        new_insts.push(Inst::IConst {
                            dst: c63,
                            ty: Type::U64,
                            value: 63,
                        });
                        let mask64 = func.alloc_value(Type::U64, None);
                        new_insts.push(Inst::IConst {
                            dst: mask64,
                            ty: Type::U64,
                            value: (!63i64) as i128,
                        });

                        let mut col_offsets: Vec<(usize, u32, ValueId)> =
                            Vec::with_capacity(live.len());
                        for (slot, &field_idx) in live.iter().enumerate() {
                            let fdef = &sdef.fields[field_idx as usize];
                            let elem_sz = fdef.ty.byte_size().unwrap() as i64;

                            // Ensure `count * elem_sz + 63` cannot overflow u64.
                            let max_count = func.alloc_value(Type::U64, None);
                            new_insts.push(Inst::IConst {
                                dst: max_count,
                                ty: Type::U64,
                                value: ((u64::MAX - 63) / elem_sz as u64) as i128,
                            });
                            let mul_ovf = func.alloc_value(Type::Bool, None);
                            new_insts.push(Inst::Icmp {
                                dst: mul_ovf,
                                op: IcmpOp::Ugt,
                                lhs: count,
                                rhs: max_count,
                            });
                            new_insts.push(Inst::TrapIf {
                                cond: mul_ovf,
                                message: "soa_alloc: column size overflow".into(),
                                loc: loc.clone(),
                            });

                            let col_bytes = if elem_sz == 1 {
                                count
                            } else {
                                let esz_v = func.alloc_value(Type::U64, None);
                                new_insts.push(Inst::IConst {
                                    dst: esz_v,
                                    ty: Type::U64,
                                    value: elem_sz as i128,
                                });
                                let bytes_v = func.alloc_value(Type::U64, None);
                                new_insts.push(Inst::IntBin {
                                    dst: bytes_v,
                                    op: IntBinOp::Mul,
                                    lhs: count,
                                    rhs: esz_v,
                                    flags: IntFlags::NONE,
                                });
                                bytes_v
                            };

                            let plus63 = func.alloc_value(Type::U64, None);
                            new_insts.push(Inst::IntBin {
                                dst: plus63,
                                op: IntBinOp::Add,
                                lhs: col_bytes,
                                rhs: c63,
                                flags: IntFlags::NONE,
                            });
                            let col_aligned = func.alloc_value(Type::U64, None);
                            new_insts.push(Inst::IntBin {
                                dst: col_aligned,
                                op: IntBinOp::And,
                                lhs: plus63,
                                rhs: mask64,
                                flags: IntFlags::NONE,
                            });

                            let col_off = total_bytes;
                            let next_total = func.alloc_value(Type::U64, None);
                            new_insts.push(Inst::IntBin {
                                dst: next_total,
                                op: IntBinOp::Add,
                                lhs: total_bytes,
                                rhs: col_aligned,
                                flags: IntFlags::NONE,
                            });
                            let add_ovf = func.alloc_value(Type::Bool, None);
                            new_insts.push(Inst::Icmp {
                                dst: add_ovf,
                                op: IcmpOp::Ult,
                                lhs: next_total,
                                rhs: total_bytes,
                            });
                            new_insts.push(Inst::TrapIf {
                                cond: add_ovf,
                                message: "soa_alloc: table size overflow".into(),
                                loc: loc.clone(),
                            });
                            total_bytes = next_total;
                            col_offsets.push((slot, field_idx, col_off));
                        }

                        let align64 = func.alloc_value(Type::U64, None);
                        new_insts.push(Inst::IConst {
                            dst: align64,
                            ty: Type::U64,
                            value: 64,
                        });
                        // Reuse `dst` as the lowered header/base pointer handle.
                        match allocator {
                            None => {
                                emit_libc_call(
                                    func,
                                    aligned_alloc_target.as_ref().unwrap(),
                                    vec![align64, total_bytes],
                                    Some(dst),
                                    &mut new_insts,
                                );
                            }
                            Some(alloc_fn) if null_ptr_vals.contains(&alloc_fn) => {
                                emit_libc_call(
                                    func,
                                    aligned_alloc_target.as_ref().unwrap(),
                                    vec![align64, total_bytes],
                                    Some(dst),
                                    &mut new_insts,
                                );
                            }
                            Some(alloc_fn) if func_addr_vals.contains(&alloc_fn) => {
                                new_insts.push(Inst::CallIndirect {
                                    dsts: vec![dst],
                                    callee_ptr: alloc_fn,
                                    param_tys: vec![Type::U64, Type::U64],
                                    param_attrs: Vec::new(),
                                    ret_tys: vec![Type::Ptr],
                                    args: vec![align64, total_bytes],
                                });
                            }
                            Some(alloc_fn) => {
                                // Dynamic allocator pointer: fall back to libc `aligned_alloc` if null.
                                let null_fn = func.alloc_value(Type::Ptr, None);
                                let fn_is_null = func.alloc_value(Type::Bool, None);
                                new_insts.push(Inst::IConst {
                                    dst: null_fn,
                                    ty: Type::Ptr,
                                    value: 0,
                                });
                                new_insts.push(Inst::Icmp {
                                    dst: fn_is_null,
                                    op: IcmpOp::Eq,
                                    lhs: alloc_fn,
                                    rhs: null_fn,
                                });
                                let added_pre = new_insts.len() - start_len;
                                new_locs
                                    .extend(std::iter::repeat_with(|| loc.clone()).take(added_pre));

                                let old_term = std::mem::replace(
                                    &mut func.blocks[cur_bi].term,
                                    Term::Ret(Vec::new()),
                                );
                                let old_term_loc = func.blocks[cur_bi].term_loc.take();
                                let old_loop_hint = func.blocks[cur_bi].loop_hint.take();
                                let old_branch_hint = func.blocks[cur_bi].branch_hint.take();
                                func.blocks[cur_bi].set_insts_with_locs(
                                    std::mem::take(&mut new_insts),
                                    std::mem::take(&mut new_locs),
                                );

                                let tag = split_tag;
                                split_tag += 1;
                                let libc_id = BlockId(func.blocks.len() as u32);
                                let custom_id = BlockId(libc_id.0 + 1);
                                let merge_id = BlockId(libc_id.0 + 2);
                                let libc_name = fresh_soa_block_name(
                                    &mut used_block_names,
                                    format!("soa_alloc{tag}_libc"),
                                );
                                let custom_name = fresh_soa_block_name(
                                    &mut used_block_names,
                                    format!("soa_alloc{tag}_custom"),
                                );
                                let merge_name = fresh_soa_block_name(
                                    &mut used_block_names,
                                    format!("soa_alloc{tag}_merge"),
                                );

                                func.blocks[cur_bi].term = Term::BrIf {
                                    cond: fn_is_null,
                                    then_target: BranchTarget {
                                        block: libc_id,
                                        args: vec![],
                                    },
                                    else_target: BranchTarget {
                                        block: custom_id,
                                        args: vec![],
                                    },
                                };
                                func.blocks[cur_bi].term_loc = loc.clone();

                                let p_libc = func.alloc_value(Type::Ptr, None);
                                let mut libc_insts = Vec::new();
                                emit_libc_call(
                                    func,
                                    aligned_alloc_target.as_ref().unwrap(),
                                    vec![align64, total_bytes],
                                    Some(p_libc),
                                    &mut libc_insts,
                                );
                                let libc_locs = vec![loc.clone(); libc_insts.len()];
                                func.blocks.push(Block {
                                    name: libc_name,
                                    params: vec![],
                                    insts: libc_insts,
                                    inst_locs: libc_locs,
                                    term: Term::Br(BranchTarget {
                                        block: merge_id,
                                        args: vec![p_libc],
                                    }),
                                    term_loc: loc.clone(),
                                    loop_hint: None,
                                    branch_hint: None,
                                });

                                let p_custom = func.alloc_value(Type::Ptr, None);
                                func.blocks.push(Block {
                                    name: custom_name,
                                    params: vec![],
                                    insts: vec![Inst::CallIndirect {
                                        dsts: vec![p_custom],
                                        callee_ptr: alloc_fn,
                                        param_tys: vec![Type::U64, Type::U64],
                                        param_attrs: Vec::new(),
                                        ret_tys: vec![Type::Ptr],
                                        args: vec![align64, total_bytes],
                                    }],
                                    inst_locs: vec![loc.clone()],
                                    term: Term::Br(BranchTarget {
                                        block: merge_id,
                                        args: vec![p_custom],
                                    }),
                                    term_loc: loc.clone(),
                                    loop_hint: None,
                                    branch_hint: None,
                                });

                                func.blocks.push(Block {
                                    name: merge_name,
                                    params: vec![dst],
                                    insts: Vec::new(),
                                    inst_locs: Vec::new(),
                                    term: old_term,
                                    term_loc: old_term_loc,
                                    loop_hint: old_loop_hint,
                                    branch_hint: old_branch_hint,
                                });
                                cur_bi = merge_id.0 as usize;
                            }
                        }
                        let post_split_start = new_insts.len();
                        let null_ptr = func.alloc_value(Type::Ptr, None);
                        new_insts.push(Inst::IConst {
                            dst: null_ptr,
                            ty: Type::Ptr,
                            value: 0,
                        });
                        let hdr_is_null = func.alloc_value(Type::Bool, None);
                        new_insts.push(Inst::Icmp {
                            dst: hdr_is_null,
                            op: IcmpOp::Eq,
                            lhs: dst,
                            rhs: null_ptr,
                        });
                        new_insts.push(Inst::TrapIf {
                            cond: hdr_is_null,
                            message: "soa_alloc: out of memory".into(),
                            loc: loc.clone(),
                        });

                        for (slot, field_idx, col_off) in col_offsets {
                            let fdef = &sdef.fields[field_idx as usize];
                            let col_ptr = func.alloc_value(
                                Type::Ptr,
                                Some(format!("soa_{}_{}", sdef.name, fdef.name)),
                            );
                            new_insts.push(Inst::PtrAdd {
                                dst: col_ptr,
                                base: dst,
                                offset: col_off,
                                inbounds: true,
                            });

                            // Store column base pointer into the header table for cross-function calls.
                            let slot_off = func.alloc_value(Type::U64, None);
                            new_insts.push(Inst::IConst {
                                dst: slot_off,
                                ty: Type::U64,
                                value: (slot * 8) as i128,
                            });
                            let hdr_slot = func.alloc_value(Type::Ptr, None);
                            new_insts.push(Inst::PtrAdd {
                                dst: hdr_slot,
                                base: dst,
                                offset: slot_off,
                                inbounds: true,
                            });
                            new_insts.push(Inst::Store {
                                ty: Type::Ptr,
                                addr: hdr_slot,
                                val: col_ptr,
                                attrs: MemAttrs {
                                    alias_region: hdr_regions.get(&schema).copied().flatten(),
                                    align: Some(8),
                                    ..MemAttrs::new()
                                },
                            });

                            local_cols.insert((dst, field_idx), col_ptr);
                        }
                        if new_locs.len() < new_insts.len() {
                            let need = new_insts.len() - new_locs.len();
                            new_locs.extend(std::iter::repeat_with(|| loc.clone()).take(need));
                        }
                        let _ = post_split_start;
                        continue;
                    }
                    Inst::SoaFree { table, deallocator } => match deallocator {
                        None => {
                            emit_libc_call(
                                func,
                                free_target.as_ref().unwrap(),
                                vec![table],
                                None,
                                &mut new_insts,
                            );
                        }
                        Some(free_fn) if null_ptr_vals.contains(&free_fn) => {
                            emit_libc_call(
                                func,
                                free_target.as_ref().unwrap(),
                                vec![table],
                                None,
                                &mut new_insts,
                            );
                        }
                        Some(free_fn) if func_addr_vals.contains(&free_fn) => {
                            new_insts.push(Inst::CallIndirect {
                                dsts: Vec::new(),
                                callee_ptr: free_fn,
                                param_tys: vec![Type::Ptr],
                                param_attrs: Vec::new(),
                                ret_tys: Vec::new(),
                                args: vec![table],
                            });
                        }
                        Some(free_fn) => {
                            let null_fn = func.alloc_value(Type::Ptr, None);
                            let fn_is_null = func.alloc_value(Type::Bool, None);
                            new_insts.push(Inst::IConst {
                                dst: null_fn,
                                ty: Type::Ptr,
                                value: 0,
                            });
                            new_insts.push(Inst::Icmp {
                                dst: fn_is_null,
                                op: IcmpOp::Eq,
                                lhs: free_fn,
                                rhs: null_fn,
                            });
                            let added_pre = new_insts.len() - start_len;
                            new_locs.extend(std::iter::repeat_with(|| loc.clone()).take(added_pre));

                            let old_term = std::mem::replace(
                                &mut func.blocks[cur_bi].term,
                                Term::Ret(Vec::new()),
                            );
                            let old_term_loc = func.blocks[cur_bi].term_loc.take();
                            let old_loop_hint = func.blocks[cur_bi].loop_hint.take();
                            let old_branch_hint = func.blocks[cur_bi].branch_hint.take();
                            func.blocks[cur_bi].set_insts_with_locs(
                                std::mem::take(&mut new_insts),
                                std::mem::take(&mut new_locs),
                            );

                            let tag = split_tag;
                            split_tag += 1;
                            let libc_id = BlockId(func.blocks.len() as u32);
                            let custom_id = BlockId(libc_id.0 + 1);
                            let cont_id = BlockId(libc_id.0 + 2);
                            let libc_name = fresh_soa_block_name(
                                &mut used_block_names,
                                format!("soa_free{tag}_libc"),
                            );
                            let custom_name = fresh_soa_block_name(
                                &mut used_block_names,
                                format!("soa_free{tag}_custom"),
                            );
                            let cont_name = fresh_soa_block_name(
                                &mut used_block_names,
                                format!("soa_free{tag}_cont"),
                            );

                            func.blocks[cur_bi].term = Term::BrIf {
                                cond: fn_is_null,
                                then_target: BranchTarget {
                                    block: libc_id,
                                    args: vec![],
                                },
                                else_target: BranchTarget {
                                    block: custom_id,
                                    args: vec![],
                                },
                            };
                            func.blocks[cur_bi].term_loc = loc.clone();

                            let mut libc_insts = Vec::new();
                            emit_libc_call(
                                func,
                                free_target.as_ref().unwrap(),
                                vec![table],
                                None,
                                &mut libc_insts,
                            );
                            let libc_locs = vec![loc.clone(); libc_insts.len()];
                            func.blocks.push(Block {
                                name: libc_name,
                                params: vec![],
                                insts: libc_insts,
                                inst_locs: libc_locs,
                                term: Term::Br(BranchTarget {
                                    block: cont_id,
                                    args: vec![],
                                }),
                                term_loc: loc.clone(),
                                loop_hint: None,
                                branch_hint: None,
                            });

                            func.blocks.push(Block {
                                name: custom_name,
                                params: vec![],
                                insts: vec![Inst::CallIndirect {
                                    dsts: Vec::new(),
                                    callee_ptr: free_fn,
                                    param_tys: vec![Type::Ptr],
                                    param_attrs: Vec::new(),
                                    ret_tys: Vec::new(),
                                    args: vec![table],
                                }],
                                inst_locs: vec![loc.clone()],
                                term: Term::Br(BranchTarget {
                                    block: cont_id,
                                    args: vec![],
                                }),
                                term_loc: loc.clone(),
                                loop_hint: None,
                                branch_hint: None,
                            });

                            func.blocks.push(Block {
                                name: cont_name,
                                params: vec![],
                                insts: Vec::new(),
                                inst_locs: Vec::new(),
                                term: old_term,
                                term_loc: old_term_loc,
                                loop_hint: old_loop_hint,
                                branch_hint: old_branch_hint,
                            });
                            cur_bi = cont_id.0 as usize;
                            continue;
                        }
                    },
                    Inst::SoaStore {
                        schema,
                        field,
                        table,
                        index,
                        val,
                    } => {
                        let Some(&(slot, region_id)) = col_meta.get(&(schema, field)) else {
                            // Dead-column elimination: field is never read anywhere!
                            continue;
                        };
                        let fty = schemas[schema.0 as usize].fields[field as usize].ty;
                        let elem_sz = fty.byte_size().unwrap() as i64;

                        let hdr_rid = hdr_regions.get(&schema).copied().flatten();
                        let col_ptr = resolve_col_ptr(
                            func,
                            &local_cols,
                            table,
                            field,
                            slot,
                            hdr_rid,
                            &mut new_insts,
                        );
                        let addr = emit_elem_addr(func, col_ptr, index, elem_sz, &mut new_insts);
                        new_insts.push(Inst::Store {
                            ty: fty,
                            addr,
                            val,
                            attrs: MemAttrs {
                                alias_region: region_id,
                                align: fty.byte_size(),
                                ..MemAttrs::new()
                            },
                        });
                    }
                    Inst::SoaLoad {
                        dst,
                        schema,
                        field,
                        table,
                        index,
                    } => {
                        let &(slot, region_id) = col_meta
                            .get(&(schema, field))
                            .expect("loaded SoA field must be marked live");
                        let fty = schemas[schema.0 as usize].fields[field as usize].ty;
                        let elem_sz = fty.byte_size().unwrap() as i64;

                        let hdr_rid = hdr_regions.get(&schema).copied().flatten();
                        let col_ptr = resolve_col_ptr(
                            func,
                            &local_cols,
                            table,
                            field,
                            slot,
                            hdr_rid,
                            &mut new_insts,
                        );
                        let addr = emit_elem_addr(func, col_ptr, index, elem_sz, &mut new_insts);
                        new_insts.push(Inst::Load {
                            dst,
                            ty: fty,
                            addr,
                            attrs: MemAttrs {
                                alias_region: region_id,
                                align: fty.byte_size(),
                                ..MemAttrs::new()
                            },
                        });
                    }
                    Inst::StreamSoa {
                        dst,
                        schema,
                        field,
                        table,
                        len,
                    } => {
                        let &(slot, region_id) = col_meta
                            .get(&(schema, field))
                            .expect("streamed SoA field must be marked live");
                        let fty = schemas[schema.0 as usize].fields[field as usize].ty;
                        let elem = StreamElem::from_type(fty)
                            .expect("verified StreamSoa field must be streamable");
                        let hdr_rid = hdr_regions.get(&schema).copied().flatten();
                        let col_ptr = resolve_col_ptr(
                            func,
                            &local_cols,
                            table,
                            field,
                            slot,
                            hdr_rid,
                            &mut new_insts,
                        );
                        new_insts.push(Inst::StreamSlice {
                            dst,
                            elem,
                            base: col_ptr,
                            len,
                            alias_region: region_id,
                            align: Some(64),
                        });
                    }
                    mut other => {
                        match &mut other {
                            Inst::Load { ty, .. } | Inst::Store { ty, .. } => {
                                if matches!(ty, Type::Soa(_)) {
                                    *ty = Type::Ptr;
                                }
                            }
                            Inst::CallIndirect {
                                param_tys, ret_tys, ..
                            } => {
                                for ty in param_tys.iter_mut().chain(ret_tys.iter_mut()) {
                                    if matches!(ty, Type::Soa(_)) {
                                        *ty = Type::Ptr;
                                    }
                                }
                            }
                            _ => {}
                        }
                        new_insts.push(other);
                    }
                }
                let added = new_insts.len() - start_len;
                new_locs.extend(std::iter::repeat_with(|| loc.clone()).take(added));
            }

            func.blocks[cur_bi].set_insts_with_locs(new_insts, new_locs);
            if let bedrock_ir::Term::TailCallIndirect {
                param_tys, ret_tys, ..
            } = &mut func.blocks[cur_bi].term
            {
                for ty in param_tys.iter_mut().chain(ret_tys.iter_mut()) {
                    if matches!(ty, Type::Soa(_)) {
                        *ty = Type::Ptr;
                    }
                }
            }
        }

        // Rewrite all `Type::Soa(_)` types in this function to `Type::Ptr`.
        for ty in &mut func.value_types {
            if matches!(ty, Type::Soa(_)) {
                *ty = Type::Ptr;
            }
        }
        for ty in &mut func.rets {
            if matches!(ty, Type::Soa(_)) {
                *ty = Type::Ptr;
            }
        }
    }

    for ext in &mut module.externs {
        for ty in &mut ext.params {
            if matches!(ty, Type::Soa(_)) {
                *ty = Type::Ptr;
            }
        }
        for ty in &mut ext.rets {
            if matches!(ty, Type::Soa(_)) {
                *ty = Type::Ptr;
            }
        }
    }

    // All SoA schemas were taken via `std::mem::take` and lowered into flat Low IR.
}

fn resolve_col_ptr(
    func: &mut bedrock_ir::Function,
    local_cols: &HashMap<(ValueId, u32), ValueId>,
    table: ValueId,
    field: u32,
    slot: usize,
    hdr_region: Option<u32>,
    out: &mut Vec<Inst>,
) -> ValueId {
    if let Some(&ptr) = local_cols.get(&(table, field)) {
        return ptr;
    }
    let off = func.alloc_value(Type::U64, None);
    out.push(Inst::IConst {
        dst: off,
        ty: Type::U64,
        value: (slot * 8) as i128,
    });
    let hdr_slot = func.alloc_value(Type::Ptr, None);
    out.push(Inst::PtrAdd {
        dst: hdr_slot,
        base: table,
        offset: off,
        inbounds: true,
    });
    let col_ptr = func.alloc_value(Type::Ptr, None);
    out.push(Inst::Load {
        dst: col_ptr,
        ty: Type::Ptr,
        addr: hdr_slot,
        attrs: MemAttrs {
            alias_region: hdr_region,
            align: Some(8),
            ..MemAttrs::new()
        },
    });
    col_ptr
}

fn emit_elem_addr(
    func: &mut bedrock_ir::Function,
    col_ptr: ValueId,
    index: ValueId,
    elem_sz: i64,
    out: &mut Vec<Inst>,
) -> ValueId {
    let byte_off = if elem_sz == 1 {
        index
    } else {
        let stride = func.alloc_value(Type::U64, None);
        out.push(Inst::IConst {
            dst: stride,
            ty: Type::U64,
            value: elem_sz as i128,
        });
        let prod = func.alloc_value(Type::U64, None);
        out.push(Inst::IntBin {
            dst: prod,
            op: IntBinOp::Mul,
            lhs: index,
            rhs: stride,
            flags: IntFlags::NUW,
        });
        prod
    };
    let addr = func.alloc_value(Type::Ptr, None);
    out.push(Inst::PtrAdd {
        dst: addr,
        base: col_ptr,
        offset: byte_off,
        inbounds: true,
    });
    addr
}

fn fresh_soa_block_name(used: &mut HashSet<String>, base: String) -> String {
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

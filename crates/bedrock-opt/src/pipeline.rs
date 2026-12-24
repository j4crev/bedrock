use std::collections::{HashMap, HashSet};

use bedrock_ir::{
    Block, BlockId, BranchTarget, Callee, FastMathFlags, FcmpOp, FuncId, Function, IcmpOp, Inst,
    IntBinOp, IntFlags, LoopHint, MemAttrs, Module, SoaId, StreamElem, Term, Type, UnrollHint,
    ValueId,
};

#[derive(Clone, Debug)]
enum Source {
    Slice {
        elem: StreamElem,
        base: ValueId,
        len: ValueId,
        alias_region: Option<u32>,
        align: Option<u32>,
    },
    Soa {
        schema: SoaId,
        field: u32,
        elem: StreamElem,
        table: ValueId,
        len: ValueId,
    },
    Range {
        start: ValueId,
        end: ValueId,
    },
}

#[derive(Clone, Debug)]
enum Stage {
    Map { func: FuncId, env: Vec<ValueId> },
    Filter { pred: FuncId, env: Vec<ValueId> },
}

#[derive(Clone, Debug)]
enum Sink {
    Reduce {
        init: ValueId,
        func: FuncId,
        env: Vec<ValueId>,
    },
    CountEq {
        needle: ValueId,
    },
    FindEq {
        needle: ValueId,
    },
    FindAny {
        needles: Vec<ValueId>,
    },
}

/// Fuses all declarative `stream_*` pipelines into single zero-allocation loops:
/// - **Auto-SIMD 64B widened count:** `stream_slice u8|i8` (and lowered `stream_soa`) + `stream_count_eq`
///   lowers into a 64-byte/iter (`v64u8`) + 16-byte + scalar tail SIMD loop.
/// - **Auto-SIMD widened find + `ctz`:** `stream_slice`/`stream_soa` of integer/pointer scalars +
///   `stream_find_eq` lowers into a 128B/64B OR-skip SIMD loop (`2×v64u8`, `4×v8u16`, `2×v16i32`,
///   or `4×v2i64`) + narrow vector remainder + `ctz` + scalar tail.
/// - **Zero-buffer fusion & pure stage inlining:** arbitrary chains of `filter`/`map` fuse into
///   one tight loop with single-block helpers inlined directly.
pub fn lower_pipelines_module(module: &mut Module) {
    let mut referenced_stage_fns: HashSet<FuncId> = HashSet::new();
    let mut has_streams = false;
    for f in &module.functions {
        for b in &f.blocks {
            for i in &b.insts {
                match *i {
                    Inst::StreamSlice { .. }
                    | Inst::StreamSoa { .. }
                    | Inst::StreamRange { .. }
                    | Inst::StreamCountEq { .. }
                    | Inst::StreamFindEq { .. }
                    | Inst::StreamFindAny { .. } => {
                        has_streams = true;
                    }
                    Inst::StreamMap { func, .. } | Inst::StreamReduce { func, .. } => {
                        has_streams = true;
                        referenced_stage_fns.insert(func);
                    }
                    Inst::StreamFilter { pred, .. } => {
                        has_streams = true;
                        referenced_stage_fns.insert(pred);
                    }
                    _ => {}
                }
            }
        }
    }

    if !has_streams {
        return;
    }

    let fn_ret_singles: Vec<Type> = module.functions.iter().map(Function::ret_single).collect();
    let inline_snapshots: HashMap<FuncId, Function> = referenced_stage_fns
        .into_iter()
        .filter_map(|fid| {
            let f = module.functions.get(fid.0 as usize)?;
            if crate::inline::can_inline_single_block(f, 64) {
                Some((fid, f.clone()))
            } else {
                None
            }
        })
        .collect();

    for fi in 0..module.functions.len() {
        let func = &mut module.functions[fi];
        lower_pipelines_in_func(func, &inline_snapshots, &fn_ret_singles);
    }
}

fn fresh_block_name(used: &mut HashSet<String>, base: String) -> String {
    if used.insert(base.clone()) {
        return base;
    }
    let mut suffix = 0u32;
    loop {
        let cand = format!("{base}_{suffix}");
        if used.insert(cand.clone()) {
            return cand;
        }
        suffix += 1;
    }
}

fn lower_pipelines_in_func(
    func: &mut Function,
    inline_snapshots: &HashMap<FuncId, Function>,
    fn_ret_singles: &[Type],
) {
    let mut stream_defs: HashMap<ValueId, (Inst, Type)> = HashMap::new();
    let mut used_block_names: HashSet<String> =
        func.blocks.iter().map(|b| b.name.clone()).collect();
    for block in &func.blocks {
        for inst in &block.insts {
            if matches!(
                inst,
                Inst::StreamSlice { .. }
                    | Inst::StreamSoa { .. }
                    | Inst::StreamRange { .. }
                    | Inst::StreamMap { .. }
                    | Inst::StreamFilter { .. }
            ) {
                if let Some(d) = inst.result() {
                    let ty = func.value_type(d).unwrap();
                    stream_defs.insert(d, (inst.clone(), ty));
                }
            }
        }
    }

    let mut pipe_counter = 0u32;
    let mut search_bi = 0usize;
    loop {
        let found = find_next_sink(func, search_bi);
        let Some((bi, ii, dst, stream_val, sink)) = found else {
            break;
        };
        search_bi = bi;

        let Some((source, stages)) = trace_pipeline(stream_val, &stream_defs) else {
            // Skip malformed/non-local stream rather than panicking; verifier handles legality.
            search_bi = bi + 1;
            continue;
        };

        let tag = pipe_counter;
        pipe_counter += 1;

        // Fast path 1: raw `stream_slice u8|i8` + `stream_count_eq` -> pure-IR 64B + 16B + scalar SIMD loop!
        if stages.is_empty() {
            if let (
                Source::Slice {
                    elem: elem @ (StreamElem::U8 | StreamElem::I8),
                    base,
                    len,
                    alias_region,
                    align,
                },
                Sink::CountEq { needle },
            ) = (&source, &sink)
            {
                lower_auto_simd_count_u8_widened(
                    func,
                    &mut used_block_names,
                    bi,
                    ii,
                    dst,
                    *base,
                    *len,
                    *needle,
                    *elem == StreamElem::I8,
                    *alias_region,
                    *align,
                    tag,
                );
                continue;
            }
            // Fast path 2: raw `stream_slice` of integer/ptr scalars + `stream_find_eq` / `stream_find_any`
            // -> pure-IR widened OR-skip SIMD + `ctz` + scalar tail!
            if let (
                Source::Slice {
                    elem,
                    base,
                    len,
                    alias_region,
                    align,
                },
                Sink::FindEq { needle },
            ) = (&source, &sink)
            {
                if let Some(spec) = FindSimdSpec::for_elem(*elem) {
                    lower_auto_simd_find_typed(
                        func,
                        &mut used_block_names,
                        bi,
                        ii,
                        dst,
                        *base,
                        *len,
                        &[*needle],
                        spec,
                        *alias_region,
                        *align,
                        tag,
                    );
                    continue;
                }
            }
            if let (
                Source::Slice {
                    elem,
                    base,
                    len,
                    alias_region,
                    align,
                },
                Sink::FindAny { needles },
            ) = (&source, &sink)
            {
                if let Some(spec) = FindSimdSpec::for_elem(*elem) {
                    lower_auto_simd_find_typed(
                        func,
                        &mut used_block_names,
                        bi,
                        ii,
                        dst,
                        *base,
                        *len,
                        needles,
                        spec,
                        *alias_region,
                        *align,
                        tag,
                    );
                    continue;
                }
            }
        }

        lower_fused_loop(
            func,
            &mut used_block_names,
            inline_snapshots,
            fn_ret_singles,
            bi,
            ii,
            dst,
            source,
            &stages,
            sink,
            tag,
        );
    }

    for block in &mut func.blocks {
        let keep: Vec<bool> = block
            .insts
            .iter()
            .map(|inst| {
                !matches!(
                    inst,
                    Inst::StreamSlice { .. }
                        | Inst::StreamSoa { .. }
                        | Inst::StreamRange { .. }
                        | Inst::StreamMap { .. }
                        | Inst::StreamFilter { .. }
                )
            })
            .collect();
        block.retain_insts(&keep);
    }
    for ty in &mut func.value_types {
        if matches!(ty, Type::Stream(_)) {
            *ty = Type::Void;
        }
    }
}

fn find_next_sink(
    func: &Function,
    start_bi: usize,
) -> Option<(usize, usize, ValueId, ValueId, Sink)> {
    for (bi, block) in func.blocks.iter().enumerate().skip(start_bi) {
        for (ii, inst) in block.insts.iter().enumerate() {
            match inst {
                Inst::StreamReduce {
                    dst,
                    stream,
                    init,
                    func: step_fn,
                    env,
                } => {
                    return Some((
                        bi,
                        ii,
                        *dst,
                        *stream,
                        Sink::Reduce {
                            init: *init,
                            func: *step_fn,
                            env: env.clone(),
                        },
                    ))
                }
                Inst::StreamCountEq {
                    dst,
                    stream,
                    needle,
                } => return Some((bi, ii, *dst, *stream, Sink::CountEq { needle: *needle })),
                Inst::StreamFindEq {
                    dst,
                    stream,
                    needle,
                } => return Some((bi, ii, *dst, *stream, Sink::FindEq { needle: *needle })),
                Inst::StreamFindAny {
                    dst,
                    stream,
                    needles,
                } => {
                    return Some((
                        bi,
                        ii,
                        *dst,
                        *stream,
                        Sink::FindAny {
                            needles: needles.clone(),
                        },
                    ))
                }
                _ => {}
            }
        }
    }
    None
}

fn trace_pipeline(
    mut cur: ValueId,
    stream_defs: &HashMap<ValueId, (Inst, Type)>,
) -> Option<(Source, Vec<Stage>)> {
    let mut stages = Vec::new();
    let mut visited = HashSet::new();
    loop {
        if !visited.insert(cur) {
            return None;
        }
        let (def, ty) = stream_defs.get(&cur)?;
        match def {
            Inst::StreamSlice {
                elem,
                base,
                len,
                alias_region,
                align,
                ..
            } => {
                stages.reverse();
                return Some((
                    Source::Slice {
                        elem: *elem,
                        base: *base,
                        len: *len,
                        alias_region: *alias_region,
                        align: *align,
                    },
                    stages,
                ));
            }
            Inst::StreamSoa {
                schema,
                field,
                table,
                len,
                ..
            } => {
                let Type::Stream(elem) = *ty else {
                    return None;
                };
                stages.reverse();
                return Some((
                    Source::Soa {
                        schema: *schema,
                        field: *field,
                        elem,
                        table: *table,
                        len: *len,
                    },
                    stages,
                ));
            }
            Inst::StreamRange { start, end, .. } => {
                stages.reverse();
                return Some((
                    Source::Range {
                        start: *start,
                        end: *end,
                    },
                    stages,
                ));
            }
            Inst::StreamMap {
                stream, func, env, ..
            } => {
                stages.push(Stage::Map {
                    func: *func,
                    env: env.clone(),
                });
                cur = *stream;
            }
            Inst::StreamFilter {
                stream, pred, env, ..
            } => {
                stages.push(Stage::Filter {
                    pred: *pred,
                    env: env.clone(),
                });
                cur = *stream;
            }
            _ => return None,
        }
    }
}

fn split_block_at_sink(
    func: &mut Function,
    used_block_names: &mut HashSet<String>,
    bi: usize,
    ii: usize,
    sink_dst: ValueId,
    tag: u32,
) -> (BlockId, Option<bedrock_ir::SourceLoc>) {
    let (after_insts, after_locs) = func.blocks[bi].split_off_insts(ii + 1);
    let sink_loc = func.blocks[bi].pop_inst().and_then(|(_, l)| l);
    let old_term = std::mem::replace(&mut func.blocks[bi].term, Term::Ret(Vec::new()));
    let old_term_loc = func.blocks[bi].term_loc.take();
    let old_loop_hint = func.blocks[bi].loop_hint.take();
    let old_branch_hint = func.blocks[bi].branch_hint.take();

    let cont_id = BlockId(func.blocks.len() as u32);
    let cont_name = fresh_block_name(used_block_names, format!("pipe{tag}_cont"));
    func.blocks.push(Block {
        name: cont_name,
        params: vec![sink_dst],
        insts: after_insts,
        inst_locs: after_locs,
        term: old_term,
        term_loc: old_term_loc,
        loop_hint: old_loop_hint,
        branch_hint: old_branch_hint,
    });
    (cont_id, sink_loc)
}

fn attach_sink_loc_to_new_blocks(
    func: &mut Function,
    pre_bi: usize,
    first_new_block: usize,
    sink_loc: &Option<bedrock_ir::SourceLoc>,
) {
    let Some(loc) = sink_loc else {
        return;
    };
    if func.blocks[pre_bi].term_loc.is_none() {
        func.blocks[pre_bi].term_loc = Some(loc.clone());
    }
    for blk in &mut func.blocks[first_new_block..] {
        if blk.inst_locs.is_empty() && !blk.insts.is_empty() {
            blk.inst_locs = vec![Some(loc.clone()); blk.insts.len()];
        }
        if blk.term_loc.is_none() {
            blk.term_loc = Some(loc.clone());
        }
    }
}

/// Clamps a slice base alignment to a loop step size (both powers of two) so element-stepped
/// or vector-stepped loads never claim an alignment stricter than the loop stride guarantees.
fn step_load_attrs(
    alias_region: Option<u32>,
    base_align: Option<u32>,
    step_bytes: u32,
) -> MemAttrs {
    let align = base_align.map(|a| a.min(step_bytes)).filter(|&a| a > 1);
    MemAttrs {
        alias_region,
        align,
        ..MemAttrs::new()
    }
}

/// Pure-IR widened 64-byte/iter (`v64u8`) + 16-byte + scalar tail auto-SIMD byte counter.
#[allow(clippy::too_many_arguments)]
fn lower_auto_simd_count_u8_widened(
    func: &mut Function,
    used_block_names: &mut HashSet<String>,
    bi: usize,
    ii: usize,
    dst: ValueId,
    base: ValueId,
    len: ValueId,
    needle: ValueId,
    cast_from_i8: bool,
    alias_region: Option<u32>,
    base_align: Option<u32>,
    tag: u32,
) {
    let (cont_id, sink_loc) = split_block_at_sink(func, used_block_names, bi, ii, dst, tag);
    let first_new_block = func.blocks.len();

    let needle_u8 = if cast_from_i8 {
        let v = func.alloc_value(Type::U8, None);
        func.blocks[bi].insts.push(Inst::Bitcast {
            dst: v,
            ty: Type::U8,
            val: needle,
        });
        v
    } else {
        needle
    };

    let zero = func.alloc_value(Type::U64, None);
    let one = func.alloc_value(Type::U64, None);
    let sixteen = func.alloc_value(Type::U64, None);
    let sixtyfour = func.alloc_value(Type::U64, None);
    let c128 = func.alloc_value(Type::U64, None);
    let c192 = func.alloc_value(Type::U64, None);
    let c256 = func.alloc_value(Type::U64, None);
    let has_256 = func.alloc_value(Type::Bool, None);
    let vneedle64 = func.alloc_value(Type::V64U8, None);
    let vneedle16 = func.alloc_value(Type::V16U8, None);

    let mut next_bid = func.blocks.len() as u32;
    let mut alloc_bid = || {
        let id = BlockId(next_bid);
        next_bid += 1;
        id
    };
    let w256_prep_id = alloc_bid();
    let w256_loop_id = alloc_bid();
    let w256_body_id = alloc_bid();
    let w64_loop_id = alloc_bid();
    let w64_body_id = alloc_bid();
    let v16_loop_id = alloc_bid();
    let v16_body_id = alloc_bid();
    let tail_loop_id = alloc_bid();
    let tail_body_id = alloc_bid();

    func.blocks[bi].insts.extend([
        Inst::IConst {
            dst: zero,
            ty: Type::U64,
            value: 0,
        },
        Inst::IConst {
            dst: one,
            ty: Type::U64,
            value: 1,
        },
        Inst::IConst {
            dst: sixteen,
            ty: Type::U64,
            value: 16,
        },
        Inst::IConst {
            dst: sixtyfour,
            ty: Type::U64,
            value: 64,
        },
        Inst::IConst {
            dst: c128,
            ty: Type::U64,
            value: 128,
        },
        Inst::IConst {
            dst: c192,
            ty: Type::U64,
            value: 192,
        },
        Inst::IConst {
            dst: c256,
            ty: Type::U64,
            value: 256,
        },
        Inst::VSplat {
            dst: vneedle64,
            ty: Type::V64U8,
            val: needle_u8,
        },
        Inst::VSplat {
            dst: vneedle16,
            ty: Type::V16U8,
            val: needle_u8,
        },
        Inst::Icmp {
            dst: has_256,
            op: IcmpOp::Uge,
            lhs: len,
            rhs: c256,
        },
    ]);
    func.blocks[bi].normalize_inst_locs();
    func.blocks[bi].term = Term::BrIf {
        cond: has_256,
        then_target: BranchTarget {
            block: w256_prep_id,
            args: vec![],
        },
        else_target: BranchTarget {
            block: w64_loop_id,
            args: vec![zero, zero],
        },
    };

    let load_attrs_64 = step_load_attrs(alias_region, base_align, 64);
    let load_attrs_16 = step_load_attrs(alias_region, base_align, 16);
    let load_attrs_1 = step_load_attrs(alias_region, base_align, 1);

    // w256_prep: `len >= 256` guaranteed, so `limit_256 = len - 256` never underflows.
    let limit_256 = func.alloc_value(Type::U64, None);
    let w256_prep_name = fresh_block_name(used_block_names, format!("pipe{tag}_w256_prep"));
    func.blocks.push(Block::with_parts(
        w256_prep_name,
        vec![],
        vec![Inst::IntBin {
            dst: limit_256,
            op: IntBinOp::Sub,
            lhs: len,
            rhs: c256,
            flags: IntFlags::NUW,
        }],
        Term::Br(BranchTarget {
            block: w256_loop_id,
            args: vec![zero, zero],
        }),
    ));

    // w256_loop(w256i, w256h): overflow-safe `w256i <= len - 256`
    let w256i = func.alloc_value(Type::U64, None);
    let w256h = func.alloc_value(Type::U64, None);
    let in_w256 = func.alloc_value(Type::Bool, None);
    let w256_loop_name = fresh_block_name(used_block_names, format!("pipe{tag}_w256_loop"));
    func.blocks.push(Block::with_parts(
        w256_loop_name,
        vec![w256i, w256h],
        vec![Inst::Icmp {
            dst: in_w256,
            op: IcmpOp::Ule,
            lhs: w256i,
            rhs: limit_256,
        }],
        Term::BrIf {
            cond: in_w256,
            then_target: BranchTarget {
                block: w256_body_id,
                args: vec![],
            },
            else_target: BranchTarget {
                block: w64_loop_id,
                args: vec![w256i, w256h],
            },
        },
    ));

    // w256_body: 4× independent 64B `v64u8` -> `vbitmask` -> `popcnt` with balanced tree sum.
    let qp0 = func.alloc_value(Type::Ptr, None);
    let qp1 = func.alloc_value(Type::Ptr, None);
    let qp2 = func.alloc_value(Type::Ptr, None);
    let qp3 = func.alloc_value(Type::Ptr, None);
    let qv0 = func.alloc_value(Type::V64U8, None);
    let qv1 = func.alloc_value(Type::V64U8, None);
    let qv2 = func.alloc_value(Type::V64U8, None);
    let qv3 = func.alloc_value(Type::V64U8, None);
    let qc0 = func.alloc_value(Type::V64U8, None);
    let qc1 = func.alloc_value(Type::V64U8, None);
    let qc2 = func.alloc_value(Type::V64U8, None);
    let qc3 = func.alloc_value(Type::V64U8, None);
    let qm0 = func.alloc_value(Type::U64, None);
    let qm1 = func.alloc_value(Type::U64, None);
    let qm2 = func.alloc_value(Type::U64, None);
    let qm3 = func.alloc_value(Type::U64, None);
    let qpc0 = func.alloc_value(Type::U64, None);
    let qpc1 = func.alloc_value(Type::U64, None);
    let qpc2 = func.alloc_value(Type::U64, None);
    let qpc3 = func.alloc_value(Type::U64, None);
    let qs01 = func.alloc_value(Type::U64, None);
    let qs23 = func.alloc_value(Type::U64, None);
    let qsall = func.alloc_value(Type::U64, None);
    let w256h_next = func.alloc_value(Type::U64, None);
    let w256i_next = func.alloc_value(Type::U64, None);
    let w256_body_name = fresh_block_name(used_block_names, format!("pipe{tag}_w256_body"));
    let mut w256_body = Block::with_parts(
        w256_body_name,
        vec![],
        vec![
            Inst::PtrAdd {
                dst: qp0,
                base,
                offset: w256i,
                inbounds: true,
            },
            Inst::PtrAdd {
                dst: qp1,
                base: qp0,
                offset: sixtyfour,
                inbounds: true,
            },
            Inst::PtrAdd {
                dst: qp2,
                base: qp0,
                offset: c128,
                inbounds: true,
            },
            Inst::PtrAdd {
                dst: qp3,
                base: qp0,
                offset: c192,
                inbounds: true,
            },
            Inst::Load {
                dst: qv0,
                ty: Type::V64U8,
                addr: qp0,
                attrs: load_attrs_64,
            },
            Inst::Load {
                dst: qv1,
                ty: Type::V64U8,
                addr: qp1,
                attrs: load_attrs_64,
            },
            Inst::Load {
                dst: qv2,
                ty: Type::V64U8,
                addr: qp2,
                attrs: load_attrs_64,
            },
            Inst::Load {
                dst: qv3,
                ty: Type::V64U8,
                addr: qp3,
                attrs: load_attrs_64,
            },
            Inst::Icmp {
                dst: qc0,
                op: IcmpOp::Eq,
                lhs: qv0,
                rhs: vneedle64,
            },
            Inst::Icmp {
                dst: qc1,
                op: IcmpOp::Eq,
                lhs: qv1,
                rhs: vneedle64,
            },
            Inst::Icmp {
                dst: qc2,
                op: IcmpOp::Eq,
                lhs: qv2,
                rhs: vneedle64,
            },
            Inst::Icmp {
                dst: qc3,
                op: IcmpOp::Eq,
                lhs: qv3,
                rhs: vneedle64,
            },
            Inst::VBitmask { dst: qm0, val: qc0 },
            Inst::VBitmask { dst: qm1, val: qc1 },
            Inst::VBitmask { dst: qm2, val: qc2 },
            Inst::VBitmask { dst: qm3, val: qc3 },
            Inst::Popcnt {
                dst: qpc0,
                val: qm0,
            },
            Inst::Popcnt {
                dst: qpc1,
                val: qm1,
            },
            Inst::Popcnt {
                dst: qpc2,
                val: qm2,
            },
            Inst::Popcnt {
                dst: qpc3,
                val: qm3,
            },
            Inst::IntBin {
                dst: qs01,
                op: IntBinOp::Add,
                lhs: qpc0,
                rhs: qpc1,
                flags: IntFlags::NUW,
            },
            Inst::IntBin {
                dst: qs23,
                op: IntBinOp::Add,
                lhs: qpc2,
                rhs: qpc3,
                flags: IntFlags::NUW,
            },
            Inst::IntBin {
                dst: qsall,
                op: IntBinOp::Add,
                lhs: qs01,
                rhs: qs23,
                flags: IntFlags::NUW,
            },
            Inst::IntBin {
                dst: w256h_next,
                op: IntBinOp::Add,
                lhs: w256h,
                rhs: qsall,
                flags: IntFlags::NUW,
            },
            Inst::IntBin {
                dst: w256i_next,
                op: IntBinOp::Add,
                lhs: w256i,
                rhs: c256,
                flags: IntFlags::NUW,
            },
        ],
        Term::Br(BranchTarget {
            block: w256_loop_id,
            args: vec![w256i_next, w256h_next],
        }),
    );
    w256_body.loop_hint = Some(LoopHint {
        unroll: Some(UnrollHint::Disable),
        ..LoopHint::default()
    });
    func.blocks.push(w256_body);

    // w64_loop(wi, whits): overflow-safe `(len - wi) >= 64`
    let wi = func.alloc_value(Type::U64, None);
    let whits = func.alloc_value(Type::U64, None);
    let w64_rem = func.alloc_value(Type::U64, None);
    let in_w64 = func.alloc_value(Type::Bool, None);
    let w64_loop_name = fresh_block_name(used_block_names, format!("pipe{tag}_w64_loop"));
    func.blocks.push(Block::with_parts(
        w64_loop_name,
        vec![wi, whits],
        vec![
            Inst::IntBin {
                dst: w64_rem,
                op: IntBinOp::Sub,
                lhs: len,
                rhs: wi,
                flags: IntFlags::NUW,
            },
            Inst::Icmp {
                dst: in_w64,
                op: IcmpOp::Uge,
                lhs: w64_rem,
                rhs: sixtyfour,
            },
        ],
        Term::BrIf {
            cond: in_w64,
            then_target: BranchTarget {
                block: w64_body_id,
                args: vec![],
            },
            else_target: BranchTarget {
                block: v16_loop_id,
                args: vec![wi, whits],
            },
        },
    ));

    // w64_body: single 64B `v64u8` load -> `icmp eq` -> 64-bit `vbitmask` -> `popcnt`
    let p0 = func.alloc_value(Type::Ptr, None);
    let ch64 = func.alloc_value(Type::V64U8, None);
    let cmp64 = func.alloc_value(Type::V64U8, None);
    let mask64 = func.alloc_value(Type::U64, None);
    let pop64 = func.alloc_value(Type::U64, None);
    let whits_next = func.alloc_value(Type::U64, None);
    let wi_next = func.alloc_value(Type::U64, None);
    let w64_body_name = fresh_block_name(used_block_names, format!("pipe{tag}_w64_body"));
    func.blocks.push(Block::with_parts(
        w64_body_name,
        vec![],
        vec![
            Inst::PtrAdd {
                dst: p0,
                base,
                offset: wi,
                inbounds: true,
            },
            Inst::Load {
                dst: ch64,
                ty: Type::V64U8,
                addr: p0,
                attrs: load_attrs_64,
            },
            Inst::Icmp {
                dst: cmp64,
                op: IcmpOp::Eq,
                lhs: ch64,
                rhs: vneedle64,
            },
            Inst::VBitmask {
                dst: mask64,
                val: cmp64,
            },
            Inst::Popcnt {
                dst: pop64,
                val: mask64,
            },
            Inst::IntBin {
                dst: whits_next,
                op: IntBinOp::Add,
                lhs: whits,
                rhs: pop64,
                flags: IntFlags::NONE,
            },
            Inst::IntBin {
                dst: wi_next,
                op: IntBinOp::Add,
                lhs: wi,
                rhs: sixtyfour,
                flags: IntFlags::NUW,
            },
        ],
        Term::Br(BranchTarget {
            block: w64_loop_id,
            args: vec![wi_next, whits_next],
        }),
    ));

    // v16_loop(vi, vhits): overflow-safe `(len - vi) >= 16`
    let vi = func.alloc_value(Type::U64, None);
    let vhits = func.alloc_value(Type::U64, None);
    let v16_rem = func.alloc_value(Type::U64, None);
    let in_vec = func.alloc_value(Type::Bool, None);
    let v16_loop_name = fresh_block_name(used_block_names, format!("pipe{tag}_v16_loop"));
    func.blocks.push(Block::with_parts(
        v16_loop_name,
        vec![vi, vhits],
        vec![
            Inst::IntBin {
                dst: v16_rem,
                op: IntBinOp::Sub,
                lhs: len,
                rhs: vi,
                flags: IntFlags::NUW,
            },
            Inst::Icmp {
                dst: in_vec,
                op: IcmpOp::Uge,
                lhs: v16_rem,
                rhs: sixteen,
            },
        ],
        Term::BrIf {
            cond: in_vec,
            then_target: BranchTarget {
                block: v16_body_id,
                args: vec![],
            },
            else_target: BranchTarget {
                block: tail_loop_id,
                args: vec![vi, vhits],
            },
        },
    ));

    // v16_body:
    let vaddr = func.alloc_value(Type::Ptr, None);
    let chunk = func.alloc_value(Type::V16U8, None);
    let cmp = func.alloc_value(Type::V16U8, None);
    let mask = func.alloc_value(Type::I32, None);
    let pop32 = func.alloc_value(Type::I32, None);
    let pop16_64 = func.alloc_value(Type::U64, None);
    let vhits_next = func.alloc_value(Type::U64, None);
    let vi_next = func.alloc_value(Type::U64, None);
    let v16_body_name = fresh_block_name(used_block_names, format!("pipe{tag}_v16_body"));
    func.blocks.push(Block::with_parts(
        v16_body_name,
        vec![],
        vec![
            Inst::PtrAdd {
                dst: vaddr,
                base,
                offset: vi,
                inbounds: true,
            },
            Inst::Load {
                dst: chunk,
                ty: Type::V16U8,
                addr: vaddr,
                attrs: load_attrs_16,
            },
            Inst::Icmp {
                dst: cmp,
                op: IcmpOp::Eq,
                lhs: chunk,
                rhs: vneedle16,
            },
            Inst::VBitmask {
                dst: mask,
                val: cmp,
            },
            Inst::Popcnt {
                dst: pop32,
                val: mask,
            },
            Inst::Zext {
                dst: pop16_64,
                ty: Type::U64,
                val: pop32,
            },
            Inst::IntBin {
                dst: vhits_next,
                op: IntBinOp::Add,
                lhs: vhits,
                rhs: pop16_64,
                flags: IntFlags::NONE,
            },
            Inst::IntBin {
                dst: vi_next,
                op: IntBinOp::Add,
                lhs: vi,
                rhs: sixteen,
                flags: IntFlags::NUW,
            },
        ],
        Term::Br(BranchTarget {
            block: v16_loop_id,
            args: vec![vi_next, vhits_next],
        }),
    ));

    // tail_loop(ti, thits):
    let ti = func.alloc_value(Type::U64, None);
    let thits = func.alloc_value(Type::U64, None);
    let tcond = func.alloc_value(Type::Bool, None);
    let tail_loop_name = fresh_block_name(used_block_names, format!("pipe{tag}_tail_loop"));
    func.blocks.push(Block::with_parts(
        tail_loop_name,
        vec![ti, thits],
        vec![Inst::Icmp {
            dst: tcond,
            op: IcmpOp::Ult,
            lhs: ti,
            rhs: len,
        }],
        Term::BrIf {
            cond: tcond,
            then_target: BranchTarget {
                block: tail_body_id,
                args: vec![],
            },
            else_target: BranchTarget {
                block: cont_id,
                args: vec![thits],
            },
        },
    ));

    // tail_body:
    let taddr = func.alloc_value(Type::Ptr, None);
    let byte = func.alloc_value(Type::U8, None);
    let is_eq = func.alloc_value(Type::Bool, None);
    let inc = func.alloc_value(Type::U64, None);
    let thits_next = func.alloc_value(Type::U64, None);
    let ti_next = func.alloc_value(Type::U64, None);
    let tail_body_name = fresh_block_name(used_block_names, format!("pipe{tag}_tail_body"));
    func.blocks.push(Block::with_parts(
        tail_body_name,
        vec![],
        vec![
            Inst::PtrAdd {
                dst: taddr,
                base,
                offset: ti,
                inbounds: true,
            },
            Inst::Load {
                dst: byte,
                ty: Type::U8,
                addr: taddr,
                attrs: load_attrs_1,
            },
            Inst::Icmp {
                dst: is_eq,
                op: IcmpOp::Eq,
                lhs: byte,
                rhs: needle_u8,
            },
            Inst::Select {
                dst: inc,
                cond: is_eq,
                then_val: one,
                else_val: zero,
            },
            Inst::IntBin {
                dst: thits_next,
                op: IntBinOp::Add,
                lhs: thits,
                rhs: inc,
                flags: IntFlags::NONE,
            },
            Inst::IntBin {
                dst: ti_next,
                op: IntBinOp::Add,
                lhs: ti,
                rhs: one,
                flags: IntFlags::NUW,
            },
        ],
        Term::Br(BranchTarget {
            block: tail_loop_id,
            args: vec![ti_next, thits_next],
        }),
    ));
    attach_sink_loc_to_new_blocks(func, bi, first_new_block, &sink_loc);
}

#[derive(Copy, Clone)]
struct FindSimdSpec {
    elem_ty: Type,
    elem_bytes: u64,
    lane_ty: Type,
    wide_vec: Type,
    wide_lanes: u64,
    unroll: usize, // 2 or 4
    narrow_vec: Option<Type>,
    narrow_lanes: u64,
}

impl FindSimdSpec {
    fn for_elem(elem: StreamElem) -> Option<Self> {
        match elem {
            StreamElem::U8 | StreamElem::I8 => Some(Self {
                elem_ty: elem.to_type(),
                elem_bytes: 1,
                lane_ty: Type::U8,
                wide_vec: Type::V64U8,
                wide_lanes: 64,
                unroll: 4, // 256B / iter
                narrow_vec: Some(Type::V16U8),
                narrow_lanes: 16,
            }),
            StreamElem::U16 | StreamElem::I16 => Some(Self {
                elem_ty: elem.to_type(),
                elem_bytes: 2,
                lane_ty: Type::U16,
                wide_vec: Type::V8U16,
                wide_lanes: 8,
                unroll: 4, // 64B / iter (32 elems)
                narrow_vec: None,
                narrow_lanes: 0,
            }),
            StreamElem::U32 | StreamElem::I32 => Some(Self {
                elem_ty: elem.to_type(),
                elem_bytes: 4,
                lane_ty: Type::I32,
                wide_vec: Type::V16I32,
                wide_lanes: 16,
                unroll: 2, // 128B / iter (32 elems)
                narrow_vec: Some(Type::V4I32),
                narrow_lanes: 4,
            }),
            StreamElem::U64 | StreamElem::I64 | StreamElem::Ptr => Some(Self {
                elem_ty: elem.to_type(),
                elem_bytes: 8,
                lane_ty: Type::I64,
                wide_vec: Type::V2I64,
                wide_lanes: 2,
                unroll: 4, // 64B / iter (8 elems)
                narrow_vec: None,
                narrow_lanes: 0,
            }),
            StreamElem::Bool
            | StreamElem::I128
            | StreamElem::U128
            | StreamElem::F32
            | StreamElem::F64 => None,
        }
    }
}

fn emit_scaled_ptr(
    func: &mut Function,
    out: &mut Vec<Inst>,
    base: ValueId,
    idx: ValueId,
    elem_bytes: u64,
    stride_const: Option<ValueId>,
) -> ValueId {
    let byte_off = if elem_bytes == 1 {
        idx
    } else {
        let prod = func.alloc_value(Type::U64, None);
        out.push(Inst::IntBin {
            dst: prod,
            op: IntBinOp::Mul,
            lhs: idx,
            rhs: stride_const.unwrap(),
            flags: IntFlags::NUW,
        });
        prod
    };
    let p = func.alloc_value(Type::Ptr, None);
    out.push(Inst::PtrAdd {
        dst: p,
        base,
        offset: byte_off,
        inbounds: true,
    });
    p
}

fn emit_ctz_as_u64(
    func: &mut Function,
    out: &mut Vec<Inst>,
    mask: ValueId,
    mask_ty: Type,
) -> ValueId {
    let tz = func.alloc_value(mask_ty, None);
    out.push(Inst::Ctz { dst: tz, val: mask });
    if mask_ty == Type::U64 {
        tz
    } else {
        let tz64 = func.alloc_value(Type::U64, None);
        out.push(Inst::Zext {
            dst: tz64,
            ty: Type::U64,
            val: tz,
        });
        tz64
    }
}

fn emit_vec_eq_any(
    func: &mut Function,
    out: &mut Vec<Inst>,
    vec_val: ValueId,
    vneedles: &[ValueId],
    vec_ty: Type,
) -> ValueId {
    let mut acc = func.alloc_value(vec_ty, None);
    out.push(Inst::Icmp {
        dst: acc,
        op: IcmpOp::Eq,
        lhs: vec_val,
        rhs: vneedles[0],
    });
    for &vn in &vneedles[1..] {
        let eq = func.alloc_value(vec_ty, None);
        let merged = func.alloc_value(vec_ty, None);
        out.push(Inst::Icmp {
            dst: eq,
            op: IcmpOp::Eq,
            lhs: vec_val,
            rhs: vn,
        });
        out.push(Inst::IntBin {
            dst: merged,
            op: IntBinOp::Or,
            lhs: acc,
            rhs: eq,
            flags: IntFlags::NONE,
        });
        acc = merged;
    }
    acc
}

fn emit_scalar_eq_any(
    func: &mut Function,
    out: &mut Vec<Inst>,
    elem: ValueId,
    needles: &[ValueId],
) -> ValueId {
    let mut acc = func.alloc_value(Type::Bool, None);
    out.push(Inst::Icmp {
        dst: acc,
        op: IcmpOp::Eq,
        lhs: elem,
        rhs: needles[0],
    });
    for &n in &needles[1..] {
        let eq = func.alloc_value(Type::Bool, None);
        let merged = func.alloc_value(Type::Bool, None);
        out.push(Inst::Icmp {
            dst: eq,
            op: IcmpOp::Eq,
            lhs: elem,
            rhs: n,
        });
        out.push(Inst::IntBin {
            dst: merged,
            op: IntBinOp::Or,
            lhs: acc,
            rhs: eq,
            flags: IntFlags::NONE,
        });
        acc = merged;
    }
    acc
}

/// Pure-IR auto-SIMD `stream_find_eq` / `stream_find_any` (1..=4 needles) for all integer & pointer
/// element types: unrolled wide OR-skip (`4×v64u8` / `4×v8u16` / `2×v16i32` / `4×v2i64`) + single
/// wide + optional narrow (`v16u8` / `v4i32`) + `ctz` + scalar tail.
#[allow(clippy::too_many_arguments)]
fn lower_auto_simd_find_typed(
    func: &mut Function,
    used_block_names: &mut HashSet<String>,
    bi: usize,
    ii: usize,
    dst: ValueId,
    base: ValueId,
    len: ValueId,
    needles: &[ValueId],
    spec: FindSimdSpec,
    alias_region: Option<u32>,
    base_align: Option<u32>,
    tag: u32,
) {
    let (cont_id, sink_loc) = split_block_at_sink(func, used_block_names, bi, ii, dst, tag);
    let first_new_block = func.blocks.len();

    let wide_mask_ty = spec.wide_vec.bitmask_type().unwrap();
    let wide_bytes = spec.wide_lanes * spec.elem_bytes;
    let chunk_elems = spec.wide_lanes * (spec.unroll as u64);

    let zero = func.alloc_value(Type::U64, None);
    let one = func.alloc_value(Type::U64, None);
    let c_wide_lanes = func.alloc_value(Type::U64, None);
    let c_wide_bytes = func.alloc_value(Type::U64, None);
    let c_chunk_elems = func.alloc_value(Type::U64, None);
    let c_wide_zero_mask = func.alloc_value(wide_mask_ty, None);

    let mut pre_insts = vec![
        Inst::IConst {
            dst: zero,
            ty: Type::U64,
            value: 0,
        },
        Inst::IConst {
            dst: one,
            ty: Type::U64,
            value: 1,
        },
        Inst::IConst {
            dst: c_wide_lanes,
            ty: Type::U64,
            value: spec.wide_lanes as i128,
        },
        Inst::IConst {
            dst: c_wide_bytes,
            ty: Type::U64,
            value: wide_bytes as i128,
        },
        Inst::IConst {
            dst: c_chunk_elems,
            ty: Type::U64,
            value: chunk_elems as i128,
        },
        Inst::IConst {
            dst: c_wide_zero_mask,
            ty: wide_mask_ty,
            value: 0,
        },
    ];

    let stride_const = if spec.elem_bytes > 1 {
        let c = func.alloc_value(Type::U64, None);
        pre_insts.push(Inst::IConst {
            dst: c,
            ty: Type::U64,
            value: spec.elem_bytes as i128,
        });
        Some(c)
    } else {
        None
    };

    let mut lane_needles = Vec::with_capacity(needles.len());
    let mut vneedles_wide = Vec::with_capacity(needles.len());
    for &needle in needles {
        let lane_needle = if spec.elem_ty == spec.lane_ty {
            needle
        } else if spec.elem_ty == Type::Ptr {
            let v = func.alloc_value(Type::I64, None);
            pre_insts.push(Inst::PtrToInt {
                dst: v,
                ty: Type::I64,
                val: needle,
            });
            v
        } else {
            let v = func.alloc_value(spec.lane_ty, None);
            pre_insts.push(Inst::Bitcast {
                dst: v,
                ty: spec.lane_ty,
                val: needle,
            });
            v
        };
        lane_needles.push(lane_needle);

        let vw = func.alloc_value(spec.wide_vec, None);
        pre_insts.push(Inst::VSplat {
            dst: vw,
            ty: spec.wide_vec,
            val: lane_needle,
        });
        vneedles_wide.push(vw);
    }

    let narrow_setup = spec.narrow_vec.map(|nvec| {
        let nmask_ty = nvec.bitmask_type().unwrap();
        let c_nlanes = func.alloc_value(Type::U64, None);
        let c_nzero = func.alloc_value(nmask_ty, None);
        pre_insts.push(Inst::IConst {
            dst: c_nlanes,
            ty: Type::U64,
            value: spec.narrow_lanes as i128,
        });
        pre_insts.push(Inst::IConst {
            dst: c_nzero,
            ty: nmask_ty,
            value: 0,
        });
        let mut vneedles_narrow = Vec::with_capacity(lane_needles.len());
        for &ln in &lane_needles {
            let vn = func.alloc_value(nvec, None);
            pre_insts.push(Inst::VSplat {
                dst: vn,
                ty: nvec,
                val: ln,
            });
            vneedles_narrow.push(vn);
        }
        (nvec, nmask_ty, c_nlanes, c_nzero, vneedles_narrow)
    });

    // Reserve BlockIds in exact emission order.
    let mut next_bid = func.blocks.len() as u32;
    let mut alloc_bid = || {
        let id = BlockId(next_bid);
        next_bid += 1;
        id
    };

    let unroll_prep_id = alloc_bid();
    let unroll_loop_id = alloc_bid();
    let unroll_body_id = alloc_bid();
    let unroll_hit_id = alloc_bid();
    let unroll_hit_ids: Vec<BlockId> = if spec.unroll == 2 {
        vec![alloc_bid(), alloc_bid()] // hit0, hit1
    } else {
        // hit01, hit23, hit0, hit1, hit2, hit3
        vec![
            alloc_bid(),
            alloc_bid(),
            alloc_bid(),
            alloc_bid(),
            alloc_bid(),
            alloc_bid(),
        ]
    };
    let single_loop_id = alloc_bid();
    let single_body_id = alloc_bid();
    let single_hit_id = alloc_bid();
    let narrow_ids = narrow_setup
        .as_ref()
        .map(|_| (alloc_bid(), alloc_bid(), alloc_bid()));
    let tail_loop_id = alloc_bid();
    let tail_body_id = alloc_bid();
    let tail_next_id = alloc_bid();

    let has_chunk = func.alloc_value(Type::Bool, None);
    pre_insts.push(Inst::Icmp {
        dst: has_chunk,
        op: IcmpOp::Uge,
        lhs: len,
        rhs: c_chunk_elems,
    });

    func.blocks[bi].insts.extend(pre_insts);
    func.blocks[bi].normalize_inst_locs();
    func.blocks[bi].term = Term::BrIf {
        cond: has_chunk,
        then_target: BranchTarget {
            block: unroll_prep_id,
            args: vec![],
        },
        else_target: BranchTarget {
            block: single_loop_id,
            args: vec![zero],
        },
    };

    let wide_load_attrs = step_load_attrs(alias_region, base_align, wide_bytes as u32);
    let narrow_load_attrs = step_load_attrs(
        alias_region,
        base_align,
        (spec.narrow_lanes * spec.elem_bytes).max(1) as u32,
    );
    let tail_load_attrs = step_load_attrs(alias_region, base_align, spec.elem_bytes as u32);

    // 0. unroll_prep: `len >= chunk_elems` guaranteed, so `limit_u = len - chunk_elems` never underflows.
    let limit_u = func.alloc_value(Type::U64, None);
    let u_prep_name = fresh_block_name(used_block_names, format!("find{tag}_u_prep"));
    func.blocks.push(Block::with_parts(
        u_prep_name,
        vec![],
        vec![Inst::IntBin {
            dst: limit_u,
            op: IntBinOp::Sub,
            lhs: len,
            rhs: c_chunk_elems,
            flags: IntFlags::NUW,
        }],
        Term::Br(BranchTarget {
            block: unroll_loop_id,
            args: vec![zero],
        }),
    ));

    // 1. unroll_loop(wi): overflow-safe `wi <= len - chunk_elems`
    let wi = func.alloc_value(Type::U64, None);
    let in_u = func.alloc_value(Type::Bool, None);
    let u_loop_name = fresh_block_name(used_block_names, format!("find{tag}_u_loop"));
    func.blocks.push(Block::with_parts(
        u_loop_name,
        vec![wi],
        vec![Inst::Icmp {
            dst: in_u,
            op: IcmpOp::Ule,
            lhs: wi,
            rhs: limit_u,
        }],
        Term::BrIf {
            cond: in_u,
            then_target: BranchTarget {
                block: unroll_body_id,
                args: vec![],
            },
            else_target: BranchTarget {
                block: single_loop_id,
                args: vec![wi],
            },
        },
    ));

    // 2. unroll_body: load `spec.unroll` wide vectors, OR-combine masks, 1 branch skips full chunk!
    let mut u_insts = Vec::new();
    let p0 = emit_scaled_ptr(func, &mut u_insts, base, wi, spec.elem_bytes, stride_const);
    let mut ptrs = vec![p0];
    for _ in 1..spec.unroll {
        let prev = *ptrs.last().unwrap();
        let next_p = func.alloc_value(Type::Ptr, None);
        u_insts.push(Inst::PtrAdd {
            dst: next_p,
            base: prev,
            offset: c_wide_bytes,
            inbounds: true,
        });
        ptrs.push(next_p);
    }
    let mut eqs = Vec::with_capacity(spec.unroll);
    for &p in &ptrs {
        let c = func.alloc_value(spec.wide_vec, None);
        u_insts.push(Inst::Load {
            dst: c,
            ty: spec.wide_vec,
            addr: p,
            attrs: wide_load_attrs,
        });
        let eq = emit_vec_eq_any(func, &mut u_insts, c, &vneedles_wide, spec.wide_vec);
        eqs.push(eq);
    }
    let (or01, combined) = if spec.unroll == 2 {
        let comb = func.alloc_value(spec.wide_vec, None);
        u_insts.push(Inst::IntBin {
            dst: comb,
            op: IntBinOp::Or,
            lhs: eqs[0],
            rhs: eqs[1],
            flags: IntFlags::NONE,
        });
        (comb, comb)
    } else {
        let o01 = func.alloc_value(spec.wide_vec, None);
        let o23 = func.alloc_value(spec.wide_vec, None);
        let comb = func.alloc_value(spec.wide_vec, None);
        u_insts.push(Inst::IntBin {
            dst: o01,
            op: IntBinOp::Or,
            lhs: eqs[0],
            rhs: eqs[1],
            flags: IntFlags::NONE,
        });
        u_insts.push(Inst::IntBin {
            dst: o23,
            op: IntBinOp::Or,
            lhs: eqs[2],
            rhs: eqs[3],
            flags: IntFlags::NONE,
        });
        u_insts.push(Inst::IntBin {
            dst: comb,
            op: IntBinOp::Or,
            lhs: o01,
            rhs: o23,
            flags: IntFlags::NONE,
        });
        (o01, comb)
    };
    let any_mask = func.alloc_value(wide_mask_ty, None);
    let found_any = func.alloc_value(Type::Bool, None);
    let wi_next = func.alloc_value(Type::U64, None);
    u_insts.extend([
        Inst::VBitmask {
            dst: any_mask,
            val: combined,
        },
        Inst::Icmp {
            dst: found_any,
            op: IcmpOp::Ne,
            lhs: any_mask,
            rhs: c_wide_zero_mask,
        },
        Inst::IntBin {
            dst: wi_next,
            op: IntBinOp::Add,
            lhs: wi,
            rhs: c_chunk_elems,
            flags: IntFlags::NUW,
        },
    ]);
    let u_body_name = fresh_block_name(used_block_names, format!("find{tag}_u_body"));
    let mut u_body = Block::with_parts(
        u_body_name,
        vec![],
        u_insts,
        Term::BrIf {
            cond: found_any,
            then_target: BranchTarget {
                block: unroll_hit_id,
                args: vec![],
            },
            else_target: BranchTarget {
                block: unroll_loop_id,
                args: vec![wi_next],
            },
        },
    );
    u_body.loop_hint = Some(LoopHint {
        unroll: Some(UnrollHint::Disable),
        ..LoopHint::default()
    });
    func.blocks.push(u_body);

    // 3. unroll_hit dispatch tree
    let emit_lane_hit_block = |func: &mut Function,
                               used: &mut HashSet<String>,
                               suffix: &str,
                               eq_vec: Option<ValueId>,
                               known_mask: Option<ValueId>,
                               lane_offset: u64| {
        let mut insts = Vec::new();
        let m = match known_mask {
            Some(m) => m,
            None => {
                let mv = func.alloc_value(wide_mask_ty, None);
                insts.push(Inst::VBitmask {
                    dst: mv,
                    val: eq_vec.unwrap(),
                });
                mv
            }
        };
        let tz64 = emit_ctz_as_u64(func, &mut insts, m, wide_mask_ty);
        let base_idx = if lane_offset == 0 {
            wi
        } else {
            let off_c = func.alloc_value(Type::U64, None);
            let b_idx = func.alloc_value(Type::U64, None);
            insts.push(Inst::IConst {
                dst: off_c,
                ty: Type::U64,
                value: lane_offset as i128,
            });
            insts.push(Inst::IntBin {
                dst: b_idx,
                op: IntBinOp::Add,
                lhs: wi,
                rhs: off_c,
                flags: IntFlags::NUW,
            });
            b_idx
        };
        let pos = func.alloc_value(Type::U64, None);
        insts.push(Inst::IntBin {
            dst: pos,
            op: IntBinOp::Add,
            lhs: base_idx,
            rhs: tz64,
            flags: IntFlags::NUW,
        });
        let name = fresh_block_name(used, format!("find{tag}_{suffix}"));
        func.blocks.push(Block::with_parts(
            name,
            vec![],
            insts,
            Term::Br(BranchTarget {
                block: cont_id,
                args: vec![pos],
            }),
        ));
    };

    if spec.unroll == 2 {
        let m0 = func.alloc_value(wide_mask_ty, None);
        let hit0 = func.alloc_value(Type::Bool, None);
        let hit_name = fresh_block_name(used_block_names, format!("find{tag}_u_hit"));
        func.blocks.push(Block::with_parts(
            hit_name,
            vec![],
            vec![
                Inst::VBitmask {
                    dst: m0,
                    val: eqs[0],
                },
                Inst::Icmp {
                    dst: hit0,
                    op: IcmpOp::Ne,
                    lhs: m0,
                    rhs: c_wide_zero_mask,
                },
            ],
            Term::BrIf {
                cond: hit0,
                then_target: BranchTarget {
                    block: unroll_hit_ids[0],
                    args: vec![],
                },
                else_target: BranchTarget {
                    block: unroll_hit_ids[1],
                    args: vec![],
                },
            },
        ));
        emit_lane_hit_block(func, used_block_names, "u_hit0", None, Some(m0), 0);
        emit_lane_hit_block(
            func,
            used_block_names,
            "u_hit1",
            Some(eqs[1]),
            None,
            spec.wide_lanes,
        );
    } else {
        // unroll == 4: binary split (01 vs 23), then (0 vs 1) / (2 vs 3)
        let m01 = func.alloc_value(wide_mask_ty, None);
        let in01 = func.alloc_value(Type::Bool, None);
        let hit_name = fresh_block_name(used_block_names, format!("find{tag}_u_hit"));
        func.blocks.push(Block::with_parts(
            hit_name,
            vec![],
            vec![
                Inst::VBitmask {
                    dst: m01,
                    val: or01,
                },
                Inst::Icmp {
                    dst: in01,
                    op: IcmpOp::Ne,
                    lhs: m01,
                    rhs: c_wide_zero_mask,
                },
            ],
            Term::BrIf {
                cond: in01,
                then_target: BranchTarget {
                    block: unroll_hit_ids[0],
                    args: vec![],
                },
                else_target: BranchTarget {
                    block: unroll_hit_ids[1],
                    args: vec![],
                },
            },
        ));
        // hit01
        let m0 = func.alloc_value(wide_mask_ty, None);
        let is0 = func.alloc_value(Type::Bool, None);
        let h01_name = fresh_block_name(used_block_names, format!("find{tag}_u_hit01"));
        func.blocks.push(Block::with_parts(
            h01_name,
            vec![],
            vec![
                Inst::VBitmask {
                    dst: m0,
                    val: eqs[0],
                },
                Inst::Icmp {
                    dst: is0,
                    op: IcmpOp::Ne,
                    lhs: m0,
                    rhs: c_wide_zero_mask,
                },
            ],
            Term::BrIf {
                cond: is0,
                then_target: BranchTarget {
                    block: unroll_hit_ids[2],
                    args: vec![],
                },
                else_target: BranchTarget {
                    block: unroll_hit_ids[3],
                    args: vec![],
                },
            },
        ));
        // hit23
        let m2 = func.alloc_value(wide_mask_ty, None);
        let is2 = func.alloc_value(Type::Bool, None);
        let h23_name = fresh_block_name(used_block_names, format!("find{tag}_u_hit23"));
        func.blocks.push(Block::with_parts(
            h23_name,
            vec![],
            vec![
                Inst::VBitmask {
                    dst: m2,
                    val: eqs[2],
                },
                Inst::Icmp {
                    dst: is2,
                    op: IcmpOp::Ne,
                    lhs: m2,
                    rhs: c_wide_zero_mask,
                },
            ],
            Term::BrIf {
                cond: is2,
                then_target: BranchTarget {
                    block: unroll_hit_ids[4],
                    args: vec![],
                },
                else_target: BranchTarget {
                    block: unroll_hit_ids[5],
                    args: vec![],
                },
            },
        ));
        emit_lane_hit_block(func, used_block_names, "u_hit0", None, Some(m0), 0);
        emit_lane_hit_block(
            func,
            used_block_names,
            "u_hit1",
            Some(eqs[1]),
            None,
            spec.wide_lanes,
        );
        emit_lane_hit_block(
            func,
            used_block_names,
            "u_hit2",
            None,
            Some(m2),
            spec.wide_lanes * 2,
        );
        emit_lane_hit_block(
            func,
            used_block_names,
            "u_hit3",
            Some(eqs[3]),
            None,
            spec.wide_lanes * 3,
        );
    }

    // 4. single_loop(si): single `wide_vec` remainder
    let after_single_id = narrow_ids.map(|(l, _, _)| l).unwrap_or(tail_loop_id);
    let si = func.alloc_value(Type::U64, None);
    let s_rem = func.alloc_value(Type::U64, None);
    let in_s = func.alloc_value(Type::Bool, None);
    let s_loop_name = fresh_block_name(used_block_names, format!("find{tag}_s_loop"));
    func.blocks.push(Block::with_parts(
        s_loop_name,
        vec![si],
        vec![
            Inst::IntBin {
                dst: s_rem,
                op: IntBinOp::Sub,
                lhs: len,
                rhs: si,
                flags: IntFlags::NUW,
            },
            Inst::Icmp {
                dst: in_s,
                op: IcmpOp::Uge,
                lhs: s_rem,
                rhs: c_wide_lanes,
            },
        ],
        Term::BrIf {
            cond: in_s,
            then_target: BranchTarget {
                block: single_body_id,
                args: vec![],
            },
            else_target: BranchTarget {
                block: after_single_id,
                args: vec![si],
            },
        },
    ));

    let mut s_insts = Vec::new();
    let sp = emit_scaled_ptr(func, &mut s_insts, base, si, spec.elem_bytes, stride_const);
    let sc = func.alloc_value(spec.wide_vec, None);
    let sm = func.alloc_value(wide_mask_ty, None);
    let shit = func.alloc_value(Type::Bool, None);
    let si_next = func.alloc_value(Type::U64, None);
    s_insts.push(Inst::Load {
        dst: sc,
        ty: spec.wide_vec,
        addr: sp,
        attrs: wide_load_attrs,
    });
    let seq = emit_vec_eq_any(func, &mut s_insts, sc, &vneedles_wide, spec.wide_vec);
    s_insts.extend([
        Inst::VBitmask { dst: sm, val: seq },
        Inst::Icmp {
            dst: shit,
            op: IcmpOp::Ne,
            lhs: sm,
            rhs: c_wide_zero_mask,
        },
        Inst::IntBin {
            dst: si_next,
            op: IntBinOp::Add,
            lhs: si,
            rhs: c_wide_lanes,
            flags: IntFlags::NUW,
        },
    ]);
    let s_body_name = fresh_block_name(used_block_names, format!("find{tag}_s_body"));
    func.blocks.push(Block::with_parts(
        s_body_name,
        vec![],
        s_insts,
        Term::BrIf {
            cond: shit,
            then_target: BranchTarget {
                block: single_hit_id,
                args: vec![],
            },
            else_target: BranchTarget {
                block: single_loop_id,
                args: vec![si_next],
            },
        },
    ));

    let mut sh_insts = Vec::new();
    let stz = emit_ctz_as_u64(func, &mut sh_insts, sm, wide_mask_ty);
    let spos = func.alloc_value(Type::U64, None);
    sh_insts.push(Inst::IntBin {
        dst: spos,
        op: IntBinOp::Add,
        lhs: si,
        rhs: stz,
        flags: IntFlags::NUW,
    });
    let s_hit_name = fresh_block_name(used_block_names, format!("find{tag}_s_hit"));
    func.blocks.push(Block::with_parts(
        s_hit_name,
        vec![],
        sh_insts,
        Term::Br(BranchTarget {
            block: cont_id,
            args: vec![spos],
        }),
    ));

    // 5. optional narrow_loop(ni): 16B remainder (`v16u8` / `v4i32`)
    if let (
        Some((nvec, nmask_ty, c_nlanes, c_nzero, vneedles_narrow)),
        Some((n_loop_id, n_body_id, n_hit_id)),
    ) = (narrow_setup, narrow_ids)
    {
        let ni = func.alloc_value(Type::U64, None);
        let n_rem = func.alloc_value(Type::U64, None);
        let in_n = func.alloc_value(Type::Bool, None);
        let n_loop_name = fresh_block_name(used_block_names, format!("find{tag}_n_loop"));
        func.blocks.push(Block::with_parts(
            n_loop_name,
            vec![ni],
            vec![
                Inst::IntBin {
                    dst: n_rem,
                    op: IntBinOp::Sub,
                    lhs: len,
                    rhs: ni,
                    flags: IntFlags::NUW,
                },
                Inst::Icmp {
                    dst: in_n,
                    op: IcmpOp::Uge,
                    lhs: n_rem,
                    rhs: c_nlanes,
                },
            ],
            Term::BrIf {
                cond: in_n,
                then_target: BranchTarget {
                    block: n_body_id,
                    args: vec![],
                },
                else_target: BranchTarget {
                    block: tail_loop_id,
                    args: vec![ni],
                },
            },
        ));

        let mut n_insts = Vec::new();
        let np = emit_scaled_ptr(func, &mut n_insts, base, ni, spec.elem_bytes, stride_const);
        let nc = func.alloc_value(nvec, None);
        let nm = func.alloc_value(nmask_ty, None);
        let nhit = func.alloc_value(Type::Bool, None);
        let ni_next = func.alloc_value(Type::U64, None);
        n_insts.push(Inst::Load {
            dst: nc,
            ty: nvec,
            addr: np,
            attrs: narrow_load_attrs,
        });
        let neq = emit_vec_eq_any(func, &mut n_insts, nc, &vneedles_narrow, nvec);
        n_insts.extend([
            Inst::VBitmask { dst: nm, val: neq },
            Inst::Icmp {
                dst: nhit,
                op: IcmpOp::Ne,
                lhs: nm,
                rhs: c_nzero,
            },
            Inst::IntBin {
                dst: ni_next,
                op: IntBinOp::Add,
                lhs: ni,
                rhs: c_nlanes,
                flags: IntFlags::NUW,
            },
        ]);
        let n_body_name = fresh_block_name(used_block_names, format!("find{tag}_n_body"));
        func.blocks.push(Block::with_parts(
            n_body_name,
            vec![],
            n_insts,
            Term::BrIf {
                cond: nhit,
                then_target: BranchTarget {
                    block: n_hit_id,
                    args: vec![],
                },
                else_target: BranchTarget {
                    block: n_loop_id,
                    args: vec![ni_next],
                },
            },
        ));

        let mut nh_insts = Vec::new();
        let ntz = emit_ctz_as_u64(func, &mut nh_insts, nm, nmask_ty);
        let npos = func.alloc_value(Type::U64, None);
        nh_insts.push(Inst::IntBin {
            dst: npos,
            op: IntBinOp::Add,
            lhs: ni,
            rhs: ntz,
            flags: IntFlags::NUW,
        });
        let n_hit_name = fresh_block_name(used_block_names, format!("find{tag}_n_hit"));
        func.blocks.push(Block::with_parts(
            n_hit_name,
            vec![],
            nh_insts,
            Term::Br(BranchTarget {
                block: cont_id,
                args: vec![npos],
            }),
        ));
    }

    // 6. tail_loop(ti): scalar remainder
    let ti = func.alloc_value(Type::U64, None);
    let tcond = func.alloc_value(Type::Bool, None);
    let tail_loop_name = fresh_block_name(used_block_names, format!("find{tag}_tail_loop"));
    func.blocks.push(Block::with_parts(
        tail_loop_name,
        vec![ti],
        vec![Inst::Icmp {
            dst: tcond,
            op: IcmpOp::Ult,
            lhs: ti,
            rhs: len,
        }],
        Term::BrIf {
            cond: tcond,
            then_target: BranchTarget {
                block: tail_body_id,
                args: vec![],
            },
            else_target: BranchTarget {
                block: cont_id,
                args: vec![len],
            },
        },
    ));

    let mut t_insts = Vec::new();
    let taddr = emit_scaled_ptr(func, &mut t_insts, base, ti, spec.elem_bytes, stride_const);
    let telem = func.alloc_value(spec.elem_ty, None);
    t_insts.push(Inst::Load {
        dst: telem,
        ty: spec.elem_ty,
        addr: taddr,
        attrs: tail_load_attrs,
    });
    let teq = emit_scalar_eq_any(func, &mut t_insts, telem, needles);
    let tail_body_name = fresh_block_name(used_block_names, format!("find{tag}_tail_body"));
    func.blocks.push(Block::with_parts(
        tail_body_name,
        vec![],
        t_insts,
        Term::BrIf {
            cond: teq,
            then_target: BranchTarget {
                block: cont_id,
                args: vec![ti],
            },
            else_target: BranchTarget {
                block: tail_next_id,
                args: vec![],
            },
        },
    ));

    let ti_next = func.alloc_value(Type::U64, None);
    let tail_next_name = fresh_block_name(used_block_names, format!("find{tag}_tail_next"));
    func.blocks.push(Block::with_parts(
        tail_next_name,
        vec![],
        vec![Inst::IntBin {
            dst: ti_next,
            op: IntBinOp::Add,
            lhs: ti,
            rhs: one,
            flags: IntFlags::NUW,
        }],
        Term::Br(BranchTarget {
            block: tail_loop_id,
            args: vec![ti_next],
        }),
    ));
    attach_sink_loc_to_new_blocks(func, bi, first_new_block, &sink_loc);
}

fn emit_eq_cmp(func: &mut Function, cur_bi: usize, lhs: ValueId, rhs: ValueId) -> ValueId {
    let is_eq = func.alloc_value(Type::Bool, None);
    let inst = if func.value_type(lhs).is_some_and(Type::is_float) {
        Inst::Fcmp {
            dst: is_eq,
            op: FcmpOp::Eq,
            lhs,
            rhs,
            fmf: FastMathFlags::NONE,
        }
    } else {
        Inst::Icmp {
            dst: is_eq,
            op: IcmpOp::Eq,
            lhs,
            rhs,
        }
    };
    func.blocks[cur_bi].insts.push(inst);
    is_eq
}

#[allow(clippy::too_many_arguments)]
fn lower_fused_loop(
    func: &mut Function,
    used_block_names: &mut HashSet<String>,
    inline_snapshots: &HashMap<FuncId, Function>,
    fn_ret_singles: &[Type],
    bi: usize,
    ii: usize,
    dst: ValueId,
    source: Source,
    stages: &[Stage],
    sink: Sink,
    tag: u32,
) {
    let (cont_id, sink_loc) = split_block_at_sink(func, used_block_names, bi, ii, dst, tag);
    let first_new_block = func.blocks.len();
    let acc_ty = func.value_type(dst).unwrap();

    let zero = func.alloc_value(Type::U64, None);
    let one = func.alloc_value(Type::U64, None);
    func.blocks[bi].push_inst(
        Inst::IConst {
            dst: zero,
            ty: Type::U64,
            value: 0,
        },
        None,
    );
    func.blocks[bi].push_inst(
        Inst::IConst {
            dst: one,
            ty: Type::U64,
            value: 1,
        },
        None,
    );

    let (start_idx, end_idx) = match &source {
        Source::Slice { len, .. } | Source::Soa { len, .. } => (zero, *len),
        Source::Range { start, end } => (*start, *end),
    };

    let init_acc = match &sink {
        Sink::Reduce { init, .. } => *init,
        Sink::CountEq { .. } => zero,
        Sink::FindEq { .. } | Sink::FindAny { .. } => end_idx,
    };

    let hdr_id = BlockId(func.blocks.len() as u32);
    let step_next_id = BlockId(hdr_id.0 + 1);
    let body_start_id = BlockId(hdr_id.0 + 2);

    func.blocks[bi].term = Term::Br(BranchTarget {
        block: hdr_id,
        args: vec![start_idx, init_acc],
    });

    let idx = func.alloc_value(Type::U64, None);
    let acc = func.alloc_value(acc_ty, None);
    let cond = func.alloc_value(Type::Bool, None);
    let hdr_name = fresh_block_name(used_block_names, format!("pipe{tag}_hdr"));
    func.blocks.push(Block::with_parts(
        hdr_name,
        vec![idx, acc],
        vec![Inst::Icmp {
            dst: cond,
            op: IcmpOp::Ult,
            lhs: idx,
            rhs: end_idx,
        }],
        Term::BrIf {
            cond,
            then_target: BranchTarget {
                block: body_start_id,
                args: vec![],
            },
            else_target: BranchTarget {
                block: cont_id,
                args: vec![acc],
            },
        },
    ));

    let next_acc_param = func.alloc_value(acc_ty, None);
    let next_idx = func.alloc_value(Type::U64, None);
    let next_name = fresh_block_name(used_block_names, format!("pipe{tag}_next"));
    func.blocks.push(Block::with_parts(
        next_name,
        vec![next_acc_param],
        vec![Inst::IntBin {
            dst: next_idx,
            op: IntBinOp::Add,
            lhs: idx,
            rhs: one,
            flags: IntFlags::NUW,
        }],
        Term::Br(BranchTarget {
            block: hdr_id,
            args: vec![next_idx, next_acc_param],
        }),
    ));

    let mut cur_bi = body_start_id.0 as usize;
    let body_name = fresh_block_name(used_block_names, format!("pipe{tag}_body"));
    func.blocks.push(Block::with_parts(
        body_name,
        vec![],
        Vec::new(),
        Term::Ret(Vec::new()),
    ));

    let mut cur_elem = match source {
        Source::Range { .. } => idx,
        Source::Slice {
            elem,
            base,
            alias_region,
            align,
            ..
        } => {
            let ety = elem.to_type();
            let esz = ety.byte_size().unwrap() as i64;
            let byte_off = if esz == 1 {
                idx
            } else {
                let stride = func.alloc_value(Type::U64, None);
                let prod = func.alloc_value(Type::U64, None);
                func.blocks[cur_bi].insts.push(Inst::IConst {
                    dst: stride,
                    ty: Type::U64,
                    value: esz as i128,
                });
                func.blocks[cur_bi].insts.push(Inst::IntBin {
                    dst: prod,
                    op: IntBinOp::Mul,
                    lhs: idx,
                    rhs: stride,
                    flags: IntFlags::NUW,
                });
                prod
            };
            let addr = func.alloc_value(Type::Ptr, None);
            let loaded = func.alloc_value(ety, None);
            func.blocks[cur_bi].insts.push(Inst::PtrAdd {
                dst: addr,
                base,
                offset: byte_off,
                inbounds: true,
            });
            func.blocks[cur_bi].insts.push(Inst::Load {
                dst: loaded,
                ty: ety,
                addr,
                attrs: step_load_attrs(alias_region, align, esz as u32),
            });
            loaded
        }
        Source::Soa {
            schema,
            field,
            elem,
            table,
            ..
        } => {
            let loaded = func.alloc_value(elem.to_type(), None);
            func.blocks[cur_bi].insts.push(Inst::SoaLoad {
                dst: loaded,
                schema,
                field,
                table,
                index: idx,
            });
            loaded
        }
    };

    for (si, stage) in stages.iter().enumerate() {
        match stage {
            Stage::Map { func: map_fid, env } => {
                let mut call_args = Vec::with_capacity(1 + env.len());
                call_args.push(cur_elem);
                call_args.extend_from_slice(env);
                cur_elem = apply_or_inline_fn(
                    func,
                    cur_bi,
                    inline_snapshots,
                    fn_ret_singles,
                    *map_fid,
                    &call_args,
                );
            }
            Stage::Filter {
                pred: pred_fid,
                env,
            } => {
                let mut call_args = Vec::with_capacity(1 + env.len());
                call_args.push(cur_elem);
                call_args.extend_from_slice(env);
                let keep = apply_or_inline_fn(
                    func,
                    cur_bi,
                    inline_snapshots,
                    fn_ret_singles,
                    *pred_fid,
                    &call_args,
                );
                let pass_id = BlockId(func.blocks.len() as u32);
                func.blocks[cur_bi].term = Term::BrIf {
                    cond: keep,
                    then_target: BranchTarget {
                        block: pass_id,
                        args: vec![],
                    },
                    else_target: BranchTarget {
                        block: step_next_id,
                        args: vec![acc],
                    },
                };
                let f_name = fresh_block_name(used_block_names, format!("pipe{tag}_f{si}"));
                func.blocks.push(Block::with_parts(
                    f_name,
                    vec![],
                    Vec::new(),
                    Term::Ret(Vec::new()),
                ));
                cur_bi = pass_id.0 as usize;
            }
        }
    }

    match sink {
        Sink::Reduce {
            func: step_fid,
            env,
            ..
        } => {
            let mut call_args = Vec::with_capacity(2 + env.len());
            call_args.push(acc);
            call_args.push(cur_elem);
            call_args.extend_from_slice(&env);
            let updated = apply_or_inline_fn(
                func,
                cur_bi,
                inline_snapshots,
                fn_ret_singles,
                step_fid,
                &call_args,
            );
            func.blocks[cur_bi].term = Term::Br(BranchTarget {
                block: step_next_id,
                args: vec![updated],
            });
        }
        Sink::CountEq { needle } => {
            let is_eq = emit_eq_cmp(func, cur_bi, cur_elem, needle);
            let inc = func.alloc_value(Type::U64, None);
            let next_hits = func.alloc_value(Type::U64, None);
            func.blocks[cur_bi].insts.extend([
                Inst::Select {
                    dst: inc,
                    cond: is_eq,
                    then_val: one,
                    else_val: zero,
                },
                Inst::IntBin {
                    dst: next_hits,
                    op: IntBinOp::Add,
                    lhs: acc,
                    rhs: inc,
                    flags: IntFlags::NONE,
                },
            ]);
            func.blocks[cur_bi].term = Term::Br(BranchTarget {
                block: step_next_id,
                args: vec![next_hits],
            });
        }
        Sink::FindEq { needle } => {
            let is_eq = emit_eq_cmp(func, cur_bi, cur_elem, needle);
            func.blocks[cur_bi].term = Term::BrIf {
                cond: is_eq,
                then_target: BranchTarget {
                    block: cont_id,
                    args: vec![idx],
                },
                else_target: BranchTarget {
                    block: step_next_id,
                    args: vec![acc],
                },
            };
        }
        Sink::FindAny { needles } => {
            let mut any_eq = emit_eq_cmp(func, cur_bi, cur_elem, needles[0]);
            for &n in &needles[1..] {
                let eq = emit_eq_cmp(func, cur_bi, cur_elem, n);
                let merged = func.alloc_value(Type::Bool, None);
                func.blocks[cur_bi].insts.push(Inst::IntBin {
                    dst: merged,
                    op: IntBinOp::Or,
                    lhs: any_eq,
                    rhs: eq,
                    flags: IntFlags::NONE,
                });
                any_eq = merged;
            }
            func.blocks[cur_bi].term = Term::BrIf {
                cond: any_eq,
                then_target: BranchTarget {
                    block: cont_id,
                    args: vec![idx],
                },
                else_target: BranchTarget {
                    block: step_next_id,
                    args: vec![acc],
                },
            };
        }
    }
    attach_sink_loc_to_new_blocks(func, bi, first_new_block, &sink_loc);
}

fn apply_or_inline_fn(
    caller: &mut Function,
    cur_bi: usize,
    inline_snapshots: &HashMap<FuncId, Function>,
    fn_ret_singles: &[Type],
    callee_fid: FuncId,
    args: &[ValueId],
) -> ValueId {
    if let Some(callee) = inline_snapshots.get(&callee_fid) {
        let mut inlined = Vec::new();
        let mut inlined_locs = Vec::new();
        let rets = crate::inline::inline_single_block_into(
            caller,
            callee,
            args,
            None,
            &mut inlined,
            &mut inlined_locs,
        );
        caller.blocks[cur_bi].extend_insts_with_locs(inlined, inlined_locs);
        return rets[0];
    }

    let dst = caller.alloc_value(fn_ret_singles[callee_fid.0 as usize], None);
    caller.blocks[cur_bi].push_inst(
        Inst::Call {
            dsts: vec![dst],
            callee: Callee::Func(callee_fid),
            args: args.to_vec(),
            arg_attrs: Vec::new(),
        },
        None,
    );
    dst
}

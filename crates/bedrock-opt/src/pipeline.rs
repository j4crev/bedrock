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

use crate::fresh_block_name;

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
            if let Source::Slice {
                elem,
                base,
                len,
                alias_region,
                align,
            } = &source
            {
                let find_needles: Option<&[ValueId]> = match &sink {
                    Sink::FindEq { needle } => Some(std::slice::from_ref(needle)),
                    Sink::FindAny { needles } => Some(needles.as_slice()),
                    _ => None,
                };
                if let (Some(needles), Some(spec)) = (find_needles, FindSimdSpec::for_elem(*elem)) {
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
    let mut w256_insts = Vec::with_capacity(25);
    let qp0 = func.alloc_value(Type::Ptr, None);
    w256_insts.push(Inst::PtrAdd {
        dst: qp0,
        base,
        offset: w256i,
        inbounds: true,
    });
    let mut qps = [qp0; 4];
    for (slot, off) in [(1, sixtyfour), (2, c128), (3, c192)] {
        let p = func.alloc_value(Type::Ptr, None);
        w256_insts.push(Inst::PtrAdd {
            dst: p,
            base: qp0,
            offset: off,
            inbounds: true,
        });
        qps[slot] = p;
    }
    let mut qpcs = [ValueId(0); 4];
    for lane in 0..4 {
        let qv = func.alloc_value(Type::V64U8, None);
        let qc = func.alloc_value(Type::V64U8, None);
        let qm = func.alloc_value(Type::U64, None);
        let qpc = func.alloc_value(Type::U64, None);
        w256_insts.extend([
            Inst::Load {
                dst: qv,
                ty: Type::V64U8,
                addr: qps[lane],
                attrs: load_attrs_64,
            },
            Inst::Icmp {
                dst: qc,
                op: IcmpOp::Eq,
                lhs: qv,
                rhs: vneedle64,
            },
            Inst::VBitmask { dst: qm, val: qc },
            Inst::Popcnt { dst: qpc, val: qm },
        ]);
        qpcs[lane] = qpc;
    }
    let qs01 = func.alloc_value(Type::U64, None);
    let qs23 = func.alloc_value(Type::U64, None);
    let qsall = func.alloc_value(Type::U64, None);
    let w256h_next = func.alloc_value(Type::U64, None);
    let w256i_next = func.alloc_value(Type::U64, None);
    w256_insts.extend([
        Inst::IntBin {
            dst: qs01,
            op: IntBinOp::Add,
            lhs: qpcs[0],
            rhs: qpcs[1],
            flags: IntFlags::NUW,
        },
        Inst::IntBin {
            dst: qs23,
            op: IntBinOp::Add,
            lhs: qpcs[2],
            rhs: qpcs[3],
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
    ]);
    let w256_body_name = fresh_block_name(used_block_names, format!("pipe{tag}_w256_body"));
    let mut w256_body = Block::with_parts(
        w256_body_name,
        vec![],
        w256_insts,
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

    // w64 and v16 count remainder loops
    let emit_count_vec_stage = |func: &mut Function,
                                used_block_names: &mut HashSet<String>,
                                stage_name: &str,
                                loop_id: BlockId,
                                body_id: BlockId,
                                next_stage_id: BlockId,
                                vec_ty: Type,
                                mask_ty: Type,
                                stride: ValueId,
                                vneedle: ValueId,
                                load_attrs: MemAttrs| {
        let idx = func.alloc_value(Type::U64, None);
        let hits = func.alloc_value(Type::U64, None);
        let rem = func.alloc_value(Type::U64, None);
        let in_loop = func.alloc_value(Type::Bool, None);
        let lname = fresh_block_name(used_block_names, format!("pipe{tag}_{stage_name}_loop"));
        func.blocks.push(Block::with_parts(
            lname,
            vec![idx, hits],
            vec![
                Inst::IntBin {
                    dst: rem,
                    op: IntBinOp::Sub,
                    lhs: len,
                    rhs: idx,
                    flags: IntFlags::NUW,
                },
                Inst::Icmp {
                    dst: in_loop,
                    op: IcmpOp::Uge,
                    lhs: rem,
                    rhs: stride,
                },
            ],
            Term::BrIf {
                cond: in_loop,
                then_target: BranchTarget {
                    block: body_id,
                    args: vec![],
                },
                else_target: BranchTarget {
                    block: next_stage_id,
                    args: vec![idx, hits],
                },
            },
        ));

        let addr = func.alloc_value(Type::Ptr, None);
        let chunk = func.alloc_value(vec_ty, None);
        let cmp = func.alloc_value(vec_ty, None);
        let mask = func.alloc_value(mask_ty, None);
        let pop = func.alloc_value(mask_ty, None);
        let mut body_insts = vec![
            Inst::PtrAdd {
                dst: addr,
                base,
                offset: idx,
                inbounds: true,
            },
            Inst::Load {
                dst: chunk,
                ty: vec_ty,
                addr,
                attrs: load_attrs,
            },
            Inst::Icmp {
                dst: cmp,
                op: IcmpOp::Eq,
                lhs: chunk,
                rhs: vneedle,
            },
            Inst::VBitmask {
                dst: mask,
                val: cmp,
            },
            Inst::Popcnt {
                dst: pop,
                val: mask,
            },
        ];
        let pop64 = if mask_ty == Type::U64 {
            pop
        } else {
            let p64 = func.alloc_value(Type::U64, None);
            body_insts.push(Inst::Zext {
                dst: p64,
                ty: Type::U64,
                val: pop,
            });
            p64
        };
        let hits_next = func.alloc_value(Type::U64, None);
        let idx_next = func.alloc_value(Type::U64, None);
        body_insts.extend([
            Inst::IntBin {
                dst: hits_next,
                op: IntBinOp::Add,
                lhs: hits,
                rhs: pop64,
                flags: IntFlags::NONE,
            },
            Inst::IntBin {
                dst: idx_next,
                op: IntBinOp::Add,
                lhs: idx,
                rhs: stride,
                flags: IntFlags::NUW,
            },
        ]);
        let bname = fresh_block_name(used_block_names, format!("pipe{tag}_{stage_name}_body"));
        func.blocks.push(Block::with_parts(
            bname,
            vec![],
            body_insts,
            Term::Br(BranchTarget {
                block: loop_id,
                args: vec![idx_next, hits_next],
            }),
        ));
    };

    emit_count_vec_stage(
        func,
        used_block_names,
        "w64",
        w64_loop_id,
        w64_body_id,
        v16_loop_id,
        Type::V64U8,
        Type::U64,
        sixtyfour,
        vneedle64,
        load_attrs_64,
    );
    emit_count_vec_stage(
        func,
        used_block_names,
        "v16",
        v16_loop_id,
        v16_body_id,
        tail_loop_id,
        Type::V16U8,
        Type::I32,
        sixteen,
        vneedle16,
        load_attrs_16,
    );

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
    crate::emit_elem_addr(func, base, idx, elem_bytes as i64, stride_const, out)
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

fn emit_eq_any(
    func: &mut Function,
    out: &mut Vec<Inst>,
    val: ValueId,
    needles: &[ValueId],
    res_ty: Type,
) -> ValueId {
    let mut acc = func.alloc_value(res_ty, None);
    out.push(Inst::Icmp {
        dst: acc,
        op: IcmpOp::Eq,
        lhs: val,
        rhs: needles[0],
    });
    for &n in &needles[1..] {
        let eq = func.alloc_value(res_ty, None);
        let merged = func.alloc_value(res_ty, None);
        out.push(Inst::Icmp {
            dst: eq,
            op: IcmpOp::Eq,
            lhs: val,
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

fn emit_vec_eq_any(
    func: &mut Function,
    out: &mut Vec<Inst>,
    vec_val: ValueId,
    vneedles: &[ValueId],
    vec_ty: Type,
) -> ValueId {
    emit_eq_any(func, out, vec_val, vneedles, vec_ty)
}

fn emit_scalar_eq_any(
    func: &mut Function,
    out: &mut Vec<Inst>,
    elem: ValueId,
    needles: &[ValueId],
) -> ValueId {
    emit_eq_any(func, out, elem, needles, Type::Bool)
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

    let emit_mask_branch = |func: &mut Function,
                            used_block_names: &mut HashSet<String>,
                            suffix: &str,
                            vec_val: ValueId,
                            then_blk: BlockId,
                            else_blk: BlockId|
     -> ValueId {
        let m = func.alloc_value(wide_mask_ty, None);
        let hit = func.alloc_value(Type::Bool, None);
        let name = fresh_block_name(used_block_names, format!("find{tag}_{suffix}"));
        func.blocks.push(Block::with_parts(
            name,
            vec![],
            vec![
                Inst::VBitmask {
                    dst: m,
                    val: vec_val,
                },
                Inst::Icmp {
                    dst: hit,
                    op: IcmpOp::Ne,
                    lhs: m,
                    rhs: c_wide_zero_mask,
                },
            ],
            Term::BrIf {
                cond: hit,
                then_target: BranchTarget {
                    block: then_blk,
                    args: vec![],
                },
                else_target: BranchTarget {
                    block: else_blk,
                    args: vec![],
                },
            },
        ));
        m
    };

    if spec.unroll == 2 {
        let m0 = emit_mask_branch(
            func,
            used_block_names,
            "u_hit",
            eqs[0],
            unroll_hit_ids[0],
            unroll_hit_ids[1],
        );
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
        let _ = emit_mask_branch(
            func,
            used_block_names,
            "u_hit",
            or01,
            unroll_hit_ids[0],
            unroll_hit_ids[1],
        );
        let m0 = emit_mask_branch(
            func,
            used_block_names,
            "u_hit01",
            eqs[0],
            unroll_hit_ids[2],
            unroll_hit_ids[3],
        );
        let m2 = emit_mask_branch(
            func,
            used_block_names,
            "u_hit23",
            eqs[2],
            unroll_hit_ids[4],
            unroll_hit_ids[5],
        );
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

    // 4 & 5. Single wide and optional narrow vector remainder find loops.
    let emit_vec_find_loop = |func: &mut Function,
                              used_block_names: &mut HashSet<String>,
                              stage: &str,
                              (loop_id, body_id, hit_id): (BlockId, BlockId, BlockId),
                              next_id: BlockId,
                              vec_ty: Type,
                              mask_ty: Type,
                              c_lanes: ValueId,
                              c_zero: ValueId,
                              vneedles: &[ValueId],
                              load_attrs: MemAttrs| {
        let idx = func.alloc_value(Type::U64, None);
        let rem = func.alloc_value(Type::U64, None);
        let in_loop = func.alloc_value(Type::Bool, None);
        let loop_name = fresh_block_name(used_block_names, format!("find{tag}_{stage}_loop"));
        func.blocks.push(Block::with_parts(
            loop_name,
            vec![idx],
            vec![
                Inst::IntBin {
                    dst: rem,
                    op: IntBinOp::Sub,
                    lhs: len,
                    rhs: idx,
                    flags: IntFlags::NUW,
                },
                Inst::Icmp {
                    dst: in_loop,
                    op: IcmpOp::Uge,
                    lhs: rem,
                    rhs: c_lanes,
                },
            ],
            Term::BrIf {
                cond: in_loop,
                then_target: BranchTarget {
                    block: body_id,
                    args: vec![],
                },
                else_target: BranchTarget {
                    block: next_id,
                    args: vec![idx],
                },
            },
        ));

        let mut b_insts = Vec::new();
        let ptr = emit_scaled_ptr(func, &mut b_insts, base, idx, spec.elem_bytes, stride_const);
        let chunk = func.alloc_value(vec_ty, None);
        let mask = func.alloc_value(mask_ty, None);
        let hit = func.alloc_value(Type::Bool, None);
        let idx_next = func.alloc_value(Type::U64, None);
        b_insts.push(Inst::Load {
            dst: chunk,
            ty: vec_ty,
            addr: ptr,
            attrs: load_attrs,
        });
        let eq = emit_vec_eq_any(func, &mut b_insts, chunk, vneedles, vec_ty);
        b_insts.extend([
            Inst::VBitmask { dst: mask, val: eq },
            Inst::Icmp {
                dst: hit,
                op: IcmpOp::Ne,
                lhs: mask,
                rhs: c_zero,
            },
            Inst::IntBin {
                dst: idx_next,
                op: IntBinOp::Add,
                lhs: idx,
                rhs: c_lanes,
                flags: IntFlags::NUW,
            },
        ]);
        let body_name = fresh_block_name(used_block_names, format!("find{tag}_{stage}_body"));
        func.blocks.push(Block::with_parts(
            body_name,
            vec![],
            b_insts,
            Term::BrIf {
                cond: hit,
                then_target: BranchTarget {
                    block: hit_id,
                    args: vec![],
                },
                else_target: BranchTarget {
                    block: loop_id,
                    args: vec![idx_next],
                },
            },
        ));

        let mut h_insts = Vec::new();
        let tz = emit_ctz_as_u64(func, &mut h_insts, mask, mask_ty);
        let pos = func.alloc_value(Type::U64, None);
        h_insts.push(Inst::IntBin {
            dst: pos,
            op: IntBinOp::Add,
            lhs: idx,
            rhs: tz,
            flags: IntFlags::NUW,
        });
        let hit_name = fresh_block_name(used_block_names, format!("find{tag}_{stage}_hit"));
        func.blocks.push(Block::with_parts(
            hit_name,
            vec![],
            h_insts,
            Term::Br(BranchTarget {
                block: cont_id,
                args: vec![pos],
            }),
        ));
    };

    let after_single_id = narrow_ids.map(|(l, _, _)| l).unwrap_or(tail_loop_id);
    emit_vec_find_loop(
        func,
        used_block_names,
        "s",
        (single_loop_id, single_body_id, single_hit_id),
        after_single_id,
        spec.wide_vec,
        wide_mask_ty,
        c_wide_lanes,
        c_wide_zero_mask,
        &vneedles_wide,
        wide_load_attrs,
    );

    if let (Some((nvec, nmask_ty, c_nlanes, c_nzero, vneedles_narrow)), Some(n_ids)) =
        (narrow_setup, narrow_ids)
    {
        emit_vec_find_loop(
            func,
            used_block_names,
            "n",
            n_ids,
            tail_loop_id,
            nvec,
            nmask_ty,
            c_nlanes,
            c_nzero,
            &vneedles_narrow,
            narrow_load_attrs,
        );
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
            let mut slice_insts = Vec::new();
            let addr = crate::emit_elem_addr(func, base, idx, esz, None, &mut slice_insts);
            let loaded = func.alloc_value(ety, None);
            slice_insts.push(Inst::Load {
                dst: loaded,
                ty: ety,
                addr,
                attrs: step_load_attrs(alias_region, align, esz as u32),
            });
            func.blocks[cur_bi].insts.extend(slice_insts);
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

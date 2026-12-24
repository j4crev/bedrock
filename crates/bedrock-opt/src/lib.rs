pub mod bounds;
pub mod div_opt;
pub mod inline;
pub mod pipeline;
pub mod region;
pub mod soa;

use std::collections::{HashMap, HashSet};

use bedrock_ir::{
    format_module, verify_module, Block, BlockId, Callee, FuncId, Function, Inst, IntBinOp,
    IntFlags, Module, SourceLoc, Term, Type, ValueId,
};

/// Generates a unique block name not present in `used`, inserting and returning it.
pub(crate) fn fresh_block_name(used: &mut HashSet<String>, base: impl Into<String>) -> String {
    let base = base.into();
    if used.insert(base.clone()) {
        return base;
    }
    let mut n = 1u32;
    loop {
        let cand = format!("{base}_{n}");
        if used.insert(cand.clone()) {
            return cand;
        }
        n += 1;
    }
}

/// Pushes a basic block where every instruction and the terminator share `loc`.
pub(crate) fn push_block_with_loc(
    func: &mut Function,
    name: String,
    params: Vec<ValueId>,
    insts: Vec<Inst>,
    term: Term,
    loc: Option<SourceLoc>,
) -> BlockId {
    let id = BlockId(func.blocks.len() as u32);
    let mut blk = Block::with_parts(name, params, Vec::new(), term);
    let locs = vec![loc.clone(); insts.len()];
    blk.set_insts_with_locs(insts, locs);
    blk.term_loc = loc;
    func.blocks.push(blk);
    id
}

/// Rewrites every SSA operand use in `block` (all instructions + terminator).
pub(crate) fn remap_block_uses(block: &mut Block, mut f: impl FnMut(ValueId) -> ValueId) {
    for inst in &mut block.insts {
        inst.visit_uses_mut(|v| *v = f(*v));
    }
    block.term.visit_uses_mut(|v| *v = f(*v));
}

/// Rewrites every SSA operand use in `func` (all blocks + `debug_vars`).
pub(crate) fn remap_func_uses(func: &mut Function, mut f: impl FnMut(ValueId) -> ValueId) {
    for block in &mut func.blocks {
        remap_block_uses(block, &mut f);
    }
    for dv in &mut func.debug_vars {
        dv.value = f(dv.value);
    }
}

/// Emits `base + index * elem_bytes` (`ptr_add inbounds`), reusing `stride_const` if provided.
pub(crate) fn emit_elem_addr(
    func: &mut Function,
    base: ValueId,
    index: ValueId,
    elem_bytes: i64,
    stride_const: Option<ValueId>,
    out: &mut Vec<Inst>,
) -> ValueId {
    let byte_off = if elem_bytes == 1 {
        index
    } else {
        let stride = match stride_const {
            Some(s) => s,
            None => {
                let s = func.alloc_value(Type::U64, None);
                out.push(Inst::IConst {
                    dst: s,
                    ty: Type::U64,
                    value: elem_bytes as i128,
                });
                s
            }
        };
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
        base,
        offset: byte_off,
        inbounds: true,
    });
    addr
}

/// Static classification of an optional custom allocator/deallocator function-pointer hook.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum HookKind {
    /// Statically absent (`None`) or constant null pointer -> call libc directly.
    Libc,
    /// Statically non-null `func_addr` -> call indirectly with no null check.
    Direct(ValueId),
    /// Dynamic function pointer -> runtime null check falling back to libc.
    Dynamic(ValueId),
}

/// Per-function facts for classifying custom allocator/deallocator hooks (`soa`, `region`).
pub(crate) struct HookInfo {
    func_addr_vals: HashSet<ValueId>,
    null_ptr_vals: HashSet<ValueId>,
}

impl HookInfo {
    pub(crate) fn scan_func(func: &Function) -> Self {
        let mut func_addr_vals = HashSet::new();
        let mut null_ptr_vals = HashSet::new();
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
        Self {
            func_addr_vals,
            null_ptr_vals,
        }
    }

    pub(crate) fn classify(&self, hook: Option<ValueId>) -> HookKind {
        match hook {
            None => HookKind::Libc,
            Some(v) if self.null_ptr_vals.contains(&v) => HookKind::Libc,
            Some(v) if self.func_addr_vals.contains(&v) => HookKind::Direct(v),
            Some(v) => HookKind::Dynamic(v),
        }
    }

    pub(crate) fn needs_libc(&self, hook: Option<ValueId>) -> bool {
        !matches!(self.classify(hook), HookKind::Direct(_))
    }
}

/// Resolved libc (or user-overridden) helper target for lowering passes (`soa`, `region`),
/// avoiding `DuplicateLinkerSymbol` collisions when user IR already declares the same C symbol
/// with compatible ABI types (e.g. `i64` vs `u64`, or non-void return on `free`).
#[derive(Clone, Debug)]
pub(crate) struct LibcTarget {
    pub callee: Callee,
    pub param_tys: Vec<Type>,
    pub ret_tys: Vec<Type>,
}

fn abi_compat_param(have: Type, want: Type) -> bool {
    have == want
        || matches!(
            (have, want),
            (Type::I64, Type::U64)
                | (Type::U64, Type::I64)
                | (Type::I32, Type::U32)
                | (Type::U32, Type::I32)
        )
}

fn abi_compat_ret(have: &[Type], want: Type) -> bool {
    if want == Type::Void {
        // Any return value(s) from e.g. a user-declared `free` can be safely discarded.
        true
    } else {
        have.len() == 1 && abi_compat_param(have[0], want)
    }
}

pub(crate) fn resolve_or_ensure_libc(
    module: &mut Module,
    sym: &str,
    want_params: &[Type],
    want_ret: Type,
) -> LibcTarget {
    // 1. Reuse an existing extern with the exact same linker symbol and compatible ABI.
    if let Some((idx, ext)) = module.externs.iter().enumerate().find(|(_, e)| {
        e.symbol == sym
            && !e.variadic
            && e.param_attrs.iter().all(Option::is_none)
            && e.params.len() == want_params.len()
            && e.params
                .iter()
                .zip(want_params.iter())
                .all(|(&h, &w)| abi_compat_param(h, w))
            && abi_compat_ret(&e.rets, want_ret)
    }) {
        return LibcTarget {
            callee: Callee::Extern(bedrock_ir::ExternId(idx as u32)),
            param_tys: ext.params.clone(),
            ret_tys: ext.rets.clone(),
        };
    }

    // 2. Reuse a user-defined non-tail Bedrock function exporting/providing the same linker symbol.
    if let Some((idx, f)) = module.functions.iter().enumerate().find(|(_, f)| {
        f.linker_symbol() == sym
            && !f.is_tail
            && f.param_attrs.iter().all(Option::is_none)
            && f.params.len() == want_params.len()
            && f.params
                .iter()
                .zip(want_params.iter())
                .all(|(&p, &w)| abi_compat_param(f.value_type(p).unwrap_or(Type::Void), w))
            && abi_compat_ret(&f.rets, want_ret)
    }) {
        let param_tys = f
            .params
            .iter()
            .map(|&p| f.value_type(p).unwrap_or(Type::Void))
            .collect();
        return LibcTarget {
            callee: Callee::Func(FuncId(idx as u32)),
            param_tys,
            ret_tys: f.rets.clone(),
        };
    }

    // 3. Otherwise declare the standard libc extern.
    let ext = module.ensure_extern(sym, want_params.to_vec(), want_ret);
    let ret_tys = if want_ret == Type::Void {
        Vec::new()
    } else {
        vec![want_ret]
    };
    LibcTarget {
        callee: Callee::Extern(ext),
        param_tys: want_params.to_vec(),
        ret_tys,
    }
}

pub(crate) fn emit_libc_call(
    func: &mut Function,
    target: &LibcTarget,
    args: Vec<ValueId>,
    want_dst: Option<ValueId>,
    insts: &mut Vec<Inst>,
) {
    let norm_ty = |t: Type| match t {
        Type::Soa(_) | Type::Region => Type::Ptr,
        other => other,
    };
    let mut adapted_args = Vec::with_capacity(args.len());
    for (arg, &target_ty) in args.into_iter().zip(target.param_tys.iter()) {
        let arg_ty = norm_ty(func.value_type(arg).unwrap_or(target_ty));
        if arg_ty == target_ty {
            adapted_args.push(arg);
        } else {
            let cast = func.alloc_value(target_ty, None);
            insts.push(Inst::Bitcast {
                dst: cast,
                ty: target_ty,
                val: arg,
            });
            adapted_args.push(cast);
        }
    }

    match want_dst {
        Some(dst) => {
            let dst_ty = norm_ty(func.value_type(dst).unwrap_or(Type::Ptr));
            let ret_ty = target.ret_tys.first().copied().unwrap_or(dst_ty);
            if ret_ty == dst_ty {
                insts.push(Inst::Call {
                    dsts: vec![dst],
                    callee: target.callee,
                    args: adapted_args,
                    arg_attrs: Vec::new(),
                });
            } else {
                let raw = func.alloc_value(ret_ty, None);
                insts.push(Inst::Call {
                    dsts: vec![raw],
                    callee: target.callee,
                    args: adapted_args,
                    arg_attrs: Vec::new(),
                });
                insts.push(Inst::Bitcast {
                    dst,
                    ty: dst_ty,
                    val: raw,
                });
            }
        }
        None => {
            let dsts: Vec<ValueId> = target
                .ret_tys
                .iter()
                .map(|&ty| func.alloc_value(ty, None))
                .collect();
            insts.push(Inst::Call {
                dsts,
                callee: target.callee,
                args: adapted_args,
                arg_attrs: Vec::new(),
            });
        }
    }
}

/// Configuration for the Bedrock optimization & lowering pipeline.
#[derive(Clone, Debug)]
pub struct OptConfig {
    pub lower_pipelines: bool,
    pub lower_soa: bool,
    pub lower_regions: bool,
    pub inline: bool,
    pub elim_bounds_checks: bool,
    pub const_fold: bool,
    pub dce: bool,
    /// When `true`, runs `verify_module` after every individual optimization/lowering pass
    /// to catch pass bugs immediately (panics with the offending pass name on violation).
    pub verify_each_pass: bool,
}

/// Snapshot of canonical `.brir` text captured before or after an individual `bedrock-opt` pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassSnapshot {
    pub pass: &'static str,
    pub ir: String,
}

impl Default for OptConfig {
    fn default() -> Self {
        Self {
            lower_pipelines: true,
            lower_soa: true,
            lower_regions: true,
            inline: true,
            elim_bounds_checks: true,
            const_fold: true,
            dce: true,
            verify_each_pass: cfg!(debug_assertions),
        }
    }
}

fn check_pass_invariant(module: &Module, pass: &str, enabled: bool) {
    if enabled {
        if let Err(err) = verify_module(module) {
            panic!("bedrock-opt internal invariant violated after pass `{pass}`: {err}");
        }
    }
}

fn run_pipeline(module: &mut Module, cfg: &OptConfig, mut trace: Option<&mut Vec<PassSnapshot>>) {
    let mut run_pass = |enabled: bool, name: &'static str, f: fn(&mut Module)| {
        if enabled {
            f(module);
            check_pass_invariant(module, name, cfg.verify_each_pass);
            if let Some(t) = trace.as_deref_mut() {
                t.push(PassSnapshot {
                    pass: name,
                    ir: format_module(module),
                });
            }
        }
    };

    // Lower SoA first so `stream_soa` columns become contiguous `stream_slice`s and
    // automatically inherit pipeline fusion + widened auto-SIMD fast paths.
    run_pass(cfg.lower_soa, "soa_lowering", soa::lower_soa_module);
    run_pass(
        cfg.lower_pipelines,
        "pipeline_fusion",
        pipeline::lower_pipelines_module,
    );
    run_pass(
        cfg.lower_regions,
        "region_lowering",
        region::lower_regions_module,
    );
    run_pass(cfg.inline, "inline_and_tce", inline::inline_small_functions);
    run_pass(cfg.const_fold, "const_fold", |m| {
        for func in &mut m.functions {
            const_fold_func(func);
        }
    });
    run_pass(
        cfg.elim_bounds_checks,
        "bounds_check_elim",
        bounds::eliminate_bounds_checks_module,
    );
    run_pass(
        cfg.const_fold,
        "div_strength_reduce",
        div_opt::strength_reduce_div_module,
    );
    run_pass(cfg.dce, "dce", |m| {
        for func in &mut m.functions {
            dce_func(func);
        }
    });
}

/// Runs the optimization and High-IR → Low-IR lowering pipeline over a verified `Module`.
pub fn optimize_module(module: &mut Module, cfg: &OptConfig) {
    run_pipeline(module, cfg, None);
}

/// Runs the optimization pipeline while capturing canonical `.brir` snapshots after each pass.
/// Useful for debugging frontends, snapshot testing, and `bedrock opt --dump-passes`.
pub fn optimize_module_with_trace(module: &mut Module, cfg: &OptConfig) -> Vec<PassSnapshot> {
    let mut trace = vec![PassSnapshot {
        pass: "input",
        ir: format_module(module),
    }];
    run_pipeline(module, cfg, Some(&mut trace));
    trace
}

fn const_fold_func(func: &mut Function) {
    let has_int_bin = func
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| matches!(i, Inst::IntBin { .. })));
    if !has_int_bin {
        return;
    }

    let mut consts: HashMap<ValueId, (Type, i128)> = HashMap::new();
    let (_, rpo) = bedrock_ir::cfg::compute_rpo(func);

    for bi in rpo {
        for inst in &mut func.blocks[bi].insts {
            match *inst {
                Inst::IConst { dst, ty, value } => {
                    consts.insert(dst, (ty, value));
                }
                Inst::IntBin {
                    dst, op, lhs, rhs, ..
                } => {
                    if let (Some(&(ty, lv)), Some(&(_, rv))) = (consts.get(&lhs), consts.get(&rhs))
                    {
                        if let Some(folded) = eval_int_bin(ty, op, lv, rv) {
                            *inst = Inst::IConst {
                                dst,
                                ty,
                                value: folded,
                            };
                            consts.insert(dst, (ty, folded));
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

fn eval_int_bin(ty: Type, op: IntBinOp, lhs: i128, rhs: i128) -> Option<i128> {
    if ty == Type::Bool {
        let lb = (lhs != 0) as i128;
        let rb = (rhs != 0) as i128;
        return match op {
            IntBinOp::And => Some(lb & rb),
            IntBinOp::Or => Some(lb | rb),
            IntBinOp::Xor => Some(lb ^ rb),
            _ => None,
        };
    }
    if !ty.is_int() {
        return None;
    }
    let bits = ty.bit_width()?;
    let mask_u128 = if bits == 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    let lhs_u = (lhs as u128) & mask_u128;
    let rhs_u = (rhs as u128) & mask_u128;
    let sext = |v: u128| -> i128 {
        let shift = 128 - bits;
        ((v << shift) as i128) >> shift
    };

    let masked_shift = if matches!(op, IntBinOp::Shl | IntBinOp::Ushr | IntBinOp::Sshr) {
        if rhs_u >= bits as u128 {
            return None;
        }
        rhs_u as u32
    } else {
        0
    };

    let raw_u: u128 = match op {
        IntBinOp::Add => lhs_u.wrapping_add(rhs_u),
        IntBinOp::Sub => lhs_u.wrapping_sub(rhs_u),
        IntBinOp::Mul => lhs_u.wrapping_mul(rhs_u),
        IntBinOp::And => lhs_u & rhs_u,
        IntBinOp::Or => lhs_u | rhs_u,
        IntBinOp::Xor => lhs_u ^ rhs_u,
        IntBinOp::Shl => lhs_u.wrapping_shl(masked_shift),
        IntBinOp::Ushr => lhs_u >> masked_shift,
        IntBinOp::Sshr => (sext(lhs_u) >> masked_shift) as u128,
        IntBinOp::Rotl => {
            let sh = (rhs as u32) % bits;
            if sh == 0 {
                lhs_u
            } else {
                (lhs_u << sh) | (lhs_u >> (bits - sh))
            }
        }
        IntBinOp::Rotr => {
            let sh = (rhs as u32) % bits;
            if sh == 0 {
                lhs_u
            } else {
                (lhs_u >> sh) | (lhs_u << (bits - sh))
            }
        }
        IntBinOp::Sdiv | IntBinOp::Udiv | IntBinOp::Srem | IntBinOp::Urem => return None,
    } & mask_u128;

    let res = match ty {
        Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::I128 => sext(raw_u),
        Type::U8 | Type::U16 | Type::U32 | Type::U64 | Type::U128 => raw_u as i128,
        _ => return None,
    };
    Some(res)
}

fn dce_func(func: &mut Function) {
    let num_vals = func.value_types.len();
    let mut use_count = vec![0u32; num_vals];
    let mut def_loc: Vec<Option<(usize, usize)>> = vec![None; num_vals];

    for (bi, block) in func.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            for &d in inst.results() {
                if let Some(slot) = def_loc.get_mut(d.0 as usize) {
                    *slot = Some((bi, ii));
                }
            }
            inst.visit_uses(|v| {
                if let Some(c) = use_count.get_mut(v.0 as usize) {
                    *c = c.saturating_add(1);
                }
            });
        }
        block.term.visit_uses(|v| {
            if let Some(c) = use_count.get_mut(v.0 as usize) {
                *c = c.saturating_add(1);
            }
        });
    }

    let mut dead: Vec<Vec<bool>> = func
        .blocks
        .iter()
        .map(|b| vec![false; b.insts.len()])
        .collect();
    let mut worklist: Vec<(usize, usize)> = Vec::new();

    for (bi, block) in func.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            let res = inst.results();
            if !is_side_effecting(inst)
                && !res.is_empty()
                && res.iter().all(|d| use_count[d.0 as usize] == 0)
            {
                worklist.push((bi, ii));
            }
        }
    }

    if worklist.is_empty() {
        return;
    }

    while let Some((bi, ii)) = worklist.pop() {
        if dead[bi][ii] {
            continue;
        }
        dead[bi][ii] = true;
        func.blocks[bi].insts[ii].visit_uses(|v| {
            let idx = v.0 as usize;
            if idx >= use_count.len() {
                return;
            }
            use_count[idx] = use_count[idx].saturating_sub(1);
            if use_count[idx] == 0 {
                if let Some((dbi, dii)) = def_loc[idx] {
                    if !dead[dbi][dii] {
                        let dinst = &func.blocks[dbi].insts[dii];
                        let dres = dinst.results();
                        if !is_side_effecting(dinst)
                            && !dres.is_empty()
                            && dres.iter().all(|d| use_count[d.0 as usize] == 0)
                        {
                            worklist.push((dbi, dii));
                        }
                    }
                }
            }
        });
    }

    let mut dead_vals: std::collections::HashSet<ValueId> = std::collections::HashSet::new();
    for (bi, block) in func.blocks.iter_mut().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if dead[bi][ii] {
                for &d in inst.results() {
                    dead_vals.insert(d);
                }
            }
        }
        let keep: Vec<bool> = dead[bi].iter().map(|&d| !d).collect();
        block.retain_insts(&keep);
    }
    if !dead_vals.is_empty() && !func.debug_vars.is_empty() {
        func.debug_vars.retain(|dv| !dead_vals.contains(&dv.value));
    }
}

fn is_side_effecting(inst: &Inst) -> bool {
    matches!(
        inst,
        Inst::Store { .. }
            | Inst::Memcpy { .. }
            | Inst::Memmove { .. }
            | Inst::Memset { .. }
            | Inst::Memcmp { .. }
            | Inst::Memeq { .. }
            | Inst::AtomicLoad { .. }
            | Inst::AtomicStore { .. }
            | Inst::AtomicRmw { .. }
            | Inst::AtomicCmpxchg { .. }
            | Inst::Fence { .. }
            | Inst::Call { .. }
            | Inst::CallIndirect { .. }
            | Inst::Load { .. }
            | Inst::StackAlloc { .. }
            | Inst::TrapIf { .. }
            | Inst::Assume { .. }
            | Inst::InlineAsm {
                side_effects: true,
                ..
            }
            | Inst::IntBin {
                op: IntBinOp::Sdiv | IntBinOp::Udiv | IntBinOp::Srem | IntBinOp::Urem,
                ..
            }
    ) || inst.is_soa_op()
        || inst.is_region_op()
        || matches!(
            inst,
            Inst::StreamReduce { .. }
                | Inst::StreamCountEq { .. }
                | Inst::StreamFindEq { .. }
                | Inst::StreamFindAny { .. }
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use bedrock_ir::{format_module, parse_module, verify_module};

    #[test]
    fn folds_constants_and_eliminates_dead_code() {
        let src = r#"
fn @calc() -> i64 {
  entry:
    %a = iconst i64 20
    %b = iconst i64 22
    %sum = add %a, %b
    %unused = mul %a, %b
    ret %sum
}
"#;
        let mut m = parse_module(src).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        verify_module(&m).unwrap();
        assert_eq!(m.functions[0].blocks[0].insts.len(), 1);
        assert!(matches!(
            m.functions[0].blocks[0].insts[0],
            Inst::IConst { value: 42, .. }
        ));
    }

    #[test]
    fn eliminates_redundant_bounds_checks_and_preserves_unproven_ones() {
        let src = r#"
fn @sum_checked(%p: ptr, %len: u64, %raw_idx: u64, %unproven: u64) -> u64 {
  entry:
    %z = iconst u64 0
    %one = iconst u64 1
    %mask7 = iconst u64 7
    %c8 = iconst u64 8
    %masked = and %raw_idx, %mask7
    %bad_mask = icmp uge %masked, %c8
    trap_if %bad_mask, "masked_check"
    %bad_unproven = icmp uge %unproven, %len
    trap_if %bad_unproven, "unproven_check"
    ; Duplicate dominating check on %unproven must be eliminated!
    %dup_unproven = icmp uge %unproven, %len
    trap_if %dup_unproven, "dup_unproven_check"
    br hdr(%z, %z)

  hdr(%i: u64, %acc: u64):
    %in_b = icmp ult %i, %len
    br_if %in_b, body(), done(%acc)

  body:
    ; Provably redundant inside `i < len` loop!
    %oob = icmp uge %i, %len
    trap_if %oob, "loop_oob_check"
    %ptr = ptr_add %p, %i
    %b = load u8 %ptr
    %b64 = zext u64 %b
    %acc1 = add %acc, %b64
    %i1 = add %i, %one
    br hdr(%i1, %acc1)

  done(%res: u64):
    ret %res
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        verify_module(&m).unwrap();
        let text = format_module(&m);
        assert!(
            !text.contains("masked_check"),
            "bitmask bounds check should be eliminated:\n{text}"
        );
        assert!(
            !text.contains("loop_oob_check"),
            "loop bounds check should be eliminated:\n{text}"
        );
        assert!(
            !text.contains("dup_unproven_check"),
            "duplicate bounds check should be eliminated:\n{text}"
        );
        assert!(
            text.contains("unproven_check"),
            "unproven check must be preserved:\n{text}"
        );
    }

    #[test]
    fn lowers_scoped_regions_to_valid_low_ir() {
        let src = r#"
fn @use_region(%n: u64) -> u64 {
  entry:
    %r = region_enter
    %p = region_alloc %r, %n, align 16
    store u64 %p, %n
    %v = load u64 %p
    region_exit %r
    ret %v
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        verify_module(&m).unwrap();
        let text = format_module(&m);
        assert!(!text.contains("= region_enter"), "{text}");
        assert!(!text.contains("= region_alloc"), "{text}");
        assert!(!text.contains("region_exit "), "{text}");
        assert!(text.contains("extern fn @malloc"), "{text}");
        assert!(text.contains("extern fn @free"), "{text}");
    }

    #[test]
    fn lowers_soa_and_eliminates_dead_column() {
        let src = r#"
soa @Users { age: u64, score: u64, dead_flags: u64 }

fn @query(%n: u64) -> u64 {
  entry:
    %tbl = soa_alloc @Users, %n
    %idx = iconst u64 0
    %age = iconst u64 25
    %score = iconst u64 100
    %flags = iconst u64 999
    soa_store @Users.age %tbl, %idx, %age
    soa_store @Users.score %tbl, %idx, %score
    soa_store @Users.dead_flags %tbl, %idx, %flags
    %s = soa_load @Users.score %tbl, %idx
    soa_free %tbl
    ret %s
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        verify_module(&m).unwrap();

        let text = format_module(&m);
        assert!(text.contains("soa_Users_score"), "{text}");
        assert!(!text.contains("soa_Users_age"), "{text}");
        assert!(!text.contains("soa_Users_dead_flags"), "{text}");
        assert!(!text.contains("999"), "{text}");
        assert!(text.contains("aligned_alloc"), "{text}");
        assert!(text.contains("@free("), "{text}");
        assert!(text.contains("[region="), "{text}");
    }

    #[test]
    fn auto_vectorizes_count_eq_widened_and_find_eq_with_ctz() {
        let src = r#"
fn @count_nl(%base: ptr, %len: u64, %nl: u8) -> u64 {
  entry:
    %s = stream_slice u8 %base, %len
    %hits = stream_count_eq %s, %nl
    ret %hits
}

fn @find_nl(%base: ptr, %len: u64, %nl: u8) -> u64 {
  entry:
    %s = stream_slice u8 %base, %len
    %pos = stream_find_eq %s, %nl
    ret %pos
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        verify_module(&m).unwrap();

        let text = format_module(&m);
        assert!(
            text.contains("w64_body"),
            "expected 64B widened SIMD loop:\n{text}"
        );
        assert!(
            text.contains("ctz"),
            "expected hardware ctz in find_nl:\n{text}"
        );
        assert!(!text.contains("stream_"), "{text}");
    }

    #[test]
    fn general_inliner_works_end_to_end() {
        let src = r#"
fn @add_const(%x: u64) -> u64 {
  entry:
    %k = iconst u64 7
    %r = add %x, %k
    ret %r
}

fn @loop_test(%n: u64) -> u64 {
  entry:
    %z = iconst u64 0
    %one = iconst u64 1
    br loop(%z, %z)

  loop(%i: u64, %acc: u64):
    %cond = icmp ult %i, %n
    br_if %cond, body(), done(%acc)

  body:
    %inc = call @add_const(%acc)
    %next_i = add %i, %one
    br loop(%next_i, %inc)

  done(%out: u64):
    ret %out
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        verify_module(&m).unwrap();

        let text = format_module(&m);
        let loop_fn = text.split("fn @loop_test").nth(1).unwrap();
        // General inliner must have eliminated `call @add_const`.
        assert!(
            !loop_fn.contains("call @add_const"),
            "expected inlining:\n{loop_fn}"
        );
    }

    #[test]
    fn tail_call_inlining_and_self_tce_convert_dispatcher_to_loop() {
        let src = r#"
tail fn @op_inc(%n: u64, %acc: u64) -> u64 {
  entry:
    %one = iconst u64 1
    %n1 = sub %n, %one
    %a1 = add %acc, %n
    tail_call @disp(%n1, %a1)
}

tail fn @disp(%n: u64, %acc: u64) -> u64 {
  entry:
    %zero = iconst u64 0
    %done = icmp eq %n, %zero
    br_if %done, exit(), step()

  step:
    tail_call @op_inc(%n, %acc)

  exit:
    ret %acc
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        verify_module(&m).unwrap();

        let text = format_module(&m);
        let disp = text.split("fn @disp").nth(1).unwrap();
        assert!(
            disp.contains("tce_entry:"),
            "expected self-TCE preheader:\n{text}"
        );
        assert!(
            !disp.contains("tail_call"),
            "expected tail calls eliminated in @disp:\n{text}"
        );

        // Standalone self-recursive local `tail fn` with no external tail callers is demoted.
        let src2 = r#"
tail fn @sum_down(%n: u64, %acc: u64) -> u64 {
  entry:
    %zero = iconst u64 0
    %one = iconst u64 1
    %done = icmp eq %n, %zero
    br_if %done, exit(), step()

  step:
    %n1 = sub %n, %one
    %a1 = add %acc, %n
    tail_call @sum_down(%n1, %a1)

  exit:
    ret %acc
}
"#;
        let mut m2 = parse_module(src2).unwrap();
        verify_module(&m2).unwrap();
        optimize_module(&mut m2, &OptConfig::default());
        verify_module(&m2).unwrap();
        assert!(
            !m2.functions[0].is_tail,
            "self-TCE local fn should be demoted from tail fn"
        );
    }

    #[test]
    fn preserves_inst_and_term_source_locs_across_opt_passes() {
        let src = r#"
fn @helper(%v: u64) -> u64 @loc("app.src":1:1) {
  entry:
    %k = iconst u64 3 @loc("app.src":2:5)
    %r = add %v, %k @loc("app.src":3:5)
    ret %r @loc("app.src":4:5)
}

export fn @work(%n: u64) -> u64 @loc("app.src":10:1) {
  entry:
    %r = region_enter @loc("app.src":11:5)
    %c8 = iconst u64 8 @loc("app.src":12:5)
    %p = region_alloc %r, %c8, align 8 @loc("app.src":13:5)
    %dead = add %n, %c8 @loc("app.src":14:5)
    %h = call @helper(%n) @loc("app.src":15:5)
    store u64 %p, %h @loc("app.src":16:5)
    %v = load u64 %p @loc("app.src":17:5)
    region_exit %r @loc("app.src":18:5)
    ret %v @loc("app.src":19:5)
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        verify_module(&m).unwrap();

        let work = m.functions.iter().find(|f| f.name == "work").unwrap();
        // Instruction locations from helper (inlined) and work must survive region lowering + inlining + DCE!
        assert!(
            work.inst_loc_count() > 0,
            "instruction locs must be preserved after optimization"
        );
        let all_locs: Vec<_> = work
            .blocks
            .iter()
            .flat_map(|b| b.inst_locs.iter().flatten().chain(b.term_loc.iter()))
            .collect();
        assert!(
            all_locs.iter().any(|l| l.line == 16),
            "store @loc(line 16) must survive region lowering & DCE: {all_locs:?}"
        );
        assert!(
            all_locs.iter().any(|l| l.line == 17),
            "load @loc(line 17) must survive region lowering & DCE: {all_locs:?}"
        );
        assert!(
            all_locs.iter().any(|l| l.line == 19),
            "ret terminator @loc(line 19) must survive region lowering & DCE: {all_locs:?}"
        );
        assert!(
            all_locs.iter().any(|l| l.line == 3),
            "inlined helper add @loc(line 3) must survive inlining: {all_locs:?}"
        );
    }

    #[test]
    fn phase0_allocator_agnostic_soa_and_collision_safe_libc_externs() {
        // 1. Custom static allocator/deallocator: zero libc aligned_alloc/free externs emitted!
        let src_custom = r#"
soa @Pts { x: f32, y: f32 }

fn @my_alloc(%align: u64, %size: u64) -> ptr {
  entry:
    %p = stack_alloc 256, align 64
    ret %p
}

fn @my_free(%p: ptr) -> void {
  entry:
    ret
}

export fn @use_custom(%n: u64) -> f32 {
  entry:
    %afn = func_addr @my_alloc
    %ffn = func_addr @my_free
    %t = soa_alloc @Pts, %n, %afn
    %i0 = iconst u64 0
    %v = fconst f32 4.5
    soa_store @Pts.x %t, %i0, %v
    %out = soa_load @Pts.x %t, %i0
    soa_free %t, %ffn
    ret %out
}
"#;
        let mut m = parse_module(src_custom).unwrap();
        verify_module(&m).unwrap();
        // Round-trip syntax check.
        let printed = format_module(&m);
        let m_rt = parse_module(&printed).unwrap();
        assert_eq!(m, m_rt);
        optimize_module(&mut m, &OptConfig::default());
        verify_module(&m).unwrap();
        assert!(
            !m.externs
                .iter()
                .any(|e| e.symbol == "aligned_alloc" || e.symbol == "free"),
            "static custom alloc/free should not declare libc externs: {:?}",
            m.externs
        );

        // 2. Dynamic nullable allocator + colliding user extern signatures (`i64` vs `u64`, `free -> i32`).
        let src_dyn = r#"
extern fn @c_malloc = "malloc"(i64) -> ptr
extern fn @c_aligned = "aligned_alloc"(i64, i64) -> ptr
extern fn @c_free = "free"(ptr) -> i32

soa @Row { a: u64 }

export fn @use_dyn(%n: u64, %maybe_alloc: ptr, %maybe_free: ptr) -> u64 {
  entry:
    %r = region_enter
    %c16 = iconst u64 16
    %rp = region_alloc %r, %c16, align 8
    store u64 %rp, %n
    %rv = load u64 %rp
    region_exit %r
    %t = soa_alloc @Row, %n, %maybe_alloc
    %z = iconst u64 0
    soa_store @Row.a %t, %z, %rv
    %out = soa_load @Row.a %t, %z
    soa_free %t, %maybe_free
    ret %out
}
"#;
        let mut m2 = parse_module(src_dyn).unwrap();
        verify_module(&m2).unwrap();
        optimize_module(&mut m2, &OptConfig::default());
        verify_module(&m2)
            .expect("colliding libc extern signatures must adapt without DuplicateLinkerSymbol");
    }

    #[test]
    fn phase4_dce_and_chained_inliner_keep_debug_vars_valid() {
        let src = r#"
fn @id1(%x: u64) -> u64 {
  entry:
    ret %x
}

fn @id2(%x: u64) -> u64 {
  entry:
    %r = call @id1(%x)
    ret %r
}

export fn @work(%n: u64) -> u64 @loc("dbg.src":1:1) {
  dbg_var "n" = %n arg 1 @loc("dbg.src":1:10)
  dbg_var "dead_tmp" = %dead @loc("dbg.src":2:5)
  dbg_var "chained" = %c2 @loc("dbg.src":3:5)

  entry:
    %k = iconst u64 9
    %dead = add %n, %k
    %c1 = call @id1(%n)
    %c2 = call @id2(%c1)
    ret %c2
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        verify_module(&m)
            .expect("DCE pruning dead dbg_var and chained inlining must keep IR valid");
        let work = m.functions.iter().find(|f| f.name == "work").unwrap();
        assert!(
            !work.debug_vars.iter().any(|dv| dv.name == "dead_tmp"),
            "DCE must prune dead_tmp from debug_vars"
        );
    }

    #[test]
    fn phase5_upgraded_bce_signed_offsets_transitivity_and_soa_stream_alias() {
        // 1. Signed bounds + transitivity + safe offset + folded mask BCE
        let src = r#"
export fn @bce_suite(%p: ptr, %i: i64, %n: i64, %len: i64, %u_i: u64, %u_len: u64, %raw: u64) -> i64 {
  entry:
    %z = iconst i64 0
    %c0 = icmp sge %i, %z
    br_if %c0, check_n(), fail()
  check_n:
    %c1 = icmp slt %i, %n
    br_if %c1, check_len(), fail()
  check_len:
    %c2 = icmp sle %n, %len
    br_if %c2, signed_ok(), fail()
  signed_ok:
    ; All three signed/unsigned traps below are provably redundant!
    %t_neg = icmp slt %i, %z
    trap_if %t_neg, "neg"
    %t_oob_s = icmp sge %i, %len
    trap_if %t_oob_s, "oob_s"
    %t_oob_u = icmp uge %i, %len
    trap_if %t_oob_u, "oob_u"

    ; Safe offset: if u_len >= 2 and u_i < u_len - 2, then (u_i + 2) >= u_len is provably false!
    %c2u = iconst u64 2
    %has2 = icmp uge %u_len, %c2u
    br_if %has2, check_off(), fail()
  check_off:
    %lim = sub %u_len, %c2u
    %in_off = icmp ult %u_i, %lim
    br_if %in_off, off_ok(), fail()
  off_ok:
    %idx2 = add %u_i, %c2u
    %t_off = icmp uge %idx2, %u_len
    trap_if %t_off, "oob_off"

    ; Constant-folded mask before BCE: `(8 - 1) = 7`, `(raw & 7) < 8`!
    %c8 = iconst u64 8
    %c1u = iconst u64 1
    %mask = sub %c8, %c1u
    %masked = and %raw, %mask
    %t_mask = icmp uge %masked, %c8
    trap_if %t_mask, "oob_mask"
    ret %i
  fail:
    ret %z
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        let formatted = format_module(&m);
        assert!(
            !formatted.contains("trap_if"),
            "all 5 proven bounds checks must be eliminated:\n{formatted}"
        );

        // 2. Unproven offset (missing `u_len >= 2` guard -> `u_len - 2` could wrap!): trap MUST survive!
        let unsafe_off = r#"
export fn @bce_keep_wrapping(%u_i: u64, %u_len: u64) -> u64 {
  entry:
    %c2 = iconst u64 2
    %lim = sub %u_len, %c2
    %in_off = icmp ult %u_i, %lim
    br_if %in_off, body(), exit()
  body:
    %idx2 = add %u_i, %c2
    %t_off = icmp uge %idx2, %u_len
    trap_if %t_off, "must_keep"
    ret %idx2
  exit:
    ret %u_i
}
"#;
        let mut m_keep = parse_module(unsafe_off).unwrap();
        verify_module(&m_keep).unwrap();
        optimize_module(&mut m_keep, &OptConfig::default());
        assert!(
            format_module(&m_keep).contains("must_keep"),
            "wrapping `u_len - 2` without `u_len >= 2` proof must NOT eliminate bounds check!"
        );

        // 3. StreamSoa -> StreamSlice preserves alias_region metadata into lowered stream loads!
        let soa_stream = r#"
soa @Cols { a: u64, b: u64 }
fn @add_u64(%acc: u64, %x: u64) -> u64 {
  entry:
    %s = add %acc, %x
    ret %s
}
export fn @sum_col(%n: u64) -> u64 {
  entry:
    %t = soa_alloc @Cols, %n
    %z = iconst u64 0
    soa_store @Cols.a %t, %z, %n
    %st = stream_soa @Cols.a %t, %n
    %res = stream_reduce %st, %z, @add_u64
    soa_free %t
    ret %res
}
"#;
        let mut m_soa = parse_module(soa_stream).unwrap();
        verify_module(&m_soa).unwrap();
        optimize_module(&mut m_soa, &OptConfig::default());
        let soa_ir = format_module(&m_soa);
        assert!(
            soa_ir.contains("[region="),
            "StreamSoa fused loop loads must retain disjoint [region=N] metadata:\n{soa_ir}"
        );
    }

    #[test]
    fn bce_eliminates_bitcast_and_monotonic_loop_bounds_checks() {
        let src = r#"
export fn @loop_1based(%arr: ptr, %m: i64) -> i64 {
  entry:
    %lim = iconst i64 1023
    %too_big = icmp sge %m, %lim
    br_if %too_big, bail(), pre()
  bail:
    %neg = iconst i64 -1
    ret %neg
  pre:
    %one = iconst i64 1
    %zero = iconst i64 0
    br hdr(%one, %zero)
  hdr(%j: i64, %acc: i64):
    %cond = icmp sle %j, %m
    br_if %cond, body(), done()
  body:
    %ju = bitcast u64 %j
    %cap = iconst u64 1024
    %oob = icmp uge %ju, %cap
    trap_if %oob, "loop_oob_should_vanish"
    %c8 = iconst u64 8
    %off = mul nuw %ju, %c8
    %p = ptr_add inbounds %arr, %off
    %v = load i64 %p [align=8]
    %acc2 = add nsw %acc, %v
    %j2 = add nsw %j, %one
    br hdr(%j2, %acc2)
  done:
    ret %acc
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        let ir = format_module(&m);
        assert!(
            !ir.contains("loop_oob_should_vanish"),
            "1-based loop check across bitcast u64 with m < 1023 must be eliminated:\n{ir}"
        );
    }

    #[test]
    fn opt_preserves_assume_sideeffect_asm_tbaa_fn_attrs_and_loop_hints() {
        let src = r#"
tbaa @root
tbaa @f64 : @root

export fn @annotated_loop(%p: ptr noalias(nonnull), %n: u64 noundef) -> f64 [argmem_readwrite, willreturn] {
  entry:
    %r = region_enter
    %sz = iconst u64 8
    %scratch = region_alloc %r, %sz, align 8
    %z = iconst u64 0
    %pos = icmp ugt %n, %z
    assume %pos
    asm sideeffect "", "~{memory}" ()
    %dead_pure_asm = asm "nop", "=r,r" (%n) -> u64
    %init = fconst f64 0.0
    store f64 %scratch, %init [align=8, tbaa=@f64]
    %one = iconst u64 1
    br hdr(%z, %init)

  hdr(%i: u64, %acc: f64):
    %cond = icmp ult %i, %n
    br_if %cond, body(), done(%acc)

  body:
    %c8 = iconst u64 8
    %off = mul nuw %i, %c8
    %ep = ptr_add inbounds %p, %off
    %v = load f64 %ep [align=8, tbaa=@f64]
    %acc2 = fadd reassoc contract %acc, %v
    store f64 %ep, %acc2 [align=8, tbaa=@f64]
    %i2 = add nuw %i, %one
    br hdr(%i2, %acc2) [loop(vectorize, vectorize_width=4, parallel)]

  done(%res: f64):
    region_exit %r
    ret %res
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        verify_module(&m).unwrap();

        let ir = format_module(&m);
        assert!(ir.contains("tbaa @f64 : @root"), "{ir}");
        assert!(ir.contains("[argmem_readwrite, willreturn]"), "{ir}");
        assert!(ir.contains("assume %"), "DCE must keep assume:\n{ir}");
        assert!(
            ir.contains("asm sideeffect \"\", \"~{memory}\""),
            "DCE must keep sideeffect asm:\n{ir}"
        );
        assert!(
            !ir.contains("dead_pure_asm") && !ir.contains("\"nop\""),
            "DCE should eliminate unused pure asm:\n{ir}"
        );
        assert!(
            ir.contains("[loop(vectorize, vectorize_width=4, parallel)]"),
            "region lowering & opt passes must preserve loop_hint:\n{ir}"
        );
        assert!(
            ir.contains("tbaa=@f64"),
            "opt passes must preserve TBAA MemAttrs:\n{ir}"
        );
        assert!(
            ir.contains("fadd contract reassoc"),
            "opt passes must preserve granular FastMathFlags:\n{ir}"
        );
    }

    #[test]
    fn inliner_respects_noinline_and_cold_attributes() {
        let src = r#"
fn @normal_add(%x: i64) -> i64 {
  entry:
    %one = iconst i64 1
    %r = add %x, %one
    ret %r
}

fn @noinline_add(%x: i64) -> i64 [noinline] {
  entry:
    %two = iconst i64 2
    %r = add %x, %two
    ret %r
}

fn @cold_add(%x: i64) -> i64 [cold] {
  entry:
    %three = iconst i64 3
    %r = add %x, %three
    ret %r
}

export fn @caller(%x: i64) -> i64 {
  entry:
    %a = call @normal_add(%x)
    %b = call @noinline_add(%a)
    %c = call @cold_add(%b)
    ret %c
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        verify_module(&m).unwrap();
        let ir = format_module(&m);
        assert!(
            !ir.contains("call @normal_add"),
            "normal small helper should be inlined:\n{ir}"
        );
        assert!(
            ir.contains("call @noinline_add"),
            "noinline helper must NOT be inlined:\n{ir}"
        );
        assert!(
            ir.contains("call @cold_add"),
            "cold helper must NOT be inlined:\n{ir}"
        );
    }

    #[test]
    fn region_lowering_with_static_and_dynamic_custom_allocators() {
        // Static func_addr hooks must introduce zero libc malloc/free declarations.
        let static_src = r#"
extern fn @my_alloc(u64, u64) -> ptr
extern fn @my_free(ptr) -> void

export fn @use_custom(%n: u64) -> u64 {
  entry:
    %af = func_addr @my_alloc
    %ff = func_addr @my_free
    %r = region_enter(%af, %ff) @loc("reg.ml":5:3)
    %p = region_alloc %r, %n, align 16 @loc("reg.ml":6:3)
    store u64 %p, %n [align=8]
    %v = load u64 %p [align=8]
    region_exit %r @loc("reg.ml":9:3)
    ret %v
}
"#;
        let mut ms = parse_module(static_src).unwrap();
        verify_module(&ms).unwrap();
        optimize_module(&mut ms, &OptConfig::default());
        verify_module(&ms).unwrap();
        let ir_s = format_module(&ms);
        assert!(
            !ir_s.contains("extern fn @malloc") && !ir_s.contains("extern fn @free"),
            "static custom region hooks must not emit libc malloc/free:\n{ir_s}"
        );
        assert!(
            ir_s.contains("call_indirect %af(") && ir_s.contains("call_indirect %ff("),
            "static custom region hooks must emit direct call_indirect:\n{ir_s}"
        );

        // Dynamic pointer hooks must emit runtime null checks + libc malloc/free fallbacks.
        let dyn_src = r#"
export fn @use_dyn(%n: u64, %af: ptr, %ff: ptr) -> u64 {
  entry:
    %r = region_enter(%af, %ff)
    %p = region_alloc %r, %n, align 8
    store u64 %p, %n [align=8]
    %v = load u64 %p [align=8]
    region_exit %r
    ret %v
}
"#;
        let mut md = parse_module(dyn_src).unwrap();
        verify_module(&md).unwrap();
        optimize_module(&mut md, &OptConfig::default());
        verify_module(&md).unwrap();
        let ir_d = format_module(&md);
        assert!(
            ir_d.contains("extern fn @malloc") && ir_d.contains("extern fn @free"),
            "dynamic region hooks must declare libc fallbacks:\n{ir_d}"
        );
        assert!(
            ir_d.contains("call_indirect %af(") && ir_d.contains("call_indirect %ff("),
            "dynamic region hooks must include custom call_indirect path:\n{ir_d}"
        );
    }

    #[test]
    fn param_attrs_allow_noundef_noalias_inlining_and_tce_but_block_byval() {
        let src = r#"
fn @add_noundef(%x: i64 noundef, %y: i64 noundef) -> i64 {
  entry:
    %s = add %x, %y
    ret %s
}

fn @load_noalias(%p: ptr noalias(readonly, nonnull)) -> u64 {
  entry:
    %v = load u64 %p [align=8]
    ret %v
}

fn @mutate_byval(%s: ptr byval(16, 8)) -> i64 {
  entry:
    %one = iconst i64 1
    store i64 %s, %one [align=8]
    %v = load i64 %s [align=8]
    ret %v
}

tail fn @sum_down(%n: u64 noundef, %acc: u64 noundef) -> u64 {
  entry:
    %z = iconst u64 0
    %done = icmp eq %n, %z
    br_if %done, exit(), step()
  step:
    %one = iconst u64 1
    %n2 = sub %n, %one
    %acc2 = add %acc, %n
    tail_call @sum_down(%n2, %acc2)
  exit:
    ret %acc
}

export fn @caller(%a: i64, %p: ptr, %buf: ptr, %n: u64) -> i64 {
  entry:
    %r1 = call @add_noundef(%a, %a)
    %r2 = call @load_noalias(%p)
    %r3 = call @mutate_byval(%buf)
    %z = iconst u64 0
    %r4 = call @sum_down(%n, %z)
    %r2i = bitcast i64 %r2
    %r4i = bitcast i64 %r4
    %t1 = add %r1, %r2i
    %t2 = add %t1, %r3
    %t3 = add %t2, %r4i
    ret %t3
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        verify_module(&m).unwrap();
        let ir = format_module(&m);
        assert!(
            !ir.contains("call @add_noundef"),
            "noundef helper should be inlined:\n{ir}"
        );
        assert!(
            !ir.contains("call @load_noalias"),
            "noalias helper should be inlined:\n{ir}"
        );
        assert!(
            ir.contains("call @mutate_byval"),
            "byval helper must NOT be naively inlined:\n{ir}"
        );
        assert!(
            !ir.contains("tail_call @sum_down"),
            "noundef self-recursive tail fn should convert to SSA loop:\n{ir}"
        );
        assert!(
            !ir.contains("tail fn @sum_down"),
            "self-TCE'd local tail fn should be demoted to regular fn:\n{ir}"
        );
    }

    #[test]
    fn soa_header_alias_region_stream_alignment_region_provenance_and_eq_ne_bce() {
        // 1. SoA header gets its own disjoint alias_region & stream_soa clamps alignment safely.
        let soa_src = r#"
soa @Rec { tag: u8, val: u64 }

fn @add_one(%x: u64 noundef) -> u64 {
  entry:
    %one = iconst u64 1
    %r = add %x, %one
    ret %r
}

fn @sum_step(%acc: u64 noundef, %x: u64 noundef) -> u64 {
  entry:
    %r = add %acc, %x
    ret %r
}

export fn @run_soa(%t: soa<@Rec>, %n: u64) -> u64 {
  entry:
    %z = iconst u64 0
    %k = iconst u8 7
    %v0 = soa_load @Rec.val %t, %z
    soa_store @Rec.val %t, %z, %v0
    %st = stream_soa @Rec.tag %t, %n
    %cnt = stream_count_eq %st, %k
    %sv = stream_soa @Rec.val %t, %n
    %sm = stream_map %sv, @add_one
    %tot = stream_reduce %sm, %z, @sum_step
    %out = add %cnt, %tot
    ret %out
}
"#;
        let mut ms = parse_module(soa_src).unwrap();
        verify_module(&ms).unwrap();
        optimize_module(&mut ms, &OptConfig::default());
        verify_module(&ms).unwrap();
        let ir_s = format_module(&ms);
        assert!(
            ir_s.contains("load ptr") && ir_s.contains("region=1000, align=8"),
            "SoA header load must carry dedicated alias_region:\n{ir_s}"
        );
        assert!(
            ir_s.contains("load v64u8") && ir_s.contains("align=64"),
            "v64u8 SIMD stream_soa load should carry align=64:\n{ir_s}"
        );
        assert!(
            ir_s.contains("load v16u8") && ir_s.contains("align=16"),
            "v16u8 SIMD stream_soa load should carry align=16:\n{ir_s}"
        );
        assert!(
            !ir_s.contains("load u64 %v")
                || !ir_s.contains("load u64 %")
                || !ir_s
                    .lines()
                    .any(|l| l.contains("load u64 ") && l.contains("align=64")),
            "scalar u64 stream loop must clamp alignment to 8 (never align=64):\n{ir_s}"
        );
        assert!(
            ir_s.lines()
                .any(|l| l.contains("load u64 ") && l.contains("align=8")),
            "scalar u64 stream_soa load should carry clamped align=8:\n{ir_s}"
        );

        // 2. region_alloc preserves pointer provenance (no int_to_ptr on fast or slow paths).
        let reg_src = r#"
export fn @alloc_reg(%n: u64) -> u64 {
  entry:
    %r = region_enter
    %p = region_alloc %r, %n, align 16
    store u64 %p, %n [align=8]
    %v = load u64 %p [align=8]
    region_exit %r
    ret %v
}
"#;
        let mut mr = parse_module(reg_src).unwrap();
        verify_module(&mr).unwrap();
        optimize_module(&mut mr, &OptConfig::default());
        verify_module(&mr).unwrap();
        let ir_r = format_module(&mr);
        assert!(
            !ir_r.contains("int_to_ptr"),
            "region_alloc must preserve pointer provenance via ptr_add, not int_to_ptr:\n{ir_r}"
        );

        // 3. bounds.rs uses `len != 0` (from `trap_if (len == 0)`) and `x == c` to eliminate traps.
        let bce_src = r#"
export fn @check_eq_ne(%i: u64, %len: u64, %x: u64) -> u64 {
  entry:
    %z = iconst u64 0
    %one = iconst u64 1
    %c5 = iconst u64 5
    %empty = icmp eq %len, %z
    trap_if %empty, "empty"
    %last = sub %len, %one
    %in_range = icmp ult %i, %last
    br_if %in_range, body(), exit()
  body:
    %ip1 = add %i, %one
    %oob = icmp uge %ip1, %len
    trap_if %oob, "redundant_oob"
    %is5 = icmp eq %x, %c5
    br_if %is5, eq_branch(), exit()
  eq_branch:
    %ne5 = icmp ne %x, %c5
    trap_if %ne5, "redundant_ne"
    ret %ip1
  exit:
    ret %z
}
"#;
        let mut mb = parse_module(bce_src).unwrap();
        verify_module(&mb).unwrap();
        optimize_module(&mut mb, &OptConfig::default());
        verify_module(&mb).unwrap();
        let ir_b = format_module(&mb);
        assert!(
            ir_b.contains("\"empty\""),
            "initial non-empty guard must remain:\n{ir_b}"
        );
        assert!(
            !ir_b.contains("\"redundant_oob\""),
            "len != 0 should prove len - 1 cannot underflow and eliminate i + 1 >= len trap:\n{ir_b}"
        );
        assert!(
            !ir_b.contains("\"redundant_ne\""),
            "x == 5 branch should eliminate redundant x != 5 trap:\n{ir_b}"
        );
    }

    #[test]
    fn bounded_self_recursive_inlining_unrolls_tiny_tree_recursion_and_respects_noinline() {
        let src = r#"
export fn @fib(%n: i32) -> i32 @loc("fib.src":1:1) {
  entry:
    %two = iconst i32 2
    %base = icmp slt %n, %two
    br_if %base, ret_n(), rec()
  ret_n:
    ret %n
  rec:
    %one = iconst i32 1
    %n1 = sub nsw %n, %one
    %n2 = sub nsw %n, %two
    %a = call @fib(%n1) @loc("fib.src":9:5)
    %b = call @fib(%n2) @loc("fib.src":10:5)
    %s = add nsw %a, %b
    ret %s
}

export fn @fib_noinline(%n: i32) -> i32 [noinline] {
  entry:
    %two = iconst i32 2
    %base = icmp slt %n, %two
    br_if %base, ret_n(), rec()
  ret_n:
    ret %n
  rec:
    %one = iconst i32 1
    %n1 = sub nsw %n, %one
    %n2 = sub nsw %n, %two
    %a = call @fib_noinline(%n1)
    %b = call @fib_noinline(%n2)
    %s = add nsw %a, %b
    ret %s
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        verify_module(&m).expect("bounded self-inlining must preserve all IR & loc invariants");

        let fib = m.functions.iter().find(|f| f.name == "fib").unwrap();
        assert!(
            fib.blocks.len() > 3,
            "tiny self-recursive @fib should be unrolled across bounded rounds"
        );
        let total_insts: usize = fib.blocks.iter().map(|b| b.insts.len()).sum();
        assert!(
            total_insts <= 96,
            "bounded self-inlining must stay within instruction cap (got {total_insts})"
        );

        let fib_no = m
            .functions
            .iter()
            .find(|f| f.name == "fib_noinline")
            .unwrap();
        assert_eq!(
            fib_no.blocks.len(),
            3,
            "[noinline] recursive function must NOT be self-inlined"
        );
    }

    #[test]
    fn strength_reduces_loop_invariant_32bit_div_rem_and_guards_unsound_cases() {
        let src = r#"
; 1. Classic non-negative i32 IV loop with loop-invariant runtime divisor + live-out acc + source locs.
export fn @sum_srem(%u: i32) -> i32 @loc("div.src":1:1) {
  entry:
    %z = iconst i32 0
    %one = iconst i32 1
    %lim = iconst i32 10000
    br loop(%z, %z)
  loop(%j: i32, %acc: i32):
    %c = icmp slt %j, %lim @loc("div.src":6:5)
    br_if %c, body(), done() @loc("div.src":7:5)
  body:
    %r = srem %j, %u @loc("div.src":9:5)
    %a1 = add nsw %acc, %r @loc("div.src":10:5)
    %j1 = add nsw %j, %one @loc("div.src":11:5)
    br loop(%j1, %a1) @loc("div.src":12:5)
  done:
    ret %acc @loc("div.src":14:5)
}

; 2. Dynamic-bound u32 loop with udiv -> must get dynamic trip-count guard (`>= 4`) + reciprocal.
export fn @sum_udiv_dyn(%n: u32, %d: u32) -> u32 {
  entry:
    %z = iconst u32 0
    %one = iconst u32 1
    %mask = iconst u32 2147483647
    br loop(%z, %z)
  loop(%j: u32, %acc: u32):
    %c = icmp ult %j, %n
    br_if %c, body(), done()
  body:
    %jm = and %j, %mask
    %q = udiv %jm, %d
    %a1 = add %acc, %q
    %j1 = add %j, %one
    br loop(%j1, %a1)
  done:
    ret %acc
}

; 3. Negative-starting dividend -> MUST NOT be strength-reduced.
export fn @sum_neg_start(%u: i32) -> i32 {
  entry:
    %neg = iconst i32 -10
    %z = iconst i32 0
    %one = iconst i32 1
    %lim = iconst i32 100
    br loop(%neg, %z)
  loop(%j: i32, %acc: i32):
    %c = icmp slt %j, %lim
    br_if %c, body(), done()
  body:
    %r = srem %j, %u
    %a1 = add nsw %acc, %r
    %j1 = add nsw %j, %one
    br loop(%j1, %a1)
  done:
    ret %acc
}

; 4. Constant divisor -> MUST NOT be versioned (LLVM already lowers constant divisors).
export fn @sum_const_div() -> i32 {
  entry:
    %z = iconst i32 0
    %one = iconst i32 1
    %d = iconst i32 7
    %lim = iconst i32 100
    br loop(%z, %z)
  loop(%j: i32, %acc: i32):
    %c = icmp slt %j, %lim
    br_if %c, body(), done()
  body:
    %r = srem %j, %d
    %a1 = add nsw %acc, %r
    %j1 = add nsw %j, %one
    br loop(%j1, %a1)
  done:
    ret %acc
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        optimize_module(&mut m, &OptConfig::default());
        verify_module(&m).expect("div_strength_reduce must preserve all IR & loc invariants");

        let ir = format_module(&m);

        // 1. @sum_srem was versioned with div_guard / div_prep / div_fast and uses clz + mul nuw + ushr.
        let f_srem = m.functions.iter().find(|f| f.name == "sum_srem").unwrap();
        assert!(
            f_srem.blocks.iter().any(|b| b.name.contains("_div_guard")),
            "sum_srem should have a div_guard block:\n{ir}"
        );
        assert!(
            f_srem.blocks.iter().any(|b| b.name.contains("_div_prep")),
            "sum_srem should have a div_prep block:\n{ir}"
        );
        assert!(
            f_srem.blocks.iter().any(|b| b.name.contains("_div_fast")),
            "sum_srem should have a div_fast block:\n{ir}"
        );
        let done_blk = f_srem.blocks.iter().find(|b| b.name == "done").unwrap();
        assert_eq!(
            done_blk.params.len(),
            1,
            "live-out %acc must be merged as a block param on `done`"
        );
        assert!(ir.contains("clz "), "prep block must emit clz:\n{ir}");
        assert!(
            ir.contains("mul nuw "),
            "fast loop must emit mul nuw:\n{ir}"
        );

        // 2. @sum_udiv_dyn was versioned too.
        let f_udiv = m
            .functions
            .iter()
            .find(|f| f.name == "sum_udiv_dyn")
            .unwrap();
        assert!(
            f_udiv.blocks.iter().any(|b| b.name.contains("_div_fast")),
            "sum_udiv_dyn with bit-31 masked dividend should be versioned"
        );

        // 3. @sum_neg_start must NOT be versioned (negative dividend).
        let f_neg = m
            .functions
            .iter()
            .find(|f| f.name == "sum_neg_start")
            .unwrap();
        assert_eq!(
            f_neg.blocks.len(),
            4,
            "negative-starting loop must NOT be div-strength-reduced"
        );

        // 4. @sum_const_div must NOT be versioned (constant divisor).
        let f_const = m
            .functions
            .iter()
            .find(|f| f.name == "sum_const_div")
            .unwrap();
        assert_eq!(
            f_const.blocks.len(),
            4,
            "constant-divisor loop must NOT be div-strength-reduced"
        );
    }

    #[test]
    fn security_bounds_preserves_signed_width_and_dominance_and_inline_respects_alias_region() {
        // 1. u8 255 (-1 signed) must NOT be treated as non-negative to drop `uge %x, %len`.
        let src_u8 = r#"
export fn @u8_neg(%len: u8) -> u8 {
  entry:
    %x = iconst u8 255
    %c = icmp slt %x, %len
    br_if %c, taken(), exit()
  taken:
    %oob = icmp uge %x, %len
    trap_if %oob, "must_keep_u8"
    ret %x
  exit:
    ret %len
}
"#;
        let mut m1 = parse_module(src_u8).unwrap();
        verify_module(&m1).unwrap();
        optimize_module(&mut m1, &OptConfig::default());
        verify_module(&m1).unwrap();
        assert!(
            format_module(&m1).contains("must_keep_u8"),
            "bounds pass must not drop trap for u8 255:\n{}",
            format_module(&m1)
        );

        // 2. u32 add nsw with 0xFFFFFFFF (-1 in 32-bit) must NOT be treated as non-negative.
        let src_u32 = r#"
export fn @u32_add_nsw(%base: u32, %len: u32) -> u32 {
  entry:
    %z = iconst u32 0
    %pos = icmp sge %base, %z
    br_if %pos, body(), exit()
  body:
    %m1 = iconst u32 4294967295
    %v = add nsw %base, %m1
    %lt = icmp slt %v, %len
    br_if %lt, chk(), exit()
  chk:
    %oob = icmp uge %v, %len
    trap_if %oob, "must_keep_u32"
    ret %v
  exit:
    ret %z
}
"#;
        let mut m2 = parse_module(src_u32).unwrap();
        verify_module(&m2).unwrap();
        optimize_module(&mut m2, &OptConfig::default());
        verify_module(&m2).unwrap();
        assert!(
            format_module(&m2).contains("must_keep_u32"),
            "bounds pass must not drop trap for u32 add nsw -1:\n{}",
            format_module(&m2)
        );

        // 3. Merged else -> body back-edge must NOT falsely prove IV cannot wrap past i64::MAX.
        let src_dom = r#"
export fn @wrap_dom(%n: i64, %k: i64) -> i64 {
  entry:
    %z = iconst i64 0
    br hdr(%z)
  hdr(%i: i64):
    %lt = icmp slt %i, %n
    br_if %lt, body(), else_blk()
  else_blk:
    %stop = icmp eq %i, %k
    br_if %stop, done(%i), body()
  body:
    %neg = icmp slt %i, %z
    trap_if %neg, "must_keep_wrap"
    %one = iconst i64 1
    %next = add %i, %one
    br hdr(%next)
  done(%res: i64):
    ret %res
}
"#;
        let mut m3 = parse_module(src_dom).unwrap();
        verify_module(&m3).unwrap();
        optimize_module(&mut m3, &OptConfig::default());
        verify_module(&m3).unwrap();
        assert!(
            format_module(&m3).contains("must_keep_wrap"),
            "bounds pass must not drop wraparound check when else_blk merges into body:\n{}",
            format_module(&m3)
        );

        // 4. General inliner must NOT inline helpers containing `[region=N]` alias annotations.
        let src_inl = r#"
fn @swap_load_store(%a: ptr, %b: ptr) -> u64 {
  entry:
    %v = load u64 %a [region=1]
    store u64 %b, %v [region=2]
    ret %v
}
export fn @caller(%x: ptr, %y: ptr) -> u64 {
  entry:
    %r1 = call @swap_load_store(%x, %y)
    %r2 = call @swap_load_store(%y, %x)
    %s = add %r1, %r2
    ret %s
}
"#;
        let mut m4 = parse_module(src_inl).unwrap();
        verify_module(&m4).unwrap();
        optimize_module(&mut m4, &OptConfig::default());
        verify_module(&m4).unwrap();
        let ir4 = format_module(&m4);
        assert!(
            ir4.contains("call @swap_load_store("),
            "inliner must not inline alias_region-annotated callee:\n{ir4}"
        );
    }
}

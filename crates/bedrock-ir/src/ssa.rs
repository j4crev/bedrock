use std::collections::{HashMap, HashSet};
use thiserror::Error;

use crate::builder::{FnBuilder, ModuleBuilder};
use crate::ir::{BlockId, FuncId, Function, Term, Type, ValueId};

/// Mutable local-variable handle managed by [`SsaBuilder`] (Braun et al. SSA construction).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct VarId(pub u32);

/// Errors returned by [`SsaBuilder`] during automatic SSA construction.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SsaError {
    #[error("variable #{var} used in block #{block} before any dominating definition")]
    UndefinedVar { var: u32, block: u32 },
    #[error("variable #{var} expects type `{expected}`, but defined with `{found}`")]
    TypeMismatch {
        var: u32,
        expected: Type,
        found: Type,
    },
    #[error("invalid variable id #{0}")]
    InvalidVar(u32),
}

/// Opt-in automatic SSA construction layer on top of [`FnBuilder`] implementing the
/// Braun et al. (2013) algorithm adapted for Bedrock's block-parameter SSA IR.
///
/// Frontends declare mutable local variables (`declare_var`), write them in any basic block
/// (`def_var`), read them (`use_var`), and seal blocks (`seal_block` / `seal_all_blocks`) once
/// all predecessors have emitted their terminators. `SsaBuilder` automatically inserts minimal
/// block parameters, patches every predecessor `BranchTarget.args`, and simplifies trivial phis.
pub struct SsaBuilder {
    func_id: FuncId,
    var_types: Vec<Type>,
    var_names: Vec<Option<String>>,
    current_def: Vec<HashMap<BlockId, ValueId>>,
    sealed_blocks: HashSet<BlockId>,
    incomplete_phis: HashMap<BlockId, Vec<(VarId, ValueId)>>,
    phi_owner: HashMap<ValueId, BlockId>,
    replacements: HashMap<ValueId, ValueId>,
    phi_seq: u32,
}

impl SsaBuilder {
    /// Creates an `SsaBuilder` attached to `fb`.
    pub fn new(fb: FnBuilder) -> Self {
        Self {
            func_id: fb.func_id,
            var_types: Vec::new(),
            var_names: Vec::new(),
            current_def: Vec::new(),
            sealed_blocks: HashSet::new(),
            incomplete_phis: HashMap::new(),
            phi_owner: HashMap::new(),
            replacements: HashMap::new(),
            phi_seq: 0,
        }
    }

    /// Declares a new mutable local variable of type `ty`.
    pub fn declare_var(&mut self, ty: Type) -> VarId {
        let id = VarId(self.var_types.len() as u32);
        self.var_types.push(ty);
        self.var_names.push(None);
        self.current_def.push(HashMap::new());
        id
    }

    /// Declares a new named mutable local variable of type `ty` (names are used as hints for
    /// generated SSA block parameter names).
    pub fn declare_named_var(&mut self, name: impl Into<String>, ty: Type) -> VarId {
        let id = VarId(self.var_types.len() as u32);
        self.var_types.push(ty);
        self.var_names.push(Some(name.into()));
        self.current_def.push(HashMap::new());
        id
    }

    /// Returns the declared [`Type`] of `var`.
    pub fn var_type(&self, var: VarId) -> Option<Type> {
        self.var_types.get(var.0 as usize).copied()
    }

    /// Records that `var` holds SSA value `val` at the current point in `block`.
    pub fn def_var(
        &mut self,
        mb: &ModuleBuilder,
        block: BlockId,
        var: VarId,
        val: ValueId,
    ) -> Result<(), SsaError> {
        let expected = *self
            .var_types
            .get(var.0 as usize)
            .ok_or(SsaError::InvalidVar(var.0))?;
        let val = self.resolve_val(val);
        let found = mb.func(self.func_id).value_type(val).unwrap_or(Type::Void);
        if found != expected {
            return Err(SsaError::TypeMismatch {
                var: var.0,
                expected,
                found,
            });
        }
        self.current_def[var.0 as usize].insert(block, val);
        Ok(())
    }

    /// Reads the current SSA value of `var` in `block`, inserting a block parameter (phi) if needed.
    pub fn use_var(
        &mut self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        var: VarId,
    ) -> Result<ValueId, SsaError> {
        let mut visiting = HashSet::new();
        self.use_var_inner(mb, block, var, &mut visiting)
    }

    fn use_var_inner(
        &mut self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        var: VarId,
        visiting: &mut HashSet<BlockId>,
    ) -> Result<ValueId, SsaError> {
        if (var.0 as usize) >= self.var_types.len() {
            return Err(SsaError::InvalidVar(var.0));
        }
        if let Some(&val) = self.current_def[var.0 as usize].get(&block) {
            return Ok(self.resolve_val(val));
        }
        self.read_var_recursive(mb, block, var, visiting)
    }

    /// Seals `block`, indicating that no further predecessor edges targeting `block` will be added.
    /// Resolves any incomplete block parameters created while `block` was unsealed and simplifies
    /// trivial parameters.
    pub fn seal_block(&mut self, mb: &mut ModuleBuilder, block: BlockId) -> Result<(), SsaError> {
        if !self.sealed_blocks.insert(block) {
            return Ok(());
        }
        let incompletes = self.incomplete_phis.remove(&block).unwrap_or_default();
        if incompletes.is_empty() {
            return Ok(());
        }

        // Ensure all incoming edges targeting `block` have slots matching `block.params`.
        pad_incoming_edges(mb.func_mut(self.func_id), block);

        // Populate incoming operands for all incomplete phis first so indices stay aligned.
        for &(var, phi) in &incompletes {
            let phi = self.resolve_val(phi);
            if let Some(&owner_bb) = self.phi_owner.get(&phi) {
                self.populate_phi_operands(mb, owner_bb, var, phi)?;
            }
        }

        // Now simplify any trivial phis (which may cascade to dependent phis).
        for &(_, phi) in &incompletes {
            let phi = self.resolve_val(phi);
            if let Some(&owner_bb) = self.phi_owner.get(&phi) {
                self.try_remove_trivial_phi(mb, owner_bb, phi);
            }
        }

        Ok(())
    }

    /// Seals every basic block in the function that has not yet been sealed.
    /// Convenient to call once all blocks and terminators of the function have been emitted.
    pub fn seal_all_blocks(&mut self, mb: &mut ModuleBuilder) -> Result<(), SsaError> {
        let num_blocks = mb.func(self.func_id).blocks.len();
        for bi in 0..num_blocks {
            self.seal_block(mb, BlockId(bi as u32))?;
        }
        Ok(())
    }

    /// Returns true if `block` has already been sealed.
    pub fn is_sealed(&self, block: BlockId) -> bool {
        self.sealed_blocks.contains(&block)
    }

    /// Resolves a `ValueId` through any trivial-phi replacements performed during `seal_block` /
    /// `seal_all_blocks`, returning the live canonical `ValueId`.
    pub fn resolve_val(&self, mut v: ValueId) -> ValueId {
        while let Some(&next) = self.replacements.get(&v) {
            if next == v {
                break;
            }
            v = next;
        }
        v
    }

    fn alloc_phi_param(&mut self, mb: &mut ModuleBuilder, block: BlockId, var: VarId) -> ValueId {
        let ty = self.var_types[var.0 as usize];
        let seq = self.phi_seq;
        self.phi_seq += 1;
        let name = match &self.var_names[var.0 as usize] {
            Some(base) => Some(format!("{base}_ssa{seq}")),
            None => Some(format!("v{}_ssa{seq}", var.0)),
        };
        let func = mb.func_mut(self.func_id);
        let p = func.alloc_value(ty, name);
        func.blocks[block.0 as usize].params.push(p);
        self.phi_owner.insert(p, block);
        p
    }

    fn read_var_recursive(
        &mut self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        var: VarId,
        visiting: &mut HashSet<BlockId>,
    ) -> Result<ValueId, SsaError> {
        // Bedrock entry block (`BlockId(0)`) cannot declare block parameters; an undefined use
        // in entry can never be satisfied by a predecessor.
        if block == BlockId(0) {
            return Err(SsaError::UndefinedVar {
                var: var.0,
                block: 0,
            });
        }
        let val = if !self.sealed_blocks.contains(&block) {
            // Incomplete CFG: allocate a placeholder block parameter to be filled at `seal_block`.
            let phi = self.alloc_phi_param(mb, block, var);
            self.incomplete_phis
                .entry(block)
                .or_default()
                .push((var, phi));
            self.current_def[var.0 as usize].insert(block, phi);
            phi
        } else {
            let preds = collect_pred_blocks(mb.func(self.func_id), block);
            if preds.is_empty() {
                return Err(SsaError::UndefinedVar {
                    var: var.0,
                    block: block.0,
                });
            }
            if preds.len() == 1 {
                let pred = preds[0];
                if pred == block || !visiting.insert(block) {
                    return Err(SsaError::UndefinedVar {
                        var: var.0,
                        block: block.0,
                    });
                }
                let res = self.use_var_inner(mb, pred, var, visiting);
                visiting.remove(&block);
                let v = res?;
                self.current_def[var.0 as usize].insert(block, v);
                return Ok(v);
            }
            // Multiple predecessors: allocate block parameter and record it first to break cycles.
            let phi = self.alloc_phi_param(mb, block, var);
            self.current_def[var.0 as usize].insert(block, phi);
            pad_incoming_edges(mb.func_mut(self.func_id), block);
            self.populate_phi_operands(mb, block, var, phi)?;
            self.try_remove_trivial_phi(mb, block, phi)
        };
        Ok(self.resolve_val(val))
    }

    fn populate_phi_operands(
        &mut self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        var: VarId,
        phi: ValueId,
    ) -> Result<(), SsaError> {
        let preds = collect_pred_blocks(mb.func(self.func_id), block);
        if preds.is_empty() {
            return Err(SsaError::UndefinedVar {
                var: var.0,
                block: block.0,
            });
        }
        let mut incoming: Vec<(BlockId, ValueId)> = Vec::with_capacity(preds.len());
        for pred in preds {
            let v = self.use_var(mb, pred, var)?;
            incoming.push((pred, v));
        }

        let phi = self.resolve_val(phi);
        let func = mb.func_mut(self.func_id);
        let Some(param_idx) = func.blocks[block.0 as usize]
            .params
            .iter()
            .position(|&p| p == phi)
        else {
            return Ok(());
        };
        pad_incoming_edges(func, block);

        for (pred, raw_val) in incoming {
            let val = self.resolve_val(raw_val);
            visit_targets_mut(&mut func.blocks[pred.0 as usize].term, |target| {
                if target.block == block {
                    target.args[param_idx] = val;
                }
            });
        }
        Ok(())
    }

    fn try_remove_trivial_phi(
        &mut self,
        mb: &mut ModuleBuilder,
        block: BlockId,
        phi: ValueId,
    ) -> ValueId {
        let phi = self.resolve_val(phi);
        if !self.phi_owner.contains_key(&phi) {
            return phi;
        }
        let Some(param_idx) = mb.func(self.func_id).blocks[block.0 as usize]
            .params
            .iter()
            .position(|&p| p == phi)
        else {
            return phi;
        };

        let mut same: Option<ValueId> = None;
        let func = mb.func(self.func_id);
        for pred_block in &func.blocks {
            let mut non_trivial = false;
            visit_targets(&pred_block.term, |target| {
                if target.block == block {
                    if let Some(&arg) = target.args.get(param_idx) {
                        if arg == phi || Some(arg) == same {
                            return;
                        }
                        if same.is_some() {
                            non_trivial = true;
                        } else {
                            same = Some(arg);
                        }
                    }
                }
            });
            if non_trivial {
                return phi;
            }
        }

        // Unreachable self-cycle with no external defining operand: leave intact.
        let Some(same_val) = same else {
            return phi;
        };
        let same_val = self.resolve_val(same_val);

        // Guard unreachable multi-block phi cycles (e.g., dead_a <-> dead_b): if `same_val` is a
        // phi in another block and `block` is not reachable from entry (`BlockId(0)`), replacing
        // `phi` with `same_val` can break SSA dominance. Leave such unreachable phis intact.
        if let Some(&owner_bb) = self.phi_owner.get(&same_val) {
            if owner_bb != block && !block_reachable_from_entry(mb.func(self.func_id), block) {
                return phi;
            }
        }

        // Replace `phi` with `same_val` across the function and SsaBuilder tables.
        self.phi_owner.remove(&phi);
        self.replacements.insert(phi, same_val);
        for defs in &mut self.current_def {
            for v in defs.values_mut() {
                if *v == phi {
                    *v = same_val;
                }
            }
        }

        let mut recheck: Vec<(BlockId, ValueId)> = Vec::new();
        let func = mb.func_mut(self.func_id);

        // Remove `phi` from `block.params` and strip its slot from every incoming edge.
        func.blocks[block.0 as usize].params.remove(param_idx);
        for b in &mut func.blocks {
            visit_targets_mut(&mut b.term, |target| {
                if target.block == block && param_idx < target.args.len() {
                    target.args.remove(param_idx);
                }
            });
        }

        // Snapshot target block params so we can identify dependent phis while rewriting uses.
        let block_params_snap: Vec<Vec<ValueId>> =
            func.blocks.iter().map(|b| b.params.clone()).collect();

        for b in &mut func.blocks {
            for inst in &mut b.insts {
                inst.visit_uses_mut(|u| {
                    if *u == phi {
                        *u = same_val;
                    }
                });
            }
            rewrite_term_uses(
                &mut b.term,
                phi,
                same_val,
                &block_params_snap,
                &self.phi_owner,
                &self.sealed_blocks,
                &mut recheck,
            );
        }
        for dv in &mut func.debug_vars {
            if dv.value == phi {
                dv.value = same_val;
            }
        }

        for (_, q) in recheck {
            let q = self.resolve_val(q);
            if let Some(&owner_bb) = self.phi_owner.get(&q) {
                self.try_remove_trivial_phi(mb, owner_bb, q);
            }
        }

        self.resolve_val(same_val)
    }
}

fn block_reachable_from_entry(func: &crate::ir::Function, target: BlockId) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    if target.0 == 0 {
        return true;
    }
    let mut visited = vec![false; func.blocks.len()];
    let mut stack = vec![0usize];
    visited[0] = true;
    while let Some(bi) = stack.pop() {
        let mut found = false;
        func.blocks[bi].term.visit_successors(|succ| {
            let s = succ.0 as usize;
            if succ == target {
                found = true;
            } else if s < func.blocks.len() && !visited[s] {
                visited[s] = true;
                stack.push(s);
            }
        });
        if found {
            return true;
        }
    }
    false
}

fn visit_targets<F: FnMut(&crate::ir::BranchTarget)>(term: &Term, mut f: F) {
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
        Term::Ret(_)
        | Term::TailCall { .. }
        | Term::TailCallIndirect { .. }
        | Term::Trap { .. }
        | Term::Unreachable
        | Term::Unterminated => {}
    }
}

fn visit_targets_mut<F: FnMut(&mut crate::ir::BranchTarget)>(term: &mut Term, mut f: F) {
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
        Term::Ret(_)
        | Term::TailCall { .. }
        | Term::TailCallIndirect { .. }
        | Term::Trap { .. }
        | Term::Unreachable
        | Term::Unterminated => {}
    }
}

fn collect_pred_blocks(func: &Function, target_block: BlockId) -> Vec<BlockId> {
    let mut preds = Vec::new();
    for (bi, b) in func.blocks.iter().enumerate() {
        let mut hits = false;
        visit_targets(&b.term, |t| {
            if t.block == target_block {
                hits = true;
            }
        });
        if hits {
            preds.push(BlockId(bi as u32));
        }
    }
    preds
}

fn pad_incoming_edges(func: &mut Function, target_block: BlockId) {
    let target_params = func.blocks[target_block.0 as usize].params.clone();
    for b in &mut func.blocks {
        visit_targets_mut(&mut b.term, |t| {
            if t.block == target_block && t.args.len() < target_params.len() {
                for &p in &target_params[t.args.len()..] {
                    t.args.push(p);
                }
            }
        });
    }
}

fn rewrite_term_uses(
    term: &mut Term,
    old: ValueId,
    new: ValueId,
    block_params_snap: &[Vec<ValueId>],
    phi_owner: &HashMap<ValueId, BlockId>,
    sealed_blocks: &HashSet<BlockId>,
    recheck: &mut Vec<(BlockId, ValueId)>,
) {
    let mut patch_target = |t: &mut crate::ir::BranchTarget| {
        let tb = t.block;
        let is_sealed = sealed_blocks.contains(&tb);
        for (idx, a) in t.args.iter_mut().enumerate() {
            if *a == old {
                *a = new;
                if is_sealed {
                    if let Some(&q) = block_params_snap
                        .get(tb.0 as usize)
                        .and_then(|ps| ps.get(idx))
                    {
                        if phi_owner.contains_key(&q) {
                            recheck.push((tb, q));
                        }
                    }
                }
            }
        }
    };

    match term {
        Term::Br(t) => patch_target(t),
        Term::BrIf {
            cond,
            then_target,
            else_target,
        } => {
            if *cond == old {
                *cond = new;
            }
            patch_target(then_target);
            patch_target(else_target);
        }
        Term::Switch {
            scrutinee,
            default,
            cases,
        } => {
            if *scrutinee == old {
                *scrutinee = new;
            }
            patch_target(default);
            for (_, t) in cases {
                patch_target(t);
            }
        }
        Term::Ret(vals) => {
            for v in vals {
                if *v == old {
                    *v = new;
                }
            }
        }
        Term::TailCall { args, .. } => {
            for a in args {
                if *a == old {
                    *a = new;
                }
            }
        }
        Term::TailCallIndirect {
            callee_ptr, args, ..
        } => {
            if *callee_ptr == old {
                *callee_ptr = new;
            }
            for a in args {
                if *a == old {
                    *a = new;
                }
            }
        }
        Term::Trap { .. } | Term::Unreachable | Term::Unterminated => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{verify_module, BranchTarget, IcmpOp, IntBinOp};

    #[test]
    fn ssa_builder_handles_diamond_and_nested_loops_with_minimal_phis() {
        // Lower:
        // fn sum_even(n: u64) -> u64 {
        //   let mut i = 0;
        //   let mut acc = 0;
        //   let unchanged = n; // should NOT become a loop block param!
        //   while i < unchanged {
        //     if (i & 1) == 0 {
        //       acc = acc + i;
        //     }
        //     i = i + 1;
        //   }
        //   return acc;
        // }
        let mut mb = ModuleBuilder::new();
        let (_, fb) = mb.begin_function("sum_even", Type::U64);
        let n = fb.add_param(&mut mb, "n", Type::U64);
        let mut ssa = SsaBuilder::new(fb);

        let v_i = ssa.declare_named_var("i", Type::U64);
        let v_acc = ssa.declare_named_var("acc", Type::U64);
        let v_limit = ssa.declare_named_var("limit", Type::U64);

        let entry = fb.create_block(&mut mb, "entry");
        let loop_hdr = fb.create_block(&mut mb, "loop_hdr");
        let loop_body = fb.create_block(&mut mb, "loop_body");
        let then_bb = fb.create_block(&mut mb, "then");
        let merge_bb = fb.create_block(&mut mb, "merge");
        let exit_bb = fb.create_block(&mut mb, "exit");

        // entry
        ssa.seal_block(&mut mb, entry).unwrap();
        let zero = fb.iconst(&mut mb, entry, Type::U64, 0);
        let one = fb.iconst(&mut mb, entry, Type::U64, 1);
        ssa.def_var(&mb, entry, v_i, zero).unwrap();
        ssa.def_var(&mb, entry, v_acc, zero).unwrap();
        ssa.def_var(&mb, entry, v_limit, n).unwrap();
        fb.terminate(
            &mut mb,
            entry,
            Term::Br(BranchTarget {
                block: loop_hdr,
                args: vec![],
            }),
        );

        // loop_hdr (not sealed yet: back-edge comes from merge_bb)
        let cur_i = ssa.use_var(&mut mb, loop_hdr, v_i).unwrap();
        let cur_lim = ssa.use_var(&mut mb, loop_hdr, v_limit).unwrap();
        let cond = fb.icmp(&mut mb, loop_hdr, IcmpOp::Ult, cur_i, cur_lim);
        fb.terminate(
            &mut mb,
            loop_hdr,
            Term::BrIf {
                cond,
                then_target: BranchTarget {
                    block: loop_body,
                    args: vec![],
                },
                else_target: BranchTarget {
                    block: exit_bb,
                    args: vec![],
                },
            },
        );

        // loop_body (only pred is loop_hdr)
        ssa.seal_block(&mut mb, loop_body).unwrap();
        let body_i = ssa.use_var(&mut mb, loop_body, v_i).unwrap();
        let lsb = fb.int_bin(&mut mb, loop_body, IntBinOp::And, body_i, one);
        let is_even = fb.icmp(&mut mb, loop_body, IcmpOp::Eq, lsb, zero);
        fb.terminate(
            &mut mb,
            loop_body,
            Term::BrIf {
                cond: is_even,
                then_target: BranchTarget {
                    block: then_bb,
                    args: vec![],
                },
                else_target: BranchTarget {
                    block: merge_bb,
                    args: vec![],
                },
            },
        );

        // then_bb
        ssa.seal_block(&mut mb, then_bb).unwrap();
        let acc_in = ssa.use_var(&mut mb, then_bb, v_acc).unwrap();
        let i_in = ssa.use_var(&mut mb, then_bb, v_i).unwrap();
        let acc_next = fb.int_bin(&mut mb, then_bb, IntBinOp::Add, acc_in, i_in);
        ssa.def_var(&mb, then_bb, v_acc, acc_next).unwrap();
        fb.terminate(
            &mut mb,
            then_bb,
            Term::Br(BranchTarget {
                block: merge_bb,
                args: vec![],
            }),
        );

        // merge_bb (preds: loop_body, then_bb)
        ssa.seal_block(&mut mb, merge_bb).unwrap();
        let i_m = ssa.use_var(&mut mb, merge_bb, v_i).unwrap();
        let i_next = fb.int_bin(&mut mb, merge_bb, IntBinOp::Add, i_m, one);
        ssa.def_var(&mb, merge_bb, v_i, i_next).unwrap();
        fb.terminate(
            &mut mb,
            merge_bb,
            Term::Br(BranchTarget {
                block: loop_hdr,
                args: vec![],
            }),
        );

        // exit_bb
        ssa.seal_block(&mut mb, exit_bb).unwrap();
        let final_acc = ssa.use_var(&mut mb, exit_bb, v_acc).unwrap();
        fb.terminate(&mut mb, exit_bb, Term::Ret(vec![final_acc]));

        // Seal remaining (loop_hdr)
        ssa.seal_all_blocks(&mut mb).unwrap();

        let module = mb.finish();
        verify_module(&module).expect("SSA-constructed module must verify cleanly");

        // `v_limit` was never modified in the loop -> its trivial phi MUST be eliminated!
        // `loop_hdr` should only have 2 block params (`i` and `acc`), NOT 3!
        let f = &module.functions[0];
        assert_eq!(f.blocks[loop_hdr.0 as usize].params.len(), 2);
        // `merge_bb` should only have 1 block param (`acc`), NOT `i`!
        assert_eq!(f.blocks[merge_bb.0 as usize].params.len(), 1);
    }

    #[test]
    fn ssa_builder_detects_undefined_var_and_type_mismatch() {
        let mut mb = ModuleBuilder::new();
        let (_, fb) = mb.begin_function("bad", Type::I64);
        let mut ssa = SsaBuilder::new(fb);
        let v = ssa.declare_var(Type::I64);
        let entry = fb.create_block(&mut mb, "entry");
        ssa.seal_block(&mut mb, entry).unwrap();

        let bad_val = fb.iconst(&mut mb, entry, Type::I32, 1);
        assert!(matches!(
            ssa.def_var(&mb, entry, v, bad_val),
            Err(SsaError::TypeMismatch { .. })
        ));
        assert!(matches!(
            ssa.use_var(&mut mb, entry, v),
            Err(SsaError::UndefinedVar { .. })
        ));
    }

    #[test]
    fn ir_builder_resolves_trivial_phis_and_handles_unreachable_phi_cycles() {
        let mut mb = ModuleBuilder::new();
        {
            let mut b = mb.begin_ir_builder("trivial_phi_resolve", Type::I64);
            let x = b.add_param("x", Type::I64);
            let v = b.declare_var(Type::I64);
            let entry = b.create_and_switch("entry");
            b.seal_block(entry).unwrap();
            b.def_var(v, x).unwrap();

            let hdr = b.create_block("hdr");
            let dead_a = b.create_block("dead_a");
            let dead_b = b.create_block("dead_b");
            b.br(hdr, vec![]);

            // Read `v` in unsealed `hdr` (creates incomplete phi), seal `hdr` (eliminates trivial phi),
            // then pass the previously-held `ValueId` straight into `b.add` and `b.ret`!
            b.switch_to_block(hdr);
            let held = b.use_var(v).unwrap();
            b.seal_block(hdr).unwrap();
            let one = b.iconst(Type::I64, 1);
            let sum = b.add(held, one);
            b.ret(sum);

            // Unreachable 2-block cycle dead_a <-> dead_b reading `v` before sealing.
            b.switch_to_block(dead_a);
            let _da = b.use_var(v).unwrap();
            b.br(dead_b, vec![]);
            b.switch_to_block(dead_b);
            let _db = b.use_var(v).unwrap();
            b.br(dead_a, vec![]);
            b.seal_all_blocks().unwrap();
        }
        let m = mb.finish();
        verify_module(&m)
            .expect("IrBuilder trivial phi resolution + unreachable cycle must verify");
    }
}

use std::collections::{HashMap, HashSet};

use bedrock_ir::{
    CfgInfo, Function, IcmpOp, Inst, IntBinOp, IntFlags, Module, Term, Type, ValueId,
};

/// Sound dominator-tree range & loop-bounds check elimination pass.
///
/// Proves and removes redundant `trap_if` bounds checks when:
/// - A dominating conditional branch or earlier `trap_if` already proves unsigned (`ult`/`ule`/
///   `ugt`/`uge`) or signed (`slt`/`sle`/`sgt`/`sge` + non-negativity `>= 0`) bounds;
/// - Same-width integer `bitcast` (`i64 <-> u64`, etc.) bridges signed loop checks to unsigned
///   bounds checks;
/// - Monotonic loop induction parameters (`init >= 0`, `step > 0` without signed wrap) are proven
///   non-negative;
/// - 1-hop and constant-bound transitivity (`a <= m && m < 1023` implies `a < 1024`) proves the bound;
/// - Safe constant offsets (`i < len - k` with proven `k <= len` implies `i + c < len` for `c <= k`);
/// - Bitwise masks (`and %x, const`), modulo (`urem %x, const`), or `zext` prove an upper bound.
pub fn eliminate_bounds_checks_module(module: &mut Module) {
    for func in &mut module.functions {
        eliminate_bounds_checks_func(func);
    }
}

enum FactUndo {
    Ult(ValueId, ValueId),
    Ule(ValueId, ValueId),
    Slt(ValueId, ValueId),
    Sle(ValueId, ValueId),
    NonNeg(ValueId),
}

#[derive(Default)]
struct FactSet {
    /// `(a, b)` means unsigned `a < b` is guaranteed true (canonicalized).
    ult: HashSet<(ValueId, ValueId)>,
    ult_by_lhs: HashMap<ValueId, Vec<ValueId>>,
    ult_by_rhs: HashMap<ValueId, Vec<ValueId>>,
    /// `(a, b)` means unsigned `a <= b` is guaranteed true (canonicalized).
    ule: HashSet<(ValueId, ValueId)>,
    ule_by_lhs: HashMap<ValueId, Vec<ValueId>>,
    ule_by_rhs: HashMap<ValueId, Vec<ValueId>>,
    /// `(a, b)` means signed `a <s b` is guaranteed true (canonicalized).
    slt: HashSet<(ValueId, ValueId)>,
    slt_by_lhs: HashMap<ValueId, Vec<ValueId>>,
    /// `(a, b)` means signed `a <=s b` is guaranteed true (canonicalized).
    sle: HashSet<(ValueId, ValueId)>,
    sle_by_lhs: HashMap<ValueId, Vec<ValueId>>,
    /// Values provably `>=s 0` (non-negative in signed interpretation, canonicalized).
    non_neg: HashSet<ValueId>,
    /// Undo trail enabling zero-clone dominator-tree DFS scoping.
    trail: Vec<FactUndo>,
}

#[derive(Copy, Clone)]
enum SelectBound {
    MinU(ValueId, ValueId),
    MaxU(ValueId, ValueId),
    MinS(ValueId, ValueId),
    MaxS(ValueId, ValueId),
}

struct ValueFacts {
    icmps: HashMap<ValueId, (IcmpOp, ValueId, ValueId)>,
    bool_and: HashMap<ValueId, (ValueId, ValueId)>,
    bool_or: HashMap<ValueId, (ValueId, ValueId)>,
    u_consts: HashMap<ValueId, u64>,
    s_consts: HashMap<ValueId, i64>,
    max_vals: HashMap<ValueId, u64>,
    /// `dst -> (src, dst_ty)` for `zext`.
    zext_of: HashMap<ValueId, (ValueId, Type)>,
    /// `dst -> (base, c, flags, dst_ty)` for `add base, const_c`.
    add_const: HashMap<ValueId, (ValueId, u64, IntFlags, Option<Type>)>,
    /// `dst -> (lhs, rhs)` for dynamic `add lhs, rhs` (used for subslice `start + i < end`).
    add_dyn: HashMap<ValueId, (ValueId, ValueId)>,
    /// `canon(base) -> [(sub_dst, k)]` for `sub base, const_k` (non-negative `k`).
    sub_const_by_base: HashMap<ValueId, Vec<(ValueId, u64)>>,
    /// `canon(end) -> [(sub_dst, canon(start))]` for dynamic `sub end, start`.
    sub_dyn_by_base: HashMap<ValueId, Vec<(ValueId, ValueId)>>,
    /// `dst -> SelectBound` for `min`/`max` select idioms (`select (a < b), a, b`, etc.).
    select_bounds: HashMap<ValueId, SelectBound>,
    /// `dst -> canonical_src` for same-width integer `bitcast` (`i64 <-> u64`, etc.).
    same_bits: HashMap<ValueId, ValueId>,
}

impl ValueFacts {
    fn canon(&self, mut v: ValueId) -> ValueId {
        let mut hops = 0;
        while let Some(&next) = self.same_bits.get(&v) {
            v = next;
            hops += 1;
            if hops > 16 {
                break;
            }
        }
        v
    }
}

impl FactSet {
    fn checkpoint(&self) -> usize {
        self.trail.len()
    }

    fn rollback(&mut self, mark: usize) {
        while self.trail.len() > mark {
            match self.trail.pop().unwrap() {
                FactUndo::Ult(a, b) => {
                    self.ult.remove(&(a, b));
                    if let Some(v) = self.ult_by_lhs.get_mut(&a) {
                        v.pop();
                    }
                    if let Some(v) = self.ult_by_rhs.get_mut(&b) {
                        v.pop();
                    }
                }
                FactUndo::Ule(a, b) => {
                    self.ule.remove(&(a, b));
                    if let Some(v) = self.ule_by_lhs.get_mut(&a) {
                        v.pop();
                    }
                    if let Some(v) = self.ule_by_rhs.get_mut(&b) {
                        v.pop();
                    }
                }
                FactUndo::Slt(a, b) => {
                    self.slt.remove(&(a, b));
                    if let Some(v) = self.slt_by_lhs.get_mut(&a) {
                        v.pop();
                    }
                }
                FactUndo::Sle(a, b) => {
                    self.sle.remove(&(a, b));
                    if let Some(v) = self.sle_by_lhs.get_mut(&a) {
                        v.pop();
                    }
                }
                FactUndo::NonNeg(v) => {
                    self.non_neg.remove(&v);
                }
            }
        }
    }

    fn insert_ult(&mut self, a: ValueId, b: ValueId) {
        if self.ult.insert((a, b)) {
            self.ult_by_lhs.entry(a).or_default().push(b);
            self.ult_by_rhs.entry(b).or_default().push(a);
            self.trail.push(FactUndo::Ult(a, b));
        }
    }

    fn insert_ule(&mut self, a: ValueId, b: ValueId) {
        if self.ule.insert((a, b)) {
            self.ule_by_lhs.entry(a).or_default().push(b);
            self.ule_by_rhs.entry(b).or_default().push(a);
            self.trail.push(FactUndo::Ule(a, b));
        }
    }

    fn insert_slt(&mut self, a: ValueId, b: ValueId) {
        if self.slt.insert((a, b)) {
            self.slt_by_lhs.entry(a).or_default().push(b);
            self.trail.push(FactUndo::Slt(a, b));
        }
    }

    fn insert_sle(&mut self, a: ValueId, b: ValueId) {
        if self.sle.insert((a, b)) {
            self.sle_by_lhs.entry(a).or_default().push(b);
            self.trail.push(FactUndo::Sle(a, b));
        }
    }

    fn insert_non_neg(&mut self, v: ValueId) {
        if self.non_neg.insert(v) {
            self.trail.push(FactUndo::NonNeg(v));
        }
    }

    fn ult_outs(&self, a: ValueId) -> &[ValueId] {
        self.ult_by_lhs.get(&a).map(Vec::as_slice).unwrap_or(&[])
    }

    fn ule_outs(&self, a: ValueId) -> &[ValueId] {
        self.ule_by_lhs.get(&a).map(Vec::as_slice).unwrap_or(&[])
    }

    fn ult_ins(&self, b: ValueId) -> &[ValueId] {
        self.ult_by_rhs.get(&b).map(Vec::as_slice).unwrap_or(&[])
    }

    fn ule_ins(&self, b: ValueId) -> &[ValueId] {
        self.ule_by_rhs.get(&b).map(Vec::as_slice).unwrap_or(&[])
    }

    fn slt_outs(&self, a: ValueId) -> &[ValueId] {
        self.slt_by_lhs.get(&a).map(Vec::as_slice).unwrap_or(&[])
    }

    fn sle_outs(&self, a: ValueId) -> &[ValueId] {
        self.sle_by_lhs.get(&a).map(Vec::as_slice).unwrap_or(&[])
    }

    fn record_bool(&mut self, cond: ValueId, is_true: bool, vf: &ValueFacts) {
        self.record_bool_rec(cond, is_true, vf, 0);
    }

    fn record_bool_rec(&mut self, cond: ValueId, is_true: bool, vf: &ValueFacts, depth: u8) {
        if depth >= 8 {
            return;
        }
        if let Some(&(op, lhs, rhs)) = vf.icmps.get(&cond) {
            self.record_icmp(op, lhs, rhs, is_true, vf);
            return;
        }
        if is_true {
            if let Some(&(a, b)) = vf.bool_and.get(&cond) {
                self.record_bool_rec(a, true, vf, depth + 1);
                self.record_bool_rec(b, true, vf, depth + 1);
            }
        } else if let Some(&(a, b)) = vf.bool_or.get(&cond) {
            self.record_bool_rec(a, false, vf, depth + 1);
            self.record_bool_rec(b, false, vf, depth + 1);
        }
    }

    fn is_bool_provably_false(&self, cond: ValueId, vf: &ValueFacts) -> bool {
        self.is_bool_provably_false_rec(cond, vf, 0)
    }

    fn is_bool_provably_false_rec(&self, cond: ValueId, vf: &ValueFacts, depth: u8) -> bool {
        if depth >= 8 {
            return false;
        }
        if let Some(&(op, lhs, rhs)) = vf.icmps.get(&cond) {
            return self.is_provably_false(op, lhs, rhs, vf);
        }
        if let Some(&(a, b)) = vf.bool_and.get(&cond) {
            return self.is_bool_provably_false_rec(a, vf, depth + 1)
                || self.is_bool_provably_false_rec(b, vf, depth + 1);
        }
        if let Some(&(a, b)) = vf.bool_or.get(&cond) {
            return self.is_bool_provably_false_rec(a, vf, depth + 1)
                && self.is_bool_provably_false_rec(b, vf, depth + 1);
        }
        false
    }

    fn record_icmp(
        &mut self,
        op: IcmpOp,
        lhs: ValueId,
        rhs: ValueId,
        is_true: bool,
        vf: &ValueFacts,
    ) {
        let lhs = vf.canon(lhs);
        let rhs = vf.canon(rhs);
        let effective = if is_true { op } else { invert_icmp(op) };
        match effective {
            IcmpOp::Ult => {
                self.insert_ult(lhs, rhs);
                self.insert_ule(lhs, rhs);
            }
            IcmpOp::Ule => {
                self.insert_ule(lhs, rhs);
            }
            IcmpOp::Ugt => {
                self.insert_ult(rhs, lhs);
                self.insert_ule(rhs, lhs);
            }
            IcmpOp::Uge => {
                self.insert_ule(rhs, lhs);
            }
            IcmpOp::Slt => {
                self.insert_slt(lhs, rhs);
                self.insert_sle(lhs, rhs);
                // `0 <s rhs` or `-1 <s rhs` => `rhs >=s 0`
                if vf.s_consts.get(&lhs).is_some_and(|&c| c >= -1) || self.is_non_neg(lhs, vf) {
                    self.insert_non_neg(rhs);
                }
            }
            IcmpOp::Sle => {
                self.insert_sle(lhs, rhs);
                // `0 <=s rhs` => `rhs >=s 0`
                if vf.s_consts.get(&lhs).is_some_and(|&c| c >= 0) || self.is_non_neg(lhs, vf) {
                    self.insert_non_neg(rhs);
                }
            }
            IcmpOp::Sgt => {
                self.insert_slt(rhs, lhs);
                self.insert_sle(rhs, lhs);
                if vf.s_consts.get(&rhs).is_some_and(|&c| c >= -1) || self.is_non_neg(rhs, vf) {
                    self.insert_non_neg(lhs);
                }
            }
            IcmpOp::Sge => {
                self.insert_sle(rhs, lhs);
                if vf.s_consts.get(&rhs).is_some_and(|&c| c >= 0) || self.is_non_neg(rhs, vf) {
                    self.insert_non_neg(lhs);
                }
            }
            IcmpOp::Eq => {
                self.insert_ule(lhs, rhs);
                self.insert_ule(rhs, lhs);
                self.insert_sle(lhs, rhs);
                self.insert_sle(rhs, lhs);
                if self.is_non_neg(lhs, vf) {
                    self.insert_non_neg(rhs);
                }
                if self.is_non_neg(rhs, vf) {
                    self.insert_non_neg(lhs);
                }
            }
            IcmpOp::Ne => {
                if vf.u_consts.get(&lhs) == Some(&0) {
                    self.insert_ult(lhs, rhs);
                    self.insert_ule(lhs, rhs);
                }
                if vf.u_consts.get(&rhs) == Some(&0) {
                    self.insert_ult(rhs, lhs);
                    self.insert_ule(rhs, lhs);
                }
            }
        }
    }

    fn is_non_neg(&self, v: ValueId, vf: &ValueFacts) -> bool {
        let v = vf.canon(v);
        if self.non_neg.contains(&v) {
            return true;
        }
        if vf.s_consts.get(&v).is_some_and(|&c| c >= 0) {
            return true;
        }
        if let Some(&(_, dst_ty)) = vf.zext_of.get(&v) {
            // `zext` from a strictly narrower integer type always has sign bit 0 -> non-negative.
            if dst_ty.bit_width().unwrap_or(0) > 1 {
                return true;
            }
        }
        // `add nsw base, c` with `base >= 0` and `0 <=s c` (at `v`'s bit width) is provably non-negative.
        if let Some(&(base, c, flags, ty)) = vf.add_const.get(&v) {
            let signed_max = ty.and_then(|t| match t {
                Type::I8 | Type::U8 => Some(i8::MAX as u64),
                Type::I16 | Type::U16 => Some(i16::MAX as u64),
                Type::I32 | Type::U32 => Some(i32::MAX as u64),
                Type::I64 | Type::U64 => Some(i64::MAX as u64),
                _ => None,
            });
            if flags.nsw && signed_max.is_some_and(|m| c <= m) && self.is_non_neg(base, vf) {
                return true;
            }
        }
        // `min_s(a, b) >= 0` if both `a, b >= 0`; `max_s(a, b) >= 0` if either `a >= 0` or `b >= 0`.
        if let Some(&sb) = vf.select_bounds.get(&v) {
            match sb {
                SelectBound::MinS(x, y) => {
                    if self.is_non_neg(x, vf) && self.is_non_neg(y, vf) {
                        return true;
                    }
                }
                SelectBound::MaxS(x, y) => {
                    if self.is_non_neg(x, vf) || self.is_non_neg(y, vf) {
                        return true;
                    }
                }
                SelectBound::MinU(_, _) | SelectBound::MaxU(_, _) => {}
            }
        }
        false
    }

    fn has_ult(&self, a: ValueId, b: ValueId, vf: &ValueFacts) -> bool {
        let a = vf.canon(a);
        let b = vf.canon(b);
        if self.ult.contains(&(a, b)) {
            return true;
        }
        // Signed bridge: if `0 <=s a` and `a <s b`, then both are non-negative so `a <u b`!
        if self.is_non_neg(a, vf) && self.has_slt_direct_or_trans(a, b, vf) {
            return true;
        }
        // Constant upper bound: `max_vals[a] < const_b`
        if let (Some(&hi), Some(&bound)) = (vf.max_vals.get(&a), vf.u_consts.get(&b)) {
            if hi < bound {
                return true;
            }
        }
        // Constant comparison transitivity on unsigned facts: `a <u c` with `c <= bound`
        // or `a <=u c` with `c < bound`.
        let bound_b = vf.u_consts.get(&b).copied();
        if let Some(bound) = bound_b {
            for &m in self.ult_outs(a) {
                if vf.u_consts.get(&m).is_some_and(|&c| c <= bound) {
                    return true;
                }
            }
            for &m in self.ule_outs(a) {
                if vf.u_consts.get(&m).is_some_and(|&c| c < bound) {
                    return true;
                }
            }
        }
        // 1-hop transitivity: `a <u m && m <=u b` or `a <=u m && m <u b`
        for &m in self.ult_outs(a) {
            if self.ule.contains(&(m, b))
                || self.ult.contains(&(m, b))
                || bound_b.is_some_and(|bound| {
                    self.ule_outs(m)
                        .iter()
                        .any(|c| vf.u_consts.get(c).is_some_and(|&cv| cv <= bound))
                        || self
                            .ult_outs(m)
                            .iter()
                            .any(|c| vf.u_consts.get(c).is_some_and(|&cv| cv <= bound))
                })
            {
                return true;
            }
        }
        for &m in self.ule_outs(a) {
            if self.ult.contains(&(m, b))
                || bound_b.is_some_and(|bound| {
                    self.ult_outs(m)
                        .iter()
                        .any(|c| vf.u_consts.get(c).is_some_and(|&cv| cv <= bound))
                        || self
                            .ule_outs(m)
                            .iter()
                            .any(|c| vf.u_consts.get(c).is_some_and(|&cv| cv < bound))
                })
            {
                return true;
            }
        }
        // `zext` monotonicity: `zext(x) <u zext(y)` if `x <u y`
        if let (Some(&(sx, _)), Some(&(sy, _))) = (vf.zext_of.get(&a), vf.zext_of.get(&b)) {
            if self.ult.contains(&(vf.canon(sx), vf.canon(sy))) {
                return true;
            }
        }
        // Safe constant offset: `a = add(i, c)` and:
        // (1) `i <u (b - k)` with `c <= k` and proven `k <=u b`
        // (2) `b` is a constant `bound >= c` and `i <u (bound - c)` (checked via `has_ult` / signed upper bound).
        if let Some(&(i, c, _, _)) = vf.add_const.get(&a) {
            let i = vf.canon(i);
            if let Some(subs) = vf.sub_const_by_base.get(&b) {
                for &(sub_v, k) in subs {
                    if c <= k && self.ult.contains(&(i, vf.canon(sub_v))) {
                        // Verify `k <=u b` so `b - k` cannot wrap.
                        let no_underflow = self
                            .ule_ins(b)
                            .iter()
                            .any(|lo| vf.u_consts.get(lo).is_some_and(|&lv| lv >= k))
                            || self.ult_ins(b).iter().any(|lo| {
                                vf.u_consts
                                    .get(lo)
                                    .is_some_and(|&lv| lv.saturating_add(1) >= k)
                            })
                            || bound_b.is_some_and(|bv| bv >= k);
                        if no_underflow {
                            return true;
                        }
                    }
                }
            }
            if let Some(bound) = bound_b {
                if c <= bound && self.is_non_neg(i, vf) {
                    let max_i = (bound - c).min(i64::MAX as u64) as i64;
                    if self.has_slt_const(i, max_i, vf) {
                        return true;
                    }
                }
            }
        }
        // Dynamic subslice offset: `a = start + i` with `start <=u end`, `end <=u b`, and `i <u (end - start)`.
        if let Some(&(lhs, rhs)) = vf.add_dyn.get(&a) {
            let check_subslice = |start: ValueId, idx: ValueId| -> bool {
                // Direct `end == b` or any `end <=u b` recorded in `ule_ins(b)`.
                let check_end = |end: ValueId| -> bool {
                    let Some(subs) = vf.sub_dyn_by_base.get(&end) else {
                        return false;
                    };
                    for &(sub_v, sub_start) in subs {
                        if sub_start == start
                            && self.has_ule_shallow(start, end, vf)
                            && (self.ult.contains(&(idx, vf.canon(sub_v)))
                                || self.ult_outs(idx).contains(&vf.canon(sub_v))
                                || self
                                    .ule_outs(idx)
                                    .iter()
                                    .any(|&m| self.ult.contains(&(m, vf.canon(sub_v)))))
                        {
                            return true;
                        }
                    }
                    false
                };
                if check_end(b) {
                    return true;
                }
                for &end in self.ule_ins(b) {
                    if check_end(end) {
                        return true;
                    }
                }
                false
            };
            if check_subslice(lhs, rhs) || check_subslice(rhs, lhs) {
                return true;
            }
        }
        false
    }

    fn has_ule_shallow(&self, a: ValueId, b: ValueId, vf: &ValueFacts) -> bool {
        let a = vf.canon(a);
        let b = vf.canon(b);
        a == b
            || self.ule.contains(&(a, b))
            || self.ult.contains(&(a, b))
            || (self.is_non_neg(a, vf) && self.has_sle_direct_or_trans(a, b, vf))
    }

    fn has_ule(&self, a: ValueId, b: ValueId, vf: &ValueFacts) -> bool {
        let a = vf.canon(a);
        let b = vf.canon(b);
        if self.ule.contains(&(a, b)) || self.has_ult(a, b, vf) {
            return true;
        }
        if self.is_non_neg(a, vf) && self.has_sle_direct_or_trans(a, b, vf) {
            return true;
        }
        if let (Some(&hi), Some(&bound)) = (vf.max_vals.get(&a), vf.u_consts.get(&b)) {
            if hi <= bound {
                return true;
            }
        }
        if let Some(&bound) = vf.u_consts.get(&b) {
            for &m in self.ule_outs(a) {
                if vf.u_consts.get(&m).is_some_and(|&c| c <= bound) {
                    return true;
                }
            }
        }
        for &m in self.ule_outs(a) {
            if self.ule.contains(&(m, b)) {
                return true;
            }
        }
        if let (Some(&(sx, _)), Some(&(sy, _))) = (vf.zext_of.get(&a), vf.zext_of.get(&b)) {
            if self.ule.contains(&(vf.canon(sx), vf.canon(sy))) {
                return true;
            }
        }
        // Dynamic subslice end: `a = start + sub_len` with `start <=u end`, `end <=u b`, and `sub_len <=u (end - start)`.
        if let Some(&(lhs, rhs)) = vf.add_dyn.get(&a) {
            let check_subslice = |start: ValueId, len_v: ValueId| -> bool {
                let check_end = |end: ValueId| -> bool {
                    let Some(subs) = vf.sub_dyn_by_base.get(&end) else {
                        return false;
                    };
                    for &(sub_v, sub_start) in subs {
                        let sub_c = vf.canon(sub_v);
                        if sub_start == start
                            && self.has_ule_shallow(start, end, vf)
                            && (len_v == sub_c
                                || self.ule.contains(&(len_v, sub_c))
                                || self.ult.contains(&(len_v, sub_c)))
                        {
                            return true;
                        }
                    }
                    false
                };
                if check_end(b) {
                    return true;
                }
                for &end in self.ule_ins(b) {
                    if check_end(end) {
                        return true;
                    }
                }
                false
            };
            if check_subslice(lhs, rhs) || check_subslice(rhs, lhs) {
                return true;
            }
        }
        false
    }

    /// Returns true if `a <s bound` is provable via direct or 1-hop signed facts against constants.
    fn has_slt_const(&self, a: ValueId, bound: i64, vf: &ValueFacts) -> bool {
        let a = vf.canon(a);
        if vf.s_consts.get(&a).is_some_and(|&ca| ca < bound) {
            return true;
        }
        for &m in self.slt_outs(a) {
            if vf.s_consts.get(&m).is_some_and(|&cm| cm <= bound) {
                return true;
            }
            for &c in self.sle_outs(m) {
                if vf.s_consts.get(&c).is_some_and(|&cc| cc <= bound) {
                    return true;
                }
            }
            for &c in self.slt_outs(m) {
                if vf.s_consts.get(&c).is_some_and(|&cc| cc <= bound) {
                    return true;
                }
            }
        }
        for &m in self.sle_outs(a) {
            if vf.s_consts.get(&m).is_some_and(|&cm| cm < bound) {
                return true;
            }
            for &c in self.slt_outs(m) {
                if vf.s_consts.get(&c).is_some_and(|&cc| cc <= bound) {
                    return true;
                }
            }
            for &c in self.sle_outs(m) {
                if vf.s_consts.get(&c).is_some_and(|&cc| cc < bound) {
                    return true;
                }
            }
        }
        false
    }

    fn has_slt_direct_or_trans(&self, a: ValueId, b: ValueId, vf: &ValueFacts) -> bool {
        let a = vf.canon(a);
        let b = vf.canon(b);
        if self.slt.contains(&(a, b)) {
            return true;
        }
        if let Some(&cb) = vf.s_consts.get(&b) {
            if self.has_slt_const(a, cb, vf) {
                return true;
            }
        }
        for &m in self.slt_outs(a) {
            if self.sle.contains(&(m, b)) || self.slt.contains(&(m, b)) {
                return true;
            }
        }
        for &m in self.sle_outs(a) {
            if self.slt.contains(&(m, b)) {
                return true;
            }
        }
        false
    }

    fn has_sle_direct_or_trans(&self, a: ValueId, b: ValueId, vf: &ValueFacts) -> bool {
        let a = vf.canon(a);
        let b = vf.canon(b);
        if self.sle.contains(&(a, b)) || self.has_slt_direct_or_trans(a, b, vf) {
            return true;
        }
        if let Some(&cb) = vf.s_consts.get(&b) {
            if vf.s_consts.get(&a).is_some_and(|&ca| ca <= cb) {
                return true;
            }
            for &m in self.sle_outs(a) {
                if vf.s_consts.get(&m).is_some_and(|&cm| cm <= cb) {
                    return true;
                }
                for &c in self.sle_outs(m) {
                    if vf.s_consts.get(&c).is_some_and(|&cc| cc <= cb) {
                        return true;
                    }
                }
            }
        }
        for &m in self.sle_outs(a) {
            if self.sle.contains(&(m, b)) {
                return true;
            }
        }
        false
    }

    fn is_provably_false(&self, op: IcmpOp, lhs: ValueId, rhs: ValueId, vf: &ValueFacts) -> bool {
        let lhs = vf.canon(lhs);
        let rhs = vf.canon(rhs);
        match op {
            // `trap_if (idx >=u len)` is provably false if `idx <u len`.
            IcmpOp::Uge => self.has_ult(lhs, rhs, vf),
            // `trap_if (idx >u len)` is provably false if `idx <=u len`.
            IcmpOp::Ugt => self.has_ule(lhs, rhs, vf),
            // `trap_if (len <=u idx)` is provably false if `idx <u len`.
            IcmpOp::Ule => self.has_ult(rhs, lhs, vf),
            // `trap_if (len <u idx)` is provably false if `idx <=u len`.
            IcmpOp::Ult => self.has_ule(rhs, lhs, vf),
            // `trap_if (idx <s 0)` is provably false if `idx >=s 0`, or `idx >=s rhs`.
            IcmpOp::Slt => {
                if vf.s_consts.get(&rhs) == Some(&0) && self.is_non_neg(lhs, vf) {
                    return true;
                }
                self.has_sle_direct_or_trans(rhs, lhs, vf)
            }
            // `trap_if (idx <=s rhs)` is provably false if `rhs <s idx`.
            IcmpOp::Sle => self.has_slt_direct_or_trans(rhs, lhs, vf),
            // `trap_if (idx >=s len)` is provably false if `idx <s len`.
            IcmpOp::Sge => self.has_slt_direct_or_trans(lhs, rhs, vf),
            // `trap_if (idx >s len)` is provably false if `idx <=s len`.
            IcmpOp::Sgt => {
                if vf.s_consts.get(&lhs) == Some(&0) && self.is_non_neg(rhs, vf) {
                    return true;
                }
                self.has_sle_direct_or_trans(lhs, rhs, vf)
            }
            IcmpOp::Eq => {
                self.has_ult(lhs, rhs, vf)
                    || self.has_ult(rhs, lhs, vf)
                    || self.has_slt_direct_or_trans(lhs, rhs, vf)
                    || self.has_slt_direct_or_trans(rhs, lhs, vf)
            }
            IcmpOp::Ne => {
                lhs == rhs || (self.ule.contains(&(lhs, rhs)) && self.ule.contains(&(rhs, lhs)))
            }
        }
    }
}

fn invert_icmp(op: IcmpOp) -> IcmpOp {
    match op {
        IcmpOp::Eq => IcmpOp::Ne,
        IcmpOp::Ne => IcmpOp::Eq,
        IcmpOp::Slt => IcmpOp::Sge,
        IcmpOp::Sle => IcmpOp::Sgt,
        IcmpOp::Sgt => IcmpOp::Sle,
        IcmpOp::Sge => IcmpOp::Slt,
        IcmpOp::Ult => IcmpOp::Uge,
        IcmpOp::Ule => IcmpOp::Ugt,
        IcmpOp::Ugt => IcmpOp::Ule,
        IcmpOp::Uge => IcmpOp::Ult,
    }
}

fn mask_to_u64(ty: Type, v: i128) -> Option<u64> {
    match ty {
        Type::U8 => Some((v as u8) as u64),
        Type::U16 => Some((v as u16) as u64),
        Type::U32 => Some((v as u32) as u64),
        Type::U64 => Some(v as u64),
        Type::I8 => {
            let sv = v as i8;
            if sv >= 0 {
                Some(sv as u64)
            } else {
                None
            }
        }
        Type::I16 => {
            let sv = v as i16;
            if sv >= 0 {
                Some(sv as u64)
            } else {
                None
            }
        }
        Type::I32 => {
            let sv = v as i32;
            if sv >= 0 {
                Some(sv as u64)
            } else {
                None
            }
        }
        Type::I64 if (0..=i64::MAX as i128).contains(&v) => Some(v as u64),
        _ => None,
    }
}

fn signed_const(ty: Type, v: i128) -> Option<i64> {
    match ty {
        Type::I8 | Type::U8 => Some((v as i8) as i64),
        Type::I16 | Type::U16 => Some((v as i16) as i64),
        Type::I32 | Type::U32 => Some((v as i32) as i64),
        Type::I64 | Type::U64 => Some(v as i64),
        _ => None,
    }
}

fn signed_type_max(ty: Type) -> Option<i64> {
    match ty {
        Type::I8 => Some(i8::MAX as i64),
        Type::I16 => Some(i16::MAX as i64),
        Type::I32 => Some(i32::MAX as i64),
        Type::I64 => Some(i64::MAX),
        _ => None,
    }
}

fn incoming_args_for_block(
    func: &Function,
    cfg: &CfgInfo,
    target_bi: usize,
) -> Vec<(usize, Vec<ValueId>)> {
    let mut edges = Vec::new();
    for &pred in &cfg.preds[target_bi] {
        if !cfg.reachable[pred] {
            continue;
        }
        match &func.blocks[pred].term {
            Term::Br(t) if t.block.0 as usize == target_bi => {
                edges.push((pred, t.args.clone()));
            }
            Term::BrIf {
                then_target,
                else_target,
                ..
            } => {
                if then_target.block.0 as usize == target_bi {
                    edges.push((pred, then_target.args.clone()));
                }
                if else_target.block.0 as usize == target_bi {
                    edges.push((pred, else_target.args.clone()));
                }
            }
            Term::Switch { default, cases, .. } => {
                if default.block.0 as usize == target_bi {
                    edges.push((pred, default.args.clone()));
                }
                for (_, t) in cases {
                    if t.block.0 as usize == target_bi {
                        edges.push((pred, t.args.clone()));
                    }
                }
            }
            _ => {}
        }
    }
    edges
}

/// Checks whether a header block `bi` gates its body (which reaches back-edge `pred`) with an
/// upper-bound check proving `param + step` cannot overflow signed integer max.
#[allow(clippy::too_many_arguments)]
fn back_edge_step_cannot_wrap(
    func: &Function,
    cfg: &CfgInfo,
    hdr_bi: usize,
    back_pred: usize,
    param: ValueId,
    param_ty: Type,
    step: u64,
    flags: IntFlags,
    hdr_facts: &mut FactSet,
    vf: &ValueFacts,
) -> bool {
    let Some(ty_max) = signed_type_max(param_ty) else {
        return false;
    };
    if step == 0 || step > ty_max as u64 {
        return false;
    }
    if flags.nsw {
        return true;
    }
    // Check if the header's conditional branch gates the path to `back_pred` with `param <s bound`
    // (safe for `step == 1`) or `param <=s bound` with `bound <s (ty_max - step + 1)`.
    if let Term::BrIf {
        cond,
        then_target,
        else_target,
    } = &func.blocks[hdr_bi].term
    {
        if then_target.block == else_target.block {
            return false;
        }
        let then_bi = then_target.block.0 as usize;
        let else_bi = else_target.block.0 as usize;
        // Require the gated branch target to have `hdr_bi` as its sole reachable predecessor so
        // the alternate branch cannot merge into it and bypass the upper-bound guard.
        let sole_hdr_pred = |target_bi: usize| -> bool {
            cfg.preds[target_bi]
                .iter()
                .copied()
                .filter(|&p| cfg.reachable[p])
                .all(|p| p == hdr_bi)
        };
        let is_true = if cfg.dominates(then_bi, back_pred)
            && !cfg.dominates(else_bi, back_pred)
            && sole_hdr_pred(then_bi)
        {
            true
        } else if cfg.dominates(else_bi, back_pred)
            && !cfg.dominates(then_bi, back_pred)
            && sole_hdr_pred(else_bi)
        {
            false
        } else {
            return false;
        };
        let mark = hdr_facts.checkpoint();
        hdr_facts.record_bool(*cond, is_true, vf);
        let p = vf.canon(param);
        let safe = (step == 1 && !hdr_facts.slt_outs(p).is_empty()) || {
            let safe_limit = ty_max.saturating_sub(step as i64).saturating_add(1);
            hdr_facts.has_slt_const(p, safe_limit, vf)
        };
        hdr_facts.rollback(mark);
        return safe;
    }
    false
}

fn eliminate_bounds_checks_func(func: &mut Function) {
    let has_traps = func
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| matches!(i, Inst::TrapIf { .. })));
    if !has_traps || func.blocks.is_empty() {
        return;
    }

    let cfg = CfgInfo::compute(func);

    // Collect definitions in RPO order so dominating constants/masks/casts are always seen first.
    let mut vf = ValueFacts {
        icmps: HashMap::new(),
        bool_and: HashMap::new(),
        bool_or: HashMap::new(),
        u_consts: HashMap::new(),
        s_consts: HashMap::new(),
        max_vals: HashMap::new(),
        zext_of: HashMap::new(),
        add_const: HashMap::new(),
        add_dyn: HashMap::new(),
        sub_const_by_base: HashMap::new(),
        sub_dyn_by_base: HashMap::new(),
        select_bounds: HashMap::new(),
        same_bits: HashMap::new(),
    };

    for &bi in &cfg.rpo {
        for inst in &func.blocks[bi].insts {
            match *inst {
                Inst::IConst { dst, ty, value } => {
                    if let Some(u) = mask_to_u64(ty, value) {
                        vf.u_consts.insert(dst, u);
                        vf.max_vals.insert(dst, u);
                    }
                    if let Some(s) = signed_const(ty, value) {
                        vf.s_consts.insert(dst, s);
                    }
                }
                Inst::Bitcast { dst, ty, val } => {
                    if ty.is_int() {
                        if let Some(src_ty) = func.value_type(val) {
                            if src_ty.is_int() && src_ty.bit_width() == ty.bit_width() {
                                let root = vf.canon(val);
                                vf.same_bits.insert(dst, root);
                            }
                        }
                    }
                }
                Inst::Icmp { dst, op, lhs, rhs } => {
                    vf.icmps.insert(dst, (op, lhs, rhs));
                }
                Inst::Zext { dst, ty, val } => {
                    let root = vf.canon(val);
                    vf.zext_of.insert(dst, (root, ty));
                    if let Some(&m) = vf.max_vals.get(&root) {
                        vf.max_vals.insert(dst, m);
                    } else if let Some(src_ty) = func.value_type(val) {
                        if let Some(bits) = src_ty.bit_width() {
                            if bits < 64 {
                                vf.max_vals.insert(dst, (1u64 << bits) - 1);
                            }
                        }
                    }
                }
                Inst::IntBin {
                    dst,
                    op: IntBinOp::And,
                    lhs,
                    rhs,
                    ..
                } => {
                    if func.value_type(dst) == Some(Type::Bool) {
                        vf.bool_and.insert(dst, (lhs, rhs));
                    }
                    let l = vf.canon(lhs);
                    let r = vf.canon(rhs);
                    let hi = match (vf.max_vals.get(&l), vf.max_vals.get(&r)) {
                        (Some(&a), Some(&b)) => Some(a.min(b)),
                        (Some(&a), None) => Some(a),
                        (None, Some(&b)) => Some(b),
                        (None, None) => None,
                    };
                    if let Some(m) = hi {
                        vf.max_vals.insert(dst, m);
                    }
                }
                Inst::IntBin {
                    dst,
                    op: IntBinOp::Or,
                    lhs,
                    rhs,
                    ..
                } => {
                    if func.value_type(dst) == Some(Type::Bool) {
                        vf.bool_or.insert(dst, (lhs, rhs));
                    }
                }
                Inst::IntBin {
                    dst,
                    op: IntBinOp::Urem,
                    rhs,
                    ..
                } => {
                    let r = vf.canon(rhs);
                    if let Some(&m) = vf.u_consts.get(&r) {
                        if m > 0 {
                            vf.max_vals.insert(dst, m - 1);
                        }
                    }
                }
                Inst::IntBin {
                    dst,
                    op: IntBinOp::Add,
                    lhs,
                    rhs,
                    flags,
                } => {
                    let l = vf.canon(lhs);
                    let r = vf.canon(rhs);
                    let dst_ty = func.value_type(dst);
                    if let Some(&c) = vf.u_consts.get(&r) {
                        vf.add_const.insert(dst, (l, c, flags, dst_ty));
                    } else if let Some(&c) = vf.u_consts.get(&l) {
                        vf.add_const.insert(dst, (r, c, flags, dst_ty));
                    } else {
                        vf.add_dyn.insert(dst, (l, r));
                    }
                }
                Inst::IntBin {
                    dst,
                    op: IntBinOp::Sub,
                    lhs,
                    rhs,
                    ..
                } => {
                    let l = vf.canon(lhs);
                    let r = vf.canon(rhs);
                    if let Some(&k) = vf.u_consts.get(&r) {
                        vf.sub_const_by_base.entry(l).or_default().push((dst, k));
                    } else {
                        vf.sub_dyn_by_base.entry(l).or_default().push((dst, r));
                    }
                }
                Inst::Select {
                    dst,
                    cond,
                    then_val,
                    else_val,
                } => {
                    if let Some(&(op, lhs, rhs)) = vf.icmps.get(&cond) {
                        let l = vf.canon(lhs);
                        let r = vf.canon(rhs);
                        let t = vf.canon(then_val);
                        let e = vf.canon(else_val);
                        let bound = match op {
                            IcmpOp::Ult | IcmpOp::Ule if l == t && r == e => {
                                Some(SelectBound::MinU(l, r))
                            }
                            IcmpOp::Ugt | IcmpOp::Uge if l == e && r == t => {
                                Some(SelectBound::MinU(l, r))
                            }
                            IcmpOp::Ult | IcmpOp::Ule if l == e && r == t => {
                                Some(SelectBound::MaxU(l, r))
                            }
                            IcmpOp::Ugt | IcmpOp::Uge if l == t && r == e => {
                                Some(SelectBound::MaxU(l, r))
                            }
                            IcmpOp::Slt | IcmpOp::Sle if l == t && r == e => {
                                Some(SelectBound::MinS(l, r))
                            }
                            IcmpOp::Sgt | IcmpOp::Sge if l == e && r == t => {
                                Some(SelectBound::MinS(l, r))
                            }
                            IcmpOp::Slt | IcmpOp::Sle if l == e && r == t => {
                                Some(SelectBound::MaxS(l, r))
                            }
                            IcmpOp::Sgt | IcmpOp::Sge if l == t && r == e => {
                                Some(SelectBound::MaxS(l, r))
                            }
                            _ => None,
                        };
                        if let Some(sb) = bound {
                            vf.select_bounds.insert(dst, sb);
                            if let SelectBound::MinU(a, b) = sb {
                                let hi = match (vf.max_vals.get(&a), vf.max_vals.get(&b)) {
                                    (Some(&ha), Some(&hb)) => Some(ha.min(hb)),
                                    (Some(&ha), None) => Some(ha),
                                    (None, Some(&hb)) => Some(hb),
                                    (None, None) => None,
                                };
                                if let Some(m) = hi {
                                    vf.max_vals.insert(dst, m);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // Build dominator-tree children lists so we traverse parents strictly before children.
    let n = func.blocks.len();
    let mut dom_children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for bi in 1..n {
        if !cfg.reachable[bi] {
            continue;
        }
        if let Some(p) = cfg.idom[bi] {
            dom_children[p].push(bi);
        }
    }

    enum DfsStep {
        Enter(usize),
        Exit(usize),
    }

    let mut facts = FactSet::default();
    // Seed global SSA min/max facts from `select` instructions (valid everywhere `dst` is in scope).
    for (&dst, &sb) in &vf.select_bounds {
        let d = vf.canon(dst);
        match sb {
            SelectBound::MinU(a, b) => {
                facts.insert_ule(d, a);
                facts.insert_ule(d, b);
            }
            SelectBound::MaxU(a, b) => {
                facts.insert_ule(a, d);
                facts.insert_ule(b, d);
            }
            SelectBound::MinS(a, b) => {
                facts.insert_sle(d, a);
                facts.insert_sle(d, b);
            }
            SelectBound::MaxS(a, b) => {
                facts.insert_sle(a, d);
                facts.insert_sle(b, d);
            }
        }
    }
    let mut stack = vec![DfsStep::Enter(0)];

    while let Some(step) = stack.pop() {
        let bi = match step {
            DfsStep::Exit(mark) => {
                facts.rollback(mark);
                continue;
            }
            DfsStep::Enter(bi) => bi,
        };
        let mark = facts.checkpoint();
        stack.push(DfsStep::Exit(mark));

        // If non-entry block `bi` has a single reachable predecessor `pred`, inherit its branch condition.
        // Entry (`bi == 0`) has an implicit external function-entry edge, so a back-edge does not dominate it.
        if bi != 0 {
            let mut single_pred: Option<usize> = None;
            let mut multi_pred = false;
            for &p in &cfg.preds[bi] {
                if cfg.reachable[p] {
                    if single_pred.is_none() {
                        single_pred = Some(p);
                    } else {
                        multi_pred = true;
                        break;
                    }
                }
            }
            if !multi_pred {
                if let Some(pred) = single_pred {
                    if let Term::BrIf {
                        cond,
                        then_target,
                        else_target,
                    } = &func.blocks[pred].term
                    {
                        if then_target.block != else_target.block {
                            if then_target.block.0 as usize == bi {
                                facts.record_bool(*cond, true, &vf);
                            } else if else_target.block.0 as usize == bi {
                                facts.record_bool(*cond, false, &vf);
                            }
                        }
                    }
                }
            } else if !func.blocks[bi].params.is_empty() {
                // Infer non-negativity for monotonic loop induction parameters:
                // all entry edges pass a provably non-negative value, and all back-edges
                // pass `param + c` (c > 0) without signed overflow.
                let edges = incoming_args_for_block(func, &cfg, bi);
                if !edges.is_empty() {
                    let params = func.blocks[bi].params.clone();
                    for (pi, &param) in params.iter().enumerate() {
                        let Some(pty) = func.value_type(param) else {
                            continue;
                        };
                        if signed_type_max(pty).is_none() {
                            continue;
                        }
                        let p_canon = vf.canon(param);
                        let mut saw_entry = false;
                        let mut ok = true;
                        for (pred, args) in &edges {
                            let arg = vf.canon(args[pi]);
                            if cfg.dominates(bi, *pred) {
                                // Back-edge: must be `param + c` (c > 0) without signed wrap.
                                if let Some(&(base, c, flags, _)) = vf.add_const.get(&arg) {
                                    if vf.canon(base) == p_canon
                                        && back_edge_step_cannot_wrap(
                                            func, &cfg, bi, *pred, param, pty, c, flags,
                                            &mut facts, &vf,
                                        )
                                    {
                                        continue;
                                    }
                                }
                                ok = false;
                                break;
                            } else {
                                saw_entry = true;
                                if !facts.is_non_neg(arg, &vf) {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok && saw_entry {
                            facts.insert_non_neg(p_canon);
                        }
                    }
                }
            }
        }

        // Filter out provably redundant `TrapIf` checks; record surviving checks as dominating facts.
        let old = func.blocks[bi].take_insts_with_locs();
        let mut kept = Vec::with_capacity(old.len());
        let mut kept_locs = Vec::with_capacity(old.len());
        for (inst, loc) in old {
            match &inst {
                Inst::TrapIf { cond, .. } => {
                    if facts.is_bool_provably_false(*cond, &vf) {
                        // Provably unreachable trap — eliminate!
                        continue;
                    }
                    // Surviving `trap_if cond` proves `!cond` for the remainder of the dominated region!
                    facts.record_bool(*cond, false, &vf);
                }
                Inst::Assume { cond } => {
                    facts.record_bool(*cond, true, &vf);
                }
                _ => {}
            }
            kept.push(inst);
            kept_locs.push(loc);
        }
        func.blocks[bi].set_insts_with_locs(kept, kept_locs);

        for &child in dom_children[bi].iter().rev() {
            stack.push(DfsStep::Enter(child));
        }
    }
}

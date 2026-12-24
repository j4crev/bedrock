use crate::ir::Function;

/// Computes reachability and reverse postorder (RPO) from entry block `0` without computing
/// predecessors or dominators.
pub fn compute_rpo(func: &Function) -> (Vec<bool>, Vec<usize>) {
    let n = func.blocks.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    // Iterative DFS to compute postorder without risking stack overflow on deep CFGs.
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack: Vec<(usize, bool)> = vec![(0, false)];
    let mut succs: Vec<usize> = Vec::with_capacity(4);

    while let Some((b, expanded)) = stack.pop() {
        if expanded {
            postorder.push(b);
            continue;
        }
        if b >= n || visited[b] {
            continue;
        }
        visited[b] = true;
        stack.push((b, true));

        succs.clear();
        func.blocks[b].term.visit_successors(|s| {
            let si = s.0 as usize;
            if si < n && !visited[si] {
                succs.push(si);
            }
        });
        for &s in succs.iter().rev() {
            stack.push((s, false));
        }
    }

    postorder.reverse();
    (visited, postorder)
}

/// Returns `true` iff block `dst` is reachable from block `src` via CFG edges.
pub fn block_reaches(func: &Function, src: usize, dst: usize) -> bool {
    let n = func.blocks.len();
    if src >= n || dst >= n {
        return false;
    }
    if src == dst {
        return true;
    }
    let mut visited = vec![false; n];
    let mut stack = vec![src];
    visited[src] = true;
    while let Some(bi) = stack.pop() {
        let mut found = false;
        func.blocks[bi].term.visit_successors(|succ| {
            let s = succ.0 as usize;
            if s == dst {
                found = true;
            } else if s < n && !visited[s] {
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

/// Precomputed CFG reachability, RPO traversal, predecessors, and immediate dominators.
#[derive(Clone, Debug)]
pub struct CfgInfo {
    pub reachable: Vec<bool>,
    pub rpo: Vec<usize>,
    pub rpo_index: Vec<Option<usize>>,
    pub preds: Vec<Vec<usize>>,
    pub idom: Vec<Option<usize>>,
}

impl CfgInfo {
    /// Computes reachability, RPO order, predecessor lists, and Cooper–Harvey–Kennedy
    /// immediate dominators in near-linear time.
    pub fn compute(func: &Function) -> Self {
        let n = func.blocks.len();
        let mut preds = vec![Vec::new(); n];
        for (bi, block) in func.blocks.iter().enumerate() {
            block.term.visit_successors(|succ| {
                let si = succ.0 as usize;
                if si < n {
                    preds[si].push(bi);
                }
            });
        }

        if n == 0 {
            return Self {
                reachable: Vec::new(),
                rpo: Vec::new(),
                rpo_index: Vec::new(),
                preds,
                idom: Vec::new(),
            };
        }

        let (visited, rpo) = compute_rpo(func);
        let mut rpo_index = vec![None; n];
        for (idx, &b) in rpo.iter().enumerate() {
            rpo_index[b] = Some(idx);
        }

        // Cooper–Harvey–Kennedy iterative immediate dominators.
        let mut idom = vec![None; n];
        idom[0] = Some(0);

        let intersect = |mut a: usize, mut b: usize, idom: &[Option<usize>]| -> usize {
            while a != b {
                while rpo_index[a].unwrap() > rpo_index[b].unwrap() {
                    a = idom[a].unwrap();
                }
                while rpo_index[b].unwrap() > rpo_index[a].unwrap() {
                    b = idom[b].unwrap();
                }
            }
            a
        };

        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new_idom: Option<usize> = None;
                for &p in &preds[b] {
                    if idom[p].is_some() {
                        new_idom = Some(match new_idom {
                            None => p,
                            Some(cur) => intersect(p, cur, &idom),
                        });
                    }
                }
                if let Some(d) = new_idom {
                    if idom[b] != Some(d) {
                        idom[b] = Some(d);
                        changed = true;
                    }
                }
            }
        }

        Self {
            reachable: visited,
            rpo,
            rpo_index,
            preds,
            idom,
        }
    }

    /// Returns `true` iff reachable block `a` dominates reachable block `b`.
    pub fn dominates(&self, a: usize, b: usize) -> bool {
        if a >= self.reachable.len()
            || b >= self.reachable.len()
            || !self.reachable[a]
            || !self.reachable[b]
        {
            return false;
        }
        let mut cur = b;
        loop {
            if cur == a {
                return true;
            }
            let Some(d) = self.idom[cur] else {
                return false;
            };
            if d == cur {
                return false;
            }
            cur = d;
        }
    }
}

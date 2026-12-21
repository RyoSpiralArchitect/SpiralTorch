//! Query a pool of unlabeled training pairs without asking either decoder expert for an answer.
use super::*;
use std::fmt::Write;

#[derive(Clone, Debug, Serialize)]
pub struct CausalLmInstructionCandidate {
    pub pair_id: String,
    /// Successful insertion index in this scan, not its rank.
    pub candidate_index: usize,
    pub eligible: bool,
    /// Counts at a shared tick, in (closed,closed), (closed,open), (open,closed), (open,open) order.
    pub decision_counts: [u32; 4],
    pub split_ticks: u32,
    pub separated_tick_pairs: u64,
}

#[derive(Debug, Serialize)]
pub struct CausalLmInstructionCandidateRanking {
    pub schema: &'static str,
    pub training_checkpoint_id: String,
    pub objective: InstructionObjective,
    pub training_pairs: usize,
    pub nearest_ticks: i16,
    pub decision_interval: [i16; 2],
    pub best_index: Option<usize>,
    pub candidates: Vec<CausalLmInstructionCandidate>,
}

/// A detached snapshot of one training decision cell. No targets, branch costs or KV histories
/// are collected from candidates. Recreate it after adding labels to the fit.
pub struct NativeCausalLmInstructionCandidateScan {
    pub(crate) head: Head,
    pub(crate) parent: Gate,
    pub(crate) policy: Policy,
    pub(crate) field_tie: Option<FieldTieScope>,
    pub(crate) axis: Arc<InstructionAxis>,
    training_keys: BTreeSet<[u8; 32]>,
    checkpoint: String,
    objective: InstructionObjective,
    nearest: i16,
    interval: [i16; 2],
    pool: BTreeMap<[u8; 32], CausalLmInstructionCandidate>,
}

impl NativeCausalLmInstructionPairFit {
    pub fn candidate_scan(
        &self,
        objective: InstructionObjective,
    ) -> CausalLmResult<NativeCausalLmInstructionCandidateScan> {
        let n = self.cases.len();
        let (nearest, interval) = if n == 0 {
            (0, [-self.limit, self.limit])
        } else {
            let fit = optimum(
                self.cases.values().flat_map(|p| &p.rows),
                n,
                self.limit,
                objective,
            );
            (
                fit.winner,
                super::super::margin::select(&fit.trial, fit.winner, self.limit, 0)
                    .1
                    .decision_interval,
            )
        };
        Ok(NativeCausalLmInstructionCandidateScan {
            head: self.head.clone(),
            parent: self.parent.clone(),
            axis: self.axis.clone(),
            policy: self.policy,
            field_tie: self.field_tie.clone(),
            nearest,
            interval,
            objective,
            training_keys: self.cases.keys().copied().collect(),
            checkpoint: self.checkpoint_with_id()?.1,
            pool: BTreeMap::new(),
        })
    }
}

// One command crosses a strict linear threshold at most once on an integer interval.
// Partition at the actual f64 serving comparison, never by rounding an analytic root.
fn partition(interval: [i16; 2], rows: [[f64; 3]; 2]) -> [u32; 4] {
    let [lo, hi] = interval.map(i32::from);
    let opens = |i: usize, t: i32| {
        let [s, a, cut] = rows[i];
        moved(s, a, t as i16) > cut
    };
    let mut breaks = [lo, hi + 1, hi + 1, hi + 1];
    for i in 0..2 {
        let init = opens(i, lo);
        if init != opens(i, hi) {
            let (mut l, mut h) = (lo + 1, hi);
            while l < h {
                let m = l + (h - l) / 2;
                if opens(i, m) == init {
                    l = m + 1;
                } else {
                    h = m;
                }
            }
            breaks[i + 1] = l;
        }
    }
    breaks.sort_unstable();
    let mut counts = [0; 4];
    for edge in breaks.windows(2).filter(|x| x[0] < x[1]) {
        let mask = 2 * usize::from(opens(0, edge[0])) + usize::from(opens(1, edge[0]));
        counts[mask] += (edge[1] - edge[0]) as u32;
    }
    counts
}

impl NativeCausalLmInstructionCandidateScan {
    pub const MAX_CANDIDATES: usize = 128;
    pub const MAX_QUERY_TOKENS: usize = 4096;

    /// Admit before a binding copies token IDs. Future label collection has its own budgets.
    pub fn input_count(&self, pre: &Prefix, tail: usize) -> CausalLmResult<()> {
        if self.pool.len() >= Self::MAX_CANDIDATES || tail >= Self::MAX_QUERY_TOKENS {
            return Err("instruction candidate pool or suffix exceeds its bound".into());
        }
        self.head
            .span_query_input_count(pre, tail + 1, self.policy, 1)?;
        Ok(())
    }

    pub(crate) fn check_digest(&self, digest: &[u8; 32]) -> CausalLmResult<()> {
        if self.training_keys.contains(digest) || self.pool.contains_key(digest) {
            return Err("training or pool already contains this physical instruction pair".into());
        }
        Ok(())
    }

    pub(crate) fn record_candidate(
        &mut self,
        digest: [u8; 32],
        eligible: bool,
        rows: [[f64; 3]; 2],
    ) -> CausalLmResult<usize> {
        if !rows.iter().flatten().all(|v| v.is_finite()) {
            return Err("nonfinite instruction candidate geometry".into());
        }
        let counts = partition(self.interval, rows);
        let mut pair_id = String::with_capacity(71);
        pair_id.push_str("sha256:");
        for b in digest {
            write!(&mut pair_id, "{b:02x}").expect("write to string");
        }
        let i = self.pool.len();
        let split_ticks = counts.iter().sum::<u32>() - counts.iter().max().unwrap();
        let separated_tick_pairs = counts
            .iter()
            .enumerate()
            .map(|(i, &v)| u64::from(v) * u64::from(counts[..i].iter().sum::<u32>()))
            .sum();
        self.pool.insert(
            digest,
            CausalLmInstructionCandidate {
                pair_id,
                candidate_index: i,
                eligible,
                decision_counts: counts,
                split_ticks,
                separated_tick_pairs,
            },
        );
        Ok(i)
    }

    /// Descending guaranteed split size and separated unordered tick pairs, then ascending physical
    /// digest. These are counts of coefficients, not posterior probabilities or predicted NLL.
    pub fn ranking(&self) -> CausalLmInstructionCandidateRanking {
        let mut cs: Vec<_> = self.pool.values().cloned().collect();
        cs.sort_by(|a, b| {
            b.split_ticks
                .cmp(&a.split_ticks)
                .then_with(|| b.separated_tick_pairs.cmp(&a.separated_tick_pairs))
                .then_with(|| a.pair_id.cmp(&b.pair_id))
        });
        CausalLmInstructionCandidateRanking {
            schema: "spiraltorch.instruction_candidate_scan.v2",
            training_checkpoint_id: self.checkpoint.clone(),
            objective: self.objective,
            training_pairs: self.training_keys.len(),
            nearest_ticks: self.nearest,
            decision_interval: self.interval,
            best_index: cs
                .first()
                .filter(|x| x.split_ticks != 0)
                .map(|x| x.candidate_index),
            candidates: cs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn joint_strict_partitions_match_every_shared_integer_coefficient() {
        let rows = [
            [0., 1., 0.],
            [0., -1., 0.],
            [-0.5, 0.5, 0.25],
            [0.001, -0.05, 0.],
            [0., 0., 0.],
            [1e-14, 0., 0.],
            [-16., 1., 0.],
            [16., -1., 0.],
        ];
        for bounds in [[0, 0], [-1, 1], [7, 17], [-31, -8], [-16384, 16384]] {
            for a in rows {
                for b in rows {
                    let mut expected = [0; 4];
                    for t in bounds[0]..=bounds[1] {
                        let pass =
                            |r: [f64; 3]| usize::from(r[0] + (f64::from(t) / 1024.) * r[1] > r[2]);
                        expected[2 * pass(a) + pass(b)] += 1;
                    }
                    assert_eq!(partition(bounds, [a, b]), expected);
                }
            }
        }
    }
}

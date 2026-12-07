//! Query a pool of unlabeled training pairs without asking either decoder expert for an answer.
use super::*;
use std::fmt::Write;

#[path = "span_instruction_acquisition_domain.rs"]
mod domain;
use domain::{DecisionDomain, JointBands};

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
    /// Contiguous decision cell of nearest_ticks, not the hull of all optimal coefficients.
    pub decision_interval: [i16; 2],
    /// Only present for optimal_candidate_scan: disjoint, maximal inclusive optimal ranges.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optimal_intervals: Option<Vec<[i16; 2]>>,
    pub best_index: Option<usize>,
    pub candidates: Vec<CausalLmInstructionCandidate>,
}

/// A detached snapshot of one training decision cell. No targets, branch costs or KV histories
/// are collected from candidates. Refresh it from an append-only fit after labeling.
pub struct NativeCausalLmInstructionCandidateScan {
    pub(crate) head: Head,
    pub(crate) parent: Gate,
    pub(crate) policy: Policy,
    pub(crate) field_tie: Option<FieldTieScope>,
    pub(crate) axis: Arc<InstructionAxis>,
    training_keys: BTreeSet<[u8; 32]>,
    checkpoint: String,
    objective: InstructionObjective,
    domain: DecisionDomain,
    limit: i16,
    next_index: usize,
    pool: BTreeMap<[u8; 32], (JointBands, CausalLmInstructionCandidate)>,
}

impl NativeCausalLmInstructionPairFit {
    pub fn candidate_scan(
        &self,
        objective: InstructionObjective,
    ) -> CausalLmResult<NativeCausalLmInstructionCandidateScan> {
        self.make_scan(objective, false)
    }

    /// Rank disagreements anywhere at the exact minimum training cost, even if training
    /// decisions differ. Does not change the tie break of the deployed fit.
    pub fn optimal_candidate_scan(
        &self,
        objective: InstructionObjective,
    ) -> CausalLmResult<NativeCausalLmInstructionCandidateScan> {
        self.make_scan(objective, true)
    }

    fn make_scan(
        &self,
        objective: InstructionObjective,
        all: bool,
    ) -> CausalLmResult<NativeCausalLmInstructionCandidateScan> {
        Ok(NativeCausalLmInstructionCandidateScan {
            head: self.head.clone(),
            parent: self.parent.clone(),
            axis: self.axis.clone(),
            policy: self.policy,
            field_tie: self.field_tie.clone(),
            domain: DecisionDomain::from_fit(self, objective, all),
            limit: self.limit,
            next_index: 0,
            objective,
            training_keys: self.cases.keys().copied().collect(),
            checkpoint: self.checkpoint_with_id()?.1,
            pool: BTreeMap::new(),
        })
    }
}

impl NativeCausalLmInstructionCandidateScan {
    pub const MAX_CANDIDATES: usize = 128;
    pub const MAX_QUERY_TOKENS: usize = 4096;

    /// Admit before a binding copies token IDs. Future label collection has its own budgets.
    pub fn input_count(&self, pre: &Prefix, tail: usize) -> CausalLmResult<()> {
        if self.next_index >= Self::MAX_CANDIDATES || tail >= Self::MAX_QUERY_TOKENS {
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
        let bands = JointBands::new([-self.limit, self.limit], rows);
        let mut pair_id = String::with_capacity(71);
        pair_id.push_str("sha256:");
        for b in digest {
            write!(&mut pair_id, "{b:02x}").expect("write to string");
        }
        let i = self.next_index;
        let mut report = CausalLmInstructionCandidate {
            pair_id,
            candidate_index: i,
            eligible,
            decision_counts: [0; 4],
            split_ticks: 0,
            separated_tick_pairs: 0,
        };
        report.set_counts(bands.counts(&self.domain.ranges));
        self.pool.insert(digest, (bands, report));
        self.next_index += 1;
        Ok(i)
    }

    /// Retire newly labeled pool entries and re-rank cached boundaries. Original indices
    /// remain valid for the lifetime of the scan. A different or rewritten fit is rejected
    /// before any pool entry changes. Returns the number of retired candidates.
    pub fn refresh(&mut self, fit: &NativeCausalLmInstructionPairFit) -> CausalLmResult<usize> {
        let n = self.training_keys.len();
        if fit.checkpoint_prefix(n)?.1 != self.checkpoint {
            return Err("instruction scan needs the same append-only training history".into());
        }
        if fit.cases.len() == n {
            return Ok(0);
        }
        let pin = fit.checkpoint_with_id()?.1;
        let next = DecisionDomain::from_fit(fit, self.objective, self.domain.all);
        let previous = self.pool.len();
        self.pool.retain(|key, (bands, report)| {
            if fit.cases.contains_key(key) {
                return false;
            }
            report.set_counts(bands.counts(&next.ranges));
            true
        });
        self.training_keys = fit.cases.keys().copied().collect();
        self.checkpoint = pin;
        self.domain = next;
        Ok(previous - self.pool.len())
    }

    /// Descending guaranteed split size and separated unordered tick pairs, then ascending physical
    /// digest. These are counts of coefficients, not posterior probabilities or predicted NLL.
    pub fn ranking(&self) -> CausalLmInstructionCandidateRanking {
        let mut cs: Vec<_> = self.pool.values().map(|(_, r)| r.clone()).collect();
        cs.sort_by(|a, b| {
            b.split_ticks
                .cmp(&a.split_ticks)
                .then_with(|| b.separated_tick_pairs.cmp(&a.separated_tick_pairs))
                .then_with(|| a.pair_id.cmp(&b.pair_id))
        });
        CausalLmInstructionCandidateRanking {
            schema: if self.domain.all {
                "spiraltorch.instruction_optimal_candidate_scan.v2"
            } else {
                "spiraltorch.instruction_candidate_scan.v2"
            },
            training_checkpoint_id: self.checkpoint.clone(),
            objective: self.objective,
            training_pairs: self.training_keys.len(),
            nearest_ticks: self.domain.nearest,
            decision_interval: self.domain.cell,
            optimal_intervals: self.domain.all.then(|| self.domain.ranges.clone()),
            best_index: cs
                .first()
                .filter(|x| x.split_ticks != 0)
                .map(|x| x.candidate_index),
            candidates: cs,
        }
    }
}

impl CausalLmInstructionCandidate {
    fn set_counts(&mut self, counts: [u32; 4]) {
        self.decision_counts = counts;
        self.split_ticks = counts.iter().sum::<u32>() - counts.iter().max().unwrap();
        self.separated_tick_pairs = counts
            .iter()
            .enumerate()
            .map(|(i, &n)| u64::from(n) * u64::from(counts[..i].iter().sum::<u32>()))
            .sum();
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
                    assert_eq!(JointBands::new(bounds, [a, b]).counts(&[bounds]), expected);
                }
            }
        }
    }
}

//! Can any legal right-row permutation change the worst-margin selection?
//! Measures supervised, forward-only training rows at one immutable parent.
use super::pair_margin::{worst_left_halves, MarginPlan};
use super::*;
use std::collections::BTreeMap;

#[derive(Debug, Serialize)]
pub struct CausalLmSuffixPairingControl {
    /// Maps each physical left index to a physical right index.
    pub right_order: Vec<usize>,
    /// Indexed by original physical pair, not by re-paired position. Units are halves.
    pub physical_half_weights: Vec<[u8; 2]>,
    /// Hamming distance from aligned weights over individual physical rows.
    pub changed_rows: usize,
}

#[derive(Debug, Serialize)]
pub struct CausalLmSuffixPairingPreflight {
    pub schema: &'static str,
    pub parent_id: String,
    pub preparation_ids: Vec<[String; 2]>,
    pub value_ids: Vec<[usize; 2]>,
    pub row_targets: Vec<[usize; 2]>,
    pub physical_gold_margins: Vec<[f64; 2]>,
    /// Each block admits every bijection within itself, and none outside it.
    pub legal_blocks: Vec<Vec<usize>>,
    pub aligned_half_weights: Vec<[u8; 2]>,
    pub tested: CausalLmSuffixPairingControl,
    /// Maximum possible changed_rows; among maximizers, moves the fewest partners.
    pub maximum: CausalLmSuffixPairingControl,
}

fn physical_weights(m: &[[f64; 2]], order: &[usize]) -> Vec<[u8; 2]> {
    let mut weights = vec![[0; 2]; m.len()];
    for (i, &j) in order.iter().enumerate() {
        let l = worst_left_halves(m[i][0], m[j][1]);
        weights[i][0] = l;
        weights[j][1] = 2 - l;
    }
    weights
}

fn control(m: &[[f64; 2]], order: Vec<usize>, aligned: &[[u8; 2]]) -> CausalLmSuffixPairingControl {
    let physical_half_weights = physical_weights(m, &order);
    let changed_rows = physical_half_weights
        .iter()
        .flatten()
        .zip(aligned.iter().flatten())
        .filter(|(a, b)| a != b)
        .count();
    CausalLmSuffixPairingControl {
        right_order: order,
        physical_half_weights,
        changed_rows,
    }
}

// Dense shortest-augmenting-path assignment. Sentinel column 0 starts each path;
// the caller caps the whole bank at 64 pairs. O(k^3) time and O(k) extra space.
fn min_assignment(n: usize, cost: impl Fn(usize, usize) -> i32) -> Vec<usize> {
    let mut u = vec![0; n + 1];
    let mut v = vec![0; n + 1];
    let mut owner = vec![0; n + 1];
    let mut prev = vec![0; n + 1];
    for i in 1..=n {
        owner[0] = i;
        let mut j = 0;
        let mut used = vec![false; n + 1];
        let mut slack = vec![i32::MAX; n + 1];
        loop {
            used[j] = true;
            let row = owner[j];
            let (mut delta, mut next) = (i32::MAX, 0);
            for k in 1..=n {
                if used[k] {
                    continue;
                }
                let t = cost(row - 1, k - 1) - u[row] - v[k];
                if t < slack[k] {
                    slack[k] = t;
                    prev[k] = j;
                }
                if slack[k] < delta {
                    delta = slack[k];
                    next = k;
                }
            }
            for k in 0..=n {
                if used[k] {
                    u[owner[k]] += delta;
                    v[k] -= delta;
                } else {
                    slack[k] -= delta;
                }
            }
            j = next;
            if owner[j] == 0 {
                break;
            }
        }
        while j != 0 {
            let k = prev[j];
            owner[j] = owner[k];
            j = k;
        }
    }
    let mut order = vec![0; n];
    for j in 1..=n {
        order[owner[j] - 1] = j - 1;
    }
    order
}

fn maximum_control(
    m: &[[f64; 2]],
    blocks: &[Vec<usize>],
    aligned: &[[u8; 2]],
) -> CausalLmSuffixPairingControl {
    let mut order: Vec<_> = (0..m.len()).collect();
    for block in blocks {
        let n = block.len();
        if n < 2 {
            continue;
        }
        let partners = min_assignment(n, |l, r| {
            let (i, j) = (block[l], block[r]);
            let w = worst_left_halves(m[i][0], m[j][1]);
            // Each chosen edge owns both comparisons, including the physical right's
            // ALIGNED weight at j, not the right originally paired with i.
            let unchanged = i32::from(aligned[i][0] == w) + i32::from(aligned[j][1] == 2 - w);
            unchanged * (n as i32 + 1) + i32::from(i != j)
        });
        for (&i, j) in block.iter().zip(partners) {
            order[i] = block[j];
        }
    }
    control(m, order, aligned)
}

#[cfg(test)]
#[path = "bound_suffix_pair_preflight_tests.rs"]
mod tests;

impl NativeCausalLmBoundRoleArtifact {
    /// Compare the supplied control (aligned by default) with the most discriminating
    /// legal pairing at this parent. No VJP, candidate, held rows, or weight updates.
    /// A nonzero maximum is necessary, not sufficient, for a pair-specific gradient.
    pub fn suffix_pairing_preflight(
        &self,
        pairs: &[&NativeCausalLmSuffixKeySwapPair],
        right_order: Option<&[usize]>,
    ) -> CausalLmResult<CausalLmSuffixPairingPreflight> {
        let (cases, spec) = self.key_swap_bank(pairs, 1., right_order)?;
        let plan = MarginPlan::new(&cases, &spec, CausalLmSuffixPairReduction::Worst)?;
        let slot = self
            .payload
            .suffix_readout
            .ok_or("missing suffix readout")?;
        for c in &cases {
            let (view, _, _) = c.point(1)?;
            self.validate_origin(view)?;
            slot.check_address_wire(view)?;
        }
        let mut groups = BTreeMap::new();
        let mut margins = Vec::with_capacity(pairs.len());
        for (i, rows) in cases.chunks_exact(2).enumerate() {
            let [a, b] = spec.values[i];
            let t = plan.targets[i];
            groups
                .entry((a.min(b), a.max(b), t[0]))
                .or_insert_with(Vec::new)
                .push(i);
            let mut m = [0.; 2];
            for h in 0..2 {
                let logits = rows[h].decision_logit_tensor(self, 1, None)?;
                let z = logits.data();
                let foil = if t[h] == a { b } else { a };
                m[h] = f64::from(z[t[h]]) - f64::from(z[foil]);
            }
            margins.push(m);
        }
        let legal_blocks: Vec<_> = groups.into_values().collect();
        let aligned = physical_weights(&margins, &(0..pairs.len()).collect::<Vec<_>>());
        let tested = control(&margins, spec.order, &aligned);
        let maximum = maximum_control(&margins, &legal_blocks, &aligned);
        Ok(CausalLmSuffixPairingPreflight {
            schema: "spiraltorch.suffix_pairing_preflight.v1",
            parent_id: self.id.clone(),
            preparation_ids: pairs
                .iter()
                .map(|p| p.preparation_ids().map(str::to_owned))
                .collect(),
            value_ids: spec.values,
            row_targets: plan.targets,
            physical_gold_margins: margins,
            legal_blocks,
            aligned_half_weights: aligned,
            tested,
            maximum,
        })
    }
}

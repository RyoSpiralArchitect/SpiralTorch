// SPDX-License-Identifier: AGPL-3.0-or-later
//! Keep the reference probability of each disjoint vocabulary pair while
//! letting the candidate choose its conditional odds. No decoder labels here.
use super::*;
use st_tensor::Layout;

pub(super) struct Reference<'a> {
    cols: usize,
    logits: &'a [f32],
    pairs: &'a [usize],
}

impl QueryGeometryBlend {
    /// Validate the number of reference logits before bindings copy them.
    pub fn pair_mass_logit_count(&self, rows: usize) -> CausalLmResult<usize> {
        if rows == 0 {
            return Err("expected at least one logit row".into());
        }
        self.experts[0].model.logit_count(rows)
    }

    /// Compose one next-token read, including cached reads. Supply raw logits
    /// in the same vocabulary and flat, nonoverlapping IDs `[a,b,c,d,...]`.
    /// Unpaired logits are copied from the reference, not the candidate.
    pub fn pair_mass_logits(
        &self,
        reference: &[f32],
        candidate: &[f32],
        pairs: &[usize],
    ) -> CausalLmResult<Vec<f32>> {
        let cols = self.pair_mass_logit_count(1)?;
        if reference.len() != cols || candidate.len() != cols {
            return Err("expected one row per logit input".into());
        }
        Reference::new(cols, reference, pairs)?.compose(candidate)
    }

    /// Compose two ordered readouts on `[rows, vocabulary]` logits. The second
    /// map preserves the intermediate masses, not the original reference.
    /// The maps may overlap each other but each must be internally disjoint.
    pub fn compose_pair_mass_logits(
        &self,
        rows: usize,
        reference: &[f32],
        first: &[f32],
        first_pairs: &[usize],
        second: &[f32],
        second_pairs: &[usize],
    ) -> CausalLmResult<Vec<f32>> {
        let cols = self.pair_mass_logit_count(1)?;
        if reference.len() != self.pair_mass_logit_count(rows)? {
            return Err("expected one reference logit row per prompt".into());
        }
        let initial = Reference::new(cols, reference, first_pairs)?;
        validate_pairs(cols, second_pairs)?;
        let mut out = initial.compose(first)?;
        apply_pairs(&mut out, cols, second, second_pairs)?;
        Ok(out)
    }

    /// Paired final-answer loss with a detached reference `[batch, vocabulary]`.
    /// The reference must be from the same prompts, excluding the answers.
    /// Vocabulary pairs are independent of the adjacent training row pairs.
    pub fn paired_mass_loss_gradients(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        pair_mix: f64,
        reference: &[f32],
        pairs: &[usize],
    ) -> CausalLmResult<QueryGeometryBlendLoss> {
        self.paired_loss_input_count(shape, pair_mix)?;
        if self.pair_mass_logit_count(shape[0])? != reference.len() {
            return Err("expected one reference logit row per window".into());
        }
        let mass = Reference::new(self.pair_mass_logit_count(1)?, reference, pairs)?;
        let p = self.experts[0].prepare_pairs(ids, shape, pair_mix)?;
        self.backward(p, BlendTarget::PairMass(pair_mix, mass))
    }
}

impl<'a> Reference<'a> {
    fn new(cols: usize, logits: &'a [f32], pairs: &'a [usize]) -> CausalLmResult<Self> {
        if cols == 0
            || logits.is_empty()
            || !logits.len().is_multiple_of(cols)
            || !logits.iter().all(|x| x.is_finite())
        {
            return Err("invalid pair-mass reference".into());
        }
        validate_pairs(cols, pairs)?;
        Ok(Self {
            cols,
            logits,
            pairs,
        })
    }

    fn compose(&self, candidate: &[f32]) -> CausalLmResult<Vec<f32>> {
        let mut out = self.logits.to_vec();
        apply_pairs(&mut out, self.cols, candidate, self.pairs)?;
        Ok(out)
    }
}

pub(super) fn validate_pairs(cols: usize, pairs: &[usize]) -> CausalLmResult<()> {
    if pairs.is_empty() || !pairs.len().is_multiple_of(2) || pairs.len() > cols {
        return Err("expected nonempty vocabulary pairs".into());
    }
    let mut used = vec![false; cols];
    for &i in pairs {
        if i >= cols || std::mem::replace(&mut used[i], true) {
            return Err("pair IDs must be disjoint and in range".into());
        }
    }
    Ok(())
}

/// Carry the reference log mass over to a new pair of conditional logits.
pub(super) fn project_pair(old: [f32; 2], [x, y]: [f64; 2]) -> CausalLmResult<[f32; 2]> {
    let [a, b] = old.map(f64::from);
    // Keep the small log-sum-exp correction separate from the large offsets.
    let correction = (-(a - b).abs()).exp().ln_1p() - (-(x - y).abs()).exp().ln_1p();
    let mut out = [0.; 2];
    for (slot, v) in out.iter_mut().zip([x, y]) {
        let mut total = sum::Sum::default();
        for term in [a.max(b), -x.max(y), v, correction] {
            total.add(term);
        }
        *slot = total.value() as f32;
        if !slot.is_finite() {
            return Err("pair-mass logit overflow".into());
        }
    }
    // Measure against the original mass, not a renormalized output pair.
    // Subtract the peak before the small log-sum-exp tail.
    let tail = (-(a - b).abs()).exp().ln_1p();
    let target_tail = (-(x - y).abs()).exp().ln_1p();
    let error = out
        .iter()
        .zip([x, y])
        .map(|(&actual, wanted)| {
            let p = ((f64::from(actual) - a.max(b)) - tail).exp();
            let q = ((wanted - x.max(y)) - target_tail).exp();
            (p - q).abs()
        })
        .sum::<f64>();
    if !error.is_finite() || error > 1e-5 {
        return Err("pair logits cannot preserve the requested mass in f32".into());
    }
    Ok(out)
}

fn apply_pairs(
    out: &mut [f32],
    cols: usize,
    candidate: &[f32],
    pairs: &[usize],
) -> CausalLmResult<()> {
    if candidate.len() != out.len() || !candidate.iter().all(|x| x.is_finite()) {
        return Err("invalid pair-mass candidate".into());
    }
    for (row, z) in out.chunks_exact_mut(cols).zip(candidate.chunks_exact(cols)) {
        for &[i, j] in pairs.as_chunks::<2>().0 {
            [row[i], row[j]] = project_pair([row[i], row[j]], [i, j].map(|k| f64::from(z[k])))?;
        }
    }
    Ok(())
}

impl Reference<'_> {
    pub(super) fn loss_seed(
        &self,
        candidate: &Tensor,
        labels: &[i64],
        mix: f64,
    ) -> CausalLmResult<(f32, Tensor)> {
        let (rows, cols) = candidate.shape();
        if cols != self.cols {
            return Err("wrong pair-mass vocabulary".into());
        }
        let candidate = candidate.to_layout(Layout::RowMajor)?;
        let composed = Tensor::from_vec(rows, cols, self.compose(candidate.data())?)?;
        let (loss, seed) = paired::loss_seed(&composed, labels, mix)?;
        let mut delta = Tensor::zeros(rows, cols)?;
        for ((z, g), d) in candidate
            .data()
            .chunks_exact(cols)
            .zip(seed.data().chunks_exact(cols))
            .zip(delta.data_mut().chunks_exact_mut(cols))
        {
            for &[i, j] in self.pairs.as_chunks::<2>().0 {
                // VJP of log-softmax. Compute the small probability directly,
                // not as 1 minus a rounded probability close to one.
                let gap = f64::from(z[i]) - f64::from(z[j]);
                let small = (-gap.abs()).exp();
                let (a, b) = if gap >= 0. { (1., small) } else { (small, 1.) };
                let v = ((b * f64::from(g[i]) - a * f64::from(g[j])) / (1. + small)) as f32;
                d[i] = v;
                d[j] = -v;
            }
        }
        Ok((loss, delta))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mass_keeps_external_ids_and_survives_common_offsets() -> CausalLmResult<()> {
        let parent = [3., -2., -4., 1., 2.];
        let read = Reference::new(5, &parent, &[0, 2, 1, 4])?;
        let out = read.compose(&[f32::MAX, 0., f32::MAX, 33., 4.])?;
        assert_eq!(out[3], 1.);
        assert_eq!(out[0], out[2]);
        for [a, b] in [[0, 2], [1, 4]] {
            assert!((out[a].exp() + out[b].exp() - parent[a].exp() - parent[b].exp()).abs() < 3e-6);
        }
        assert!((out[4] - out[1] - 4.).abs() < 1e-6);
        assert_eq!(read.compose(&parent)?, parent);
        assert!(read.compose(&[0.; 4]).is_err());
        assert!(read.compose(&[f32::NAN; 5]).is_err());
        assert!(read.compose(&[f32::MAX, 0., -f32::MAX, 0., 0.]).is_err());
        for invalid in [&[][..], &[1], &[0, 0], &[1, 5], &[1, 2, 2, 3]] {
            assert!(Reference::new(5, &parent, invalid).is_err());
        }
        Ok(())
    }

    #[test]
    fn projected_seed_is_pairwise_and_matches_differences() -> CausalLmResult<()> {
        let read = Reference::new(5, &[0.; 10], &[0, 1, 2, 3])?;
        let z = [0.2, 1., 2., -2., 3., -1., 1., 0.5, 0.3, 4.];
        for mix in [0., 0.5, 1.] {
            let apply = |data: [f32; 10]| {
                read.loss_seed(&Tensor::from_vec(2, 5, data.to_vec())?, &[0, 2], mix)
            };
            let (_, seed) = apply(z)?;
            for row in seed.data().chunks_exact(5) {
                assert_eq!([row[0] + row[1], row[2] + row[3], row[4]], [0.; 3]);
            }
            for i in 0..10 {
                let mut hi = z;
                let mut lo = z;
                hi[i] += 0.01;
                lo[i] -= 0.01;
                let numerical = (apply(hi)?.0 - apply(lo)?.0) / 0.02;
                assert!((numerical - seed.data()[i]).abs() < 5e-5);
            }
        }
        Ok(())
    }
}

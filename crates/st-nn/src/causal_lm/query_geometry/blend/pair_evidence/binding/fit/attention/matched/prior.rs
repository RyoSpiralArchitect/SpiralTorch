// SPDX-License-Identifier: AGPL-3.0-or-later
//! Remove a shared item preference without scaling the cue-dependent contrast.
use super::calibration::{improves, losses};
use super::*;

const LIMIT: f32 = 8.;

impl QueryGeometryBlend {
    /// Estimate one offset per item on trusted matched calibration rows.
    /// Reference (before the head) and candidate (after the head) must be
    /// aligned `[rows, vocab]` reads; adjacent prompts must differ only at the
    /// cue. Detached logits cannot establish prompt identity or provenance.
    /// Returns zero offsets if the candidate did not improve both objectives
    /// or if the rounded correction did not further improve token CE.
    pub fn fit_matched_binding_prior(
        &self,
        rows: usize,
        reference: &[f32],
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
    ) -> CausalLmResult<Vec<f32>> {
        let cols = self.prior_columns(rows, logits, pairs)?;
        if !rows.is_multiple_of(2) || targets.len() != rows {
            return Err("expected matched calibration rows with one label per row".into());
        }
        if reference.len() != logits.len() || !reference.iter().all(|v| v.is_finite()) {
            return Err("expected matching finite reference logits".into());
        }
        fit(cols, reference, logits, targets, pairs.as_chunks::<2>().0)
    }

    /// Apply frozen offsets to one or more post-head reads, using exactly the
    /// fit-time pair order. No companion prompt or labels are needed.
    pub fn binding_prior_logits(
        &self,
        rows: usize,
        logits: &[f32],
        pairs: &[usize],
        offsets: &[f32],
    ) -> CausalLmResult<Vec<f32>> {
        let cols = self.prior_columns(rows, logits, pairs)?;
        apply(cols, logits, pairs.as_chunks::<2>().0, offsets)
    }

    fn prior_columns(&self, rows: usize, logits: &[f32], pairs: &[usize]) -> CausalLmResult<usize> {
        self.pair_contrast_count(rows, pairs)?;
        if logits.len() != self.pair_mass_logit_count(rows)?
            || !logits.iter().all(|v| v.is_finite())
        {
            return Err("expected finite binding logits".into());
        }
        self.pair_mass_logit_count(1)
    }
}

fn apply(
    cols: usize,
    logits: &[f32],
    pairs: &[[usize; 2]],
    offsets: &[f32],
) -> CausalLmResult<Vec<f32>> {
    let mut out = logits.to_vec();
    apply_in_place(cols, &mut out, pairs, offsets)?;
    Ok(out)
}

fn apply_in_place(
    cols: usize,
    out: &mut [f32],
    pairs: &[[usize; 2]],
    offsets: &[f32],
) -> CausalLmResult<()> {
    if offsets.len() != pairs.len() || !offsets.iter().all(|v| (0.0..=LIMIT).contains(v)) {
        return Err("expected one prior offset in [0,8] per item".into());
    }
    if offsets.iter().any(|&v| v != offsets[0]) {
        for row in out.chunks_exact_mut(cols) {
            shift_pairs(pairs, row, offsets, 1.)?;
        }
    }
    Ok(())
}

impl QueryBindingReadout {
    pub(in crate::causal_lm::query_geometry::blend) fn correct(
        &self,
        mut read: QueryGeometryRead,
    ) -> CausalLmResult<QueryGeometryRead> {
        let cols = read.logits.shape().1;
        apply_in_place(
            cols,
            read.logits.data_mut(),
            self.pairs().as_chunks::<2>().0,
            self.offsets(),
        )?;
        Ok(read)
    }
}

pub(super) fn direction(cols: usize, reference: &[f32], pairs: &[[usize; 2]]) -> Vec<f64> {
    // Row constants cancel. Log masses, not logs of rounded probabilities,
    // keep the direction defined even for an underflowed item.
    let mut totals = vec![sum::Sum::default(); pairs.len()];
    let mut scratch = vec![0.; pairs.len()];
    for row in reference.chunks_exact(cols) {
        pair_scale::masses(row, pairs, &mut scratch);
        for (total, &v) in totals.iter_mut().zip(&scratch) {
            total.add(v);
        }
    }
    let peak = totals
        .iter()
        .map(sum::Sum::value)
        .fold(f64::NEG_INFINITY, f64::max);
    let rows = (reference.len() / cols) as f64;
    totals
        .iter()
        .map(|t| ((peak - t.value()) / rows).min(f64::from(LIMIT)))
        .collect()
}

fn fit(
    cols: usize,
    reference: &[f32],
    logits: &[f32],
    targets: &[usize],
    pairs: &[[usize; 2]],
) -> CausalLmResult<Vec<f32>> {
    let labels = matched_labels(targets, pairs)?;
    let base = losses(cols, reference, targets)?;
    let candidate = losses(cols, logits, targets)?;
    let off = || vec![0.; pairs.len()];
    if !improves(base, candidate) {
        return Ok(off());
    }

    let d = direction(cols, reference, pairs);
    fit_accepted(
        cols,
        &mut logits.to_vec(),
        targets,
        pairs,
        &labels,
        &d,
        [base, candidate],
    )
}

// Use the same rounded-logit check on a private scratch buffer, whether
// it came from a detached copy or a live calibration pass.
pub(super) fn fit_accepted(
    cols: usize,
    logits: &mut [f32],
    targets: &[usize],
    pairs: &[[usize; 2]],
    labels: &[[usize; 2]],
    d: &[f64],
    [base, candidate]: [[f64; 2]; 2],
) -> CausalLmResult<Vec<f32>> {
    let off = || vec![0.; pairs.len()];
    let mut terms = Vec::with_capacity(targets.len() * pairs.len());
    for (row, &k) in logits.chunks_exact(cols).zip(labels.iter().flatten()) {
        for (mass, &v) in pair_masses(pairs, row).zip(d) {
            terms.push((mass, v - d[k]));
        }
    }
    let gain = solve(&terms, pairs.len(), 0., 1.);
    if gain == 0. {
        return Ok(off());
    }
    let offsets: Vec<_> = d.iter().map(|v| (gain * v) as f32).collect();
    // In exact arithmetic a constant item shift cancels in every assignment
    // margin. Check the actual rounded CE and both original gates nonetheless.
    apply_in_place(cols, logits, pairs, &offsets)?;
    let after = losses(cols, logits, targets)?;
    if improves(base, after) && improves([candidate[1]], [after[1]]) {
        Ok(offsets)
    } else {
        Ok(off())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAIRS: [[usize; 2]; 2] = [[0, 1], [2, 3]];

    #[test]
    fn correct_common_bias_without_erasing_the_switch() -> CausalLmResult<()> {
        let reference = [3., 2., 0., -1., -0.].repeat(2);
        let z = [3.5, 2.5, 0., -1., -0., 3., 2., 0.5, -0.5, -0.];
        let offsets = fit(5, &reference, &z, &[0, 2], &PAIRS)?;
        assert_eq!(offsets, [0., 3.]);
        let out = apply(5, &z, &PAIRS, &offsets)?;
        assert!(out[0] > out[2] && out[5] < out[7]);
        assert!((margin(&out, 5, [0, 2]) - margin(&z, 5, [0, 2])).abs() < 1e-6);
        for (input, result) in z.chunks_exact(5).zip(out.chunks_exact(5)) {
            assert_eq!(apply(5, input, &PAIRS, &offsets)?, result);
            assert_eq!(result[4].to_bits(), input[4].to_bits());
            let mass = |r: &[f32]| r[..4].iter().map(|&v| f64::from(v).exp()).sum::<f64>();
            assert!((mass(input) / mass(result) - 1.).abs() < 1e-6);
            for [i, j] in PAIRS {
                assert!(((result[i] - result[j]) - (input[i] - input[j])).abs() < 1e-6);
            }
        }
        let reversed = [[3, 2], [1, 0]];
        let flipped = fit(5, &reference, &z, &[0, 2], &reversed)?;
        assert_eq!(flipped, [3., 0.]);
        assert_eq!(apply(5, &z, &reversed, &flipped)?, out);
        Ok(())
    }

    #[test]
    fn prior_is_bounded_and_can_stop_inside_the_interval() -> CausalLmResult<()> {
        let base = [4., 4., 0., 0.].repeat(2);
        let z = [3., 3., 0., 0., 1., 1., 0., 0.];
        // Equal label counts, with optimal odds exp(+1) and exp(-1).
        assert_eq!(fit(4, &base, &z, &[0, 2], &PAIRS)?, [0., 2.]);
        assert_eq!(fit(4, &base, &z, &[2, 0], &PAIRS)?, [0.; 2]);
        assert_eq!(fit(4, &base, &base, &[0, 2], &PAIRS)?, [0.; 2]);
        assert_eq!(
            fit(4, &base, &[0., 0., 1., 1., 0., 0., 3., 3.], &[0, 2], &PAIRS)?,
            [0.; 2]
        );
        assert_eq!(direction(4, &[1., 1., -999., -999.], &PAIRS), [0., 8.]);
        assert!(fit(4, &base, &z, &[0, 1], &PAIRS).is_err());
        assert!(fit(4, &base, &z, &[2, usize::MAX], &PAIRS).is_err());
        for v in [f32::NAN, -0.5, 8.5] {
            assert!(apply(4, &z, &PAIRS, &[0., v]).is_err());
        }
        assert!(apply(4, &[1e8; 4], &PAIRS, &[0., 1.]).is_err());
        Ok(())
    }
}

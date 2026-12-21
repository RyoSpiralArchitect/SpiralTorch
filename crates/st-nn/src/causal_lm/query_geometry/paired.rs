// SPDX-License-Identifier: AGPL-3.0-or-later
//! Train a query gate on adjacent rows whose final answers are mutual rivals.
use super::*;
use st_tensor::Layout;

impl QueryGeometryRouter {
    /// Validate dimensions, readout budget and mixing coefficient before a
    /// binding copies any IDs. One active target per window.
    pub fn paired_loss_input_count(
        &self,
        shape: [usize; 2],
        pair_mix: f64,
    ) -> CausalLmResult<usize> {
        if shape[0] == 0 || !shape[0].is_multiple_of(2) || !(0.0..=1.0).contains(&pair_mix) {
            return Err(
                "paired query loss needs a positive even batch and pair_mix in [0,1]".into(),
            );
        }
        let count = self.loss_input_count(shape, true)?;
        self.model.logit_count(shape[0])?;
        Ok(count)
    }

    /// Mix mean full-vocabulary CE with mean weakest-lane binary CE.
    /// Rows (0,1), (2,3), ... each end in two distinct target IDs. Each
    /// target is also the rival for its partner. Targets never enter the
    /// decoder. Keep pairs intact when splitting into microbatches.
    pub fn paired_loss_gradients(
        &self,
        windows: &[usize],
        shape: [usize; 2],
        pair_mix: f64,
    ) -> CausalLmResult<QueryGeometryLoss> {
        self.backward(
            self.prepare_pairs(windows, shape, pair_mix)?,
            false,
            pair_mix,
        )
    }

    pub(super) fn prepare_pairs(
        &self,
        windows: &[usize],
        shape: [usize; 2],
        pair_mix: f64,
    ) -> CausalLmResult<PreparedCausalWindow> {
        let count = self.paired_loss_input_count(shape, pair_mix)?;
        if windows.len() != count {
            return Err("wrong paired query window length".into());
        }
        let width = shape[1];
        let mut labels = vec![-100; count];
        for (pair, targets) in windows
            .chunks_exact(2 * width)
            .zip(labels.chunks_exact_mut(2 * width))
        {
            let tokens = [pair[width - 1], pair[2 * width - 1]];
            paired_token_gap::validate(
                self.model.config.vocabulary,
                tokens,
                CausalLmPairedGapObjective::WeakestLane,
            )?;
            targets[width - 1] = tokens[0] as i64;
            targets[2 * width - 1] = tokens[1] as i64;
        }
        self.model
            .prepare_objective(windows, shape, Some(&labels), Default::default())
    }
}

// The prepared window has validated adjacent target pairs. The CE seed
// already includes 1 / rows; the paired seed must instead use 1 / pairs.
pub(super) fn loss_seed(
    logits: &Tensor,
    labels: &[i64],
    pair_mix: f64,
) -> CausalLmResult<(f32, Tensor)> {
    let (rows, cols) = logits.shape();
    let logits = logits.to_layout(Layout::RowMajor)?;
    let (ce, mut seed) = if pair_mix == 1. {
        if !logits.data().iter().all(|v| v.is_finite()) {
            return Err("nonfinite paired query logits".into());
        }
        (0., Tensor::zeros(rows, cols)?)
    } else {
        learning::ordinary_loss_seed(&logits, labels, Default::default())?
    };
    let ce_weight = 1. - pair_mix;
    let pair_weight = pair_mix / (rows / 2) as f64;
    let mut total = sum::Sum::default();
    total.add(ce_weight * f64::from(ce));
    for ((pair, ids), delta) in logits
        .data()
        .chunks_exact(2 * cols)
        .zip(labels.chunks_exact(2))
        .zip(seed.data_mut().chunks_exact_mut(2 * cols))
    {
        let tokens = [ids[0] as usize, ids[1] as usize];
        let selected = [0, cols].map(|start| tokens.map(|id| pair[start + id]));
        let report = paired_token_gap::selected_score(
            selected,
            tokens,
            CausalLmPairedGapObjective::WeakestLane,
        )?;
        total.add(pair_weight * report.loss);
        for (row, derivative) in delta.chunks_exact_mut(cols).zip(report.row_derivatives) {
            let [a, b] = tokens;
            let left = f64::from(row[a]) * ce_weight + derivative * pair_weight;
            let right = f64::from(row[b]) * ce_weight - derivative * pair_weight;
            for value in row.iter_mut() {
                *value = (f64::from(*value) * ce_weight) as f32;
            }
            row[a] = left as f32;
            row[b] = right as f32;
        }
    }
    let loss = total.value() as f32;
    if !loss.is_finite() {
        return Err("nonfinite paired query loss".into());
    }
    Ok((loss, seed))
}

#[test]
fn paired_tie_splits_seeds_and_respects_the_logical_layout() {
    // Both lanes have margin zero. The second pair has one weak lane.
    let logits = Tensor::from_vec(4, 3, vec![0., 0., 2., 2., 2., -2., 0., 0., 0., 1., 0., -1.])
        .unwrap()
        .to_layout(Layout::ColMajor)
        .unwrap();
    let (value, seed) = loss_seed(&logits, &[0, 1, 2, 0], 1.).unwrap();
    assert_eq!(value, std::f32::consts::LN_2);
    assert_eq!(
        seed.data(),
        &[-0.125, 0.125, 0., 0.125, -0.125, 0., 0.25, 0., -0.25, 0., 0., 0.,]
    );
}

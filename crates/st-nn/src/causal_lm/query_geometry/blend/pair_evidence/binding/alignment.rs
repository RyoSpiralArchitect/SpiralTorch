// SPDX-License-Identifier: AGPL-3.0-or-later
//! A second slot contrast, independent of the attention projections.
use super::*;

// Subtract a reference first so a constant vector centers to exact zero.
fn center(v: &mut [f64]) {
    let first = v[0];
    let mut total = sum::Sum::default();
    for x in v.iter_mut() {
        *x -= first;
        total.add(*x);
    }
    let mean = total.value() / v.len() as f64;
    for x in v {
        *x -= mean;
    }
}

impl QueryGeometryBlend {
    /// Centered cosine between token-embedding and projected V support over
    /// answer pairs. Supply flat `[left_token, right_token]` IDs per row in the
    /// same slot order as the features, NOT positions or answer labels.
    /// Zero for a constant view (including one pair). No decoder call.
    /// A positive score means agreement, not that either view is correct.
    pub fn binding_input_alignments(
        &self,
        rows: usize,
        pairs: &[usize],
        slot_ids: &[usize],
        features: &[f32],
    ) -> CausalLmResult<Vec<f64>> {
        let mut scores = Vec::new();
        self.visit_input_contrasts(rows, pairs, slot_ids, features, |x, y| {
            let (mut xy, mut xx, mut yy) = (
                sum::Sum::default(),
                sum::Sum::default(),
                sum::Sum::default(),
            );
            for (&u, &v) in x.iter().zip(y.iter()) {
                xy.add(u * v);
                xx.add(u * u);
                yy.add(v * v);
            }
            let denom = xx.value().sqrt() * yy.value().sqrt();
            let score = if denom == 0. { 0. } else { xy.value() / denom };
            if !score.is_finite() {
                return Err("nonfinite binding input alignment".into());
            }
            scores.push(score.clamp(-1., 1.));
            Ok(())
        })?;
        Ok(scores)
    }

    pub(super) fn visit_input_contrasts(
        &self,
        rows: usize,
        pairs: &[usize],
        slot_ids: &[usize],
        features: &[f32],
        mut visit: impl FnMut(&mut [f64], &mut [f64]) -> CausalLmResult<()>,
    ) -> CausalLmResult<()> {
        let count = self.pair_contrast_count(rows, pairs)?;
        self.check_binding_features(rows, pairs.len(), features)?;
        let model = &self.experts[0].model;
        let width = model.config.width;
        product(&[count, width], 16 * MAX_VALUES, "binding input work")?;
        if rows.checked_mul(2) != Some(slot_ids.len())
            || slot_ids.iter().any(|&id| id >= model.config.vocabulary)
        {
            return Err("expected two valid slot token IDs per row".into());
        }
        let input = model.token.data();
        let output = self.token_rows()?;
        let mut x = vec![0.; count / rows];
        let mut y = vec![0.; count / rows];
        for (row, &[left, right]) in features
            .chunks_exact(features.len() / rows)
            .zip(slot_ids.as_chunks::<2>().0)
        {
            for (dst, &[a, b]) in x.iter_mut().zip(pairs.as_chunks::<2>().0) {
                let mut dot = sum::Sum::default();
                for j in 0..width {
                    let delta =
                        f64::from(input[left * width + j]) - f64::from(input[right * width + j]);
                    let centroid =
                        0.5 * (f64::from(output[a * width + j]) + f64::from(output[b * width + j]));
                    dot.add(delta * centroid);
                }
                *dst = dot.value();
            }
            for (dst, &s) in y.iter_mut().zip(&row[2 * width..]) {
                *dst = f64::from(s);
            }
            center(&mut x);
            center(&mut y);
            visit(&mut x, &mut y)?;
        }
        Ok(())
    }
}

// SPDX-License-Identifier: AGPL-3.0-or-later
//! Learn how an input item contrast is expressed in a frozen V readout.
use super::*;
use crate::causal_lm::query_geometry::blend::frame::partial_polar;
use nalgebra::DMatrix;

/// A detached partial isometry in answer-pair space. Retains the frozen
/// blend and the ordered pairs, not the calibration features or labels.
#[derive(Clone, Debug)]
pub struct QueryBindingTransport {
    blend: QueryGeometryBlend,
    pairs: Vec<usize>,
    map: Vec<f32>,
    rank: usize,
}

fn normalize(v: &mut [f64]) -> CausalLmResult<bool> {
    let length = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !length.is_finite() {
        return Err("nonfinite item contrast".into());
    }
    if length == 0. {
        return Ok(false);
    }
    for x in v {
        *x /= length;
    }
    Ok(true)
}

impl QueryGeometryBlend {
    /// Fit on matched, trusted observations without answer labels. Each
    /// nonconstant row has equal weight regardless of contrast magnitude.
    pub fn fit_binding_input_transport(
        &self,
        rows: usize,
        pairs: &[usize],
        slot_ids: &[usize],
        features: &[f32],
    ) -> CausalLmResult<QueryBindingTransport> {
        self.pair_contrast_count(rows, pairs)?;
        let d = pairs.len() / 2;
        let budget = self.experts[0]
            .model
            .limits
            .max_parameter_elements
            .min(MAX_VALUES);
        let n = product(&[d, d], budget, "item transport")?;
        product(&[d.max(rows), n], 16 * MAX_VALUES, "item transport work")?;
        let mut cross = DMatrix::<f64>::zeros(d, d);
        let mut count = 0usize;
        self.visit_input_contrasts(rows, pairs, slot_ids, features, |x, y| {
            if normalize(x)? && normalize(y)? {
                for (j, &a) in x.iter().enumerate() {
                    for (i, &b) in y.iter().enumerate() {
                        cross[(i, j)] += b * a;
                    }
                }
                count += 1;
            }
            Ok(())
        })?;
        // A purely relative SVD cutoff would fit the rounding residue of
        // pairs of equally weighted, oppositely oriented observations.
        if cross.norm() <= 1e-12 * count as f64 {
            return Err("no consistent item directions in binding anchors".into());
        }
        let mut map = vec![0.; n];
        let rank = partial_polar(cross, &mut map)?;
        if rank == 0 || rank >= d {
            return Err("invalid centered item transport rank".into());
        }
        Ok(QueryBindingTransport {
            blend: self.clone(),
            pairs: pairs.to_vec(),
            map,
            rank,
        })
    }
}

impl QueryBindingTransport {
    pub fn pairs(&self) -> &[usize] {
        &self.pairs
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn feature_count(&self, rows: usize) -> CausalLmResult<usize> {
        self.blend.binding_feature_count(rows, self.pairs.len())
    }

    /// Agreement in `[-1,1]`. Normalize before transport, never after it:
    /// projecting away an unsupported component must lower the score.
    pub fn alignments(
        &self,
        rows: usize,
        slot_ids: &[usize],
        features: &[f32],
    ) -> CausalLmResult<Vec<f64>> {
        product(
            &[rows, self.map.len()],
            16 * MAX_VALUES,
            "item transport application",
        )?;
        let mut scores = Vec::new();
        self.blend
            .visit_input_contrasts(rows, &self.pairs, slot_ids, features, |x, y| {
                let mut score = sum::Sum::default();
                if normalize(x)? && normalize(y)? {
                    for (row, &v) in self.map.chunks_exact(x.len()).zip(y.iter()) {
                        for (&coef, &u) in row.iter().zip(x.iter()) {
                            score.add(v * f64::from(coef) * u);
                        }
                    }
                }
                scores.push(score.value().clamp(-1., 1.));
                Ok(())
            })?;
        Ok(scores)
    }

    /// Correct a possible polarity error, not a general permutation.
    /// Negate only the V support tail on strict disagreement below -threshold.
    /// A threshold of 1 disables changes. Q and the supplied features are never modified.
    pub fn orient_features(
        &self,
        rows: usize,
        slot_ids: &[usize],
        features: &[f32],
        threshold: f64,
    ) -> CausalLmResult<Vec<f32>> {
        if !(0.0..=1.0).contains(&threshold) {
            return Err("expected a binding orientation threshold in [0,1]".into());
        }
        let scores = self.alignments(rows, slot_ids, features)?;
        let stride = features.len() / rows;
        let start = stride - self.pairs.len() / 2;
        let mut out = features.to_vec();
        for (row, score) in out.chunks_exact_mut(stride).zip(scores) {
            if score < -threshold {
                for v in &mut row[start..] {
                    *v = -*v;
                }
            }
        }
        Ok(out)
    }
}

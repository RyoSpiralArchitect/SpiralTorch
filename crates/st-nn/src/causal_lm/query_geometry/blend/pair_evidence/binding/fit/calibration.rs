// SPDX-License-Identifier: AGPL-3.0-or-later
//! Supervise the orientation of a fixed bilinear map, not the query frame.
use super::*;

/// A signed shrinkage of a supplied binding map, shared across all heads.
#[derive(Clone, Debug)]
pub struct QueryBindingCalibration {
    /// Multiplier in `[-1, 1]`. Zero abstains, negative reverses the association.
    pub gain: f64,
    /// Number of rows with at least one nonzero label-relative score shift.
    /// This is not a count of independent or correctly labeled examples.
    pub informative_rows: usize,
    /// Ready for `binding_pair_logits`; the supplied map is unchanged.
    pub weights: Vec<f32>,
}

impl QueryGeometryBlend {
    /// Minimize token CE over a single signed multiplier of the supplied
    /// weights. Use labeled target-frame training data, not the unlabeled
    /// anchors or evaluation rows. This cannot repair a head/role permutation.
    pub fn calibrate_pair_binding(
        &self,
        rows: usize,
        logits: &[f32],
        targets: &[usize],
        pairs: &[usize],
        features: &[f32],
        weights: &[f32],
    ) -> CausalLmResult<QueryBindingCalibration> {
        self.check_binding_map(weights)?;
        let data = self.binding(rows, logits, pairs, features)?;
        let mut terms = data.terms(logits, targets)?;
        let map: Vec<_> = weights.iter().copied().map(f64::from).collect();
        data.project(&mut terms, &map);

        let (gain, informative_rows) = signed_gain(&terms, data.pairs.len());
        let weights = map.into_iter().map(|w| (w * gain) as f32).collect();
        Ok(QueryBindingCalibration {
            gain,
            informative_rows,
            weights,
        })
    }
}

pub(super) fn signed_gain(terms: &[(f64, f64)], pairs: usize) -> (f64, usize) {
    centered_gain(terms, pairs, 0.)
}

// Terms are relative to the center: m already includes its exponential
// tilt, and d multiplies the remaining displacement, not the final gain.
pub(super) fn centered_gain(terms: &[(f64, f64)], pairs: usize, center: f64) -> (f64, usize) {
    // A flat objective must not silently select the negative endpoint.
    // Measure cancellation against the magnitudes of the terms summed
    // in the derivative at zero, before averaging across training rows.
    let mut derivative = sum::Sum::default();
    let mut scale = 0.;
    let mut informative_rows = 0;
    for row in terms.chunks_exact(pairs) {
        if !row.iter().any(|&(_, d)| d != 0.) {
            continue;
        }
        informative_rows += 1;
        let mut num = sum::Sum::default();
        let (mut den, mut magnitude) = (0., 0.);
        for &(m, d) in row {
            num.add(m * d);
            magnitude += m * d.abs();
            den += m;
        }
        derivative.add(num.value() / den);
        scale += magnitude / den;
    }
    let slope = derivative.value();
    let delta = if slope.abs() <= 32. * f64::EPSILON * scale {
        0.
    } else if slope > 0. {
        solve(terms, pairs, -1. - center, 0.)
    } else {
        solve(terms, pairs, 0., 1. - center)
    };
    ((center + delta).clamp(-1., 1.), informative_rows)
}

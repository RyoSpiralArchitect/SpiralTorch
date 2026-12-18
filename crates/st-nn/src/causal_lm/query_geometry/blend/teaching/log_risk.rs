// SPDX-License-Identifier: AGPL-3.0-or-later
//! Teach relative rather than absolute improvements in expert risk.
use super::*;

impl QueryGeometryBlend {
    /// Matched expert teaching with target log((risk_j + offset) / (risk_i + offset))
    /// for the selector logit gap i - j. The offset is added after mixing the
    /// paired costs. The returned expert_pair_risks are still the raw costs.
    pub fn expert_log_risk_gradients(
        &self,
        windows: &[usize],
        shape: [usize; 2],
        pair_mix: f64,
        contrast_mix: f64,
        offset: f64,
    ) -> CausalLmResult<QueryGeometryBlendLoss> {
        if !(f64::from(f32::MIN_POSITIVE)..=f64::from(f32::MAX)).contains(&offset) {
            return Err("expected positive normal f32 expert risk offset".into());
        }
        self.fit_expert_gaps(windows, shape, pair_mix, contrast_mix, |a, b| {
            log_gap(a, b, offset)
        })
    }
}

// Use the smaller denominator so that the log1p argument stays nonnegative.
// Subtract before adding the offset to retain small differences between costs.
fn log_gap(a: f64, b: f64, offset: f64) -> f64 {
    let magnitude = libm::log1p((b - a).abs() / (a.min(b) + offset));
    magnitude.copysign(b - a)
}

#[test]
fn log_gap_is_antisymmetric_scale_invariant_and_resolves_close_costs() {
    assert_eq!(log_gap(0., 0., 0.125), 0.);
    let gap = log_gap(0., 3., 1.);
    assert_eq!(gap, -log_gap(3., 0., 1.));
    assert!((gap - 4f64.ln()).abs() < 1e-14);
    assert_eq!(log_gap(2., 4., 0.5), log_gap(8., 16., 2.));
    assert!(log_gap(0., f64::from(f32::MAX), f64::from(f32::MIN_POSITIVE)).is_finite());
    let near = log_gap(1., 1. + f64::EPSILON, 1.);
    assert!((near - f64::EPSILON / 2.).abs() < 1e-30);
}

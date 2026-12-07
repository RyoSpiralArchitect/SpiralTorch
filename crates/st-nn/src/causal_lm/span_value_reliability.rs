//! Independent relative tolerances on the observed command score and the effective
//! post-leverage source slope. This is not an error bound on raw embedding rows.
use super::{axis, CausalLmResult, TICK_SCALE};
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct SpanValueReliability {
    command_error_ticks: u16,
    evidence_error_ticks: u16,
}

impl SpanValueReliability {
    pub fn new(command_error_ticks: usize, evidence_error_ticks: usize) -> CausalLmResult<Self> {
        if command_error_ticks > 1023 || evidence_error_ticks > 1023 {
            return Err("expected relative command and evidence errors in 0..=1023 ticks".into());
        }
        Ok(Self {
            command_error_ticks: command_error_ticks as u16,
            evidence_error_ticks: evidence_error_ticks as u16,
        })
    }

    pub(crate) fn widths(self) -> [u16; 2] {
        [self.command_error_ticks, self.evidence_error_ticks]
    }

    pub(crate) fn endpoints(self, prior: f64, slope: f64) -> [(f64, f64); 2] {
        let a = (f64::from(self.command_error_ticks) / TICK_SCALE) * prior.abs();
        let b = (f64::from(self.evidence_error_ticks) / TICK_SCALE) * slope.abs();
        [(prior - a, slope - b), (prior + a, slope + b)]
    }

    pub(crate) fn decision(
        self,
        prior: f64,
        slope: f64,
        ticks: u16,
    ) -> SpanValueReliabilityDecision {
        // The step is nonnegative; endpoint lines give exact attainable extrema in this box.
        let [lower_score, upper_score] = self
            .endpoints(prior, slope)
            .map(|(s, v)| axis::adjusted(s, v, ticks));
        SpanValueReliabilityDecision {
            bounds: self,
            prior_score: prior,
            evidence_slope: slope,
            step_ticks: ticks,
            lower_score,
            upper_score,
            nominal_allow_role: axis::adjusted(prior, slope, ticks) > 0.,
            consensus: if lower_score > 0. {
                "copy"
            } else if upper_score <= 0. {
                "delegate"
            } else {
                "ambiguous"
            },
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SpanValueReliabilityDecision {
    #[serde(flatten)]
    pub bounds: SpanValueReliability,
    pub prior_score: f64,
    pub evidence_slope: f64,
    pub step_ticks: u16,
    pub lower_score: f64,
    pub upper_score: f64,
    pub nominal_allow_role: bool,
    pub consensus: &'static str,
}

#[derive(Debug, Serialize)]
pub struct SpanValueReliabilityFitReport {
    #[serde(flatten)]
    pub bounds: SpanValueReliability,
    pub before_worst_mean_nll: f64,
    pub deployed_worst_mean_nll: f64,
    pub before_ambiguous: usize,
    pub deployed_ambiguous: usize,
    pub selection: &'static str,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn extrema_match_independent_corners_for_both_signs_and_strict_ties() {
        let r = SpanValueReliability::new(256, 512).unwrap();
        for s in [-1., -0.25, 0., 0.25, 1.] {
            for d in [-0.5, 0., 0.5] {
                for t in [0, 512, 1024, 12288] {
                    let x = r.decision(s, d, t);
                    let mut corners = vec![];
                    for a in [0.75, 1., 1.25] {
                        for b in [0.5, 1., 1.5] {
                            corners.push(s * a + f64::from(t) / 1024. * d * b);
                        }
                    }
                    assert_eq!(
                        x.lower_score,
                        corners.iter().copied().fold(f64::INFINITY, f64::min)
                    );
                    assert_eq!(
                        x.upper_score,
                        corners.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                    );
                    assert_eq!(
                        x.consensus,
                        if corners.iter().all(|v| *v > 0.) {
                            "copy"
                        } else if corners.iter().all(|v| *v <= 0.) {
                            "delegate"
                        } else {
                            "ambiguous"
                        }
                    );
                }
            }
        }
        let z = SpanValueReliability::new(0, 0)
            .unwrap()
            .decision(-0.5, 0.5, 1024);
        assert_eq!(z.consensus, "delegate");
        assert_eq!(z.upper_score, 0.);
        assert!(SpanValueReliability::new(1024, 0).is_err());
        assert!(SpanValueReliability::new(0, usize::MAX).is_err());
    }
}

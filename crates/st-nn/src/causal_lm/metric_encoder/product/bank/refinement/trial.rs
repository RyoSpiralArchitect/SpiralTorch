// SPDX-License-Identifier: AGPL-3.0-or-later
//! Finite-radius tests. A candidate owns both its scores and the exact
//! rounded weights that produced them, even if a later trial loses.
use super::*;

pub(super) struct Endpoint {
    pub path: usize,
    pub weights: Arc<Vec<f32>>,
    pub proposal: f32,
    pub retained: Option<f64>,
    pub anchor_drift: f64,
    pub visible: Option<f64>,
    pub unseen: Option<f64>,
    pub eligible: bool,
}

impl Endpoint {
    fn preferred_to(&self, previous: &Self) -> bool {
        // Keep the last rejection for diagnostics. With two valid endpoints,
        // compare the actual worst ratio, then CE, then keep the first (mean).
        !previous.eligible
            || self.eligible
                && (self.retained > previous.retained
                    || self.retained == previous.retained && self.proposal < previous.proposal)
    }

    fn same_weights(&self, params: &[f32]) -> bool {
        self.weights
            .iter()
            .map(|x| x.to_bits())
            .eq(params.iter().map(|x| x.to_bits()))
    }
}

#[derive(Default)]
pub(super) struct Search {
    pub trials: usize,
    pub radii: usize,
    pub rank_rejections: usize,
    pub visibility_rejections: usize,
    pub radius: f64,
    pub endpoint: Option<Endpoint>,
}

pub(super) struct Constraints<'a> {
    pub pair: &'a MetricProduct,
    pub factor: usize,
    pub anchors: Option<&'a [f32]>,
    pub guard: Option<&'a rank::Guard>,
    pub visibility: Option<&'a visibility::Span>,
}

impl Constraints<'_> {
    pub(super) fn search(
        &self,
        mut window: primal::ProductWindow<'_>,
        loss: &MetricEncoderLoss,
        paths: &[direction::Path],
        mut radius: f64,
    ) -> CausalLmResult<Search> {
        let mut search = Search::default();
        if paths.iter().all(|p| p.slopes.norm == 0.) {
            return Ok(search);
        }
        let chart = self.pair.factor(self.factor)?;
        let limit = if self.guard.is_some() {
            rank::TRIALS
        } else {
            1
        };
        for _ in 0..limit {
            if radius == 0. {
                break;
            }
            search.radii += 1;
            search.endpoint = None;
            for (path, direction) in paths.iter().enumerate() {
                if direction.slopes.norm == 0. {
                    continue;
                }
                // The window reuses its prefix and fixed factor. Both directions
                // start at the incoming chart, never the prior trial's weights.
                let params = direction.parameters(chart, loss.gradients(), radius);
                if search
                    .endpoint
                    .as_ref()
                    .is_some_and(|e| e.same_weights(&params))
                {
                    continue;
                }
                let mut anchor_drift = 0.;
                if let Some(features) = self.anchors {
                    let spec = chart.config.spec(chart.model.config.width)?;
                    let old = spec.encode(features, chart.parameters())?;
                    let new = spec.encode(features, &params)?;
                    anchor_drift = alignment::anchor_drift(&old, &new)?;
                }
                let (visible, unseen, within_limit) = match self.visibility {
                    Some(span) => {
                        let (fraction, norm) = span.measure(chart.parameters(), &params)?;
                        (fraction, Some(norm), norm <= span.limit)
                    }
                    None => (None, None, true),
                };
                let weights = Arc::new(params);
                window = window.trial_parameters(self.factor, weights.clone())?;
                let proposal = window.trial_loss()?;
                let (retained, preserves_rank) = match self.guard {
                    Some(guard) => {
                        let mut candidate = chart.clone();
                        candidate.parameters = weights.clone();
                        let ratio =
                            guard.worst_ratio(&self.pair.replacing(self.factor, candidate))?;
                        (Some(ratio), ratio > 0. && ratio >= guard.retain)
                    }
                    None => (None, true),
                };
                search.trials += 1;
                search.rank_rejections += usize::from(!preserves_rank);
                search.visibility_rejections += usize::from(!within_limit);
                let endpoint = Endpoint {
                    path,
                    weights,
                    proposal,
                    retained,
                    anchor_drift,
                    visible,
                    unseen,
                    eligible: within_limit
                        && preserves_rank
                        && f64::from(loss.loss) - f64::from(proposal) > bend::resolution(loss.loss),
                };
                if search
                    .endpoint
                    .as_ref()
                    .is_none_or(|old| endpoint.preferred_to(old))
                {
                    search.endpoint = Some(endpoint);
                }
            }
            if search.endpoint.as_ref().is_some_and(|e| e.eligible) {
                search.radius = radius;
                break;
            }
            radius *= 0.5;
        }
        Ok(search)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admissibility_then_retention_then_loss_then_first() {
        let endpoint = |eligible, gap, proposal| Endpoint {
            path: 0,
            weights: Arc::new(vec![0.]),
            proposal,
            retained: Some(gap),
            anchor_drift: 0.,
            visible: None,
            unseen: None,
            eligible,
        };
        let first = endpoint(true, 0.95, 0.5);
        assert!(endpoint(true, 0.96, 0.6).preferred_to(&first));
        assert!(endpoint(true, 0.95, 0.4).preferred_to(&first));
        assert!(!endpoint(true, 0.94, 0.4).preferred_to(&first));
        assert!(!endpoint(false, 0.99, 0.2).preferred_to(&first));
        assert!(first.preferred_to(&endpoint(false, 0.99, 0.2)));
        assert!(!first.preferred_to(&first));
        assert!(first.same_weights(&[0.]));
        assert!(!first.same_weights(&[-0.]));
    }
}

// SPDX-License-Identifier: AGPL-3.0-or-later
//! Train a single expert across changing batches without moving the gap floor.
use super::*;

#[derive(Clone)]
enum Snapshot {
    Ready(Arc<ProductMetricBank>),
    Advanced(Arc<ProductMetricRefinement>),
}

/// An immutable branch of ranked training. The reference constraints and
/// original gaps are shared, but no batch inputs, tapes or parent chain are
/// retained. A rejected search closes this branch without changing weights.
#[derive(Clone)]
pub struct RankedChartSession {
    series: Arc<Series>,
    snapshot: Snapshot,
    applied: usize,
}

impl ProductMetricBank {
    /// Capture the initial reference decisions once. All references must
    /// recall the same registered metric. Each call to `advance` may use a
    /// different window shape and suffix, provided it selects that expert.
    pub fn ranked_chart_session(
        &self,
        prompts: (&[usize], [usize; 2]),
        anchors: Option<(&[usize], [usize; 2])>,
        update: impl Into<RankedChartUpdate>,
    ) -> CausalLmResult<RankedChartSession> {
        let (ids, shape) = prompts;
        let update = update.into();
        let counts = self.ranked_session_counts(shape, anchors.map(|(_, dims)| dims), update)?;
        if [ids.len(), anchors.map_or(0, |(a, _)| a.len())] != counts {
            return Err("wrong rank reference or anchor length".into());
        }
        let key = self.prompt_key(&ids[..shape[1]])?;
        let &metric = self
            .routes
            .get(key)
            .ok_or("rank references require exact recall")?;
        let features = anchors
            .map(|(a, dims)| self.base.factor(self.factor)?.features(a, dims))
            .transpose()?;
        let (step, scopes) = update.parts(shape[0]);
        let refs = rank::References {
            ids,
            shape,
            step,
            scopes,
        };
        let (bank, series) = self.capture_series(metric, step.radius, features, Some(refs))?;
        Ok(RankedChartSession {
            series: Arc::new(series),
            snapshot: Snapshot::Ready(Arc::new(bank)),
            applied: 0,
        })
    }
}

impl RankedChartSession {
    /// The current committed bank. The initial reference pass is charged here.
    pub fn bank(&self) -> &ProductMetricBank {
        match &self.snapshot {
            Snapshot::Ready(bank) => bank,
            Snapshot::Advanced(report) => &report.bank,
        }
    }

    /// The last batch only. Never compare its loss against another batch's loss.
    pub fn last(&self) -> Option<&ProductMetricRefinement> {
        match &self.snapshot {
            Snapshot::Ready(_) => None,
            Snapshot::Advanced(report) => Some(report),
        }
    }

    pub fn applied_steps(&self) -> usize {
        self.applied
    }

    pub fn committed_margin(&self) -> f64 {
        self.last()
            .and_then(|report| report.committed_margin)
            .unwrap_or(1.)
    }

    /// At most 16 accepted batches per branch. No continuation after rejection.
    pub fn remaining_steps(&self) -> usize {
        if self.last().is_some_and(|report| !report.applied) {
            0
        } else {
            ProductMetricBank::MAX_RANK_STEPS - self.applied
        }
    }

    pub fn batch_input_count(&self, windows: [usize; 2]) -> CausalLmResult<usize> {
        if self.remaining_steps() == 0 {
            return Err("ranked chart session is closed".into());
        }
        self.bank()
            .refinement_input_count(windows, self.series.radius)
    }

    /// Attempt exactly one update. The original session remains available to
    /// branch from, including if this batch is invalid or its search fails.
    pub fn advance(&self, ids: &[usize], windows: [usize; 2]) -> CausalLmResult<Self> {
        if ids.len() != self.batch_input_count(windows)? {
            return Err("wrong ranked session window length".into());
        }
        let bank = self.bank();
        let (key, prepared) = bank.training_batch(ids, windows)?;
        if bank.routes.get(key) != Some(&self.series.metric) {
            return Err("ranked batch must recall the session expert".into());
        }
        let report =
            bank.clone()
                .attempt(&prepared, &self.series, Some(self.committed_margin()))?;
        Ok(Self {
            series: self.series.clone(),
            applied: self.applied + usize::from(report.applied),
            snapshot: Snapshot::Advanced(Arc::new(report)),
        })
    }
}

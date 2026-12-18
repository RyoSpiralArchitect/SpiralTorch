// SPDX-License-Identifier: AGPL-3.0-or-later
//! Read-only transfer from observed suffixes in a caller-supplied chart.
use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RecallSource {
    Exact,
    Neighbor,
    Empty,
    Distant,
    Ambiguous,
}

impl RecallSource {
    pub fn key(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Neighbor => "neighbor",
            Self::Empty => "empty",
            Self::Distant => "distant",
            Self::Ambiguous => "ambiguous",
        }
    }
}

/// A pair ready for inference plus the reason for choosing it. Only an
/// actual search returns distances. The rival must prescribe another metric.
#[derive(Clone, Debug)]
pub struct ProductMetricRecall {
    pub left: MetricEncoder,
    pub right: MetricEncoder,
    pub source: RecallSource,
    pub nearest_squared: Option<f64>,
    pub rival_squared: Option<f64>,
}

impl ProductMetricBank {
    /// Prefer an exact key. Otherwise transfer a route within max_squared
    /// only when separated from the closest rival by strictly more than
    /// min_gap (and roundoff). Both thresholds are in mean squared units.
    /// The caller's chart owns the embedding table and masks; token IDs
    /// must mean the same thing. Suffix positions start at zero.
    pub fn recall_nearby(
        &self,
        prompt: &[usize],
        chart: &MetricEncoder,
        max_squared: f64,
        min_gap: f64,
    ) -> CausalLmResult<ProductMetricRecall> {
        use RecallSource::*;
        if ![max_squared, min_gap]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.)
        {
            return Err("recall thresholds must be finite and nonnegative".into());
        }
        let key = self.prompt_key(prompt)?;
        self.check_search_chart(chart)?;
        let result = |pair: MetricProduct, source, nearest_squared, rival_squared| {
            Ok(ProductMetricRecall {
                left: pair.left,
                right: pair.right,
                source,
                nearest_squared,
                rival_squared,
            })
        };
        if self.routes.contains_key(key) {
            return result(self.routed(key)?, Exact, None, None);
        }
        if self.routes.is_empty() {
            return result(self.base.clone(), Empty, None, None);
        }

        // A nonempty global bank always has an exact hit. Each other key
        // has 1..=8 IDs, and there are at most 256 of them.
        let distances = self.suffix_distances(key, chart)?;
        let entries = self.routes.iter().zip(distances.iter().copied());
        let ((winner, metric), nearest) = entries
            .clone()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("nonempty bank");
        let rival = entries
            .filter(|((_, m), _)| *m != metric)
            .map(|(_, d)| d)
            .min_by(f64::total_cmp);
        let source = if nearest > max_squared {
            Distant
        } else if rival
            .is_some_and(|d| d - nearest <= min_gap.max(8. * f64::from(f32::EPSILON) * d))
        {
            Ambiguous
        } else {
            Neighbor
        };
        let pair = if source == Neighbor {
            self.routed(winner)?
        } else {
            self.base.clone()
        };
        result(pair, source, Some(nearest), rival)
    }

    fn suffix_distances(&self, key: &[usize], chart: &MetricEncoder) -> CausalLmResult<Vec<f64>> {
        let n = self.contexts() + 1;
        let t = self.suffix_len;
        let d = chart.config.dimension;
        chart.coordinate_input_count([n, t])?;
        product(
            &[n, t, chart.pair_work(false)?],
            16 * MAX_VALUES,
            "recall pair work",
        )?;
        let ids: Vec<_> = self.routes.keys().flatten().chain(key).copied().collect();
        let coords = chart.coordinates(&ids, [n, t])?;
        let mut sums = vec![0.; n - 1];
        let mut column = Vec::with_capacity(n * d);
        let mut scores = vec![0.; n];
        // One final query against all stored keys per aligned position.
        // Raw gain zero gives softplus(0) = ln(2), independent of heads.
        for pos in 0..t {
            column.clear();
            for suffix in coords.chunks_exact(t * d) {
                column.extend_from_slice(&suffix[pos * d..(pos + 1) * d]);
            }
            chart.distance_rows([1, n, d], 1, &column, &[0.], &mut scores)?;
            for (sum, &score) in sums.iter_mut().zip(&scores) {
                *sum -= f64::from(score);
            }
        }
        for sum in &mut sums {
            *sum /= t as f64 * std::f64::consts::LN_2;
        }
        Ok(sums)
    }
}

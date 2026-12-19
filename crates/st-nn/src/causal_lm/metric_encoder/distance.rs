// SPDX-License-Identifier: AGPL-3.0-or-later
//! Product-only distance selection on the same bounded coordinates.
use super::*;
use st_kernel_contracts::{
    fisher_rao::{fisher_rao_rows, FisherRaoBiasForward, FisherRaoBiasSpec},
    poincare::{poincare_rows, poincare_vjp, MetricPairVjp, PoincareBiasSpec},
    projective::{projective_rows, ProjectiveBiasForward, ProjectiveBiasSpec},
};

#[cfg(all(test, not(target_arch = "wasm32")))]
thread_local! {
    static TRAIN_COLUMNS: std::cell::Cell<[usize; 2]> = const { std::cell::Cell::new([0; 2]) };
}

pub(super) enum FactorTape {
    // Inference, or a ball factor whose VJP uses the original coordinates.
    Rows(Vec<f32>),
    FisherRao(FisherRaoBiasForward),
    ComplexProjective(ProjectiveBiasForward),
}

impl FactorTape {
    fn scores(&self) -> &[f32] {
        match self {
            Self::Rows(rows) => rows,
            Self::FisherRao(t) => t.scores(),
            Self::ComplexProjective(t) => t.scores(),
        }
    }

    pub(super) fn interleave(&self, other: &Self) -> Vec<f32> {
        let (left, right) = (self.scores(), other.scores());
        debug_assert_eq!(left.len(), right.len());
        let mut values = vec![0.; left.len() * 2];
        for ((dst, &a), &b) in values
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(left)
            .zip(right)
        {
            *dst = [a, b];
        }
        values
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProductMetric {
    #[default]
    Poincare,
    /// Interpret the chart coordinates as categorical logits, not probabilities.
    FisherRao,
    /// Squared chord between anchored complex rays, interleaved real/imaginary.
    ComplexProjective,
}

impl ProductMetric {
    pub const MAX_KEY_BYTES: usize = "complex_projective".len();

    pub(super) fn check_dimension(self, dimension: usize) -> CausalLmResult<()> {
        if self == Self::FisherRao && dimension < 2 {
            return Err("Fisher-Rao needs at least two chart logits".into());
        }
        if self == Self::ComplexProjective && !dimension.is_multiple_of(2) {
            return Err("complex projective factors need real/imaginary pairs".into());
        }
        Ok(())
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Poincare => "poincare",
            Self::FisherRao => "fisher_rao",
            Self::ComplexProjective => "complex_projective",
        }
    }
}

impl std::str::FromStr for ProductMetric {
    type Err = &'static str;

    fn from_str(key: &str) -> Result<Self, Self::Err> {
        match key {
            "poincare" => Ok(Self::Poincare),
            "fisher_rao" => Ok(Self::FisherRao),
            "complex_projective" => Ok(Self::ComplexProjective),
            _ => Err("expected product metric poincare, fisher_rao or complex_projective"),
        }
    }
}

impl MetricEncoder {
    pub(in crate::causal_lm) fn chart_squared_distance(
        &self,
        x: &[f32],
        y: &[f32],
    ) -> CausalLmResult<f64> {
        use st_kernel_contracts::{fisher_rao, poincare, projective};
        Ok(match self.product_metric {
            ProductMetric::Poincare => {
                poincare::chart_squared_distance(x, y, self.config.curvature)?
            }
            ProductMetric::FisherRao => fisher_rao::chart_squared_distance(x, y)?,
            ProductMetric::ComplexProjective => projective::chart_squared_distance(x, y)?,
        })
    }

    /// Set this factor's distance in a MetricProduct. Standalone reads keep
    /// their original Poincare/flat pair. SGD proposals retain this choice.
    pub fn with_product_metric(&self, metric: ProductMetric) -> CausalLmResult<Self> {
        metric.check_dimension(self.config.dimension)?;
        Ok(Self {
            product_metric: metric,
            ..self.clone()
        })
    }

    pub fn product_metric(&self) -> ProductMetric {
        self.product_metric
    }

    pub(super) fn pair_work(&self, backward: bool) -> CausalLmResult<usize> {
        let d = self.config.dimension;
        match self.product_metric {
            ProductMetric::Poincare => Ok(d),
            // The high-precision near-coincidence pullback can cost D^2.
            ProductMetric::FisherRao if !backward => Ok(d),
            ProductMetric::FisherRao => product(&[d, d], 16 * MAX_VALUES, "Fisher-Rao pair work"),
            // Complex wedges are quadratic even in an inference-only row.
            ProductMetric::ComplexProjective => {
                product(&[d, d], 16 * MAX_VALUES, "projective pair work")
            }
        }
    }

    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(in crate::causal_lm) fn take_training_columns() -> [usize; 2] {
        TRAIN_COLUMNS.take()
    }

    pub(super) fn product_scores(
        &self,
        spec: crate::query_mixture::QuerywiseMixtureSpec,
        coords: &[f32],
        train: bool,
    ) -> CausalLmResult<FactorTape> {
        #[cfg(all(test, not(target_arch = "wasm32")))]
        if train {
            let mut counts = TRAIN_COLUMNS.get();
            // Only the left factor owns a policy.
            counts[usize::from(self.policy.is_none())] += 1;
            TRAIN_COLUMNS.set(counts);
        }
        let [b, h, q, s, _] = spec.shape();
        let shape = [b, s, self.config.dimension];
        match (self.product_metric, train) {
            (ProductMetric::FisherRao, true) => {
                Ok(FactorTape::FisherRao(FisherRaoBiasForward::new(
                    FisherRaoBiasSpec::new(shape, h)?,
                    coords,
                    &self.raw_gain,
                )?))
            }
            (ProductMetric::ComplexProjective, true) => {
                Ok(FactorTape::ComplexProjective(ProjectiveBiasForward::new(
                    ProjectiveBiasSpec::new(shape, h)?,
                    coords,
                    &self.raw_gain,
                )?))
            }
            _ => {
                let mut rows = vec![0.; spec.len() / 2];
                self.distance_rows(shape, q, coords, &self.raw_gain, &mut rows)?;
                Ok(FactorTape::Rows(rows))
            }
        }
    }

    pub(super) fn distance_rows(
        &self,
        shape: [usize; 3],
        queries: usize,
        coords: &[f32],
        gains: &[f32],
        rows: &mut [f32],
    ) -> CausalLmResult<()> {
        match self.product_metric {
            ProductMetric::Poincare => {
                poincare_rows(shape, queries, self.config.curvature, coords, gains, rows)?
            }
            ProductMetric::FisherRao => fisher_rao_rows(shape, queries, coords, gains, rows)?,
            ProductMetric::ComplexProjective => {
                projective_rows(shape, queries, coords, gains, rows)?
            }
        }
        Ok(())
    }

    pub(super) fn product_pullback(
        &self,
        shape: [usize; 2],
        coords: &[f32],
        column: usize,
        seed: &[f32],
        scratch: &mut [f32],
        tape: &FactorTape,
    ) -> CausalLmResult<MetricPairVjp> {
        let (pairs, remainder) = seed.as_chunks::<2>();
        if column >= 2 || !remainder.is_empty() || pairs.len() != scratch.len() {
            return Err("invalid product gradient column or shape".into());
        }
        for (dst, src) in scratch.iter_mut().zip(pairs) {
            *dst = src[column];
        }
        let (coordinates, raw_gain) = match (self.product_metric, tape) {
            (ProductMetric::Poincare, FactorTape::Rows(_)) => {
                let ball = PoincareBiasSpec::new(
                    [shape[0], shape[1], self.config.dimension],
                    self.model.config.heads,
                    self.config.curvature,
                )?;
                return Ok(poincare_vjp(ball, coords, &self.raw_gain, scratch)?);
            }
            (ProductMetric::FisherRao, FactorTape::FisherRao(t)) => {
                let v = t.backward(scratch)?;
                (v.coordinates, v.raw_gain)
            }
            (ProductMetric::ComplexProjective, FactorTape::ComplexProjective(t)) => {
                let v = t.backward(scratch)?;
                (v.coordinates, v.raw_gain)
            }
            _ => return Err("mismatched product metric tape".into()),
        };
        // Only the shared ball encoder adds a curvature term for these factors.
        Ok(MetricPairVjp {
            coordinates,
            raw_gain,
            curvature: 0.,
        })
    }
}

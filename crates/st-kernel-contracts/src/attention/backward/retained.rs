// SPDX-License-Identifier: AGPL-3.0-or-later
//! Rare boundary fallback. A softmax mass can fit f64 while its square
//! vanishes. Reconstruct the derivative from the individual finite masses
//! on an unresolved midpoint, not from already rounded products.
use num_rational::BigRational;
use std::cell::OnceCell;

#[cfg(test)]
thread_local! {
    static RAW_DOTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(super) fn ratio(x: impl Into<f64>) -> BigRational {
    BigRational::from_float(x.into()).expect("validated finite attention input")
}

pub(super) struct RawRow<'a> {
    masses: &'a [f64],
    seed: &'a [f32],
    values: &'a [f32],
    moments: OnceCell<(BigRational, BigRational)>,
    slots: Vec<OnceCell<BigRational>>,
}

impl<'a> RawRow<'a> {
    pub(super) fn new(
        masses: &'a [f64],
        seed: &'a [f32],
        values: &'a [f32],
    ) -> Result<Self, super::AttentionError> {
        Ok(Self {
            masses,
            seed,
            values,
            moments: OnceCell::new(),
            // Only a retained row owns slots. The normal path never
            // allocates them, and no query-by-key cache survives this row.
            slots: super::rows::zeros(masses.len())?,
        })
    }

    fn dot(&self, k: usize) -> BigRational {
        #[cfg(test)]
        RAW_DOTS.with(|calls| calls.set(calls.get() + 1));
        let start = k * self.seed.len();
        self.seed
            .iter()
            .zip(&self.values[start..])
            .map(|(&g, &v)| ratio(f64::from(g) * f64::from(v)))
            .sum()
    }

    fn moments(&self) -> &(BigRational, BigRational) {
        self.moments.get_or_init(|| {
            let z: BigRational = self.masses.iter().copied().map(ratio).sum();
            let weighted: BigRational = self
                .masses
                .iter()
                .enumerate()
                .map(|(k, &mass)| ratio(mass) * self.dot(k))
                .sum();
            let center = weighted / &z;
            (z, center)
        })
    }

    pub(super) fn slot(&self, k: usize) -> BigRational {
        // Every dQ/dK coordinate may request the same exact derivative.
        // Reconstructing its width-D dot for every coordinate costs O(D^2).
        self.slots[k]
            .get_or_init(|| {
                let (z, center) = self.moments();
                ratio(self.masses[k]) * (self.dot(k) - center) / z
            })
            .clone()
    }

    pub(super) fn value(&self, k: usize, i: usize) -> BigRational {
        ratio(self.masses[k]) * ratio(self.seed[i]) / &self.moments().0
    }

    pub(super) fn contract(&self, coefficient: impl Fn(usize) -> f32) -> BigRational {
        (0..self.masses.len())
            .map(|k| self.slot(k) * ratio(coefficient(k)))
            .sum()
    }
}

#[test]
fn partial_key_replay_reuses_retained_dots() {
    use crate::attention::{attention_key_lag_vjp_reference, AttentionMask, AttentionSpec};
    let count = |d: usize, lag| {
        let kv = [1, 1, 3, d];
        let spec = AttentionSpec::new(
            &[1, 1, 1, d],
            &kv,
            &kv,
            1.,
            AttentionMask::Causal { query_offset: 2 },
        )
        .unwrap();
        let q = vec![1.; d];
        let x = vec![1.; 3 * d];
        RAW_DOTS.with(|calls| calls.set(0));
        let g = attention_key_lag_vjp_reference(
            spec,
            &q,
            &x,
            &x,
            None,
            Some(&[0., 0., -128.]),
            &q,
            lag,
        )
        .unwrap();
        assert!(g.query.iter().chain(&g.key).all(|v| v.to_bits() == 0));
        assert_eq!(g.pair_bias.unwrap(), [0., 0., 0.]);
        RAW_DOTS.with(|calls| calls.get())
    };
    for lag in [1, 0] {
        let calls = [count(8, lag), count(64, lag)];
        assert!(calls.iter().all(|&n| n <= 12), "lag {lag}: {calls:?}");
    }
}

#[test]
fn shared_key_replay_is_linear_in_width() {
    use crate::attention::{attention_key_lag_vjp_reference, AttentionMask, AttentionSpec};
    for d in [8, 64] {
        let kv = [1, 1, 2, d];
        let spec = AttentionSpec::new(
            &[1, 1, 1, d],
            &kv,
            &kv,
            1.,
            AttentionMask::Causal { query_offset: 1 },
        )
        .unwrap();
        let q = vec![1.; d];
        let x = vec![1.; 2 * d];
        RAW_DOTS.with(|calls| calls.set(0));
        let g = attention_key_lag_vjp_reference(spec, &q, &x, &x, None, Some(&[0., -128.]), &q, 1)
            .unwrap();
        assert!(g.query.iter().chain(&g.key).all(|v| v.to_bits() == 0));
        assert_eq!(&g.value[..d], &q);
        assert_eq!(g.pair_bias.unwrap(), [0., 0.]);
        // Two dots to center the row and at most one per pair derivative.
        let dots = RAW_DOTS.with(|calls| calls.get());
        assert!(dots <= 4, "{dots} retained dots for width {d}");
    }
}

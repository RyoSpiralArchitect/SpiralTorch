// SPDX-License-Identifier: AGPL-3.0-or-later
//! Shared K/V/bias reductions. Keep the common case small; revisit only
//! cancellation-sensitive output lanes with expanded products and quotients.
use super::{finite, rounding, AttentionError, Ratios, ScoreDerivative, ScorePullback, Sum};

#[derive(Default)]
pub(super) struct Acc {
    sum: f64,
    tail: f64,
    magnitude: f64,
}

impl Acc {
    pub(super) fn add_score(&mut self, term: f64, retained: bool) {
        self.add(term);
        // A retained row can lose an entire signed numerator before the
        // scale and query multipliers. Force the sign replay for tiny totals
        // without changing the actual sum, including after lag contraction.
        if retained && term.abs() < 1e-57 {
            self.magnitude = self.magnitude.max(1e-48);
        }
    }

    pub(super) fn add_value(&mut self, mass: f64, probability: f64, seed: f32) {
        let product = probability * f64::from(seed);
        self.add(product);
        if mass > 0.
            && seed != 0.
            && (probability.abs() < f64::MIN_POSITIVE || product.abs() < f64::MIN_POSITIVE)
        {
            // Scaling can make a rounded subnormal probability look normal.
            // Screen both operations, including when either rounded to zero.
            self.magnitude = self.magnitude.max(1e-48);
        }
    }
}

impl Acc {
    pub(super) fn add(&mut self, term: f64) {
        let sum = self.sum + term;
        self.tail += if self.sum.abs() >= term.abs() {
            (self.sum - sum) + term
        } else {
            (term - sum) + self.sum
        };
        self.sum = sum;
        self.magnitude += term.abs();
    }

    fn needs_refinement(&self) -> bool {
        // Screen for f64 errors that could be visible at f32 scale. This is
        // not a claim of correctly rounded softmax or transcendental terms.
        if self.magnitude == 0. {
            return false;
        }
        let value = (self.sum + self.tail).abs();
        let guard = self.magnitude * (64. * f64::EPSILON);
        if value <= guard / f64::from(f32::EPSILON) {
            return true;
        }
        // A small residual also matters *without* cancellation when the
        // rounded value sits on an f32 midpoint (including MAX/overflow).
        rounding::near_boundary(value, guard)
    }
}

pub(super) fn zeros<T: Default>(len: usize) -> Result<Vec<T>, AttentionError> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| AttentionError::Overflow)?;
    out.resize_with(len, T::default);
    Ok(out)
}

pub(super) fn check_workspace(
    keys: usize,
    dim: usize,
    kv: usize,
    active: bool,
    byte_limit: usize,
) -> Result<(), AttentionError> {
    // Check byte counts, not just element counts. On wasm32 an f32 input
    // slice can fit while a same-length accumulation buffer exceeds isize.
    if kv > byte_limit / size_of::<Acc>()
        || (active && (keys > byte_limit / size_of::<f64>() || dim > byte_limit / size_of::<Sum>()))
    {
        return Err(AttentionError::Overflow);
    }
    Ok(())
}

pub(super) fn narrow(values: Vec<Acc>) -> Result<Vec<f32>, AttentionError> {
    values
        .into_iter()
        .map(|v| finite(if v.tail == 0. { v.sum } else { v.sum + v.tail } as f32))
        .collect()
}

// Only flagged lanes allocate an expansion. Their indices are already sorted.
struct Corrections(Vec<(usize, Ratios)>);

impl Corrections {
    fn new(raw: &[Acc]) -> Result<Self, AttentionError> {
        let mut lanes = Vec::new();
        for (i, v) in raw.iter().enumerate() {
            if v.needs_refinement() {
                lanes.try_reserve(1).map_err(|_| AttentionError::Overflow)?;
                lanes.push((i, Ratios::default()));
            }
        }
        Ok(Self(lanes))
    }

    fn prepare(&mut self) -> bool {
        let mut replay = false;
        for (_, sum) in &mut self.0 {
            replay |= sum.prepare();
        }
        replay
    }

    fn row(
        &mut self,
        start: usize,
        width: usize,
        replay: bool,
    ) -> impl Iterator<Item = (usize, &mut Ratios)> {
        let first = self.0.partition_point(|(i, _)| *i < start);
        self.0[first..]
            .iter_mut()
            .take_while(move |(i, _)| *i < start + width)
            .filter(move |(_, s)| !replay || s.replaying())
            .map(move |(i, s)| (*i - start, s))
    }

    fn commit(self, raw: &mut [Acc]) -> Result<(), AttentionError> {
        for (i, s) in self.0 {
            raw[i].sum = f64::from(finite(s.finish()?)?);
            raw[i].tail = 0.;
        }
        Ok(())
    }
}

pub(super) fn refine(
    scores: ScorePullback<'_>,
    dk: &mut [Acc],
    dv: &mut [Acc],
    dz: &mut [Acc],
) -> Result<(), AttentionError> {
    let mut k = Corrections::new(dk)?;
    let mut v = Corrections::new(dv)?;
    let mut z = Corrections::new(dz)?;
    if k.0.is_empty() && v.0.is_empty() && z.0.is_empty() {
        return Ok(());
    }
    let d = scores.spec.head_dim();
    let mut product = Sum::default();
    let mut scaled = Sum::default();
    let mut repeated = Sum::default();
    let mut budget = rounding::ReplayBudget::default();
    // Replay the pure score algebra only. The caller's route callback must
    // not run twice and no quadratic table of expanded ds is retained.
    let mut pass = |k: &mut Corrections, v: &mut Corrections, z: &mut Corrections, replay| {
        scores.visit::<true>(|s: ScoreDerivative<'_>| {
            let source = s.key_row - s.slot.min(scores.lag);
            let shared = !s.one_source && scores.lag != 0 && s.slot <= scores.lag;
            if shared {
                repeated.add_scaled(s.numerator, 1.);
            }
            if !s.one_source && (!shared || s.slot == scores.lag) {
                // Match the source-key reduction and zero shortcut of the ordinary VJP.
                let numerator = if shared { &repeated } else { s.numerator };
                for (i, out) in k.row(source * d, d, replay) {
                    product.clear();
                    product.add_scaled(numerator, f64::from(scores.query[s.row * d + i]));
                    scaled.clear();
                    scaled.add_scaled(&product, f64::from(scores.spec.scale()));
                    out.add(&mut budget, &scaled, s.square, s.raw, |raw| {
                        let ds = if shared {
                            (0..=s.slot).map(|slot| raw.slot(slot)).sum()
                        } else {
                            raw.slot(s.slot)
                        };
                        ds * super::retained::ratio(scores.query[s.row * d + i])
                            * super::retained::ratio(scores.spec.scale())
                    })?;
                }
                if shared {
                    repeated.clear();
                }
            }
            for (i, out) in v.row(s.key_row * d, d, replay) {
                product.clear();
                product.product(s.mass, f64::from(scores.upstream[s.row * d + i]));
                out.add(&mut budget, &product, s.normalizer, s.raw, |raw| {
                    raw.value(s.slot, i)
                })?;
            }
            for (_, out) in z.row(s.key_row, 1, replay) {
                out.add(&mut budget, s.numerator, s.square, s.raw, |raw| {
                    raw.slot(s.slot)
                })?;
            }
            Ok(())
        })
    };
    pass(&mut k, &mut v, &mut z, false)?;
    if k.prepare() | v.prepare() | z.prepare() {
        pass(&mut k, &mut v, &mut z, true)?;
    }
    k.commit(dk)?;
    v.commit(dv)?;
    z.commit(dz)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preflight_wasm_accumulators_by_bytes_before_allocation() {
        let max = i32::MAX as usize;
        assert_eq!(
            check_workspace(4096, 32768, 4096 * 32768, true, max),
            Err(AttentionError::Overflow)
        );
        let limit = max / size_of::<Acc>();
        assert!(check_workspace(1, 1, limit, true, max).is_ok());
        assert_eq!(
            check_workspace(1, 1, limit + 1, true, max),
            Err(AttentionError::Overflow)
        );
        assert!(check_workspace(usize::MAX, usize::MAX, 0, false, max).is_ok());
    }
}

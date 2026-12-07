//! Compare two sparse directions against the same full vocabulary without rescanning it for every tick.
use super::{CausalLmProjectedContinuationMode as Mode, CausalLmResult};
use crate::causal_lm::{span_crossover::shifted, sum::Sum};

#[derive(Clone, Copy)]
pub(crate) struct ContinuationKnob {
    pub(crate) mode: Mode,
    pub(crate) ticks: u16,
    pub(crate) delimiter: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ContinuationBasis([(usize, f64); 2]);

impl ContinuationBasis {
    pub(crate) fn addressed(
        next: [Option<usize>; 2],
        trust: f64,
        left: impl FnOnce() -> CausalLmResult<f64>,
    ) -> CausalLmResult<Self> {
        if !(0. ..=1.).contains(&trust) {
            return Err("invalid continuation trust".into());
        }
        let mut out = Self::default();
        if trust == 0. || next == [None, None] {
            return Ok(out);
        }
        if next[0] == next[1] {
            out.0[0] = (next[0].unwrap(), trust);
        } else {
            let p = left()?;
            if !(0. ..=1.).contains(&p) {
                return Err("invalid continuation address".into());
            }
            for (slot, (id, w)) in out.0.iter_mut().zip(next.into_iter().zip([p, 1. - p])) {
                if let Some(id) = id {
                    *slot = (id, w * trust);
                }
            }
        }
        Ok(out)
    }
    pub(crate) fn columns(self) -> impl Iterator<Item = (usize, f64)> {
        self.0.into_iter().filter(|&(_, w)| w > 0.)
    }
    fn deltas(self, knob: ContinuationKnob) -> [(usize, f64); 2] {
        match knob.mode {
            Mode::BoostSuccessor => self.0,
            Mode::DeferDelimiter => [(knob.delimiter, -(self.0[0].1 + self.0[1].1)), (0, 0.)],
        }
    }
    pub(crate) fn apply(
        self,
        z: &mut [f32],
        knob: ContinuationKnob,
        strength: f64,
    ) -> CausalLmResult<()> {
        for (i, w) in self.deltas(knob) {
            if w != 0. && knob.ticks != 0 && strength != 0. {
                let v = z
                    .get_mut(i)
                    .ok_or("invalid projected continuation column")?;
                *v = shifted(*v, f64::from(knob.ticks) / 1024. * strength, w);
                if !v.is_finite() {
                    return Err("nonfinite projected continuation logit".into());
                }
            }
        }
        Ok(())
    }
}

/// Keep the highest fixed logit separate from its tail. Subtracting dominant
/// moving probabilities from 1 would erase tiny alternatives when EOS is suppressed.
pub(crate) struct ProgressPartition {
    moving: Vec<(usize, f32)>,
    fixed: Option<(f64, f64)>,
    target: usize,
    target_logit: f32,
    basis: ContinuationBasis,
    delimiter: usize,
}
impl ProgressPartition {
    pub(crate) fn capture(
        z: &[f32],
        target: usize,
        delimiter: usize,
        basis: ContinuationBasis,
    ) -> CausalLmResult<Self> {
        if target >= z.len() || delimiter >= z.len() {
            return Err("invalid continuation target/stop".into());
        }
        let mut moving = vec![(delimiter, z[delimiter])];
        for (id, _) in basis.columns() {
            if id >= z.len() || moving.iter().any(|&(i, _)| i == id) {
                return Err("invalid continuation support".into());
            }
            moving.push((id, z[id]));
        }
        let fixed_id = |i: usize| !moving.iter().any(|&(k, _)| k == i);
        let mut best: Option<usize> = None;
        for (i, &v) in z.iter().enumerate() {
            if !v.is_finite() {
                return Err("nonfinite continuation parent row".into());
            }
            if fixed_id(i) && best.is_none_or(|b| v > z[b]) {
                best = Some(i);
            }
        }
        let fixed = best.map(|b| {
            let high = f64::from(z[b]);
            let mut tail = Sum::default();
            for (i, &v) in z.iter().enumerate() {
                if i != b && fixed_id(i) {
                    tail.add(libm::exp(f64::from(v) - high));
                }
            }
            (high, tail.value())
        });
        Ok(Self {
            moving,
            fixed,
            target,
            target_logit: z[target],
            basis,
            delimiter,
        })
    }
    pub(crate) fn nll(&self, mode: Mode, ticks: u16) -> CausalLmResult<f64> {
        let knob = ContinuationKnob {
            mode,
            ticks,
            delimiter: self.delimiter,
        };
        let deltas = self.basis.deltas(knob);
        let mut values = [0.; 3];
        let mut top = self.fixed.map_or(f64::NEG_INFINITY, |p| p.0);
        let mut winner = None;
        let mut target = f64::from(self.target_logit);
        for (k, &(id, base)) in self.moving.iter().enumerate() {
            let w = deltas
                .iter()
                .find(|&&(i, w)| i == id && w != 0.)
                .map_or(0., |v| v.1);
            let v = if w == 0. || ticks == 0 {
                base
            } else {
                shifted(base, f64::from(ticks) / 1024., w)
            };
            if !v.is_finite() {
                return Err("nonfinite continuation candidate".into());
            }
            let v = f64::from(v);
            values[k] = v;
            if id == self.target {
                target = v;
            }
            if v > top {
                top = v;
                winner = Some(k);
            }
        }
        let mut tail = Sum::default();
        if let Some((high, rest)) = self.fixed {
            if winner.is_some() {
                let s = libm::exp(high - top);
                tail.add(s);
                tail.add(s * rest);
            } else {
                tail.add(rest);
            }
        }
        for (k, &v) in values[..self.moving.len()].iter().enumerate() {
            if Some(k) != winner {
                tail.add(libm::exp(v - top));
            }
        }
        Ok((top - target) + libm::log1p(tail.value()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ambiguous_and_rejected_branches_do_not_renormalize_or_receive_extra_credit() {
        let cols = |x: ContinuationBasis| x.columns().collect::<Vec<_>>();
        let w = |ids| ContinuationBasis::addressed(ids, 0.5, || Ok(0.25)).unwrap();
        assert_eq!(cols(w([Some(8), None])), [(8, 0.125)]);
        assert_eq!(cols(w([None, Some(8)])), [(8, 0.375)]);
        assert_eq!(cols(w([Some(7), Some(8)])), [(7, 0.125), (8, 0.375)]);
        assert_eq!(
            cols(ContinuationBasis::addressed([Some(7); 2], 0.5, || panic!()).unwrap()),
            [(7, 0.5)]
        );
        assert!(
            cols(ContinuationBasis::addressed([Some(7), Some(8)], 0., || panic!()).unwrap())
                .is_empty()
        );
        assert!(ContinuationBasis::addressed([Some(7), None], 1., || Ok(f64::NAN)).is_err());
    }
    #[test]
    fn compact_grid_matches_dense_softmax_even_at_dominant_and_tied_columns() {
        let cases: &[&[f32]] = &[
            &[42., 0., -80., -90.],
            &[0., 30., -60., -60.],
            &[0., 0., 15., -20.],
            &[3., 3., 3.],
            &[0., -120., -120., 0.],
        ];
        for &z in cases {
            for target in 0..z.len() {
                let b = ContinuationBasis::addressed([Some(1), Some(2)], 1., || Ok(0.75)).unwrap();
                let p = ProgressPartition::capture(z, target, 0, b).unwrap();
                for mode in Mode::ALL {
                    for ticks in [0, 1, 1024, 32768, u16::MAX] {
                        let mut row = z.to_vec();
                        b.apply(
                            &mut row,
                            ContinuationKnob {
                                mode,
                                ticks,
                                delimiter: 0,
                            },
                            1.,
                        )
                        .unwrap();
                        let top = (0..row.len())
                            .reduce(|a, c| if row[c] > row[a] { c } else { a })
                            .unwrap();
                        let high = f64::from(row[top]);
                        let mut sum = Sum::default();
                        for (i, &x) in row.iter().enumerate() {
                            if i != top {
                                sum.add(libm::exp(f64::from(x) - high));
                            }
                        }
                        let expected = (high - f64::from(row[target])) + libm::log1p(sum.value());
                        let actual = p.nll(mode, ticks).unwrap();
                        assert!(
                            (actual - expected).abs() <= 3e-15 * expected.abs(),
                            "{actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}

//! Reuse the fixed partition while its maximum remains the softmax reference.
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
    pub(crate) fn direction(self, mode: Mode, delimiter: usize) -> [(usize, f64); 2] {
        match mode {
            Mode::BoostSuccessor => self.0,
            Mode::DeferDelimiter => [(delimiter, -(self.0[0].1 + self.0[1].1)), (0, 0.)],
        }
    }
    pub(crate) fn apply(
        self,
        z: &mut [f32],
        knob: ContinuationKnob,
        strength: f64,
    ) -> CausalLmResult<()> {
        for (i, w) in self.direction(knob.mode, knob.delimiter) {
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
pub(crate) struct ProgressPartition<'a> {
    logits: &'a [f32],
    moving: Vec<(usize, f32, f64)>,
    fixed: Option<(usize, f64, Sum)>,
    target: usize,
    parent_terms: [f64; 3],
}
impl<'a> ProgressPartition<'a> {
    pub(crate) fn capture(
        z: &'a [f32],
        target: usize,
        delimiter: usize,
        basis: ContinuationBasis,
        mode: Mode,
        parent_terms: [f64; 3],
    ) -> CausalLmResult<Self> {
        if target >= z.len() || delimiter >= z.len() {
            return Err("invalid continuation target/stop".into());
        }
        let mut previous = None;
        for (id, _) in basis.columns() {
            if id == delimiter || id >= z.len() || previous == Some(id) {
                return Err("invalid continuation support".into());
            }
            previous = Some(id);
        }
        // In particular, a deferred delimiter has no moving successor column.
        let mut moving: Vec<_> = basis
            .direction(mode, delimiter)
            .into_iter()
            .filter(|&(_, w)| w != 0.)
            .map(|(id, w)| (id, z[id], w))
            .collect();
        moving.sort_unstable_by_key(|&(id, _, _)| id);
        let fixed_id = |i: usize| !moving.iter().any(|&(k, _, _)| k == i);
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
            (b, high, tail)
        });
        Ok(Self {
            moving,
            fixed,
            target,
            logits: z,
            parent_terms,
        })
    }
    pub(crate) fn terms(&self, ticks: u16) -> CausalLmResult<[f64; 4]> {
        let mut changes = [(usize::MAX, 0., 0.); 2];
        let mut values = [0.; 2];
        let (mut best_id, mut top, _) =
            self.fixed
                .unwrap_or((usize::MAX, f64::NEG_INFINITY, Sum::default()));
        let mut winner = None;
        let mut target = f64::from(self.logits[self.target]);
        let mut changed = false;
        for (k, &(id, base, w)) in self.moving.iter().enumerate() {
            let v = shifted(base, f64::from(ticks) / 1024., w);
            if !v.is_finite() {
                return Err("nonfinite continuation candidate".into());
            }
            changes[k] = (id, base, v);
            changed |= v != base;
            let v = f64::from(v);
            values[k] = v;
            if id == self.target {
                target = v;
            }
            if v > top || (v == top && id < best_id) {
                best_id = id;
                top = v;
                winner = Some(k);
            }
        }
        // A nonzero continuous direction may leave every served binary32 logit unchanged.
        // Use the very same dense reduction as tick zero, not a regrouped approximation.
        if !changed {
            let [a, b, c] = self.parent_terms;
            return Ok([a, b, c, 0.]);
        }
        let mut tail = Sum::default();
        if winner.is_some() {
            // Rescaling an already reduced fixed tail can reverse a loss comparison
            // at underflow. Use the serving row's center and vocabulary order.
            let mut k = 0;
            for (i, &base) in self.logits.iter().enumerate() {
                let v = if self.moving.get(k).is_some_and(|&(id, _, _)| id == i) {
                    k += 1;
                    values[k - 1]
                } else {
                    f64::from(base)
                };
                if i != best_id {
                    tail.add(libm::exp(v - top));
                }
            }
        } else {
            tail = self.fixed.expect("the maximum is a fixed column").2;
            for &v in &values[..self.moving.len()] {
                tail.add(libm::exp(v - top));
            }
        }
        Ok(crate::causal_lm::span_response_route::projected_loss(
            self.logits,
            self.target,
            &changes[..self.moving.len()],
            self.parent_terms,
            [top, -target, libm::log1p(tail.value())],
        ))
    }

    #[cfg(test)]
    fn nll(&self, ticks: u16) -> CausalLmResult<f64> {
        let [max, neg, partition, correction] = self.terms(ticks)?;
        Ok((max + neg) + partition + correction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_terms(row: &[f32], target: usize) -> [f64; 3] {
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
        [high, -f64::from(row[target]), libm::log1p(sum.value())]
    }
    fn dense_nll(row: &[f32], target: usize) -> f64 {
        let [a, b, c] = dense_terms(row, target);
        (a + b) + c
    }

    #[test]
    fn tiny_successor_gain_keeps_the_last_dense_subnormal_step() {
        let h = 2_f32.powi(-17);
        let mut row = [-745.13324_f32, -3. * h];
        let mode = Mode::BoostSuccessor;
        let basis =
            ContinuationBasis::addressed([Some(1); 2], 1. / 128., || unreachable!()).unwrap();
        let base = dense_terms(&row, 1);
        let p = ProgressPartition::capture(&row, 1, 0, basis, mode, base).unwrap();
        let actual = p.nll(1).unwrap();
        row[1] += h;
        let candidate = dense_nll(&row, 1);
        assert_eq!((base[2].to_bits(), candidate.to_bits()), (1, 0));
        assert_eq!(actual.to_bits(), candidate.to_bits());
    }

    #[test]
    fn small_successor_gain_cannot_hide_a_larger_rival_gain() {
        let h = 2_f32.powi(-59);
        let z = [0., -5. * h, -5. * h];
        let basis =
            ContinuationBasis::addressed([Some(1), Some(2)], 2_f64.powi(-46), || Ok(0.25)).unwrap();
        let base = dense_terms(&z, 1);
        let p = ProgressPartition::capture(&z, 1, 0, basis, Mode::BoostSuccessor, base).unwrap();
        let shifted = p.terms(1).unwrap();
        let mut parent = crate::causal_lm::context::AnswerCost::default();
        let mut trial = parent.clone();
        parent.add_token(1, base);
        trial.add_token(1, shifted);
        assert!(trial.compare(&parent).is_gt());
        assert_eq!(trial.answer_mean(1), parent.answer_mean(1));
        assert!((shifted[3] / f64::from(h) - 2. / 3.).abs() < 1e-14);
    }
    #[test]
    fn suppressing_a_correct_delimiter_cannot_improve_a_subnormal_loss() {
        let mut row = [
            0., -744.25, -745.125, -745.125, -745.125, -745.125, -745.125, -745.25,
        ];
        let mode = Mode::DeferDelimiter;
        let basis = ContinuationBasis::addressed([Some(1); 2], 1., || unreachable!()).unwrap();
        let parent = dense_nll(&row, 0);
        let part = ProgressPartition::capture(&row, 0, 0, basis, mode, [0., 0., parent]).unwrap();
        let actual = part.nll(128).unwrap();
        row[0] = -0.125;
        let reference = dense_nll(&row, 0);
        assert_eq!((parent.to_bits(), reference.to_bits()), (6, 7));
        assert_eq!(actual.to_bits(), reference.to_bits());
    }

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
                let parent = dense_terms(z, target);
                for mode in Mode::ALL {
                    let p = ProgressPartition::capture(z, target, 0, b, mode, parent).unwrap();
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
                        let expected = dense_nll(&row, target);
                        let actual = p.nll(ticks).unwrap();
                        assert!(
                            (actual - expected).abs() <= 3e-15 * expected.abs(),
                            "{actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rounded_no_op_and_zero_mass_tie_the_dense_parent_bit_for_bit() {
        let z = [-64., 64., 0., -2_f32.powi(-47)];
        let parent = dense_nll(&z, 1);
        assert!(parent > 0.);
        for (mode, id, mass) in [
            (Mode::DeferDelimiter, 1, 1. / 1024.),
            (Mode::DeferDelimiter, 2, 1. / 1024.),
            (Mode::BoostSuccessor, 1, 1. / 1024.),
            (Mode::BoostSuccessor, 2, 0.),
            (Mode::DeferDelimiter, 2, 0.),
        ] {
            let b = ContinuationBasis::addressed([Some(id); 2], mass, || unreachable!()).unwrap();
            let p = ProgressPartition::capture(&z, 1, 0, b, mode, dense_terms(&z, 1)).unwrap();
            for ticks in [0, 1] {
                let mut served = z;
                b.apply(
                    &mut served,
                    ContinuationKnob {
                        mode,
                        ticks,
                        delimiter: 0,
                    },
                    1.,
                )
                .unwrap();
                assert_eq!(served.map(f32::to_bits), z.map(f32::to_bits));
                assert_eq!(p.nll(ticks).unwrap().to_bits(), parent.to_bits());
            }
            if mode == Mode::DeferDelimiter && mass != 0. {
                // Eight ticks really move the delimiter by one ulp. Its contribution
                // is too small to change this loss, irrespective of the inert ID.
                let mut served = z;
                served[0] = -64. - 2_f32.powi(-17);
                assert_ne!(served[0], z[0]);
                let expected = dense_nll(&served, 1);
                assert_eq!(expected.to_bits(), parent.to_bits());
                assert_eq!(p.nll(8).unwrap().to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn active_tick_has_the_softmax_direction_but_deferral_ignores_successor_identity() {
        let z = [0., 2., 0., 0.];
        let parent = dense_nll(&z, 1);
        let mass = 1. / 1024.;
        let step = 1. / 1024.;
        let mut deferrals = Vec::new();
        for id in [1, 2] {
            let b = ContinuationBasis::addressed([Some(id); 2], mass, || unreachable!()).unwrap();
            for mode in Mode::ALL {
                let (column, w) = match mode {
                    Mode::DeferDelimiter => (0, -mass),
                    Mode::BoostSuccessor => (id, mass),
                };
                let mut dense = z;
                dense[column] = (f64::from(z[column]) + step * w) as f32;
                // Here the actual logit increment is exactly representable.
                assert_eq!(f64::from(dense[column]) - f64::from(z[column]), step * w);
                let p = ProgressPartition::capture(&z, 1, 0, b, mode, dense_terms(&z, 1)).unwrap();
                let actual = p.nll(1).unwrap();
                let expected = dense_nll(&dense, 1);
                assert!((actual - expected).abs() <= 3e-15 * expected);
                let prob = libm::exp(f64::from(z[column])) / (3. + libm::exp(2.));
                let slope = w * (prob - if column == 1 { 1. } else { 0. });
                assert_eq!(actual < parent, slope < 0.);
                // For a single softmax column, curvature is w^2 p(1-p) <= w^2 / 4.
                assert!(((actual - parent) / step - slope).abs() <= step * w * w / 8. + 2e-12);
                if mode == Mode::DeferDelimiter {
                    deferrals.push(actual.to_bits());
                }
            }
        }
        assert_eq!(deferrals[0], deferrals[1]);
    }
}

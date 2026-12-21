// SPDX-License-Identifier: AGPL-3.0-or-later
//! Optional lift of the item union, not the within-union assignment.
use super::*;
mod feedback;
mod response;

const CAP: f64 = 8.;

// Difference of the two leading items' probabilities conditioned on just
// those two items. Each mass includes both aliases. A tie gives no lift.
fn confidence(pairs: &[[usize; 2]], row: &[f32]) -> f64 {
    let (mut first, mut second) = (0., 0.);
    for p in pair_masses(pairs, row) {
        if p > first {
            second = first;
            first = p;
        } else if p > second {
            second = p;
        }
    }
    (first - second) / (first + second)
}

fn lift(row: &mut [f32], ids: &[usize], shift: f64) -> CausalLmResult<()> {
    if shift != 0. {
        for &id in ids {
            let z = f64::from(row[id]);
            let moved = (z + shift) as f32;
            if !moved.is_finite() || (f64::from(moved) - z - shift).abs() > 1e-5 {
                return Err("cannot represent item mass shift in f32".into());
            }
            row[id] = moved;
        }
    }
    Ok(())
}

// For an outside winner the largest lifted item must stay strictly below
// it, including after rounding. Search positive f32 bit patterns in order.
// If an item already wins, keep the full winner-set check after fitting.
fn limit_gain(cap: f32, item_peak: f32, peak: f32, x: f64) -> f32 {
    let safe = |g: f32| ((f64::from(item_peak) + f64::from(g) * x) as f32) < peak;
    if item_peak >= peak || safe(cap) {
        return cap;
    }
    let (mut lo, mut hi) = (0, cap.to_bits());
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if safe(f32::from_bits(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f32::from_bits(lo)
}

impl QueryBindingReadout {
    pub(in crate::causal_lm::query_geometry::blend) fn apply_item_mass(
        &self,
        logits: &mut Tensor,
        matches: Option<&[f32]>,
    ) -> CausalLmResult<()> {
        let (rows, cols) = logits.shape();
        if self.uses_cue_match() != matches.is_some() || matches.is_some_and(|m| m.len() != rows) {
            return Err("cue scores do not match binding readout".into());
        }
        let pairs = self.pairs().as_chunks::<2>().0;
        for (r, row) in logits.data_mut().chunks_exact_mut(cols).enumerate() {
            let x = response::warp(confidence(pairs, row), self.item_mass_mix());
            let signal = x * matches.map_or(1., |values| f64::from(values[r]));
            let shift = f64::from(self.item_mass_gain()) * signal;
            lift(row, self.pairs(), shift)?;
        }
        Ok(())
    }

    pub(in crate::causal_lm::query_geometry::blend) fn fit_item_mass_response(
        &self,
        logits: &Tensor,
        targets: &[usize],
        selected: &[bool],
        matches: Option<&[f32]>,
        guarded: bool,
        adaptive: bool,
    ) -> CausalLmResult<(f32, f32)> {
        response::select(
            logits.data(),
            targets,
            self.pairs(),
            selected,
            matches,
            guarded,
            adaptive,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fit(
        rows: &[f32],
        targets: &[usize],
        ids: &[usize],
        selected: &[bool],
        matches: Option<&[f32]>,
        guarded: bool,
    ) -> CausalLmResult<f32> {
        response::select(rows, targets, ids, selected, matches, guarded, false).map(|p| p.0)
    }

    const IDS: [usize; 4] = [0, 1, 2, 3];
    const MASK: [bool; 5] = [true, true, true, true, false];

    #[test]
    fn lift_only_changes_union_odds_and_uses_both_aliases() -> CausalLmResult<()> {
        let pairs = [[0, 1], [2, 3]];
        let mut row = [-2., 2., 0., 0., 4.];
        let conf = confidence(&pairs, &row);
        assert!(conf > 0.5);
        assert_eq!(confidence(&[[3, 2], [1, 0]], &row), conf);
        assert_eq!(confidence(&pairs, &[2., -2., -2., 2., 7.]), 0.);
        lift(&mut row, &IDS, 3.)?;
        assert_eq!(row, [1., 5., 3., 3., 4.]);
        assert_eq!(confidence(&pairs, &row), conf);
        assert!(lift(&mut [1e9; 5], &IDS, 1.).is_err());
        Ok(())
    }

    #[test]
    fn gate_beats_constant_on_separable_rows_and_stops_on_confounds() -> CausalLmResult<()> {
        let yes = [0., 0., -3., -3., 4.];
        let no = [0., 0., 0., 0., 4.];
        let fit_two =
            |a: [f32; 5], b: [f32; 5]| fit(&[a, b].concat(), &[0, 4], &IDS, &MASK, None, false);
        assert_eq!(fit_two(yes, no)?, 8.);
        assert_eq!(fit_two(no, yes)?, 0.);
        assert_eq!(fit_two(yes, yes)?, 0.);
        // A better aggregate loss cannot justify moving a negative's winner.
        assert_eq!(fit_two(yes, [0., 0., -0.25, -0.25, 0.1])?, 0.);
        let interior = fit_two(yes, [0., 0., -1., -1., 4.])?;
        assert!(interior > 0. && interior < 8.);
        Ok(())
    }

    #[test]
    fn constrained_gain_stops_before_a_rounded_tie() -> CausalLmResult<()> {
        let positive = [0., 0., -3., -3., 4.];
        let negative = [0., 0., -0.5, -0.5, 1.];
        let trial = |guard, scores: Option<&[f32]>| {
            fit(
                &[positive, negative].concat(),
                &[0, 4],
                &IDS,
                &MASK,
                scores,
                guard,
            )
        };
        assert_eq!(trial(false, None)?, 0.);
        let gain = trial(true, None)?;
        assert!(gain > 0. && gain < 8.);
        let x = confidence(IDS.as_chunks::<2>().0, &negative);
        let shifted = |gain| (f64::from(gain) * x) as f32;
        assert!(shifted(gain) < 1.);
        assert!(shifted(gain.next_up()) >= 1.);
        assert_eq!(trial(true, Some(&[1., 0.]))?, 8.);
        assert_eq!(trial(true, Some(&[0., 1.]))?, 0.);
        assert!(trial(true, Some(&[1.])).is_err());
        assert_eq!(limit_gain(8., 0., 1., 0.), 8.);
        Ok(())
    }
}

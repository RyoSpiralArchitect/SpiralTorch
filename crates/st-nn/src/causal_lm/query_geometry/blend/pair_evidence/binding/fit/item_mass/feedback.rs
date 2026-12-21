// SPDX-License-Identifier: AGPL-3.0-or-later
//! Feed the corrected item margin back into the single, bounded union lift.
use super::*;

fn interpolate([before, after]: [f64; 2], mix: f32) -> f64 {
    before + f64::from(mix) * (after - before)
}

impl QueryBindingReadout {
    // Capture both signals on unlifted logits. The original common shift
    // must not be added to a second, independently fitted one.
    pub(in crate::causal_lm::query_geometry::blend) fn record_mass_shifts(
        &self,
        logits: &mut Tensor,
        ids: &[usize],
        deltas: &[f32],
        matches: &[f32],
        response: Option<QueryCueResponse>,
    ) -> CausalLmResult<Vec<[f64; 2]>> {
        let (rows, cols) = logits.shape();
        let offset = self.record_item_offset();
        let expected = if offset.is_some() { rows } else { 0 };
        if matches.len() != rows || deltas.len() != expected {
            return Err("record mass feedback requires one score and contrast per row".into());
        }
        let pairs = self.pairs().as_chunks::<2>().0;
        let margin = |row: &[f32]| response::warp(confidence(pairs, row), self.item_mass_mix());
        let mut shifts: Vec<_> = logits
            .data()
            .chunks_exact(cols)
            .map(|row| [margin(row); 2])
            .collect();
        if let Some(offset) = offset {
            self.apply_record_contrast(logits, ids, offset, deltas, self.record_contrast_gain())?;
            for (row, shift) in logits.data().chunks_exact(cols).zip(&mut shifts) {
                shift[1] = margin(row);
            }
        }
        let gain = f64::from(self.item_mass_gain());
        for (shift, &score) in shifts.iter_mut().zip(matches) {
            let c = f64::from(score);
            *shift = match response {
                Some(kind) => kind.endpoints(*shift, gain, c, self.record_mass_mix()),
                None => shift.map(|x| gain * (x * c)),
            };
        }
        Ok(shifts)
    }

    pub(in crate::causal_lm::query_geometry::blend) fn apply_record_mix(
        &self,
        logits: &mut Tensor,
        shifts: &[[f64; 2]],
        mix: f32,
    ) -> CausalLmResult<()> {
        if logits.shape().0 != shifts.len() {
            return Err("expected one lift per row".into());
        }
        let cols = logits.shape().1;
        for (row, &shift) in logits.data_mut().chunks_exact_mut(cols).zip(shifts) {
            lift(row, self.pairs(), interpolate(shift, mix))?;
        }
        Ok(())
    }

    pub(in crate::causal_lm::query_geometry::blend) fn fit_record_mix(
        &self,
        logits: &Tensor,
        baseline: &Tensor,
        shifts: &[[f64; 2]],
        targets: &[usize],
        selected: &[bool],
    ) -> CausalLmResult<f32> {
        fit(
            logits.data(),
            baseline.data(),
            shifts,
            targets,
            self.pairs(),
            selected,
        )
    }
}

// As the interpolation changes, all item logits translate together.
// Bound either direction against the strongest *outside* token. A tie
// must not replace an originally unique correct winner.
fn limit(cap: f32, shift: [f64; 2], item: f32, outside: f32, inside: bool) -> f32 {
    let safe = |mix| {
        let z = (f64::from(item) + interpolate(shift, mix)) as f32;
        if inside {
            z > outside
        } else {
            z < outside
        }
    };
    if safe(cap) {
        return cap;
    }
    if !safe(0.) {
        return 0.;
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

fn fit(
    logits: &[f32],
    baseline: &[f32],
    shifts: &[[f64; 2]],
    targets: &[usize],
    ids: &[usize],
    selected: &[bool],
) -> CausalLmResult<f32> {
    let cols = selected.len();
    let rows = || {
        logits
            .chunks_exact(cols)
            .zip(baseline.chunks_exact(cols))
            .zip(shifts)
            .zip(targets)
    };
    let mut terms = Vec::with_capacity(targets.len() * 2);
    let mut cap = 1.;
    for (((row, old), &shift), &target) in rows() {
        let inside = selected[target];
        let mut peaks = [f32::NEG_INFINITY; 2];
        for (&v, &s) in row.iter().zip(selected) {
            let peak = &mut peaks[usize::from(s)];
            *peak = peak.max(v);
        }
        let [outside, item] = peaks;
        if (!inside && ids.iter().all(|&id| old[id] < outside)) || (inside && old[target] > outside)
        {
            cap = limit(cap, shift, item, outside, inside);
        }
        let peak = f64::from(outside.max(item));
        let mut groups = [0.; 2];
        for (&v, &s) in row.iter().zip(selected) {
            groups[usize::from(s)] += (f64::from(v) - peak).exp();
        }
        // dCE/dmix = (after-before) * (P(items) - is_item).
        groups[1] *= shift[0].exp();
        let delta = shift[1] - shift[0];
        terms.push((groups[0], if inside { -delta } else { 0. }));
        terms.push((groups[1], if inside { 0. } else { delta }));
    }
    let mix = solve(&terms, 2, 0., f64::from(cap)) as f32;
    if mix == 0. {
        return Ok(0.);
    }
    let mut scratch = vec![0.; cols];
    let mut improvement = sum::Sum::default();
    for (((row, old), &shift), &target) in rows() {
        scratch.copy_from_slice(row);
        lift(&mut scratch, ids, interpolate(shift, mix))?;
        // Compare with the real old f32 path (lift then transfer), not
        // merely the analytic endpoint of the reordered path.
        if (!selected[target] || old.iter().all(|&v| v <= old[target]))
            && !same_winners(old, &scratch)
        {
            return Ok(0.);
        }
        improvement.add(
            TargetClassScore::from_logits(old, target)?.nll
                - TargetClassScore::from_logits(&scratch, target)?.nll,
        );
    }
    Ok(if improvement.value() > 1e-6 * targets.len() as f64 {
        mix
    } else {
        0.
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const IDS: [usize; 4] = [0, 1, 2, 3];
    const MASK: [bool; 5] = [true, true, true, true, false];

    #[test]
    fn both_bounds_stop_before_a_rounded_tie() {
        for (inside, shift) in [(true, [4., 0.]), (false, [0., 4.])] {
            let mix = limit(1., shift, 0., 2., inside);
            assert!(mix > 0. && mix < 0.5);
            let better = |t| {
                if inside {
                    interpolate(shift, t) as f32 > 2.
                } else {
                    (interpolate(shift, t) as f32) < 2.
                }
            };
            assert!(better(mix));
            assert!(!better(mix.next_up()));
        }
    }

    #[test]
    fn fit_uses_signed_changes_and_can_choose_an_interior_mix() -> CausalLmResult<()> {
        let z = [0., 0., 0., 0., 4.].repeat(4);
        let shifts = [[0., 8.]; 4];
        let mix = fit(&z, &z, &shifts, &[0, 0, 0, 4], &IDS, &MASK)?;
        let expected = (4. + 0.75_f64.ln()) / 8.;
        assert!((f64::from(mix) - expected).abs() < 1e-6);
        assert_eq!(fit(&z, &z, &[[0., 0.]; 4], &[0, 0, 0, 4], &IDS, &MASK)?, 0.);
        let z = [0., -1., -2., -3., 3.].repeat(2);
        let mut old = z.clone();
        lift(&mut old[5..], &IDS, 2.)?;
        let pair = [[0., 5.], [2., 0.]];
        assert_eq!(fit(&z, &old, &pair, &[0, 4], &IDS, &MASK)?, 1.);
        assert_eq!(fit(&z, &old, &pair, &[4, 0], &IDS, &MASK)?, 0.);
        Ok(())
    }
}

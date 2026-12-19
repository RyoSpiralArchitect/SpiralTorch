// SPDX-License-Identifier: AGPL-3.0-or-later
//! Select a bounded item response from one frozen decoder pass.
use super::*;

// Mobius doubling on a diameter. Unlike atanh this is defined at x=1.
pub(super) fn warp(x: f64, mix: f32) -> f64 {
    if mix == 0. {
        return x;
    }
    let doubled = 2. * x / (1. + x * x);
    (x + f64::from(mix) * (doubled - x)).min(1.)
}

struct Row<'a> {
    logits: &'a [f32],
    target: usize,
    inside: bool,
    peak: f32,
    item_peak: f32,
    gap: f64,
    cue: f64,
    group: [f64; 2],
}

impl Row<'_> {
    fn signal(&self, mix: f32) -> f64 {
        warp(self.gap, mix) * self.cue
    }
}

// Shifting every selected logit by g*x reduces the optimization to two
// groups. The derivative of token CE is x * (p(selected) - is_selected).
fn optimize(rows: &[Row<'_>], mix: Option<f32>, guarded: bool) -> f64 {
    let mut cap = CAP as f32;
    let mut terms = Vec::with_capacity(rows.len() * 2);
    for row in rows {
        let x = mix.map_or(1., |m| row.signal(m));
        if guarded && !row.inside {
            cap = limit_gain(cap, row.item_peak, row.peak, x);
        }
        for (i, mass) in row.group.into_iter().enumerate() {
            let d = i as f64 - f64::from(u8::from(row.inside));
            terms.push((mass, x * d));
        }
    }
    solve(&terms, 2, 0., f64::from(cap))
}

fn rounded_delta(
    rows: &[Row<'_>],
    ids: &[usize],
    gain: f32,
    mix: f32,
    scratch: &mut [f32],
) -> CausalLmResult<Option<f64>> {
    let mut delta = sum::Sum::default();
    for row in rows {
        scratch.copy_from_slice(row.logits);
        lift(scratch, ids, f64::from(gain) * row.signal(mix))?;
        if !row.inside && !same_winners(row.logits, scratch) {
            return Ok(None);
        }
        // Keep the original f32 acceptance check, not the solver's ideal
        // group shift. Subtract the old peak before exponentiating.
        let new_mass: f64 = scratch
            .iter()
            .map(|&z| (f64::from(z) - f64::from(row.peak)).exp())
            .sum();
        let mass = row.group[0] + row.group[1];
        delta.add(
            (new_mass / mass).ln()
                - (f64::from(scratch[row.target]) - f64::from(row.logits[row.target])),
        );
    }
    Ok(Some(delta.value()))
}

pub(super) fn select(
    logits: &[f32],
    targets: &[usize],
    ids: &[usize],
    selected: &[bool],
    matches: Option<&[f32]>,
    guarded: bool,
    adaptive: bool,
) -> CausalLmResult<(f32, f32)> {
    if matches.is_some_and(|m| m.len() != targets.len()) {
        return Err("expected one cue score per target".into());
    }
    let cols = selected.len();
    let pairs = ids.as_chunks::<2>().0;
    let mut rows = Vec::with_capacity(targets.len());
    for (r, (row, &target)) in logits.chunks_exact(cols).zip(targets).enumerate() {
        let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut group = [0.; 2];
        for (&v, &inside) in row.iter().zip(selected) {
            group[usize::from(inside)] += (f64::from(v) - f64::from(peak)).exp();
        }
        rows.push(Row {
            logits: row,
            target,
            inside: selected[target],
            peak,
            item_peak: ids
                .iter()
                .map(|&id| row[id])
                .fold(f32::NEG_INFINITY, f32::max),
            gap: confidence(pairs, row),
            cue: matches.map_or(1., |m| f64::from(m[r])),
            group,
        });
    }
    let constant = optimize(&rows, None, false);
    let mut benchmark = sum::Sum::default();
    for row in &rows {
        let [outside, inside] = row.group;
        benchmark.add(
            (inside / (outside + inside) * constant.exp_m1()).ln_1p()
                - if row.inside { constant } else { 0. },
        );
    }
    let slack = 1e-6 * targets.len() as f64;
    let mut scratch = vec![0.; cols];
    let mut best = (0., 0.);
    let mut threshold = benchmark.value().min(0.);
    let mut required = slack;
    let mixes = if adaptive {
        &QueryBindingReadout::RESPONSE_MIXES[..]
    } else {
        &[]
    };
    for mix in std::iter::once(0.).chain(mixes.iter().copied()) {
        let gain = optimize(&rows, Some(mix), guarded) as f32;
        if gain == 0. {
            continue;
        }
        let Some(delta) = rounded_delta(&rows, ids, gain, mix, &mut scratch)? else {
            continue;
        };
        // Require a material improvement over the accepted linear policy.
        // Among qualifying alternatives minimize CE, breaking ties by mix.
        if delta + required < threshold {
            best = (gain, mix);
            threshold = delta;
            if mix != 0. {
                required = 0.;
            }
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    const IDS: [usize; 4] = [0, 1, 2, 3];
    const MASK: [bool; 5] = [true, true, true, true, false];

    #[test]
    fn bounded_monotone_and_anchored() {
        assert_eq!(warp(0.5, 1.), 0.8);
        for m in QueryBindingReadout::RESPONSE_MIXES {
            assert_eq!(warp(0., m), 0.);
            assert_eq!(warp(1., m), 1.);
            let mut last = 0.;
            for i in 1..=1024 {
                let x = f64::from(i) / 1024.;
                let y = warp(x, m);
                assert!(last < y && (x..=1.).contains(&y));
                last = y;
            }
        }
    }

    #[test]
    fn intermediate_gap_can_clear_the_vocabulary_without_raising_the_cap() -> CausalLmResult<()> {
        let positive = [0., 0., -0.8, -0.8, 4.];
        let signal = confidence(IDS.as_chunks::<2>().0, &positive);
        let fit = |row: [f32; 5], adaptive| {
            select(
                &[row, row].concat(),
                &[0, 4],
                &IDS,
                &MASK,
                Some(&[1., 0.]),
                true,
                adaptive,
            )
        };
        assert_eq!(fit(positive, false)?, (8., 0.));
        assert_eq!(fit(positive, true)?, (8., 1.));
        assert!(signal * CAP < 4. && warp(signal, 1.) * CAP > 4.);
        assert_eq!(fit([0., 0., -100., -100., 4.], true)?, (8., 0.));
        assert_eq!(fit([0., 0., 0., 0., 4.], true)?, (0., 0.));
        Ok(())
    }
}

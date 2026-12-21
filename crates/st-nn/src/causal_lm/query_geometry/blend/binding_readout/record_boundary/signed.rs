// SPDX-License-Identifier: AGPL-3.0-or-later
//! Signed cue calibration with one movable logit. All non-rejection
//! logits contribute to the objective, not just the runner-up.
use super::{adjust, sum, Boundary, CausalLmResult, Example, QueryRecordBoundary, MAX_GAIN};

pub(super) fn signal(rule: QueryRecordBoundary, c: f64, pivot: f32) -> f64 {
    let p = f64::from(pivot);
    // Mobius subtraction on a diameter vs its tangent at c=p. Both
    // saturate at unit magnitude and cannot act without cue evidence.
    let scale = if matches!(
        rule,
        QueryRecordBoundary::SignedMobius | QueryRecordBoundary::SignedGeometricMobius
    ) {
        1. - c * p
    } else {
        1. - p * p
    };
    c * ((c - p) / scale).clamp(-1., 1.)
}

// Keep the log correction separate from the peak. Even a very large
// common offset must not erase the mass of tied alternatives.
pub(super) fn log_tail(row: &[f32], reject: usize, peak: f32) -> f64 {
    let mut total = sum::Sum::default();
    for (i, &z) in row.iter().enumerate() {
        if i != reject {
            total.add((f64::from(z) - f64::from(peak)).exp());
        }
    }
    total.value().ln()
}

fn sigmoid(z: f64) -> f64 {
    let e = (-z.abs()).exp();
    if z < 0. {
        e / (1. + e)
    } else {
        1. / (1. + e)
    }
}

// D = z_reject - logsumexp(all other logits). For a named target,
// its conditional NLL within the other tokens is constant in the gain.
fn loss(positive: bool, d: f64) -> f64 {
    let x = if positive { d } else { -d };
    x.max(0.) + (-x.abs()).exp().ln_1p()
}

fn odds(r: &Example, reject: f32, tail: f64) -> f64 {
    (f64::from(reject) - f64::from(r.other)) - tail
}

fn derivative(rows: &[Example], tails: &[f64], gain: f64) -> f64 {
    let mut total = sum::Sum::default();
    for (r, &tail) in rows.iter().zip(tails) {
        let d = odds(r, r.reject, tail) - gain * r.weight;
        total.add(r.weight * if r.positive { -sigmoid(d) } else { sigmoid(-d) });
    }
    total.value()
}

pub(super) fn fit(
    mut rows: Vec<Example>,
    tails: &[f64],
    reject: usize,
    rule: QueryRecordBoundary,
) -> CausalLmResult<Option<Boundary>> {
    let mut totals = [sum::Sum::default(); 2];
    let mut counts = [0u64; 2];
    for r in &rows {
        let k = r.positive as usize;
        counts[k] += 1;
        totals[k].add(r.weight);
    }
    if counts.contains(&0) {
        return Err("record boundary requires answers and rejections".into());
    }
    let absent = totals[0].mean(counts[0]);
    let present = totals[1].mean(counts[1]);
    // Equal log-distance to the two means, without evaluating log(0)
    // or inventing evidence at zero. Round once, before fitting the gain.
    let pivot = if rule == QueryRecordBoundary::SignedGeometricMobius {
        (absent * present).sqrt()
    } else {
        0.5 * (absent + present)
    } as f32;
    if !(present > absent && pivot > 0. && pivot < 1.) {
        return Ok(None);
    }

    for r in &mut rows {
        r.weight = signal(rule, r.weight, pivot);
    }
    Ok(fit_gain(&rows, tails)?.map(|gain| Boundary {
        reject,
        rule,
        gain,
        pivot: Some(pivot),
    }))
}

// Both signed corrections optimize the same one-logit objective. For the
// direction residual the input rows already include the frozen boundary.
pub(super) fn fit_gain(rows: &[Example], tails: &[f64]) -> CausalLmResult<Option<f32>> {
    let mut supported = [false; 2];
    let mut hi = f64::from(MAX_GAIN);
    for r in rows {
        let gap = f64::from(r.reject) - f64::from(r.other);
        // Keep a quarter of the margin when moving against a correct
        // answer, or when a lower rejection would expose a wrong token.
        if (r.weight > 0. && gap >= 0. && !r.recoverable)
            || (r.weight < 0. && gap <= 0. && r.positive)
        {
            hi = hi.min(0.75 * gap / r.weight);
        }
        supported[0] |= !r.positive && r.weight < 0.;
        supported[1] |= r.positive && r.weight > 0. && r.recoverable;
    }
    if supported.contains(&false) || hi <= 0. || derivative(rows, tails, 0.) >= 0. {
        return Ok(None);
    }
    // The second derivative is a sum of w^2 p_reject (1-p_reject).
    let mut lo = 0.;
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if derivative(rows, tails, mid) < 0. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let gain = hi as f32;
    let mut improvement = [sum::Sum::default(); 2];
    for (r, &tail) in rows.iter().zip(tails) {
        let next = adjust(r.reject, gain, r.weight)?;
        if next != r.reject
            && ((!r.recoverable && r.reject >= r.other && next <= r.other)
                || (r.positive && r.reject <= r.other && next >= r.other))
        {
            return Ok(None);
        }
        improvement[r.positive as usize]
            .add(loss(r.positive, odds(r, r.reject, tail)) - loss(r.positive, odds(r, next, tail)));
    }
    let [a, b] = improvement.map(|s| s.value());
    // Recheck the deployed f32 logits. Never pay for a better mean by
    // worsening either class on this calibration split.
    Ok((gain > 0. && a >= 0. && b >= 0. && a + b > 1e-6 * rows.len() as f64).then_some(gain))
}

#[cfg(test)]
mod tests {
    use super::*;
    use QueryRecordBoundary::{SignedGeometricMobius, SignedLinear, SignedMobius};

    #[test]
    fn direction_anchors_and_matched_tangent() {
        for rule in [SignedLinear, SignedMobius, SignedGeometricMobius] {
            assert_eq!(QueryRecordBoundary::from_name(rule.name()).unwrap(), rule);
            assert_eq!(signal(rule, 0., 0.5), 0.);
            assert_eq!(signal(rule, 0.5, 0.5), 0.);
            assert!(signal(rule, 0.25, 0.5) < 0.);
            assert!(signal(rule, 0.75, 0.5) > 0.);
            let slope = (signal(rule, 0.500001, 0.5) - signal(rule, 0.499999, 0.5)) / 2e-6;
            assert!((slope - 2. / 3.).abs() < 1e-8);
            for c in [0., 0.3, 1.] {
                assert!(signal(rule, c, 1_f32.next_down()).abs() <= c);
            }
        }
        assert_eq!(signal(SignedMobius, 1., 0.5), 1.);
        assert!(signal(SignedLinear, 1., 0.5) < 1.);
    }

    #[test]
    fn geometric_center_uses_class_means_and_preserves_a_missing_cue() -> CausalLmResult<()> {
        let pos = |c| Example::new(&[1., 0., 1.3], 0, 2, c);
        let neg = |c| Example::new(&[1., 0., 1.7], 2, 2, c);
        let run = |data: Vec<Example>| {
            let tails = vec![log_tail(&[1., 0., 0.], 2, 1.); data.len()];
            fit(data, &tails, 2, SignedGeometricMobius)
        };
        let rows = vec![pos(0.375), pos(0.625), neg(0.125)];
        let boundary = run(rows)?.unwrap();
        assert_eq!(boundary.pivot, Some(0.25));
        assert_eq!(boundary.gain, 8.);
        let repeated = run(vec![neg(0.125), pos(0.5), neg(0.125)])?.unwrap();
        assert_eq!(repeated.pivot, boundary.pivot);
        let c = 0.375;
        assert!(signal(SignedGeometricMobius, c, 0.25) > 0.);
        assert_eq!(
            signal(SignedGeometricMobius, c, 0.25),
            signal(SignedMobius, c, 0.25)
        );
        assert!(run(vec![pos(0.5), neg(0.)])?.is_none());
        assert!(run(vec![pos(0.5), neg(0.5)])?.is_none());
        assert!(run(vec![pos(0.25), neg(0.5)])?.is_none());
        // A strong false cue tied at rejection must veto the correction.
        let tie = Example::new(&[1., 0., 1.], 2, 2, 0.75);
        assert!(run(vec![pos(0.8), neg(0.1), tie])?.is_none());
        Ok(())
    }

    #[test]
    fn full_vocab_derivative_matches_direct_softmax() {
        let logits = [[1., -2., 2., 0.8], [-1., 2., 0.2, 0.1]];
        let rows = [
            Example::new(&logits[0], 2, 3, 0.4),
            Example::new(&logits[1], 3, 3, -0.6),
        ];
        let tails = [log_tail(&logits[0], 3, 2.), log_tail(&logits[1], 3, 2.)];
        let direct = |gain: f64| -> f64 {
            logits
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    let mut z = (*row).map(f64::from);
                    z[3] -= gain * rows[i].weight;
                    z.iter().map(|x| x.exp()).sum::<f64>().ln() - z[2 + i]
                })
                .sum()
        };
        for g in [0., 1.5, 7.] {
            let slope = (direct(g + 1e-5) - direct(g - 1e-5)) / 2e-5;
            assert!((slope - derivative(&rows, &tails, g)).abs() < 1e-8);
        }
        assert_eq!(log_tail(&[f32::MAX; 4], 3, f32::MAX), 3_f64.ln());
        assert_eq!(loss(true, 1000.), 1000.);
        assert_eq!(loss(false, -1000.), 1000.);
    }

    #[test]
    fn both_classes_must_support_safe_improvement() -> CausalLmResult<()> {
        let pos = |c| Example::new(&[1., 0., 1.3], 0, 2, c);
        let neg = |c| Example::new(&[1., 0., 1.7], 2, 2, c);
        let run = |data: Vec<Example>| {
            let tails = vec![log_tail(&[1., 0., 0.], 2, 1.); data.len()];
            fit(data, &tails, 2, SignedMobius)
        };
        let b = run(vec![pos(0.75), neg(0.25)])?.unwrap();
        assert_eq!(b.pivot, Some(0.5));
        assert_eq!(b.gain, 8.);
        assert_eq!(
            run(vec![pos(0.75), neg(0.25), neg(0.25)])?.unwrap().pivot,
            b.pivot
        );
        assert!(run(vec![neg(0.25)]).is_err());
        assert!(run(vec![pos(0.25), neg(0.75)])?.is_none());
        assert!(run(vec![pos(0.75), neg(0.75)])?.is_none());
        assert!(run(vec![pos(0.75), neg(0.)])?.is_none());
        // A weak cue cannot demote an existing answer tied with rejection.
        let tied = Example::new(&[1., 0., 1.], 0, 2, 0.2);
        assert!(run(vec![pos(0.95), neg(0.25), tied])?.is_none());
        let wrong = Example::new(&[1., 0., 1.], 1, 2, 0.9);
        assert!(run(vec![pos(0.75), neg(0.25), wrong])?.is_none());
        // Positives can dominate the mean while rejection NLL gets worse.
        let mut skew: Vec<_> = (0..60).map(|_| pos(0.95)).collect();
        skew.push(neg(0.1));
        skew.push(neg(0.9));
        assert!(run(skew)?.is_none());
        Ok(())
    }
}

//! Two-weight least squares under an exact, observed zero-gain interval.
use super::regression::{fit, loss, Example};
use crate::causal_lm::{simplex_window::value_and_derivative, CausalLmResult};
use std::collections::BTreeSet;

pub(super) fn endpoints(w: [f32; 2], range: [f64; 2]) -> [f64; 2] {
    range.map(|x| value_and_derivative(f64::from(w[0]) + f64::from(w[1]) * x).0)
}

pub(super) fn fit_interval(
    data: &[Example],
    parent: [f32; 2],
    lim: f32,
    range: [f64; 2],
) -> CausalLmResult<[f32; 2]> {
    if range.iter().any(|x| !(-1. ..=1.).contains(x)) || range[0] > range[1] {
        return Err("invalid observed zero-gain interval".into());
    }
    let soft = fit(data, parent, lim)?;
    let l = f64::from(lim);
    let ok = |w: [f32; 2]| endpoints(w, range) == [0.; 2];
    let mut best = ok(parent).then(|| (parent, loss(data, parent)));
    let mut seen = BTreeSet::new();
    let mut try_w = |w: [f32; 2]| {
        let w = w.map(|v| if v == 0. { 0. } else { v });
        if w.iter().any(|v| !v.is_finite() || v.abs() > lim)
            || !ok(w)
            || !seen.insert(w.map(f32::to_bits))
        {
            return;
        }
        let e = loss(data, w);
        if best.is_none_or(|(_, old)| e < old) {
            best = Some((w, e));
        }
    };
    let mut visit = |a: f64, b: f64| {
        if !a.is_finite() || !b.is_finite() {
            return;
        }
        let b = b.clamp(-l, l) as f32;
        for b in [b, b.next_down(), b.next_up()] {
            if b.abs() > lim {
                continue;
            }
            // Recompute the bias bound *after* storing the slope. Rounding a
            // continuous solution independently in both coordinates can leak gain.
            let cap = range
                .into_iter()
                .map(|x| -2. - f64::from(b) * x)
                .fold(l, f64::min);
            if cap < -l {
                continue;
            }
            let a = a.clamp(-l, cap) as f32;
            for a in [a, a.next_down(), a.next_up()] {
                try_w([a, b]);
            }
        }
    };
    visit(soft[0].into(), soft[1].into());
    visit(-2., 0.);
    // The continuous convex optimum is either interior, on one face, or at a
    // vertex. Retain only exactly feasible stored f32 weights near these candidates.
    let mut faces = vec![
        (1., 0., -l),
        (1., 0., l),
        (0., 1., -l),
        (0., 1., l),
        (1., range[0], -2.),
    ];
    if range[0] != range[1] {
        faces.push((1., range[1], -2.));
    }
    for (i, &(a, b, c)) in faces.iter().enumerate() {
        let norm = a * a + b * b;
        let (u, v) = (a * c / norm, b * c / norm);
        let (mut top, mut bot) = (0., 0.);
        for e in data {
            let dx = -b + a * e.x;
            top += e.p * dx * (4. * e.gain - 2. - (u + v * e.x));
            bot += e.p * dx * dx;
        }
        if bot > 0. {
            let t = top / bot;
            visit(u - b * t, v + a * t);
        }
        for &(x, y, z) in &faces[..i] {
            let det = a * y - b * x;
            if det != 0. {
                visit((c * y - b * z) / det, (a * z - c * x) / det);
            }
        }
    }
    best.map(|(w, _)| w)
        .ok_or_else(|| "no feasible stored gate for the observed delegate interval".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(x: f64, gain: f64, p: f64) -> Example {
        Example { x, gain, p }
    }
    #[test]
    fn guards_both_orientations_and_every_interior_value() {
        for sign in [-1., 1.] {
            let data = [
                sample(sign * 0.8, 0.17, 0.5),
                sample(-sign * 0.7, 0., 0.25),
                sample(-sign * 0.1, 0., 0.25),
            ];
            let (l, h) = (-sign * 0.7_f64, -sign * 0.1_f64);
            let r = [l.min(h), l.max(h)];
            let soft = fit(&data, [0.; 2], 64.).unwrap();
            assert!(endpoints(soft, r).iter().any(|g| *g > 0.));
            let w = fit_interval(&data, [0.; 2], 64., r).unwrap();
            assert!(w[1] as f64 * sign > 0.);
            assert_eq!(endpoints(w, r), [0.; 2]);
            for i in 0..=100 {
                let x = r[0] + (r[1] - r[0]) * (i as f64 / 100.);
                assert_eq!(endpoints(w, [x, x]), [0.; 2]);
            }
            assert_eq!(fit_interval(&data, w, 64., r).unwrap(), w);
            assert!(loss(&data, w) < loss(&data, [-2., 0.]));
        }
    }
    #[test]
    fn hard_repair_can_increase_loss_and_infeasibility_is_explicit() {
        let data = [sample(-1., 0.5, 0.5), sample(1., 0.5, 0.5)];
        assert_eq!(fit(&data, [0.; 2], 64.).unwrap(), [0.; 2]);
        let w = fit_interval(&data, [0.; 2], 64., [-1., 1.]).unwrap();
        assert_eq!(w, [-2., 0.]);
        assert!(loss(&data, w) > loss(&data, [0.; 2]));
        assert!(fit_interval(&data, [0.; 2], 1., [-1., 1.]).is_err());
        for r in [[1., 0.], [f64::NAN, 0.], [-2., 0.]] {
            assert!(fit_interval(&data, [0.; 2], 64., r).is_err());
        }
    }
    #[test]
    fn at_least_as_good_as_feasible_grid_and_retains_feasible_parent() {
        let d = [
            sample(-0.9, 0.2, 0.25),
            sample(-0.5, 0., 0.25),
            sample(0.125, 0.9, 0.5),
        ];
        for r in [[-0.5, -0.5], [-0.75, -0.25], [-1., 1.], [0., 1.]] {
            let w = fit_interval(&d, [-2., 0.], 4., r).unwrap();
            let cost = loss(&d, w);
            for a in -64..=64 {
                for b in -64..=64 {
                    let v = [a as f32 / 16., b as f32 / 16.];
                    if endpoints(v, r) == [0.; 2] {
                        assert!(cost <= loss(&d, v) + 1e-14);
                    }
                }
            }
        }
    }
}

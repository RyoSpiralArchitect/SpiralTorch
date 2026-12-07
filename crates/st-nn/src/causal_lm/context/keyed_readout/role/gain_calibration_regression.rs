//! Box-constrained two-parameter least squares in the unfloored simplex coordinate.
use crate::causal_lm::CausalLmResult;

#[derive(Clone, Copy)]
pub(super) struct Example {
    pub x: f64,
    pub gain: f64,
    pub p: f64,
}
pub(super) fn linear(w: [f32; 2], x: f64) -> f64 {
    0.5 + 0.25 * (f64::from(w[0]) + f64::from(w[1]) * x)
}
pub(super) fn loss(data: &[Example], w: [f32; 2]) -> f64 {
    data.iter()
        .map(|e| e.p * (linear(w, e.x) - e.gain).powi(2))
        .sum()
}

pub(super) fn fit(data: &[Example], parent: [f32; 2], limit: f32) -> CausalLmResult<[f32; 2]> {
    if data.len() < 2
        || data.iter().any(|e| {
            !(-1. ..=1.).contains(&e.x)
                || !(0. ..=1.).contains(&e.gain)
                || !e.p.is_finite()
                || e.p <= 0.
        })
        || !limit.is_finite()
        || limit <= 0.
        || parent.iter().any(|w| !w.is_finite() || w.abs() > limit)
    {
        return Err("invalid gain regression input".into());
    }
    if data.iter().all(|e| e.x == data[0].x) {
        return Err("gain calibration needs two distinct physical coordinates".into());
    }
    let total: f64 = data.iter().map(|e| e.p).sum();
    if !total.is_finite() {
        return Err("nonfinite gain calibration weight sum".into());
    }
    let mean = |f: &dyn Fn(&Example) -> f64| data.iter().map(|e| e.p * f(e)).sum::<f64>() / total;
    let y = |e: &Example| 4. * e.gain - 2.;
    let mx = mean(&|e| e.x);
    let my = mean(&y);
    let var = mean(&|e| (e.x - mx).powi(2));
    let xx = mean(&|e| e.x * e.x);
    if var <= 0. || xx <= 0. {
        return Err("singular physical gain calibration coordinates".into());
    }
    let b = mean(&|e| (e.x - mx) * (y(e) - my)) / var;
    let lim = f64::from(limit);
    let mut best = parent;
    let mut error = loss(data, best);
    let mut visit = |a: f64, b: f64| {
        if !a.is_finite() || !b.is_finite() || a.abs() > lim || b.abs() > lim {
            return;
        }
        let near = |v: f64| {
            let w = v as f32;
            [w, w.next_down(), w.next_up()]
        };
        for a in near(a) {
            for b in near(b) {
                if a.abs() > limit || b.abs() > limit {
                    continue;
                }
                let w = [if a == 0. { 0. } else { a }, if b == 0. { 0. } else { b }];
                let l = loss(data, w);
                if l < error {
                    best = w;
                    error = l;
                }
            }
        }
    };
    visit(my - b * mx, b);
    // The continuous optimum is interior or on one of the four box edges. Check
    // nearby stored values; do not claim a globally nearest f32 lattice point.
    for v in [-lim, lim] {
        visit((my - v * mx).clamp(-lim, lim), v);
        visit(v, (mean(&|e| e.x * (y(e) - v)) / xx).clamp(-lim, lim));
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn e(x: f64, gain: f64, p: f64) -> Example {
        Example { x, gain, p }
    }
    #[test]
    fn weighted_average_and_stored_box_edges() {
        let a = [e(-1., 0., 0.5), e(1., 0.25, 0.125), e(1., 0.75, 0.375)];
        let w = fit(&a, [0.; 2], 64.).unwrap();
        assert_eq!(w, [-0.75, 1.25]);
        assert_eq!(linear(w, -1.), 0.);
        assert_eq!(linear(w, 1.), 0.625);
        assert_eq!(fit(&a, w, 64.).unwrap(), w);
        let d = [e(-1. / 1024., 0., 0.5), e(1. / 1024., 1., 0.5)];
        let w = fit(&d, [0.; 2], 64.).unwrap();
        assert_eq!(w, [0., 64.]);
        assert!(loss(&d, w) < loss(&d, [0.; 2]));
        assert!(fit(&[e(1., 0., 0.5), e(1., 1., 0.5)], [0.; 2], 64.).is_err());
    }
    #[test]
    fn matches_or_beats_dense_local_feasible_controls() {
        let d = [e(-0.5, 0.1, 0.25), e(0., 0.9, 0.25), e(0.75, 0.6, 0.5)];
        let w = fit(&d, [0.; 2], 1.).unwrap();
        let err = loss(&d, w);
        for a in -10..=10 {
            for b in -10..=10 {
                assert!(err <= loss(&d, [a as f32 / 10., b as f32 / 10.]) + 1e-15)
            }
        }
    }
}

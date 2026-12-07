//! Fit what serving actually deploys: class-balanced squared error after simplex projection.
use super::{
    interval,
    regression::{self, Example},
};
use crate::causal_lm::{simplex_window::value_and_derivative, CausalLmResult};
use serde::Serialize;
use std::collections::BTreeSet;
#[path = "gain_projection_cells.rs"]
mod cells;

#[derive(Clone, Copy)]
struct Bin {
    x: f64,
    p: f64,
    mean: f64,
}
fn gain(a: f64, b: f64, x: f64) -> f64 {
    value_and_derivative(a + b * x).0
}
fn deployed_loss(data: &[Example], w: [f32; 2]) -> f64 {
    data.iter()
        .map(|e| e.p * (gain(w[0].into(), w[1].into(), e.x) - e.gain).powi(2))
        .sum()
}
fn excess(ds: &[Bin], a: f64, b: f64) -> f64 {
    ds.iter()
        .map(|d| d.p * (gain(a, b, d.x) - d.mean).powi(2))
        .sum()
}
fn placement(a: f64, b: f64, l: f64, rail: Option<[f64; 2]>) -> Option<[f64; 2]> {
    if !a.is_finite() || !b.is_finite() || b.abs() > l {
        return None;
    }
    let mut cap = l;
    if let Some(r) = rail {
        for x in r {
            cap = cap.min(-2. - b * x);
        }
    }
    if cap < -l {
        return None;
    }
    let mut a = a.clamp(-l, cap);
    if rail.is_some_and(|r| r.into_iter().any(|x| gain(a, b, x) != 0.)) {
        a = a.next_down();
    }
    (a >= -l && rail.is_none_or(|r| r.into_iter().all(|x| gain(a, b, x) == 0.))).then_some([a, b])
}
fn stored_ok(w: [f32; 2], l: f32, rail: Option<[f64; 2]>) -> bool {
    w.iter().all(|x| x.is_finite() && x.abs() <= l)
        && rail.is_none_or(|r| interval::endpoints(w, r) == [0.; 2])
}
fn simpler(w: [f64; 2], v: [f64; 2]) -> bool {
    (w[1].abs(), w[0].abs(), w[1], w[0]) < (v[1].abs(), v[0].abs(), v[1], v[0])
}

#[derive(Debug, Serialize)]
pub struct ProjectedGainFit {
    pub name: &'static str,
    pub method: &'static str,
    pub coordinates: usize,
    /// Within-coordinate squared error that no function of this coordinate can remove.
    pub irreducible_mse: f64,
    pub selected_continuous_excess: f64,
    pub continuous_tie_tolerance: f64,
    pub deployed_excess: f64,
    pub feasible_cells_visited: usize,
    pub stored_candidates: usize,
}

pub(super) fn fit(
    data: &[Example],
    parent: [f32; 2],
    lim: f32,
    rail: Option<[f64; 2]>,
) -> CausalLmResult<([f32; 2], ProjectedGainFit)> {
    if data.is_empty()
        || !lim.is_finite()
        || lim <= 0.
        || !stored_ok(parent, lim, None)
        || data.iter().any(|d| {
            !(-1. ..=1.).contains(&d.x)
                || !(0. ..=1.).contains(&d.gain)
                || !d.p.is_finite()
                || d.p <= 0.
        })
        || rail.is_some_and(|r| r.iter().any(|x| !(-1. ..=1.).contains(x)) || r[0] > r[1])
    {
        return Err("invalid projected gain fit inputs".into());
    }
    let mut ordered = data.to_vec();
    ordered.sort_by(|a, b| a.x.total_cmp(&b.x));
    let mut ds = Vec::new();
    let mut floor = 0.;
    let mut total = 0.;
    for entries in ordered.chunk_by(|a, b| a.x == b.x) {
        let mut p = entries[0].p;
        let mut mean = entries[0].gain;
        for e in &entries[1..] {
            p += e.p;
            mean += (e.gain - mean) * (e.p / p);
        }
        floor += entries
            .iter()
            .map(|e| e.p * (e.gain - mean).powi(2))
            .sum::<f64>();
        total += p;
        ds.push(Bin {
            x: entries[0].x,
            p,
            mean,
        });
    }
    // Each class already has a bounded decision count in the public admission contract.
    if ds.len() > 2 * super::NativeCausalLmBoundRoleArtifact::MAX_SOURCE_RADIUS_CASES
        || !total.is_finite()
        || !floor.is_finite()
    {
        return Err("projected gain coordinate or weight budget exceeded".into());
    }
    let l = f64::from(lim);
    let mut seeds = vec![parent, [-lim, 0.], [-lim, lim], [-lim, -lim]];
    if ds.len() > 1 {
        let older = match rail {
            Some(r) => interval::fit_interval(data, parent, lim, r),
            None => regression::fit(data, parent, lim),
        };
        if let Ok(w) = older {
            seeds.push(w);
        }
    }
    seeds.retain(|&w| stored_ok(w, lim, rail));
    let first = *seeds
        .first()
        .ok_or("no feasible stored projected gain gate")?;
    let mut witness = first.map(f64::from);
    let mut minimum = excess(&ds, witness[0], witness[1]);
    for &w in &seeds {
        let v = w.map(f64::from);
        let e = excess(&ds, v[0], v[1]);
        if e < minimum {
            minimum = e;
            witness = v;
        }
    }
    let slack = |e: f64| total * 1e-24 + e.abs() * 128. * f64::EPSILON;
    let bound = minimum + slack(minimum);
    let count = cells::visit(&ds, l, rail, bound, |a, b| {
        if let Some(v) = placement(a, b, l, rail) {
            let e = excess(&ds, v[0], v[1]);
            if e < minimum {
                minimum = e;
                witness = v;
            }
        }
    });
    // Two passes stop a sequence of nearly equal minima from drifting. A low
    // absolute slope is preferable when training does not identify extrapolation.
    let tol = slack(minimum);
    let cutoff = minimum + tol;
    let mut chosen = witness;
    let mut select = |a: f64, b: f64| {
        if let Some(w) = placement(a, b, l, rail) {
            if excess(&ds, w[0], w[1]) <= cutoff && simpler(w, chosen) {
                chosen = w;
            }
        }
    };
    for w in &seeds {
        select(w[0].into(), w[1].into());
    }
    cells::visit(&ds, l, rail, cutoff + slack(cutoff), select);
    let [a, b] = chosen;
    let mut best = if stored_ok(parent, lim, rail) {
        parent
    } else {
        first
    };
    let mut best_loss = deployed_loss(data, best);
    let mut seen = BTreeSet::new();
    let mut consider = |w: [f32; 2]| {
        let w = w.map(|x| if x == 0. { 0. } else { x });
        if !stored_ok(w, lim, rail) || !seen.insert(w.map(f32::to_bits)) {
            return;
        }
        let e = deployed_loss(data, w);
        if e < best_loss
            || (e == best_loss && best != parent && simpler(w.map(f64::from), best.map(f64::from)))
        {
            best = w;
            best_loss = e;
        }
    };
    let near = |v: f32| [v, v.next_down(), v.next_up()];
    for b in near(b as f32) {
        if let Some([a, _]) = placement(a, b.into(), l, rail) {
            for a in near(a as f32) {
                consider([a, b]);
            }
        }
    }
    for w in seeds {
        consider(w);
    }
    Ok((
        best,
        ProjectedGainFit {
            name: "deployed_mse",
            method: "ordered_clipped_affine_cells_f32.v1",
            coordinates: ds.len(),
            irreducible_mse: floor,
            selected_continuous_excess: excess(&ds, a, b),
            continuous_tie_tolerance: tol,
            deployed_excess: excess(&ds, best[0].into(), best[1].into()),
            feasible_cells_visited: count,
            stored_candidates: seen.len(),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn e(x: f64, gain: f64, p: f64) -> Example {
        Example { x, gain, p }
    }
    #[test]
    fn escapes_saturated_parents_and_fits_both_knees_in_both_directions() {
        for sign in [-1., 1.] {
            let truth = [-0.6_f32, 6.2_f32 * sign as f32];
            let xs = [-1., -0.8, -0.3, -0.01, 0.18, 0.55, 1.];
            let d = xs.map(|x| {
                e(
                    x * sign,
                    gain(truth[0].into(), truth[1].into(), x * sign),
                    1. / 7.,
                )
            });
            let rail = if sign > 0. { [-1., -0.8] } else { [0.8, 1.] };
            for guard in [None, Some(rail)] {
                let (w, r) = fit(&d, [64., 0.], 64., guard).unwrap();
                assert!(deployed_loss(&d, w) < 1e-14);
                assert!(w[1] as f64 * sign > 0.);
                assert_eq!(interval::endpoints(w, rail), [0.; 2]);
                assert_eq!(r.coordinates, 7);
                assert_eq!(r.irreducible_mse, 0.);
                assert!(r.feasible_cells_visited > 0 && r.stored_candidates > 0);
                assert_eq!(fit(&d, w, 64., guard).unwrap().0, w);
            }
        }
    }
    #[test]
    fn conditional_mean_is_reachable_under_the_zero_rail() {
        let d = [
            e(-0.5, 0., 0.25),
            e(-0.125, 0., 0.25),
            e(0.5, 0.02, 0.25),
            e(0.5, 0.08, 0.25),
        ];
        let rail = [-0.5, -0.125];
        let old = interval::fit_interval(&d, [0.; 2], 64., rail).unwrap();
        let (w, r) = fit(&d, [0.; 2], 64., Some(rail)).unwrap();
        assert_eq!(interval::endpoints(w, rail), [0.; 2]);
        assert!((gain(w[0].into(), w[1].into(), 0.5) - 0.05).abs() < 1e-7);
        assert!(deployed_loss(&d, w) < deployed_loss(&d, old));
        assert!((r.irreducible_mse - 0.00045).abs() < 1e-15);
        assert!(r.deployed_excess < 1e-14);
        assert!(w[1].abs() < 0.4);
    }
    #[test]
    fn handles_constant_coordinates_and_rejects_invalid_inputs() {
        let d = [e(0., 0., 0.5), e(-0., 1., 0.5)];
        let (a, r) = fit(&d, [0.; 2], 64., None).unwrap();
        assert_eq!(r.coordinates, 1);
        assert_eq!(a, [0.; 2]);
        assert_eq!(r.irreducible_mse, 0.25);
        let (a, _) = fit(&d, [0.; 2], 64., Some([0.; 2])).unwrap();
        assert_eq!(interval::endpoints(a, [0.; 2]), [0.; 2]);
        assert!(fit(&d, [0.; 2], 1., Some([0.; 2])).is_err());
        assert!(fit(&d, [0.; 2], 64., Some([1., -1.])).is_err());
        assert!(fit(&[e(0., f64::NAN, 1.)], [0.; 2], 64., None).is_err());
        let many: Vec<_> = (0..257)
            .map(|i| e(i as f64 / 256., 0.5, 1. / 257.))
            .collect();
        assert!(fit(&many, [0.; 2], 64., None).is_err());
    }
    #[test]
    fn conflicting_multisite_fits_beat_or_match_independent_feasible_grid() {
        for n in 0..12 {
            let d: Vec<_> = (0..8)
                .map(|j| {
                    e(
                        j as f64 / 3.5 - 1.,
                        ((n * 19 + j * 17 + j * j * 7) % 31) as f64 / 30.,
                        (j + 1) as f64 / 36.,
                    )
                })
                .collect();
            for r in [None, Some([-0.7, -0.2]), Some([0.1, 0.8])] {
                let (w, _) = fit(&d, [0.; 2], 4., r).unwrap();
                let cost = deployed_loss(&d, w);
                for i in -16..=16 {
                    for j in -16..=16 {
                        let g = [i as f32 / 4., j as f32 / 4.];
                        if stored_ok(g, 4., r) {
                            assert!(cost <= deployed_loss(&d, g) + 1e-7);
                        }
                    }
                }
            }
        }
    }
}

//! Fully correct a small active face, then check its certificates in the
//! original stored binary64 coordinates, independently of the affine solve.
use super::super::margin::norm;
use super::common_direction::{active, CertifiedRay, COSINE_FLOOR};
use crate::causal_lm::{common_geometry::hull::dot, sum::Sum};
use serde::Serialize;

const MAX_FACE: usize = 16;
pub(super) const MAX_CORRECTIONS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmRoleRefinementStatus {
    CommonRay,
    BelowCosineFloor,
    Unresolved,
}

#[derive(Clone, Debug, Serialize)]
pub struct CausalLmRoleHullRefinement {
    pub status: CausalLmRoleRefinementStatus,
    pub stop: &'static str,
    pub cosine_floor: f64,
    pub corrections: usize,
    /// Nonnegative coefficients on original lane indexes; divide by their sum.
    pub support: Vec<(usize, f64)>,
    /// An outward-rounded upper bound on the best worst-lane dot for unit rays.
    pub hull_dot_upper: f64,
    /// An outward-rounded lower bound for the direction actually proposed.
    pub ray_dot_lower: Option<f64>,
    pub normalized_gradients: Option<Vec<Vec<f64>>>,
    pub ray: Option<Vec<f64>>,
}

fn sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut total = Sum::default();
    for v in values {
        total.add(v);
    }
    total.value()
}

fn interval_dot(terms: impl Iterator<Item = (f64, f64)>) -> (f64, f64) {
    let (mut lo, mut hi) = (0.0_f64, 0.0_f64);
    for (a, b) in terms {
        if a != 0. && b != 0. {
            let p = a * b;
            lo = (lo + p.next_down()).next_down();
            hi = (hi + p.next_up()).next_up();
        }
    }
    (lo, hi)
}

fn norm_upper(bounds: impl Iterator<Item = f64>) -> f64 {
    let mut square = 0.0_f64;
    for x in bounds.filter(|&v| v != 0.) {
        square = (square + (x * x).next_up()).next_up();
    }
    square.sqrt().next_up()
}

fn hull_upper(unit: &[Vec<f64>], ids: &[usize], w: &[f64]) -> f64 {
    let w_lo = w.iter().fold(0.0_f64, |lo, &a| (lo + a).next_down());
    let num_up = norm_upper((0..unit[0].len()).map(|j| {
        let (lo, hi) = interval_dot(ids.iter().zip(w).map(|(&i, &a)| (a, unit[i][j])));
        lo.abs().max(hi.abs())
    }));
    (num_up / w_lo).next_up()
}

fn ray_lower(unit: &[Vec<f64>], v: &[f64]) -> Option<f64> {
    let dot_lo = unit
        .iter()
        .filter(|g| active(g))
        .map(|g| interval_dot(g.iter().zip(v).map(|(&a, &b)| (a, b))).0)
        .fold(f64::INFINITY, f64::min);
    if dot_lo <= 0. {
        return None;
    }
    let lower = (dot_lo / norm_upper(v.iter().map(|x| x.abs()))).next_down();
    (lower > COSINE_FLOOR).then_some(lower.min(1.))
}

fn combination(unit: &[Vec<f64>], ids: &[usize], w: &[f64]) -> Vec<f64> {
    let scale = sum(w.iter().copied());
    (0..unit[0].len())
        .map(|j| sum(ids.iter().zip(w).map(|(&i, &a)| a * unit[i][j])) / scale)
        .collect()
}

// Orthogonalize the actual differences, not their Gram matrix. Twice through
// the preceding vectors keeps a thin affine face from squaring its condition.
fn affine_minimum(unit: &[Vec<f64>], ids: &[usize]) -> Option<Vec<f64>> {
    let (&first, others) = ids.split_first()?;
    let anchor = &unit[first];
    let n = others.len();
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut r = [[0.; MAX_FACE]; MAX_FACE];
    let mut x = [0.; MAX_FACE];
    for (j, &i) in others.iter().enumerate() {
        let mut v: Vec<_> = unit[i].iter().zip(anchor).map(|(&a, &b)| a - b).collect();
        for _ in 0..2 {
            for (k, col) in q.iter().enumerate() {
                let c = dot(col, &v);
                r[k][j] += c;
                for (y, &z) in v.iter_mut().zip(col) {
                    *y = (-c).mul_add(z, *y);
                }
            }
        }
        let length = norm(v.iter().copied());
        if length <= 64. * f64::EPSILON {
            return None;
        }
        r[j][j] = length;
        v.iter_mut().for_each(|a| *a /= length);
        x[j] = -dot(&v, anchor);
        q.push(v);
    }
    for i in (0..n).rev() {
        x[i] = (x[i] - sum(((i + 1)..n).map(|j| r[i][j] * x[j]))) / r[i][i];
    }
    let mut w = Vec::with_capacity(n + 1);
    w.push(1. - sum(x[..n].iter().copied()));
    w.extend_from_slice(&x[..n]);
    w.iter().all(|a| a.is_finite()).then_some(w)
}

fn keep_positive(ids: &mut Vec<usize>, w: &mut Vec<f64>) -> bool {
    let mut j = 0;
    for i in 0..w.len() {
        if w[i] > 0. {
            ids[j] = ids[i];
            w[j] = w[i];
            j += 1;
        }
    }
    ids.truncate(j);
    w.truncate(j);
    let z = sum(w.iter().copied());
    if !z.is_finite() || z <= 0. {
        return false;
    }
    w.iter_mut().for_each(|a| *a /= z);
    true
}

fn correct(
    unit: &[Vec<f64>],
    ids: &mut Vec<usize>,
    w: &mut Vec<f64>,
    num: &mut usize,
    limit: usize,
) -> Result<(), &'static str> {
    loop {
        if *num == limit {
            return Err("correction_budget");
        }
        *num += 1;
        let affine = affine_minimum(unit, ids).ok_or("dependent_face")?;
        let mut hit = None;
        for (i, (&old, &new)) in w.iter().zip(&affine).enumerate() {
            if new < 0. {
                let t = old / (old - new);
                if hit.is_none_or(|(_, best)| t < best) {
                    hit = Some((i, t));
                }
            }
        }
        if let Some((i, t)) = hit {
            for (a, &b) in w.iter_mut().zip(&affine) {
                *a = t.mul_add(b - *a, *a);
            }
            w[i] = 0.;
            if !keep_positive(ids, w) {
                return Err("invalid_face_weights");
            }
        } else {
            *w = affine;
            return keep_positive(ids, w)
                .then_some(())
                .ok_or("invalid_face_weights");
        }
    }
}

/// Requires at least one active lane, normalized by the same code as the
/// original search. The bound concerns these represented gradients only.
pub(super) fn refine(
    unit: &[Vec<f64>],
    capture: bool,
    max_corrections: usize,
) -> (Option<CertifiedRay>, CausalLmRoleHullRefinement) {
    use CausalLmRoleRefinementStatus::*;
    let first = unit.iter().position(|g| active(g)).expect("active lane");
    let (mut ids, mut w) = (vec![first], vec![1.]);
    let mut corrections = 0;
    let mut ray = None;
    let (mut status, mut stop) = loop {
        let point = combination(unit, &ids, &w);
        let length = norm(point.iter().copied());
        if length <= COSINE_FLOOR && hull_upper(unit, &ids, &w) <= COSINE_FLOOR {
            break (BelowCosineFloor, "convex_witness");
        }
        let (worst, minimum) = unit
            .iter()
            .enumerate()
            .filter(|(_, g)| active(g))
            .map(|(i, g)| (i, dot(g, &point)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("active lane");
        if minimum > length * COSINE_FLOOR {
            if let Some(lower) = ray_lower(unit, &point) {
                ray = Some(CertifiedRay {
                    vector: point,
                    length,
                    min_cosine: lower,
                });
                break (CommonRay, "verified_ray");
            }
        }
        if ids.contains(&worst) {
            break (Unresolved, "stalled_active_face");
        }
        if ids.len() == MAX_FACE {
            break (Unresolved, "face_limit");
        }
        let (mut next_ids, mut next_w) = (ids.clone(), w.clone());
        next_ids.push(worst);
        next_w.push(0.);
        if let Err(reason) = correct(
            unit,
            &mut next_ids,
            &mut next_w,
            &mut corrections,
            max_corrections,
        ) {
            break (Unresolved, reason);
        }
        if next_ids == ids && next_w == w {
            break (Unresolved, "stalled_active_face");
        }
        (ids, w) = (next_ids, next_w);
    };
    let upper = hull_upper(unit, &ids, &w);
    if status == Unresolved && upper <= COSINE_FLOOR {
        status = BelowCosineFloor;
        stop = "convex_witness";
    }
    let report = CausalLmRoleHullRefinement {
        status,
        stop,
        cosine_floor: COSINE_FLOOR,
        corrections,
        support: ids.into_iter().zip(w).collect(),
        hull_dot_upper: upper,
        ray_dot_lower: ray.as_ref().map(|x| x.min_cosine),
        ray: if capture {
            ray.as_ref().map(|x| x.vector.clone())
        } else {
            None
        },
        normalized_gradients: capture.then(|| unit.to_vec()),
    };
    (ray, report)
}

#[cfg(test)]
mod tests {
    use super::super::common_direction::{
        normalize, search_normalized, DirectionRefusal, MAX_SEARCH_STEPS,
    };
    use super::*;

    #[test]
    fn corrects_a_thin_face_that_the_first_search_does_not_resolve() {
        let mut unit = vec![vec![1., 0.], vec![-1., 1e-6], vec![0., 1.]];
        normalize(&mut unit).unwrap();
        assert_eq!(
            search_normalized(&unit, MAX_SEARCH_STEPS).ray.unwrap_err(),
            DirectionRefusal::DirectionUnresolved,
        );
        let (ray, report) = refine(&unit, true, MAX_CORRECTIONS);
        let ray = ray.unwrap();
        assert_eq!(report.status, CausalLmRoleRefinementStatus::CommonRay);
        assert_eq!(report.stop, "verified_ray");
        assert!(ray.min_cosine > 4e-7 && ray.min_cosine < 6e-7);
        assert!(report.hull_dot_upper >= ray.min_cosine);
        for g in &unit {
            assert!(dot(g, &ray.vector) / ray.length >= ray.min_cosine);
        }
        assert_eq!(report.normalized_gradients.as_ref(), Some(&unit));
        assert_eq!(report.ray, Some(ray.vector));
    }

    #[test]
    fn weights_prove_a_limit_not_exact_infeasibility() {
        let mut unit = vec![vec![0., 0.], vec![1., 0.], vec![-1., 1e-12]];
        normalize(&mut unit).unwrap();
        // The two active rows do have a strict ray; it lies below the floor.
        let thin_ray = [5e-13, 1.];
        assert!(dot(&unit[1], &thin_ray) > 0. && dot(&unit[2], &thin_ray) > 0.);
        let (ray, report) = refine(&unit, false, MAX_CORRECTIONS);
        assert!(ray.is_none());
        assert_eq!(
            report.status,
            CausalLmRoleRefinementStatus::BelowCosineFloor
        );
        assert!(report.hull_dot_upper > 0. && report.hull_dot_upper <= report.cosine_floor);
        assert_eq!(
            report.support.iter().map(|r| r.0).collect::<Vec<_>>(),
            [1, 2]
        );
        assert!(report.support.iter().all(|r| r.1 > 0.));
        assert!(report.normalized_gradients.is_none() && report.ray.is_none());
    }

    #[test]
    fn establishes_a_zero_inside_an_affinely_independent_face() {
        let mut unit = vec![vec![1., 0.], vec![-1., 1.], vec![-1., -1.]];
        normalize(&mut unit).unwrap();
        let (ray, report) = refine(&unit, false, MAX_CORRECTIONS);
        assert!(ray.is_none());
        assert_eq!(
            report.status,
            CausalLmRoleRefinementStatus::BelowCosineFloor
        );
        assert_eq!(report.support.len(), 3);
        assert!(report.hull_dot_upper < 1e-13);
    }
}

//! Bounded minimum-norm search in the convex hull of unit lane gradients.
use super::super::margin::norm;
use crate::causal_lm::{common_geometry::hull::dot, sum::Sum, CausalLmResult};

pub(super) const MAX_SEARCH_STEPS: usize = 128;
pub(super) const COSINE_FLOOR: f64 = 1e-10;
const GAP_TOLERANCE: f64 = 1e-8;

#[derive(Clone, Debug)]
pub(super) struct CertifiedRay {
    pub vector: Vec<f64>,
    pub length: f64,
    pub min_cosine: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DirectionRefusal {
    NoActiveGradient,
    HullNearOrigin,
    DirectionUnresolved,
}

#[derive(Clone)]
pub(super) struct Search {
    pub active_lanes: usize,
    pub steps: usize,
    pub ray: Result<CertifiedRay, DirectionRefusal>,
}

pub(super) fn normalize(unit: &mut [Vec<f64>]) -> CausalLmResult<()> {
    let width = unit.first().map_or(0, Vec::len);
    for grad in unit {
        if width == 0 || grad.len() != width || !grad.iter().all(|v| v.is_finite()) {
            return Err("invalid common role gradient".into());
        }
        let scale = grad.iter().map(|x| x.abs()).fold(0., f64::max);
        if scale != 0. {
            grad.iter_mut().for_each(|v| *v /= scale);
            let length = norm(grad.iter().copied());
            grad.iter_mut().for_each(|v| *v /= length);
        }
    }
    Ok(())
}

pub(super) fn active(grad: &[f64]) -> bool {
    grad.iter().any(|&v| v != 0.)
}

pub(super) fn search(mut unit: Vec<Vec<f64>>, max_steps: usize) -> CausalLmResult<Search> {
    normalize(&mut unit)?;
    Ok(search_normalized(&unit, max_steps))
}

pub(super) fn search_normalized(unit: &[Vec<f64>], max_steps: usize) -> Search {
    start(unit, &active_indices(unit), max_steps).0
}

/// Keep the exact original summation order, tie breaking and lane count.
/// Only the immutable gradient vectors, not the votes, are shared.
pub(super) fn search_pairs(
    mut unit: Vec<Vec<f64>>,
    slots: &[usize],
    max_steps: usize,
) -> CausalLmResult<Search> {
    normalize(&mut unit)?;
    let mut lanes = Vec::with_capacity(2 * slots.len());
    for &slot in slots {
        for i in [2 * slot, 2 * slot + 1] {
            if active(&unit[i]) {
                lanes.push(i);
            }
        }
    }
    Ok(start(&unit, &lanes, max_steps).0)
}

struct Boundary {
    point: Vec<f64>,
    length: f64,
    worst: usize,
    minimum: f64,
}

/// Own the normalized lanes and the exact search point at an unresolved cap.
/// The boundary scan has already found the next worst lane.
pub(super) struct PreparedSearch {
    unit: Vec<Vec<f64>>,
    active: Vec<usize>,
    first: Search,
    boundary: Option<Boundary>,
}

impl PreparedSearch {
    pub(super) fn new(mut unit: Vec<Vec<f64>>) -> CausalLmResult<Self> {
        normalize(&mut unit)?;
        let active = active_indices(&unit);
        let (first, boundary) = start(&unit, &active, MAX_SEARCH_STEPS);
        Ok(Self {
            unit,
            active,
            first,
            boundary,
        })
    }

    pub(super) fn first(&self) -> &Search {
        &self.first
    }

    pub(super) fn normalized(&self) -> &[Vec<f64>] {
        &self.unit
    }

    pub(super) fn extend(&self, extra_steps: usize) -> Search {
        let Some(boundary) = self.boundary.as_ref().filter(|_| extra_steps > 0) else {
            return self.first.clone();
        };
        let mut point = boundary.point.clone();
        if !advance(
            &mut point,
            &self.unit[boundary.worst],
            boundary.length,
            boundary.minimum,
        ) {
            return self.first.clone();
        }
        solve(
            &self.unit,
            &self.active,
            point,
            self.first.steps + 1,
            self.first.steps + extra_steps,
        )
        .0
    }
}

fn active_indices(unit: &[Vec<f64>]) -> Vec<usize> {
    unit.iter()
        .enumerate()
        .filter_map(|(i, grad)| active(grad).then_some(i))
        .collect()
}

fn start(unit: &[Vec<f64>], active: &[usize], max_steps: usize) -> (Search, Option<Boundary>) {
    let n = active.len();
    if n == 0 {
        return (
            Search {
                active_lanes: 0,
                steps: 0,
                ray: Err(DirectionRefusal::NoActiveGradient),
            },
            None,
        );
    }
    let point = (0..unit[active[0]].len())
        .map(|j| {
            let mut total = Sum::default();
            for &i in active {
                total.add(unit[i][j]);
            }
            total.value() / n as f64
        })
        .collect();
    solve(unit, active, point, 0, max_steps)
}

fn solve(
    unit: &[Vec<f64>],
    active: &[usize],
    mut point: Vec<f64>,
    mut steps: usize,
    limit: usize,
) -> (Search, Option<Boundary>) {
    let mut boundary = None;
    let mut best: Option<CertifiedRay> = None;
    let stop = loop {
        let length = norm(point.iter().copied());
        if length <= COSINE_FLOOR {
            break DirectionRefusal::HullNearOrigin;
        }
        let mut worst = active[0];
        let mut minimum = dot(&unit[worst], &point);
        for &i in &active[1..] {
            let score = dot(&unit[i], &point);
            if score < minimum {
                minimum = score;
                worst = i;
            }
        }
        let cosine = (minimum / length).clamp(-1., 1.);
        if cosine > COSINE_FLOOR && best.as_ref().is_none_or(|b| cosine > b.min_cosine) {
            best = Some(CertifiedRay {
                vector: point.clone(),
                length,
                min_cosine: cosine,
            });
        }
        // The hull point's norm upper-bounds the best worst-lane cosine.
        // A positive directly measured cosine certifies ascent without convergence.
        if steps == limit {
            if best.is_none() {
                boundary = Some(Boundary {
                    point,
                    length,
                    worst,
                    minimum,
                });
            }
            break DirectionRefusal::DirectionUnresolved;
        }
        if (best.is_some() && length - cosine <= GAP_TOLERANCE)
            || !advance(&mut point, &unit[worst], length, minimum)
        {
            break DirectionRefusal::DirectionUnresolved;
        }
        steps += 1;
    };
    (
        Search {
            active_lanes: active.len(),
            steps,
            ray: best.ok_or(stop),
        },
        boundary,
    )
}

fn advance(point: &mut [f64], worst: &[f64], length: f64, minimum: f64) -> bool {
    let chord = norm(worst.iter().zip(point.iter()).map(|(&g, &p)| g - p));
    let gap = length * length - minimum;
    if chord == 0. || gap <= 0. {
        return false;
    }
    let fraction = (gap / (chord * chord)).min(1.);
    for (x, &target) in point.iter_mut().zip(worst) {
        *x = fraction.mul_add(target - *x, *x);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_pairs_match_expanded_search_including_inactive_lanes() {
        let unique = vec![vec![0., -0.], vec![3., 0.], vec![-2., 1.], vec![0., 0.]];
        let order = [0, 1, 0, 0];
        let expanded = order
            .iter()
            .flat_map(|&i| [unique[2 * i].clone(), unique[2 * i + 1].clone()])
            .collect::<Vec<_>>();
        for limit in [0, MAX_SEARCH_STEPS] {
            let a = search_pairs(unique.clone(), &order, limit).unwrap();
            let b = search(expanded.clone(), limit).unwrap();
            assert_eq!(a.active_lanes, 4);
            assert_eq!(a.active_lanes, b.active_lanes);
            assert_eq!(a.steps, b.steps);
            match (a.ray, b.ray) {
                (Ok(x), Ok(y)) => {
                    assert_eq!(x.vector, y.vector);
                    assert_eq!(x.length.to_bits(), y.length.to_bits());
                    assert_eq!(x.min_cosine.to_bits(), y.min_cosine.to_bits());
                }
                (Err(x), Err(y)) => assert_eq!(x, y),
                _ => panic!("indexed and expanded search decisions differ"),
            }
        }
    }

    #[test]
    fn common_direction_certifies_more_than_eight_lanes_despite_scale_and_repetition() {
        let mut gradients = vec![vec![1e100, 0.]; 126];
        gradients.push(vec![-1e-90, 2e-90]);
        gradients.push(vec![0., -0.]);
        let result = search(gradients, MAX_SEARCH_STEPS).unwrap();
        assert_eq!(result.active_lanes, 127);
        assert!((1..=MAX_SEARCH_STEPS).contains(&result.steps));
        let ray = result.ray.unwrap();
        let a = ray.vector[0] / ray.length;
        let b = (-ray.vector[0] + 2. * ray.vector[1]) / (5f64.sqrt() * ray.length);
        assert!(a.min(b) > 0.52);
        assert!((ray.min_cosine - a.min(b)).abs() < 1e-12);
    }

    #[test]
    fn common_direction_separates_stationarity_opposition_and_search_exhaustion() {
        use DirectionRefusal::*;
        let result = search(vec![vec![0., -0.]], MAX_SEARCH_STEPS).unwrap();
        assert_eq!(result.active_lanes, 0);
        assert_eq!(result.ray.unwrap_err(), NoActiveGradient);
        let result = search(vec![vec![1., 0.], vec![-2., 0.]], MAX_SEARCH_STEPS).unwrap();
        assert_eq!(result.ray.unwrap_err(), HullNearOrigin);
        let gradients = vec![vec![1., 0.], vec![1., 0.], vec![-2., 1.]];
        let result = search(gradients.clone(), 0).unwrap();
        assert_eq!(result.ray.unwrap_err(), DirectionUnresolved);
        assert!(search(gradients, MAX_SEARCH_STEPS).unwrap().ray.is_ok());
        assert!(search(vec![vec![f64::INFINITY]], MAX_SEARCH_STEPS).is_err());
    }

    #[test]
    fn common_direction_normalizes_representable_extremes_before_forming_the_hull() {
        let tiny = f64::from_bits(1);
        let ray = search(vec![vec![tiny, tiny], vec![f64::MAX, f64::MAX]], 0)
            .unwrap()
            .ray
            .unwrap();
        assert_eq!(ray.vector[0], ray.vector[1]);
        assert!((ray.length - 1.).abs() < 1e-15);
        assert!((ray.min_cosine - 1.).abs() < 1e-15);
    }
}

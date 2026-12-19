// SPDX-License-Identifier: AGPL-3.0-or-later
//! Nearest descent direction that does not oppose any reference gradient.
use super::{direction::Slopes, product, CausalLmResult, MAX_VALUES};
use crate::causal_lm::common_geometry::hull::{dot, norm};

pub(super) fn admit(n: usize, [d, w]: [usize; 2], scratch: usize) -> CausalLmResult<()> {
    product(&[n, d, w + 1], scratch, "prompt chart gradients")?;
    product(&[n, n], scratch, "prompt QR factor")?;
    product(&[n, n, d, w], 16 * MAX_VALUES, "prompt gradient products")?;
    Ok(())
}

pub(super) struct Report {
    pub norm: f64,
    pub cosine: Option<f64>,
    pub conflicts: usize,
}

// For unit training gradient g and unit reference rows H, project g onto
// Hx >= 0. Its dual minimizes ||g + H^T a|| for a >= 0. Solve only the
// active equalities by QR, without squaring a narrow cone's condition number.
struct Axis {
    id: usize,
    q: Vec<f64>,
    column: Vec<f64>,
    alpha: f64,
}

fn axis(rows: &[Slopes], basis: &[Axis], id: usize) -> CausalLmResult<Axis> {
    let mut q = rows[id].values.clone();
    let mut column = vec![0.; basis.len()];
    for _ in 0..2 {
        for (c, a) in column.iter_mut().zip(basis) {
            let v = dot(&a.q, &q);
            *c += v;
            for (x, y) in q.iter_mut().zip(&a.q) {
                *x -= v * y;
            }
        }
    }
    let size = norm(&q);
    if !size.is_finite() || size <= 1e-10 {
        return Err("unresolved per-prompt margin axis".into());
    }
    column.push(size);
    for v in &mut q {
        *v /= size;
    }
    Ok(Axis {
        id,
        q,
        column,
        alpha: 0.,
    })
}

fn project(g: &[f64], rows: &[Slopes]) -> CausalLmResult<Vec<f64>> {
    let mut basis = Vec::<Axis>::new();
    let mut point = g.to_vec();
    let mut budget = 3 * rows.len();
    loop {
        // Add the most violated halfspace. Inactive duplicates do not
        // change the projection, and a violated row cannot lie in the span.
        let (id, gap) = rows
            .iter()
            .enumerate()
            .map(|(i, r)| (i, dot(&point, &r.values)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or("missing per-prompt margin axes")?;
        if gap >= -1e-12 {
            // Certify stationarity and complementarity in slope coordinates,
            // not just in the possibly ill-conditioned triangular system.
            let mut residual = g.to_vec();
            for a in &basis {
                for (x, h) in residual.iter_mut().zip(&rows[a.id].values) {
                    *x += a.alpha * h;
                }
            }
            for (x, y) in residual.iter_mut().zip(&point) {
                *x -= y;
            }
            if norm(&residual) <= 1e-10 && (dot(g, &point) - dot(&point, &point)).abs() <= 1e-10 {
                return Ok(point);
            }
            return Err("uncertified per-prompt margin projection".into());
        }
        budget = budget
            .checked_sub(1)
            .ok_or("per-prompt projection exceeded work limit")?;
        basis.push(axis(rows, &basis, id)?);
        loop {
            let mut target: Vec<_> = basis.iter().map(|a| -dot(&a.q, g)).collect();
            for i in (0..target.len()).rev() {
                let v = target[i] / basis[i].column[i];
                target[i] = v;
                for (x, c) in target[..i].iter_mut().zip(&basis[i].column) {
                    *x -= v * c;
                }
            }
            // If an old multiplier would go negative, move only to the
            // first boundary, drop that constraint and refit the face.
            let blocker = basis
                .iter()
                .zip(&target)
                .enumerate()
                .filter(|(_, (_, v))| **v <= 0.)
                .map(|(i, (a, v))| {
                    (
                        i,
                        if a.alpha == 0. {
                            0.
                        } else {
                            a.alpha / (a.alpha - v)
                        },
                    )
                })
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((remove, fraction)) = blocker {
                for (a, v) in basis.iter_mut().zip(target) {
                    a.alpha = (a.alpha + fraction * (v - a.alpha)).max(0.);
                }
                basis.remove(remove);
                budget = budget
                    .checked_sub(basis.len() - remove)
                    .ok_or("per-prompt projection exceeded work limit")?;
                for j in remove..basis.len() {
                    let mut replacement = axis(rows, &basis[..j], basis[j].id)?;
                    replacement.alpha = basis[j].alpha;
                    basis[j] = replacement;
                }
            } else {
                point.copy_from_slice(g);
                for (a, v) in basis.iter_mut().zip(target) {
                    a.alpha = v;
                    let coefficient = dot(&a.q, g);
                    for (x, q) in point.iter_mut().zip(&a.q) {
                        *x -= coefficient * q;
                    }
                }
                break;
            }
        }
    }
}

pub(super) fn steer(
    training: &mut Slopes,
    mut rows: Vec<Slopes>,
    strength: f64,
) -> CausalLmResult<Report> {
    if rows.is_empty() || rows.iter().any(|r| r.values.len() != training.values.len()) {
        return Err("invalid per-prompt gradient shape".into());
    }
    if let [one] = rows.as_slice() {
        let cosine = training.steer(one, strength)?;
        return Ok(Report {
            norm: one.norm,
            cosine,
            conflicts: usize::from(cosine.is_some_and(|x| x < 0.)),
        });
    }
    rows.retain(|r| r.norm > 0.);
    let mut report = Report {
        norm: rows.iter().map(|r| r.norm).fold(0., f64::max),
        cosine: None,
        conflicts: 0,
    };
    if training.norm == 0. || rows.is_empty() {
        return Ok(report);
    }
    for r in &mut rows {
        for x in &mut r.values {
            *x /= r.norm;
        }
        let cosine = (dot(&training.values, &r.values) / training.norm).clamp(-1., 1.);
        report.conflicts += usize::from(cosine < 0.);
        if report
            .cosine
            .is_none_or(|old| cosine < old || (cosine == old && r.norm > report.norm))
        {
            report.cosine = Some(cosine);
            report.norm = r.norm;
        }
    }
    if report.conflicts == 0 {
        return Ok(report);
    }
    let g: Vec<_> = training.values.iter().map(|x| x / training.norm).collect();
    let point = project(&g, &rows)?;
    for ((v, x), original) in training.values.iter_mut().zip(point).zip(g) {
        *v += strength * training.norm * (x - original);
    }
    training.refresh(training.norm)?;
    // Do not magnify a tiny negative residual into a harmful full step.
    if strength == 1.
        && training.norm > 0.
        && rows
            .iter()
            .any(|r| dot(&training.values, &r.values) < -2e-6 * training.norm)
    {
        return Err("unstable per-prompt margin projection".into());
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(x: f64, y: f64, z: f64) -> Slopes {
        Slopes {
            norm: x.hypot(y).hypot(z),
            values: vec![x, y, z],
        }
    }

    #[test]
    fn aligned_mean_can_hide_a_conflict() {
        let mut g = v(3., 4., 0.);
        let mean = steer(&mut g, vec![v(0.5, 0., 0.)], 1.).unwrap();
        assert_eq!(mean.conflicts, 0);
        assert_eq!(g.values, [3., 4., 0.]);
        let report = steer(&mut g, vec![v(2., 0., 0.), v(-1., 0., 0.)], 1.).unwrap();
        assert_eq!(
            (report.conflicts, report.cosine, report.norm),
            (1, Some(-0.6), 1.)
        );
        assert_eq!(g.values, [0., 4., 0.]);
        let mut g = v(3., 4., 0.);
        steer(&mut g, vec![v(-1., 0., 0.), v(2., 0., 0.)], 0.5).unwrap();
        assert_eq!(g.values, [1.5, 4., 0.]);
    }

    #[test]
    fn rechecks_oblique_constraints_including_initially_satisfied_rows() {
        // x >= 0 and y >= x: clipping y - x first would violate x >= 0.
        for rows in [
            vec![v(-1., 1., 0.), v(1., 0., 0.)],
            vec![v(1., 0., 0.), v(-2., 2., 0.), v(1., 0., 0.), v(0., 0., 0.)],
        ] {
            let mut g = v(1., -3., 2.);
            let report = steer(&mut g, rows, 1.).unwrap();
            assert_eq!(report.conflicts, 1);
            assert!(g.values[0].hypot(g.values[1]) < 1e-10);
            assert_eq!(g.values[2], 2.);
        }
        let mut g = v(-1., -2., 0.);
        steer(&mut g, vec![v(1., 0., 0.), v(0., 1., 0.)], 1.).unwrap();
        assert_eq!(g.norm, 0.);
    }

    #[test]
    fn releases_a_constraint_when_its_multiplier_turns_negative() {
        // The most negative initial cosine is x >= 0. Both tilted
        // constraints then force x strictly positive at the closest point.
        let rows = vec![v(1., 0., 0.), v(1., 1., 0.3), v(1., -1., 0.3)];
        let mut g = v(-1., 0., -1.);
        steer(&mut g, rows, 1.).unwrap();
        let expected = 0.7 / 1.09;
        assert!((g.values[0] - 0.3 * expected).abs() < 1e-12);
        assert!(g.values[1].abs() < 1e-12);
        assert!((g.values[2] + expected).abs() < 1e-12);
    }

    #[test]
    fn resolves_narrow_cones_but_rejects_excess_work_or_unresolved_axes() {
        assert!(admit(128, [1, 4], MAX_VALUES).is_ok());
        assert!(admit(128, [1, 4], 1024).is_err());
        assert!(admit(128, [4, 1024], MAX_VALUES).is_err());
        let mut g = v(0., -1., 0.);
        let rows = vec![v(1., 0., 0.), v(-1., 0.001, 0.)];
        steer(&mut g, rows, 1.).unwrap();
        assert_eq!(g.norm, 0.);
        let mut g = v(0., -1., 0.);
        let unresolved = vec![v(1., 0., 0.), v(-1., 1e-11, 0.)];
        assert!(steer(&mut g, unresolved, 1.).is_err());
        assert_eq!(g.values, [0., -1., 0.]);
    }
}

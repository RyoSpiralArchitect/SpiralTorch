//! Separate the two positive observations from their two rivals using a single local direction.
use super::{dot, Axis, CausalLmResult, Scalar};
use std::cmp::Ordering;

type Observation = (Vec<f32>, Vec<f32>, f64);
fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn cmp(a: &Observation, b: &Observation) -> Ordering {
    a.0.iter()
        .chain(&a.1)
        .zip(b.0.iter().chain(&b.1))
        .map(|(x, y)| {
            if x == y {
                Ordering::Equal
            } else {
                x.total_cmp(y)
            }
        })
        .find(|o| *o != Ordering::Equal)
        .unwrap_or(Ordering::Equal)
}

pub(super) fn fit(a: &Observation, b: &Observation) -> CausalLmResult<Axis> {
    let width = a.0.len();
    if width == 0
        || [&a.0, &a.1, &b.0, &b.1]
            .iter()
            .any(|v| v.len() != width || !v.iter().all(|x| x.is_finite()))
    {
        return Err("invalid paired governor coordinates".into());
    }
    let (a, b) = match cmp(a, b) {
        Ordering::Equal => return Err("paired support needs two distinct contrasts".into()),
        Ordering::Less => (a, b),
        Ordering::Greater => (b, a),
    };
    // Closest points between the positive and rival line segments. The four edges
    // cover endpoints, parallel and collapsed segments; the fifth case is interior.
    let diff = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(&a, &b)| f64::from(a) - f64::from(b))
            .collect::<Vec<_>>()
    };
    let u = diff(&b.0, &a.0);
    let v = diff(&b.1, &a.1);
    let w = diff(&a.0, &a.1);
    let (uu, vv, uv, wu, wv) = (
        inner(&u, &u),
        inner(&v, &v),
        inner(&u, &v),
        inner(&w, &u),
        inner(&w, &v),
    );
    let proj = |n: f64, d: f64| if d > 0. { (n / d).clamp(0., 1.) } else { 0. };
    let mut pairs = vec![
        (0., proj(wv, vv)),
        (1., proj(wv + uv, vv)),
        (proj(-wu, uu), 0.),
        (proj(uv - wu, uu), 1.),
    ];
    if vv > 0. {
        // Eliminate the rival parameter rather than subtracting nearly equal Gram determinants.
        let orth = |x: &[f64], k: f64| x.iter().zip(&v).map(|(x, v)| x - k * v).collect::<Vec<_>>();
        let z = orth(&u, uv / vv);
        let denom = inner(&z, &z);
        if denom > 0. {
            let s = -inner(&orth(&w, wv / vv), &z) / denom;
            let t = (wv + s * uv) / vv;
            if (0.0..=1.).contains(&s) && (0.0..=1.).contains(&t) {
                pairs.push((s, t));
            }
        }
    }
    let direction = pairs
        .into_iter()
        .map(|(s, t)| {
            (0..width)
                .map(|i| w[i] + s * u[i] - t * v[i])
                .collect::<Vec<_>>()
        })
        .map(|v| (inner(&v, &v), v))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap()
        .1;
    let scale = direction.iter().map(|v| v.abs()).fold(0., f64::max);
    if scale == 0. {
        return Err("paired governor contrasts are not linearly separable".into());
    }
    let q: Vec<_> = direction
        .iter()
        .map(|&v| (127. * v / scale).round() as i8)
        .collect();
    // Check separation AFTER quantization. Do not install a weak fallback if it was lost.
    let hi = dot(&q, &a.0).min(dot(&q, &b.0));
    let lo = dot(&q, &a.1).max(dot(&q, &b.1));
    if hi <= lo {
        return Err("no common margin on the stored governor direction".into());
    }
    Ok(Axis {
        q,
        lo: Scalar::new(lo),
        hi: Scalar::new(hi),
        amplitude: Scalar::new(a.2.max(b.2)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(g: &[f32], b: &[f32]) -> Observation {
        (g.to_vec(), b.to_vec(), 1.)
    }
    #[test]
    fn interior_margin_ignores_both_independent_nuisance_directions() {
        let a = row(&[2., -3., 0.], &[-1., 0., -7.]);
        let b = row(&[2., 4., 0.], &[-1., 0., 2.]);
        let axis = fit(&a, &b).unwrap();
        assert_eq!(axis.q, [127, 0, 0]);
        assert_eq!(axis.delta(&[0.5, 999., -888.]), 0.);
        assert_eq!(
            serde_json::to_string(&axis).unwrap(),
            serde_json::to_string(&fit(&b, &a).unwrap()).unwrap()
        );
    }
    #[test]
    fn edge_and_collapsed_segments_separate_and_reject_crossing_or_replayed_pairs() {
        for (a, b) in [
            (row(&[3., 1.], &[1., 0.]), row(&[6., 2.], &[1., 0.])),
            (row(&[3., 2.], &[-3., 0.]), row(&[4., 2.], &[-1., 0.])),
            (row(&[3., 0.], &[2., 0.]), row(&[4., 0.], &[1., 0.])),
        ] {
            let axis = fit(&a, &b).unwrap();
            for o in [&a, &b] {
                assert_eq!(axis.delta(&o.0), 1.);
                assert_eq!(axis.delta(&o.1), -1.);
            }
        }
        let a = row(&[-1., 0.], &[0., -1.]);
        let b = row(&[1., 0.], &[0., 1.]);
        assert!(fit(&a, &b).is_err());
        assert!(fit(&a, &a).is_err());
        assert!(fit(&row(&[1., -0.], &[0., 2.]), &row(&[1., 0.], &[-0., 2.])).is_err());
        assert!(fit(&row(&[1.], &[0.]), &row(&[0.], &[-1.])).is_err());
    }
    #[test]
    fn exactly_separable_but_unrepresentable_direction_fails_closed() {
        let a = row(&[1., -1000.], &[0., -1000.]);
        let b = row(&[-3., 1000.], &[-4., 1000.]);
        assert!(fit(&a, &b).is_err());
    }
}

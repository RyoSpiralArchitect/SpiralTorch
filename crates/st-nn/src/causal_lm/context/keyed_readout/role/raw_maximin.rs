//! A common ascent direction in raw margin units, not equal-angle geometry.
use super::norm;
use crate::causal_lm::common_geometry::hull::dot;

pub(super) fn ray(a: &[f64], b: &[f64], norms: [f64; 2]) -> (Vec<f64>, f64) {
    let none = || (Vec::new(), 0.);
    if !norms.iter().all(|n| n.is_finite() && *n > 0.) {
        return none();
    }
    let (strong, weak, large, small) = if norms[0] >= norms[1] {
        (a, b, norms[0], norms[1])
    } else {
        (b, a, norms[1], norms[0])
    };
    let ratio = small / large;
    if ratio == 0. {
        return none();
    }
    let u: Vec<_> = strong.iter().map(|x| x / large).collect();
    let v: Vec<_> = weak.iter().map(|x| x / small).collect();
    // For unit gradients, h = 1 - cos(theta). The chord retains small angles.
    let chord = norm(u.iter().zip(&v).map(|(x, y)| x - y));
    let h = 0.5 * chord * chord;
    let gap = 1. - ratio;
    let (wu, wv) = if h <= gap {
        (0., 1.) // the weaker endpoint already maximizes both lanes' minimum
    } else {
        // An interior optimum equalizes u.d / ratio and v.d.
        let (x, y) = (h - gap, gap + ratio * h);
        (x / (x + y), y / (x + y))
    };
    let direction: Vec<_> = u.iter().zip(&v).map(|(x, y)| wu * x + wv * y).collect();
    let n = norm(direction.iter().copied());
    if n == 0. || !n.is_finite() {
        return none();
    }
    // Measured worst slope is a lower bound. The corresponding convex combination
    // of the raw gradients gives an upper bound in units of the weaker norm.
    let lower = ((dot(&u, &direction) / n) / ratio).min(dot(&v, &direction) / n);
    let upper = n / (wv + ratio * wu);
    if !lower.is_finite() || lower <= 0. || (upper - lower).abs() > 1e-10 * upper {
        return none();
    }
    (direction, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(a: &[f64], b: &[f64]) -> Option<Vec<f64>> {
        let (p, n) = ray(a, b, [norm(a.iter().copied()), norm(b.iter().copied())]);
        (n > 0.).then(|| p.into_iter().map(|x| x / n).collect())
    }

    #[test]
    fn unequal_orthogonal_gradients_equalize_raw_gains() {
        for scale in [1e-150, 1., 1e150] {
            let (a, b) = ([16. * scale, 0.], [0., scale]);
            let p = unit(&a, &b).unwrap();
            assert_eq!(Some(p.clone()), unit(&b, &a));
            assert!((p[1] - 16. * p[0]).abs() < 1e-13);
            assert!((p[1] - 16. / 257f64.sqrt()).abs() < 1e-13);
            assert!(p[1] > 1. / 2f64.sqrt()); // strictly better than the equal-angle ray
        }
    }

    #[test]
    fn handles_endpoint_opposition_and_stationarity() {
        assert_eq!(unit(&[2., 1.], &[1., 0.]).unwrap(), [1., 0.]);
        assert_eq!(unit(&[2., 0.], &[2., 0.]).unwrap(), [1., 0.]);
        assert!(unit(&[2., 0.], &[-1., 0.]).is_none());
        assert!(unit(&[2., 0.], &[0., 0.]).is_none());
        let p = unit(&[2., 0.], &[-1., 1.]).unwrap();
        assert!(p[0] > 0. && (2. * p[0] - (p[1] - p[0])).abs() < 1e-13);
    }
}

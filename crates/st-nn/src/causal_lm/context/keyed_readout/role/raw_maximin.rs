//! A common ascent direction in raw margin units, not equal-angle geometry.
use super::norm;

// For a unit step, either lane's slope is an upper bound on the worse slope.
// Thus every convex combination of the raw gradients bounds the optimum from
// above by its norm. Enclose both sides independently of the ray construction.
fn certified(strong: &[f64], weak: &[f64], d: &[f64], weight: f64) -> bool {
    if !(0.0..=1.0).contains(&weight) {
        return false;
    }
    let top = strong.iter().chain(weak).fold(0f64, |m, x| m.max(x.abs()));
    let power = f64::from_bits(top.to_bits() & (0x7ff_u64 << 52)).max(f64::MIN_POSITIVE);
    let (mut a_lo, mut b_lo, mut d2_hi, mut hull2_hi) = (0., 0., 0., 0.);
    for ((&a, &b), &x) in strong.iter().zip(weak).zip(d) {
        let (p, q) = (a / power, b / power);
        // Power-of-two scaling is exact unless it rounds into the subnormal range.
        if (a != 0. && !p.is_normal()) || (b != 0. && !q.is_normal()) {
            return false;
        }
        a_lo = p.mul_add(x, a_lo).next_down();
        b_lo = q.mul_add(x, b_lo).next_down();
        d2_hi = x.mul_add(x, d2_hi).next_up();
        // The exact dual coordinate is q + weight*(p-q), including when p and
        // q almost cancel. The retained interval also encloses subtraction error.
        let m = if weight == 0. {
            q.abs()
        } else if weight == 1. {
            p.abs()
        } else {
            let delta = p - q;
            let lo = weight.mul_add(delta.next_down(), q).next_down();
            let hi = weight.mul_add(delta.next_up(), q).next_up();
            lo.abs().max(hi.abs())
        };
        hull2_hi = m.mul_add(m, hull2_hi).next_up();
    }
    let lower = (a_lo.min(b_lo) / d2_hi.sqrt().next_up()).next_down();
    let upper = hull2_hi.sqrt().next_up();
    lower > 0. && upper.is_finite() && lower >= (upper * (1. - 1e-10)).next_up()
}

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
    let weight = (ratio * wu) / (wv + ratio * wu);
    if !certified(strong, weak, &direction, weight) {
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

    #[test]
    fn normalized_cancellation_cannot_certify_a_raw_descent_or_a_false_upper_bound() {
        let k = 2f64.powi(58);
        let n = 3. * 2f64.powi(51);
        for (a, b) in [
            ([k, 7. * k, -8. * k, -1.], [1.; 4]),
            ([n + 1., n, n + 2., n], [-n, -n - 1., -n, -n - 2.]),
        ] {
            assert!(unit(&a, &b).is_none());
            assert!(unit(&b, &a).is_none());
        }
    }
}

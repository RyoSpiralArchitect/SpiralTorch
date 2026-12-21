// SPDX-License-Identifier: AGPL-3.0-or-later
//! Two witnesses can veto each other, not authenticate each other.

pub(super) fn agreement(anchor: &[f32], a: &[f32], b: &[f32], query: &[f32]) -> f64 {
    let mutual = super::agreement(anchor, a, b);
    if mutual <= 0. {
        return 0.;
    }
    let left = super::agreement(anchor, a, query);
    let right = super::agreement(anchor, b, query);
    if left == 0. || right == 0. || left.signum() != right.signum() {
        return 0.;
    }
    mutual * left.abs().min(right.abs()).copysign(left)
}

#[cfg(test)]
mod tests {
    use super::super::agreement as single;
    use super::agreement;

    #[test]
    fn weaker_reference_limits_both_signs() {
        let o = [1., 0., 0.];
        let a = [4., 3., 0.];
        let b = [3., 4., 0.];
        for sign in [1., -1.] {
            let q = [4., sign * 3., 0.];
            let evidence = agreement(&o, &a, &b, &q);
            assert!((evidence - f64::from(sign) * 0.96 * 0.96).abs() < 1e-14);
            assert_eq!(evidence, agreement(&o, &b, &a, &q));
            assert!(evidence.abs() <= single(&o, &b, &q).abs());
            assert_eq!(agreement(&o, &a, &a, &q), single(&o, &a, &q));
        }
    }

    #[test]
    fn veto_is_independent_of_query_agreement() {
        let o = [1., 0., 0.];
        let a = [1., 1., 2.];
        let b = [1., 1., -2.];
        let q = [1., 1., 0.];
        assert!(single(&o, &a, &q) > 0. && single(&o, &b, &q) > 0.);
        assert_eq!(agreement(&o, &a, &b, &q), 0.);
        let c = [1., 2., 1.];
        let d = [1., 2., -1.];
        assert!(single(&o, &c, &d) > 0.);
        for x in [o, [1., 0., 1.], [1., 1., 2.], [0.; 3], [-1., 2., 0.]] {
            assert_eq!(agreement(&o, &c, &d, &x), 0.);
        }
        assert_eq!(agreement(&o, &o, &d, &q), 0.);
    }
}

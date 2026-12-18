// SPDX-License-Identifier: AGPL-3.0-or-later
//! Odd part of the Poincare score under reflection through the ball origin.
use crate::compensated::Sum;

pub(super) struct Pair {
    c: f64,
    a: f64,
    b: f64,
    plus: f64,
    minus: f64,
    delta: f64,
}

impl Pair {
    pub(super) fn new(x: &[f32], y: &[f32], c: f64, a: f64, b: f64, dot: &mut Sum) -> Self {
        let (mut plus, mut minus) = (0., 0.);
        dot.clear();
        for (&u, &v) in x.iter().zip(y) {
            let (u, v) = (f64::from(u), f64::from(v));
            plus += (u + v).powi(2);
            minus += (u - v).powi(2);
            // f32 products are exact in f64. Retain the residual even if
            // the two squared lengths round to the same f64.
            dot.add(u * v);
        }
        let scale = c / (a * b);
        Self {
            c,
            a,
            b,
            plus: scale * plus,
            minus: scale * minus,
            delta: 4. * scale * dot.total(),
        }
    }

    pub(super) fn score(&self) -> f64 {
        if self.delta == 0. {
            return 0.;
        }
        let (p, m) = (self.plus.sqrt(), self.minus.sqrt());
        // For A=asinh(p), B=asinh(m), sinh(A-B) sinh(A+B) = p^2-m^2.
        let sinh_sum = p * (1. + self.minus).sqrt() + m * (1. + self.plus).sqrt();
        let difference = (self.delta / sinh_sum).asinh();
        (2. / self.c) * difference * (p.asinh() + m.asinh())
    }

    /// Coefficients of dS/dx = xx*x + xy*y and dS/dy = yy*y + xy*x.
    pub(super) fn partials(&self) -> [f64; 3] {
        let kernel = |v| super::radial_terms(v).1;
        let (p, m) = (self.plus, self.minus);
        let (kp, km) = (kernel(p), kernel(m));
        let v = 0.5 * (p + m);
        // K(v) = d asinh(sqrt(v))^2 / dv. Near orthogonality the
        // differences of K and v*K lose their low bits. The symmetric
        // derivative has relative truncation error O((delta/(1+v))^2).
        let (dk, dvk) = if self.delta.abs() < 1e-5 * (1. + v) {
            let k = kernel(v);
            let change = if v < 1e-4 {
                self.delta * (-2. / 3. + v * (16. / 15. - v * (48. / 35.)))
            } else {
                (self.delta / (2. * v)) * (1. - (1. + 2. * v) * k) / (1. + v)
            };
            (change, self.delta * (1. + k) / (2. * (1. + v)))
        } else {
            (kp - km, p * kp - m * km)
        };
        let base = 4. / (self.a * self.b);
        [
            base * dk + 4. * dvk / self.a,
            base * dk + 4. * dvk / self.b,
            base * (kp + km),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        gain, metric_channel_rows, metric_channel_vjp,
        MetricChannels::{OddPoincare, OddPoincarePast},
        PoincareError,
    };

    fn distance(x: &[f64], y: &[f64], sign: f64, c: f64) -> f64 {
        let margin = |u: &[f64]| 1. - c * u.iter().map(|v| v * v).sum::<f64>();
        let square = x
            .iter()
            .zip(y)
            .map(|(a, b)| (a - sign * b).powi(2))
            .sum::<f64>();
        (1. + 2. * c * square / (margin(x) * margin(y)))
            .acosh()
            .powi(2)
            / c
    }

    #[test]
    fn antipodes_are_opposite_and_suffixes_match_every_head() {
        let points = [0.2, 0.3, -0.2, -0.3, 0., 0., 0.4, -0.1];
        let gains = [-0.3, 1.];
        let mut full = [f32::NAN; 64];
        metric_channel_rows(OddPoincare, [1, 4, 2], 4, -0.75, &points, &gains, &mut full).unwrap();
        let mut tail = [f32::NAN; 32];
        metric_channel_rows(OddPoincare, [1, 4, 2], 2, -0.75, &points, &gains, &mut tail).unwrap();
        for (h, raw) in gains.into_iter().enumerate() {
            let head = &full[32 * h..32 * h + 32];
            assert_eq!(&head[16..], &tail[16 * h..16 * h + 16]);
            assert_eq!(head[24], -head[26]);
            assert!(head[30] > 0.);
            let p = points.map(f64::from);
            for q in 0..4 {
                for k in 0..4 {
                    let (x, y) = (&p[2 * q..2 * q + 2], &p[2 * k..2 * k + 2]);
                    let expected = if k <= q {
                        gain(raw).0 * (distance(x, y, -1., 0.75) - distance(x, y, 1., 0.75)) / 2.
                    } else {
                        0.
                    };
                    let i = 2 * (4 * q + k);
                    assert!((f64::from(head[i]) - expected).abs() < 2e-6);
                    assert_eq!(head[i], -head[i + 1]);
                }
            }
        }
        assert_eq!(
            metric_channel_rows(
                OddPoincare,
                [1, 2, 1],
                1,
                -1.,
                &[1., 0.],
                &[0.],
                &mut [0.; 4]
            ),
            Err(PoincareError::Domain)
        );
    }

    #[test]
    fn past_only_uses_absolute_positions_not_coordinate_equality() {
        let points = [0.2, 0.2, -0.3, 0.4, -0.5, 0.4];
        let shape = [2, 3, 1];
        let read = |channels, queries| {
            let mut out = vec![f32::NAN; 2 * 2 * queries * 3 * 2];
            metric_channel_rows(channels, shape, queries, -1., &points, &[0., 1.], &mut out)
                .unwrap();
            out
        };
        let inclusive = read(OddPoincare, 3);
        for n in 1..=3 {
            let scores = read(OddPoincarePast, n);
            for h in 0..4 {
                for q in 3 - n..3 {
                    for k in 0..3 {
                        let at = 2 * ((h * n + q + n - 3) * 3 + k);
                        let full = 2 * ((h * 3 + q) * 3 + k);
                        if k < q {
                            assert_ne!(inclusive[full], 0.);
                            assert_eq!(&scores[at..at + 2], &inclusive[full..full + 2]);
                        } else {
                            assert_eq!(&scores[at..at + 2], &[0.; 2]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn past_only_has_no_self_pullback_but_keeps_both_cross_endpoints() {
        let vjp = |channels, seed: &[f64]| {
            metric_channel_vjp(channels, [1, 2, 1], -1., &[0.2, 0.2], 0., seed).unwrap()
        };
        let cross = [0., 0., 0., 0., 2., -1., 0., 0.];
        let expected = vjp(OddPoincare, &cross);
        assert!(expected.iter().all(|v| *v > 0.));
        let all = [2., -1., 1., 3., 2., -1., -2., 3.];
        assert_eq!(vjp(OddPoincarePast, &all), expected);
        assert_ne!(vjp(OddPoincare, &all), expected);
    }

    #[test]
    fn skipped_diagonal_never_narrows_but_still_checks_the_ball() {
        let mut out = [f32::NAN; 2];
        let mut read =
            |basis, x| metric_channel_rows(basis, [1, 1, 1], 1, -1., &[x], &[f32::MAX], &mut out);
        assert!(read(OddPoincare, 0.9).is_err());
        assert_eq!(read(OddPoincarePast, 1.), Err(PoincareError::Domain));
        read(OddPoincarePast, 0.9).unwrap();
        assert_eq!(out, [0.; 2]);
    }

    #[test]
    fn orthogonal_scores_vanish_but_their_cross_derivative_survives() {
        let mut out = [0.; 4];
        let mut x = [0.5, 0., 0.5, 0.5, 0., -0.5];
        let run = |x: &[f32], y: &mut [f32]| {
            metric_channel_rows(OddPoincare, [1, 2, 3], 1, -1., x, &[0.], y).unwrap()
        };
        run(&x, &mut out);
        assert_eq!(out[0], 0.);
        let mut seed = [0.; 8];
        seed[4] = 1.;
        let g = metric_channel_vjp(OddPoincare, [1, 2, 3], -1., &x, 0., &seed).unwrap();
        assert!(g[0] > 0.);
        assert_eq!(g[2], -g[0]);
        assert_eq!(g[3], g[5]);
        // The small product is sandwiched between two cancelling terms.
        // Both squared distances, evaluated independently, round identically.
        x[1] = 1e-12;
        x[4] = 1e-12;
        run(&x, &mut out);
        let cross = 32. * gain(0.).0 * 2_f64.asinh() / (2. * 5_f64.sqrt());
        assert!((f64::from(out[0]) / 1e-24 - cross).abs() < 1e-6);
        x[4] = -x[4];
        let mut reflected = [0.; 4];
        run(&x, &mut reflected);
        assert_eq!(out[0], -reflected[0]);
    }

    #[test]
    fn both_endpoints_including_self_match_finite_differences() {
        let x = [
            0.15, 0.3, 0.4, -0.2, 0., 0., 0.6, 0.55, -0.15, 0.2, -0.3, 0.4,
        ];
        let seed: Vec<_> = (0..36).map(|i| ((i * 13) % 17) as f64 / 8. - 1.).collect();
        let g = metric_channel_vjp(OddPoincare, [2, 3, 2], -0.75, &x, 0.5, &seed).unwrap();
        let cost = |points: [f64; 12]| {
            let mut s = 0.;
            for b in 0..2 {
                for q in 0..3 {
                    for k in 0..=q {
                        let (i, j) = (b * 6 + 2 * q, b * 6 + 2 * k);
                        let r = (b * 9 + q * 3 + k) * 2;
                        let (a, t) = (&points[i..i + 2], &points[j..j + 2]);
                        s += (seed[r] - seed[r + 1])
                            * (distance(a, t, -1., 0.75) - distance(a, t, 1., 0.75));
                    }
                }
            }
            0.5 * gain(0.5).0 * s
        };
        for i in 0..12 {
            let mut p = x.map(f64::from);
            let mut m = p;
            p[i] += 1e-6;
            m[i] -= 1e-6;
            let fd = (cost(p) - cost(m)) / 2e-6;
            assert!((fd - g[i]).abs() < 1e-7, "{i}: {fd} vs {}", g[i]);
        }
    }
}

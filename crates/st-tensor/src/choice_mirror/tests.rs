// SPDX-License-Identifier: AGPL-3.0-or-later
use super::{ChoiceMirrorGeometry::*, *};
use crate::AutogradTensor;

fn row(data: &[f32]) -> Tensor {
    Tensor::from_vec(1, data.len(), data.to_vec()).unwrap()
}

#[test]
fn unchanged_face_and_reactivation_after_new_evidence() {
    let p = row(&[1., 0., 0.]);
    let g = row(&[1., 1., 2.]);
    for geom in [Root, Euclidean] {
        let same = p.choice_mirror_step(&g, 1., geom).unwrap();
        assert_eq!(same.data(), p.data());
        let revived = same
            .choice_mirror_step(&row(&[0., -0.5, 1.]), 1., geom)
            .unwrap();
        assert!(revived.data()[1] > 0.);
        assert_eq!(revived.data()[2], 0.);
        assert!(revived.data()[0] < 1.);
        let against = revived
            .choice_mirror_step(&row(&[-6., 0., 0.]), 1., geom)
            .unwrap();
        assert_eq!(against.data(), p.data());
    }
}

#[test]
fn tiny_signal_and_huge_shared_offsets() {
    let s = 2.0_f32.powi(-60);
    let p = row(&[1., 0.]);
    let grad = row(&[0., -s]);
    for (geom, want) in [(Root, s * s / 4.), (Euclidean, s / 2.)] {
        let y = p.choice_mirror_step(&grad, 1., geom).unwrap();
        assert_eq!(y.data(), [1., want]);
        let p = row(&[0.1, 0.2, 0.7]);
        let g = row(&[-f32::MAX, -f32::MAX, f32::MAX]);
        let large = p.choice_mirror_step(&g, f32::MAX, geom).unwrap();
        let normal = p.choice_mirror_step(&row(&[0., 0., 6.]), 1., geom).unwrap();
        assert_eq!(large.data(), normal.data());
        assert_ne!(large.data()[0], large.data()[1]);
        assert_eq!(large.data()[2], 0.);
    }
}

#[test]
fn compare_to_scalar_bisection_and_check_descent() {
    for width in [2, 3, 6, 9, 32, 64] {
        let v = (0..width)
            .map(|i| (i as f32 * 0.734).sin().max(0.) + 0.01)
            .collect::<Vec<_>>();
        let s = v.iter().map(|&x| f64::from(x)).sum::<f64>();
        let p = row(&v
            .iter()
            .map(|&x| (f64::from(x) / s) as f32)
            .collect::<Vec<_>>());
        for geom in [Root, Euclidean] {
            for j in 0..10 {
                let g = row(&(0..width)
                    .map(|i| ((i + j) as f32 * 0.417).cos())
                    .collect::<Vec<_>>());
                let rate = 0.25 * j as f32 + 0.001;
                let output = p.choice_mirror_step(&g, rate, geom).unwrap();
                let eval = |t: f64| {
                    p.data()
                        .iter()
                        .zip(g.data())
                        .map(|(&x, &d)| {
                            let delta = t + f64::from(rate) * f64::from(d);
                            match geom {
                                Euclidean => (f64::from(x) - delta).max(0.),
                                Root => (f64::from(x).sqrt() - delta / 2.).max(0.).powi(2),
                            }
                        })
                        .collect::<Vec<_>>()
                };
                let mut lo = -8.;
                let mut hi = 8.;
                for _ in 0..80 {
                    let mid = (lo + hi) / 2.;
                    if eval(mid).iter().sum::<f64>() > 1. {
                        lo = mid
                    } else {
                        hi = mid
                    }
                }
                let mut diff = 0.;
                for (((&y, &x), &d), want) in output
                    .data()
                    .iter()
                    .zip(p.data())
                    .zip(g.data())
                    .zip(eval(hi))
                {
                    assert!((f64::from(y) - want).abs() < 2e-7);
                    diff += (y - x) * d;
                }
                assert!(diff < 1e-6);
            }
        }
    }
}

#[test]
fn step_uses_only_valid_gradients_on_probability_leaves() {
    let x = AutogradTensor::variable(row(&[0.25, 0.75])).unwrap();
    assert!(x.choice_mirror_step(1., Root).is_err());
    let inner = x.scale(1.).unwrap();
    inner.backward_with_grad(&row(&[0., 1.])).unwrap();
    assert!(inner.choice_mirror_step(1., Root).is_err());
    let next = x.choice_mirror_step(0.5, Euclidean).unwrap();
    assert_eq!(next.value().data(), &[0.5, 0.5]);
    assert!(next.grad().is_none() && next.requires_grad());
    assert_eq!(x.grad().unwrap().data(), &[0., 1.]);
    assert_eq!(x.value().data(), &[0.25, 0.75]);
    assert!(x.choice_mirror_step(0., Root).is_err());
    assert!(row(&[0.1, 0.1])
        .choice_mirror_step(&row(&[0.; 2]), 1., Root)
        .is_err());
    assert!(row(&[1., 0.])
        .choice_mirror_step(&row(&[0.; 3]), 1., Root)
        .is_err());
}

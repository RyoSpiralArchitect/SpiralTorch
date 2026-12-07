use super::*;
use crate::{AutogradTensor, CrossEntropyConfig, Layout};

fn scalar(v: f32) -> Tensor {
    Tensor::from_vec(1, 1, vec![v]).unwrap()
}

#[test]
fn separates_axes_and_does_not_confuse_pair_and_vocab_winners() {
    for (j, axis) in [[1.; 4], [1., 1., -1., -1.], [1., -1., 1., -1.], SOURCE]
        .into_iter()
        .enumerate()
    {
        let z = Tensor::from_vec(
            4,
            3,
            axis.into_iter().flat_map(|x| [x as f32, 0., 5.]).collect(),
        )
        .unwrap();
        let r = z.crossed_role_contrast([0, 1]).unwrap();
        let mut want = [0.; 4];
        want[j] = 1.;
        assert_eq!([r.bias, r.layout, r.cue, r.binding], want);
        assert_eq!(r.greedy_ids, [2; 4]);
        if j == 3 {
            assert_eq!(r.pair_winners, [0, 1, 1, 0]);
            assert_eq!(r.weakest, 1.);
        }
        assert_eq!(
            r,
            z.to_layout(Layout::ColMajor)
                .unwrap()
                .crossed_role_contrast([0, 1])
                .unwrap()
        );
    }
    let z = Tensor::from_vec(4, 3, vec![1.; 12]).unwrap();
    let r = z.crossed_role_contrast([2, 1]).unwrap();
    assert_eq!(r.pair_winners, [1; 4]);
    assert_eq!(r.greedy_ids, [0; 4]);
    assert_eq!(r.pair_ties, [true; 4]);
}

#[test]
fn cancellation_and_large_positive_tail_survive() {
    let h = 2_f32.powi(100);
    let t = Tensor::from_vec(4, 2, vec![h, 0., h, 1., 0., 0., 0., 0.]).unwrap();
    let r = t.crossed_role_contrast([0, 1]).unwrap();
    assert_eq!(r.binding, 0.25);
    assert_eq!(r.layout_gains, [0.5, 0.]);
    let t = Tensor::from_vec(
        4,
        2,
        SOURCE
            .into_iter()
            .flat_map(|s| [40. * s as f32, 0.])
            .collect(),
    )
    .unwrap();
    assert!(t.crossed_role_loss([0, 1]).unwrap().data()[0] > 0.);
    assert!(
        t.crossed_role_loss_backward([0, 1], &scalar(1.))
            .unwrap()
            .data()[0]
            < 0.
    );
}

#[test]
fn residual_beyond_a_half_ulp_tilts_the_result_in_either_direction() {
    let h = 2_f32.powi(80);
    let u = 2_f32.powi(27);
    let t = 2_f32.powi(-50);
    let anchor = f64::from(h) * 0.25;
    let up = f64::from_bits(anchor.to_bits() + 1);
    let down = f64::from_bits(anchor.to_bits() - 1);
    for (a, b, c, want) in [
        (h, u, t, up),
        (h, u, 0., anchor),
        (h, u, -t, anchor),
        (h, -u * 0.5, -t, down),
        (-h, -u, -t, -up),
        (-h, -u, 0., -anchor),
        (-h, -u, t, -anchor),
    ] {
        let x = Tensor::from_vec(4, 2, vec![a, 0., 0., b, 0., c, 0., 0.]).unwrap();
        assert_eq!(x.crossed_role_contrast([0, 1]).unwrap().binding, want);
    }
}

#[test]
fn independent_finite_difference_includes_every_class_and_upstream_scale() {
    let vals = [1., -0.2, 0.4, 4., -1., 2., 0.75, 0.125, 0., -1., 0.3, -0.5];
    let z = Tensor::from_vec(4, 3, vals.to_vec())
        .unwrap()
        .to_layout(Layout::ColMajor)
        .unwrap();
    let analytic = z
        .crossed_role_loss_backward([2, 0], &scalar(-1.75))
        .unwrap();
    let true_loss = |raw: [f64; 12]| {
        let d = (0..4)
            .map(|i| SOURCE[i] * (raw[3 * i + 2] - raw[3 * i]))
            .sum::<f64>()
            * 0.25;
        -1.75 * (1. + (-d).exp()).ln()
    };
    for (i, &got) in analytic.data().iter().enumerate() {
        let mut x = vals.map(f64::from);
        let h = 1e-5;
        x[i] += h;
        let plus = true_loss(x);
        x[i] -= 2. * h;
        assert!((f64::from(got) - (plus - true_loss(x)) / (2. * h)).abs() < 2e-7);
        if i % 3 == 1 {
            assert_eq!(got.to_bits(), 0);
        }
    }
}

#[test]
fn full_ce_and_crossed_loss_share_one_autograd_graph() {
    let z = Tensor::from_vec(4, 3, [0., 0., 2.].repeat(4)).unwrap();
    let x = AutogradTensor::variable(z.clone()).unwrap();
    let c = CrossEntropyConfig::default();
    let ce = x.cross_entropy_with_logits(&[0, 1, 1, 0], c).unwrap();
    let route = x.crossed_role_loss([0, 1]).unwrap();
    assert_eq!(route.operation_name(), "crossed_role_loss");
    let mixed = ce
        .scale(0.5)
        .unwrap()
        .add(&route.scale(0.5).unwrap())
        .unwrap();
    mixed.backward().unwrap();
    let got = x.grad().unwrap();
    let a = z
        .cross_entropy_with_logits_backward(&[0, 1, 1, 0], c, &scalar(0.5))
        .unwrap();
    let b = z.crossed_role_loss_backward([0, 1], &scalar(0.5)).unwrap();
    assert_eq!(got.data(), a.add(&b).unwrap().data());
    assert!(got.data()[2] > 0.);
}

#[test]
fn rejects_bad_inputs_and_unrepresentable_scalar() {
    let v = Tensor::zeros(4, 3).unwrap();
    for ids in [[1, 1], [3, 0]] {
        assert!(v.crossed_role_contrast(ids).is_err());
        assert!(v.crossed_role_loss(ids).is_err());
    }
    assert!(Tensor::zeros(3, 3)
        .unwrap()
        .crossed_role_loss([0, 1])
        .is_err());
    assert!(v
        .crossed_role_loss_backward([0, 1], &Tensor::zeros(4, 1).unwrap())
        .is_err());
    assert!(v
        .crossed_role_loss_backward([0, 1], &scalar(f32::NAN))
        .is_err());
    let bad = Tensor::from_vec(4, 3, [0., 1., f32::INFINITY].repeat(4)).unwrap();
    assert!(bad.crossed_role_loss([0, 1]).is_err());
    let extreme = Tensor::from_vec(
        4,
        2,
        SOURCE
            .into_iter()
            .flat_map(|s| [-(s as f32) * f32::MAX, s as f32 * f32::MAX])
            .collect(),
    )
    .unwrap();
    assert!(extreme
        .crossed_role_contrast([0, 1])
        .unwrap()
        .binding
        .is_finite());
    assert!(extreme.crossed_role_loss([0, 1]).is_err());
}

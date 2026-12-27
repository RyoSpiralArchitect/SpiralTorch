// SPDX-License-Identifier: AGPL-3.0-or-later

use super::*;

#[test]
fn label_radial_term_keeps_its_common_denominator_through_projection() {
    let plan = ChoiceOrbit::new(vec![(0..5).collect(); 20]).unwrap();
    let p = f64::from(1f32 / 80.);
    let c = 297600. * 2f64.powi(-60);
    let a = 121. * (2. * p + 2f64.powi(-49));
    let mut loss = ChoiceOrbitCrossEntropy::with_plan(plan, c, a).unwrap();
    let mut z = vec![-4000.; 100];
    z[..4].fill(0.);
    for (r, id) in [1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4]
        .into_iter()
        .enumerate()
    {
        z[5 * (r + 1) + id] = 0.;
    }
    let x = Tensor::from_vec(20, 5, z).unwrap();
    let y = Tensor::from_vec(20, 1, vec![4.; 20]).unwrap();
    // ||T||=11. 11c/3200 - a/242 = -p - 2^-60, which rounds to -p.
    assert_eq!(loss.backward(&x, &y).unwrap().data()[0], 0.);
}

#[test]
fn exact_halfway_from_three_ninths_rows_does_not_invent_a_ce_update() {
    let plan = ChoiceOrbit::new(vec![(0..11).collect(); 8]).unwrap();
    let mut objective = ChoiceOrbitCrossEntropy::with_plan(plan, 5.333333333333334, 0.).unwrap();
    let mut z = vec![-2000.; 8 * 11];
    z[..4].fill(0.);
    z[11] = 0.;
    z[22] = 0.;
    for r in 3..6 {
        z[11 * r + 1..11 * r + 10].fill(0.);
    }
    z[70] = 0.;
    z[76] = 0.;
    z[87] = 0.;
    let x = Tensor::from_vec(8, 11, z).unwrap();
    let y = Tensor::from_vec(8, 1, vec![1.; 8]).unwrap();
    let g = objective.backward(&x, &y).unwrap();
    assert_eq!(g.data()[0], 0.);
}

#[test]
fn normally_represented_roots_may_also_cancel_the_ce_update() {
    let plan = ChoiceOrbit::new(vec![(0..4).collect(); 2]).unwrap();
    let u = f64::EPSILON;
    let mut loss =
        ChoiceOrbitCrossEntropy::with_plan(plan, 4. / 3. + 3. * u, 15. / 8. * 3f64.sqrt() * u)
            .unwrap();
    let x = Tensor::from_vec(2, 4, vec![0., 0., 0., 0., 0., -200., -200., -200.]).unwrap();
    let y = Tensor::from_vec(2, 1, vec![1.; 2]).unwrap();
    let g = loss.backward(&x, &y).unwrap();
    assert_eq!(g.data()[0], -2f32.powi(-55));
}

#[test]
fn a_nearly_cancelled_effective_weight_keeps_the_small_ce_direction() {
    let plan = ChoiceOrbit::new(vec![(0..6).collect(); 5]).unwrap();
    let mut objective = ChoiceOrbitCrossEntropy::with_plan(plan, 25., 54.).unwrap();
    let mut z = vec![-78.; 30];
    z[..4].fill(0.);
    for (r, id) in [3, 3, 4, 5].into_iter().enumerate() {
        z[(r + 1) * 6 + id] = 0.;
    }
    let x = Tensor::from_vec(5, 6, z).unwrap();
    let y = Tensor::from_vec(5, 1, vec![4.; 5]).unwrap();
    let g = objective.backward(&x, &y).unwrap();
    // At slot 5, CE contributes t^2/20. The joint term contributes
    // -1.25 t^2 + O(t^3) with t=exp(-39).
    assert!(
        (f64::from(g.data()[5]) / (-78f64).exp() + 1.20).abs() < 1e-6,
        "{}",
        g.data()[5]
    );
}

#[test]
fn rounding_the_joint_penalty_preserves_a_small_negative_ce_update() {
    let order = vec![0, 1, 2, 3];
    let plan = ChoiceOrbit::new(vec![order; 2]).unwrap();
    let u = f64::EPSILON;
    let c = 4. / 3. + 4. * u;
    let a = (3. - 2f64.powi(-10)) * 3f64.sqrt() * u;
    let mut objective = ChoiceOrbitCrossEntropy::with_plan(plan, c, a).unwrap();
    let x = Tensor::from_vec(2, 4, vec![0., 0., 0., 0., 0., -2000., -2000., -2000.]).unwrap();
    let y = Tensor::from_vec(2, 1, vec![1., 1.]).unwrap();
    // At [0][0] CE contributes 1/8; -3(c-a/sqrt(3))/32 rounds to
    // the next more negative f64, not -1/8 itself.
    let g = objective.backward(&x, &y).unwrap();
    assert_eq!(g.data()[0], -2f32.powi(-55));
}

#[test]
fn a_sub_ulp_asymmetry_can_reverse_the_cross_entropy_update() {
    let x = Tensor::from_vec(
        3,
        3,
        vec![0., 0., -2000., 0., -2000., 2., -2000., 2f32.powi(-54), 2.],
    )
    .unwrap();
    let y = Tensor::from_vec(3, 1, vec![1., 0., 2.]).unwrap();
    let mut loss = ChoiceOrbitCrossEntropy::new(3, 2f64.powi(60), 0.).unwrap();
    let e = std::f64::consts::E;
    let slope = (e + e * e) / (2. * (1. + e * e).powf(1.5));
    let expected = 1. / 6. - 64. * slope * std::f64::consts::FRAC_1_SQRT_2 / 18.;
    assert!(expected < -0.35);
    for layout in [Layout::RowMajor, Layout::ColMajor] {
        let g = loss.backward(&x.to_layout(layout).unwrap(), &y).unwrap();
        assert!(
            (f64::from(g.data()[0]) - expected).abs() < 2e-7,
            "{} vs {expected}",
            g.data()[0]
        );
    }
}

fn batch() -> (Tensor, Tensor) {
    let logits = Tensor::from_vec(
        6,
        3,
        vec![
            2., 1., 0., 0., 1., -1., 0.3, -0.5, 0.4, -0.8, 0.7, 0.1, 0., -0.2, 0.8, 0.2, 0.4, 0.5,
        ],
    )
    .unwrap();
    // Two examples with canonical targets 0 and 2, respectively.
    let target = Tensor::from_vec(6, 1, vec![0., 2., 1., 2., 1., 0.]).unwrap();
    (logits, target)
}

#[test]
fn zero_weights_preserve_native_ce_and_layout_contract() {
    let (x, y) = batch();
    let mut ce = CrossEntropyWithLogits::default();
    let mut zero = ChoiceOrbitCrossEntropy::new(3, 0.0, 0.0).unwrap();
    let mut enabled = ChoiceOrbitCrossEntropy::new(3, 0.8, 0.6).unwrap();
    let col = x.to_layout(Layout::ColMajor).unwrap();
    for input in [&x, &col] {
        assert_eq!(
            zero.forward(input, &y).unwrap().data(),
            ce.forward(input, &y).unwrap().data()
        );
        assert_eq!(
            zero.backward(input, &y).unwrap().data(),
            ce.backward(input, &y).unwrap().data()
        );
    }
    assert_eq!(
        enabled.forward(&col, &y).unwrap().data(),
        enabled.forward(&x, &y).unwrap().data()
    );
    assert_eq!(
        enabled.backward(&col, &y).unwrap().data(),
        enabled.backward(&x, &y).unwrap().data()
    );
}

#[test]
fn batch_reduction_and_gradient_match_independent_groups_and_differences() {
    let (x, y) = batch();
    let mut loss = ChoiceOrbitCrossEntropy::new(3, 0.8, 1.15).unwrap();
    let grad = loss.backward(&x, &y).unwrap();
    let mut summed = 0.0;
    let (examples, extra_x) = x.data().as_chunks::<9>();
    let (targets, extra_y) = y.data().as_chunks::<3>();
    assert!(extra_x.is_empty() && extra_y.is_empty());
    for (i, (a, b)) in examples.iter().zip(targets).enumerate() {
        let a = Tensor::from_vec(3, 3, a.to_vec()).unwrap();
        let b = Tensor::from_vec(3, 1, b.to_vec()).unwrap();
        summed += loss.forward(&a, &b).unwrap().data()[0];
        let single = loss.backward(&a, &b).unwrap();
        for (u, v) in single.data().iter().zip(&grad.data()[i * 9..(i + 1) * 9]) {
            assert!((*u * 0.5 - *v).abs() < 1e-7);
        }
    }
    assert!((loss.forward(&x, &y).unwrap().data()[0] - 0.5 * summed).abs() < 2e-7);
    for (i, &g) in grad.data().iter().enumerate() {
        let mut sample = |d: f32| {
            let mut perturbed = x.clone();
            perturbed.data_mut()[i] += d;
            loss.forward(&perturbed, &y).unwrap().data()[0]
        };
        let numeric = (sample(0.002) - sample(-0.002)) / 0.004;
        assert!((numeric - g).abs() < 0.0001, "{i}: {numeric} vs {g}");
    }
}

#[test]
fn weighted_zero_target_does_not_hide_loss_overflow() {
    let mut logits = vec![0.; 16];
    for (i, id) in [1, 1, 2, 2].into_iter().enumerate() {
        logits[4 * i + (id + 4 - i) % 4] = f32::MAX / 2.;
    }
    let x = Tensor::from_vec(4, 4, logits).unwrap();
    let y = Tensor::from_vec(4, 1, vec![0., 3., 2., 1.]).unwrap();
    let mut loss = ChoiceOrbitCrossEntropy::new(4, 2f64.powi(73), 2f64.powi(127)).unwrap();
    let forward = loss.forward(&x, &y);
    let backward = loss.backward(&x, &y);
    assert!(
        matches!(forward, Err(TensorError::NonFiniteValue { .. }))
            && matches!(backward, Err(TensorError::NonFiniteValue { .. })),
        "accepted out-of-range objective: {forward:?}, {backward:?}"
    );
}

#[test]
fn combined_loss_rounds_only_after_adding_the_penalty() {
    let d = 3. * 2f32.powi(101);
    let x = Tensor::from_vec(2, 2, vec![-d, f32::MAX, f32::MAX, -d]).unwrap();
    let y = Tensor::from_vec(2, 1, vec![0., 1.]).unwrap();
    let mut loss = ChoiceOrbitCrossEntropy::new(2, 0., f64::from(d)).unwrap();
    let forward = loss.forward(&x, &y);
    let backward = loss.backward(&x, &y);
    assert!(
        matches!(forward, Err(TensorError::NonFiniteValue { .. }))
            && matches!(backward, Err(TensorError::NonFiniteValue { .. })),
        "accepted out-of-range objective: {forward:?}, {backward:?}"
    );
}

#[test]
fn backward_rejects_nonfinite_composite_loss_even_when_each_gradient_fits() {
    let y = Tensor::from_vec(3, 1, vec![0., 2., 1.]).unwrap();
    let mut huge = ChoiceOrbitCrossEntropy::new(3, 3e38, 3e38).unwrap();
    let x = Tensor::from_vec(3, 3, vec![0., 10., 0., 10., 0., 0., 10., 0., 0.]).unwrap();
    assert!(matches!(
        huge.forward(&x, &y),
        Err(TensorError::NonFiniteValue { .. })
    ));
    assert!(matches!(
        huge.backward(&x, &y),
        Err(TensorError::NonFiniteValue { .. })
    ));
    // Both terms fit separately but their sum cannot be represented.
    let mut combined = ChoiceOrbitCrossEntropy::new(3, 0., 2e38).unwrap();
    let x = Tensor::from_vec(3, 3, vec![0., 2e38, 0., 0., 2e38, 0., 2e38, 0., 0.]).unwrap();
    assert!(combined.forward(&x, &y).is_err());
    assert!(combined.backward(&x, &y).is_err());
}

#[test]
fn rejects_partial_groups_ignored_and_inconsistent_targets_even_without_a_penalty() {
    let (x, y) = batch();
    let mut loss = ChoiceOrbitCrossEntropy::new(3, 0., 0.).unwrap();
    for invalid in [1.5, -100., -1., 3., 1., f32::NAN] {
        let mut changed = y.clone();
        changed.data_mut()[0] = invalid;
        assert!(loss.forward(&x, &changed).is_err());
        assert!(loss.backward(&x, &changed).is_err());
    }
    for (r, c, t) in [(0, 3, 0), (4, 3, 4), (3, 2, 3), (3, 3, 2)] {
        let bad = Tensor::zeros(r, c).unwrap();
        let target = Tensor::zeros(t, 1).unwrap();
        assert!(loss.forward(&bad, &target).is_err());
        assert!(loss.backward(&bad, &target).is_err());
    }
    assert!(ChoiceOrbitCrossEntropy::new(3, -0.1, 0.).is_err());
    assert!(ChoiceOrbitCrossEntropy::new(1, 1.0, 1.).is_err());
}

#[cfg(feature = "wgpu")]
#[test]
fn strict_accelerator_policy_rejects_host_only_loss() {
    use crate::execution::{
        push_backend_policy, AcceleratorFallback, BackendPolicy, ExecutionConfig,
    };
    use st_core::backend::device_caps::DeviceCaps;
    let _guard = push_backend_policy(BackendPolicy::from_device_caps_with_config(
        DeviceCaps::wgpu(32, true, 256),
        ExecutionConfig::new(AcceleratorFallback::Forbid, 0),
    ));
    let (x, y) = batch();
    let mut loss = ChoiceOrbitCrossEntropy::new(3, 0.1, 0.25).unwrap();
    assert!(matches!(
        loss.forward(&x, &y),
        Err(TensorError::BackendFailure {
            backend: "wgpu",
            ..
        })
    ));
    assert!(matches!(
        loss.backward(&x, &y),
        Err(TensorError::BackendFailure {
            backend: "wgpu",
            ..
        })
    ));
}

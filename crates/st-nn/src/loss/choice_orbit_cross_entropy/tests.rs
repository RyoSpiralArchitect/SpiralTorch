// SPDX-License-Identifier: AGPL-3.0-or-later

use super::*;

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

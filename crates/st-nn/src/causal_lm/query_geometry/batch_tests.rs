// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn merged_means_match_a_masked_batch_with_unequal_counts_and_lengths() {
    let model = gradient_model();
    let ids = [2, 4, 1, 8, 5, 1, 5, 2, 3, 6, 2, 3, 7, 8, 9];
    let labels = [
        -100, -100, 1, -100, -100, -100, 5, 2, -100, 6, -100, -100, 7, 8, -100,
    ];
    for layer in 0..2 {
        for gate in [
            model.query_geometry(cfg(layer), PARAMS.to_vec()).unwrap(),
            model.query_energy(cfg(layer), vec![0.; 4]).unwrap(),
        ] {
            let dense = gate.loss_gradients(&ids, [3, 5], Some(&labels)).unwrap();
            let a = gate
                .loss_gradients(&ids[..3], [1, 3], Some(&labels[..3]))
                .unwrap();
            let b = gate
                .clone()
                .loss_gradients(&ids[5..10], [1, 5], Some(&labels[5..10]))
                .unwrap();
            let c = gate
                .loss_gradients(&ids[10..], [1, 5], Some(&labels[10..]))
                .unwrap();
            assert_eq!(
                [a.target_tokens, b.target_tokens, c.target_tokens],
                [1, 3, 2]
            );
            let left = a.merge(&b).unwrap().merge(&c).unwrap();
            let right = c.merge(&b.merge(&a).unwrap()).unwrap();
            for joint in [&left, &right] {
                assert_eq!(joint.target_tokens, 6);
                assert!((dense.loss - joint.loss).abs() < 2e-6);
                for (x, y) in joint
                    .feature_variances()
                    .iter()
                    .zip(dense.feature_variances())
                {
                    assert!((x - y).abs() < 1e-6);
                }
                for (x, y) in joint
                    .gradients()
                    .iter()
                    .chain(joint.feature_centers())
                    .zip(dense.gradients().iter().chain(dense.feature_centers()))
                {
                    assert!((x - y).abs() < 2e-6);
                }
                let update =
                    |l: &QueryGeometryLoss| l.step_variance_at_distance(0.125, 0.01, None).unwrap();
                for (x, y) in update(joint)
                    .parameters()
                    .iter()
                    .zip(update(&dense).parameters())
                {
                    assert!((x - y).abs() < 1e-5);
                }
            }
            assert_eq!(a.target_tokens, 1);
        }
    }
}

#[test]
fn merge_rejects_incompatible_or_modified_losses_and_limits_counts() {
    let model = gradient_model();
    let gate = model.query_geometry(cfg(0), PARAMS.to_vec()).unwrap();
    let loss = |g: &QueryGeometryRouter| g.loss_gradients(&[2, 4, 1], [1, 3], None).unwrap();
    let original = loss(&gate);
    for other in [
        model.query_geometry(cfg(0), PARAMS.to_vec()).unwrap(),
        gate.with_signed_source_energy(),
        original.sgd(0.1).unwrap(),
    ] {
        assert!(original.merge(&loss(&other)).is_err());
    }
    let mut edited = loss(&gate);
    edited.loss = 0.;
    assert!(original.merge(&edited).is_err());
    edited.loss = original.loss;
    edited.target_tokens = 3;
    assert!(edited.merge(&original).is_err());
    let mut repeated = loss(&gate);
    for _ in 0..30 {
        repeated = repeated.merge(&repeated).unwrap();
    }
    assert_eq!(repeated.target_tokens, 1 << 31);
    assert!(repeated.merge(&repeated).is_err());
}

#[test]
fn final_features_preserve_rows_heads_and_coordinates_before_pooling() {
    let model = gradient_model();
    let ids = [2, 4, 1, 8, 1, 5, 2, 3];
    let windows = [2, 4, 1, 8, 5, 1, 5, 2, 3, 6];
    for layer in 0..2 {
        for gate in [
            model.query_geometry(cfg(layer), PARAMS.to_vec()).unwrap(),
            model.query_energy(cfg(layer), vec![0.; 4]).unwrap(),
        ] {
            #[cfg(not(target_arch = "wasm32"))]
            decoder::work_counts::take();
            let values = gate.prefix_features(&ids, [2, 4]).unwrap();
            #[cfg(not(target_arch = "wasm32"))]
            assert_eq!(decoder::work_counts::take(), [layer, 0, 0]);
            let width = gate.pivot_len();
            assert_eq!(values.len(), 2 * width);
            assert_ne!(values[..width], values[width..]);
            let pivot = gate.prefix_pivot(&ids, [2, 4]).unwrap();
            for j in 0..width {
                assert_eq!(
                    pivot[j],
                    (f64::from(values[j]) + f64::from(values[width + j])) / 2.
                );
            }
            for (i, row) in values.chunks_exact(width).enumerate() {
                let mut labels = [-100; 10];
                labels[i * 5 + 4] = 5 + i as i64;
                let loss = gate
                    .loss_gradients(&windows, [2, 5], Some(&labels))
                    .unwrap();
                assert_eq!(loss.feature_centers(), row);
            }
            let other = gate
                .with_score_basis(QueryScoreBasis::SignedPoincare)
                .unwrap();
            assert_eq!(other.prefix_features(&ids, [2, 4]).unwrap(), values);
            assert_eq!(
                gate.prefix_features(&[1, 2], [2, 1]).unwrap(),
                vec![0.; width * 2]
            );
            assert!(gate.prefix_features(&ids, [1, 4]).is_err());
            assert!(gate.prefix_features(&[11], [1, 1]).is_err());
        }
    }
}

#[test]
fn full_feature_budget_is_separate_from_reduced_profiles() {
    let mut model = gradient_model();
    model.limits.max_activation_elements = usize::MAX;
    model.limits.max_logit_elements = 1;
    let gate = model.query_geometry(cfg(0), PARAMS.to_vec()).unwrap();
    let rows = QueryGeometryRouter::MAX_BATCH_PROFILES / gate.pivot_len();
    assert_eq!(gate.prefix_features_input_count([rows, 1]).unwrap(), rows);
    assert!(gate.prefix_features_input_count([rows + 1, 1]).is_err());
    assert!(gate.prefix_energy_count([rows + 1, 1]).is_ok());
    assert!(gate.prefix_features_input_count([usize::MAX, 1]).is_err());
    assert!(gate.prefix_features_input_count([0, 4]).is_err());
    assert!(gate.prefix_features(&[0, 1, 2, 3], [1, 4]).is_ok());
}

#[test]
fn prefix_profiles_match_final_training_features_and_stop_before_attention() {
    let model = gradient_model();
    let inputs = [2, 4, 1, 8, 1, 5, 2, 3];
    for layer in 0..2 {
        let gate = model.query_energy(cfg(layer), vec![0.; 4]).unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        decoder::work_counts::take();
        let scores = gate.prefix_energy(&inputs, [2, 4]).unwrap();
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(decoder::work_counts::take(), [layer, 0, 0]);
        assert_eq!(scores.len(), 2);
        for (i, row) in inputs.chunks_exact(4).enumerate() {
            let mut ids = row.to_vec();
            ids.push(5);
            let step = gate
                .loss_gradients(&ids, [1, 5], Some(&[-100, -100, -100, -100, 5]))
                .unwrap();
            let mu = step.feature_centers();
            let expected = (mu[0] + mu[1]) / 2.;
            assert!(expected > 0. && (scores[i] - expected).abs() < 1e-6);
            assert!((scores[i] - gate.prefix_energy(row, [1, 4]).unwrap()[0]).abs() < 1e-6);
        }
        let component = model
            .query_geometry(cfg(layer), PARAMS.to_vec())
            .unwrap()
            .with_score_basis(QueryScoreBasis::SignedCosine)
            .unwrap();
        assert_eq!(scores, component.prefix_energy(&inputs, [2, 4]).unwrap());
        assert_eq!(gate.prefix_energy(&[3, 4], [2, 1]).unwrap(), [0., 0.]);
        let mut limited = model.clone();
        limited.limits.max_logit_elements = 1;
        let read = limited.query_energy(cfg(layer), vec![0.; 4]).unwrap();
        assert!(read.forward(&inputs, [2, 4], true).is_err());
        assert_eq!(read.prefix_energy(&inputs, [2, 4]).unwrap(), scores);
        assert!(read.prefix_energy(&[1], [1, 2]).is_err());
        assert!(read.prefix_energy(&[11], [1, 1]).is_err());
        for shape in [[0, 1], [1, 0], [usize::MAX, 2], [1, usize::MAX]] {
            assert!(read.prefix_energy_count(shape).is_err());
        }
    }
}

#[test]
fn prefix_budget_only_charges_preceding_attention_blocks_but_always_checks_qkv() {
    let mut model = gradient_model();
    let shape = [2, 4];
    let pairs = 2 * model.config.heads * 4 * 4;
    let gate = |model: &NativeCausalLm, layer| model.query_energy(cfg(layer), vec![0.; 4]).unwrap();
    model.limits.max_attention_pairs = pairs;
    assert!(model.context_input_count(shape).is_err());
    assert_eq!(gate(&model, 1).prefix_energy_count(shape).unwrap(), 8);
    model.limits.max_attention_pairs -= 1;
    assert!(gate(&model, 1).prefix_energy_count(shape).is_err());
    model.limits.max_attention_pairs = 1;
    assert_eq!(
        gate(&model, 0).prefix_energy(&[1; 8], shape).unwrap().len(),
        2
    );
    model.limits.max_activation_elements = 8 * model.config.width * 3 - 1;
    assert!(gate(&model, 0).prefix_energy_count(shape).is_err());
}

#[test]
fn stable_strata_cover_every_index_and_leave_the_partial_batch_alone() {
    let order = QueryGeometryRouter::energy_batch_order;
    assert_eq!(
        order(&[0., 1., 4., 5., 3., 2., 0.], 3).unwrap(),
        [0, 2, 4, 1, 3, 5, 6]
    );
    assert_eq!(
        order(&[1., 0., 1., 0., 0., -0.], 3).unwrap(),
        [0, 1, 4, 2, 3, 5]
    );
    assert_eq!(order(&[1.; 7], 3).unwrap(), (0..7).collect::<Vec<_>>());
    let strata = QueryGeometryRouter::energy_strata;
    assert!(strata(&[1., 1., 1., 1., 2.], 2).unwrap().is_empty());
    assert_eq!(
        strata(&[1., 0., 1., 0., 0., -0.], 3).unwrap(),
        [2, 0, 2, 0, 1, 1]
    );
    for n in 1..45 {
        let e: Vec<_> = (0..n).map(|i| ((13 * i + 3) % 11) as f32).collect();
        for size in 1..=n + 2 {
            let p = order(&e, size).unwrap();
            let m = n / size;
            let full = m * size;
            let mut rank: Vec<_> = (0..full).collect();
            rank.sort_by_key(|&i| e[i] as u32);
            let bins = strata(&e, size).unwrap();
            if size == 1 || m < 2 || e[..full].iter().all(|&x| x == e[0]) {
                assert!(bins.is_empty());
            } else {
                assert_eq!(bins.len(), full);
                for (r, &row) in rank.iter().enumerate() {
                    assert_eq!(bins[row], r / m);
                }
            }
            let mut check = p.clone();
            check.sort_unstable();
            assert_eq!(check, (0..n).collect::<Vec<_>>());
            assert_eq!(p[full..], check[full..]);
            for group in p[..full].chunks_exact(size) {
                assert!(group.windows(2).all(|w| w[0] < w[1]));
                for stratum in rank.chunks_exact(m) {
                    assert_eq!(group.iter().filter(|k| stratum.contains(k)).count(), 1);
                }
            }
        }
    }
}

#[test]
fn invalid_profiles_fail_even_in_the_unused_tail() {
    let order = QueryGeometryRouter::energy_batch_order;
    for v in [f32::NAN, f32::INFINITY, -0.01] {
        assert!(order(&[0., 1., 2., 3., v], 2).is_err());
        assert!(QueryGeometryRouter::energy_strata(&[0., 1., 2., 3., v], 2).is_err());
    }
    assert!(QueryGeometryRouter::energy_strata(&[1.], 0).is_err());
    assert!(order(&[], 1).is_err());
    assert!(order(&[1.], 0).is_err());
    assert!(order(&[1.], usize::MAX).is_err());
    assert!(order(&vec![1.; QueryGeometryRouter::MAX_BATCH_PROFILES + 1], 4).is_err());
}

// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

const WINDOWS: [usize; 20] = [2, 4, 1, 8, 6, 1, 5, 2, 3, 7, 3, 5, 7, 1, 2, 3, 8, 1, 5, 4];

#[test]
fn paired_query_loss_matches_independent_last_read_and_finite_differences() {
    let m = gradient_model();
    let prefixes: Vec<_> = WINDOWS
        .chunks_exact(5)
        .flat_map(|w| &w[..4])
        .copied()
        .collect();
    for basis in [
        QueryScoreBasis::Axis(0),
        QueryScoreBasis::SignedTangent,
        QueryScoreBasis::SignedPoincare,
        QueryScoreBasis::OddPoincare,
        QueryScoreBasis::OddPoincarePast,
    ] {
        let gate = |params: &[f32]| {
            m.query_geometry(cfg(0), params.to_vec())
                .unwrap()
                .with_score_basis(basis)
                .unwrap()
        };
        let objective = |params: &[f32], mix: f64| {
            let read = gate(params).forward(&prefixes, [4, 4], true).unwrap();
            let mut value = 0.;
            for (rows, pair) in read
                .logits
                .data()
                .chunks_exact(22)
                .zip(WINDOWS.chunks_exact(10))
            {
                let mut worst = f64::INFINITY;
                for (row, (gold, foil)) in rows
                    .chunks_exact(11)
                    .zip([(pair[4], pair[9]), (pair[9], pair[4])])
                {
                    let target = f64::from(row[gold]);
                    let ce = row.iter().map(|&v| f64::from(v).exp()).sum::<f64>().ln() - target;
                    value += (1. - mix) * ce / 4.;
                    worst = worst.min(target - f64::from(row[foil]));
                }
                value += mix * (-worst).exp().ln_1p() / 2.;
            }
            value
        };
        for mix in [0.5, 1.] {
            let loss = gate(&PARAMS)
                .paired_loss_gradients(&WINDOWS, [4, 5], mix)
                .unwrap();
            assert_eq!(loss.target_tokens, 4);
            assert!(loss.qkv_gradients().is_none());
            assert!((objective(&PARAMS, mix) - f64::from(loss.loss)).abs() < 5e-7);
            assert!(loss.gradients().iter().any(|g| g.abs() > 1e-5));
            for (i, &g) in loss.gradients().iter().enumerate() {
                let (mut plus, mut minus) = (PARAMS, PARAMS);
                plus[i] += 0.01;
                minus[i] -= 0.01;
                let numeric = (objective(&plus, mix) - objective(&minus, mix)) / 0.02;
                assert!(
                    (numeric - f64::from(g)).abs() < 5e-6 + numeric.abs() * 0.003,
                    "{basis:?} mix={mix} parameter {i}: {g} vs {numeric}"
                );
            }
        }
    }
}

#[test]
fn shared_gain_step_has_one_budget_and_survives_transfer() {
    let m = gradient_model();
    let gate = m
        .query_geometry(cfg(0), PARAMS.to_vec())
        .unwrap()
        .with_score_basis(QueryScoreBasis::SignedTangent)
        .unwrap();
    let read =
        |policy: &QueryGeometryRouter| policy.paired_loss_gradients(&WINDOWS, [4, 5], 0.5).unwrap();
    let raw = f64::from(gate.config().raw_gain);
    let loss = read(&gate);
    let gradient = loss.raw_gain_gradient();
    let at = |d| f64::from(read(&gate.with_raw_gain(raw + d).unwrap()).loss);
    let numeric = (at(0.01) - at(-0.01)) / 0.02;
    assert!(gradient.abs() > 1e-5 && (numeric - gradient).abs() < 1e-5 + 0.003 * numeric.abs());
    let old = gate.checkpoint().unwrap();
    for bad in [f64::NAN, f64::INFINITY, f64::MAX, 1e-300] {
        assert!(gate.with_raw_gain(bad).is_err());
    }
    for bad in [f64::NAN, f64::INFINITY, -1.] {
        assert!(loss.step_with_gain_at_distance(bad).is_err());
    }
    assert_eq!(
        loss.step_with_gain_at_distance(0.)
            .unwrap()
            .checkpoint()
            .unwrap(),
        old
    );
    assert_eq!(
        loss.step_at_distance(0.125).unwrap().config().raw_gain,
        gate.config().raw_gain
    );
    let next = loss.step_with_gain_at_distance(0.125).unwrap();
    let diff = f64::from(next.config().raw_gain) - raw;
    assert!(diff * gradient < 0.);
    let norm = next
        .parameters()
        .iter()
        .zip(gate.parameters())
        .fold(diff.abs(), |a, (&x, &y)| {
            a.hypot(f64::from(x) - f64::from(y))
        });
    assert!((norm - 0.125).abs() < 1e-6);
    assert_eq!(next.qkv_weights().unwrap(), gate.qkv_weights().unwrap());
    assert_eq!(gate.checkpoint().unwrap(), old);
    let (state, id) = next.checkpoint().unwrap();
    assert_eq!(
        m.restore_query_geometry(&state, &id)
            .unwrap()
            .checkpoint()
            .unwrap(),
        (state, id)
    );
    let transplanted = gate
        .with_raw_gain(f64::from(next.config().raw_gain))
        .unwrap();
    assert!(loss.merge(&read(&transplanted)).is_err());
    assert_eq!(
        read(&gate.with_raw_gain(-1000.).unwrap()).raw_gain_gradient(),
        0.
    );
    let zero = m
        .query_geometry(cfg(0), vec![0.; PARAMS.len()])
        .unwrap()
        .with_score_basis(QueryScoreBasis::SignedPoincare)
        .unwrap();
    assert_eq!(read(&zero).raw_gain_gradient(), 0.);
    assert!(read(&zero).step_split_gain_at_distance(0.125, 0.5).is_err());
    assert!(read(&zero).step_split_gain_at_distance(0.125, 0.).is_ok());
}

#[test]
fn split_gain_respects_both_budgets_and_never_borrows_a_missing_step() {
    let m = gradient_model();
    let gate = m
        .query_geometry(cfg(0), PARAMS.to_vec())
        .unwrap()
        .with_score_basis(QueryScoreBasis::SignedTangent)
        .unwrap();
    let saved = gate.checkpoint().unwrap();
    let mut loss = gate.paired_loss_gradients(&WINDOWS, [4, 5], 0.5).unwrap();
    let d = 0.125;
    for share in [0., 0.25, 0.5, 0.75, 1.] {
        let next = loss.step_split_gain_at_distance(d, share).unwrap();
        let raw = f64::from(next.config().raw_gain) - f64::from(gate.config().raw_gain);
        let gate_norm = next
            .parameters()
            .iter()
            .zip(gate.parameters())
            .fold(0_f64, |n, (&x, &y)| n.hypot(f64::from(x) - f64::from(y)));
        assert!((gate_norm - d * (1. - share).sqrt()).abs() < 1e-6);
        assert!((raw.abs() - d * share.sqrt()).abs() < 1e-6);
        assert!((gate_norm.hypot(raw) - d).abs() < 1e-6);
        assert_eq!(
            next.parameters(),
            loss.step_at_distance(d * (1. - share).sqrt())
                .unwrap()
                .parameters()
        );
        assert_eq!(next.qkv_weights().unwrap(), gate.qkv_weights().unwrap());
        if share == 0. {
            assert_eq!(
                next.checkpoint().unwrap(),
                loss.step_at_distance(d).unwrap().checkpoint().unwrap()
            );
        } else {
            assert!(raw * loss.raw_gain_gradient() < 0.);
        }
        let (bytes, id) = next.checkpoint().unwrap();
        assert_eq!(
            m.restore_query_geometry(&bytes, &id)
                .unwrap()
                .checkpoint()
                .unwrap(),
            (bytes, id)
        );
    }
    for invalid in [f64::NAN, -f64::EPSILON, 1. + f64::EPSILON, f64::INFINITY] {
        assert!(loss.step_split_gain_at_distance(0., invalid).is_err());
    }
    for bad in [-d, f64::NAN, f64::INFINITY, f64::MAX, 1e-200] {
        assert!(loss.step_split_gain_at_distance(bad, 0.5).is_err());
    }
    assert_eq!(
        loss.step_split_gain_at_distance(0., 0.5)
            .unwrap()
            .checkpoint()
            .unwrap(),
        saved
    );
    // The total length could still look right if the tiny gain step vanished.
    assert_ne!(gate.config().raw_gain, 0.);
    assert!(loss.step_split_gain_at_distance(d, 1e-100).is_err());
    assert!(loss
        .step_split_gain_at_distance(d, 1. - f64::EPSILON)
        .is_err());
    let gain_only = loss.step_split_gain_at_distance(d, 1.).unwrap();
    assert_eq!(gain_only.parameters(), gate.parameters());
    assert_ne!(gain_only.config().raw_gain, gate.config().raw_gain);
    assert_eq!(gate.checkpoint().unwrap(), saved);
    loss.target_tokens += 1;
    assert!(loss.step_split_gain_at_distance(d, 1.).is_err());
}

#[test]
fn zero_is_masked_ce_and_swaps_and_complete_pair_merges_preserve_the_update() {
    let gate = gradient_model()
        .query_geometry(cfg(1), PARAMS.to_vec())
        .unwrap();
    let mut labels = [-100; 20];
    for i in [4, 9, 14, 19] {
        labels[i] = WINDOWS[i] as i64;
    }
    let ce = gate
        .loss_gradients(&WINDOWS, [4, 5], Some(&labels))
        .unwrap();
    let zero = gate.paired_loss_gradients(&WINDOWS, [4, 5], 0.).unwrap();
    assert_eq!(ce.loss, zero.loss);
    assert_eq!(ce.gradients(), zero.gradients());
    let mut swapped = WINDOWS;
    swapped[..10].rotate_left(5);
    let score = |w: &[usize]| {
        gate.paired_loss_gradients(w, [w.len() / 5, 5], 0.375)
            .unwrap()
    };
    let dense = score(&WINDOWS);
    let merged = score(&WINDOWS[..10]).merge(&score(&WINDOWS[10..])).unwrap();
    for other in [score(&swapped), merged] {
        assert_eq!(other.target_tokens, 4);
        assert!((dense.loss - other.loss).abs() < 5e-7);
        close(dense.gradients(), other.gradients());
        assert!((dense.raw_gain_gradient() - other.raw_gain_gradient()).abs() < 1e-7);
        let a = dense.step_with_gain_at_distance(0.125).unwrap();
        let b = other.step_with_gain_at_distance(0.125).unwrap();
        close(a.parameters(), b.parameters());
        assert!((a.config().raw_gain - b.config().raw_gain).abs() < 1e-6);
        let a = dense.step_split_gain_at_distance(0.125, 0.5).unwrap();
        let b = other.step_split_gain_at_distance(0.125, 0.5).unwrap();
        close(a.parameters(), b.parameters());
        assert_eq!(a.config().raw_gain, b.config().raw_gain);
        close(
            dense.step_at_distance(0.125).unwrap().parameters(),
            other.step_at_distance(0.125).unwrap().parameters(),
        );
    }
}

#[test]
fn paired_query_rejects_malformed_pairs_before_learning() {
    let gate = load().query_geometry(cfg(0), PARAMS.to_vec()).unwrap();
    for mix in [f64::NAN, f64::INFINITY, -1e-20, 1. + f64::EPSILON] {
        assert!(gate.paired_loss_input_count([4, 5], mix).is_err());
    }
    for shape in [[1, 5], [3, 5], [0, 5], [4, 1], [4, 0], [usize::MAX - 1, 5]] {
        assert!(gate.paired_loss_input_count(shape, 0.5).is_err());
    }
    assert!(gate
        .paired_loss_gradients(&WINDOWS[..19], [4, 5], 0.5)
        .is_err());
    for id in [WINDOWS[14], 11, usize::MAX] {
        let mut bad = WINDOWS;
        bad[19] = id;
        assert!(gate.paired_loss_gradients(&bad, [4, 5], 0.5).is_err());
    }
}

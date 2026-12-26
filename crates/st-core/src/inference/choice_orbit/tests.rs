// SPDX-License-Identifier: AGPL-3.0-or-later

use super::*;

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} vs {b}");
}

#[test]
fn cyclic_transport_rewards_identity_not_slot_loyalty() {
    let plan = ChoiceOrbit::cyclic(3).unwrap();
    assert_eq!(
        plan.orders(),
        &[vec![0, 1, 2], vec![1, 2, 0], vec![2, 0, 1]]
    );
    let fixed = vec![vec![2.0, 0.0, 0.0]; 3];
    let wrong = plan.readout(&fixed, ChoiceInput::Weights).unwrap();
    assert_eq!((wrong.selected, wrong.arithmetic_selected), (None, None));
    assert!(wrong.balanced);
    close(wrong.dispersion, 2.0 / 3.0);
    close(wrong.coherence.diagnostics.mean_coherence, 0.0);
    assert!(wrong.logit_gradient.is_none());

    let rows = vec![
        vec![2.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0],
        vec![0.0, 9.0, 0.0],
    ];
    let same = plan.readout(&rows, ChoiceInput::Weights).unwrap();
    assert_eq!(same.selected, Some(0));
    close(same.dispersion, 0.0);
    assert_eq!(same.probabilities, [1.0, 0.0, 0.0]);
    close(same.coherence.partial["coherence_mean"], 1.0);
    close(same.coherence.control.unwrap().spectral_pressure, 1.0);
    let backwards = ChoiceOrbit::new(vec![vec![0, 1, 2], vec![2, 0, 1], vec![1, 2, 0]]).unwrap();
    assert_eq!(
        backwards
            .readout(&rows, ChoiceInput::Weights)
            .unwrap()
            .selected,
        None
    );
}

#[test]
fn geometry_and_arithmetic_can_really_disagree() {
    let plan = ChoiceOrbit::new(vec![vec![0, 1]; 3]).unwrap();
    let rows = vec![vec![1.0, 0.0], vec![21.0, 79.0], vec![0.21, 0.79]];
    let out = plan.readout(&rows, ChoiceInput::Weights).unwrap();
    assert!(!out.balanced);
    assert_eq!((out.selected, out.arithmetic_selected), (Some(0), Some(1)));
    let a = (1.0 + 2.0 * 0.21_f64.sqrt()).powi(2);
    close(out.probabilities[0], a / (a + 4.0 * 0.79));
    close(out.arithmetic[0], 1.42 / 3.0);
}

#[test]
fn relabeling_and_reordering_preserve_probabilities_and_dispersion() {
    let x = vec![
        vec![0.0, 1.0, 3.0],
        vec![2.0, -2.0, 1.5],
        vec![3.0, 0.0, -1.0],
    ];
    let p = ChoiceOrbit::cyclic(3).unwrap();
    let first = p.readout(&x, ChoiceInput::Logits).unwrap();
    let relabel = [2, 1, 0];
    let orders = p
        .orders()
        .iter()
        .rev()
        .map(|r| r.iter().map(|&i| relabel[i]).collect())
        .collect();
    let second = ChoiceOrbit::new(orders)
        .unwrap()
        .readout(
            &x.iter().rev().cloned().collect::<Vec<_>>(),
            ChoiceInput::Logits,
        )
        .unwrap();
    for (i, &j) in relabel.iter().enumerate() {
        close(first.probabilities[i], second.probabilities[j]);
    }
    close(first.dispersion, second.dispersion);
    assert_eq!(second.selected, first.selected.map(|i| relabel[i]));
}

#[test]
fn slot_gradient_matches_central_differences_in_a_rectangular_plan() {
    let p = ChoiceOrbit::new(vec![vec![2, 0, 1], vec![1, 0, 2]]).unwrap();
    let x = vec![vec![-0.2, 0.9, 2.7], vec![2.0, -4.2, -0.5]];
    let out = p.readout(&x, ChoiceInput::Logits).unwrap();
    let (spread, grad) = p.consistency(&x).unwrap();
    assert_eq!(out.dispersion, spread);
    assert_eq!(out.logit_gradient.as_ref().unwrap(), &grad);
    let step = 1e-5;
    for (v, row) in grad.iter().enumerate() {
        close(row.iter().sum(), 0.0);
        for (i, &g) in row.iter().enumerate() {
            let at = |delta| {
                let mut changed = x.clone();
                changed[v][i] += delta;
                p.consistency(&changed).unwrap().0
            };
            let numeric = (at(step) - at(-step)) / (2.0 * step);
            assert!((g - numeric).abs() < 1e-9, "{v}/{i}: {g} vs {numeric}");
        }
    }
}

#[test]
fn rejects_partial_or_ambiguous_evidence_and_extreme_inputs_stay_finite() {
    for size in [0, 1, MAX_ORBIT_SIZE + 1, usize::MAX] {
        assert!(ChoiceOrbit::cyclic(size).is_err());
    }
    for bad in [vec![0, 0], vec![0, 2], vec![1]] {
        assert!(ChoiceOrbit::new(vec![vec![0, 1], bad]).is_err());
    }
    let p = ChoiceOrbit::cyclic(2).unwrap();
    assert!(p.readout(&[], ChoiceInput::Logits).is_err());
    for bad in [
        vec![],
        vec![0.0; 2],
        vec![0.1, -0.1],
        vec![f64::NAN, 1.0],
        vec![1.0, f64::INFINITY],
    ] {
        assert!(p
            .readout(&[bad, vec![0.0, 1.0]], ChoiceInput::Weights)
            .is_err());
    }
    assert!(p
        .consistency(&[vec![1.0, 2.0], vec![0.0, f64::NEG_INFINITY]])
        .is_err());
    assert!(
        serde_json::from_str::<ChoiceOrbitRequest>(r#"{"rows":[[1,2],[2,1]],"winner":1}"#).is_err()
    );
    let extreme = p
        .readout(
            &[vec![f64::MAX, -f64::MAX], vec![-f64::MAX, f64::MAX]],
            ChoiceInput::Logits,
        )
        .unwrap();
    assert_eq!(extreme.selected, Some(0));
    assert!(extreme
        .logit_gradient
        .unwrap()
        .iter()
        .flatten()
        .all(|g| g.is_finite()));
    let weights = p
        .readout(
            &[vec![f64::MAX; 2], vec![f64::from_bits(1); 2]],
            ChoiceInput::Weights,
        )
        .unwrap();
    assert_eq!(weights.selected, None);
    close(weights.probabilities.iter().sum(), 1.0);
}

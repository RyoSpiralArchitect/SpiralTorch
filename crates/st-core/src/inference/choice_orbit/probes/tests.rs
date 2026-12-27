// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

fn cutoff_menu(n: &[i32]) -> ChoiceTargetRequest {
    let d = 2f64.powi(-24);
    let h = 2f64.powi(-31);
    let u = 2f64.powi(-59);
    ChoiceTargetRequest {
        likelihoods: n
            .iter()
            .map(|&i| vec![1., if i == 12 { 1. } else { 1. - h }, f64::from(i) * u, 0.])
            .collect(),
        targets: vec![vec![0.5, 0.5 + d, 1., 0.]],
        budget: 1,
        ridge: 1.,
        geometry: ChoiceProbeGeometry::Probability,
    }
}

#[test]
fn narrow_cutoff_does_not_discard_true_winner() {
    assert_eq!(cutoff_menu(&[12, 24]).evaluate().unwrap().selected, [0]);
    assert_eq!(cutoff_menu(&[12]).evaluate().unwrap().selected, [0]);
}
#[test]
fn narrow_cutoff_is_reapplied_after_recalculation() {
    assert!(cutoff_menu(&[17, 18])
        .evaluate()
        .unwrap()
        .selected
        .is_empty());
    assert!(cutoff_menu(&[18]).evaluate().unwrap().selected.is_empty());
}

#[test]
fn narrow_repeated_rank_one_stops_after_the_first_update() {
    let d = 2f64.powi(-25);
    let q = ChoiceTargetRequest {
        likelihoods: vec![vec![1., 1., 0., 0.]; 2],
        targets: vec![
            vec![d, d, 0., 0.],
            vec![d, d, 0., 0.],
            vec![0.75, 0., 0.75, 0.],
        ],
        ridge: 1.,
        budget: 2,
        geometry: ChoiceProbeGeometry::Probability,
    };
    let p = q.evaluate().unwrap();
    assert_eq!(p.selected, [0]);
    assert_eq!(p.near_best[0].len(), 2);
}

#[test]
fn narrow_cutoff_repeated_rank_one_has_bounded_work() {
    let request = ChoiceTargetRequest {
        likelihoods: vec![vec![0., 2f64.powi(-47)]; 64],
        targets: vec![vec![f64::from_bits(1), 1.]; 64],
        ridge: 1.,
        budget: 64,
        geometry: ChoiceProbeGeometry::Root,
    };
    // Measure the work dimensions before any large integer elimination.
    let exact = ranking::Ranking::new(
        &request.likelihoods,
        request.geometry,
        request.ridge,
        &request.targets,
    );
    assert_eq!(exact.dimensions(), (1, 1));
    let p = request.evaluate().unwrap();
    assert_eq!(p.target_count, 64);
    assert_eq!(p.selected, (0..64).collect::<Vec<_>>());
    assert_eq!(p.near_best[0].len(), 64);
    let q = ChoiceTargetRequest {
        targets: vec![request.targets[0].clone()],
        ..request
    };
    assert_eq!(p.risk_gains, q.evaluate().unwrap().risk_gains);
}

#[test]
fn narrow_cutoff_after_an_intervening_ordinary_round() {
    let a = vec![1., 1., 0., 0.];
    let b = vec![1., 0., 1., 0.];
    let c = vec![1., 0., 0., 1.];
    for (n, count) in [(34., 3), (35., 4)] {
        let d = n * 2f64.powi(-30);
        let request = ChoiceTargetRequest {
            likelihoods: vec![a.clone(), b.clone(), vec![0., 1., 0., 1.], c.clone()],
            targets: vec![a.clone(), vec![0.5, 0., 0.5, 0.], vec![d, 0., 0., d]],
            budget: 4,
            ridge: 1.,
            geometry: ChoiceProbeGeometry::Probability,
        };
        assert_eq!(
            request.evaluate().unwrap().selected,
            (0..count).collect::<Vec<_>>()
        );
    }
}

#[test]
fn narrow_duplicate_menus_use_one_representative_per_gain() {
    let r: Vec<_> = (0..64).map(|i| i as f64 / 63.).collect();
    let q = ChoiceTargetRequest {
        likelihoods: vec![r.clone(); 64],
        targets: vec![r; 64],
        ridge: 0.25,
        budget: 64,
        geometry: ChoiceProbeGeometry::Root,
    };
    let p = q.evaluate().unwrap();
    assert_eq!(p.selected, (0..64).collect::<Vec<_>>());
    assert_eq!(p.near_best[0].len(), 64);
}

#[test]
fn narrow_reporting_band_does_not_drop_the_true_best() {
    let a = 3. / 8.;
    let d = 2f64.powi(-16);
    for e in [2f64.powi(-53), 0.] {
        let spec = ChoiceTargetRequest {
            likelihoods: vec![
                vec![0., 1., 1., 0., 1., 1.],
                vec![1. - e, 0., 0., 0., 1., 0.],
                vec![0.5, 0.5 + 2. * d, 0.5, 0., 1., 0.5],
            ],
            targets: vec![vec![a + d, 2. * a - d, 0., a, a, a]],
            ridge: 1.,
            geometry: ChoiceProbeGeometry::Probability,
            budget: 2,
        };
        let p = spec.evaluate().unwrap();
        assert_eq!(p.selected, [0, 2]);
        assert!(p.near_best[0].iter().any(|entry| entry.id == 0));
    }
}

#[test]
fn narrow_root_gain_is_unchanged_by_uncompetitive_probe() {
    let d = 2f64.powi(-10);
    let mut x = ChoiceTargetRequest {
        likelihoods: vec![vec![1., 1., 0., 0.], vec![1., 0., 1., 0.]],
        targets: vec![vec![1., 0., 2f64.powi(-53), 1. - d]],
        ridge: 4.,
        geometry: ChoiceProbeGeometry::Root,
        budget: 1,
    };
    let before = x.evaluate().unwrap();
    assert_eq!(before.selected, [1]);
    x.likelihoods.push(vec![0., 0., d, d]);
    let after = x.evaluate().unwrap();
    assert_eq!(after.selected, [1]);
    assert_eq!(before.risk_gains, after.risk_gains);
}

#[test]
fn stable_equal_root_norms_with_different_radicands() {
    let mut x = spec(vec![
        (0..8)
            .flat_map(|i| {
                let p = if i < 3 { 0.125 } else { 0. };
                [p, 1. - p]
            })
            .collect(),
        [1. / 64., 63. / 64.].repeat(8),
    ]);
    x.budget = 1;
    x.ridge = 1. + 2f64.powi(-30);
    assert_eq!(x.evaluate().unwrap().selected, [0]);
}

#[test]
fn stable_root_complement_breaks_a_leading_tie() {
    let d = 2f64.powi(-399);
    let mut x = spec(vec![vec![0., d], vec![d, 4. * d], vec![4. * d, 9. * d]]);
    x.budget = 2;
    x.ridge = 1.;
    assert_eq!(x.evaluate().unwrap().selected, [2, 1]);
}

#[test]
fn stable_target_prefers_exact_alignment() {
    let x = ChoiceTargetRequest {
        targets: vec![vec![0., 0., 0., 0., 1.]],
        likelihoods: vec![
            vec![1., 1., 1., 1., 0.],
            vec![2f64.powi(-57), 0., 0., 0., 1.],
        ],
        ridge: 4.,
        budget: 1,
        geometry: ChoiceProbeGeometry::Probability,
    };
    assert_eq!(x.evaluate().unwrap().selected, [0]);
}

#[test]
fn genuine_near_ties_use_the_input_instead_of_the_display_tolerance() {
    for d in [2f64.powi(-50), 2f64.powi(-200), f64::from_bits(1)] {
        let mut x = spec(vec![vec![0., 1., d], vec![0., 1., 0.]]);
        x.ridge = 1.;
        x.geometry = ChoiceProbeGeometry::Probability;
        assert_eq!(x.evaluate().unwrap().selected, [1, 0]);
    }
}

#[test]
fn equal_norm_at_different_means_respects_original_id_then_prefix() {
    let mut x = spec(vec![
        vec![1., 1., 1., 1., 0.],
        vec![1., 0., 0., 0., 0.],
        vec![0.5, 1., 0., 0.875, 0.5],
    ]);
    x.geometry = ChoiceProbeGeometry::Probability;
    x.ridge = 1.;
    x.budget = 2;
    // At prefix 0 the other gains are 7/9 and 39/64.
    assert_eq!(x.evaluate().unwrap().selected, [0, 1]);
    // Now 51/64 > 7/9. Starting with probe 1 instead would leave
    // only 1591/2304, so the first tie determines the entire set.
    x.likelihoods[2] = vec![1., 1., 0., 0.25, 9. / 16.];
    assert_eq!(x.evaluate().unwrap().selected, [0, 2]);
    x.likelihoods[2] = vec![0.875, 0.875, 0., 0., 0.25];
    assert_eq!(x.evaluate().unwrap().selected, [0, 2]);
}

#[test]
fn complementary_root_contrasts_do_not_change_rank_at_a_boundary() {
    let d = 2f64.powi(-52);
    let mut x = spec(vec![vec![0., d, 1., 1.], vec![1., 1. - d, 0., 0.]]);
    x.budget = 1;
    x.ridge = 1.;
    assert_eq!(x.evaluate().unwrap().selected, [0]);
}

#[test]
fn inert_rows_cannot_decide_a_sixth_order_direction() {
    let d = 2f64.powi(-100);
    let raw = [
        [4, 0, 2, 2, 3, 1],
        [2, 2, 4, 0, 3, 1],
        [2, 0, 0, 2, 1, 1],
        [2, 0, 2, 0, 1, 1],
    ];
    let mut x = spec(
        raw.iter()
            .map(|r| r.iter().map(|&v| f64::from(v) * d).collect())
            .collect(),
    );
    x.geometry = ChoiceProbeGeometry::Probability;
    x.budget = 3;
    x.ridge = 1.;
    // The true final difference is 128 d^6 / ((1+8 d^2)(1+12 d^2)).
    assert_eq!(x.evaluate().unwrap().selected, [0, 1, 3]);
    x.likelihoods.push(vec![d * d; 6]);
    assert_eq!(x.evaluate().unwrap().selected, [0, 1, 3]);
}

#[test]
fn target_replication_right_at_the_cutoff() {
    let x = |d| vec![0., d, 0., d];
    let t = |d| vec![0., 0., d, d];
    let set = [
        x(2f64.powi(-25)),
        x(2f64.powi(-25)),
        t(1. - 9. * 2f64.powi(-53)),
        t(2f64.powi(-27)),
        t(2f64.powi(-27)),
        t(2f64.powi(-28)),
        t(2f64.powi(-28)),
        t(2f64.powi(-28)),
    ];
    for copies in [1, 3, 8] {
        let plan = ChoiceTargetRequest {
            likelihoods: vec![x(1.)],
            targets: set.iter().cycle().take(8 * copies).cloned().collect(),
            budget: 1,
            geometry: ChoiceProbeGeometry::Probability,
            ridge: 1.,
        }
        .evaluate()
        .unwrap();
        assert_eq!(plan.selected, [0], "copies {copies}");
    }
}

#[test]
fn complement_observations_do_not_break_a_tie() {
    let mut x = spec(vec![vec![1., 1., 1., 1., 0.], vec![0., 0., 0., 0., 1.]]);
    x.ridge = 1.;
    x.budget = 1;
    x.geometry = ChoiceProbeGeometry::Probability;
    assert_eq!(x.evaluate().unwrap().selected, [0]);
}

#[test]
fn equal_tiny_norms_still_prefer_a_new_direction() {
    let d = 2f64.powi(-600);
    let mut x = spec(vec![
        vec![2. * d, 0., d, d],
        vec![2. * d, 0., d, d],
        vec![d, d, 2. * d, 0.],
    ]);
    x.ridge = 1.;
    x.budget = 2;
    x.geometry = ChoiceProbeGeometry::Probability;
    assert_eq!(x.evaluate().unwrap().selected, [0, 2]);
}

#[test]
fn equal_replication_of_targets_cannot_change_resolution() {
    let d = 2f64.powi(-23);
    let targets = [vec![0., 0., 1., 1.], vec![0., d, 0., d]];
    for n in [1, 3, 32] {
        let p = ChoiceTargetRequest {
            likelihoods: vec![vec![0., 1., 0., 1.]],
            targets: targets.iter().cycle().take(n * 2).cloned().collect(),
            budget: 1,
            geometry: ChoiceProbeGeometry::Probability,
            ridge: 1.,
        }
        .evaluate()
        .unwrap();
        assert_eq!(p.selected, [0], "multiplicity {n}");
        assert_eq!(p.risk_gains, [2f64.powi(-48)]);
    }
}

#[test]
fn regression_probe_permutations_preserve_mathematical_ties() {
    let d = 2f64.powi(-27);
    let mut x = spec(vec![
        vec![0.5, 0., 1., 0.5 + d, 0.5 - d],
        vec![0.5, 0.5 + d, 0.5 - d, 0., 1.],
    ]);
    x.geometry = ChoiceProbeGeometry::Probability;
    x.ridge = 1.;
    let plan = x.evaluate().unwrap();
    assert_eq!(plan.selected[0], 0);
    assert_eq!(plan.near_best[0].len(), 2);
    assert_eq!(plan.near_best[0][0].gain, plan.near_best[0][1].gain);
}

#[test]
fn regression_probe_tiny_scores_do_not_force_an_artificial_tie() {
    let d = 2f64.powi(-600);
    let mut x = spec(vec![vec![d, 0.], vec![2. * d, 0.]]);
    x.geometry = ChoiceProbeGeometry::Probability;
    x.ridge = 1.;
    let plan = x.evaluate().unwrap();
    assert_eq!(plan.selected[0], 1);
    assert_eq!(plan.near_best[0].len(), 1);
    // The true gain is too small to report, but still determines ranking.
    assert_eq!(plan.log_gains[0], 0.);
}

#[test]
fn remaining_tiny_probes_and_targets_keep_their_relative_order() {
    let d = f64::from_bits(1);
    for ridge in [1e-6, 1., 100.] {
        let mut x = spec(vec![vec![d, 0.], vec![2. * d, 0.], vec![0., 1.]]);
        x.geometry = ChoiceProbeGeometry::Probability;
        x.ridge = ridge;
        x.budget = 3;
        let p = x.evaluate().unwrap();
        assert_eq!(p.selected, [2, 1, 0]);
        assert_eq!(p.near_best[1].len(), 1);
        assert_eq!(p.log_gains[1], 0.);
        let target = ChoiceTargetRequest {
            likelihoods: vec![vec![0., 0., 1., 1.], vec![0., 1., 1., 0.]],
            targets: vec![vec![0., d, d, 0.]],
            budget: 2,
            geometry: x.geometry,
            ridge,
        }
        .evaluate()
        .unwrap();
        assert_eq!(target.selected, [1]);
        assert_eq!(target.risk_gains, [0.]);
    }
}

#[test]
fn near_best_follows_the_selected_prefix_without_tie_breaking() {
    let rows = vec![
        vec![1., 1., 0., 0.],
        vec![1., 1., 0., 0.],
        vec![1., 0., 1., 0.],
        vec![0.5; 4],
    ];
    let p = spec(rows).evaluate().unwrap();
    assert_eq!(p.selected, [0, 2, 1]);
    let sets: Vec<Vec<_>> = p
        .near_best
        .iter()
        .map(|r| r.iter().map(|c| c.id).collect())
        .collect();
    assert_eq!(sets, [vec![0, 1, 2], vec![2], vec![1]]);
    for (r, (&id, &gain)) in p.near_best.iter().zip(p.selected.iter().zip(&p.log_gains)) {
        assert!(r.iter().any(|entry| entry.id == id && entry.gain == gain));
    }
}

#[test]
fn target_design_asks_for_the_required_partition_or_stops() {
    let rows = vec![
        vec![0., 0., 1., 1.],
        vec![0., 1., 0., 1.],
        vec![0., 1., 1., 0.],
        vec![0.4; 4],
    ];
    let mut x = ChoiceTargetRequest {
        likelihoods: rows.clone(),
        targets: vec![rows[2].clone()],
        budget: 4,
        geometry: ChoiceProbeGeometry::Probability,
        ridge: 0.25,
    };
    assert_eq!(spec(rows.clone()).evaluate().unwrap().selected[0], 0);
    for (geometry, expected) in [
        (ChoiceProbeGeometry::Probability, 1. / 1.25),
        (ChoiceProbeGeometry::Root, 1. / 2.25),
    ] {
        x.geometry = geometry;
        let p = x.evaluate().unwrap();
        assert_eq!(p.inert, [3]);
        assert_eq!(p.selected, [2]);
        assert_eq!(p.near_best.len(), 1);
        assert_eq!(p.near_best[0].len(), 1);
        assert_eq!(p.near_best[0][0].id, 2);
        assert_eq!(p.near_best[0][0].gain, p.risk_gains[0]);
        assert_eq!(p.risk_before, 4.);
        assert!((p.risk_after - expected).abs() < 2e-14);
        assert!((p.risk_gains[0] + expected - 4.).abs() < 2e-14);
        for ridge in [1e-6, default_ridge(), 100.] {
            x.ridge = ridge;
            assert_eq!(x.evaluate().unwrap().selected, [2]);
        }
        x.ridge = 0.25;
    }
    x.likelihoods.truncate(2);
    x.budget = 2;
    let p = x.evaluate().unwrap();
    assert!(p.selected.is_empty()); // XOR needs a nonlinear combination.
    assert!(p.near_best.is_empty());
    assert_eq!(p.risk_before, p.risk_after);
    x.targets = vec![vec![0.8; 4]];
    let p = x.evaluate().unwrap();
    assert!(p.selected.is_empty());
    assert_eq!(p.risk_before, 0.);
}

#[test]
fn bounded_targets_share_the_probe_columns() {
    let mut x = ChoiceTargetRequest {
        likelihoods: vec![vec![0., 1.]],
        targets: Vec::new(),
        budget: 1,
        geometry: ChoiceProbeGeometry::Root,
        ridge: 1e-6,
    };
    for bad in [
        vec![],
        vec![vec![0., 0.]; 65],
        vec![vec![1.]],
        vec![vec![1.; 3]],
    ] {
        x.targets = bad;
        assert_eq!(x.evaluate().unwrap_err(), ChoiceTargetError::Shape);
    }
    for v in [f64::NAN, f64::INFINITY, 1.1, -0.01] {
        x.targets = vec![vec![0., v]];
        assert_eq!(
            x.evaluate().unwrap_err(),
            ChoiceTargetError::Probability(0, 1)
        );
    }
    x.targets = vec![vec![0., 1e-130]];
    let p = x.evaluate().unwrap();
    assert_eq!(p.selected, [0]);
    assert!(p.risk_gains[0] > 0.);
}

fn spec(rows: Vec<Vec<f64>>) -> ChoiceProbeRequest {
    ChoiceProbeRequest {
        budget: rows.len(),
        likelihoods: rows,
        geometry: ChoiceProbeGeometry::Root,
        ridge: default_ridge(),
    }
}

#[test]
fn selects_a_new_direction_before_a_duplicate_and_never_asks_an_inert_question() {
    let x = spec(vec![
        vec![0.4; 4],
        vec![0., 0., 1., 1.],
        vec![0., 0., 1., 1.],
        vec![0., 1., 0., 1.],
    ]);
    let result = x.evaluate().unwrap();
    assert_eq!(result.selected, [1, 3, 2]);
    assert_eq!(result.inert, [0]);
    for (&actual, expected) in
        result
            .log_gains
            .iter()
            .zip([41f64.ln(), 41f64.ln(), (81f64 / 41.).ln()])
    {
        assert!((actual - expected).abs() < 2e-14);
    }
    assert!(spec(vec![vec![1.; 2]])
        .evaluate()
        .unwrap()
        .selected
        .is_empty());
}

#[test]
fn boundaries_differ_but_the_uniform_tangent_is_matched() {
    let mut x = spec(vec![vec![0.4, 0.6], vec![0., 0.15]]);
    x.budget = 1;
    assert_eq!(x.evaluate().unwrap().selected, [1]);
    x.geometry = ChoiceProbeGeometry::Probability;
    assert_eq!(x.evaluate().unwrap().selected, [0]);
    let u = contrast(0.500001, 0.5, ChoiceProbeGeometry::Root);
    assert!((u / 1e-6 - 1.).abs() < 1e-8);
    let z = contrast(1e-130, 0., ChoiceProbeGeometry::Root);
    assert!(z > 7e-66 && z < 8e-66);
}

#[test]
fn scores_match_a_direct_two_by_two_determinant() {
    let mut x = spec(vec![
        vec![0.25, 0.125, 0.625],
        vec![0.8, 0.1, 0.1],
        vec![0.125, 0.75, 0.25],
    ]);
    x.budget = 2;
    for geometry in [ChoiceProbeGeometry::Probability, ChoiceProbeGeometry::Root] {
        x.geometry = geometry;
        let result = x.evaluate().unwrap();
        let centered = |i: usize| {
            let mut r: Vec<_> = x.likelihoods[i]
                .iter()
                .map(|&v| match geometry {
                    ChoiceProbeGeometry::Probability => v,
                    ChoiceProbeGeometry::Root => (v.sqrt() - (1. - v).sqrt()) / 2f64.sqrt(),
                })
                .collect();
            let mu = r.iter().sum::<f64>() / 3.;
            for v in &mut r {
                *v -= mu;
            }
            r
        };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / x.ridge;
        let p = centered(result.selected[0]);
        let pair = |j| {
            let q = centered(j);
            (1. + dot(&p, &p)) * (1. + dot(&q, &q)) - dot(&p, &q).powi(2)
        };
        let d = pair(result.selected[1]);
        assert!((d.ln() - result.log_gains.iter().sum::<f64>()).abs() < 1e-12);
        for i in 0..3 {
            let q = centered(i);
            assert!(dot(&p, &p) + 1e-12 >= dot(&q, &q));
            if i != result.selected[0] {
                assert!(d + 1e-12 >= pair(i));
            }
        }
    }
}

#[test]
fn stable_for_sixty_four_repeated_directions() {
    let mut x = spec(vec![(0..64).map(|i| (i % 2) as f64).collect(); 64]);
    x.ridge = 1e-6;
    let r = x.evaluate().unwrap();
    assert_eq!(r.selected, (0..64).collect::<Vec<_>>());
    assert!((r.log_gains.iter().sum::<f64>() - (1. + 64. * 32. / x.ridge).ln()).abs() < 1e-8);
}

#[test]
fn rejects_bad_inputs_even_after_the_last_selectable_row() {
    let mut x = spec(vec![vec![0., 1.], vec![0., 1.]]);
    for p in [f64::NAN, f64::INFINITY, -1., 1.001] {
        x.likelihoods[1][1] = p;
        assert_eq!(
            x.evaluate().unwrap_err(),
            ChoiceProbeError::Probability(1, 1)
        );
    }
    x.likelihoods[1].pop();
    assert_eq!(x.evaluate().unwrap_err(), ChoiceProbeError::Shape);
    let mut x = spec(vec![vec![0., 1.]]);
    x.budget = 2;
    assert_eq!(x.evaluate().unwrap_err(), ChoiceProbeError::Budget);
    x.budget = 1;
    x.ridge = f64::NAN;
    assert_eq!(x.evaluate().unwrap_err(), ChoiceProbeError::Ridge);
}

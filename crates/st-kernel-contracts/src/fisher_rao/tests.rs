use super::*;

#[test]
fn replay_causal_decay_can_choose_separate_endpoint_charts() {
    check_decay::<64>(&[-10000., -128.]);
    check_decay::<128>(&[-10000.]);
}

#[test]
fn replay_far_column_subnormal_logit_is_independent_of_unused_rows() {
    // At the support edge the exponential of half the gap needs
    // nearly 1500 leading fractional bits. A perturbation to another
    // coordinate must survive both centering and retained reduction.
    for e in [2f32.powi(-120), f32::from_bits(1)] {
        for gap in [2000., 2048. - 2f32.powi(-13)] {
            let x = [0., 0., -gap, e, 0., -gap, -e, 0., -gap, 0., 0., 0.];
            let mut observed = Vec::new();
            for (time, other) in [(3, false), (4, false), (4, true)] {
                let spec = FisherRaoBiasSpec::new([1, time, 3], 1).unwrap();
                let f = FisherRaoBiasForward::new(spec, &x[..3 * time], &[0.]).unwrap();
                for s in [0., 2.] {
                    let mut seed = vec![0.; time * time];
                    seed[time] = 1.;
                    seed[2 * time] = s;
                    // Force retained replay via a different seeded edge,
                    // without changing the derivative at the first row.
                    if other {
                        seed[3 * time + 1] = 1.;
                    }
                    observed.push(f.backward(&seed).unwrap().coordinates[2].to_bits());
                }
            }
            // To first order, the two seeded pairs contribute opposite
            // projections of equal magnitude. Their quadratic residues
            // cannot reverse the sign for either of these two seeds.
            assert_eq!(
                observed,
                [
                    (-0f32).to_bits(),
                    0,
                    (-0f32).to_bits(),
                    0,
                    (-0f32).to_bits(),
                    0
                ],
                "{e:e} {gap}"
            );
        }
    }
}

#[test]
fn replay_concentrated_endpoint_has_a_zero_projection() {
    const T: usize = 256;
    let s = FisherRaoBiasSpec::new([1, T, 2], 1).unwrap();
    let mut logits = vec![0.; T * 2];
    let mut seed = vec![0.; T * T];
    for i in 0..T / 2 {
        logits[2 * i] = 0.5 * i as f32;
        logits[2 * i + 1] = -10000.;
        logits[T + 2 * i] = -80. - 0.5 * i as f32;
        let row = (i + T / 2) * T;
        seed[row..row + T / 2].fill(1.);
    }
    let f = FisherRaoBiasForward::new(s, &logits, &[0.]).unwrap();
    close_chart::MASS_VISITS.with(|calls| {
        calls.set(0);
        let g = f.backward(&seed).unwrap();
        let visits = calls.replace(0);
        assert!(g.raw_gain[0] < 0.);
        assert!(g.coordinates[..T].iter().all(|v| *v == 0.));
        assert!(g.coordinates[T] > 0. && g.coordinates[T + 1] < 0.);
        assert_eq!(visits, 0);
    });
}

fn check_decay<const T: usize>(masks: &[f32]) {
    let s = FisherRaoBiasSpec::new([1, T, T], 1).unwrap();
    for &mask in masks {
        let mut logits = vec![mask; T * T];
        for (t, row) in logits.as_chunks_mut::<T>().0.iter_mut().enumerate() {
            for (j, v) in row[..=t].iter_mut().enumerate() {
                *v = j as f32 - t as f32;
            }
        }
        let f = FisherRaoBiasForward::new(s, &logits, &[0.]).unwrap();
        close_chart::MASS_VISITS.with(|calls| {
            calls.set(0);
            let g = f.backward(&vec![1.; T * T]).unwrap();
            let visits = calls.replace(0);
            assert!(g.raw_gain[0] < 0.);
            assert!(g.coordinates[T] > 0. && g.coordinates[T + 1] < 0.);
            assert!(visits <= T * T * 2, "{mask}: {visits} mass visits");
        });
    }
}

#[test]
fn replay_far_column_matches_the_unscaled_pullback_bitwise() {
    // Two equal spectator rows on a seeded edge disable the lift
    // without changing the objective. Compare every bit, including both zeros.
    for tails in [
        [-1500.; 3],
        [-2048.; 3],
        [-1600., -2049., -1601.],
        [-1400., -1500., -2048.],
    ] {
        let run = |t: usize| {
            let spec = FisherRaoBiasSpec::new([1, t, 4], 1).unwrap();
            let x = [
                0., -2., -1., tails[0], -2., 0., -1., tails[1], 0., -2.00001, -1., tails[2], 0.,
                0., 0., 0., 0., 0., 0., 0.,
            ];
            let f = FisherRaoBiasForward::new(spec, &x[..4 * t], &[0.]).unwrap();
            let mut seed = vec![0.; t * t];
            seed[t] = 1.;
            seed[2 * t] = 0.125;
            seed[2 * t + 1] = -1.;
            if t == 5 {
                seed[4 * t + 3] = 1.;
            }
            let g = f.backward(&seed).unwrap();
            g.coordinates[..12]
                .iter()
                .chain(&g.raw_gain)
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        let actual = run(3);
        assert_eq!(actual, run(4), "{tails:?}");
        assert_eq!(actual, run(5), "{tails:?}");
        if tails == [-1500.; 3] {
            assert!(actual.contains(&(-0.0f32).to_bits()));
            assert!(actual.contains(&0));
        }
    }
}

#[test]
fn replay_mask_cutoff_respects_the_low_bits_during_projection() {
    const T: usize = 8;
    const C: usize = 2 * T + 2;
    let s = FisherRaoBiasSpec::new([1, T, C], 1).unwrap();
    let run = |last| {
        let mut logits = Vec::new();
        for t in 0..T {
            logits.push(2_f32.powi(-50));
            logits.extend([-1., -2.].repeat(T));
            logits.push(last);
            logits[t * C + 1 + 2 * t] = -0.25;
        }
        let f = FisherRaoBiasForward::new(s, &logits, &[0.]).unwrap();
        close_chart::MASS_VISITS.with(|calls| {
            calls.set(0);
            let g = f.backward(&[1.; T * T]).unwrap();
            (g.coordinates, g.raw_gain, calls.replace(0))
        })
    };
    let masked = run(-2049.);
    let just_masked = run(-2048.);
    assert_eq!(just_masked.2, masked.2);
    assert_eq!(just_masked.0, masked.0);
    assert_eq!(just_masked.1, masked.1);
}

#[test]
fn replay_cancelling_rows_stay_inside_their_mask_on_both_paths() {
    // Two groups with disjoint support; only the uniform rows see
    // opposing updates. Exercise both sides of the retained page size.
    for cols in [32, 4098] {
        let s = FisherRaoBiasSpec::new([1, 6, cols], 1).unwrap();
        let mut logits = vec![-10000.; 6 * cols];
        for (i, row) in logits.chunks_exact_mut(cols).enumerate() {
            let first = (i / 3) * 16;
            for (j, v) in row[first..first + 16].iter_mut().enumerate() {
                *v = if i % 3 == 0 || j % 2 + 1 == i % 3 {
                    0.
                } else {
                    -1.
                };
            }
        }
        let f = FisherRaoBiasForward::new(s, &logits, &[0.]).unwrap();
        retained::PAIR_REPLAYS.with(|calls| {
            calls.set(0);
            let g = f.backward(&[1.; 36]).unwrap();
            let replayed = calls.replace(0);
            assert!(g.raw_gain[0] < 0.);
            assert_eq!(g.coordinates[0], 0.);
            assert_eq!(g.coordinates[3 * cols + 16], 0.);
            assert_ne!(g.coordinates[cols], 0.);
            assert!(replayed <= 4, "{cols} columns replayed {replayed} pairs");
        });
    }
}

#[test]
fn replay_shared_background_can_be_below_one_eighth_of_one_peak() {
    const C: usize = 65536;
    let s = FisherRaoBiasSpec::new([1, 2, C], 1).unwrap();
    let mut x = [0., -0.5].repeat(C);
    x[0] = -4.;
    x[C] = 5.;
    let f = FisherRaoBiasForward::new(s, &x, &[0.]).unwrap();
    close_chart::MASS_VISITS.with(|calls| {
        calls.set(0);
        let g = f.backward(&[0., 0., 1., 0.]).unwrap();
        assert!(g.raw_gain[0] < 0.);
        assert!(g.coordinates[0] > 0. && g.coordinates[C] < 0.);
        assert_eq!(calls.replace(0), 0);
    });
}

#[test]
fn replay_moving_peaks_stay_centered_through_backward() {
    // At this width, the chord cancellation is between 1e-5 and
    // 2e-5 of either root but below 1e-5 of the absolute sum.
    const C: usize = 65536;
    let s = FisherRaoBiasSpec::new([1, 2, C], 1).unwrap();
    let mut logits = vec![0.; C];
    logits[C / 2..].fill(-0.5);
    logits.extend_from_within(..);
    logits[0] = 1.25;
    logits[C + 4096] = 1.25;
    let f = FisherRaoBiasForward::new(s, &logits, &[0.]).unwrap();
    close_chart::MASS_VISITS.with(|calls| {
        calls.set(0);
        let g = f.backward(&[0., 0., 1., 0.]).unwrap();
        assert!(g.raw_gain[0] < 0.);
        assert!(g.coordinates[0] < 0. && g.coordinates[4096] > 0.);
        assert_eq!(g.coordinates[0], g.coordinates[C + 4096]);
        assert_eq!(g.coordinates[4096], g.coordinates[C]);
        assert_eq!(calls.replace(0), 0);
    });
}

#[test]
fn replay_disjoint_mask_retains_gain_without_refining_projections() {
    let s = FisherRaoBiasSpec::new([1, 2, 128], 1).unwrap();
    let mut logits = [0., -1., -10000., -10000.].repeat(32);
    logits.extend([-10000., -10000., 0., -1.].repeat(32));
    let f = FisherRaoBiasForward::new(s, &logits, &[0.]).unwrap();
    close_chart::MASS_VISITS.with(|calls| {
        calls.set(0);
        let g = f.backward(&[0., 0., 1., 0.]).unwrap();
        assert!(g.coordinates.iter().all(|&x| x == 0.));
        assert!(g.raw_gain[0] < 0.);
        assert_eq!(calls.replace(0), 0);
    });
}

#[test]
fn disjoint_mask_must_not_erase_a_shared_root_at_the_cutoff() {
    // Both rows round to disjoint one-hot roots in f64. The exact support
    // includes the boundary, even if the corresponding product vanishes.
    for (gap, expected_replay) in [(2048., true), (2049., false)] {
        let mut visited = 0;
        let replayed =
            close_chart::visit_lifted(&[0., -gap], &[-gap, 0.], &[1., 0.], &[0., 1.], |i, a, b| {
                assert_eq!(i, visited);
                assert_eq!(a.magnitude > 0., expected_replay);
                assert_eq!(b.magnitude > 0., expected_replay);
                visited += 1;
            });
        assert_eq!(visited, 2);
        assert_eq!(replayed, expected_replay);
    }
}

#[test]
fn replay_mask_equality_keeps_the_cutoff_and_any_visible_perturbation() {
    let same = distance::same_retained_chart;
    assert!(same(&[-10000., 1., 0.], &[-20000., 4., 3.]));
    assert!(!same(&[-2048., 0.], &[-2049., 0.]));
    assert!(!same(&[-2049., 0.], &[0., -2049.]));
    let tiny = 2f32.powi(-50);
    assert!(same(&[tiny, -2048.], &[2. * tiny, -2048.]));
    assert!(!same(&[tiny, -2048.], &[0., -2048.]));
    assert!(distance::disjoint(&[tiny, -2048.], &[-2048., tiny]));
    assert!(!distance::disjoint(&[0., -2048.], &[-2048., tiny]));
    assert!(!same(&[-10000., 1., 0.], &[-10000., 1., f32::from_bits(1)]));
    assert!(!same(&[-10000., 1., 0.], &[-10000., 0., 1.]));
}

#[test]
fn replay_wide_pages_keep_the_uncancelled_column_indices() {
    const C: usize = 4099;
    let s = FisherRaoBiasSpec::new([1, 4, C], 1).unwrap();
    let mut rows = vec![0.; 4 * C];
    rows[2 * C + 4095] = 2.;
    rows[2 * C + 4096] = -1.;
    rows[3 * C..3 * C + 2048].fill(-0.5);
    let f = FisherRaoBiasForward::new(s, &rows, &[0.]).unwrap();
    let mut seed = [0.; 16];
    seed[14] = 2f32.powi(-45);
    let reference = f.backward(&seed).unwrap();
    seed[12] = 1.;
    seed[13] = -1.;
    let actual = f.backward(&seed).unwrap();
    assert_ne!(
        reference.coordinates[3 * C + 4095],
        reference.coordinates[3 * C + 4096]
    );
    assert!(reference.coordinates[3 * C + 4096] != 0.);
    assert_eq!(
        &actual.coordinates[3 * C..],
        &reference.coordinates[3 * C..]
    );
}

#[test]
fn replay_moving_peaks_can_still_center_on_the_shared_background() {
    let n = 131072;
    // Same multiplicities as alternating [0, -0.5], grouped to keep
    // the reference path cheap even if a future regression slows it.
    let mut x = vec![0.; n];
    x[n / 2..].fill(-0.5);
    let mut y = x.clone();
    x[0] = 1.25;
    y[4096] = 1.25;
    let (a, b) = (normalized_roots(&x, n), normalized_roots(&y, n));
    let mut representative = [0.; 4];
    let refined = close_chart::visit(&x, &y, &a, &b, |i, p, q| {
        if i == 0 {
            representative[0] = p.value;
            representative[1] = q.value;
        }
        if i == 4096 {
            representative[2] = p.value;
            representative[3] = q.value;
        }
    });
    assert!(representative[0] > 0. && representative[1] < 0.);
    assert_eq!(representative[0], representative[3]);
    assert_eq!(representative[1], representative[2]);
    assert!(!refined);
}

#[test]
fn replay_fixed_masks_do_not_turn_shifts_into_all_pair_gain_work() {
    const T: usize = 8;
    let s = FisherRaoBiasSpec::new([1, T, 33], 1).unwrap();
    let logits: Vec<_> = (0..T)
        .flat_map(|t| {
            std::iter::once(-10000.).chain((0..32).map(move |j| t as f32 * 0.5 - j as f32 * 0.125))
        })
        .collect();
    let f = FisherRaoBiasForward::new(s, &logits, &[0.]).unwrap();
    close_chart::MASS_VISITS.with(|calls| {
        calls.set(0);
        let g = f.backward(&[1.; T * T]).unwrap();
        assert!(g.coordinates.iter().chain(&g.raw_gain).all(|&x| x == 0.));
        assert_eq!(calls.replace(0), 0);
    });
}

#[test]
fn replay_shared_tail_keeps_the_sign_from_the_changed_class() {
    let s = FisherRaoBiasSpec::new([1, 2, 3], 1).unwrap();
    let f = FisherRaoBiasForward::new(s, &[0., -600., -600., 0., -601., -600.], &[0.]).unwrap();
    let grad = f.backward(&[0., 0., 1., 0.]).unwrap();
    assert_eq!(grad.coordinates[5].to_bits(), (-0.0f32).to_bits());
    assert_eq!(grad.coordinates[2].to_bits(), 0);
}

#[test]
fn replay_far_column_subnormal_before_scaling_retains_the_pair_order() {
    // At 80 the two products round to the *same* smallest subnormal
    // before applying the large seeds. At 84 even the unscaled
    // two-mass fixed coefficient can round to zero.
    let scale = 2f32.powi(60);
    for gap in [80., 84., 120., 160.] {
        let run = |t: usize| {
            let spec = FisherRaoBiasSpec::new([1, t, 3], 1).unwrap();
            let x = [
                0.,
                -gap,
                -2048.,
                0.,
                -gap - 2.,
                -2048.,
                0.,
                -gap - 4.,
                -2048.,
                0.,
                0.,
                0.,
            ];
            let f = FisherRaoBiasForward::new(spec, &x[..3 * t], &[0.]).unwrap();
            let mut seed = vec![0.; t * t];
            seed[t] = 1.25 * scale;
            seed[t * 2] = -scale;
            if t == 4 {
                seed[3 * t + 1] = 1.;
            }
            f.backward(&seed).unwrap().coordinates[2].to_bits()
        };
        // 1.25(1-e^-1) < 1-e^-2. The spectator forces retained replay.
        for t in [3, 4] {
            assert_eq!(run(t), (-0f32).to_bits(), "{gap} {t}");
        }
    }
}

#[test]
fn replay_far_column_low_overlap_retains_the_full_mass_product() {
    for gap in [168., 200., 650., 1800.] {
        let spec = FisherRaoBiasSpec::new([1, 2, 3], 1).unwrap();
        let f =
            FisherRaoBiasForward::new(spec, &[0., -gap, -2048., -gap, 0., -2049.], &[0.]).unwrap();
        let g = f.backward(&[0., 0., 1., 0.]).unwrap();
        assert_eq!(g.coordinates[2].to_bits(), (-0f32).to_bits(), "{gap}");
    }
}

#[test]
fn replay_far_column_direct_overlap_loses_neither_sign() {
    let spec = FisherRaoBiasSpec::new([1, 2, 3], 1).unwrap();
    let f =
        FisherRaoBiasForward::new(spec, &[0., -166., -2048., -166., 0., -2049.], &[0.]).unwrap();
    for sign in [1f32, -1.] {
        let g = f.backward(&[0., 0., sign, 0.]).unwrap();
        assert_eq!(g.coordinates[2].to_bits(), (-sign * 0.).to_bits());
        assert_eq!(g.coordinates[5].to_bits(), 0);
    }
}

#[test]
fn replay_far_column_peak_can_mask_only_one_copy() {
    let eps = 2f32.powi(-20);
    let spec = FisherRaoBiasSpec::new([1, 2, 4], 1).unwrap();
    for tail in [-2049., -2048.] {
        let f = FisherRaoBiasForward::new(
            spec,
            &[0., -2. * eps, -1., -2048., 0., eps, -1. - 12. * eps, tail],
            &[0.],
        )
        .unwrap();
        let g = f.backward(&[0., 0., 1., 0.]).unwrap();
        assert_eq!(g.coordinates[3].to_bits(), (-0.0f32).to_bits(), "{tail}");
        assert_eq!(g.coordinates[7].to_bits(), 0);
    }
}

#[test]
fn replay_far_column_does_not_refine_ordinary_columns() {
    for logit in [-1200., -1500., -2048.] {
        let s = FisherRaoBiasSpec::new([1, 2, 4], 1).unwrap();
        let f = FisherRaoBiasForward::new(s, &[0., -2., -1., logit, -2., 0., -1., logit], &[0.])
            .unwrap();
        close_chart::MASS_VISITS.with(|calls| {
            calls.set(0);
            let g = f.backward(&[0., 0., 1., 0.]).unwrap();
            assert_eq!(g.coordinates[3].to_bits(), 0);
            assert_eq!(g.coordinates[7].to_bits(), 0);
            assert_eq!(calls.replace(0), 0, "tail: {logit}");
        });
    }
}

#[test]
fn replay_unused_rows_do_not_disable_the_shared_background() {
    // A non-causal seed is not an edge. Vary positions, batch and
    // head to catch accidental use of the wrong stride.
    let spec = FisherRaoBiasSpec::new([2, 4, 4], 2).unwrap();
    let mut x = Vec::new();
    let mut seed = vec![0.; 64];
    for (batch, (a, b)) in [(1, 2), (0, 3)].into_iter().enumerate() {
        for t in 0..4 {
            x.extend(if t == a {
                [0., -2., -1., -1500.]
            } else if t == b {
                [-2., 0., -1., -1500.]
            } else {
                [0.; 4]
            });
        }
        let offset = (1 + batch) * 16;
        seed[offset + b * 4 + a] = 1.;
        for j in 0..4 {
            seed[offset + j * 4 + j] = 1.;
        }
        seed[offset + 2] = 1.;
    }
    let f = FisherRaoBiasForward::new(spec, &x, &[0., 0.]).unwrap();
    close_chart::MASS_VISITS.with(|calls| {
        calls.set(0);
        let g = f.backward(&seed).unwrap();
        assert_eq!(calls.replace(0), 0);
        assert!(g.raw_gain.iter().all(|v| *v < 0.));
    });
}

#[test]
fn replay_far_column_in_a_shared_background() {
    check_far_column::<12, 16>();
}

fn check_far_column<const T: usize, const C: usize>() {
    let spec = FisherRaoBiasSpec::new([1, T, C], 1).unwrap();
    let mut x = vec![0.; T * C];
    let (rows, rest) = x.as_chunks_mut::<C>();
    assert!(rest.is_empty());
    for (t, row) in rows.iter_mut().enumerate() {
        row[1] = -((t + 1) as f32);
        for (i, u) in row.iter_mut().enumerate().skip(2) {
            *u = -1. - (i % 2) as f32;
        }
        row[C - 1] = -1500.;
    }
    let f = FisherRaoBiasForward::new(spec, &x, &[0.]).unwrap();
    close_chart::MASS_VISITS.with(|calls| {
        calls.set(0);
        let g = f.backward(&vec![1.; T * T]).unwrap();
        let visits = calls.replace(0);
        assert!(g.raw_gain[0] < 0.);
        assert!(g.coordinates.iter().all(|u| u.is_finite()));
        assert!(visits <= 4 * T * C, "{T}x{C}: {visits} mass visits");
    });
}

#[test]
fn replay_one_small_column_does_not_send_the_whole_row_to_bigints() {
    let s = FisherRaoBiasSpec::new([1, 2, 4], 1).unwrap();
    let f =
        FisherRaoBiasForward::new(s, &[1., -1., 0., -1200., -1., 1., 0., -1200.], &[0.]).unwrap();
    close_chart::MASS_VISITS.with(|calls| {
        calls.set(0);
        let g = f.backward(&[0., 0., 1., 0.]).unwrap();
        assert_eq!(g.coordinates[3].to_bits(), 0);
        assert_eq!(g.coordinates[7].to_bits(), 0);
        assert_eq!(calls.replace(0), 0);
    });
}

#[test]
fn replay_rounded_shift_equality_is_not_enough() {
    let x = [1., 1.];
    let y = [0., f32::from_bits(1)];
    assert_eq!(
        f64::from(x[0]) - f64::from(y[0]),
        f64::from(x[1]) - f64::from(y[1])
    );
    assert!(!distance::same_chart(&x, &y));
    assert!(chart_distance(&x, &y).unwrap() > 0.);
    assert!(distance::same_chart(&[2., 4., 1.], &[-1., 1., -2.]));
}

#[test]
fn replay_exact_shared_logit_shifts_do_not_require_retained_pairs() {
    const T: usize = 16;
    let s = FisherRaoBiasSpec::new([1, T, 2], 1).unwrap();
    let logits: Vec<_> = (0..T).flat_map(|i| [i as f32, i as f32 - 2.]).collect();
    let f = FisherRaoBiasForward::new(s, &logits, &[0.]).unwrap();
    close_chart::MASS_VISITS.with(|calls| {
        calls.set(0);
        let g = f.backward(&[1.; T * T]).unwrap();
        assert!(g.coordinates.iter().chain(&g.raw_gain).all(|&x| x == 0.));
        assert_eq!(calls.replace(0), 0);
    });
}

#[test]
fn replay_tiny_gain_before_a_large_seed_beats_the_normal_term() {
    let s = FisherRaoBiasSpec::new([1, 2, 2], 2).unwrap();
    let f = FisherRaoBiasForward::new(s, &[0., 0., 0., 1.], &[-750., -704.]).unwrap();
    let g = f
        .backward(&[0., 0., 2f32.powi(120), 0., 0., 0., -2f32.powi(52), 0.])
        .unwrap();
    assert_eq!(g.coordinates[0].to_bits(), (-0.0f32).to_bits());
    assert_eq!(g.coordinates[1].to_bits(), 0);
}

#[test]
fn replay_tiny_squared_chord_before_a_large_seed_beats_the_normal_term() {
    let s = FisherRaoBiasSpec::new([1, 3, 2], 1).unwrap();
    let f = FisherRaoBiasForward::new(s, &[0., -800., 0., -750., 0., -704.], &[0.]).unwrap();
    let mut seed = [0.; 9];
    seed[3] = 2f32.powi(120);
    seed[6] = -2f32.powi(52);
    let g = f.backward(&seed).unwrap();
    assert_eq!(g.raw_gain[0].to_bits(), (-0.0f32).to_bits());
}

#[test]
fn replay_centered_products_survive_below_the_lifted_range() {
    let s = FisherRaoBiasSpec::new([1, 2, 2], 1).unwrap();
    let f = FisherRaoBiasForward::new(s, &[0., -1200., 0., -1300.], &[0.]).unwrap();
    let g = f.backward(&[0., 0., 1., 0.]).unwrap();
    assert_eq!(g.coordinates[1].to_bits(), (-0.0f32).to_bits());
    assert_eq!(g.coordinates[0].to_bits(), 0);
}

#[test]
fn replay_wide_cancellation_has_linear_full_width_scans() {
    const C: usize = 3 * 4096;
    let s = FisherRaoBiasSpec::new([1, 3, C], 1).unwrap();
    let mut rows = vec![0.; 3 * C];
    rows[2 * C..2 * C + C / 2].fill(1.);
    rows[2 * C + C / 2..].fill(-1.);
    let f = FisherRaoBiasForward::new(s, &rows, &[0.]).unwrap();
    let mut seed = [0.; 9];
    seed[6] = 1.;
    seed[7] = -1.;
    close_chart::MASS_VISITS.with(|calls| {
        calls.set(0);
        retained::TERM_DIVISIONS.with(|calls| calls.set(0));
        let g = f.backward(&seed).unwrap();
        let visits = calls.replace(0);
        assert!(g.coordinates[2 * C..].iter().all(|v| v.to_bits() == 0));
        // Two pairs, at most one coordinate and one gain replay per pair,
        // with one moment pass and at most one projection pass apiece.
        assert!(visits <= 8 * C, "{visits} retained column visits");
        // Three pages with two distinct blocks on the middle page
        // cost at most four exact divisions per incident pair.
        let divisions = retained::TERM_DIVISIONS.with(|calls| calls.replace(0));
        assert!((1..=8).contains(&divisions), "{divisions} exact divisions");
    });
}

#[test]
fn replay_head_cancellation_keeps_nonzero_fixed_point_scale() {
    let s = FisherRaoBiasSpec::new([1, 2, 2], 2).unwrap();
    let f = FisherRaoBiasForward::new(s, &[0., 0., 0., 1.], &[800., 1600.]).unwrap();
    let g = f.backward(&[0., 0., 2., 0., 0., 0., -1., 0.]).unwrap();
    assert_eq!(g.coordinates[0].to_bits(), (-0.0f32).to_bits());
    assert_eq!(g.coordinates[1].to_bits(), 0);
    let inverse = f.backward(&[0., 0., -2., 0., 0., 0., 1., 0.]).unwrap();
    assert_eq!(inverse.coordinates[0].to_bits(), 0);
    assert_eq!(inverse.coordinates[1].to_bits(), (-0.0f32).to_bits());
}

#[test]
fn replay_softplus_tail_does_not_skip_the_entire_pair() {
    let s = FisherRaoBiasSpec::new([1, 2, 2], 1).unwrap();
    let f = FisherRaoBiasForward::new(s, &[0., 0., 0., 1.], &[-800.]).unwrap();
    let g = f.backward(&[0., 0., 1., 0.]).unwrap();
    assert_eq!(g.coordinates[0].to_bits(), (-0.0f32).to_bits());
    assert_eq!(g.coordinates[1].to_bits(), 0);
}

#[test]
fn replay_centered_root_too_small_for_binary64() {
    let s = FisherRaoBiasSpec::new([1, 2, 2], 1).unwrap();
    let f = FisherRaoBiasForward::new(s, &[0., -1500., 0., -2.], &[0.]).unwrap();
    let g = f.backward(&[0., 0., -1., 0.]).unwrap();
    assert_eq!(g.coordinates[1].to_bits(), (-0.0f32).to_bits());
    assert_eq!(g.coordinates[0].to_bits(), 0);
}

#[test]
fn replay_tiny_root_times_overlap_keeps_the_endpoint_sign() {
    let s = FisherRaoBiasSpec::new([1, 2, 4], 3).unwrap();
    let x = [0., -1320., -200., -1800., -1800., 0., -1800., 0.];
    let scale = 2f32.powi(100);
    let f = FisherRaoBiasForward::new(s, &x, &[scale; 3]).unwrap();
    let mut remaining = f64::from(scale) / (2. * f.distances[0].slope);
    let mut seed = [0.; 12];
    for row in seed.as_chunks_mut::<4>().0 {
        row[2] = remaining as f32;
        remaining -= f64::from(row[2]);
    }
    let grad = f.backward(&seed).unwrap();
    assert_eq!(grad.coordinates[2].to_bits(), (-0.0f32).to_bits());
}

#[test]
fn replay_one_distant_category_does_not_refine_every_pair() {
    const T: usize = 12;
    let s = FisherRaoBiasSpec::new([1, T, 16], 1).unwrap();
    let mut x = [0.; T * 16];
    for (i, row) in x.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        for j in 0..7 {
            row[(i + j) % 15] = -1.;
        }
        row[15] = -1000.;
    }
    let f = FisherRaoBiasForward::new(s, &x, &[0.]).unwrap();
    retained::PAIR_REPLAYS.with(|calls| {
        calls.set(0);
        let grad = f.backward(&[1.; T * T]).unwrap();
        let rerun = calls.replace(0);
        assert!(rerun < T, "replayed {rerun} pairs");
        for row in grad.coordinates.as_chunks::<16>().0 {
            assert_eq!(row[15].to_bits(), 0);
        }
    });
}

#[test]
fn replay_disjoint_peaks_detect_underflow_in_the_root_overlap() {
    let s = FisherRaoBiasSpec::new([1, 2, 3], 1).unwrap();
    for gap in [750_f32, 800., 1000.] {
        let x = [0., -gap, -2200., -2200., -gap, 0.];
        let f = FisherRaoBiasForward::new(s, &x, &[0.]).unwrap();
        for g in [2f32.powi(100), -2f32.powi(100), 1.] {
            let grad = f.backward(&[0., 0., g, 0.]).unwrap();
            let minus = (-0.0 * g).to_bits();
            let plus = (0.0 * g).to_bits();
            assert_eq!(grad.coordinates[0].to_bits(), minus);
            assert_eq!(grad.coordinates[5].to_bits(), minus);
            assert_eq!(grad.coordinates[1].to_bits(), plus);
            assert_eq!(grad.coordinates[4].to_bits(), plus);
        }
    }
}

#[test]
fn replay_small_shared_support_still_changes_the_leading_class() {
    let s = FisherRaoBiasSpec::new([1, 2, 3], 1).unwrap();
    let x = [0., -750., -2000., -2000., -750., 0.];
    let f = FisherRaoBiasForward::new(s, &x, &[0.]).unwrap();
    let grad = f.backward(&[0., 0., 2f32.powi(100), 0.]).unwrap();
    assert_eq!(grad.coordinates[0].to_bits(), (-0.0f32).to_bits());
    assert_eq!(grad.coordinates[5].to_bits(), (-0.0f32).to_bits());
}

#[test]
fn replay_unlifted_pair_underflow_keeps_the_aggregate_sign() {
    let s = FisherRaoBiasSpec::new([1, 3, 2], 1).unwrap();
    for gap in [747_f32, 800., 1000.] {
        let x = [0., -gap, 0., 1. - gap, 0., 1. - gap];
        let f = FisherRaoBiasForward::new(s, &x, &[0.]).unwrap();
        for g in [3_f32, -3., f32::from_bits(1), -f32::from_bits(1)] {
            let grad = f.backward(&[0., 0., 0., g, 0., 0., g, 0., 0.]).unwrap();
            let key = [grad.coordinates[0], grad.coordinates[1]];
            assert_eq!(key.map(f32::to_bits), [-0.0 * g, 0.0 * g].map(f32::to_bits));
        }
    }
}

#[test]
fn replay_cancellation_preserves_tiny_coordinate_and_gain_residuals() {
    let s = FisherRaoBiasSpec::new([1, 3, 2], 1).unwrap();
    for gap in [600_f32, 720., 800.] {
        let x = [0., -gap, 0., 1. - gap, 0., 1. - gap];
        let f = FisherRaoBiasForward::new(s, &x, &[0.]).unwrap();
        for sign in [1_f32, -1.] {
            let mut seed = [0.; 9];
            seed[3] = sign * 2f32.powi(126);
            seed[6] = (-1. + 2f32.powi(-20)) * seed[3];
            let g = f.backward(&seed).unwrap();
            let negative = (-0.0f32 * sign).to_bits();
            assert_eq!(g.coordinates[0].to_bits(), negative, "key gap={gap}");
            assert_eq!(g.raw_gain[0].to_bits(), negative, "gain gap={gap}");
        }
    }
}

#[test]
fn replay_cancellation_on_a_distant_class_retains_unit_cotangents() {
    let s = FisherRaoBiasSpec::new([1, 3, 2], 1).unwrap();
    let x = [0., -600., 0., -599., 0., -599.];
    let f = FisherRaoBiasForward::new(s, &x, &[0.]).unwrap();
    let mut seed = [0.; 9];
    seed[3] = 1.;
    seed[6] = -1. + 2f32.powi(-20);
    let g = f.backward(&seed).unwrap();
    assert_eq!(g.coordinates[0].to_bits(), (-0.0f32).to_bits());
    assert_eq!(g.raw_gain[0].to_bits(), (-0.0f32).to_bits());
}

#[test]
fn replay_keeps_negative_underflow_after_two_layers_of_cancellation() {
    let s = FisherRaoBiasSpec::new([1, 6, 2], 1).unwrap();
    let mut x = [0.; 12];
    for row in x[2..].as_chunks_mut::<2>().0 {
        row[1] = f32::MIN_POSITIVE;
    }
    let f = FisherRaoBiasForward::new(s, &x, &[0.]).unwrap();
    let a = 2f32.powi(-36);
    let b = 2f32.powi(-92);
    let mut seed = [0.; 36];
    for (i, v) in [a, b, f32::from_bits(2), -b, -a].into_iter().enumerate() {
        seed[(i + 1) * 6] = v;
    }
    let grad = f.backward(&seed).unwrap();
    assert_eq!(grad.coordinates[0].to_bits(), (-0.0f32).to_bits());
}

#[test]
fn replay_central_cancellation_preserves_a_distant_class() {
    let s = FisherRaoBiasSpec::new([1, 2, 4], 1).unwrap();
    let e = 2f32.powi(-20);
    let x = [0., 0., 0., -600., 0., e, -e, -600.];
    let f = FisherRaoBiasForward::new(s, &x, &[0.]).unwrap();
    let grad = f.backward(&[0., 0., 1., 0.]).unwrap();
    assert_eq!(grad.coordinates[3].to_bits(), (-0.0f32).to_bits());
}

#[test]
fn replay_tail_products_keep_the_seed_before_underflow() {
    let s = FisherRaoBiasSpec::new([1, 2, 2], 1).unwrap();
    let x = [0., -800., 0., -720.];
    let f = FisherRaoBiasForward::new(s, &x, &[-32.]).unwrap();
    // Both rows favour category 0, but the query gives more mass to 1.
    // Increasing the first key logit or the gain makes the score lower.
    assert!(f.distances[0].squared > 0.);
    for sign in [1f32, -1.] {
        let g = f.backward(&[0., 0., sign * 2f32.powi(127), 0.]).unwrap();
        let want = [-0.0f32, 0., 0., -0., -0.].map(|v| (v * sign).to_bits());
        let got: Vec<_> = g
            .coordinates
            .into_iter()
            .chain(g.raw_gain)
            .map(f32::to_bits)
            .collect();
        assert_eq!(got, want);
    }
}

#[test]
fn replay_limits_are_per_allocation_on_wasm32() {
    let fits = |shape| FisherRaoBiasSpec::checked_for_limit(shape, 1, i32::MAX as usize);
    // The full root table requires 720 MB, the per-batch scratch only 48 KB.
    assert_eq!(
        fits([45000, 2, 1000]).unwrap().coordinates_len(),
        90_000_000
    );
    assert_eq!(fits([1, 2, 45_000_000]), Err(FisherRaoError::Overflow));
    assert_eq!(fits([1 << 18, 1, 1024]), Err(FisherRaoError::Overflow));
}

#[test]
fn replay_distance_is_shared_by_heads_but_not_by_pairs() {
    let a = 2f32.powi(-79);
    let x = [0., 0., 0., 0., a, a, -a, -a].repeat(2);
    let gains = [256.; 16];
    let spec = FisherRaoBiasSpec::new([2, 2, 4], gains.len()).unwrap();
    retained::FORWARD_REFINEMENTS.with(|count| {
        count.set(0);
        let tape = FisherRaoBiasForward::new(spec, &x, &gains).unwrap();
        let full = count.replace(0);
        let mut last = vec![1.; 4 * gains.len()];
        fisher_rao_rows(spec.shape(), 1, &x, &gains, &mut last).unwrap();
        let suffix = count.replace(0);
        let rows = tape.scores().as_chunks::<4>().0;
        for (row, tail) in rows.iter().zip(last.as_chunks::<2>().0) {
            assert_eq!(row[2].to_bits(), (-0f32).to_bits());
            assert_eq!(row[2].to_bits(), tail[0].to_bits());
        }
        assert_eq!((full, suffix), (2, 2));
    });
}

#[test]
fn replay_keeps_coordinate_sign_when_the_squared_chord_underflows() {
    let spec = FisherRaoBiasSpec::new([1, 2, 2], 1).unwrap();
    let scale = 2f32.powi(120);
    let tape = FisherRaoBiasForward::new(spec, &[800., 0., 800., 1.], &[scale]).unwrap();
    for sign in [1., -1.] {
        let vjp = tape.backward(&[0., 0., sign * scale, 0.]).unwrap();
        let expected = [-0.0f32, 0., 0., -0.].map(|x| (sign * x).to_bits());
        assert_eq!(
            vjp.coordinates
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            expected
        );
    }
}

#[test]
fn coordinate_replay_crosses_partial_rows_without_mixing_batches() {
    const COLS: usize = 1025;
    let shape = [2, 4, COLS];
    let spec = FisherRaoBiasSpec::new(shape, 1).unwrap();
    let mut logits = vec![0.; spec.coordinates_len()];
    for row in logits.as_chunks_mut::<{ 4 * COLS }>().0 {
        for (i, x) in row[2 * COLS..].iter_mut().enumerate() {
            *x = if (i % COLS).is_multiple_of(2) {
                1.
            } else {
                -1.
            };
        }
    }
    let tape = FisherRaoBiasForward::new(spec, &logits, &[1.]).unwrap();
    let mut seed = [0.; 32];
    for (i, s) in [(8, 1.), (9, -1.), (12, -1.), (13, 1.), (16 + 8, 1.)] {
        seed[i] = s;
    }
    let result = tape.backward(&seed).unwrap();
    let single = FisherRaoBiasSpec::new([1, 4, COLS], 1).unwrap();
    let expected = FisherRaoBiasForward::new(single, &logits[4 * COLS..], &[1.])
        .unwrap()
        .backward(&seed[16..])
        .unwrap();
    assert!(result.coordinates[..4 * COLS]
        .iter()
        .all(|v| v.to_bits() == 0));
    assert!(expected.coordinates.iter().any(|&v| v != 0.));
    assert_eq!(&result.coordinates[4 * COLS..], expected.coordinates);
    assert_eq!(result.raw_gain, expected.raw_gain);
}

#[test]
fn gain_replay_keeps_the_head_offset_after_the_first_window() {
    const HEADS: usize = 4097;
    let spec = FisherRaoBiasSpec::new([2, 2, 2], HEADS).unwrap();
    let tape = FisherRaoBiasForward::new(spec, &[0., 0., 1., 0.].repeat(2), &[0.; HEADS]).unwrap();
    let mut seed = vec![0.; spec.scores_len()];
    seed[2] = 1.;
    seed[4 * (HEADS - 1) + 2] = 1.;
    seed[4 * (2 * HEADS - 1) + 2] = -1.;
    let result = tape.backward(&seed).unwrap();
    assert!(result.raw_gain[0] < 0.);
    assert!(result.raw_gain[1..].iter().all(|g| g.to_bits() == 0));
}

#[test]
fn boundary_score_keeps_the_quartic_term_below_the_first_midpoint() {
    // D(a) = a^2 - a^4/3 + O(a^6) for the balanced split below.
    // At a=2^-79 and gain=softplus(256), 256*a^2 is exactly 2^-150;
    // the positive softplus tail is smaller than the negative quartic term.
    let a = 2f64.powi(-79) as f32;
    let x = [0., 0., 0., 0., a, a, -a, -a];
    let spec = FisherRaoBiasSpec::new([1, 2, 4], 3).unwrap();
    let raw = [
        f32::from_bits(256f32.to_bits() - 1),
        256.,
        f32::from_bits(256f32.to_bits() + 1),
    ];
    let tape = FisherRaoBiasForward::new(spec, &x, &raw).unwrap();
    let mut last = [1.; 6];
    fisher_rao_rows(spec.shape(), 1, &x, &raw, &mut last).unwrap();
    for (h, target) in [-0f32, -0., -f32::from_bits(1)].into_iter().enumerate() {
        assert_eq!(
            tape.scores()[h * 4 + 2].to_bits(),
            target.to_bits(),
            "full head {h}"
        );
        assert_eq!(last[h * 2].to_bits(), target.to_bits(), "suffix head {h}");
    }
}

#[test]
fn boundary_exact_gain_cancellation_is_positive_zero() {
    let spec = FisherRaoBiasSpec::new([2, 2, 2], 1).unwrap();
    let tape = FisherRaoBiasForward::new(spec, &[0., 0., 1., 0.].repeat(2), &[0.]).unwrap();
    let vjp = tape.backward(&[0., 0., 1., 0., 0., 0., -1., 0.]).unwrap();
    assert_eq!(vjp.raw_gain[0].to_bits(), 0);
}

#[test]
fn gain_retains_the_fifth_order_term_across_batch_cancellation() {
    // For [0,0] vs [a,-a], D(a) = a^2 - a^4/3 + O(a^6).
    // sigmoid(-2a) * ((3+7a+4a^2)D(a)-a D(2a))
    // = 3a^2/2 + a^5/2 + O(a^6), just over the f32 midpoint.
    let u = f32::from_bits(1);
    for exponent in [120, 128, 137] {
        let a = 2f64.powi(-exponent) as f32;
        let h = 2f32.powi(2 * exponent - 149);
        let s = FisherRaoBiasSpec::new([4, 2, 2], 1).unwrap();
        let logits = [a, a, 2. * a, a].map(|t| [0., 0., t, -t]);
        let f = FisherRaoBiasForward::new(s, logits.as_flattened(), &[-2. * a]).unwrap();
        // Moving the second and third seeds keeps the leading terms
        // but changes the fifth-order coefficient from +1/2 to -3/2.
        let ha = h * a;
        for (second, third, expected) in [(7. * ha, -ha, -2. * u), (3. * ha, 0., -u)] {
            let seed = [3. * h, second, third, 4. * u].map(|g| [0., 0., g, 0.]);
            let grad = f.backward(seed.as_flattened()).unwrap();
            assert_eq!(grad.raw_gain, [expected], "a = 2^-{exponent}");
        }
    }
}

#[test]
fn the_gain_derivative_resolves_tiny_opposite_offsets_at_a_tie() {
    // At x=0 a gain derivative of 1/2 would land on the f32 zero
    // midpoint. The two logistic derivatives lie on opposite sides.
    let x = 2f32.powi(-60);
    let s = FisherRaoBiasSpec::new([1, 2, 2], 2).unwrap();
    let f = FisherRaoBiasForward::new(s, &[0., 0., 0., x], &[x, -x]).unwrap();
    let h = 2f32.powi(-27);
    let v = f.backward(&[0., 0., h, 0., 0., 0., h, 0.]).unwrap();
    assert_eq!(v.raw_gain, [-f32::from_bits(1), 0.]);
}

#[test]
fn scaled_distance_keeps_the_tail_of_a_wide_nearby_row() {
    // Each of the final small squares is below a rounding unit if
    // folded into a running norm instead of a sum of squares.
    let n = 1 << 18;
    let (a, b) = (2f32.powi(-60), 2f32.powi(-85));
    let zero = vec![0.; n];
    let mut row = [b, -b].repeat(n / 2);
    row[..6].copy_from_slice(&[a, -a, a, -a, a, -a]);
    let expected = (6. * f64::from(a).powi(2) + (n - 6) as f64 * f64::from(b).powi(2)) / (n as f64);
    for _ in 0..2 {
        let value = chart_squared_distance(&row, &zero).unwrap();
        assert!(
            (value / expected - 1.).abs() < 1e-14,
            "ratio: {}",
            value / expected
        );
        row.reverse();
    }
}

#[test]
fn direct_root_chord_tracks_gain_sensitivity() {
    let a = 2f32.powi(-8);
    let rows = [0., 0., 0., 0., a, a, -a, -a];
    let roots = normalized_roots(&rows, 4);
    let metric = measure(&rows, &roots, 4, 0, 4).unwrap();
    // A non-tiny chord stays on the direct branch. Its derivatives
    // still depend on differences of much larger normalized roots.
    assert!(metric.magnitude > 100. * metric.squared);
    let spec = FisherRaoBiasSpec::new([1, 2, 4], 1).unwrap();
    let f = FisherRaoBiasForward::new(spec, &rows, &[0.]).unwrap();
    let v = f.backward(&[0., 0., 1., 0.]).unwrap();
    let angle = f64::from(a).exp().atan() - std::f64::consts::FRAC_PI_4;
    assert_eq!(v.raw_gain, [(-2. * angle * angle) as f32]);
}

#[test]
fn gain_reduction_preserves_the_scale_of_root_subtraction() {
    // For [a,a,-a,-a] vs uniform, d^2 = a^2 - a^4 / 3 + O(a^6).
    // Only the quartic correction distinguishes the sides of the tie.
    let a = 2f32.powi(-18);
    let mut actual = Vec::new();
    for tiles in [1, 16] {
        let x: Vec<_> = [0., a, a / 2.]
            .into_iter()
            .flat_map(|u| [u, u, -u, -u].repeat(tiles))
            .collect();
        let spec = FisherRaoBiasSpec::new([1, 3, 4 * tiles], 1).unwrap();
        let f = FisherRaoBiasForward::new(spec, &x, &[0.]).unwrap();
        for h in [1., 2f32.powi(-98)] {
            let mut seeds = [0.; 9];
            seeds[3] = h;
            seeds[6] = -(4. - 2f32.powi(-13)) * h;
            actual.push(f.backward(&seeds).unwrap().raw_gain[0]);
        }
    }
    let g = -2f32.powi(-52) * (1. - 2f32.powi(-23));
    assert_eq!(actual, [g, 0., g, 0.]);
}

#[test]
fn nested_head_and_pair_cancellation_at_the_first_subnormal() {
    let (u, x, h) = (f32::from_bits(1), 2f32.powi(-55), 2f32.powi(31));
    let spec = FisherRaoBiasSpec::new([1, 3, 2], 5).unwrap();
    let f =
        FisherRaoBiasForward::new(spec, &[0., 0., 0., u, 0., u], &[x, x, -x, 64., 64.]).unwrap();
    let mut seeds = [0.; 45];
    for (row, (a, b)) in seeds.as_chunks_mut::<9>().0.iter_mut().zip(
        [h, 0., -h, 512., 2f32.powi(-32)].into_iter().zip([
            -2. * h,
            h,
            h,
            -512. + 2f32.powi(-6),
            0.,
        ]),
    ) {
        row[3] = a;
        row[6] = b;
    }
    // The tiny odd parts cancel and the overall factor is just above 1.
    let v = f.backward(&seeds).unwrap();
    assert_eq!(&v.coordinates[..2], &[-u, u]);
}

#[test]
fn nested_projection_and_pair_cancellation_at_the_overflow_boundary() {
    let a = 2f32.powi(-70);
    let s = 2f32.powi(-13);
    let c = 2f32.powi(-30);
    let e = 2f32.powi(-52);
    let h = 2f32.powi(111) / 3.;
    let spec = FisherRaoBiasSpec::new([1, 5, 4], 1).unwrap();
    let x = [
        0.,
        0.,
        0.,
        0.,
        0.,
        0.,
        0.,
        0.,
        0.,
        -a,
        a * (-3. - s),
        -a * e,
        0.,
        -a,
        a * (-3. - s),
        -3. * a * c,
        0.,
        -a * c,
        0.,
        -3. * a * c,
    ];
    let f = FisherRaoBiasForward::new(spec, &x, &[2f32.powi(120)]).unwrap();
    let mut seeds = [0.; 25];
    for (q, v) in [(2, h), (3, -h), (4, h)] {
        seeds[q * 5] = v;
        seeds[q * 5 + 1] = -v;
    }
    let v = f.backward(&seeds).unwrap();
    assert_eq!(v.coordinates[1].abs(), f32::MAX);
    assert_eq!(v.coordinates[1], -v.coordinates[5]);
}

fn across_heads(raw: &[f32], weights: &[f32]) -> Vec<f32> {
    let spec = FisherRaoBiasSpec::new([1, 2, 2], raw.len()).unwrap();
    let f = FisherRaoBiasForward::new(spec, &[0., 0., 0., 1.], raw).unwrap();
    let mut seeds = vec![0.; spec.scores_len()];
    for (row, &g) in seeds.as_chunks_mut::<4>().0.iter_mut().zip(weights) {
        row[2] = g;
    }
    f.backward(&seeds).unwrap().coordinates
}

#[test]
fn opposing_softplus_heads_preserve_the_linear_identity() {
    // softplus(x) - softplus(-x) == x, even if an individual addition
    // of the log tail into its positive linear part would round it away.
    let h = 2f32.powi(52);
    for r in [36., 10., 1.] {
        let v = across_heads(&[r, -r, -2. * r, 2. * r], &[h, -h, h / 2., -h / 2.]);
        assert_eq!(v, [0.; 4], "{r}");
    }
}

#[test]
fn a_head_perturbation_below_one_ulp_is_not_an_exact_tie() {
    // d squared-distance / d k at the uniform lower row.
    let d = 2. * (0.5f64.exp().atan() - std::f64::consts::FRAC_PI_4);
    let x = 2f32.powi(-60);
    let h = 2f32.powi(60);
    // h * (softplus(x) - softplus(0)) -> 1/2.
    let v = across_heads(&[x, 0.], &[h, -h]);
    assert_eq!(v[1], (d * 0.5) as f32);
    // h^2 * (softplus(x) + softplus(-x) - 2*softplus(0)) -> 1/4.
    let v = across_heads(&[x, -x, 0.], &[h * h, h * h, -2. * h * h]);
    assert_eq!(v[1], (d * 0.25) as f32);
}

#[test]
fn opposing_batches_can_cancel_coordinates_but_not_gains() {
    // At k=0 the derivative of atan(exp(k/2)) is 1/4. The
    // gain derivative is 1/2, so the first-order factors cancel.
    let spec = FisherRaoBiasSpec::new([2, 2, 2], 2).unwrap();
    let x = [0., 0., 0., 1., 0., 2f32.powi(-60), 0., 1.];
    let f = FisherRaoBiasForward::new(spec, &x, &[0., 0.]).unwrap();
    let h = 2f32.powi(60);
    let mut seed = [0.; 16];
    for (i, v) in [h, -h, -h, h].into_iter().enumerate() {
        seed[i * 4 + 2] = v;
    }
    let v = f.backward(&seed).unwrap();
    let expected = (0.5f64.exp().atan() - std::f64::consts::FRAC_PI_4) as f32;
    assert_eq!(v.raw_gain, [-expected, expected]);
    assert!(v.coordinates.iter().all(|&x| x == 0.));
}

#[test]
fn wide_shared_peaks_stay_fast_under_a_moved_column() {
    let mut a = [0., -0.5].repeat(65536);
    a.push(0.);
    let mut b = a.clone();
    *b.last_mut().unwrap() = -0.5;
    let n = a.len();
    for _ in 0..2 {
        let p = normalized_roots(&a, n);
        let q = normalized_roots(&b, n);
        assert!(!close_chart::visit(&a, &b, &p, &q, |_, _, _| {}));
        a.rotate_right(1);
        b.rotate_right(1);
    }
}

#[test]
fn opposing_pairs_retain_the_derivative_of_a_sub_ulp_key_change() {
    // Independent binary and grouped three-mass angular derivatives.
    // Two equal queries receive opposite cotangents, so the key and
    // gain VJPs must cancel exactly, not the derivatives of the queries.
    for (n, delta, shift, gain, power, first, second, rest) in [
        (2, -55, -12, 26, 29, 0.39324605, -0.39324605, 0.),
        (
            1024,
            -71,
            -16,
            40,
            40,
            0.0026456656,
            -0.9973515,
            0.0009732934,
        ),
    ] {
        let mut a = vec![0.; n];
        a[0] = 1.;
        let mut b = a.clone();
        b[1] = 2f32.powi(delta);
        let mut query = vec![2f32.powi(shift); n];
        query[0] = 1.;
        let inputs = [a, b, query.clone(), query].concat();
        let spec = FisherRaoBiasSpec::new([1, 4, n], 1).unwrap();
        let f = FisherRaoBiasForward::new(spec, &inputs, &[2f32.powi(gain)]).unwrap();
        let h = 2f32.powi(power);
        let mut seed = [0.; 16];
        seed[8] = h;
        seed[9] = -h;
        seed[12] = -h;
        seed[13] = h;
        let g = f.backward(&seed).unwrap();
        assert_eq!(g.raw_gain, [0.]);
        assert!(g.coordinates[..2 * n].iter().all(|v| *v == 0.));
        for (i, &v) in g.coordinates[2 * n..3 * n].iter().enumerate() {
            let expected = match i {
                0 => first,
                1 => second,
                _ => rest,
            };
            assert_eq!(v, expected, "n={n} i={i}");
            assert_eq!(g.coordinates[3 * n + i], -expected);
        }
    }
}

#[test]
fn conditioned_projections_agree_with_fixed_point_on_varied_rows() {
    // Exercise both accuracy and branch selection independently of the
    // gain and squared-angle derivative on the public gradient path.
    let mut random = 12345u32;
    let mut draw = || {
        random = random.wrapping_mul(1664525).wrapping_add(1013904223);
        ((random >> 12) as f32 / 524288.) - 1.
    };
    let mut ordinary = 0;
    for s in 0..60 {
        let n = 3 + s % 9;
        let mut x = vec![0.; n];
        let mut y = x.clone();
        let delta = [-110, -85, -27, -10, 0][s / 12];
        for i in 1..n {
            (x[i], y[i]) = match s % 4 {
                0 => (draw(), draw()),
                1 => (draw() * 2f32.powi(delta), draw() * 2f32.powi(delta)),
                2 => (-20. + draw(), -20. + draw()),
                _ => {
                    if i == 1 {
                        (-360., -48.)
                    } else {
                        let a = draw();
                        (a, a)
                    }
                }
            };
        }
        let a = normalized_roots(&x, n);
        let b = normalized_roots(&y, n);
        let mut actual = vec![[0.; 2]; n];
        if !close_chart::visit(&x, &y, &a, &b, |i, p, q| actual[i] = [p.value, q.value]) {
            ordinary += 1;
        }
        close_chart::precise(&x, &y, |i, p, q| {
            for (v, t) in actual[i].into_iter().zip([p.value, q.value]) {
                assert!(
                    (v - t).abs() <= 1e-8 * t.abs() + 1e-110,
                    "case={s} axis={i}: {v:e} != {t:e}"
                );
            }
        });
    }
    assert!(ordinary >= 48);
}

#[test]
fn mirrored_rows_cancel_after_amplification() {
    let spec = FisherRaoBiasSpec::new([1, 3, 2], 1).unwrap();
    let f = FisherRaoBiasForward::new(spec, &[0., 0., 0., -1., -1., 0.], &[64.]).unwrap();
    let huge = 2f32.powi(54);
    let g = f
        .backward(&[0., 0., 0., huge, 0., 0., huge, 0., 0.])
        .unwrap();
    assert_eq!(&g.coordinates[0..2], &[0., 0.]);
    assert_ne!(g.coordinates[2], 0.);
    assert_eq!(g.coordinates[2], -g.coordinates[3]);
}

#[test]
fn one_dominant_class_does_not_force_high_precision() {
    let row = |r: usize| {
        (0..64)
            .map(|j| {
                if j == 0 {
                    0.
                } else {
                    -18. - 2. * (j % 2) as f32 - ((r >> (j % 10)) & 1usize) as f32
                }
            })
            .collect::<Vec<_>>()
    };
    let mut high = 0;
    for q in 1..8 {
        for k in 0..q {
            let (x, y) = (row(q), row(k));
            let (a, b) = (normalized_roots(&x, 64), normalized_roots(&y, 64));
            let mut rows = 0;
            high += usize::from(close_chart::visit(&x, &y, &a, &b, |_, dx, dy| {
                assert!(dx.value.is_finite() && dy.value.is_finite());
                rows += 1;
            }));
            assert_eq!(rows, 64);
        }
    }
    assert_eq!(high, 0);
}

fn seeded_pair(left: &[f32], right: &[f32], gain: f32) -> Vec<f32> {
    let s = FisherRaoBiasSpec::new([1, 2, left.len()], 1).unwrap();
    FisherRaoBiasForward::new(s, &[left, right].concat(), &[gain])
        .unwrap()
        .backward(&[0., 0., 1., 0.])
        .unwrap()
        .coordinates
}

#[test]
fn one_moved_class_in_a_wide_flat_background_keeps_the_other_classes() {
    // All background classes share the same root. Their combined
    // probability and the one tail form an independent binary oracle.
    let width = 32768;
    let mut left = vec![0.; width];
    left[width - 1] = -80.;
    let mut right = left.clone();
    right[width - 1] = -82.;
    let gain = 2f32.powi(126);
    let background = (width - 1) as f64;
    let a = (-40f64).exp() / background.sqrt();
    let b = (-41f64).exp() / background.sqrt();
    let factor = -4. * f64::from(gain) * (a.atan() - b.atan());
    let g = seeded_pair(&left, &right, gain);
    for (row, want) in g
        .chunks_exact(width)
        .zip([factor * a / (1. + a * a), -factor * b / (1. + b * b)])
    {
        assert_eq!(row[width - 1], want as f32);
        assert!(row[..width - 1]
            .iter()
            .all(|&v| v == (-want / background) as f32));
    }
}

#[test]
fn gains_keep_a_small_term_between_opposing_rows() {
    let x = [-0.5, 0.25];
    let y = [0.75, -0.75];
    let h = 2f32.powi(60);
    let spec = FisherRaoBiasSpec::new([1, 4, 2], 1).unwrap();
    let f = FisherRaoBiasForward::new(spec, &[x, x, x, y].concat(), &[0.]).unwrap();
    let mut seed = [0.; 16];
    seed[13] = 1.;
    let unit = f.backward(&seed).unwrap();
    seed[12] = h;
    seed[14] = -h;
    let g = f.backward(&seed).unwrap();
    assert_ne!(g.raw_gain[0], 0.);
    assert_eq!(g.raw_gain, unit.raw_gain);
    assert_eq!(g.coordinates[6..], unit.coordinates[6..]);
}

#[test]
fn compensating_relative_ties_must_cancel_before_weighting() {
    let (e, s, u) = (2f32.powi(-42), 2f32.powi(-95), f32::from_bits(1));
    let g = seeded_pair(&[u, -s, s], &[0., e, -e], 2f32.powi(84));
    assert_eq!(g[3], 1. / 3.);
    assert_eq!(g[0], -1. / 9.);
}

#[test]
fn balanced_coordinates_keep_their_first_order_correction() {
    let e = 2f32.powi(-60);
    let g = seeded_pair(&[0., 0., 0., -130.], &[e * e, e, -e, -128.], 2f32.powi(120));
    assert_eq!([g[4], g[0]], [-1. / 9., 1. / 3.]);
}

#[test]
fn almost_disjoint_support_still_changes_the_dominant_classes() {
    let gain = 2f32.powi(64);
    let g = seeded_pair(&[-90., -2000., 0.], &[0., 0., -2000.], gain);
    let expected =
        (std::f64::consts::PI * f64::from(gain) * (-45f64).exp() / std::f64::consts::SQRT_2) as f32;
    assert_eq!([g[3], g[4]], [expected, -expected]);
    assert_eq!([g[0], g[2]], [2. * expected, -2. * expected]);
}

#[test]
fn head_cotangents_cancel_before_the_chart_pullback() {
    let x = [-0.5, 0.25];
    let y = [0.75, -0.75];
    let h = 2f32.powi(60);
    let expected = seeded_pair(&x, &y, 64.);
    let s = FisherRaoBiasSpec::new([1, 2, 2], 3).unwrap();
    let f = FisherRaoBiasForward::new(s, &[x, y].concat(), &[64.; 3]).unwrap();
    for heads in [[h, 1., -h], [1., h, -h], [-h, h, 1.]] {
        let mut seed = [0.; 12];
        for (i, h) in heads.into_iter().enumerate() {
            seed[i * 4 + 2] = h;
        }
        assert_eq!(f.backward(&seed).unwrap().coordinates, expected);
    }
}

#[test]
fn rare_class_outliers_do_not_turn_off_both_visible_classes() {
    let eps = 2f32.powi(-54);
    let gain = 2f32.powi(108);
    let x = [0., 0., -2000.];
    let y = [0., eps, -2000.25];
    let expected = 2f64.powi(-110);
    for (left, right, order) in [(y, x, -1.), (x, y, 1.)] {
        let d = chart_squared_distance(&left, &right).unwrap();
        let logits = [left, right].concat();
        let spec = FisherRaoBiasSpec::new([1, 2, 3], 1).unwrap();
        let f = FisherRaoBiasForward::new(spec, &logits, &[gain]).unwrap();
        let g = f.backward(&[0., 0., eps, 0.]).unwrap();
        let mut suffix = [0.; 2];
        fisher_rao_rows(spec.shape(), 1, &logits, &[gain], &mut suffix).unwrap();
        assert!((d / expected - 1.).abs() < 2e-14);
        assert_eq!(f.scores()[2], -0.25);
        assert_eq!(&f.scores()[2..], &suffix);
        for (v, t) in g.coordinates.iter().zip([-0.5, 0.5, 0., 0.5, -0.5, 0.]) {
            assert_eq!(*v, order * t);
        }
    }
}

#[test]
fn distant_but_nonzero_class_keeps_both_endpoint_gradients() {
    // At these masses finite precision leaves only the first order in
    // tail probability, but all four VJPs are representable after scaling.
    let spec = FisherRaoBiasSpec::new([1, 2, 3], 1).unwrap();
    let gain = 2f32.powi(108);
    for gap in [0.25f32, 0.75, 1., 1.25, 4., 80., 2000.] {
        let x = [0., 0., -80.];
        let y = [0., 0., -80. - gap];
        // Collapsing the two identical common classes gives a binary
        // angular distance 2*(atan(a)-atan(b)).
        let a = (-40f64).exp() / std::f64::consts::SQRT_2;
        let b = a * (-0.5 * f64::from(gap)).exp();
        let delta = 2. * (a.atan() - b.atan());
        let force = -2. * f64::from(gain) * delta;
        let dx = force * a / (1. + a * a);
        let dy = -force * b / (1. + b * b);
        for (u, v, du, dv) in [(x, y, dx, dy), (y, x, dy, dx)] {
            let f = FisherRaoBiasForward::new(spec, &[u, v].concat(), &[gain]).unwrap();
            let g = f.backward(&[0., 0., 1., 0.]).unwrap();
            assert_eq!(f.scores()[2], (-f64::from(gain) * delta * delta) as f32);
            for (got, want) in
                g.coordinates
                    .iter()
                    .zip([-0.5 * du, -0.5 * du, du, -0.5 * dv, -0.5 * dv, dv])
            {
                assert_eq!(*got, want as f32, "gap={gap} row={u:?}");
            }
        }
    }
}

#[test]
fn tape_addressing_checks_each_allocation_in_bytes() {
    let fits = |shape, heads| FisherRaoBiasSpec::new(shape, heads);
    assert!(fits([1, 256, 2], 8).is_ok());
    // The tape stores one 24-byte record per strictly causal pair.
    assert!(fits([1, 13377, 2], 1).is_ok());
    if cfg!(target_pointer_width = "32") {
        assert_eq!(fits([1, 13378, 2], 1), Err(FisherRaoError::Overflow));
    }
    // Constructing the spec must never allocate any of these buffers.
    for (shape, heads) in [
        ([1, 16384, 2], 1),
        ([1, 1, 1 << 28], 1),
        ([1, 1, 2], 1 << 27),
        ([1, 4096, 2], 32),
    ] {
        if cfg!(target_pointer_width = "32") {
            assert_eq!(fits(shape, heads), Err(FisherRaoError::Overflow));
        } else {
            assert!(fits(shape, heads).is_ok());
        }
    }
}

#[test]
fn relative_logits_preserve_antisymmetry_around_a_rounding_tie() {
    let x = [-2f32.powi(-89), 2f32.powi(-36)];
    let y = [-f32::from_bits(128), -f32::from_bits(256)];
    let d = |a: &[f32], b: &[f32]| distance::relative_logit_into(a, b, 0, 1, &mut Sum::default());
    let (a, b) = (
        chart_distance(&x, &y).unwrap(),
        chart_distance(&y, &x).unwrap(),
    );
    assert_eq!((d(&x, &y), a), (-d(&y, &x), b));
    assert_eq!(d(&x, &y), 2f64.powi(-36).next_up());
}

#[test]
fn disjoint_support_does_not_exceed_the_diameter() {
    let x = [f32::MAX, -f32::MAX];
    let y = [-f32::MAX, f32::MAX];
    assert!(chart_distance(&x, &y).unwrap() <= std::f64::consts::PI);
    assert!(chart_squared_distance(&x, &y).unwrap() <= std::f64::consts::PI.powi(2));
}

#[test]
fn distance_has_the_right_chart_symmetry_and_scale() {
    // For two logits we have an independent angular parameterization.
    for i in -28..=28 {
        for j in -28..=28 {
            let (a, b) = (i as f32 * 0.25, j as f32 * 0.25);
            let d = chart_distance(&[a, 0.], &[b, 0.]).unwrap();
            let angle = |v: f32| (0.5 * f64::from(v)).exp().atan();
            let expected = 2. * (angle(a) - angle(b)).abs();
            assert!((d - expected).abs() < 5e-15, "{a} {b}: {d} vs {expected}");
        }
    }
    for case in 0..64 {
        let x: Vec<_> = (0..97)
            .map(|i| ((i * 13 + case) % 29) as f32 * 0.125)
            .collect();
        let y: Vec<_> = (0..97)
            .map(|i| ((i * 7 + case * 5) % 27) as f32 * 0.125)
            .collect();
        let shifted: Vec<_> = x.iter().map(|&v| v - 256.).collect();
        let d = chart_distance(&x, &y).unwrap();
        assert_eq!(d, chart_distance(&y, &x).unwrap());
        assert_eq!(d, chart_distance(&shifted, &y).unwrap());
        assert_eq!(0., chart_distance(&x, &shifted).unwrap());
        assert!((d.powi(2) - chart_squared_distance(&x, &y).unwrap()).abs() < 2e-14);
    }
    assert_eq!(chart_distance(&[0.], &[0.]), Err(FisherRaoError::Shape));
    assert_eq!(
        chart_distance(&[0., 1.], &[0., 1., 0.]),
        Err(FisherRaoError::Shape)
    );
    assert_eq!(
        chart_distance(&[0., f32::INFINITY], &[0., f32::INFINITY]),
        Err(FisherRaoError::NonFinite)
    );
}

#[test]
fn unsquared_distance_retains_visible_roots_past_mass_underflow() {
    // At this separation the normalization correction from the tail is
    // far below relative f64 precision. The tail root itself is not.
    let x = [800., 0., -1.];
    let y = [800., 1., -1.];
    let expected = 2. * (-400f64).exp() * 0.5f64.exp_m1();
    let d = chart_distance(&x, &y).unwrap();
    assert!(
        d > 1e-180 && (d / expected - 1.).abs() < 5e-14,
        "{d:e} vs {expected:e}"
    );
    assert_eq!(d, chart_distance(&y, &x).unwrap());
    assert_eq!(chart_squared_distance(&x, &y).unwrap(), 0.);
}

#[test]
fn unsquared_distance_does_not_drop_a_tiny_change_beside_a_far_outlier() {
    let tiny = f32::from_bits(1);
    let x = [0., 0., -2000.];
    let y = [tiny, 0., -1999.];
    // The negligible third class moves the logit range by one. The
    // surviving binary Fisher-Rao distance is |delta|/2 to first order.
    let d = chart_distance(&x, &y).unwrap();
    let expected = f64::from(tiny) * 0.5;
    assert!((d / expected - 1.).abs() < 1e-13, "{d:e} vs {expected:e}");
    assert_eq!(d, chart_distance(&y, &x).unwrap());
}

#[test]
fn unsquared_distance_handles_subnormal_tail_with_large_multiplicity() {
    // All individual tail roots are below f64::from_bits(1) / 2.
    let mut x = [0.; 1025];
    let mut y = [-1.; 1025];
    x[0] = 1492.;
    y[0] = x[0];
    let d = chart_distance(&x, &y).unwrap();
    let expected = (64. * (-373f64).exp() * (-0.5f64).exp_m1().abs()) * (-373f64).exp();
    assert!(expected > 0.);
    assert_eq!(d, expected);
}

#[test]
fn suffix_rows_match_the_full_tape_including_close_pairs_and_masked_columns() {
    let shape = [2, 4, 2];
    let x = [
        0., 0., 0.125, -0.125, 0.2, 0.4, 4., -4., -0.1, 0.1, 1., 1., 0., 0., 0., 1e-10,
    ];
    let gains = [-1., 2., 1e19];
    let full =
        FisherRaoBiasForward::new(FisherRaoBiasSpec::new(shape, 3).unwrap(), &x, &gains).unwrap();
    for q in 1..=4 {
        let mut out = vec![f32::NAN; 2 * 3 * q * 4];
        fisher_rao_rows(shape, q, &x, &gains, &mut out).unwrap();
        for (i, &value) in out.iter().enumerate() {
            let j = (i / (q * 4)) * 16 + (4 - q) * 4 + i % (q * 4);
            assert_eq!(value.to_bits(), full.scores()[j].to_bits());
        }
    }
    assert_eq!(
        fisher_rao_rows(shape, 0, &x, &gains, &mut []),
        Err(FisherRaoError::Shape)
    );
    assert_eq!(
        fisher_rao_rows(shape, 5, &x, &gains, &mut []),
        Err(FisherRaoError::Shape)
    );
    assert_eq!(
        fisher_rao_rows(shape, 1, &x, &gains, &mut [0.; 23]),
        Err(FisherRaoError::Length)
    );
    assert_eq!(
        fisher_rao_rows([usize::MAX, 2, 2], 1, &[], &gains, &mut []),
        Err(FisherRaoError::Overflow)
    );
    assert_eq!(
        fisher_rao_rows(shape, 1, &x, &[f32::NAN], &mut [0.; 8]),
        Err(FisherRaoError::NonFinite)
    );
}

#[test]
fn swapped_nearby_fisher_retains_second_order_pivot_gradients() {
    let e = f32::from_bits(1);
    let gain = 2f32.powi(127);
    let f = FisherRaoBiasForward::new(
        FisherRaoBiasSpec::new([1, 2, 3], 1).unwrap(),
        &[0., e, -e, 0., 0., 0.],
        &[gain],
    )
    .unwrap();
    let gradient = f.backward(&[0., 0., gain, 0.]).unwrap().coordinates;
    let scale = (f64::from(gain).powi(2) * f64::from(e).powi(2)) as f32;
    for (index, expected) in [(0, scale / 3.), (3, -scale / 9.)] {
        assert!(
            (gradient[index] / expected - 1.).abs() < 2e-5,
            "{index}: {} != {expected}",
            gradient[index]
        );
    }
}

#[test]
fn mixed_close_and_far_pairs_match_a_joint_finite_difference() {
    let spec = FisherRaoBiasSpec::new([1, 3, 3], 1).unwrap();
    let x = [0., 0., 0., 0., 0.125, -0.125, 1., -2., 0.5];
    let seed = [0., 0., 0., 0.3, 0., 0., -0.4, 0.7, 0.];
    let f = FisherRaoBiasForward::new(spec, &x, &[0.2]).unwrap();
    let gradient = f.backward(&seed).unwrap().coordinates;
    let loss = |values: &[f32]| {
        FisherRaoBiasForward::new(spec, values, &[0.2])
            .unwrap()
            .scores()
            .iter()
            .zip(seed)
            .map(|(&a, b)| f64::from(a) * f64::from(b))
            .sum::<f64>()
    };
    for (i, analytic) in gradient.into_iter().enumerate() {
        let mut hi = x;
        let mut lo = x;
        hi[i] += 0.002;
        lo[i] -= 0.002;
        let numeric = (loss(&hi) - loss(&lo)) / (f64::from(hi[i]) - f64::from(lo[i]));
        assert!(
            (numeric - f64::from(analytic)).abs() < 3e-4,
            "{i}: {analytic} != {numeric}"
        );
    }
}

#[test]
fn nearby_fisher_retains_second_order_pivot_gradients() {
    let e = f32::from_bits(1);
    let gain = 2f32.powi(127);
    let f = FisherRaoBiasForward::new(
        FisherRaoBiasSpec::new([1, 2, 3], 1).unwrap(),
        &[0., 0., 0., 0., e, -e],
        &[gain],
    )
    .unwrap();
    let gradient = f.backward(&[0., 0., gain, 0.]).unwrap().coordinates;
    let scale = (f64::from(gain).powi(2) * f64::from(e).powi(2)) as f32;
    for (index, expected) in [(0, -scale / 9.), (3, scale / 3.)] {
        assert!(
            (gradient[index] / expected - 1.).abs() < 2e-5,
            "index={index}: {} != {expected}",
            gradient[index]
        );
    }
}

#[test]
fn close_chart_transition_preserves_the_metric_and_both_endpoint_vjps() {
    let spec = FisherRaoBiasSpec::new([1, 2, 3], 1).unwrap();
    for perturbation in [0.001, 0.2499, 0.25, 0.2501, 0.5] {
        let x = [0., -0.3, -0.6, 0., -0.3, -0.6 + perturbation];
        let f = FisherRaoBiasForward::new(spec, &x, &[0.2]).unwrap();
        let chord = (0..3).map(|i| (f.roots[i] - f.roots[i + 3]).powi(2)).sum();
        let direct = -f.gains[0].value * squared_distance_from_root_chord(chord).unwrap().0;
        assert!((f64::from(f.scores()[2]) - direct).abs() < 1e-7);
        let g = f.backward(&[0., 0., 1., 0.]).unwrap();
        for (i, analytic) in g.coordinates.into_iter().enumerate() {
            let mut hi = x;
            let mut lo = x;
            hi[i] += 0.0005;
            lo[i] -= 0.0005;
            let a = FisherRaoBiasForward::new(spec, &hi, &[0.2])
                .unwrap()
                .scores()[2];
            let b = FisherRaoBiasForward::new(spec, &lo, &[0.2])
                .unwrap()
                .scores()[2];
            let numeric = (a - b) / (hi[i] - lo[i]);
            assert!(
                (analytic - numeric).abs() < 2e-4,
                "perturbation={perturbation}, i={i}: {analytic} != {numeric}"
            );
        }
    }
}

#[test]
fn nearby_rows_preserve_rescaled_signals_down_to_subnormal_logits() {
    let spec = FisherRaoBiasSpec::new([1, 2, 2], 1).unwrap();
    let gain = 2f32.powi(120);
    for exponent in [30, 60, 90, 120, 149] {
        let e = 2f64.powi(-exponent) as f32;
        let seed = 2f32.powi(exponent - 120);
        for common in [0., 2f32.powi(100)] {
            let f = FisherRaoBiasForward::new(spec, &[common, common, e, -e], &[gain]).unwrap();
            let expected = (-f64::from(gain) * f64::from(e).powi(2)) as f32;
            assert!(
                (f.scores()[2] - expected).abs() <= 2e-5 * expected.abs(),
                "e=2^-{exponent}, common={common}: {} != {expected}",
                f.scores()[2]
            );
            let g = f.backward(&[0., 0., seed, 0.]).unwrap();
            for (actual, expected) in g.coordinates.into_iter().zip([1., -1., -1., 1.]) {
                assert!(
                    (actual - expected).abs() < 2e-5,
                    "e=2^-{exponent}: {actual} != {expected}"
                );
            }
        }
    }
}

#[test]
fn tiny_logit_changes_are_not_erased_by_a_shared_large_pivot() {
    let e = f32::from_bits(1);
    let f = FisherRaoBiasForward::new(
        FisherRaoBiasSpec::new([1, 2, 2], 1).unwrap(),
        &[1., 0., 1., e],
        &[2f32.powi(120)],
    )
    .unwrap();
    let g = f.backward(&[0., 0., 2f32.powi(29), 0.]).unwrap();
    let p = 1. / (1. + 1f64.exp());
    let expected = (2. * p * (1. - p)) as f32;
    for (actual, sign) in g.coordinates.into_iter().zip([-1., 1., 1., -1.]) {
        assert!(
            (actual - sign * expected).abs() < 2e-5,
            "{actual} != {}",
            sign * expected
        );
    }
}

#[test]
fn dynamic_range_simplex_edge_keeps_both_logit_gradients() {
    let spec = FisherRaoBiasSpec::new([1, 2, 2], 1).unwrap();
    for gap in [180f32, 240., 400.] {
        let gain = 1e30f32;
        let f = FisherRaoBiasForward::new(spec, &[0., -gap, -gap, 0.], &[gain]).unwrap();
        let dx = f.backward(&[0., 0., gain, 0.]).unwrap().coordinates;
        let expected =
            (2. * std::f64::consts::PI * f64::from(gain).powi(2) * (-0.5 * f64::from(gap)).exp())
                as f32;
        for (i, actual) in dx.into_iter().enumerate() {
            let want = if i == 0 || i == 3 {
                -expected
            } else {
                expected
            };
            assert!(
                (actual - want).abs() <= 2e-6 * expected,
                "gap={gap}, {i}: {actual} != {want}"
            );
        }
    }
}

#[test]
fn distance_and_slope_cover_identity_neighbours_and_disjoint_support() {
    assert_eq!(squared_distance_from_root_chord(0.).unwrap(), (0., 4.));
    let (d, slope) = squared_distance_from_root_chord(2.).unwrap();
    assert!((d - std::f64::consts::PI.powi(2)).abs() < 1e-14);
    assert!((slope - 2. * std::f64::consts::PI).abs() < 1e-14);
    for t in [1e-200, 1e-30, 1e-10, 0.0003999, 0.0004001, 0.1, 1., 1.99] {
        let (d, slope) = squared_distance_from_root_chord(t).unwrap();
        assert!(d > 0. && slope.is_finite());
        let want = 16. * (0.5 * t.sqrt()).asin().powi(2);
        assert!((d / want - 1.).abs() < 2e-15);
        if t > 1e-8 {
            let eps = t * 1e-5;
            let numerical = (squared_distance_from_root_chord(t + eps).unwrap().0
                - squared_distance_from_root_chord(t - eps).unwrap().0)
                / (2. * eps);
            assert!((slope / numerical - 1.).abs() < 2e-9);
        }
    }
    for t in [-1., 2.01, f64::NAN, f64::INFINITY] {
        assert_eq!(
            squared_distance_from_root_chord(t),
            Err(FisherRaoError::RootChord)
        );
    }
}

#[test]
fn full_logit_and_gain_pullbacks_match_finite_differences() {
    let s = FisherRaoBiasSpec::new([2, 3, 4], 2).unwrap();
    let x: Vec<_> = (0..s.coordinates_len())
        .map(|i| ((i * 7 % 23) as f32 - 11.) * 0.17)
        .collect();
    let gains = [-0.7, 1.2];
    let seed: Vec<_> = (0..s.scores_len())
        .map(|i| ((i * 5 % 17) as f32 - 8.) * 0.13)
        .collect();
    let f = FisherRaoBiasForward::new(s, &x, &gains).unwrap();
    let g = f.backward(&seed).unwrap();
    let objective = |x: &[f32], raw: &[f32]| {
        FisherRaoBiasForward::new(s, x, raw)
            .unwrap()
            .scores()
            .iter()
            .zip(&seed)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum::<f64>()
    };
    for i in 0..x.len() + gains.len() {
        let mut hi = x.clone();
        let mut lo = x.clone();
        let mut gh = gains;
        let mut gl = gains;
        let eps = 0.002;
        let (want, step) = if i < x.len() {
            hi[i] += eps;
            lo[i] -= eps;
            (g.coordinates[i], f64::from(hi[i]) - f64::from(lo[i]))
        } else {
            let k = i - x.len();
            gh[k] += eps;
            gl[k] -= eps;
            (g.raw_gain[k], f64::from(gh[k]) - f64::from(gl[k]))
        };
        let numerical = (objective(&hi, &gh) - objective(&lo, &gl)) / step;
        assert!(
            (numerical - f64::from(want)).abs() < 3e-4,
            "{i}: {numerical} != {want}"
        );
    }
    for row in g.coordinates.as_chunks::<4>().0 {
        assert!(row.iter().map(|&v| f64::from(v)).sum::<f64>().abs() < 2e-7);
    }
}

#[test]
fn causal_mask_shift_invariance_and_identity_are_not_detaches() {
    let s = FisherRaoBiasSpec::new([1, 3, 3], 2).unwrap();
    let x = [0.25, -0.5, 1., 1., -0.25, 0.5, -0.75, 1.5, 0.25];
    let f = FisherRaoBiasForward::new(s, &x, &[0.1, -0.2]).unwrap();
    let mut shifted = x;
    for (row, offset) in shifted
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip([8., -4., 16.])
    {
        for v in row {
            *v += offset;
        }
    }
    assert_eq!(
        f.scores(),
        FisherRaoBiasForward::new(s, &shifted, &[0.1, -0.2])
            .unwrap()
            .scores()
    );
    let mut seed = vec![0.; s.scores_len()];
    seed[3] = 1.; // q=1,k=0: both endpoints, but never the suffix.
    let g = f.backward(&seed).unwrap();
    assert!(g.coordinates[..3].iter().any(|v| *v != 0.));
    assert!(g.coordinates[3..6].iter().any(|v| *v != 0.));
    assert_eq!(&g.coordinates[6..], &[0.; 3]);
    for h in 0..2 {
        for q in 0..3 {
            for k in q..3 {
                assert_eq!(f.scores()[(h * 3 + q) * 3 + k], 0.);
            }
        }
    }
    let identical = FisherRaoBiasForward::new(s, &[0.25; 9], &[0.1, -0.2]).unwrap();
    let g = identical.backward(&[1.; 18]).unwrap();
    assert!(identical.scores().iter().all(|v| *v == 0.));
    assert!(g.coordinates.iter().chain(&g.raw_gain).all(|v| *v == 0.));
}

#[test]
fn checked_shapes_nonfinite_and_extreme_finite_logits() {
    for shape in [[0, 2, 3], [1, 0, 3], [1, 2, 0]] {
        assert_eq!(FisherRaoBiasSpec::new(shape, 2), Err(FisherRaoError::Shape));
    }
    assert_eq!(
        FisherRaoBiasSpec::new([1, 2, 3], 0),
        Err(FisherRaoError::Shape)
    );
    assert!(FisherRaoBiasSpec::new([usize::MAX, 2, 2], 1).is_err());
    assert!(FisherRaoBiasSpec::new([1, u32::MAX as usize, 1], 1).is_err());
    let s = FisherRaoBiasSpec::new([1, 2, 2], 1).unwrap();
    let f =
        FisherRaoBiasForward::new(s, &[f32::MAX, -f32::MAX, -f32::MAX, f32::MAX], &[0.]).unwrap();
    assert!(f.scores().iter().all(|v| v.is_finite()));
    assert!(f
        .backward(&[1.; 4])
        .unwrap()
        .coordinates
        .iter()
        .all(|v| *v == 0.));
    assert!(FisherRaoBiasForward::new(s, &[0.; 3], &[0.]).is_err());
    assert!(FisherRaoBiasForward::new(s, &[0.; 4], &[]).is_err());
    for bad in [f32::NAN, f32::INFINITY] {
        assert!(FisherRaoBiasForward::new(s, &[0., 0., 0., bad], &[0.]).is_err());
        assert!(FisherRaoBiasForward::new(s, &[0.; 4], &[bad]).is_err());
        assert!(f.backward(&[0., bad, 0., 0.]).is_err());
    }
    assert!(f.backward(&[0.; 3]).is_err());
}

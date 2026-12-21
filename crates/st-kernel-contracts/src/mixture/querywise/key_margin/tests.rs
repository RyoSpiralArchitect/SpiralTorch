// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::mixture::QuerywiseMixtureSpec;

fn read(
    input: &[f32],
    logits: [f32; 2],
    keys: &[f32],
    offset: usize,
    lag: usize,
    fraction: f64,
) -> (QuerywiseMixtureForward, QuerywiseSelection) {
    let n = keys.len();
    let mix = QuerywiseMixtureSpec::new([1, 1, 1, n, 2]).unwrap();
    let tape = QuerywiseMixtureForward::new(mix, input, &logits).unwrap();
    let shape = [1, 1, n, 1];
    let att = AttentionSpec::new(
        &[1, 1, 1, 1],
        &shape,
        &shape,
        0.5,
        AttentionMask::Causal {
            query_offset: offset,
        },
    )
    .unwrap();
    let y = tape
        .clone()
        .into_key_margin(att, &[2.], keys, lag, KeyMargin::new(fraction).unwrap())
        .unwrap();
    (tape, y)
}

#[test]
fn tight_bound_comes_from_a_slot_other_than_the_winners_runner_up() {
    // Expert 0 scores (3,1,0); soft scores (2,5/3,4). The minimum
    // pull toward 0 for a gap of 1 is max(0.4,0.6)=0.6.
    let x = [3., 0., 1., 3., 0., 12.];
    let (tape, y) = read(&x, [2f32.ln(), 0.], &[0.; 3], 2, 0, 0.5);
    assert!(tape.output()[2] > tape.output()[0]);
    assert!((y.weights[1] - 0.4 / 3.).abs() < 1e-6);
    assert!(y.output[0] - y.output[2] >= 1. && y.output[0] - y.output[1] >= 1.);
    for (row, &v) in x.as_chunks::<2>().0.iter().zip(&y.output) {
        assert_eq!(v, row[0] * y.weights[0] + row[1] * y.weights[1]);
    }
    let (_, full) = read(&x, [2f32.ln(), 0.], &[0.; 3], 2, 0, 1.);
    assert_eq!(full.weights, [1., 0.]);
}

#[test]
fn scale_lag_visibility_and_ties_are_part_of_the_decision() {
    let z = [2f32.ln(), 0.];
    let x = [1., 0., 0., 6., 99., 0.];
    let (tape, normal) = read(&x, z, &[0., 2., -50.], 1, 0, 0.5);
    assert_eq!(normal.weights, tape.weights());
    let (_, lagged) = read(&x, z, &[0., 2., -50.], 1, 1, 0.5);
    assert!(lagged.weights[0] > tape.weights()[0]);
    assert!(lagged.output[0] - lagged.output[1] >= 0.5);
    let (_, other) = read(&x, z, &[0., 2., 999.], 1, 1, 0.5);
    assert_eq!(other.weights, lagged.weights);
    for (logits, keys, offset) in [
        ([0., 0.], [0.; 3], 1),
        (z, [0., 1., 99.], 1),
        (z, [0.; 3], 0),
    ] {
        let (soft, guard) = read(&x, logits, &keys, offset, 0, 0.5);
        assert_eq!(soft.output(), guard.output);
        assert_eq!(soft.weights(), guard.weights);
    }
}

#[test]
fn all_heads_offsets_and_lags_preserve_the_actual_f32_gap() {
    let mut state = 13u32;
    let mut draw = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 4194304. - 2.
    };
    let spec = QuerywiseMixtureSpec::new([2, 3, 4, 6, 3]).unwrap();
    let x: Vec<_> = (0..spec.len()).map(|_| draw()).collect();
    let z: Vec<_> = (0..spec.router_len()).map(|_| draw()).collect();
    let tape = QuerywiseMixtureForward::from_projection(spec, &x, &z).unwrap();
    let q: Vec<_> = (0..24 * 3).map(|_| draw()).collect();
    let k: Vec<_> = (0..36 * 3).map(|_| draw()).collect();
    let ks = [2, 3, 6, 3];
    for offset in 0..=2 {
        let att = AttentionSpec::new(
            &[2, 3, 4, 3],
            &ks,
            &ks,
            0.25,
            AttentionMask::Causal {
                query_offset: offset,
            },
        )
        .unwrap();
        for lag in [0, 1, usize::MAX] {
            for retain in [0.125, 0.5, 1.] {
                let read = tape
                    .clone()
                    .into_key_margin(att, &q, &k, lag, KeyMargin::new(retain).unwrap())
                    .unwrap();
                for (i, w) in tape.weights().as_chunks::<3>().0.iter().enumerate() {
                    let e = unique_peak(w).unwrap();
                    let n = i % 4 + offset + 1;
                    if n == 1 {
                        continue;
                    }
                    let mut gaps = Vec::new();
                    for j in 0..n {
                        let head = i / 4;
                        let pos = head * 6 + j.saturating_sub(lag);
                        let base =
                            (0..3).map(|a| q[3 * i + a] * k[3 * pos + a]).sum::<f32>() * 0.25;
                        let t = i * 6 + j;
                        gaps.push((
                            f64::from(base + x[t * 3 + e]),
                            f64::from(base + read.output[t]),
                        ));
                    }
                    gaps.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let target = (gaps[0].0 - gaps[1].0) * retain;
                    assert!(target > 0.);
                    assert!(gaps[1..].iter().all(|v| gaps[0].1 - v.1 >= target));
                    let effective = &read.weights[3 * i..3 * i + 3];
                    assert!(
                        effective[e] >= w[e] && (effective.iter().sum::<f32>() - 1.).abs() < 1e-6
                    );
                }
            }
        }
    }
}

#[test]
fn rejects_bad_fractions_shapes_and_nonfinite_or_overflowing_scores() {
    for v in [0., -1., 1.001, f64::INFINITY, f64::NAN] {
        assert!(KeyMargin::new(v).is_err());
    }
    let spec = QuerywiseMixtureSpec::new([1, 1, 1, 2, 2]).unwrap();
    let tape = QuerywiseMixtureForward::new(spec, &[1., 2., 0., 1.], &[1., 0.]).unwrap();
    let ks = [1, 1, 2, 1];
    let att = AttentionSpec::new(&[1, 1, 1, 1], &ks, &ks, 1., AttentionMask::None).unwrap();
    let test = |q: &[f32], lag| {
        tape.clone()
            .into_key_margin(att, q, &[2., 3.], lag, KeyMargin::new(0.5).unwrap())
            .unwrap_err()
    };
    assert_eq!(test(&[], 0), AttentionError::Length);
    assert_eq!(test(&[1.], 1), AttentionError::KeyLagMask);
    assert_eq!(test(&[f32::NAN], 0), AttentionError::NonFinite);
    assert_eq!(test(&[f32::MAX], 0), AttentionError::NonFinite);
    let wrong = AttentionSpec::new(&ks, &ks, &ks, 1., AttentionMask::None).unwrap();
    assert_eq!(
        tape.into_key_margin(wrong, &[1.; 2], &[1.; 2], 0, KeyMargin::new(1.).unwrap())
            .unwrap_err(),
        AttentionError::BiasShape
    );
}

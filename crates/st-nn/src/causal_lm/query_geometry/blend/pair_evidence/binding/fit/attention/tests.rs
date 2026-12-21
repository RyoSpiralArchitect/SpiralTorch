// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn matched_gain_calibrates_rounded_support_and_allows_abstention() {
    // At map norm 8 the assignment margin grows by tanh(8) per unit gain.
    // Three identical matches and one reversal imply fitted odds of 3:1.
    let cues = [1., -1.].repeat(4);
    let slots = [1., 0., 0.5, 0., -1., 0., -0.5, 0.].repeat(8);
    let scan = Scan {
        queries: Binding {
            width: 1,
            dim: 1,
            cols: 4,
            pairs: &[[0, 1], [2, 3]],
            features: &slots,
        },
        cues: &cues,
        steps: 3,
        cue: 0,
    };
    let answers = [0, 2, 0, 2, 0, 2, 2, 0];
    let items = [[0, 1], [0, 1], [0, 1], [1, 0]];
    let mut z = [0.; 32];
    let head = scan.fit_matched(&z, &answers, &items);
    assert_eq!(head[..2], [8., 0.]);
    assert!((f64::from(head[2]) - 3f64.ln() / 8f64.tanh()).abs() < 2e-7);
    // Identical cue representations have no assignment signal.
    let flat = Scan {
        cues: &[1.; 8],
        ..scan
    };
    assert_eq!(flat.fit_matched(&z, &answers, &items), [0.; 3]);
    // Saturated prior odds: no exp(2000), NaN or arbitrary unit direction.
    for (row, &y) in z.chunks_exact_mut(4).zip(&answers) {
        row[y] = 1000.;
    }
    assert_eq!(flat.fit_matched(&z, &answers, &items), [0.; 3]);
}

#[test]
fn matched_map_follows_assignment_likelihood_not_item_popularity() {
    // Two assignments with different prior odds, two heads, three items.
    // Compare the map with a separate f64 finite difference of log P(correct).
    let cues = [0.3, -0.5, 0.6, 0.1, 0.1, 0.7, -0.2, -0.6];
    let slots: Vec<f32> = (0..84)
        .map(|i| ((i * 13 + 5) % 23 - 11) as f32 / 16.)
        .collect();
    let scan = Scan {
        queries: Binding {
            width: 2,
            dim: 1,
            cols: 6,
            pairs: &[[3, 0], [1, 4], [5, 2]],
            features: &slots,
        },
        cues: &cues,
        steps: 4,
        cue: 1,
    };
    let z = [
        0., 1., 9., -1., 0.5, 1., 1., -2., 2., 0.5, 0., 1., 2., 1., 0., -1., 1., 0., 1., 1., -1.,
        1., 0., 1.,
    ];
    let fit = |z: &[f32]| scan.fit_matched(z, &[3, 4, 2, 0], &[[0, 1], [2, 0]]);
    let params = fit(&z);
    let objective = |j: usize, h: f64| {
        let support = |r: usize, a: usize, b: usize| {
            let mut num = 0.;
            let mut den = 0.;
            let mut baseline = 0.;
            for slot in slots[r * 21..(r + 1) * 21].chunks_exact(7) {
                let p = (h * f64::from(cues[2 * r + j % 2]) * f64::from(slot[j])).exp();
                let u = f64::from(slot[4 + a]) - f64::from(slot[4 + b]);
                num += p * u;
                den += p;
                baseline += u / 3.;
            }
            num / den - baseline
        };
        let ll = |d: f64| -(-d).exp().ln_1p();
        ll(-2. + support(0, 0, 1) - support(1, 0, 1)) + ll(support(2, 2, 0) - support(3, 2, 0))
    };
    let h = 1e-5;
    let grad: Vec<_> = (0..4)
        .map(|j| (objective(j, h) - objective(j, -h)) / (2. * h))
        .collect();
    let length = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
    for (got, want) in params.iter().zip(grad) {
        assert!((f64::from(*got) - 8. * want / length).abs() < 5e-7);
    }
    let mut biased = z;
    for row in biased.chunks_exact_mut(6) {
        row[0] += 512.;
        row[3] -= 256.;
        row[1] = 1000.; // not a target, even though its alias is
    }
    assert_eq!(fit(&biased), params);
}

#[test]
fn compact_maps_match_expanded_two_head_scores_and_gradient() {
    // Two rows, three non-cue slots, two heads, two items.
    let cues = [0.2, -0.5, 0.1, 0.6, -0.4, 0.2, 0.7, -0.1];
    let features: Vec<_> = (0..60)
        .map(|i| ((i * 13 + 5) % 17 - 8) as f32 / 20.)
        .collect();
    let b = Binding {
        width: 4,
        dim: 2,
        cols: 5,
        pairs: &[[3, 0], [1, 4]],
        features: &features,
    };
    let scan = Scan {
        queries: b,
        cues: &cues,
        steps: 4,
        cue: 1,
    };
    let maps: Vec<_> = (0..16).map(|i| (i - 6) as f32 / 8.).collect();
    let z = [0., 1., 9., -1., 0.5, 1., -2., 2., 0.4, 0.1];
    let targets = [3, 4];
    let (weights, support) = scan.attend(2, &maps);
    let mut expected = [0f64; 16];
    for r in 0..2 {
        let row = &z[5 * r..5 * r + 5];
        let mass = |i: usize| f64::from(row[i]).exp();
        let p0 = (mass(3) + mass(0)) / (mass(3) + mass(0) + mass(1) + mass(4));
        let slots = &features[30 * r..30 * r + 30];
        let utility: Vec<_> = slots
            .chunks_exact(10)
            .map(|s| ((1 - r) as f64 - p0) * (f64::from(s[8]) - f64::from(s[9])))
            .collect();
        let mean = utility.iter().sum::<f64>() / 3.;
        let mut numerators = Vec::new();
        for (t, slot) in slots.chunks_exact(10).enumerate() {
            let mut score = 0.;
            for (j, &weight) in maps.iter().enumerate() {
                let src = j % 8 / 2;
                let dst = j / 8 * 4 + src / 2 * 2 + j % 2;
                let x = f64::from(cues[r * 4 + src]) * f64::from(slot[dst]);
                score += x * f64::from(weight);
                expected[j] += (utility[t] - mean) * x;
            }
            numerators.push(score.exp());
        }
        let total = numerators.iter().sum::<f64>();
        for (t, &i) in [0, 2, 3].iter().enumerate() {
            assert_eq!(weights[r * 4 + i], (numerators[t] / total) as f32);
        }
        for item in 0..2 {
            let value = (0..3)
                .map(|t| (numerators[t] / total - 1. / 3.) * f64::from(slots[t * 10 + 8 + item]))
                .sum::<f64>();
            assert!((f64::from(support[r * 2 + item]) - value).abs() < 1e-7);
        }
    }
    let norm = expected.iter().map(|x| x * x).sum::<f64>().sqrt();
    for (got, want) in scan.direction(&z, &targets).iter().zip(expected) {
        assert!((got - 8. * want / norm).abs() < 1e-12);
    }
}

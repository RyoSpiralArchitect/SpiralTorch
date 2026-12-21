// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use std::collections::BTreeSet;

#[test]
fn first_full_gradient_is_wrong_on_one_axis_but_a_separator_exists() {
    for signs in TASKS {
        let mut initial = [0.; 2];
        for ([x, y], s) in OBLIQUE_AXES.into_iter().zip(signs) {
            initial[0] += x * f32::from(s);
            initial[1] += y * f32::from(s);
        }
        let separator = [f32::from(signs[0]), 3. * f32::from(signs[1])];
        let mut wrong = Vec::new();
        for (j, ([x, y], s)) in OBLIQUE_AXES.into_iter().zip(signs).enumerate() {
            let margin = |w: [f32; 2]| f32::from(s) * (x * w[0] + y * w[1]);
            assert!(margin(separator) > 0.);
            if margin(initial) < 0. {
                wrong.push(j);
            }
        }
        assert_eq!(wrong, [if signs[0] == signs[1] { 2 } else { 1 }]);
    }
}

#[test]
fn all_cues_are_seen_before_any_update_and_splits_are_disjoint() {
    assert_eq!(CHUNKS.iter().sum::<usize>(), 144);
    let mut prompts = BTreeSet::new();
    let mut pairs = [BTreeSet::new(), BTreeSet::new()];
    for (index, split) in pairs.iter_mut().enumerate() {
        let data = examples(index == 1);
        assert_eq!(data.len(), 144);
        for group in data.chunks_exact(6) {
            for (k, e) in group.iter().enumerate() {
                let [cue, x, y, r] = e.prompt;
                assert_eq!(cue, 51 + k);
                assert_eq!(e.prompt[1..], group[0].prompt[1..]);
                assert!(prompts.insert(e.prompt));
                let (i, j) = (x.min(y) - 6, x.max(y) - 12);
                split.insert((i.min(j), i.max(j)));
                assert_eq!(e.answers.iter().filter(|&&t| t == i).count(), 2);
                for (t, positive) in [
                    [true, true, false],
                    [true, false, true],
                    [false, true, false],
                    [false, false, true],
                ]
                .into_iter()
                .enumerate()
                {
                    let pick_i = (positive[k / 2] == (k % 2 == 0)) == matches!(r, 45 | 47);
                    assert_eq!(e.answers[t], if pick_i { i } else { j });
                }
            }
        }
        assert_eq!(split.len(), 3);
    }
    assert!(pairs[0].is_disjoint(&pairs[1]));
}

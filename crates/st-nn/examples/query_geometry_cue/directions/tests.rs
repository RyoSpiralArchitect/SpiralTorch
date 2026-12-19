// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use std::collections::BTreeSet;

#[test]
fn all_tasks_share_inputs_and_neither_single_axis_resolves_both_pairs() {
    let (train, test) = fixture::rows();
    for (data, n) in [(examples(&train), 768), (examples(&test), 192)] {
        assert_eq!(data.len(), n);
        let mut prompts = BTreeSet::new();
        for group in data.chunks_exact(4) {
            for e in group {
                assert!(prompts.insert(e.prompt));
                let [cue, a, b, read] = e.prompt;
                let (i, j) = if a < b {
                    (a - 6, b - 12)
                } else {
                    (b - 6, a - 12)
                };
                let (axis, polarity) = match cue {
                    18 => (0, 1),
                    19 => (0, -1),
                    49 => (1, 1),
                    50 => (1, -1),
                    _ => panic!("unknown cue"),
                };
                let sign = match read {
                    45 | 47 => 1,
                    46 | 48 => -1,
                    _ => panic!("unknown read"),
                };
                let expected = [[1, 1], [1, -1], [-1, 1], [-1, -1]].map(|rule| {
                    if rule[axis] * polarity == sign {
                        i
                    } else {
                        j
                    }
                });
                assert_eq!(e.answers, expected);
                assert_eq!(n == 192, (a % 6).abs_diff(b % 6) == 3);
                for t in [a % 6, b % 6] {
                    assert_eq!(e.answers.iter().filter(|&&v| v == t).count(), 2);
                }
            }
            for t in 0..4 {
                for k in [0, 2] {
                    assert_ne!(group[k].answers[t], group[k + 1].answers[t]);
                }
                assert_eq!(group[0].answers[t] == group[2].answers[t], t == 0 || t == 3);
            }
        }
    }
}

#[test]
fn permutation_only_changes_targets_within_the_same_cue_quartet() {
    let train = examples(&fixture::rows().0);
    for seed in SEEDS {
        let schedule = Schedule::new(train.len(), seed);
        for t in 0..4 {
            let aligned = windows(&train, &schedule, t, Supervision::Aligned);
            let permuted = windows(&train, &schedule, t, Supervision::Permuted);
            assert_ne!(aligned, permuted);
            for (a, b) in aligned.iter().zip(&permuted) {
                assert_eq!(a[..4], b[..4]);
            }
            let targets = |rows: &[Row]| {
                let mut v: Vec<_> = rows.iter().map(|e| e[4]).collect();
                v.sort_unstable();
                v
            };
            for (a, b) in aligned.chunks_exact(4).zip(permuted.chunks_exact(4)) {
                assert_eq!(targets(a), targets(b));
            }
        }
    }
}

#[test]
fn a_prefix_has_no_task_input_and_only_the_cue_coordinates_can_change() -> CausalLmResult<()> {
    // Identical symbol in both slots: this group does not occur in either split.
    let ids: Vec<_> = DIRECTION_CUES
        .iter()
        .flat_map(|&c| [c, 6, 12, 45])
        .collect();
    for transfer in [false, true] {
        let (model, _, _) = fixture::direction_decoder(transfer)?;
        let gate = bind(&model, BASES[0], KEEP, &ZERO)?;
        let features = gate.prefix_features(&ids, [4, 4])?;
        let p = gate.prefix_pivot(&ids, [4, 4])?;
        check_features(&features, &p, 4)?;
        assert_eq!([p[1], p[4]], [0.; 2]);
        let energies = gate.prefix_energy(&ids, [4, 4])?;
        assert!(energies.iter().all(|&x| x == energies[0]));
        let short = bind(&model, BASES[0], 0., &ZERO)?.prefix_features(&ids, [4, 4])?;
        assert!(short.chunks_exact(WIDTH).all(|v| v == &short[..WIDTH]));
    }
    Ok(())
}

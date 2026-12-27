// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn named_fields_do_not_drop_duplicate_endpoints() {
    let duplicate = r#"{"row":0,"column":0,"upper":0,"upper":1}"#;
    for cell in [duplicate, "[0,0,1]", r#"{"row":0,"column":0,"upper":null}"#] {
        assert!(serde_json::from_str::<ChoiceCellLimit>(cell).is_err());
        let body = format!(
            r#"{{"left":[1,0],"right":[1,0],"event":[[true,false],[false,true]],"limits":[{cell}]}}"#
        );
        assert!(serde_json::from_str::<ChoiceLimitedEventRequest>(&body).is_err());
    }
    let cap = serde_json::from_str::<ChoiceCellLimit>(r#"{"row":0,"column":0,"upper":0}"#).unwrap();
    assert_eq!(cap.upper, Some(0));
    assert_eq!(cap.lower, None);
}

fn spec() -> ChoiceLimitedEventRequest {
    ChoiceLimitedEventRequest {
        left: vec![2, 1, 1],
        right: vec![2, 2],
        event: vec![vec![true, false], vec![false, true], vec![false, true]],
        limits: vec![ChoiceCellLimit {
            row: 0,
            column: 0,
            lower: Some(1),
            upper: None,
        }],
    }
}

// Reconstruct certificates from the request and response only. Do not
// share the solver's residual graph, direction or objective conversion.
fn verify(s: &ChoiceLimitedEventRequest, b: &ChoiceLimitedEventBounds) {
    let bounds = |i, j| {
        let l = s.limits.iter().find(|l| (l.row, l.column) == (i, j));
        (
            l.and_then(|l| l.lower).unwrap_or(0),
            l.and_then(|l| l.upper).unwrap_or(u32::MAX),
        )
    };
    if let Some(ChoiceLimitObstruction::Cut {
        rows,
        columns,
        required,
        available,
    }) = &b.obstruction
    {
        let mut capacity = 0;
        let mut supply = 0;
        let mut demand: Vec<_> = s.right.iter().copied().map(u64::from).collect();
        for (i, &v) in s.left.iter().enumerate() {
            let mut residual = u64::from(v);
            for (j, d) in demand.iter_mut().enumerate() {
                let (lo, hi) = bounds(i, j);
                *d -= u64::from(lo);
                residual -= u64::from(lo);
                if rows.contains(&i) && !columns.contains(&j) {
                    capacity += u64::from(hi - lo);
                }
            }
            supply += residual;
            if !rows.contains(&i) {
                capacity += residual;
            }
        }
        capacity += columns.iter().map(|&j| demand[j]).sum::<u64>();
        assert_eq!((*required, *available), (supply, capacity));
        assert!(capacity < supply);
    }
    for (maximize, w) in [(false, &b.minimum), (true, &b.maximum)] {
        let Some(w) = w else {
            assert!(!b.feasible);
            continue;
        };
        assert_eq!(w.table.len(), s.left.len());
        assert_eq!(w.left_potential.len(), s.left.len());
        assert_eq!(w.right_potential.len(), s.right.len());
        let mut totals = vec![0u64; s.right.len()];
        let mut hits = 0;
        for (i, row) in w.table.iter().enumerate() {
            assert_eq!(row.len(), s.right.len());
            assert_eq!(
                row.iter().copied().map(u64::from).sum::<u64>(),
                u64::from(s.left[i])
            );
            for (j, &v) in row.iter().enumerate() {
                let (lo, hi) = bounds(i, j);
                let hit = s.event[i][j];
                assert!((lo..=hi).contains(&v));
                let reduced =
                    i32::from(hit != maximize) + w.left_potential[i] - w.right_potential[j];
                assert!(v == hi || reduced >= 0);
                assert!(v == lo || reduced <= 0);
                totals[j] += u64::from(v);
                if hit {
                    hits += u64::from(v);
                }
            }
        }
        assert!(totals
            .into_iter()
            .eq(s.right.iter().copied().map(u64::from)));
        assert_eq!(w.count, hits);
    }
}

#[test]
fn reverse_arcs_and_capped_non_events_match_all_small_tables() {
    // All tables with these margins are determined by the two small rows.
    let mut s = spec();
    for mask in 0..64 {
        for (i, row) in s.event.iter_mut().enumerate() {
            for (j, hit) in row.iter_mut().enumerate() {
                *hit = mask & (1 << (i * 2 + j)) != 0;
            }
        }
        for k in 0..6 {
            for l in 0..6 {
                if k == l {
                    continue;
                }
                s.limits = vec![
                    ChoiceCellLimit {
                        row: k / 2,
                        column: k % 2,
                        lower: Some(1),
                        upper: None,
                    },
                    ChoiceCellLimit {
                        row: l / 2,
                        column: l % 2,
                        lower: None,
                        upper: Some(0),
                    },
                ];
                let b = s.evaluate().unwrap();
                verify(&s, &b);
                let mut expected = Vec::new();
                for a in 0..=1 {
                    for d in 0..=1 {
                        let cells = [2 - a - d, a + d, a, 1 - a, d, 1 - d];
                        if cells[k] > 0 && cells[l] == 0 {
                            let hits = cells
                                .iter()
                                .zip(s.event.iter().flatten())
                                .map(|(&x, &hit)| if hit { x } else { 0 })
                                .sum::<u64>();
                            expected.push(hits);
                        }
                    }
                }
                assert_eq!(b.feasible, !expected.is_empty());
                assert_eq!(b.obstruction.is_some(), expected.is_empty());
                assert_eq!(b.minimum.map(|w| w.count), expected.iter().min().copied());
                assert_eq!(b.maximum.map(|w| w.count), expected.iter().max().copied());
            }
        }
    }
}

#[test]
fn reserving_all_or_too_much_is_not_a_zero_cost_action() {
    let mut s = spec();
    s.limits = vec![
        ChoiceCellLimit {
            row: 0,
            column: 0,
            lower: Some(2),
            upper: None,
        },
        ChoiceCellLimit {
            row: 1,
            column: 1,
            lower: Some(1),
            upper: None,
        },
        ChoiceCellLimit {
            row: 2,
            column: 1,
            lower: Some(1),
            upper: None,
        },
    ];
    let b = s.evaluate().unwrap();
    assert_eq!(b.minimum.unwrap().count, 4);
    assert_eq!(b.maximum.unwrap().count, 4);
    s.limits[1].column = 0;
    assert_eq!(
        s.evaluate().unwrap().obstruction,
        Some(ChoiceLimitObstruction::Lower {
            axis: "right",
            index: 0,
            required: 3,
            available: 2,
        })
    );
}

#[test]
fn forcing_two_rows_to_compete_for_one_column_exposes_a_cut() {
    let mut s = spec();
    s.limits = (0..2)
        .map(|row| ChoiceCellLimit {
            row,
            column: 1,
            lower: None,
            upper: Some(0),
        })
        .collect();
    let b = s.evaluate().unwrap();
    verify(&s, &b);
    assert!(!b.feasible);
    assert!(matches!(
        b.obstruction,
        Some(ChoiceLimitObstruction::Cut {
            required: 4,
            available: 3,
            ..
        })
    ));
}

#[test]
fn large_inventories_are_not_expanded() {
    let s = ChoiceLimitedEventRequest {
        left: vec![u32::MAX; 64],
        right: vec![u32::MAX; 64],
        event: (0..64).map(|i| (0..64).map(|j| i == j).collect()).collect(),
        limits: vec![ChoiceCellLimit {
            row: 0,
            column: 0,
            lower: Some(1),
            upper: None,
        }],
    };
    let b = s.evaluate().unwrap();
    assert_eq!(b.minimum.unwrap().count, 1);
    assert_eq!(b.maximum.unwrap().count, 64 * u64::from(u32::MAX));
}

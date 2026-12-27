// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

fn verify(req: &ChoiceEventRequest, b: &ChoiceEventBounds) {
    assert!(b.minimum.count <= b.maximum.count && b.maximum.count <= b.total);
    for (w, hit) in [(&b.minimum, false), (&b.maximum, true)] {
        assert_eq!(w.table.len(), req.left.len());
        assert!(w.table.iter().all(|row| row.len() == req.right.len()));
        let mut count = 0u64;
        let mut right = vec![0u64; req.right.len()];
        for (i, row) in w.table.iter().enumerate() {
            assert_eq!(
                row.iter().copied().map(u64::from).sum::<u64>(),
                u64::from(req.left[i])
            );
            for (j, &v) in row.iter().enumerate() {
                right[j] += u64::from(v);
                if req.event[i][j] {
                    count += u64::from(v);
                }
                if req.event[i][j] == hit {
                    assert!(w.cover_left.contains(&i) || w.cover_right.contains(&j));
                }
            }
        }
        assert!(right
            .iter()
            .zip(&req.right)
            .all(|(&x, &y)| x == u64::from(y)));
        assert_eq!(count, w.count);
        let bound = w
            .cover_left
            .iter()
            .map(|&i| u64::from(req.left[i]))
            .sum::<u64>()
            + w.cover_right
                .iter()
                .map(|&i| u64::from(req.right[i]))
                .sum::<u64>();
        assert_eq!(bound, if hit { count } else { b.total - count });
    }
}

#[test]
fn matches_exhaustive_pairings_including_ties_empty_ids_and_reassignments() {
    // Independent check: for each 3 x 2 mask, enumerate allocations to the
    // left column. Once these are fixed the right column is forced.
    for bits in 0..64 {
        for left in [vec![1, 2, 1], vec![0, 3, 2], vec![2, 2, 2]] {
            let total: u32 = left.iter().sum();
            for a in 0..=total {
                let req = ChoiceEventRequest {
                    left: left.clone(),
                    right: vec![a, total - a],
                    event: (0..3)
                        .map(|i| (0..2).map(|j| bits & (1 << (i * 2 + j)) != 0).collect())
                        .collect(),
                };
                let mut counts = vec![];
                for x in 0..=left[0] {
                    for y in 0..=left[1] {
                        if x + y > a || a - x - y > left[2] {
                            continue;
                        }
                        let mut hits = 0;
                        for (i, p) in [x, y, a - x - y].into_iter().enumerate() {
                            if req.event[i][0] {
                                hits += p;
                            }
                            if req.event[i][1] {
                                hits += left[i] - p;
                            }
                        }
                        counts.push(u64::from(hits));
                    }
                }
                let b = req.evaluate().unwrap();
                verify(&req, &b);
                assert_eq!(b.minimum.count, *counts.iter().min().unwrap());
                assert_eq!(b.maximum.count, *counts.iter().max().unwrap());
            }
        }
    }
}

#[test]
fn large_counts_use_capacities_not_expanded_tickets() {
    let req = ChoiceEventRequest {
        left: vec![u32::MAX; 64],
        right: vec![u32::MAX; 64],
        event: (0..64)
            .map(|i| (0..64).map(|j| (i + j) % 3 == 0).collect())
            .collect(),
    };
    let b = req.evaluate().unwrap();
    verify(&req, &b);
    assert_eq!(
        (b.minimum.count, b.maximum.count),
        (0, 64 * u64::from(u32::MAX))
    );
}

#[test]
fn rejects_partial_or_different_inventories() {
    let mut x = ChoiceEventRequest {
        left: vec![1, 1],
        right: vec![2, 1],
        event: vec![vec![true; 2]; 2],
    };
    assert_eq!(x.evaluate().unwrap_err(), ChoiceEventError::Total);
    x.left = vec![0; 2];
    x.right = vec![0; 2];
    assert_eq!(x.evaluate().unwrap_err(), ChoiceEventError::Total);
    x.left = vec![1; 65];
    assert_eq!(x.evaluate().unwrap_err(), ChoiceEventError::Size);
    x.left = vec![2];
    assert_eq!(x.evaluate().unwrap_err(), ChoiceEventError::Size);
    x.left = vec![1; 2];
    x.right = vec![1; 2];
    x.event[0].pop();
    assert_eq!(x.evaluate().unwrap_err(), ChoiceEventError::Shape);
    x.event.pop();
    assert_eq!(x.evaluate().unwrap_err(), ChoiceEventError::Shape);
}

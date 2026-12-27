// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use st_tensor::Tensor;

fn cursor(width: usize, paths: usize, starts: &[usize], watch: Option<usize>) -> ChoiceTrace {
    ChoiceTraceSpec {
        width,
        starts: starts.to_vec(),
        paths,
        watch,
    }
    .build()
    .unwrap()
}

fn step(shared: &[usize]) -> ChoiceTraceEdit {
    ChoiceTraceEdit {
        shared: Some(shared.to_vec()),
        ..Default::default()
    }
}

fn query(ids: &[usize], include_hits: bool) -> ChoiceTraceQuery {
    ChoiceTraceQuery {
        ids: ids.to_vec(),
        include_hits,
    }
}

#[test]
fn same_endpoints_preserve_first_hits_and_trainable_mass() {
    let a = vec![1, 0, 2];
    let b = vec![2, 1, 0];
    let start = cursor(3, 4, &[0], Some(1));
    let swaps = |maps| ChoiceTraceEdit {
        maps: Some(maps),
        ..Default::default()
    };
    let mid = start
        .advance(swaps(vec![a.clone(), a.clone(), b.clone(), b.clone()]))
        .unwrap();
    let end = mid
        .advance(swaps(vec![a.clone(), b.clone(), a, b]))
        .unwrap();
    assert_eq!(start.step(), 0);
    assert_eq!(mid.positions(), [vec![1], vec![1], vec![2], vec![2]]);
    assert_eq!(end.positions(), [vec![0], vec![1], vec![2], vec![0]]);
    assert_eq!(
        end.first_hits().unwrap(),
        [vec![Some(1)], vec![Some(1)], vec![None], vec![None]]
    );
    let grouped = end.outcomes(query(&[0], false)).unwrap();
    assert_eq!(grouped.path_to_outcome(), [0, 1, 2, 0]);
    let hits = end.outcomes(query(&[0], true)).unwrap();
    assert_eq!(hits.path_to_outcome(), [1, 2, 3, 0]);
    let law = AutogradTensor::variable(
        Tensor::from_vec(1, 4, vec![0.4375, 0.3125, 0.0625, 0.1875]).unwrap(),
    )
    .unwrap();
    let out = grouped.readout(&law).unwrap();
    let columns = grouped.weighted(&law).unwrap();
    assert_eq!(columns[0].paths, [0, 3]);
    assert_eq!(columns[0].probabilities, [0.625]);
    assert_eq!(columns[0].outcome.positions, [0]);
    assert_eq!(hits.weighted(&law).unwrap().len(), 4);
    assert!(law.grad().is_none());
    assert_eq!(out.value().data(), &[0.625, 0.3125, 0.0625]);
    assert_eq!(
        hits.readout(&law).unwrap().value().data(),
        &[0.1875, 0.4375, 0.3125, 0.0625]
    );
    out.backward_with_grad(&Tensor::from_vec(1, 3, vec![1., 0., 0.]).unwrap())
        .unwrap();
    assert_eq!(law.grad().unwrap().data(), &[0.375, -0.625, -0.625, 0.375]);
    assert_eq!(
        mid.advance(step(&[0, 1, 2])).unwrap().positions(),
        mid.positions()
    );
}

#[test]
fn current_holders_are_resolved_in_each_branch_before_aggregation() {
    let mut t = cursor(5, 6, &[4, 3, 1, 2, 0], None);
    let mut edit = ChoiceTraceEdit {
        holders: Some(vec![0, 1, 2]),
        maps: Some(vec![
            vec![0, 1, 2],
            vec![0, 2, 1],
            vec![1, 0, 2],
            vec![1, 2, 0],
            vec![2, 0, 1],
            vec![2, 1, 0],
        ]),
        ..Default::default()
    };
    t = t.advance(edit).unwrap();
    for (ids, p) in [([2, 0, 4], [2, 0, 1]), ([4, 1, 3], [1, 0, 2])] {
        edit = step(&p);
        edit.holders = Some(ids.to_vec());
        t = t.advance(edit).unwrap();
    }
    let table = t.outcomes(query(&[0, 1], false)).unwrap();
    assert_eq!(table.path_to_outcome(), [4, 2, 5, 0, 3, 1]);
    let weights = AutogradTensor::variable(
        Tensor::from_vec(
            2,
            6,
            vec![0., 0., 0., 0.5, 0.25, 0.25, 0.5, 0.25, 0.25, 0., 0., 0.],
        )
        .unwrap(),
    )
    .unwrap();
    let out = table.readout(&weights).unwrap();
    assert_eq!(
        out.value().data(),
        &[0.5, 0.25, 0., 0.25, 0., 0., 0., 0., 0.25, 0., 0.5, 0.25]
    );
    for pair in table.outcomes() {
        assert!(!pair.positions.contains(&4));
    }
}

#[test]
fn long_stream_uses_only_projected_state_and_validates_unobserved_slots() {
    let mut t = cursor(64, 64, &[63, 0], Some(0));
    let p: Vec<_> = (0..64).map(|i| (i + 1) % 64).collect();
    for _ in 0..130 {
        t = t.advance(step(&p)).unwrap();
    }
    assert_eq!(t.step(), 130);
    assert_eq!(t.first_hits().unwrap()[0], [Some(1), Some(0)]);
    assert_eq!(t.positions()[63], [1, 2]);
    assert_eq!(t.gather_orders().unwrap_err(), ChoiceTraceError::Partial);
    let mut broken = p.clone();
    broken[30] = broken[31];
    assert_eq!(
        t.advance(step(&broken)).unwrap_err(),
        ChoiceTraceError::Permutation(0)
    );
    assert_eq!(t.step(), 130);
    t.step = u32::MAX;
    assert_eq!(t.advance(step(&p)).unwrap_err(), ChoiceTraceError::Overflow);
}

#[test]
fn inverse_direction_and_failures_are_explicit() {
    let cycle = cursor(3, 1, &[0, 1, 2], None)
        .advance(step(&[1, 2, 0]))
        .unwrap();
    assert_eq!(cycle.positions()[0], [1, 2, 0]);
    assert_eq!(cycle.gather_orders().unwrap(), [vec![2, 0, 1]]);
    let t = cursor(3, 1, &[1, 2, 0], None)
        .advance(step(&[1, 2, 0]))
        .unwrap();
    assert_eq!(t.positions()[0], [2, 0, 1]);
    assert_eq!(t.gather_orders().unwrap(), [vec![2, 0, 1]]);
    assert!(t.outcomes(query(&[0], true)).is_err());
    for ids in [vec![], vec![3], vec![0, 0], vec![usize::MAX]] {
        assert!(ChoiceTraceSpec {
            width: 3,
            starts: ids.clone(),
            watch: None,
            paths: 1
        }
        .build()
        .is_err());
        assert!(t.outcomes(query(&ids, false)).is_err());
        assert!(t
            .advance(ChoiceTraceEdit {
                holders: Some(ids),
                ..step(&[0])
            })
            .is_err());
    }
    for (width, paths, watch) in [
        (0, 1, None),
        (65, 1, None),
        (2, 0, None),
        (2, 65, None),
        (3, 1, Some(3)),
    ] {
        assert!(ChoiceTraceSpec {
            width,
            starts: vec![0],
            paths,
            watch
        }
        .build()
        .is_err());
    }
    let t = cursor(3, 2, &[0, 2], None);
    assert!(t.outcomes(query(&[1], false)).is_err());
    for edit in [
        ChoiceTraceEdit::default(),
        ChoiceTraceEdit {
            maps: Some(vec![vec![0, 1, 2]]),
            ..Default::default()
        },
        ChoiceTraceEdit {
            maps: Some(vec![vec![0, 1, 2]; 2]),
            ..step(&[0, 1, 2])
        },
        ChoiceTraceEdit {
            holders: Some(vec![0, 1]),
            ..step(&[1, 0])
        },
        step(&[2, 1]),
        step(&[0, 1, 3]),
    ] {
        assert!(t.advance(edit).is_err());
    }
}

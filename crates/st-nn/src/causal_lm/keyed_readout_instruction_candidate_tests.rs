use super::*;

#[test]
fn ranking_is_target_free_atomic_and_matches_the_two_frozen_teachers() {
    let (pre, h, root, m) = parts_configured(false, true);
    let g = root
        .restore_value_axis(&m, h.artifact_id(), POLICY, 71, &[(8, i16::MAX)])
        .unwrap();
    let response = expert(&pre, &h, &g);
    let reader = Reader::bind(&h, &g, &response, POLICY, &PRE, 1).unwrap();
    let make = |cap| {
        reader
            .tied_instruction_pair_fit(&m, [8, 9], cap, SCHEMA)
            .unwrap()
    };
    let mut fit = make(2048);
    let mut unequal = TIE;
    unequal[9] = 7;
    // The labeled unequal-grade record constrains no coefficient. Its losses are not used
    // as features of any candidate.
    fit.add_pair(&pre, &unequal[1..], &[3, 6], &[9, 6]).unwrap();
    let checkpoint = fit.checkpoint_with_id().unwrap();
    let mut scan = fit.candidate_scan(Obj::Response).unwrap();
    let mut zero = make(0).candidate_scan(Obj::Ordinary).unwrap();
    let mut physical = vec![];
    for (a, b) in [(8, 8), (9, 9), (9, 8), (8, 9)] {
        let mut wire = TIE;
        wire[7] = a;
        wire[10] = b;
        physical.push(wire);
    }
    work_counts::take_cache_rows();
    work_counts::take_suffixes();
    work_counts::take();
    assert!(scan.ranking().best_index.is_none());
    assert!(scan.input_count(&pre, usize::MAX).is_err());
    assert!(scan.consider(&pre, &unequal[1..]).is_err());
    assert!(scan.consider(&pre, &WIRE[1..]).is_err());
    let mut invalid = TIE;
    invalid[11] = usize::MAX;
    assert!(scan.consider(&pre, &invalid[1..]).is_err());
    for (i, w) in physical.iter().enumerate() {
        assert_eq!(scan.consider(&pre, &w[1..]).unwrap(), i);
        assert!(scan.consider(&pre, &w[1..]).is_err());
        zero.consider(&pre, &w[1..]).unwrap();
    }
    assert!(zero.ranking().best_index.is_none());
    let ranked = scan.ranking();
    assert_eq!(ranked.schema, "spiraltorch.instruction_candidate_scan.v2");
    assert_eq!(ranked.training_pairs, 1);
    assert_eq!(ranked.training_checkpoint_id, checkpoint.1);
    assert_eq!(ranked.decision_interval, [-2048, 2048]);
    assert!(ranked.best_index.is_some());
    assert_eq!(work_counts::take_cache_rows(), [0; 2]);
    assert_eq!(work_counts::take_suffixes(), (0, 0));
    assert_eq!(work_counts::take(), [0; 3]);
    let mut costs = make(2048);
    for c in &ranked.candidates {
        let t = costs
            .add_pair(&pre, &physical[c.candidate_index][1..], &[3, 6], &[9, 6])
            .unwrap();
        let endpoints = [t.first.branches.command, t.second.branches.command];
        let mut counts = [0u32; 4];
        for k in -2048..=2048 {
            let on = |i: usize| {
                usize::from(
                    endpoints[i].score.unwrap() + f64::from(k) / 1024. * t.alignments[i]
                        > f64::from(endpoints[i].threshold_ticks.unwrap_or(0)) / 1024.,
                )
            };
            counts[2 * on(0) + on(1)] += 1;
        }
        assert_eq!(c.decision_counts, counts);
        assert_eq!(c.split_ticks, 4097 - counts.iter().max().unwrap());
        assert_eq!(
            c.separated_tick_pairs,
            (4097u64.pow(2) - counts.map(|n| u64::from(n).pow(2)).iter().sum::<u64>()) / 2
        );
    }
    let held = costs.pair_holdout(Obj::Response, 0).unwrap();
    assert_eq!(held.schema, "spiraltorch.instruction_pair_holdout.v2");
    for fold in held.folds {
        assert_eq!(
            fold.pair_id,
            ranked.candidates[fold.collection_index].pair_id
        );
    }
    assert_eq!(fit.checkpoint_with_id().unwrap(), checkpoint);
    let pick = ranked.best_index.unwrap();
    for ends in [[8, 10], [9, 8]] {
        let mut other = reader
            .tied_instruction_pair_fit(&m, ends, 2048, SCHEMA)
            .unwrap()
            .candidate_scan(Obj::Response)
            .unwrap();
        other.consider(&pre, &physical[pick][1..]).unwrap();
        assert_ne!(
            other.ranking().candidates[0].pair_id,
            ranked.candidates[0].pair_id
        );
    }
    fit.add_pair(&pre, &physical[pick][1..], &[3, 6], &[9, 6])
        .unwrap();
    let mut next = fit.candidate_scan(Obj::Response).unwrap();
    assert_eq!(next.ranking().training_pairs, 2);
    assert!(next.consider(&pre, &physical[pick][1..]).is_err());
    assert_eq!(scan.ranking().training_checkpoint_id, checkpoint.1);
}

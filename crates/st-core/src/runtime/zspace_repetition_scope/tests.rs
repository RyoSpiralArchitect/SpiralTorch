use super::super::zspace_repetition_unlikelihood::{
    plan_zspace_repetition_unlikelihood as plan,
    ZSpaceRepetitionUnlikelihoodCandidateSource as Source,
    ZSpaceRepetitionUnlikelihoodConfig as Config, ZSpaceRepetitionUnlikelihoodSequence as Sequence,
};
use super::*;
use RepetitionFilter::{ExemptTarget, TargetMask};
use RepetitionNormalization::{OriginalActive, RetainedActive};

fn example(ids: &[u64]) -> ZSpaceRepetitionScopeRequest {
    ZSpaceRepetitionScopeRequest {
        request: ZSpaceRepetitionUnlikelihoodRequest {
            config: Config {
                strength: 0.4,
                candidate_source: Source::PriorContinuation { ngram_order: 3 },
                context_window: 32,
                max_candidates_per_position: 4,
            },
            sequences: vec![Sequence {
                token_ids: ids.to_vec(),
                token_mask: vec![true; ids.len()],
                label_mask: (0..ids.len()).map(|i| i >= 2).collect(),
                proposal_token_ids: None,
            }],
        },
        filter: ExemptTarget { token_id: 0 },
        normalization: OriginalActive,
    }
}

#[test]
fn keep_jam_negatives_but_not_the_clean_cycle_at_stop() {
    // 0 STOP, 3 TAP, 4 CLICK, 5 JAM, 6 PASS.
    let mut jam = example(&[1, 5, 3, 4, 5, 3, 4, 5, 3, 4, 6, 3, 4, 6, 3, 4, 6, 0]);
    let original = plan(jam.request.clone()).unwrap();
    let scoped = jam.select().unwrap();
    assert_eq!(original.aggregate, scoped.original);
    assert_eq!(scoped.original.active_position_count, 4);
    assert_eq!(scoped.positions, original.positions[..3]);
    assert_eq!(scoped.excluded_position_count, 1);
    assert_eq!(scoped.active_position_count, 3);
    assert_eq!(scoped.denominator, 4);
    assert_eq!(scoped.mean_scale, 0.75);
    for (p, target) in scoped.positions.iter().zip([10, 13, 16]) {
        assert_eq!(p.target_index, target);
        assert_eq!(p.candidates.len(), 1);
        assert_eq!(p.candidates[0].token_id, 5);
    }
    jam.normalization = RetainedActive;
    let redistributed = jam.select().unwrap();
    assert_eq!(redistributed.positions, scoped.positions);
    assert_eq!(redistributed.denominator, 3);
    assert_eq!(redistributed.mean_scale, 1.0);
    assert_eq!(original, plan(jam.request.clone()).unwrap());

    let mut cycle = example(&[1, 6, 3, 4, 6, 3, 4, 6, 3, 4, 6, 3, 4, 6, 0]);
    let original = plan(cycle.request.clone()).unwrap();
    assert_eq!(original.positions.len(), 1);
    assert_eq!(original.positions[0].target_index, 14);
    assert_eq!(original.positions[0].candidates[0].token_id, 3);
    for (mode, denominator) in [(OriginalActive, 1), (RetainedActive, 0)] {
        cycle.normalization = mode;
        let scoped = cycle.select().unwrap();
        assert_eq!(scoped.original, original.aggregate);
        assert!(scoped.positions.is_empty());
        assert_eq!(scoped.denominator, denominator);
        assert_eq!(scoped.mean_scale, 0.0);
    }
}

#[test]
fn target_mask_uses_shifted_indices_and_exempt_tokens_still_supply_history() {
    let mut input = example(&[1, 2, 0, 1, 2, 3]);
    input
        .request
        .sequences
        .push(input.request.sequences[0].clone());
    input.filter = TargetMask {
        penalty_mask: vec![
            vec![false, false, false, false, false, true],
            vec![false, false, false, false, true, false],
        ],
    };
    let result = input.select().unwrap();
    assert_eq!(result.original.active_position_count, 2);
    assert_eq!(result.active_position_count, 1);
    let p = &result.positions[0];
    assert_eq!(
        (p.sequence_index, p.prediction_index, p.target_index),
        (0, 4, 5)
    );
    assert_eq!(p.candidates[0].token_id, 0);
    input.filter = ExemptTarget { token_id: 0 };
    assert_eq!(input.select().unwrap().active_position_count, 2);
}

#[test]
fn named_scope_request_rejects_mixed_and_positional_fields() {
    use serde_json::json;
    let input = example(&[1, 2, 3, 1, 2, 4]);
    let body = serde_json::to_value(&input).unwrap();
    assert_eq!(
        ZSpaceRepetitionScopeRequest::from_value(body.clone()).unwrap(),
        input
    );
    for fields in [
        json!({"kind":"exempt_target","token_id":true}),
        json!({"kind":"exempt_target","token_id":0,"penalty_mask":[]}),
        json!({"kind":"target_mask","penalty_mask":[[0,1]]}),
        json!({"kind":"target_mask"}),
    ] {
        let mut bad = body.clone();
        bad["filter"] = fields;
        assert!(ZSpaceRepetitionScopeRequest::from_value(bad).is_err());
    }
    for path in ["/request", "/request/config", "/request/sequences/0"] {
        let mut bad = body.clone();
        *bad.pointer_mut(path).unwrap() = json!([]);
        assert!(ZSpaceRepetitionScopeRequest::from_value(bad).is_err());
    }
    let mut missing = body.clone();
    let mut tagged = body.clone();
    tagged["normalization"] = json!({"original_active": null});
    assert!(ZSpaceRepetitionScopeRequest::from_value(tagged).is_err());
    missing.as_object_mut().unwrap().remove("normalization");
    assert!(ZSpaceRepetitionScopeRequest::from_value(missing).is_err());
    let mut unknown = body;
    unknown["positions"] = json!([]);
    assert!(ZSpaceRepetitionScopeRequest::from_value(unknown).is_err());
}

#[test]
fn invalid_scopes_and_hidden_bad_proposals_are_rejected() {
    let mut input = example(&[1, 2, 0]);
    for mask in [
        vec![],
        vec![vec![false; 2]],
        vec![vec![false; 4]],
        vec![vec![true, false, false]],
        vec![vec![false, true, false]],
    ] {
        input.filter = TargetMask { penalty_mask: mask };
        assert!(input.select().is_err());
    }
    input.filter = ExemptTarget {
        token_id: ZSPACE_REPETITION_UNLIKELIHOOD_MAX_SAFE_INTEGER + 1,
    };
    assert_eq!(input.select(), Err(RepetitionScopeError::TokenLimit));
    input.filter = ExemptTarget { token_id: 0 };
    for source in [
        Source::ModelTopkHistory { proposal_top_k: 2 },
        Source::ModelTopkPeriodic { proposal_top_k: 2 },
    ] {
        input.request.config.candidate_source = source;
        for row in [
            vec![],
            vec![1, 1],
            vec![1, ZSPACE_REPETITION_UNLIKELIHOOD_MAX_SAFE_INTEGER + 1],
        ] {
            input.request.sequences[0].proposal_token_ids = Some(vec![vec![], vec![], row]);
            assert!(matches!(
                input.select(),
                Err(RepetitionScopeError::Request(_))
            ));
        }
    }
}

#[test]
fn all_mask_subsets_are_stable_projections_not_new_histories() {
    for source in [
        Source::PriorContinuation { ngram_order: 3 },
        Source::ModelTopkHistory { proposal_top_k: 2 },
        Source::ModelTopkPeriodic { proposal_top_k: 2 },
    ] {
        let mut input = example(&[1, 2, 1, 2, 1, 2, 3, 4]);
        input.request.config.candidate_source = source;
        if !matches!(source, Source::PriorContinuation { .. }) {
            input.request.sequences[0].proposal_token_ids = Some(
                (0..8)
                    .map(|i| if i > 1 { vec![1, 2] } else { vec![] })
                    .collect(),
            );
        }
        let (original, stats) = select_repetition_unlikelihood_candidates(&input.request).unwrap();
        assert!(!original.is_empty());
        for bits in 0..64 {
            let mask = (0..8)
                .map(|i| (bits << 2) & (1 << i) != 0)
                .collect::<Vec<_>>();
            let expected = original
                .iter()
                .filter(|p| mask[p.target_index])
                .cloned()
                .collect::<Vec<_>>();
            input.filter = TargetMask {
                penalty_mask: vec![mask],
            };
            for mode in [OriginalActive, RetainedActive] {
                input.normalization = mode;
                let scoped = input.select().unwrap();
                assert_eq!(scoped.original, stats);
                assert_eq!(scoped.positions, expected);
                assert_eq!(
                    scoped.denominator,
                    if mode == OriginalActive {
                        original.len()
                    } else {
                        expected.len()
                    }
                );
                assert!(scoped.mean_scale.is_finite());
            }
        }
    }
}

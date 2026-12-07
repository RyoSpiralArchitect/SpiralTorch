use super::*;
use crate::causal_lm::{
    span_response_route::InstructionObjective as Obj, NativeCausalLmSpanFieldReader as Reader,
};

const SCHEMA: &[u8] = br#"{"tag_index":0,"classes":[[7],[8,10]]}"#;
const TIE: [usize; 12] = [8, 2, 3, 5, 2, 4, 8, 9, 6, 8, 9, 6];
#[path = "keyed_readout_instruction_candidate_tests.rs"]
mod acquisition;
#[path = "keyed_readout_instruction_checkpoint_tests.rs"]
mod checkpoint;
#[path = "keyed_readout_shared_teacher_tests.rs"]
mod shared_teacher;

#[test]
fn tied_tags_without_two_readable_items_preserve_the_parent() {
    let (pre, head, gate, model) = parts_configured(false, true);
    let expert = expert(&pre, &head, &gate);
    for (marker, marked) in [(&PRE[..], true), (&[0][..], false)] {
        let reader = Reader::bind(&head, &gate, &expert, POLICY, marker, 1).unwrap();
        let mut fit = reader
            .tied_instruction_pair_fit(&model, [8, 9], 1024, SCHEMA)
            .unwrap();
        let route = Pair::bind_instruction(
            &head,
            &gate,
            &expert,
            POLICY,
            fit.axis.clone(),
            1024,
            fit.field_tie.clone(),
        )
        .unwrap();
        let mut full = TIE;
        full[0] = 9;
        assert!(route
            .query_generator(&pre, &full, 1)
            .unwrap()
            .command_decision()
            .unwrap()
            .instruction_shift
            .is_some());
        let mut scan = fit.candidate_scan(Obj::Response).unwrap();
        // Alias tags 8 and 10 exist on both sides; remove the left, right, or both items.
        for wire in [
            &[9, 2, 3, 5, 2, 4, 8, 6, 10, 9, 6][..],
            &[9, 2, 3, 5, 2, 4, 8, 9, 6, 10, 6],
            &[9, 2, 3, 5, 2, 4, 8, 6, 10, 6],
        ] {
            let mut parent = reader.query_generator(&pre, wire, 1).unwrap();
            assert!(!parent.command_decision().unwrap().allow_role);
            let mut tied = route.query_generator(&pre, wire, 1).unwrap();
            assert_eq!(tied.policy_id(), parent.policy_id());
            assert_eq!(
                serde_json::to_value(tied.command_decision()).unwrap(),
                serde_json::to_value(parent.command_decision()).unwrap()
            );
            assert_eq!(tied.advance_ids(1).unwrap(), parent.advance_ids(1).unwrap());
            let original = reader.teacher_answer(&pre, wire, &[6]);
            let adjusted = route.teacher_answer(&pre, wire, &[6]);
            let candidate = scan.consider(&pre, &wire[1..]);
            let pair = fit.add_pair(&pre, &wire[1..], &[6], &[6]);
            if marked {
                // Counterfactual source costs require the missing item, even on a closed gate.
                assert!(
                    original.is_err() && adjusted.is_err() && candidate.is_err() && pair.is_err()
                );
            } else {
                assert_eq!(
                    serde_json::to_value(original.unwrap()).unwrap(),
                    serde_json::to_value(adjusted.unwrap()).unwrap()
                );
                assert!(candidate.is_ok());
                assert_eq!(pair.unwrap().alignments, [0.; 2]);
            }
        }
        assert!(scan.ranking().candidates.iter().all(|c| !c.eligible));
    }
}

#[test]
fn tied_grade_fit_uses_untrimmed_declarations_and_freezes_the_complement() {
    let (pre, _, gate, m) = parts_configured(false, true);
    let view = pre.bind_suffix_from_prefix_keys(&WIRE, 4).unwrap();
    let h = residual(&view)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_modulation(CausalLmSuffixSignal::Cue)
        .unwrap()
        .with_observed_suffix_key_value_readout(
            [0, 2],
            CausalLmSuffixKeyValueAssignment::Aligned,
            CausalLmSuffixKeyValueInit::Keep,
        )
        .unwrap()
        .with_suffix_value_spans(4, 6, 2, true)
        .unwrap()
        .with_span_prefix_keys(true)
        .unwrap()
        .with_span_successor("addressed_logit")
        .unwrap();
    let mut train = TIE;
    train[0] = 1;
    let mut successors = h
        .command_successor_fit(&gate, POLICY, Mode::Geometry, 4.)
        .unwrap();
    successors.add_answer(&pre, &train, &[8, 9, 6]).unwrap();
    let h = successors.propose_step().unwrap().artifact.unwrap();
    let e = expert(&pre, &h, &gate);
    let reader = Reader::bind(&h, &gate, &e, POLICY, &PRE, 1).unwrap();
    let make = |bytes: &[u8], budget| reader.tied_instruction_pair_fit(&m, [8, 9], budget, bytes);
    for invalid in [
        br#"{"tag_index":1,"classes":[[7],[8]]}"#.as_slice(),
        br#"{"tag_index":0,"classes":[[7],[7,8]]}"#,
        br#"{"tag_index":0,"classes":[[8],[11]]}"#,
        br#"{"tag_index":0,"classes":[[4],[8]]}"#,
        br#"{"tag_index":0,"classes":[[3],[8]]}"#,
        br#"{"tag_index":0,"classes":[[6],[8]]}"#,
        br#"{"tag_index":0,"classes":[[8]]}"#,
        br#"{"tag_index":0,"classes":[[],[8]]}"#,
    ] {
        assert!(make(invalid, 2048).is_err());
    }
    assert!(make(&vec![b' '; Reader::MAX_GRADE_JSON_BYTES + 1], 2048).is_err());
    let mut alias = TIE;
    alias[9] = 10;
    let mut unequal = TIE;
    unequal[9] = 7;
    let mut unknown = TIE;
    unknown[6] = 0;
    unknown[9] = 0;
    let mut opposite = TIE;
    opposite[3] = 2;
    opposite[4] = 5;
    let mut invalid = TIE;
    invalid[4] = invalid[3];
    let mut anchor = TIE;
    anchor[0] = 1;
    let mut frozen_anchor = TIE;
    frozen_anchor[0] = 7;
    let mut fit = make(SCHEMA, 2048).unwrap();
    assert!(fit.add_pair(&pre, &invalid[1..], &[3, 6], &[9, 6]).is_err());
    let a = fit.add_pair(&pre, &TIE[1..], &[3, 6], &[9, 6]).unwrap();
    assert_eq!(a.alignments, [-1., 1.]);
    let b = fit.add_pair(&pre, &unequal[1..], &[9, 6], &[3, 6]).unwrap();
    assert_eq!(b.alignments, [0.; 2]);
    assert!(fit.add_pair(&pre, &TIE[1..], &[9, 6], &[3, 6]).is_err());
    let trained = fit.propose_step(Obj::Response).unwrap();
    assert!(fit.propose_stable_step(Obj::Response, 2049).is_err());
    assert!(trained.report.training_margin.is_none());
    let unchanged = fit.propose_stable_step(Obj::Response, 0).unwrap();
    assert_eq!(
        unchanged.route.to_json().unwrap(),
        trained.route.to_json().unwrap()
    );
    let stable = fit.propose_stable_step(Obj::Response, 256).unwrap();
    assert_eq!(
        stable.report.after_response_nll.to_bits(),
        trained.report.after_response_nll.to_bits()
    );
    assert_eq!(
        stable.report.after_ordinary_nll.to_bits(),
        trained.report.after_ordinary_nll.to_bits()
    );
    let certificate = stable.report.training_margin.as_ref().unwrap();
    assert_eq!(certificate.nearest_ticks, trained.report.ticks);
    assert_eq!(certificate.certified_radius_ticks, 256);
    assert_ne!(stable.route.artifact_id(), trained.route.artifact_id());
    for mut example in [TIE, unequal] {
        for w in [8, 9] {
            example[0] = w;
            let a = trained
                .route
                .teacher_answer(&pre, &example, &[9, 6])
                .unwrap();
            let b = stable
                .route
                .teacher_answer(&pre, &example, &[9, 6])
                .unwrap();
            assert_eq!(a.branches.command.allow_role, b.branches.command.allow_role);
            assert_eq!(a.branches.role_nll, b.branches.role_nll);
            if example[9] == 7 {
                assert_eq!(
                    serde_json::to_value(a).unwrap(),
                    serde_json::to_value(b).unwrap()
                );
            }
        }
    }
    assert_eq!(
        (trained.report.grade_tie_pairs, trained.report.pairs),
        (Some(1), 2)
    );
    assert_ne!(trained.report.ticks, 0);
    assert!(trained.report.after_response_nll < trained.report.before_response_nll);
    let recipe = trained.route.to_json().unwrap();
    let restore = |s: &str| {
        let pin = format!("sha256:{:x}", Sha256::digest(s.as_bytes()));
        Pair::from_model_json(&m, &h, &gate, &e, s.as_bytes(), &pin)
    };
    let route = restore(&recipe).unwrap();
    assert_eq!(route.artifact_id(), trained.route.artifact_id());
    for bad in [
        recipe.clone() + " ",
        recipe.replace(reader.artifact_id(), "wrong-reader"),
        recipe.replace("[8,10]", "[10,8]"),
        recipe.replace("[8,10]", "[8,9]"),
    ] {
        assert_ne!(bad, recipe);
        assert!(restore(&bad).is_err());
    }
    let mut flips = 0;
    for (wire, apply) in [
        (alias, true),
        (opposite, true),
        (unequal, false),
        (unknown, false),
        (invalid, false),
        (anchor, false),
        (frozen_anchor, false),
    ] {
        let words = if wire == anchor || wire == frozen_anchor {
            vec![wire[0]]
        } else {
            vec![8, 9]
        };
        for w in words {
            let mut s = wire;
            s[0] = w;
            let original = reader.teacher_answer(&pre, &s, &[9, 6]).unwrap();
            let changed = route.teacher_answer(&pre, &s, &[9, 6]).unwrap();
            assert_eq!(original.branches.base_nll, changed.branches.base_nll);
            assert_eq!(original.branches.role_nll, changed.branches.role_nll);
            assert_eq!(original.response_nll, changed.response_nll);
            let mut p = reader.query_generator(&pre, &s, 2).unwrap();
            let mut q = route.query_generator(&pre, &s, 2).unwrap();
            let decision = serde_json::to_value(q.command_decision().unwrap()).unwrap();
            let raw = route.query_without_response(&pre, &s, 2).unwrap();
            assert_eq!(
                serde_json::to_value(raw.command_decision().unwrap()).unwrap(),
                serde_json::to_value(&changed.branches.command).unwrap()
            );
            assert_eq!(changed.branches.command.instruction_shift.is_some(), apply);
            let comp = route.compare_response(&pre, &s, 2, 2 * CAP, true).unwrap();
            assert_eq!(q.policy_id(), comp.deployed_policy_id);
            assert_eq!(raw.policy_id(), comp.raw_policy_id);
            if !apply {
                assert_eq!(
                    decision,
                    serde_json::to_value(p.command_decision().unwrap()).unwrap()
                );
                assert_eq!(p.policy_id(), q.policy_id());
                loop {
                    let a = p.step_with_logits().unwrap();
                    let b = q.step_with_logits().unwrap();
                    assert_eq!(a.is_some(), b.is_some());
                    let (Some((a, x)), Some((b, y))) = (a, b) else {
                        break;
                    };
                    assert_eq!(a.token_id, b.token_id);
                    assert_eq!(x.data().len(), y.data().len());
                    assert!(x
                        .data()
                        .iter()
                        .zip(y.data())
                        .all(|(m, n)| m.to_bits() == n.to_bits()));
                }
            } else {
                flips += usize::from(
                    original.branches.command.allow_role != changed.branches.command.allow_role,
                );
            }
        }
    }
    assert!(flips > 0);
    let mut choice = make(SCHEMA, 2048).unwrap();
    assert_eq!(
        choice
            .add_choice_pair(&pre, &alias[1..], &[3, 6], &[9, 6], [0, 1])
            .unwrap()
            .alignments,
        [-1., 1.]
    );
    assert_eq!(
        choice
            .add_choice_pair(&pre, &unequal[1..], &[3, 6], &[9, 6], [1, 0])
            .unwrap()
            .alignments,
        [0.; 2]
    );
    let selection = choice.propose_step(Obj::Response).unwrap();
    assert_eq!(selection.report.grade_tie_pairs, Some(1));
    assert_eq!(
        selection.report.choice_supervision.unwrap().teacher_paths,
        8
    );
    let mut zero = make(br#"{"classes":[[10,8],[7]],"tag_index":0}"#, 0).unwrap();
    zero.add_pair(&pre, &TIE[1..], &[3, 6], &[9, 6]).unwrap();
    let zero = zero.propose_step(Obj::Response).unwrap();
    assert_eq!(zero.report.ticks, 0);
    assert_eq!(
        reader.query_generator(&pre, &TIE, 2).unwrap().policy_id(),
        zero.route
            .query_generator(&pre, &TIE, 2)
            .unwrap()
            .policy_id()
    );
}

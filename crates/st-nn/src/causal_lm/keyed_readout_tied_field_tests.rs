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

fn fitted_parts() -> (
    NativeCausalLmBoundRolePrefix,
    NativeCausalLmBoundRoleArtifact,
    Gate,
    NativeCausalLm,
) {
    fitted_parts_with_limit(2)
}
fn fitted_parts_with_limit(
    max_tokens: usize,
) -> (
    NativeCausalLmBoundRolePrefix,
    NativeCausalLmBoundRoleArtifact,
    Gate,
    NativeCausalLm,
) {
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
        .with_suffix_value_spans(4, 6, max_tokens, true)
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
    (pre, h, gate, m)
}

#[test]
fn projected_onset_fits_only_the_first_selected_item_and_pins_its_route() {
    let (pre, h, g, m) = fitted_parts();
    let e = expert(&pre, &h, &g);
    let reader = Reader::bind(&h, &g, &e, POLICY, &PRE, 1).unwrap();
    let mut train = reader
        .tied_instruction_pair_fit(&m, [8, 9], 2048, SCHEMA)
        .unwrap();
    train.add_pair(&pre, &TIE[1..], &[3, 6], &[9, 6]).unwrap();
    let route = train.propose_step(Obj::Response).unwrap().route;
    for bad in [&[][..], &[1], &[0, 0], &[0, u16::MAX], &[0; 17]] {
        assert!(route.projected_onset_fit(bad).is_err());
    }
    let mut fit = route.projected_onset_fit(&[0, 1024]).unwrap();
    assert!(fit.propose().is_err());
    let mut copy = TIE;
    copy[0] = 9;
    assert!(fit.add_first(&pre, &copy, usize::MAX).is_err());
    assert!(fit.add_first(&pre, &copy, 9).unwrap());
    assert!(fit.add_first(&pre, &copy, 9).is_err());
    assert!(!fit.add_first(&pre, &TIE, 3).unwrap());
    let u = fit.propose().unwrap();
    assert_eq!((u.prompts, u.eligible, u.extra_ticks), (2, 1, 1024));
    let raw = u.recipe.as_bytes();
    let pin = &u.artifact_id;
    let changed = route
        .projected_onset_teacher(&pre, &copy, &[9, 6], raw, pin)
        .unwrap();
    let old = route.teacher_answer(&pre, &copy, &[9, 6]).unwrap();
    assert_eq!(changed.branches.base_nll, old.branches.base_nll);
    assert_eq!(changed.response_nll, old.response_nll);
    let (a, b) = (
        changed.branches.role_nll.unwrap(),
        old.branches.role_nll.unwrap(),
    );
    assert!(a[0] < b[0]);
    assert_eq!(a[1].to_bits(), b[1].to_bits());
    let mut q = route
        .projected_onset_generator(&pre, &copy, 3, raw, pin)
        .unwrap();
    let mut plain = route.query_generator(&pre, &copy, 3).unwrap();
    assert_ne!(q.policy_id(), plain.policy_id());
    let bits = |z: &st_tensor::Tensor| z.data().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for i in 0..2 {
        let (x, s) = q.step_with_logits().unwrap().unwrap();
        let (y, t) = plain.step_with_logits().unwrap().unwrap();
        assert_eq!(x.token_id, y.token_id);
        assert_eq!(bits(&s) == bits(&t), i != 0);
    }
    let mut veto = TIE;
    veto[9] = 7;
    let mut p = route.query_generator(&pre, &veto, 1).unwrap();
    let mut q = route
        .projected_onset_generator(&pre, &veto, 1, raw, pin)
        .unwrap();
    assert_eq!(p.policy_id(), q.policy_id());
    assert_eq!(
        bits(&p.step_with_logits().unwrap().unwrap().1),
        bits(&q.step_with_logits().unwrap().unwrap().1)
    );
    let other = train.propose_stable_step(Obj::Response, 256).unwrap().route;
    assert!(other
        .projected_onset_generator(&pre, &veto, 1, raw, pin)
        .is_err());
    assert!(route
        .projected_onset_generator(&pre, &veto, 1, raw, "bad")
        .is_err());
    let padded = format!("{} ", u.recipe);
    let forged = format!("sha256:{:x}", Sha256::digest(padded.as_bytes()));
    assert!(route
        .projected_onset_generator(&pre, &veto, 1, padded.as_bytes(), &forged)
        .is_err());
}

#[test]
fn projected_budget_counts_all_prior_answer_positions() {
    // Scale only the vocabulary in the synthetic artifact. No decoder or
    // external weights are needed for the preflight used by projected fits.
    let (_, head, _, _) = fitted_parts();
    let raw = head.to_json().unwrap();
    let payload: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let vocab = payload["runtime"]["vocabulary"].as_u64().unwrap();
    let raw = raw.replacen(
        &format!(r#""vocabulary":{vocab}"#),
        r#""vocabulary":50257"#,
        1,
    );
    let pin = format!("sha256:{:x}", Sha256::digest(raw.as_bytes()));
    let scaled = NativeCausalLmBoundRoleArtifact::from_json(raw.as_bytes(), &pin).unwrap();
    let cap = crate::causal_lm::NativeCausalLmSpanCommandFit::DEFAULT_VOCAB_SCORES;
    assert!(scaled.admit_command_work(28, 1, 28, cap).is_ok());
    assert!(scaled.admit_command_work(27, 2, 56, cap).is_ok());
    assert!(scaled.admit_command_work(28, 2, 56, cap).is_err());
}

#[test]
fn projected_stop_scores_only_the_physical_end_and_rejects_mismatched_recipes() {
    let (pre, h, g, m) = fitted_parts();
    let reader = Reader::bind(&h, &g, &expert(&pre, &h, &g), POLICY, &PRE, 1).unwrap();
    let mut train = reader
        .tied_instruction_pair_fit(&m, [8, 9], 2048, SCHEMA)
        .unwrap();
    train.add_pair(&pre, &TIE[1..], &[3, 6], &[9, 6]).unwrap();
    let route = train.propose_step(Obj::Response).unwrap().route;
    let mut copy = TIE;
    copy[0] = 9;
    let mut on = route.projected_onset_fit(&[0, 1024]).unwrap();
    on.add_first(&pre, &copy, 9).unwrap();
    let on = on.propose().unwrap();
    let make = |grid: &[u16]| route.projected_stop_fit(on.recipe.as_bytes(), &on.artifact_id, grid);
    for bad in [&[][..], &[1], &[0, 0], &[0; 17]] {
        assert!(make(bad).is_err());
    }
    let mut fit = make(&[0, 1024, 4096]).unwrap();
    assert!(fit.propose().is_err());
    assert!(fit.add_answer(&pre, &copy, &[6, 9]).is_err());
    assert!(fit.add_answer(&pre, &copy, &[usize::MAX]).is_err());
    assert_eq!(fit.add_answer(&pre, &copy, &[9, 6]).unwrap(), 1);
    assert!(fit.add_answer(&pre, &copy, &[9, 6]).is_err());
    assert_eq!(fit.add_answer(&pre, &TIE, &[3, 6]).unwrap(), 0);
    let st = fit.propose().unwrap();
    assert_eq!(
        (st.stop_ticks, st.endpoint_positions, st.decisions),
        (4096, 1, 4)
    );
    let see = |s: &[usize], t: &[usize]| {
        route
            .projected_stop_teacher(&pre, s, t, st.recipe.as_bytes(), &st.artifact_id)
            .unwrap()
    };
    let right = see(&copy, &[9, 6]);
    assert!(right.eligible);
    assert_eq!(right.end_mass, [0., 1.]);
    assert_eq!(right.nll[0], right.parent_nll[0]);
    assert!(right.nll[1] < right.parent_nll[1]);
    let wrong = see(&copy, &[1, 6]);
    assert_eq!(wrong.end_mass, [0.; 2]);
    assert_eq!(wrong.nll, wrong.parent_nll);
    let veto = see(&TIE, &[3, 6]);
    assert!(!veto.eligible);
    assert_eq!(veto.nll, veto.parent_nll);
    let other = train.propose_stable_step(Obj::Response, 256).unwrap().route;
    assert!(other
        .projected_stop_generator(&pre, &copy, 2, st.recipe.as_bytes(), &st.artifact_id)
        .is_err());
    assert!(route
        .projected_stop_generator(&pre, &copy, 2, st.recipe.as_bytes(), "bad")
        .is_err());
    let forged = st
        .recipe
        .replace(&on.artifact_id, &format!("sha256:{}", "0".repeat(64)));
    let pin = format!("sha256:{:x}", Sha256::digest(forged.as_bytes()));
    assert!(route
        .projected_stop_generator(&pre, &copy, 2, forged.as_bytes(), &pin)
        .is_err());
}

#[test]
fn addressed_continuation_moves_only_a_matching_proper_prefix_on_the_parent_route() {
    use crate::causal_lm::span_response_route::CausalLmProjectedContinuationMode as Direction;
    let (pre, h, g, m) = fitted_parts_with_limit(3);
    let reader = Reader::bind(&h, &g, &expert(&pre, &h, &g), POLICY, &PRE, 1).unwrap();
    let mut train = reader
        .tied_instruction_pair_fit(&m, [8, 9], 2048, SCHEMA)
        .unwrap();
    train.add_pair(&pre, &TIE[1..], &[3, 6], &[9, 6]).unwrap();
    let route = train.propose_step(Obj::Response).unwrap().route;
    let mut single = TIE;
    single[0] = 9;
    let mut on = route.projected_onset_fit(&[0, 1024]).unwrap();
    on.add_first(&pre, &single, 9).unwrap();
    let on = on.propose().unwrap();
    let mut stop = route
        .projected_stop_fit(on.recipe.as_bytes(), &on.artifact_id, &[0, 1024])
        .unwrap();
    stop.add_answer(&pre, &single, &[9, 6]).unwrap();
    let st = stop.propose().unwrap();
    let raw = st.recipe.as_bytes();
    let pin = &st.artifact_id;
    let long = [9, 2, 3, 5, 2, 4, 8, 9, 9, 6, 8, 9, 9, 6];
    let gold = [9, 9, 6];
    let make = |grid: &[u16]| route.projected_continuation_fit(raw, pin, grid);
    assert!(make(&[1]).is_err());
    let mut fit = make(&[0, 1024, 4096]).unwrap();
    assert!(fit.propose(Direction::BoostSuccessor).is_err());
    assert!(fit.add_answer(&pre, &long, &[6, 9]).is_err());
    assert_eq!(fit.add_answer(&pre, &long, &gold).unwrap(), 1);
    assert!(fit.add_answer(&pre, &long, &gold).is_err());
    assert_eq!(fit.add_answer(&pre, &single, &[9, 6]).unwrap(), 0);
    let parent = route
        .projected_stop_teacher(&pre, &long, &gold, raw, pin)
        .unwrap();
    let mut flat = make(&[0, 1, 1024]).unwrap();
    assert_eq!(flat.add_answer(&pre, &single, &[9, 6]).unwrap(), 0);
    for mode in Direction::ALL {
        let tie = flat.propose(mode).unwrap();
        assert!(tie
            .mean_answer_nll
            .iter()
            .all(|x| x.to_bits() == tie.mean_answer_nll[0].to_bits()));
        assert_eq!(tie.continuation_ticks, 0);
        let fit = fit.propose(mode).unwrap();
        assert_eq!(
            (
                fit.prompts,
                fit.decisions,
                fit.moving_positions,
                fit.continuation_ticks
            ),
            (2, 5, 1, 4096)
        );
        let see = |s: &[usize], t: &[usize]| {
            route
                .projected_continuation_teacher(&pre, s, t, fit.recipe.as_bytes(), &fit.artifact_id)
                .unwrap()
        };
        let trace = see(&long, &gold);
        assert!(trace.eligible);
        assert_eq!(trace.next_columns, [vec![], vec![(9, 1.)], vec![]]);
        assert_eq!(trace.parent_nll, parent.nll);
        assert_eq!(trace.nll[0], trace.parent_nll[0]);
        assert_eq!(trace.nll[2], trace.parent_nll[2]);
        assert!(trace.nll[1] < trace.parent_nll[1]);
        let mut cursor = route
            .projected_continuation_generator(
                &pre,
                &long,
                3,
                fit.recipe.as_bytes(),
                &fit.artifact_id,
            )
            .unwrap();
        assert_eq!(cursor.step_token_id().unwrap(), Some(9));
        let report = cursor.successor_gain_crossover(9).unwrap().unwrap();
        assert_eq!(
            report.schema,
            match mode {
                Direction::BoostSuccessor => "spiraltorch.span_gain_crossover.v2",
                Direction::DeferDelimiter => "spiraltorch.span_gain_crossover.v1",
            }
        );
        for d in [
            Some(report.zero),
            Some(report.half),
            Some(report.deployed),
            Some(report.one),
            report.crossing.first,
            report.crossing.predecessor,
            report.crossing.witness,
        ]
        .into_iter()
        .flatten()
        {
            let row = cursor.successor_logits_at_gain(d.gain).unwrap().unwrap();
            let z = row.data();
            let rival = (0..z.len())
                .filter(|&i| i != 9)
                .reduce(|a, b| if z[b] > z[a] { b } else { a })
                .unwrap();
            let winner = if z[9] > z[rival] || (z[9] == z[rival] && 9 < rival) {
                9
            } else {
                rival
            };
            assert_eq!((d.winner, d.rival), (winner, rival));
            assert_eq!(
                (d.target_logit, d.rival_logit),
                (f64::from(z[9]), f64::from(z[rival]))
            );
            assert_eq!(d.margin, f64::from(z[9]) - f64::from(z[rival]));
        }
        let (step, served) = cursor.step_with_logits().unwrap().unwrap();
        assert_eq!(step.token_id, report.deployed.winner);
        assert_eq!(f64::from(served.data()[9]), report.deployed.target_logit);
        let single = see(&single, &[9, 6]);
        assert_eq!(single.nll, single.parent_nll);
        let expected =
            (trace.nll.iter().sum::<f64>() / 3. + single.nll.iter().sum::<f64>() / 2.) / 2.;
        assert!((expected - fit.mean_answer_nll[2]).abs() < 1e-12);
        for (s, t) in [(&long[..], &[7, 9, 6][..]), (&TIE[..], &[3, 6][..])] {
            let mismatch = see(s, t);
            assert!(mismatch.next_columns.iter().all(Vec::is_empty));
            assert_eq!(mismatch.nll, mismatch.parent_nll);
        }
        let forged = fit
            .recipe
            .replace(pin, &format!("sha256:{}", "0".repeat(64)));
        let wrong = format!("sha256:{:x}", Sha256::digest(forged.as_bytes()));
        assert!(route
            .projected_continuation_generator(&pre, &long, 3, forged.as_bytes(), &wrong)
            .is_err());
    }
}

#[test]
fn tied_grade_fit_uses_untrimmed_declarations_and_freezes_the_complement() {
    let (pre, h, gate, m) = fitted_parts();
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

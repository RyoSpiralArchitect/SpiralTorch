use super::*;
use crate::causal_lm::span_response_route::{CausalLmTeacherBranch as Branch, InstructionAxis};

#[test]
fn shared_answers_match_independent_policies_at_one_physical_frontier() {
    let (pre, h, g, m) = parts_configured(false, true);
    let response = expert(&pre, &h, &g);
    let reader = Reader::bind(&h, &g, &response, POLICY, &PRE, 1).unwrap();
    let axis = InstructionAxis::new(&m, &g, [8, 9]).unwrap();
    let pair = |ticks| {
        let scope = reader
            .tie_scope(serde_json::from_slice(SCHEMA).unwrap())
            .unwrap();
        Pair::bind_instruction(&h, &g, &response, POLICY, axis.clone(), ticks, Some(scope)).unwrap()
    };
    let a = pair(-256);
    let b = pair(256);
    let raw = b.to_json().unwrap();
    let b = Pair::from_model_json(&m, &h, &g, &response, raw.as_bytes(), b.artifact_id()).unwrap();
    let gold = [9, 6];
    let mut seen = [false; 3];
    let mut diverged = false;
    let mut rows = [0usize; 2];
    let mut twice = [0usize; 2];
    for (word, tag, invalid) in [
        (8, 8, false),
        (9, 10, false),
        (8, 7, false),
        (1, 8, false),
        (7, 8, false),
        (8, 0, false),
        (9, 8, true),
    ] {
        let mut wire = TIE;
        wire[0] = word;
        wire[9] = tag;
        if invalid {
            wire[4] = wire[3];
        }
        work_counts::take_cache_rows();
        let alone = [
            a.teacher_answer(&pre, &wire, &gold).unwrap(),
            b.teacher_answer(&pre, &wire, &gold).unwrap(),
        ];
        let repeated = work_counts::take_cache_rows();
        let shared = a.shared_teacher_answer(&b, &pre, &wire, &gold).unwrap();
        let once = work_counts::take_cache_rows();
        assert!(once.iter().all(|n| *n > 0));
        for i in 0..2 {
            assert_eq!(repeated[i], once[i] * 2);
            rows[i] += once[i];
            twice[i] += repeated[i];
        }
        let rev = b.shared_teacher_answer(&a, &pre, &wire, &gold).unwrap();
        let fixed = reader
            .shared_teacher_answer(&b, &pre, &wire, &gold)
            .unwrap();
        let baseline = reader.teacher_answer(&pre, &wire, &gold).unwrap();
        assert_eq!(
            serde_json::to_value(&fixed.arms[0].command).unwrap(),
            serde_json::to_value(baseline.branches.command).unwrap()
        );
        assert_eq!(fixed.arms[0].artifact_id, reader.artifact_id());
        assert_eq!(fixed.role_nll, shared.role_nll);
        assert!(shared.selected_nll(2).is_none());
        for (i, s) in alone.iter().enumerate() {
            let arm = &shared.arms[i];
            assert_eq!(arm.artifact_id, [a.artifact_id(), b.artifact_id()][i]);
            assert_eq!(
                serde_json::to_value(arm).unwrap(),
                serde_json::to_value(&rev.arms[1 - i]).unwrap()
            );
            assert_eq!(
                serde_json::to_value(&arm.command).unwrap(),
                serde_json::to_value(&s.branches.command).unwrap()
            );
            assert_eq!(shared.base_nll, s.branches.base_nll);
            assert_eq!(shared.role_nll, s.branches.role_nll);
            assert_eq!(shared.response_nll, s.response_nll);
            let d = &s.branches.command;
            let (idx, branch, loss) = if d.allow_role {
                (1, Branch::Source, s.branches.role_nll.as_deref())
            } else if d.score.is_some() && d.reason == "command_delegate" {
                (2, Branch::Response, s.response_nll.as_deref())
            } else {
                (0, Branch::Ordinary, Some(s.branches.base_nll.as_slice()))
            };
            assert_eq!(arm.selected, branch);
            assert_eq!(shared.selected_nll(i), loss);
            assert_eq!(loss.unwrap().len(), gold.len());
            seen[idx] = true;
        }
        diverged |= shared.arms[0].selected != shared.arms[1].selected;
        if invalid {
            assert!(shared.role_nll.is_none() && shared.response_nll.is_none());
        }
    }
    assert_eq!(seen, [true; 3]);
    assert!(diverged);
    println!("physical rows over seven two-token answers: shared={rows:?}, independent={twice:?}");
    let other = Reader::bind(&h, &g, &response, POLICY, &[1, 5], 1).unwrap();
    assert_eq!(other.field_start(&pre), reader.field_start(&pre));
    let unscoped = Pair::bind_instruction(&h, &g, &response, POLICY, axis, 0, None).unwrap();
    work_counts::take_cache_rows();
    assert!(other.shared_teacher_counts(&a, &pre, TIE.len(), 2).is_err());
    assert!(other.shared_teacher_answer(&a, &pre, &TIE, &gold).is_err());
    assert!(a
        .shared_teacher_answer(&unscoped, &pre, &TIE, &gold)
        .is_err());
    for (n, k) in [(TIE.len(), 0), (TIE.len(), usize::MAX), (usize::MAX, 1)] {
        assert!(a.shared_teacher_counts(&b, &pre, n, k).is_err());
    }
    assert!(a
        .shared_teacher_answer(&b, &pre, &TIE, &[usize::MAX])
        .is_err());
    assert_eq!(work_counts::take_cache_rows(), [0; 2]);
}

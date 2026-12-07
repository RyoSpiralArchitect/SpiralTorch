use super::*;
use crate::causal_lm::span_delegate_response::{fit, Decision, DelegateFeatures};
use crate::causal_lm::CausalLmSpanQueryPolicy;
fn capture(plan: &CapturePlan, z: &[f32]) -> CapturedOutput {
    plan.capture(Tensor::from_vec(1, z.len(), z.to_vec()).unwrap())
        .unwrap()
}

#[test]
fn declared_superset_uses_full_partition_including_dominant_undeclared_word() {
    let z = [-0., -80., -85., 5., -75., -3.];
    let plan = CapturePlan::declared(&[4, 1, 0], z.len(), None).unwrap();
    let c = capture(&plan, &z);
    let d = capture(&CapturePlan::Dense, &z);
    let (cs, cp) = c.project(&[0, 1, 4]).unwrap();
    let (ds, dp) = d.project(&[0, 1, 4]).unwrap();
    assert_eq!(
        cs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        ds.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert!(cp.mass(z[1]) < 1e-35);
    assert_eq!(cp.mass(z[4]).to_bits(), dp.mass(z[4]).to_bits());
    assert_eq!(cp.nll(z[1]).to_bits(), dp.nll(z[1]).to_bits());
    assert!(c.project(&[2]).is_err());
    assert!(plan.check_targets(&[4, 2]).is_err());
    assert!(plan
        .capture(Tensor::from_vec(1, 6, vec![0., 1., 2., f32::NAN, 0., 1.]).unwrap())
        .is_err());
}

#[test]
fn support_budget_and_work_are_bounded_before_use() {
    for (ids, w, b) in [
        (vec![], 4, None),
        (vec![1, 1], 4, None),
        (vec![4], 4, None),
        ((0..33).collect(), 40, None),
        (vec![1], 4, Some(3)),
        (vec![1], 4, Some(MAX_COMPACT_SCORES + 1)),
        (vec![1], DEFAULT_SCORES + 1, Some(MAX_COMPACT_SCORES)),
    ] {
        assert!(CapturePlan::declared(&ids, w, b).is_err());
    }
    let p = CapturePlan::declared(&[4, 1], 7, None).unwrap();
    assert_eq!(p.max_scores(), DEFAULT_SCORES);
    assert!(p.check_targets(&[1, 4, 1]).is_ok());
    let z = [0.; 7];
    let cases = [Case {
        prompt: [0; 32],
        decisions: vec![Decision {
            hidden: vec![0.; 8],
            target: 4,
            logits: capture(&p, &z),
        }],
    }];
    let r = report(&cases, 7, &p);
    assert_eq!(r.declared_output_ids, Some(vec![1, 4]));
    assert_eq!(
        (
            r.hidden_f32,
            r.logits_f32,
            r.normalizer_f64,
            r.retained_numeric_bytes
        ),
        (8, 2, 2, 56)
    );
}

#[test]
fn unequal_answer_lengths_and_unused_slots_have_identical_fit_in_both_modes() {
    let id = format!("sha256:{}", "a".repeat(64));
    let p = CausalLmSpanQueryPolicy {
        boundary_id: 0,
        max_query_tokens: 2,
    };
    let inputs = [
        (vec![1., -2.], 1usize),
        (vec![2., 1.], 3),
        (vec![0., 0.], 1),
    ];
    let bank = |plan: &CapturePlan| {
        let mk = |i: usize| {
            let z = [0.1 * i as f32, 1., -1., -0.25, 2.1, -3.];
            Decision {
                target: inputs[i].1,
                hidden: inputs[i].0.clone(),
                logits: capture(plan, &z),
            }
        };
        vec![
            Case {
                prompt: [1; 32],
                decisions: vec![mk(0)],
            },
            Case {
                prompt: [2; 32],
                decisions: vec![mk(1), mk(2)],
            },
        ]
    };
    let d = bank(&CapturePlan::Dense);
    let s = bank(&CapturePlan::declared(&[5, 3, 1], 6, None).unwrap());
    for mode in [DelegateFeatures::Bias, DelegateFeatures::HiddenAffine] {
        for gain in [0., 0.4, 4.] {
            let calc = |cs: &[Case]| fit(cs, &id, &id, &id, p, 2, 6, mode, gain).unwrap();
            let a = calc(&d);
            let b = calc(&s);
            assert_eq!(a.report.support, vec![1, 3]);
            assert_eq!(
                serde_json::to_vec(&a.report).unwrap(),
                serde_json::to_vec(&b.report).unwrap()
            );
            assert_eq!(
                a.response.map(|r| r.to_json().unwrap()),
                b.response.map(|r| r.to_json().unwrap())
            );
        }
    }
}

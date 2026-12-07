use super::*;
use crate::causal_lm::span_response_route::{InstructionAxis, InstructionObjective as Obj};
#[test]
fn anchored_shift_survives_a_calibrated_parent_but_not_a_parent_swap() {
    let (pre, head, root, m) = parts_configured(false, true);
    let g = root
        .restore_value_axis(&m, head.artifact_id(), POLICY, 71, &[(8, i16::MAX)])
        .unwrap();
    let r = expert(&pre, &head, &g);
    assert!(r.route_fit(&head, &g, POLICY, 0).is_err());
    assert!(r
        .instruction_pair_fit(&m, &head, &root, POLICY, [8, 9], 256)
        .is_err());
    for ends in [[8, 8], [1, 9], [1, 7], [8, usize::MAX]] {
        assert!(r
            .instruction_pair_fit(&m, &head, &g, POLICY, ends, 32)
            .is_err());
    }
    let axis = InstructionAxis::new(&m, &g, [8, 9]).unwrap();
    assert_eq!(axis.endpoints, [-1., 1.]);
    for ticks in [-512, 0, 512] {
        let pair =
            Pair::bind_instruction(&head, &g, &r, POLICY, axis.clone(), ticks, None).unwrap();
        let raw = pair.to_json().unwrap();
        let id = pair.artifact_id();
        assert!(Pair::from_json(&head, &g, &r, raw.as_bytes(), id).is_err());
        assert!(Pair::from_model_json(&m, &head, &root, &r, raw.as_bytes(), id).is_err());
        for bad in [
            raw.replace(g.gate_id(), "wrong"),
            raw.replace("\"instruction\":[8,9]", "\"instruction\":[8,8]"),
            raw.clone() + " ",
        ] {
            assert_ne!(raw, bad);
            let pin = format!("sha256:{:x}", Sha256::digest(bad.as_bytes()));
            assert!(Pair::from_model_json(&m, &head, &g, &r, bad.as_bytes(), &pin).is_err());
        }
        let restored = Pair::from_model_json(&m, &head, &g, &r, raw.as_bytes(), id).unwrap();
        for (word, alignment) in [(1, 0.), (7, 0.), (8, -1.), (9, 1.), (10, 0.5f64.sqrt())] {
            let mut w = WIRE;
            w[0] = word;
            let parent = head
                .command_query_generator(&g, Mode::Geometry, &pre, &w, POLICY, 2)
                .unwrap();
            let a = parent.command_decision().unwrap().score.unwrap();
            let report = restored
                .compare_response(&pre, &w, 2, 2 * CAP, true)
                .unwrap();
            let d = report.command;
            assert!((d.score.unwrap() - (a + f64::from(ticks) / 1024. * alignment)).abs() < 1e-12);
            if ticks == 0 {
                assert!(d.instruction_shift.is_none());
                assert_eq!(report.raw_policy_id, parent.policy_id());
            } else {
                let t = d.instruction_shift.as_ref().unwrap();
                assert_eq!(t.parent_gate_id, g.gate_id());
                assert_eq!(t.before_score, a);
                assert_ne!(g.gate_id(), d.gate_id);
            }
            assert_eq!(report.response_applied, !d.allow_role);
            let mut cursor = restored.query_generator(&pre, &w, 2).unwrap();
            assert_eq!(cursor.command_decision().unwrap().allow_role, d.allow_role);
            assert_eq!(cursor.advance_ids(2).unwrap(), report.deployed.token_ids);
        }
        let mut invalid = WIRE;
        invalid[4] = invalid[3];
        let z = restored
            .compare_response(&pre, &invalid, 2, 2 * CAP, true)
            .unwrap();
        assert!(
            z.command.score.is_none()
                && z.command.instruction_shift.is_none()
                && !z.response_applied
        );
        assert_eq!(z.raw, z.deployed);
    }
}
#[test]
fn matched_training_is_atomic_and_both_cost_grids_match_an_exhaustive_oracle() {
    let (pre, h, g, m) = parts_configured(false, true);
    let r = expert(&pre, &h, &g);
    let mut f = r
        .instruction_pair_fit(&m, &h, &g, POLICY, [8, 9], 2048)
        .unwrap();
    assert!(f.propose_step(Obj::Response).is_err());
    assert!(f.input_counts(&pre, usize::MAX, 2, 2).is_err());
    assert!(f.add_pair(&pre, &WIRE[1..], &[3, 6], &[6, 2]).is_err());
    let x = f.add_pair(&pre, &WIRE[1..], &[3, 6], &[7, 6]).unwrap();
    assert!(f.add_pair(&pre, &WIRE[1..], &[3, 6], &[7, 6]).is_err());
    for obj in [Obj::Ordinary, Obj::Response] {
        let r = f.propose_step(obj).unwrap().report;
        assert_eq!((r.pairs, r.decisions), (1, 4));
        let cost = |t: i16| {
            [&x.first, &x.second]
                .iter()
                .zip(x.alignments)
                .map(|(a, d)| {
                    let s = a.branches.command.score.unwrap() + f64::from(t) / 1024. * d;
                    let rows = if s > 0. {
                        a.branches.role_nll.as_ref().unwrap()
                    } else {
                        match obj {
                            Obj::Ordinary => &a.branches.base_nll,
                            Obj::Response => a.response_nll.as_ref().unwrap(),
                        }
                    };
                    rows.iter().sum::<f64>() / rows.len() as f64 / 2.
                })
                .sum::<f64>()
        };
        let k = (-2048i16..=2048)
            .min_by(|a, b| {
                cost(*a)
                    .total_cmp(&cost(*b))
                    .then((a.unsigned_abs(), a).cmp(&(b.unsigned_abs(), b)))
            })
            .unwrap();
        assert_eq!(r.ticks, k);
    }
}

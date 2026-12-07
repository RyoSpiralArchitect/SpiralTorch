use super::*;
use crate::causal_lm::span_response_route::InstructionObjective as Obj;

#[test]
fn shared_choice_preserves_independent_teachers_fitted_routes_and_all_logical_budgets() {
    let (pre, h, g, m) = parts_configured(false, true);
    let e = expert(&pre, &h, &g);
    let fresh = || {
        e.instruction_pair_fit(&m, &h, &g, POLICY, [8, 9], 1024)
            .unwrap()
    };
    let tail = &WIRE[1..];
    for (a, b) in [
        (&[3, 6][..], &[7, 6][..]),
        (&[3, 6], &[3, 7, 6]),
        (&[3, 7, 6], &[3, 6]),
        (&[6], &[3, 7, 6]),
        (&[3, 7, 2, 6], &[3, 7, 9, 6]),
    ] {
        let (mut reference, mut joint) = (fresh(), fresh());
        let cap = joint
            .choice_pair_cache_values(&pre, tail.len(), a.len(), b.len())
            .unwrap();
        let alternate = joint
            .choice_pair_cache_values(&pre, tail.len(), b.len(), a.len())
            .unwrap();
        assert_eq!(cap, alternate);
        work_counts::take_cache_rows();
        assert!(joint
            .add_shared_choice_pair(&pre, tail, a, b, [0, 1], cap - 1)
            .is_err());
        assert_eq!(work_counts::take_cache_rows(), [0; 2]);
        let old = reference.add_choice_pair(&pre, tail, a, b, [0, 1]).unwrap();
        let full = work_counts::take_cache_rows();
        let new = joint
            .add_shared_choice_pair(&pre, tail, a, b, [0, 1], cap)
            .unwrap();
        let shared = work_counts::take_cache_rows();
        assert!(shared.iter().zip(full).all(|(&x, y)| x > 0 && x < y));
        println!("choice histories {a:?} vs {b:?}: rows {full:?} -> {shared:?}, cap {cap}");
        assert_eq!(
            serde_json::to_value(old).unwrap(),
            serde_json::to_value(new).unwrap()
        );
        assert_eq!(
            reference.checkpoint_with_id().unwrap(),
            joint.checkpoint_with_id().unwrap()
        );
        for obj in [Obj::Ordinary, Obj::Response] {
            let p = reference.propose_step(obj).unwrap();
            let q = joint.propose_step(obj).unwrap();
            assert_eq!(
                serde_json::to_value(p.report).unwrap(),
                serde_json::to_value(q.report).unwrap()
            );
            assert_eq!(p.route.to_json().unwrap(), q.route.to_json().unwrap());
        }
        assert!(joint
            .add_shared_choice_pair(&pre, tail, b, a, [1, 0], cap)
            .is_err());
    }
}

#[test]
fn failed_shared_choice_tail_cannot_change_training_state() {
    let (pre, h, g, m) = parts_configured(true, true);
    let e = expert(&pre, &h, &g);
    let mut f = e
        .instruction_pair_fit(&m, &h, &g, POLICY, [8, 9], 1024)
        .unwrap();
    let tail = &WIRE[1..];
    let cap = f.choice_pair_cache_values(&pre, tail.len(), 2, 2).unwrap();
    assert!(f
        .add_shared_choice_pair(&pre, tail, &[3, 6], &[0, 6], [1, 1], cap)
        .is_err());
    assert!(f.propose_step(Obj::Ordinary).is_err());
    f.add_shared_choice_pair(&pre, tail, &[3, 6], &[7, 6], [1, 1], cap)
        .unwrap();
    assert_eq!(f.propose_step(Obj::Response).unwrap().report.decisions, 8);
}

#[test]
fn complete_choices_match_four_independent_histories_and_a_full_grid() {
    let (pre, h, g, m) = parts_configured(false, true);
    let e = expert(&pre, &h, &g);
    let fresh = || {
        e.instruction_pair_fit(&m, &h, &g, POLICY, [8, 9], 1024)
            .unwrap()
    };
    let mut f = fresh();
    let a = [3, 6];
    let b = [3, 7, 6];
    let x = f.add_choice_pair(&pre, &WIRE[1..], &a, &b, [0, 1]).unwrap();
    let mut absolute = fresh();
    let ref_a = absolute.add_pair(&pre, &WIRE[1..], &a, &a).unwrap();
    assert!(absolute.cases.keys().eq(f.cases.keys()));
    let ref_b = fresh().add_pair(&pre, &WIRE[1..], &b, &b).unwrap();
    for (i, (c, ra, rb)) in [
        (&x.first, &ref_a.first, &ref_b.first),
        (&x.second, &ref_a.second, &ref_b.second),
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(c.correct, i);
        for (v, reference) in c.candidates.iter().zip([ra, rb]) {
            assert_eq!(
                serde_json::to_value(v).unwrap(),
                serde_json::to_value(reference).unwrap()
            );
        }
    }
    let mut ordered = fresh();
    ordered
        .add_choice_pair(&pre, &WIRE[1..], &b, &a, [1, 0])
        .unwrap();
    for obj in [Obj::Ordinary, Obj::Response] {
        let u = f.propose_step(obj).unwrap();
        let rpt = &u.report;
        assert_eq!(rpt.schema, "spiraltorch.instruction_complete_choice_fit.v1");
        assert_eq!((rpt.pairs, rpt.decisions), (1, 10));
        assert_eq!(rpt.choice_supervision.as_ref().unwrap().teacher_paths, 4);
        assert_eq!(rpt.choice_supervision.as_ref().unwrap().concordant_pairs, 0);
        assert_eq!(
            ordered.propose_step(obj).unwrap().route.artifact_id(),
            u.route.artifact_id()
        );
        let cost = |t: i16| {
            [&x.first, &x.second]
                .into_iter()
                .zip(x.alignments)
                .map(|(c, slope)| {
                    let d = &c.candidates[0].branches.command;
                    let on = d.score.unwrap() + f64::from(t) / 1024. * slope
                        > f64::from(d.threshold_ticks.unwrap_or(0)) / 1024.;
                    let totals = c.candidates.each_ref().map(|v| {
                        (if on {
                            v.branches.role_nll.as_ref().unwrap()
                        } else {
                            match obj {
                                Obj::Ordinary => &v.branches.base_nll,
                                Obj::Response => v.response_nll.as_ref().unwrap(),
                            }
                        })
                        .iter()
                        .sum::<f64>()
                    });
                    let good = (-totals[c.correct]).exp();
                    -libm::log(good / (good + (-totals[1 - c.correct]).exp()))
                })
                .sum::<f64>()
                / 2.
        };
        let t = (-1024i16..=1024)
            .min_by(|a, b| {
                cost(*a)
                    .total_cmp(&cost(*b))
                    .then((a.unsigned_abs(), a).cmp(&(b.unsigned_abs(), b)))
            })
            .unwrap();
        let loss = match obj {
            Obj::Ordinary => rpt.after_ordinary_nll,
            Obj::Response => rpt.after_response_nll,
        };
        assert_eq!(rpt.ticks, t);
        assert!((loss - cost(t)).abs() < 1e-12);
    }
}

#[test]
fn preference_admission_is_atomic_and_allows_agreeing_commands() {
    let (pre, h, g, m) = parts_configured(false, true);
    let e = expert(&pre, &h, &g);
    let fresh = || {
        e.instruction_pair_fit(&m, &h, &g, POLICY, [8, 9], 128)
            .unwrap()
    };
    let mut f = fresh();
    let tail = &WIRE[1..];
    let a = [3, 6];
    let b = [7, 6];
    for (alt, ix) in [
        (&a[..], [0, 1]),
        (&[7][..], [0, 1]),
        (&[6, 7, 6][..], [0, 1]),
        (&b[..], [0, 2]),
        (&[usize::MAX, 6][..], [0, 1]),
    ] {
        assert!(f.add_choice_pair(&pre, tail, &a, alt, ix).is_err());
    }
    let mut bad = WIRE;
    bad[4] = bad[3];
    assert!(f.add_choice_pair(&pre, &bad[1..], &a, &b, [0, 1]).is_err());
    assert!(f.propose_step(Obj::Ordinary).is_err());
    assert!(f
        .choice_input_counts(&pre, usize::MAX, 1, 1, [0, 1])
        .is_err());
    f.add_choice_pair(&pre, tail, &a, &b, [1, 1]).unwrap();
    let rpt = f.propose_step(Obj::Response).unwrap().report;
    assert_eq!(rpt.choice_supervision.unwrap().concordant_pairs, 1);
    assert!(f.add_pair(&pre, tail, &a, &b).is_err());
    assert!(f.add_choice_pair(&pre, tail, &b, &a, [0, 0]).is_err());
    let mut other = fresh();
    other.add_pair(&pre, tail, &a, &b).unwrap();
    assert!(other.add_choice_pair(&pre, tail, &a, &b, [0, 1]).is_err());
    assert!(
        serde_json::to_value(other.propose_step(Obj::Response).unwrap().report)
            .unwrap()
            .get("choice_supervision")
            .is_none()
    );
    let mut near = fresh();
    near.decisions = 508;
    assert!(near
        .choice_input_counts(&pre, tail.len(), 2, 2, [0, 1])
        .is_err());
}

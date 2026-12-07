use super::*;
use crate::causal_lm::{
    NativeCausalLmSpanFieldReader as Reader, NativeCausalLmSpanQueryGenerator as Cursor,
};

const LONG: [usize; 12] = [1, 2, 3, 5, 2, 4, 8, 9, 6, 8, 9, 6];

fn rows(mut c: Cursor) -> (Vec<usize>, Vec<Vec<u32>>, &'static str) {
    let (mut ids, mut logits) = (Vec::new(), Vec::new());
    while let Some((s, z)) = c.step_with_logits().unwrap() {
        ids.push(s.token_id);
        logits.push(z.data().iter().map(|x| x.to_bits()).collect());
    }
    (ids, logits, c.finish_reason().unwrap())
}

#[test]
fn the_field_reuses_an_observed_successor_without_advancing_the_model() {
    let (pre, _, gate, _) = parts_configured(false, true);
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
    // Fit continuation evidence using the original full answer, not the projected first token.
    let mut fit = h
        .command_successor_fit(&gate, POLICY, Mode::Geometry, 4.)
        .unwrap();
    fit.add_answer(&pre, &LONG, &[8, 9, 6]).unwrap();
    let h = fit.propose_step().unwrap().artifact.unwrap();
    let e = expert(&pre, &h, &gate);
    let marked = Reader::bind(&h, &gate, &e, POLICY, &PRE[1..], 1).unwrap();
    let plain = Reader::bind(&h, &gate, &e, POLICY, &[8, 9], 1).unwrap();
    assert_eq!((marked.field_start(&pre), plain.field_start(&pre)), (1, 0));
    let raw = |wire: &[usize]| {
        h.delegate_response_query_generator(&gate, &e, &pre, wire, POLICY, 3)
            .unwrap()
    };
    let mut closed = LONG;
    closed[0] = 7;
    let mut unknown = LONG;
    unknown[4] = unknown[3];
    for wire in [&LONG, &closed, &unknown] {
        let baseline = raw(wire);
        let full = plain.query_generator(&pre, wire, 3).unwrap();
        assert_ne!(baseline.policy_id(), full.policy_id());
        let d = serde_json::to_value(baseline.command_decision()).unwrap();
        assert_eq!(d, serde_json::to_value(full.command_decision()).unwrap());
        let a = rows(baseline);
        assert_eq!(a, rows(full));
        let q = marked.query_generator(&pre, wire, 3).unwrap();
        assert_eq!(d, serde_json::to_value(q.command_decision()).unwrap());
        let b = rows(q);
        let mut reference = e.route_fit(&h, &gate, POLICY, 0).unwrap();
        let base = reference.add_answer(&pre, wire, &[9, 6]).unwrap();
        let unmarked = plain.teacher_answer(&pre, wire, &[9, 6]).unwrap();
        assert_eq!(
            serde_json::to_value(&base).unwrap(),
            serde_json::to_value(&unmarked).unwrap()
        );
        let t = marked.teacher_answer(&pre, wire, &[9, 6]).unwrap();
        assert_eq!(t.branches.base_nll, base.branches.base_nll);
        assert_eq!(t.response_nll, base.response_nll);
        assert_eq!(
            serde_json::to_value(&t.branches.command).unwrap(),
            serde_json::to_value(&base.branches.command).unwrap()
        );
        if wire == &LONG {
            assert_ne!(a.0[0], 9);
            assert_eq!(b.0[0], 9);
            assert!(t.branches.role_nll.unwrap()[0] < base.branches.role_nll.unwrap()[0]);
        } else {
            assert_eq!(a, b);
            if wire == &unknown {
                assert!(t.branches.role_nll.is_none() && t.response_nll.is_none());
            } else {
                assert!(t.branches.role_nll.unwrap()[0] < base.branches.role_nll.unwrap()[0]);
            }
        }
    }
    assert!(marked.query_generator(&pre, &WIRE, 1).is_err());
    let mut short_closed = WIRE;
    short_closed[0] = 7;
    assert_eq!(
        rows(marked.query_generator(&pre, &short_closed, 3).unwrap()),
        rows(raw(&short_closed))
    );
    assert!(marked.teacher_answer(&pre, &short_closed, &[9, 6]).is_err());
}

#[test]
fn marker_identity_includes_its_frozen_parents_and_bounds() {
    let (pre, h, gate, m) = parts_configured(false, true);
    let e = expert(&pre, &h, &gate);
    let make = |m: &[usize], s| Reader::bind(&h, &gate, &e, POLICY, m, s);
    for marker in [&[][..], &[0; 9][..], &[11][..]] {
        assert!(make(marker, 1).is_err());
    }
    for k in [0, 2, usize::MAX] {
        assert!(make(&PRE, k).is_err());
    }
    let a = make(&PRE, 1).unwrap();
    assert_eq!(a.field_start(&pre), 1);
    let b = make(&[0, 2], 1).unwrap();
    assert_eq!(b.field_start(&pre), 0); // No left padding, even in a short prefix.
    let raw = a.to_json().unwrap();
    let restore = |s: &str, pin: &str| Reader::from_json(&h, &gate, &e, s.as_bytes(), pin);
    assert_eq!(
        restore(&raw, a.artifact_id()).unwrap().to_json().unwrap(),
        raw
    );
    assert!(restore(&raw, b.artifact_id()).is_err());
    for bytes in [
        raw.clone() + " ",
        raw.replace(".v1", ".v2"),
        "x".repeat(Reader::MAX_JSON_BYTES + 1),
    ] {
        let id = format!("sha256:{:x}", Sha256::digest(bytes.as_bytes()));
        assert!(restore(&bytes, &id).is_err());
    }
    let other = Gate::fit(&m, &[7], &[1]).unwrap();
    assert!(Reader::from_json(&h, &other, &e, raw.as_bytes(), a.artifact_id()).is_err());
}

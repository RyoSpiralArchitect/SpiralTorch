use super::*;
use crate::causal_lm::{
    span_command::{NativeCausalLmSpanCommandGate as Gate, SpanCommandMode as Mode},
    CausalLmSpanQueryPolicy,
};

const PRE: [usize; 3] = [2, 1, 5];
const WIRE: [usize; 10] = [1, 2, 3, 5, 2, 4, 7, 6, 1, 6];
const POLICY: CausalLmSpanQueryPolicy = CausalLmSpanQueryPolicy {
    boundary_id: 3,
    max_query_tokens: 4,
};

fn parts(
    fail_on_append: bool,
) -> (
    NativeCausalLmBoundRolePrefix,
    NativeCausalLmBoundRoleArtifact,
    Gate,
) {
    let mut cfg = config();
    cfg["tie_word_embeddings"] = serde_json::json!(false);
    cfg["n_positions"] = serde_json::json!(24);
    let mut w = parameters();
    let mut pos = vec![0.; 24 * 4];
    if fail_on_append {
        // Token zero is first emitted, not in the prompt. Its next physical embedding
        // overflows only when the pending token and the next position are combined.
        w.get_mut("wte.weight").unwrap().1[3] = f32::MAX;
        pos[(PRE.len() + WIRE.len()) * 4 + 3] = f32::MAX;
    }
    w.insert("wpe.weight".into(), (vec![24, 4], pos));
    w.insert("lm_head.weight".into(), (vec![11, 4], vec![0.; 44]));
    let m = attach(
        NativeCausalLm::from_gpt2_json(
            &serde_json::to_vec(&cfg).unwrap(),
            &archive(&w),
            Default::default(),
        )
        .unwrap(),
        SITE,
    );
    let prefix = m
        .prepare_bound_role_prefix(
            SITE,
            &PRE,
            CAP,
            CausalLmRoleBinding {
                positions: [0, 2],
                axes: vec![0, 1, 2, 3],
            },
        )
        .unwrap();
    let view = prefix.bind_suffix_from_prefix_keys(&WIRE, 4).unwrap();
    let head = residual(&view)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_value_spans(4, 6, 2, true)
        .unwrap()
        .with_span_prefix_keys(true)
        .unwrap();
    let gate = Gate::fit(&m, &[1], &[7]).unwrap();
    (prefix, head, gate)
}

#[test]
fn mixed_span_chunks_emit_only_new_ids_and_preserve_the_diagnostic_frontier() {
    let (pre, head, gate) = parts(false);
    for mode in [Mode::Geometry, Mode::Bypass] {
        let cursor = || {
            head.command_query_generator(&gate, mode, &pre, &WIRE, POLICY, 4)
                .unwrap()
        };
        let mut x = cursor();
        let mut reference = cursor();
        assert_eq!(
            x.command_decision().unwrap().allow_role,
            mode == Mode::Geometry
        );
        assert!(x.advance_ids(0).is_err());
        assert!(x.advance_ids(1025).is_err());
        assert_eq!(
            x.step_token_id().unwrap(),
            reference.step_token_id().unwrap()
        );
        assert_eq!(
            x.advance_ids(2).unwrap(),
            [
                reference.step_token_id().unwrap().unwrap(),
                reference.step_token_id().unwrap().unwrap()
            ]
        );
        let (s, z) = x.step_with_logits().unwrap().unwrap();
        let (r, rz) = reference.step_with_logits().unwrap().unwrap();
        assert_eq!(s, r);
        assert_eq!(z.data(), rz.data());
        assert_eq!(s.evaluated_tokens, PRE.len() + WIRE.len() + 3);
        assert_eq!(s.finish_reason, Some("length"));
        assert_eq!(x.step_token_id().unwrap(), None);
        assert!(x.advance_ids(1024).unwrap().is_empty());
        assert!(x.advance_ids(0).is_err());
        assert_eq!(cursor().advance_ids(1024).unwrap(), [0, 0, 0, 0]);
    }
}

#[test]
fn span_chunk_discards_an_earlier_success_if_the_next_real_kv_query_fails() {
    let (pre, head, gate) = parts(true);
    for mode in [Mode::Geometry, Mode::Bypass] {
        let cursor = || {
            head.command_query_generator(&gate, mode, &pre, &WIRE, POLICY, 3)
                .unwrap()
        };
        let mut reference = cursor();
        let (first, logits) = reference.step_with_logits().unwrap().unwrap();
        assert_eq!(first.token_id, 0);
        assert!(reference.step_token_id().is_err());
        let mut x = cursor();
        assert!(x.advance_ids(3).is_err());
        assert_eq!(x.finish_reason(), None);
        let (s, z) = x.step_with_logits().unwrap().unwrap();
        assert_eq!(s, first);
        assert_eq!(z.data(), logits.data());
        assert!(x.advance_ids(1).is_err());
    }
}

use super::*;
use crate::causal_lm::span_command::{
    NativeCausalLmSpanCommandGate as Gate, SpanCommandMode as Mode,
};

#[test]
fn command_contrast_transfers_without_an_identity_lookup_and_rejects_foreign_recipes() {
    let mut m = model();
    let w = m.config.width;
    let n = m.config.vocabulary;
    let mut values = vec![0.; w * n];
    for (i, a, b) in [
        (0, 1., 0.),
        (1, 2., 1.),
        (2, 0., 1.),
        (3, 1., 2.),
        (4, 0.9, 0.1),
        (5, 0.1, 0.9),
        (6, 1., 1.),
    ] {
        values[i * w] = a;
        values[i * w + 1] = b;
    }
    m.token = st_tensor::Tensor::from_vec(n, w, values).unwrap();
    let g = Gate::fit(&m, &[1, 0], &[3, 2]).unwrap();
    let raw = g.to_json().unwrap();
    let ready = Gate::from_json(&m, raw.as_bytes(), g.gate_id()).unwrap();
    assert_eq!(
        ready.gate_id(),
        Gate::fit(&m, &[0, 1], &[2, 3]).unwrap().gate_id()
    );
    for (id, expected) in [(4, true), (5, false)] {
        let geom = g.decide(&m, Mode::Geometry, "located", Some(id)).unwrap();
        assert_eq!(geom.allow_role, expected);
        assert_eq!(geom.score.unwrap() > 0., expected);
        assert!(
            !g.decide(&m, Mode::SeenCopy, "located", Some(id))
                .unwrap()
                .allow_role
        );
    }
    assert!(
        !g.decide(&m, Mode::Geometry, "located", Some(6))
            .unwrap()
            .allow_role
    );
    assert_eq!(
        g.decide(&m, Mode::Geometry, "located", Some(7))
            .unwrap()
            .reason,
        "zero_command_embedding"
    );
    for (copy, del) in [
        (&[][..], &[2][..]),
        (&[0, 0], &[2]),
        (&[1], &[1]),
        (&[0], &[n]),
        (&[0], &[7]),
        // Alternating labels around the unit circle have intersecting convex hulls.
        (&[0, 3], &[1, 2]),
    ] {
        assert!(Gate::fit(&m, copy, del).is_err(), "{copy:?}/{del:?}");
    }
    // Both axes have smaller x+y than either normalized diagonal.
    assert!(Gate::fit(&m, &[0, 2], &[1, 3]).is_ok());
    assert!(Gate::from_json(&m, format!(" {raw}").as_bytes(), g.gate_id()).is_err());
    m.base_id.push('!');
    assert!(Gate::from_json(&m, raw.as_bytes(), g.gate_id()).is_err());
    assert!(g
        .decide(&m, Mode::Bypass, "missing_query_key", None)
        .is_err());
}

#[test]
fn fixed_binding_quote_is_exact_for_copy_and_veto_without_examining_tokens() {
    use crate::causal_lm::{
        decoder::work_counts, CausalLmSpanInventoryPolicy, CausalLmSpanQueryPolicy,
    };
    let m = model();
    let p = [2, 1, 5];
    let s = [1, 2, 3, 5, 2, 0, 4, 6, 1, 6];
    let binding = CausalLmRoleBinding {
        positions: [0, 2],
        axes: vec![0, 1, 2, 3],
    };
    let prefix = |cap| m.prepare_bound_role_prefix(SITE, &p, cap, binding.clone());
    let policy = CausalLmSpanQueryPolicy {
        boundary_id: 3,
        max_query_tokens: 4,
    };
    let v = prefix(CAP)
        .unwrap()
        .bind_suffix_from_prefix_keys(&s, 4)
        .unwrap();
    let root = residual(&v)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_value_spans(0, 6, 2, true)
        .unwrap()
        .with_span_prefix_keys(true)
        .unwrap();
    let gate = Gate::fit(&m, &[1], &[7]).unwrap();
    let quote = |a, b, h| root.span_query_cache_requirement(&m, SITE, a, b, h, policy);
    work_counts::take();
    let caps = [1, 2, 3].map(|n| quote(p.len(), s.len(), n).unwrap());
    for (a, b, h) in [
        (2, 10, 1),
        (3, 0, 1),
        (3, 10, 0),
        (3, usize::MAX, 2),
        (3, 10, usize::MAX),
    ] {
        assert!(quote(a, b, h).is_err());
    }
    assert!(root
        .span_query_cache_requirement(&m, "missing", 3, 10, 1, policy)
        .is_err());
    let mut other = m.clone();
    other.base_id.push('!');
    assert!(root
        .span_query_cache_requirement(&other, SITE, 3, 10, 1, policy)
        .is_err());
    assert!(root
        .span_query_cache_requirement(
            &m,
            SITE,
            3,
            10,
            1,
            CausalLmSpanQueryPolicy {
                boundary_id: 6,
                ..policy
            }
        )
        .is_err());
    // Inventory chooses locations dynamically; unlike a fixed binding it need not include p[2].
    let inv = CausalLmSpanInventoryPolicy {
        boundary_id: 3,
        max_prefix_tokens: 4,
        max_query_tokens: 4,
    };
    assert!(root
        .span_inventory_cache_requirement(&m, SITE, 2, s.len(), 1, inv)
        .is_ok());
    assert_eq!(work_counts::take(), [0, 0, 0]);
    for (h, cap) in (1..=3).zip(caps) {
        assert_eq!(
            cap,
            m.context_cache_values(p.len() + s.len() + h - 1, CAP)
                .unwrap()
                + m.config.width
                + binding.axes.len()
                + 1
        );
        for mode in [Mode::Geometry, Mode::Bypass] {
            let run = |cap| root.command_query_generator(&gate, mode, &prefix(cap)?, &s, policy, h);
            assert!(run(cap - 1).is_err());
            let mut exact = run(cap).unwrap();
            assert_eq!(
                exact.command_decision().unwrap().allow_role,
                mode == Mode::Geometry
            );
            while exact.finish_reason().is_none() {
                assert!(exact.step_with_logits().unwrap().is_some());
            }
        }
    }
}

#[test]
fn whole_role_veto_matches_an_independent_keyed_base_and_cannot_open_an_ambiguous_query() {
    use crate::causal_lm::CausalLmSpanQueryPolicy;
    let m = model();
    let pre = [2, 1, 5];
    let policy = CausalLmSpanQueryPolicy {
        boundary_id: 3,
        max_query_tokens: 4,
    };
    let prefix = m
        .prepare_bound_role_prefix(
            SITE,
            &pre,
            CAP,
            CausalLmRoleBinding {
                positions: [0, 2],
                axes: vec![0, 1, 2, 3],
            },
        )
        .unwrap();
    let content = [5, 2, 0, 4, 6, 1, 6];
    let wire = |clause: &[usize]| [clause, &[3][..], &content[..]].concat();
    let root = residual(
        &prefix
            .bind_suffix_from_prefix_keys(&wire(&[1, 2]), 4)
            .unwrap(),
    )
    .with_suffix_readout(Position, Scope)
    .unwrap()
    .with_suffix_value_spans(0, 6, 2, true)
    .unwrap()
    .with_span_prefix_keys(true)
    .unwrap();
    let g = Gate::fit(&m, &[1], &[7]).unwrap();
    let bypass = wire(&[7, 2]);
    let mut straight = m
        .prepare_keyed_readout(SITE, &pre, CAP)
        .unwrap()
        .with_suffix(&bypass)
        .unwrap();
    let mut c = root
        .command_query_generator(&g, Mode::Geometry, &prefix, &bypass, policy, 3)
        .unwrap();
    assert_eq!(c.observation().reason, "command_delegate");
    assert!(!c.command_decision().unwrap().allow_role);
    while let Some((s, z)) = c.step_with_logits().unwrap() {
        let independent = straight.logits(&vec![0.; m.config.width], 0.).unwrap();
        assert_eq!(
            z.data().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            independent.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        if c.finish_reason().is_none() {
            straight = straight.with_suffix(&[s.token_id]).unwrap();
        }
    }
    let copy = wire(&[1, 2]);
    let mut legacy = root
        .span_query_generator(&prefix, &copy, policy, 2)
        .unwrap();
    let mut enabled = root
        .command_query_generator(&g, Mode::Geometry, &prefix, &copy, policy, 2)
        .unwrap();
    assert!(enabled.command_decision().unwrap().allow_role);
    assert!(legacy.command_decision().is_none());
    assert_ne!(legacy.policy_id(), enabled.policy_id());
    while let Some((a, za)) = legacy.step_with_logits().unwrap() {
        let (b, zb) = enabled.step_with_logits().unwrap().unwrap();
        assert_eq!(a.token_id, b.token_id);
        assert_eq!(za.data(), zb.data());
    }
    for (clause, reason) in [
        (&[1, 2, 5][..], "ambiguous_query_key"),
        (&[7, 1, 2], "unsupported_command_clause"),
        (&[1, 7], "missing_query_key"),
    ] {
        let c = root
            .command_query_generator(&g, Mode::Geometry, &prefix, &wire(clause), policy, 2)
            .unwrap();
        assert_eq!(c.observation().reason, reason);
        let d = c.command_decision().unwrap();
        assert!(!d.allow_role);
        assert_eq!(d.score, None);
        assert_eq!(d.command_id, None);
    }
}

use super::*;
use crate::causal_lm::span_response_route::CausalLmResponseTrajectory;

fn independent(mut g: NativeCausalLmSpanQueryGenerator) -> (String, CausalLmResponseTrajectory) {
    let policy = g.policy_id().to_owned();
    let mut ids = vec![];
    let mut hashes = vec![];
    while let Some((step, z)) = g.step_with_logits().unwrap() {
        ids.push(step.token_id);
        let mut h = Sha256::new();
        for &v in z.data() {
            h.update(v.to_le_bytes())
        }
        hashes.push(format!("{:x}", h.finalize()));
    }
    (
        policy,
        CausalLmResponseTrajectory {
            token_ids: ids,
            logit_sha256: Some(hashes),
            finish_reason: g.finish_reason().unwrap(),
        },
    )
}
#[test]
fn fixed_gate_uses_one_prefill_and_refuses_a_short_pair_budget_before_work() {
    let (pre, head, g, m) = parts_with_model(false);
    let r = expert(&pre, &head, &g);
    let pair = Pair::bind(&head, &g, &r, POLICY, 32).unwrap();
    let mut closed = WIRE;
    closed[0] = 7;
    let mut invalid = WIRE;
    invalid[4] = invalid[3];
    let h = 3;
    let q = pair.comparison_cache_budget(&pre, WIRE.len(), h).unwrap();
    assert_eq!(
        q.branch_cache_values,
        head.span_query_cache_requirement(&m, SITE, PRE.len(), WIRE.len(), h, POLICY)
            .unwrap()
    );
    assert_eq!(q.pair_cache_values, 2 * q.branch_cache_values);
    assert_eq!(q.potential_hash_values, 2 * h * m.config.vocabulary);
    work_counts::take_cache_rows();
    assert!(pair
        .compare_response(&pre, &closed, h, q.pair_cache_values - 1, true)
        .is_err());
    assert_eq!(work_counts::take_cache_rows(), [0, 0]);
    for wire in [WIRE, closed, invalid] {
        let raw = independent(pair.query_without_response(&pre, &wire, h).unwrap());
        let dep = independent(pair.query_generator(&pre, &wire, h).unwrap());
        let separate = work_counts::take_cache_rows();
        let x = pair
            .compare_response(&pre, &wire, h, q.pair_cache_values, true)
            .unwrap();
        let shared = work_counts::take_cache_rows();
        assert_eq!((&x.raw_policy_id, &x.deployed_policy_id), (&raw.0, &dep.0));
        assert_eq!((&x.raw, &x.deployed), (&raw.1, &dep.1));
        assert!(shared[0] > 0 && shared[0] < separate[0] && shared[1] < separate[1]);
        let split = x
            .raw
            .token_ids
            .iter()
            .zip(&x.deployed.token_ids)
            .position(|(a, b)| a != b)
            .map(|v| v + 1);
        assert_eq!(x.first_different_token, split);
        assert_eq!(
            x.shared_history_steps,
            split.unwrap_or(x.raw.token_ids.len())
        );
        let no = pair
            .compare_response(&pre, &wire, h, q.pair_cache_values, false)
            .unwrap();
        work_counts::take_cache_rows();
        assert_eq!(no.raw.token_ids, x.raw.token_ids);
        assert_eq!(no.deployed.token_ids, x.deployed.token_ids);
        assert!(no.raw.logit_sha256.is_none() && no.deployed.logit_sha256.is_none());
    }
}
#[test]
fn same_first_token_can_have_different_logits_and_then_only_one_side_stops() {
    let (pre, head, g, m) = parts_with_model(false);
    let e = expert(&pre, &head, &g);
    let mut closed = WIRE;
    closed[0] = 7;
    let mut ids = [PRE.as_slice(), closed.as_slice()].concat();
    let feature = |ids: &[usize]| {
        let h = m.decode_hidden(ids, [1, ids.len()]).unwrap();
        let last = &h.data()[h.data().len() - m.config.width..];
        let n = last
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        last.iter().map(|&v| f64::from(v) / n).collect::<Vec<_>>()
    };
    let a = feature(&ids);
    ids.push(0);
    let b = feature(&ids);
    let v = b.iter().zip(&a).map(|(b, a)| b - a).collect::<Vec<_>>();
    let max = v.iter().map(|x| x.abs()).fold(0., f64::max);
    assert!(max > 1e-3);
    let q = std::iter::once(0)
        .chain(v.iter().map(|v| (32767. * v / max).round() as i16))
        .collect::<Vec<_>>();
    let saved = e.to_json().unwrap();
    let prefix = saved.split_once("\"rows\":").unwrap().0;
    let raw = format!(
        "{prefix}\"rows\":{}}}",
        serde_json::to_string(&[(6, q)]).unwrap()
    );
    let pin = format!("sha256:{:x}", Sha256::digest(raw.as_bytes()));
    let response = NativeCausalLmSpanDelegateResponse::from_json(raw.as_bytes(), &pin).unwrap();
    let pair = Pair::bind(&head, &g, &response, POLICY, 0).unwrap();
    let x = pair
        .compare_response(&pre, &closed, 3, 2 * CAP, true)
        .unwrap();
    assert_eq!(x.raw.token_ids, [0, 0, 0]);
    assert_eq!(x.deployed.token_ids, [0, 6]);
    assert_eq!(x.first_different_token, Some(2));
    assert_eq!(x.shared_history_steps, 2);
    assert_eq!(
        (x.raw.finish_reason, x.deployed.finish_reason),
        ("length", "eos")
    );
    assert_ne!(
        x.raw.logit_sha256.as_ref().unwrap()[0],
        x.deployed.logit_sha256.as_ref().unwrap()[0]
    );
    assert_eq!(
        x.deployed,
        independent(pair.query_generator(&pre, &closed, 3).unwrap()).1
    );
    assert_eq!(
        x.raw,
        independent(pair.query_without_response(&pre, &closed, 3).unwrap()).1
    );
}
#[test]
fn failed_tail_does_not_consume_the_prepared_prefix_or_publish_a_partial_comparison() {
    let (pre, head, g) = parts(true);
    let pair = Pair::bind(&head, &g, &expert(&pre, &head, &g), POLICY, 0).unwrap();
    let mut closed = WIRE;
    closed[0] = 7;
    let first = pair
        .compare_response(&pre, &closed, 1, 2 * CAP, true)
        .unwrap();
    assert_eq!(first.raw.token_ids, [0]);
    assert!(pair
        .compare_response(&pre, &closed, 2, 2 * CAP, true)
        .is_err());
    assert_eq!(
        first.raw,
        pair.compare_response(&pre, &closed, 1, 2 * CAP, true)
            .unwrap()
            .raw
    );
}

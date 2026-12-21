use super::*;

fn prefix(m: &NativeCausalLm) -> NativeCausalLmBoundRolePrefix {
    m.prepare_bound_role_prefix(
        SITE,
        &[7, 1, 3],
        CAP,
        CausalLmRoleBinding {
            positions: [0, 2],
            axes: vec![0, 1, 2, 3],
        },
    )
    .unwrap()
}

fn route() -> CausalLmTokenCueRoute {
    CausalLmTokenCueRoute {
        position: 3,
        positive_id: 2,
        negative_id: 5,
    }
}

#[test]
fn positioned_suffix_matches_independent_reindexed_weight_table_without_a_fake_kv_slot() {
    let m =
        attach(load(), SITE).with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
    let p = prefix(&m);
    let short = [2, 4, 6, 4];
    let long = [2, 1, 4, 6, 4];
    let ordinary = p.bind_suffix(&short, route()).unwrap();
    let a = residual(&ordinary);
    let baseline = a.role_logits(&ordinary).unwrap();
    let original_cache = p.cache_values();
    for (ids, coords) in [
        (&short[..], &([3, 4, 5, 6])[..]),
        (&short[..], &[3, 5, 6, 7]),
        (&long[..], &[3, 4, 4, 5, 6]),
        (&long[..], &[3, 4, 5, 6, 7]),
        (&short[..], &[3, 7, 1, 2]),
    ] {
        let v = p.probe_suffix_positions(ids, coords, route()).unwrap();
        let normal = p.bind_suffix(ids, route()).unwrap();
        assert_eq!(v.token_count(), 3 + ids.len());
        assert_eq!(v.cache_values(), normal.cache_values());
        let mut m2 = m.clone();
        let mut rows: Vec<_> = (0..m.config.positions).collect();
        rows[3..3 + ids.len()].copy_from_slice(coords);
        // A fresh ordinary cache reads a physically reindexed WPE table; no
        // explicit-coordinate decoder or probe is used for this reference.
        m2.position = m.position.gather_rows(&rows).unwrap();
        let r = prefix(&m2).bind_suffix(ids, route()).unwrap();
        let expected = residual(&r).role_logits(&r).unwrap();
        assert_eq!(v.role_logits(&a).unwrap(), expected);
    }
    assert_ne!(
        p.probe_suffix_positions(&short, &[3, 5, 6, 7], route())
            .unwrap()
            .role_logits(&a)
            .unwrap(),
        baseline
    );
    assert_eq!(
        a.role_logits(&p.bind_suffix(&short, route()).unwrap())
            .unwrap(),
        baseline
    );
    assert_eq!(p.cache_values(), original_cache);
}

#[test]
fn positioned_probe_rejects_invalid_physical_or_embedding_coordinates_without_mutation() {
    let p = prefix(&attach(load(), SITE));
    let ids = [2, 4, 6, 4];
    let initial = p.cache_values();
    for bad in [&[][..], &[3, 4, 5], &[3, 4, 5, 8], &[usize::MAX, 0, 0, 0]] {
        assert!(p.probe_suffix_positions(&ids, bad, route()).is_err());
    }
    assert!(p
        .probe_suffix_positions(&[2, 4, 6, usize::MAX], &[3, 4, 5, 6], route())
        .is_err());
    assert!(p.probe_suffix_positions(&[2; 6], &[1; 6], route()).is_err());
    assert!(p
        .probe_suffix_positions(
            &ids,
            &[7; 4],
            CausalLmTokenCueRoute {
                position: 7,
                ..route()
            }
        )
        .is_err());
    assert_eq!(p.cache_values(), initial);
    assert!(p.probe_suffix_positions(&ids, &[0; 4], route()).is_ok());
}

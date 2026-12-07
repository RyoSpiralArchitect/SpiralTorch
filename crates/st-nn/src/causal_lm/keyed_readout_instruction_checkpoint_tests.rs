use super::*;

fn pin(s: &str) -> String {
    format!("sha256:{:x}", Sha256::digest(s.as_bytes()))
}

#[test]
fn restored_training_is_transactional_and_charges_the_original_histories() {
    let (pre, h, g, m) = parts_configured(false, true);
    let response = expert(&pre, &h, &g);
    let reader = Reader::bind(&h, &g, &response, POLICY, &PRE, 1).unwrap();
    let make = || {
        reader
            .tied_instruction_pair_fit(&m, [8, 9], 2048, SCHEMA)
            .unwrap()
    };
    let mut unequal = TIE;
    unequal[9] = 7;
    let (a, b) = ([3, 6], [9, 6]);
    for choice in [false, true] {
        let mut live = make();
        let empty = live.checkpoint_with_id().unwrap();
        live.restore_checkpoint(empty.0.as_bytes(), &empty.1)
            .unwrap();
        let add =
            |f: &mut crate::causal_lm::span_response_route::NativeCausalLmInstructionPairFit,
             wire: &[usize]| {
                if choice {
                    f.add_choice_pair(&pre, wire, &a, &b, [0, 1]).map(|_| ())
                } else {
                    f.add_pair(&pre, wire, &a, &b).map(|_| ())
                }
            };
        add(&mut live, &TIE[1..]).unwrap();
        let (one, id) = live.checkpoint_with_id().unwrap();
        let mut resumed = make();
        let legacy = one.replace(
            "instruction_pair_fit_checkpoint.v2",
            "instruction_pair_fit_checkpoint.v1",
        );
        assert_ne!(legacy, one);
        assert!(resumed
            .restore_checkpoint(legacy.as_bytes(), &pin(&legacy))
            .is_err());
        let schema = "spiraltorch.instruction_pair_fit_checkpoint";
        let v1 = format!("{schema}.v1");
        let v2 = format!("{schema}.v2");
        let legacy_bytes = |raw: &str| {
            raw.replace(&v2, &v1).replace(
                &live.checkpoint_configuration_id(&v2).unwrap(),
                &live.checkpoint_configuration_id(&v1).unwrap(),
            )
        };
        let old_empty = legacy_bytes(&empty.0);
        resumed
            .restore_checkpoint(old_empty.as_bytes(), &pin(&old_empty))
            .unwrap();
        let old_pair = legacy_bytes(&one);
        assert!(resumed
            .restore_checkpoint(old_pair.as_bytes(), &pin(&old_pair))
            .unwrap_err()
            .to_string()
            .contains("rebuild the collector from the original observations"));
        assert_eq!(resumed.checkpoint_with_id().unwrap(), empty);
        work_counts::take_cache_rows();
        resumed.restore_checkpoint(one.as_bytes(), &id).unwrap();
        assert_eq!(work_counts::take_cache_rows(), [0; 2]);
        assert!(add(&mut resumed, &TIE[1..]).is_err());
        assert!(resumed
            .restore_checkpoint(empty.0.as_bytes(), &empty.1)
            .is_err());
        assert_eq!(
            resumed.checkpoint_with_id().unwrap(),
            (one.clone(), id.clone())
        );
        add(&mut resumed, &unequal[1..]).unwrap();
        add(&mut live, &unequal[1..]).unwrap();
        let (both, digest) = live.checkpoint_with_id().unwrap();
        assert_eq!(
            resumed.checkpoint_with_id().unwrap(),
            (both.clone(), digest.clone())
        );
        for obj in [Obj::Response, Obj::Ordinary] {
            let a = live.propose_stable_step(obj, 128).unwrap();
            let b = resumed.propose_stable_step(obj, 128).unwrap();
            assert_eq!(a.route.to_json().unwrap(), b.route.to_json().unwrap());
            assert_eq!(b.report.decisions, if choice { 16 } else { 8 });
            assert_eq!(b.report.grade_tie_pairs, Some(1));
            assert_eq!(
                serde_json::to_string(&a.report).unwrap(),
                serde_json::to_string(&b.report).unwrap()
            );
            assert_eq!(
                serde_json::to_string(&live.pair_holdout(obj, 128).unwrap()).unwrap(),
                serde_json::to_string(&resumed.pair_holdout(obj, 128).unwrap()).unwrap()
            );
        }
        let mut dest = make();
        assert!(dest.restore_checkpoint(both.as_bytes(), &id).is_err());
        assert!(dest.restore_checkpoint(&vec![0; 65537], &digest).is_err());
        let (prefix, pair) = one
            .strip_suffix("]}")
            .unwrap()
            .split_once("\"pairs\":[")
            .unwrap();
        for (pair2, msg) in [
            (pair.to_owned(), "duplicate physical"),
            (
                pair.replace("\"answer_lengths\":[2,2]", "\"answer_lengths\":[0,2]"),
                "work budget",
            ),
            (
                pair.replace("\"answer_lengths\":[2,2]", "\"answer_lengths\":[33,2]"),
                "work budget",
            ),
            (
                if choice {
                    pair.replace("\"choice_concordant\":false", "\"choice_concordant\":null")
                } else {
                    pair.replace("\"choice_concordant\":null", "\"choice_concordant\":true")
                },
                "incompatible",
            ),
        ] {
            let bad = format!("{prefix}\"pairs\":[{pair},{pair2}]}}");
            let err = dest
                .restore_checkpoint(bad.as_bytes(), &pin(&bad))
                .unwrap_err();
            assert!(err.to_string().contains(msg), "{err}: {msg}");
            assert_eq!(dest.checkpoint_with_id().unwrap(), empty);
        }
        // Supply fresh physical identities even in forged records: exercise work limits, not duplicate rejection.
        for (count, k) in [
            (if choice { 33 } else { 65 }, 1),
            (if choice { 5 } else { 9 }, 32),
        ] {
            let (_, rest) = pair.split_once("],\"answer_lengths\":[2,2]").unwrap();
            let forged = (0..count)
                .map(|i| {
                    format!(
                        "{{\"query_digest\":{},\"answer_lengths\":[{k},{k}]{rest}",
                        serde_json::to_string(&[i as u8; 32]).unwrap()
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            let bad = format!("{prefix}\"pairs\":[{forged}]}}");
            assert!(dest.restore_checkpoint(bad.as_bytes(), &pin(&bad)).is_err());
            assert_eq!(dest.checkpoint_with_id().unwrap(), empty);
        }
        let mut bad_float = pair.split_once("\"rows\":[[[").unwrap();
        bad_float.1 = bad_float.1.split_once(']').unwrap().1;
        let nan = format!("{}\"rows\":[[[2146959360,0]{}", bad_float.0, bad_float.1);
        let bad = format!("{prefix}\"pairs\":[{pair},{nan}]}}");
        assert!(dest
            .restore_checkpoint(bad.as_bytes(), &pin(&bad))
            .unwrap_err()
            .to_string()
            .contains("invalid score"));
        let bad = both.clone() + " ";
        assert!(dest.restore_checkpoint(bad.as_bytes(), &pin(&bad)).is_err());
        assert_eq!(dest.checkpoint_with_id().unwrap(), empty);
        dest.restore_checkpoint(both.as_bytes(), &digest).unwrap();
        for mut wrong in [
            reader
                .tied_instruction_pair_fit(&m, [9, 8], 2048, SCHEMA)
                .unwrap(),
            reader
                .tied_instruction_pair_fit(&m, [8, 9], 0, SCHEMA)
                .unwrap(),
            reader
                .tied_instruction_pair_fit(
                    &m,
                    [8, 9],
                    2048,
                    br#"{"tag_index":0,"classes":[[7],[8]]}"#,
                )
                .unwrap(),
            response
                .instruction_pair_fit(&m, &h, &g, POLICY, [8, 9], 2048)
                .unwrap(),
        ] {
            assert!(wrong
                .restore_checkpoint(both.as_bytes(), &digest)
                .unwrap_err()
                .to_string()
                .contains("configuration"));
        }
    }
}

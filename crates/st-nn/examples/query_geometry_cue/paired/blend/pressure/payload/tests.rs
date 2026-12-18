// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use safetensors::SafeTensors;
use std::collections::BTreeSet;

#[test]
fn self_channel_matches_the_payload_design_and_replays_without_refitting() -> CausalLmResult<()> {
    let reference = report(false)?;
    let out = self_channel(false)?;
    let plan = &out["plan"];
    assert!(out.get("trials").is_none());
    assert_eq!(plan["updates"], 768);
    assert_eq!(plan["predictions"], 21504);
    assert_eq!(plan["initial_self_bias"], 0.);
    assert_eq!(plan["starts"], json!([reference["plan"]["starts"][1]]));
    for key in [
        "frames", "train", "test", "orders", "batch", "step", "pair_mix",
    ] {
        assert_eq!(plan[key], reference["plan"][key], "{key}");
    }
    Ok(())
}

#[test]
fn payload_plan_keeps_pairs_and_disjoint_symbol_assignments() -> CausalLmResult<()> {
    let report = report(false)?;
    let plan = &report["plan"];
    assert!(report.get("trials").is_none());
    assert_eq!(plan["updates"], 2304);
    assert_eq!(plan["predictions"], 49152);
    assert_eq!(plan["starts"][0]["raw_gain"], plan["starts"][1]["raw_gain"]);
    let train = samples(1, 0..2);
    let test = samples(2, 2..5);
    let mut assignments = BTreeSet::new();
    for (is_train, rows, n) in [(true, &train, 1024), (false, &test, 768)] {
        assert_eq!(rows.len(), n);
        assert_eq!(
            rows.iter().map(|r| &r[..4]).collect::<BTreeSet<_>>().len(),
            n
        );
        for pair in rows.chunks_exact(2) {
            assert_eq!(&pair[0][1..4], &pair[1][1..4]);
            let (a, b) = (pair[0][4], pair[1][4]);
            assert_eq!(a / SYMBOLS, b / SYMBOLS);
            assert_ne!(a, b);
            let key = (a.min(b), a.max(b));
            if is_train {
                assignments.insert(key);
            } else {
                assert!(!assignments.contains(&key));
            }
        }
    }
    for order in orders(train.len()) {
        assert_eq!(
            order.indices.iter().copied().collect::<BTreeSet<_>>(),
            (0..train.len()).collect()
        );
        assert!(order
            .indices
            .chunks_exact(2)
            .all(|p| p[0] % 2 == 0 && p[1] == p[0] + 1));
    }
    Ok(())
}

#[test]
fn directions_change_only_q_and_bank_source_changes_only_v() -> CausalLmResult<()> {
    let original = archive(false, false)?;
    let base = SafeTensors::deserialize(&original)?;
    for (angle, current) in [(true, false), (false, true), (true, true)] {
        let bytes = archive(angle, current)?;
        let other = SafeTensors::deserialize(&bytes)?;
        let mut changed = [0; 3];
        for name in base.names() {
            let a = base.tensor(name)?;
            let b = other.tensor(name)?;
            if name != "h.0.attn.c_attn.weight" {
                assert_eq!(a.data(), b.data(), "{name}");
            } else {
                for (i, (x, y)) in a
                    .data()
                    .chunks_exact(4)
                    .zip(b.data().chunks_exact(4))
                    .enumerate()
                {
                    if x != y {
                        changed[i / WIDTH % 3] += 1;
                    }
                }
            }
        }
        assert_eq!(
            changed,
            [if angle { 4 } else { 0 }, 0, if current { 4 } else { 0 }]
        );
    }
    Ok(())
}

#[test]
fn contradictory_copies_reveal_only_the_active_bank() -> CausalLmResult<()> {
    let rows = samples(2, 2..3);
    let first = rows[0];
    // Only the bank differs; each role and key pressure are unchanged.
    let other = rows
        .iter()
        .find(|r| {
            r[4] == first[4] + SYMBOLS && r[1] == first[1] + SYMBOLS && r[2] == first[2] + SYMBOLS
        })
        .unwrap();
    for angle in [false, true] {
        for current in [false, true] {
            let (m, ..) = fixture::load_decoder(VOCAB, archive(angle, current)?)?;
            let mut p = vec![0.; WIDTH + 1];
            p[0] = 0.5;
            let gate = m.query_geometry(initial(Basis::OddPoincare)?, p)?;
            for basis in ARMS {
                let chosen = gate.with_score_basis(basis)?;
                let read = |items: &Row, last: &Row| {
                    chosen
                        .forward(&[first[0], items[1], items[2], last[3]], [1, 4], true)
                        .unwrap()
                };
                let same = read(&first, &first);
                let flipped = read(other, other);
                let only_read = read(&first, other);
                let only_items = read(other, &first);
                let (active, inactive) = if current {
                    (only_read, only_items)
                } else {
                    (only_items, only_read)
                };
                assert_eq!(same.weights, flipped.weights);
                assert_eq!(same.logits.data(), inactive.logits.data());
                assert_eq!(flipped.logits.data(), active.logits.data());
                let (a, b) = (same.logits.data(), flipped.logits.data());
                assert!(a[0] > a[SYMBOLS]);
                for i in 0..ANSWERS {
                    assert_eq!(a[i], b[i ^ SYMBOLS]);
                }
            }
        }
    }
    Ok(())
}

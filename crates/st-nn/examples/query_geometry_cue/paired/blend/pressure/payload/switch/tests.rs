// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn switch_groups_never_split_or_leak_across_orders() {
    let base = samples(1, 0..2);
    let train = expand(&base, true);
    let probe = samples(2, 2..PRESSURE_Q.len());
    let conflict = expand(&probe, true);
    let agree = expand(&probe, false);
    assert_eq!(
        (train.len(), conflict.len(), agree.len()),
        (4096, 3072, 3072)
    );
    let mut prompts = std::collections::HashSet::new();
    for (rows, conflicts) in [(&train, true), (&conflict, true), (&agree, false)] {
        for group in rows.chunks_exact(8) {
            for (i, row) in group.iter().enumerate() {
                assert!(prompts.insert(&row[..4]));
                let other = group[i % 2];
                assert_eq!(row[..3], other[..3]);
                let offset = 2 * PRESSURE_Q.len() * (2 * ((i / 2) % 2) + i / 4);
                assert_eq!(row[3], other[3] + offset);
                let flip = conflicts && i & 2 != 0;
                assert_eq!(row[4], other[4] ^ (usize::from(flip) * SYMBOLS));
            }
        }
    }
    for mut order in schedule(base.len()) {
        for group in order.indices.chunks_exact(8) {
            assert_eq!(group[0] % 8, 0);
            assert!(group.windows(2).all(|w| w[0] + 1 == w[1]));
        }
        order.indices.sort_unstable();
        assert!(order.indices.into_iter().eq(0..train.len()));
    }
}

#[test]
fn switch_only_the_selected_axis() -> CausalLmResult<()> {
    let (model, _, _) = fixture::load_decoder(SWITCH_VOCAB, decoder::switch_archive()?)?;
    let rows = expand(&samples(1, 0..1)[..2], true);
    let blend = experts(&model, vec![0., -3., 0., 0., 0., 3.])?;
    let read = |b: &QueryGeometryBlend, i: usize| b.forward(&rows[i][..4], [1, 4], true);
    let base = read(&blend, 0)?;
    for i in [2, 4, 6] {
        let other = read(&blend, i)?;
        for (x, y) in base.logits.data().iter().zip(other.logits.data()) {
            assert!((x - y).abs() < 1e-5);
        }
    }
    for (axis, bit) in [(3, 2), (4, 4)] {
        let signed = blend.with_query_axis(axis)?;
        for i in [0, 2, 4, 6] {
            let x = read(&signed, i)?;
            let [past, _, current] = x.weights.last_chunk::<3>().unwrap();
            assert_eq!(current > past, i & bit != 0);
            assert!((current - past).abs() > 0.1);
        }
    }
    Ok(())
}

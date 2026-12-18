// SPDX-License-Identifier: AGPL-3.0-or-later
//! Recover an oblique direction from relative expert losses, not a coordinate ID.
use super::*;

pub(super) const ARMS: [&str; 5] = ["axis3", "axis4", "oracle", "sham", "learned"];

pub(crate) fn report(run: bool) -> CausalLmResult<Value> {
    compare(run, Study::Discovery)
}

// One intact octet per pressure x bank at the first training radius.
// A fixed radius rules out estimating the direction from amplitude alone.
fn indices() -> Vec<usize> {
    (0..8)
        .flat_map(|group| {
            let start = 256 * group + 8 * (5 * group % 32);
            start..start + 8
        })
        .collect()
}

pub(super) fn describe(plan: &mut Value, start: &QueryGeometryBlend) -> CausalLmResult<()> {
    let (bytes, pin) = start.checkpoint()?;
    plan["schema"] = json!("st.query_compass_discovery.v1");
    plan["anchor"] = json!({"checkpoint":bytes,"id":pin});
    plan["fit_indices"] = json!(indices());
    plan["direction_fit_predictions"] = json!(2 * 3 * indices().len());
    plan["primary"]=json!("In every order on conflict, learned must beat each axis and sham on complete quartets and full NLL, and match oracle quartet count. Absolute cosine with oracle >=0.99. Agreement secondary.");
    Ok(())
}

pub(super) fn fit_rows(train: &[Row], sham: bool) -> Vec<usize> {
    let mut rows: Vec<_> = indices().into_iter().map(|i| train[i]).collect();
    if sham {
        // Exchange instruction and nuisance labels, never the prompts.
        for octet in rows.chunks_exact_mut(8) {
            for j in [2, 3] {
                let (a, b) = octet.split_at_mut(4);
                std::mem::swap(&mut a[j][4], &mut b[j - 2][4]);
            }
        }
    }
    rows.into_iter().flatten().collect()
}

pub(super) fn fit(
    start: &QueryGeometryBlend,
    train: &[Row],
) -> CausalLmResult<Vec<QueryGeometryBlend>> {
    let mut oracle = [0.; WIDTH];
    oracle[3..=4].fill(std::f32::consts::FRAC_1_SQRT_2);
    let learn = |sham| {
        let ids = fit_rows(train, sham);
        start.fit_query_directions(&ids, [ids.len() / 5, 5], PAIR)
    };
    Ok(vec![
        start.with_query_axis(3)?,
        start.with_query_axis(4)?,
        start.with_query_directions(&oracle)?,
        learn(true)?,
        learn(false)?,
    ])
}

#[test]
fn sham_changes_only_the_bit_and_preserves_answer_counts() {
    let train = expand(&samples(1, 0..2), true);
    let real = fit_rows(&train, false);
    let sham = fit_rows(&train, true);
    assert_eq!(real.len(), 64 * 5);
    let mut answers = [[0; ANSWERS]; 2];
    for (i, (a, b)) in real.chunks_exact(5).zip(sham.chunks_exact(5)).enumerate() {
        assert_eq!(a[..4], b[..4]);
        let flip = (i / 2 % 2) != (i / 4 % 2);
        assert_eq!(a[4] ^ b[4], if flip { SYMBOLS } else { 0 });
        answers[0][a[4]] += 1;
        answers[1][b[4]] += 1;
    }
    assert_eq!(answers[0], answers[1]);
}

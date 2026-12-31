// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use std::ops::Range;

#[test]
fn partition_is_one_full_derivative_with_independently_reduced_query_credit() -> CausalLmResult<()>
{
    let ids = &IDS[..5];
    let bits = |g: &[f32]| g.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for lag in 0..2 {
        for layer in 0..2 {
            let wave = adapted(&model(lag), layer, false);
            let before = wave.checkpoint()?;
            let reference = wave.indexed_gradients(ids, 10, 7)?;
            for ends in [&[5][..], &[2, 5], &[1, 3, 4, 5], &[1, 2, 3, 4, 5]] {
                let p = wave.indexed_partition_gradients(ids, 10, 7, ends)?;
                assert_eq!(p.row_ends, ends);
                assert_eq!(p.full.contrast, reference.contrast);
                assert_eq!(p.full.target_tokens, reference.target_tokens);
                assert_eq!(p.full.atlas_volume, reference.atlas_volume);
                assert_eq!(
                    p.full.objective_loss.to_bits(),
                    reference.objective_loss.to_bits()
                );
                assert_eq!(
                    bits(p.full.geometry.data()),
                    bits(reference.geometry.data())
                );
                assert_eq!(bits(p.full.qkv.data()), bits(reference.qkv.data()));
                assert_eq!(p.span_geometry.len(), ends.len() * 6);
                let mut start = 0;
                for (&end, part) in ends.iter().zip(p.span_geometry.chunks_exact(6)) {
                    let one = wave.indexed_row_gradients(ids, 10, 7, start..end)?;
                    assert_eq!(bits(part), bits(one.geometry.data()));
                    start = end;
                }
            }
            for bad in [
                &[][..],
                &[0, 5],
                &[2, 2, 5],
                &[2, 1, 5],
                &[3, 4],
                &[usize::MAX],
            ] {
                assert!(wave.indexed_partition_gradients(ids, 10, 7, bad).is_err());
            }
            assert_eq!(wave.checkpoint()?, before);
        }
    }
    Ok(())
}

// The perturbation is local to the selected rows, unlike a committed step.
fn perturbed_loss(
    wave: &NativeCausalLmWaveAttention,
    ids: &[usize],
    rows: Range<usize>,
    lane: usize,
    delta: f32,
) -> CausalLmResult<f64> {
    let n = ids.len();
    let shape = [1, n];
    let mut alternate = wave.clone();
    alternate.weights.data_mut()[lane] += delta;
    let mut bias = wave.field(ids, shape)?.bias;
    let changed = alternate.field(ids, shape)?.bias;
    for h in 0..wave.head_count() {
        let span = (h * n + rows.start) * n..(h * n + rows.end) * n;
        bias.data_mut()[span.clone()].copy_from_slice(&changed.data()[span]);
    }
    let m = &wave.qkv.model;
    let layer = wave.qkv.layer;
    let prefix = m.forward_blocks(m.embed(ids, shape)?, shape, 0..layer)?;
    let hidden = m.routed_suffix(
        shape,
        layer,
        prefix,
        decoder::PairBias::Fixed(Some(bias.data())),
        None,
    )?;
    let logits = m.logits_from_hidden(hidden, shape, true)?;
    Ok((f64::from(logits.data()[7]) - f64::from(logits.data()[10]))
        .exp()
        .ln_1p())
}

#[test]
fn query_credit_matches_local_differences_without_changing_loss_or_qkv() -> CausalLmResult<()> {
    let ids = &IDS[..5];
    let epsilon = 0.01;
    for lag in 0..2 {
        for layer in 0..2 {
            let wave = adapted(&model(lag), layer, false);
            let before = wave.checkpoint()?;
            let full = wave.indexed_gradients(ids, 10, 7)?;
            let spans = [0..1, 1..3, 3..4, 4..5];
            let mut total = [0f64; 6];
            let mut historical = false;
            for rows in spans {
                let piece = wave.indexed_row_gradients(ids, 10, 7, rows.clone())?;
                assert_eq!(
                    piece.objective_loss.to_bits(),
                    full.objective_loss.to_bits()
                );
                assert_eq!(piece.contrast, full.contrast);
                assert_eq!(piece.atlas_volume, full.atlas_volume);
                assert_eq!(piece.qkv.data(), full.qkv.data());
                for (j, &g) in piece.geometry.data().iter().enumerate() {
                    if rows.end == 1 || (layer == 1 && rows.end < ids.len()) {
                        assert_eq!(g, 0.);
                    }
                    let f = |delta| perturbed_loss(&wave, ids, rows.clone(), j, delta);
                    let numeric = (f(epsilon)? - f(-epsilon)?) / (2. * f64::from(epsilon));
                    assert!(
                        (numeric - f64::from(g)).abs() < 5e-5 + 0.002 * numeric.abs(),
                        "lag={lag} layer={layer} rows={rows:?} lane={j} {numeric} vs {g}"
                    );
                    total[j] += f64::from(g);
                    historical |= rows.end < ids.len() && g != 0.;
                }
            }
            assert_eq!(historical, layer == 0);
            for (sum, &g) in total.into_iter().zip(full.geometry.data()) {
                assert!((sum - f64::from(g)).abs() < 1e-8);
            }
            assert_eq!(wave.checkpoint()?, before);
        }
    }
    Ok(())
}

#[test]
fn guarded_row_credit_cannot_bypass_the_whole_model_decision() -> CausalLmResult<()> {
    let edit = CausalLmWavePair {
        ids: &IDS[..5],
        target: 10,
        alternative: 7,
    };
    let hold = CausalLmWavePair {
        ids: &[3],
        target: 7,
        alternative: 10,
    };
    let strict = CausalLmWaveGuard::checked(&[0, 1], 64., 0., 0., 0.)?;
    let mut wave = adapted(&model(0), 0, false);
    let initial = wave.checkpoint()?;
    for (i, j) in [(0, 0), (3, 2), (1, 6), (0, usize::MAX)] {
        assert!(wave
            .step_guarded_indexed_rows(edit, hold, strict, i..j)
            .is_err());
    }
    assert!(wave.qkv.model.backward_head.get().is_none());
    assert!(NativeCausalLmWaveAttention::checked_credit_rows(5, Some(1), None).is_err());
    assert!(NativeCausalLmWaveAttention::checked_credit_rows(5, None, Some(1)).is_err());
    let blank = wave.step_guarded_indexed_rows(edit, hold, strict, 0..1)?;
    assert!(!blank.decision.accepted && blank.geometry_gradient == [0.; 6]);
    let conflict = CausalLmWavePair {
        ids: edit.ids,
        ..hold
    };
    let no = wave.step_guarded_indexed_rows(edit, conflict, strict, 1..5)?;
    assert!(no.decision.edit_improved && !no.decision.accepted);
    assert_eq!(no.decision.edit_gain, -no.decision.control_change);
    assert_eq!(wave.checkpoint()?, initial);

    let mut direct = wave.clone();
    let ordinary = direct.step_guarded_indexed(edit, hold, strict)?;
    let all = wave.step_guarded_indexed_rows(edit, hold, strict, 0..5)?;
    assert!(ordinary.accepted && all.decision.accepted);
    assert_eq!(
        serde_json::to_value(&all.decision)?,
        serde_json::to_value(&ordinary)?
    );
    assert_eq!(wave.checkpoint()?, direct.checkpoint()?);
    assert_eq!((all.row_start, all.row_end), (0, 5));
    assert_eq!(
        (all.decision.geometry_steps, all.decision.qkv_steps),
        (1, 0)
    );
    Ok(())
}

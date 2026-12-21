// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

fn zero_bias_model() -> CausalLmResult<NativeCausalLm> {
    let mut weights = parameters();
    weights.get_mut("h.0.attn.c_attn.bias").unwrap().1[..8].fill(0.);
    NativeCausalLm::from_gpt2_json(
        &serde_json::to_vec(&config())?,
        &archive(&weights),
        Default::default(),
    )
}

#[test]
fn frame_rotates_the_projection_and_preserves_a_trained_blend() -> CausalLmResult<()> {
    let m = zero_bias_model()?;
    let [a, b, c] = experts(&m);
    let a = a.with_score_basis(QueryScoreBasis::OddPoincarePast)?;
    let p = a
        .blend(&b, &c, P.to_vec())?
        .with_query_directions(&[1., 0., 0., -1.])?
        .with_value_alignment(QueryValueAlignment::Amplitude)?;
    let state = p.checkpoint()?;
    let frame = [0.6, -0.8, 0.8, 0.6, 0., 1., -1., 0.];
    let q = p.with_query_frame(&frame)?;
    assert_eq!(p.checkpoint()?, state);
    assert_eq!(q.feature_kind(), p.feature_kind());
    assert_eq!(q.parameters(), p.parameters());
    assert_eq!(q.query_directions().unwrap(), [0.6, 0.8, -1., 0.]);
    let old = a.qkv_weights()?;
    for (before, after) in p.experts().iter().zip(q.experts()) {
        let w = after.qkv_weights()?;
        for start in [0, 16] {
            for j in 0..4 {
                let v = &old[start + j..];
                close(
                    &[
                        w[start + j],
                        w[start + j + 4],
                        w[start + j + 8],
                        w[start + j + 12],
                    ],
                    &[
                        0.6 * v[0] - 0.8 * v[4],
                        0.8 * v[0] + 0.6 * v[4],
                        v[12],
                        -v[8],
                    ],
                );
            }
        }
        assert_eq!(&w[32..], &old[32..]);
        if before.uses_innovation_energy() {
            assert_eq!(before.parameters(), after.parameters());
        }
    }
    let (payload, pin) = q.checkpoint()?;
    assert_ne!(pin, state.1);
    let resumed = m.restore_query_blend(&payload, &pin)?;
    assert_eq!(resumed.checkpoint()?, (payload, pin));
    let before = p.forward(&X, [2, 5], false)?;
    let after = resumed.forward(&X, [2, 5], false)?;
    close(before.logits.data(), after.logits.data());
    close(&before.weights, &after.weights);
    let l = p.loss_gradients(&X, [2, 5], None)?;
    let r = resumed.loss_gradients(&X, [2, 5], None)?;
    close(&[l.loss], &[r.loss]);
    close(l.gradients(), r.gradients());
    Ok(())
}

#[test]
fn transport_is_two_sided_and_head_local_in_batch_and_cache() -> CausalLmResult<()> {
    let m = zero_bias_model()?;
    let [_, b, c] = experts(&m);
    let blend = b.blend(&b, &c, P.to_vec())?.with_query_axis(1)?;
    let frame = [0., -1., 1., 0., 1., 0., 0., -1.];
    let next = blend.with_query_frame(&frame)?;
    assert_eq!(next.query_directions().unwrap(), [-1., 0., 0., -1.]);
    let weights = [0., 1., 2., 3., 1., -3., 2., 0.];
    let moved = blend.transport_pair_binding(&weights, &frame)?;
    assert_eq!(moved, [3., -2., -1., 0., 1., 3., -2., 0.]);
    let inv = [0., 1., -1., 0., 1., 0., 0., -1.];
    assert_eq!(next.transport_pair_binding(&moved, &inv)?, weights);
    let pairs = [0, 2, 1, 3];
    let slots = [0, 1, 2];
    let (z, s, v, f) = blend.forward_pair_binding(&IDS, [2, 3], &pairs, slots)?;
    let (raw, t, u, g) = next.forward_pair_binding(&IDS, [2, 3], &pairs, slots)?;
    close(z.data(), raw.data());
    close(&s, &t);
    close(&v, &u);
    for ((a, b), ids) in f
        .chunks_exact(10)
        .zip(g.chunks_exact(10))
        .zip(IDS.chunks_exact(3))
    {
        close(
            b,
            &[
                -a[1], a[0], a[2], -a[3], -a[5], a[4], a[6], -a[7], a[8], a[9],
            ],
        );
        let ctx = next
            .prefill_pair(ids[..1].to_vec(), 4096)?
            .with_suffix(&ids[1..])?;
        close(&ctx.pair_binding_features(&pairs, slots)?, b);
    }
    let z1 = blend.binding_pair_logits(2, z.data(), &pairs, &f, &weights)?;
    let z2 = next.binding_pair_logits(2, raw.data(), &pairs, &g, &moved)?;
    close(&z1, &z2);
    Ok(())
}

#[test]
fn frames_refuse_non_isometries_or_unrepresentable_experts_and_biases() -> CausalLmResult<()> {
    let m = zero_bias_model()?;
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let swap = [0., 1., 1., 0., 1., 0., 0., 1.];
    assert!(p.with_query_frame(&swap).is_err());
    let sign = [-1., 0., 0., 1., 1., 0., 0., 1.];
    assert!(p.with_query_frame(&sign).is_ok());
    let q = b.blend(&b, &c, P.to_vec())?;
    let bad = [1., 0., 1., 0., 1., 0., 0., 1.];
    for frame in [&bad[..], &[f32::NAN; 8], &swap[..7], &[0.; 8]] {
        assert!(q.with_query_frame(frame).is_err());
        assert!(q.transport_pair_binding(&sign, frame).is_err());
    }
    assert!(q.transport_pair_binding(&[4.; 8], &swap).is_err());
    let [_, b, c] = experts(&gradient_model());
    let biased = b.blend(&b, &c, P.to_vec())?;
    assert!(biased.with_query_frame(&sign).is_err());
    Ok(())
}

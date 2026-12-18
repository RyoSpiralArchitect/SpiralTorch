// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use crate::causal_lm::QueryValueAlignment::{
    self, Additive, Amplitude, Competition, Magnitude, RadialEven, RadialOdd, Signed, Square,
};

#[test]
fn routed_pair_fit_keeps_rows_and_branches_separate() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let n = p.pair_mass_logit_count(1)?;
    let mut row = vec![0.; n];
    row[..4].copy_from_slice(&[2., 0., 1., -1.]);
    let pairs = [0, 1, 2, 3];
    let signals = [-0., -0.75, 0.4, -0.1];
    let z = row.repeat(4);
    let left = p.pair_scale_logits(1, &row, &pairs, [2., 0.5])?;
    let teacher = [row.clone(), left.clone(), row.clone(), left].concat();
    let scales = p.fit_routed_pair_scales(4, &z, &teacher, &pairs, &signals)?;
    assert_eq!(&scales[2..], &[1., 1.]);
    assert!((scales[0] - 2.).abs() < 1e-6 && (scales[1] - 0.5).abs() < 1e-6);
    close(
        &p.routed_pair_logits(4, &z, &pairs, &signals, scales)?,
        &teacher,
    );
    for bad in [&signals[..3], &[0.; 4], &[f32::NAN, -1., 1., 0.], &[-1.; 4]] {
        assert!(p
            .fit_routed_pair_scales(4, &z, &teacher, &pairs, bad)
            .is_err());
    }
    assert!(p
        .routed_pair_logits(1, &row, &pairs, &[f32::INFINITY], scales)
        .is_err());
    for bad in [4.1, -0.01, f64::NAN] {
        assert!(p
            .routed_pair_logits(1, &row, &pairs, &[-1.], [1., 1., 1., bad])
            .is_err());
    }
    Ok(())
}

#[test]
fn pair_signal_uses_last_query_per_batch_and_refreshes_on_forks() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, [0., 1., 0., 0., 0., 0.].repeat(2))?;
    let dirs = p.with_query_directions(&[1., 0., 0., 1.])?;
    for blend in [
        p.clone(),
        p.with_key_tilt(),
        p.with_query_axis(1)?,
        dirs.with_value_alignment(Amplitude)?,
    ] {
        let standard = blend.forward(&IDS, [2, 3], true)?;
        let (raw, signals) = blend.forward_pair_rows(&IDS, [2, 3])?;
        assert_eq!(raw.data(), standard.logits.data());
        assert_eq!(signals.len(), 2);
        for (i, prompt) in IDS.chunks_exact(3).enumerate() {
            // Only expert 0 has slope 1. Its log odds against expert 1 recover
            // the first feature independently of the selector's feature layout.
            let expected = (0..2)
                .map(|h| {
                    let j = ((i * 2 + h) * 3 + 2) * 3;
                    (standard.weights[j] / standard.weights[j + 1]).ln()
                })
                .sum::<f32>()
                * 0.5;
            assert!((signals[i] - expected).abs() < 1e-6);
            let ordinary = blend.prefill(prompt.to_vec(), 4096)?;
            assert_eq!(ordinary.pair_signal(), None);
            let budget = ordinary.cache_values() + 1;
            assert!(blend.prefill_pair(prompt.to_vec(), budget - 1).is_err());
            let short = blend.prefill_pair(prompt[..1].to_vec(), budget - 1)?;
            assert!(short.with_suffix(&prompt[1..]).is_err());
            let root = blend.prefill_pair(prompt[..1].to_vec(), budget)?;
            let first = root.pair_signal();
            let fork = root.with_suffix(&prompt[1..])?;
            let full = blend.prefill_pair(prompt.to_vec(), budget)?;
            assert_eq!(first, root.pair_signal());
            assert_eq!(fork.cache_values(), budget);
            close(fork.logit_values(), ordinary.logit_values());
            assert!((full.pair_signal().unwrap() - signals[i]).abs() < 1e-6);
            assert!((fork.pair_signal().unwrap() - signals[i]).abs() < 1e-6);
        }
    }
    Ok(())
}

#[test]
fn fit_pair_scales_separates_conditional_targets_and_ties_the_control() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let n = p.pair_mass_logit_count(1)?;
    let mut z = vec![0.; n * 2];
    z[..4].copy_from_slice(&[2., 0., 1., -1.]);
    z[n..n + 4].copy_from_slice(&[-1., 2., 3., 1.]);
    let pairs = [0, 1, 2, 3];
    let teacher = p.pair_scale_logits(2, &z, &pairs, [2., 0.5])?;
    let fitted = p.fit_pair_scales(2, &z, &teacher, &pairs, false)?;
    assert!((fitted[0] - 2.).abs() < 1e-6 && (fitted[1] - 0.5).abs() < 1e-6);
    let tied = p.fit_pair_scales(2, &z, &teacher, &pairs, true)?;
    assert_eq!(tied[0], tied[1]);
    assert!((0.5..2.).contains(&tied[0]));
    let [joint, g, h] = p.pair_scale_gradients(2, &z, &teacher, &pairs, tied)?;
    assert!((g + h).abs() < 1e-6 && joint > 1e-4);
    assert!(p.pair_scale_gradients(2, &z, &teacher, &pairs, fitted)?[0] < 1e-7);
    assert_eq!(p.fit_pair_scales(2, &z, &z, &pairs, false)?, [1.; 2]);
    assert!(p
        .fit_pair_scales(2, &z, &teacher[1..], &pairs, false)
        .is_err());
    assert!(p
        .fit_pair_scales(2, &z, &teacher, &[0, 1, 2, 0], false)
        .is_err());
    let mut invalid = teacher;
    invalid[n] = f32::NAN;
    assert!(p.fit_pair_scales(2, &z, &invalid, &pairs, true).is_err());
    Ok(())
}

#[test]
fn narrow_pair_scale_and_unrepresentable_pair_mass() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let mut z = vec![0.; p.pair_mass_logit_count(1)?];
    let mut teacher = z.clone();
    z[1] = -2f32.powi(34);
    teacher[1] = -8.;
    let scale = p.fit_pair_scales(1, &z, &teacher, &[0, 1], false)?;
    assert!((scale[1] * 2f64.powi(34) - 8.).abs() < 1e-7);
    z.fill(0.);
    teacher[0] = 2f32.powi(30);
    teacher[1] = 0.;
    teacher[2] = teacher[0];
    assert!(p.pair_mass_logits(&teacher, &z, &[0, 1]).is_err());
    Ok(())
}

#[test]
fn radial_odd_checkpoint_bound_counts_four_features_per_head() -> CausalLmResult<()> {
    for (limit, fits) in [(159, false), (160, true)] {
        let mut m = gradient_model();
        // 8 tokens * (3 replay states * 4 channels + 2 heads * 4 features).
        m.limits.max_training_checkpoint_elements = limit;
        let [a, b, c] = experts(&m);
        let p = a
            .blend(&b, &c, P.to_vec())?
            .with_query_directions(&[0.6, 0.8, -0.8, 0.6])?
            .with_value_alignment(RadialOdd)?;
        assert_eq!(p.loss_input_count([2, 5], false).is_ok(), fits);
        assert_eq!(p.paired_loss_input_count([2, 5], 0.5).is_ok(), fits);
        assert_eq!(p.distill_input_counts([2, 4]).is_ok(), fits);
    }
    Ok(())
}

#[test]
fn fit_pair_scales_respects_background_and_flat_axes() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let n = p.pair_mass_logit_count(1)?;
    let mut z = vec![0.; 2 * n];
    z[0] = 1.;
    z[n] = 1.;
    let mut teacher = z.clone();
    teacher[0] = 2.;
    teacher[n] = -2.;
    teacher[n + 2] = 100.;
    // The second row assigns negligible mass to either candidate.
    let fitted = p.fit_pair_scales(2, &z, &teacher, &[0, 1], false)?;
    assert_eq!(fitted[0], 1.);
    assert!((fitted[1] - 2.).abs() < 1e-6);
    teacher[0] = -1.;
    assert_eq!(
        p.fit_pair_scales(2, &z, &teacher, &[0, 1], false)?,
        [1., 0.]
    );
    teacher[0] = 8.;
    assert_eq!(
        p.fit_pair_scales(2, &z, &teacher, &[0, 1], false)?,
        [1., 4.]
    );
    z.fill(0.);
    assert_eq!(
        p.fit_pair_scales(2, &z, &teacher, &[0, 1, 2, 3], false)?,
        [1., 1.]
    );
    Ok(())
}

#[test]
fn pair_scales_reject_unrepresentable_mass_changes() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let mut x = vec![0.; p.pair_mass_logit_count(1)?];
    let pairs = [0, 1, 2, 3];
    for sign in [-1., 1.] {
        let peak = sign * 2_f32.powi(30);
        x.fill(peak - 1024.);
        for i in [0, 2, 4] {
            x[i] = peak;
        }
        assert_eq!(p.pair_scale_logits(1, &x, &pairs, [1., 1.])?, x);
        assert!(p.pair_scale_logits(1, &x, &pairs, [1., 0.]).is_err());
        assert!(p.pair_scale_gradients(1, &x, &x, &pairs, [1., 0.]).is_err());
    }
    Ok(())
}

#[test]
fn pair_scales_preserve_union_and_differentiate_both_axes() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let cols = p.pair_mass_logit_count(1)?;
    let mut x = vec![0.25; 2 * cols];
    x[..4].copy_from_slice(&[1., -2., 0.5, 0.]);
    x[cols..cols + 4].copy_from_slice(&[-1., 3., 1., -2.]);
    let pairs = [0, 1, 2, 3];
    let scales = [0.6, 1.3];
    assert_eq!(p.pair_scale_logits(2, &x, &pairs, [1., 1.])?, x);
    let y = p.pair_scale_logits(2, &x, &pairs, scales)?;
    let log_mass = |s: &[f32]| s.iter().map(|&v| f64::from(v).exp()).sum::<f64>().ln();
    for (before, after) in x.chunks_exact(cols).zip(y.chunks_exact(cols)) {
        assert_eq!(&before[4..], &after[4..]);
        assert!((log_mass(&before[..4]) - log_mass(&after[..4])).abs() < 1e-6);
        let gap = |r: &[f32]| log_mass(&r[..2]) - log_mass(&r[2..4]);
        assert!((gap(after) - scales[0] * gap(before)).abs() < 1e-6);
        for i in [0, 2] {
            assert!(
                (f64::from(after[i] - after[i + 1])
                    - scales[1] * f64::from(before[i] - before[i + 1]))
                .abs()
                    < 1e-6
            );
        }
    }
    assert_eq!(p.pair_scale_gradients(2, &x, &y, &pairs, scales)?, [0.; 3]);
    let teacher = p.pair_scale_logits(2, &x, &pairs, [1.4, 0.7])?;
    let evaluate = |s| p.pair_scale_gradients(2, &x, &teacher, &pairs, s);
    let g = evaluate(scales)?;
    assert!(g[0] > 0. && g[1] < 0. && g[2] > 0.);
    for axis in 0..2 {
        let eps = 0.002;
        let mut hi = scales;
        let mut lo = scales;
        hi[axis] += eps;
        lo[axis] -= eps;
        let fd = (evaluate(hi)?[0] - evaluate(lo)?[0]) / (2. * eps);
        assert!((fd - g[axis + 1]).abs() < 2e-5, "{fd} vs {g:?}");
    }
    let next = [scales[0] - 0.1 * g[1], scales[1] - 0.1 * g[2]];
    assert!(evaluate(next)?[0] < g[0]);
    let flat = p.pair_scale_logits(2, &x, &pairs, [0., 0.])?;
    assert!(flat
        .chunks_exact(cols)
        .all(|r| r[..4].iter().all(|v| *v == r[0])));
    assert!(evaluate([f64::NAN, 1.]).is_err());
    assert!(evaluate([1., -0.1]).is_err());
    assert!(p.pair_scale_logits(2, &x, &[0, 1, 0, 2], scales).is_err());
    assert!(p
        .pair_scale_gradients(2, &x, &teacher[1..], &pairs, scales)
        .is_err());
    assert!(p.pair_scale_logits(2, &x[1..], &pairs, scales).is_err());
    Ok(())
}

#[test]
fn ordered_pair_mass_matches_two_independent_reads() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let cols = p.pair_mass_logit_count(1)?;
    let x: Vec<_> = (0..2 * cols).map(|i| ((i * 3) % 7) as f32).collect();
    let y: Vec<_> = x.iter().rev().copied().collect();
    let parent = vec![1.; 2 * cols];
    let left = [0, 1, 2, 3];
    let right = [0, 2, 1, 3];
    let both = p.compose_pair_mass_logits(2, &parent, &x, &left, &y, &right)?;
    assert_ne!(
        both,
        p.compose_pair_mass_logits(2, &parent, &y, &right, &x, &left)?
    );
    for i in 0..2 {
        let range = i * cols..(i + 1) * cols;
        let mid = p.pair_mass_logits(&parent[range.clone()], &x[range.clone()], &left)?;
        let want = p.pair_mass_logits(&mid, &y[range.clone()], &right)?;
        assert_eq!(&both[range], want);
    }
    assert!(p
        .compose_pair_mass_logits(1, &parent, &x, &left, &y, &right)
        .is_err());
    assert!(p
        .compose_pair_mass_logits(2, &parent, &x, &left, &y, &[0, 0])
        .is_err());
    assert!(p
        .compose_pair_mass_logits(2, &parent, &x, &left, &y[1..], &right)
        .is_err());
    Ok(())
}

#[test]
fn distillation_uses_last_prompt_and_mean_kl() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let shape = [2, 3];
    let z = p.forward(&IDS, shape, true)?.logits;
    let identical = p.distill_loss_gradients(&IDS, shape, z.data())?;
    assert_eq!(identical.loss, 0.);
    assert!(identical.gradients().iter().all(|&g| g == 0.));
    let teacher: Vec<_> = z
        .data()
        .iter()
        .enumerate()
        .map(|(i, &x)| x + ((i * 5) % 7) as f32)
        .collect();
    let loss = p.distill_loss_gradients(&IDS, shape, &teacher)?;
    assert_eq!(loss.target_tokens, 2);
    assert!(loss.loss > 0. && loss.gradients().iter().any(|g| g.abs() > 1e-6));
    let singles = IDS
        .chunks_exact(3)
        .zip(teacher.chunks_exact(teacher.len() / 2))
        .map(|(row, t)| p.distill_loss_gradients(row, [1, 3], t))
        .collect::<CausalLmResult<Vec<_>>>()?;
    assert!((loss.loss - (singles[0].loss + singles[1].loss) * 0.5).abs() < 1e-6);
    for i in 0..P.len() {
        let score = |delta: f32| -> CausalLmResult<f32> {
            let mut q = P;
            q[i] += delta;
            Ok(a.blend(&b, &c, q.to_vec())?
                .distill_loss_gradients(&IDS, shape, &teacher)?
                .loss)
        };
        let diff = (score(0.01)? - score(-0.01)?) / 0.02;
        assert!((diff - loss.gradients()[i]).abs() < 5e-5);
        let expected = (singles[0].gradients()[i] + singles[1].gradients()[i]) * 0.5;
        assert!((expected - loss.gradients()[i]).abs() < 1e-6);
    }
    assert!(p
        .distill_loss_gradients(&IDS, shape, &teacher[1..])
        .is_err());
    assert!(p
        .distill_loss_gradients(&IDS, shape, &vec![f32::NAN; teacher.len()])
        .is_err());
    assert!(p
        .distill_loss_gradients(&IDS[..5], shape, &teacher)
        .is_err());
    assert!(p.distill_input_counts([usize::MAX, 1]).is_err());
    Ok(())
}

#[test]
fn pair_mass_backpropagates_through_the_decoder() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let policy = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 6, 1, 7];
    let prior = vec![0.; policy.pair_mass_logit_count(2)?];
    let one = &prior[..prior.len() / 2];
    assert_eq!(policy.pair_mass_logits(one, one, &pairs)?, one);
    assert!(policy.pair_mass_logits(&prior, &prior, &pairs).is_err());
    assert!(policy.pair_mass_logits(one, &prior, &pairs).is_err());
    assert!(policy.pair_mass_logits(&prior, one, &pairs).is_err());
    let loss = policy.paired_mass_loss_gradients(&X, [2, 5], 0.5, &prior, &pairs)?;
    assert!(loss.gradients().iter().any(|g| g.abs() > 1e-7));
    for i in 0..P.len() {
        let score = |delta: f32| -> CausalLmResult<f32> {
            let mut p = P;
            p[i] += delta;
            Ok(a.blend(&b, &c, p.to_vec())?
                .paired_mass_loss_gradients(&X, [2, 5], 0.5, &prior, &pairs)?
                .loss)
        };
        let diff = (score(0.01)? - score(-0.01)?) / 0.02;
        assert!((diff - loss.gradients()[i]).abs() < 5e-5);
    }
    assert!(policy
        .paired_mass_loss_gradients(&X, [2, 5], 0.5, &prior[1..], &pairs)
        .is_err());
    Ok(())
}

#[test]
fn aligned_cache_checkpoint_and_residual_identity() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let radial = a.blend(&b, &c, P.to_vec())?;
    let base = radial.with_query_directions(&[0.6, 0.8, -0.8, 0.6])?;
    let words = base.prefill(IDS.to_vec(), 4096)?.cache_values();
    assert!(radial.with_value_alignment(Signed).is_err());
    assert!(base.without_value_alignment().is_err());
    assert!(QueryValueAlignment::parse("direction").is_err());
    for (mode, tag, stride) in [
        (Signed, b"STQBLD09", 4),
        (Magnitude, b"STQBLD10", 4),
        (Additive, b"STQBLD11", 3),
        (Amplitude, b"STQBLD12", 4),
        (Competition, b"STQBLD13", 4),
        (Square, b"STQBLD14", 4),
        (RadialOdd, b"STQBLD15", 5),
        (RadialEven, b"STQBLD16", 5),
    ] {
        let with = base.with_value_alignment(mode)?;
        assert_eq!(
            with.without_value_alignment()?.checkpoint()?,
            base.checkpoint()?
        );
        assert_eq!(
            with.forward(&IDS, [1, 6], true)?.weights,
            base.forward(&IDS, [1, 6], true)?.weights
        );
        assert_eq!(with.with_key_tilt().checkpoint()?, with.checkpoint()?);
        assert!(with.without_key_residual().is_err());
        assert!(with.without_quadratic_residual().is_err());
        assert!(with.with_value_alignment(mode).is_err());
        assert!(!with.uses_key_tilt());
        let loss = with.paired_loss_gradients(&X, [2, 5], 0.5)?;
        assert!(loss.step_key_residual_at_distance(0.1).is_err());
        assert!(loss.step_quadratic_residual_at_distance(0.1).is_err());
        let trained = loss.step_at_distance(0.125, false)?;
        let (ck, pin) = trained.checkpoint()?;
        assert!(ck.starts_with(tag));
        let restore = m.restore_query_blend(&ck, &pin)?;
        assert_eq!(restore.checkpoint()?, (ck.clone(), pin));
        let malformed = &ck[..ck.len() - 4];
        let bad_pin = format!("sha256:{:x}", Sha256::digest(malformed));
        assert!(m.restore_query_blend(malformed, &bad_pin).is_err());
        let total = words + 6 * (stride - 2);
        assert!(restore.prefill(IDS.to_vec(), total - 1).is_err());
        let full = restore.forward(&IDS, [1, 6], true)?;
        for end in [1, 3, 5] {
            let branch = restore
                .prefill(IDS[..end].to_vec(), total)?
                .with_suffix(&IDS[end..])?;
            assert_eq!(branch.cache_values(), total);
            close(branch.logit_values(), full.logits.data());
            let early = restore.forward(&IDS[..end], [1, end], true)?;
            for h in 0..2 {
                assert_eq!(
                    &early.weights[h * end * 3..(h + 1) * end * 3],
                    &full.weights[h * 18..h * 18 + end * 3]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn value_columns_receive_the_paired_derivative() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let base = a
        .blend(&b, &c, P.to_vec())?
        .with_query_directions(&[0.6, 0.8, -0.8, 0.6])?;
    for mode in [
        Signed,
        Magnitude,
        Additive,
        Amplitude,
        Competition,
        Square,
        RadialOdd,
        RadialEven,
    ] {
        let blend = base.with_value_alignment(mode)?;
        let stride = blend.parameters().len() / 6;
        let loss = blend.paired_loss_gradients(&X, [2, 5], 0.5)?;
        let (ck, _) = blend.checkpoint()?;
        for j in 2..stride {
            assert!(loss
                .gradients()
                .iter()
                .skip(j)
                .step_by(stride)
                .any(|v| v.abs() > 1e-8));
            for i in (j..6 * stride).step_by(stride) {
                let score = |x: f32| -> CausalLmResult<f32> {
                    let mut bytes = ck.clone();
                    let offset = ck.len() - 4 * (6 * stride - i);
                    bytes[offset..offset + 4].copy_from_slice(&x.to_le_bytes());
                    let pin = format!("sha256:{:x}", Sha256::digest(&bytes));
                    Ok(m.restore_query_blend(&bytes, &pin)?
                        .paired_loss_gradients(&X, [2, 5], 0.5)?
                        .loss)
                };
                let diff = (score(0.01)? - score(-0.01)?) / 0.02;
                assert!((diff - loss.gradients()[i]).abs() < 5e-5);
            }
        }
        let teacher = blend.expert_contrast_gradients(&X.repeat(2), [4, 5], 0.5, 0.5)?;
        assert_eq!(teacher.gradients().len(), 6 * stride);
        assert_eq!(teacher.feature_gram().len(), 2 * stride * stride);
        if matches!(mode, RadialOdd | RadialEven) {
            let gram = loss.feature_gram();
            assert_eq!(loss.feature_mean_squares().len(), 8);
            for head in 0..2 {
                assert_eq!(
                    gram[25 * head + 24],
                    loss.feature_mean_squares()[4 * head + 3]
                );
            }
            loss.step_gram_at_distance(0.125, 1e-3)?;
            loss.step_slope_rms_at_distance(0.125, 1e-3)?;
            teacher.step_gram_at_distance(0.125, 1e-3)?;
        }
    }
    Ok(())
}

#[test]
fn amplitude_interaction_only_step_preserves_the_trained_parent() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let basis = a
        .blend(&b, &c, P.to_vec())?
        .with_query_directions(&[0.6, 0.8, -0.8, 0.6])?;
    let parent = basis
        .with_value_alignment(Amplitude)?
        .paired_loss_gradients(&X, [2, 5], 0.5)?
        .step_at_distance(0.125, false)?;
    let pin = parent.checkpoint()?;
    assert!(parent.without_amplitude_interaction().is_err());
    assert!(parent
        .paired_loss_gradients(&X, [2, 5], 0.5)?
        .step_amplitude_interaction_at_distance(0.125)
        .is_err());
    for magnitude in [false, true] {
        let start = parent.with_amplitude_interaction(magnitude)?;
        assert!(start.with_amplitude_interaction(magnitude).is_err());
        assert!(start.with_amplitude_proxy(1., -8.).is_err());
        assert_eq!(start.without_amplitude_interaction()?.checkpoint()?, pin);
        assert_eq!(
            start.forward(&IDS, [1, 6], true)?.weights,
            parent.forward(&IDS, [1, 6], true)?.weights
        );
        let next = start
            .paired_loss_gradients(&X, [2, 5], 0.5)?
            .step_amplitude_interaction_at_distance(0.125)?;
        let length = next
            .parameters()
            .chunks_exact(5)
            .map(|p| p[4] * p[4])
            .sum::<f32>()
            .sqrt();
        assert!((length - 0.125).abs() < 1e-6);
        assert_eq!(next.without_amplitude_interaction()?.checkpoint()?, pin);
    }
    assert_eq!(parent.checkpoint()?, pin);
    Ok(())
}

#[test]
fn amplitude_proxy_folds_every_row_without_mutating_the_parent() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let base = a
        .blend(&b, &c, P.to_vec())?
        .with_query_directions(&[0.6, 0.8, -0.8, 0.6])?;
    assert!(base.with_amplitude_proxy(1., -8.).is_err());
    let trained = base
        .with_value_alignment(Amplitude)?
        .paired_loss_gradients(&X, [2, 5], 0.5)?
        .step_at_distance(0.125, false)?;
    let parent = trained.checkpoint()?;
    let proxy = trained.with_amplitude_proxy(1., -8.)?;
    assert_eq!(proxy.query_directions(), trained.query_directions());
    assert_eq!(proxy.feature_kind(), "query_value_square");
    for (p, q) in trained
        .parameters()
        .chunks_exact(4)
        .zip(proxy.parameters().chunks_exact(4))
    {
        assert_eq!(q, [p[0] + p[3], p[1], p[2], -8. * p[3]]);
    }
    assert!(proxy.with_amplitude_proxy(1., -8.).is_err());
    assert!(trained.with_amplitude_proxy(f32::NAN, 1.).is_err());
    assert!(trained.with_amplitude_proxy(0., f32::INFINITY).is_err());
    assert_eq!(parent, trained.checkpoint()?);
    let (bytes, pin) = proxy.checkpoint()?;
    assert_eq!(
        m.restore_query_blend(&bytes, &pin)?.parameters(),
        proxy.parameters()
    );
    Ok(())
}

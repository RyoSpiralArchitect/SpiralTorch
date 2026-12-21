// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn soft_binding_router_matches_replicated_targets_and_checks_both_tokens() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    // Deliberately noncontiguous, reversed token IDs.
    let pairs = [7, 1, 9, 0];
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(2);
    let mut row = [0.; 11];
    row[9] = 3f32.ln();
    row[0] = row[9];
    let z = row.repeat(2);
    let r = 3f64.ln() / 4.;
    let curves = [[r, -r, 3. * r]; 2];
    let axes = [Some(&[0.; 2][..]), Some(&[1.; 2][..])];
    let soft = |y: &[usize], alt: &[usize], p_alt: &[f64], route: &[f64]| {
        p.fit_soft_pair_binding_router(2, &z, y, alt, p_alt, &pairs, &f, &w, curves, axes, route)
    };
    let full_axes = [Some(&[0.; 6][..]), Some(&[1.; 6][..])];
    let y = [7, 1];
    let alt = [9, 0];
    for route in [[0., 1.], [0.12, 0.93], [0.25, 0.25]] {
        let hard = p.fit_pair_binding_router(
            6,
            &z.repeat(3),
            &[7, 1, 9, 1, 9, 0],
            &pairs,
            &f.repeat(3),
            &w,
            curves,
            full_axes,
            &route.repeat(3),
        )?;
        let fit = soft(&y, &alt, &[2. / 3., 1. / 3.], &route)?;
        let reverse = soft(&alt, &y, &[1. / 3., 2. / 3.], &route)?;
        for i in 0..2 {
            assert!((fit[i] - hard[i]).abs() < 1e-8);
            assert!((fit[i] - reverse[i]).abs() < 1e-8);
        }
    }
    let route = [0., 1.];
    let hard =
        |ids: &[usize]| p.fit_pair_binding_router(2, &z, ids, &pairs, &f, &w, curves, axes, &route);
    assert_eq!(soft(&y, &alt, &[0., 1.], &route)?, hard(&[7, 0])?);
    assert_eq!(soft(&y, &[1, 7], &[0.43, 0.79], &route)?, hard(&y)?);
    // A non-dyadic target need not be rounded to a small integer count.
    let q = 0.41;
    let fit = soft(&y, &alt, &[q, 1. - q], &route)?;
    let expected = 0.5 + ((1. - q) / q).ln() / (2. * 3f64.ln());
    assert!((fit[0] - expected).abs() < 1e-7 && (fit[1] + expected - 1.).abs() < 1e-7);
    for bad in [f64::NAN, f64::INFINITY, -1e-10, 1.01] {
        assert!(soft(&y, &alt, &[0., bad], &route).is_err());
    }
    assert!(soft(&y, &[8, 0], &[0.; 2], &route).is_err());
    assert!(soft(&[7, 4], &alt, &[1.; 2], &route).is_err());
    assert!(soft(&y, &alt[..1], &[0.; 2], &route).is_err());
    assert!(soft(&y, &alt, &[0.], &route).is_err());
    assert!(soft(&y, &alt, &[0.; 2], &[]).is_err());
    Ok(())
}

#[test]
fn input_transport_does_not_complete_unseen_directions() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [7, 1, 9, 0, 3, 5];
    let f = [1., 0., 0., 0., 0., -1., 0., 0., 1., -1., 0.];
    let fit = |slots: &[usize], features: &[f32]| {
        p.fit_binding_input_transport(slots.len() / 2, &pairs, slots, features)
    };
    let learned = fit(&[2, 4], &f)?;
    assert_eq!(learned.rank(), 1);
    assert_eq!(learned.pairs(), pairs);
    let mut negative = f;
    for v in &mut negative[8..] {
        *v = -*v;
    }
    let mut partial = f;
    partial[8..].copy_from_slice(&[-1., 0., 1.]);
    let mut unseen = f;
    unseen[8..].copy_from_slice(&[0.5, 0.5, -1.]);
    let batch = [f, negative, partial, unseen, negative].concat();
    let ids = [2, 4, 2, 4, 2, 4, 2, 4, 4, 4];
    let scores = learned.alignments(5, &ids, &batch)?;
    for (s, want) in scores.iter().zip([1., -1., -0.5, 0., 0.]) {
        assert!((s - want).abs() < 1e-6);
    }
    assert_eq!(
        learned.orient_features(5, &ids, &batch, 0.75)?,
        [f, f, partial, unseen, negative].concat()
    );
    assert_eq!(learned.orient_features(5, &ids, &batch, 1.)?, batch);
    assert_eq!(
        learned.orient_features(1, &ids[..2], &partial, -scores[2])?,
        partial
    );
    assert_eq!(learned.orient_features(1, &[4, 2], &f, 0.75)?, negative);
    assert!(fit(&[2, 2], &f).is_err());
    assert!(fit(&[2, 4, 2, 4], &[f, negative].concat()).is_err());
    assert!(fit(&[2, 4], &[0.; 11]).is_err());
    assert!(fit(&[2, 4], &f[..10]).is_err());
    assert!(learned.alignments(1, &[2, 11], &f).is_err());
    assert!(learned.alignments(1, &[2, 4], &[f32::NAN; 11]).is_err());
    for t in [-0.001, 1.001, f64::INFINITY, f64::NAN] {
        assert!(learned.orient_features(1, &[2, 4], &f, t).is_err());
    }
    Ok(())
}

#[test]
fn input_alignment_tracks_slot_order_and_ignores_common_support() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [7, 1, 9, 0, 3, 5];
    let f = [0., 0., 0., 0., 0., 0., 0., 0., 0.25, -0.5, 0.];
    let input = m.token.data();
    let head = m.head.as_slice();
    let dot = |id: usize| {
        (0..4)
            .map(|j| {
                let d = f64::from(input[8 + j]) - f64::from(input[16 + j]);
                d * f64::from(head[id * 4 + j])
            })
            .sum::<f64>()
    };
    // Independent cosine via all pairwise differences instead of centering.
    let x = [dot(7) + dot(1), dot(9) + dot(0), dot(3) + dot(5)];
    let mut xx = 0.;
    let mut xy = 0.;
    let mut yy = 0.;
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let u = x[i] - x[j];
        let v = f64::from(f[8 + i] - f[8 + j]);
        xx += u * u;
        xy += u * v;
        yy += v * v;
    }
    let expected = xy / (xx * yy).sqrt();
    assert!(expected.abs() > 0.001);
    let mut shifted = f;
    shifted[8..].copy_from_slice(&[0.75, 0., 0.5]);
    let mut constant = f;
    constant[8..].fill(0.1);
    let batch = [f, shifted, f.map(|v| -v), f, constant].concat();
    let scores = p.binding_input_alignments(5, &pairs, &[2, 4, 4, 2, 4, 2, 2, 2, 2, 4], &batch)?;
    for (actual, want) in scores.iter().zip([expected, -expected, expected, 0., 0.]) {
        assert!((actual - want).abs() < 1e-12);
    }
    assert_eq!(
        p.binding_input_alignments(1, &pairs[..2], &[2, 4], &f[..9])?,
        [0.]
    );
    for ids in [&[2][..], &[2, 11], &[2, 4, 0]] {
        assert!(p.binding_input_alignments(1, &pairs, ids, &f).is_err());
    }
    assert!(p
        .binding_input_alignments(1, &[1, 2, 3, 1, 7, 9], &[2, 4], &f)
        .is_err());
    assert!(p
        .binding_input_alignments(1, &pairs, &[2, 4], &f[1..])
        .is_err());
    assert!(p.binding_input_alignments(0, &pairs, &[], &[]).is_err());
    Ok(())
}

#[test]
fn item_spread_is_local_and_ignores_orientation_and_common_shifts() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [7, 1, 9, 0, 3, 5];
    let mut features = Vec::new();
    for support in [
        [0.25, 0.25, 0.25],
        [0.25, 1., 0.5],
        [-0.5, 0.25, -0.25],
        [-0.25, 0.5, 0.25],
        [1., 0., -1.],
    ] {
        features.extend([1., 0., 0., 0., 0., -1., 0., 0.]);
        features.extend(support);
    }
    let spread = p.binding_item_spreads(5, &pairs, &features)?;
    assert_eq!(spread, [0., 0.375, 0.375, 0.375, 1.]);
    for (row, &s) in features.chunks_exact(11).zip(&spread) {
        assert_eq!(p.binding_item_spreads(1, &pairs, row)?, [s]);
        assert_eq!(p.binding_item_spreads(1, &pairs[..2], &row[..9])?, [0.]);
    }
    assert!(p.binding_item_spreads(0, &pairs, &[]).is_err());
    assert!(p.binding_item_spreads(5, &pairs, &features[1..]).is_err());
    for ids in [[7, 1, 9, 0, 3, 7], [7, 1, 9, 0, 3, 11]] {
        assert!(p.binding_item_spreads(5, &ids, &features).is_err());
    }
    for (i, v) in [(1, 1.), (5, f32::NAN), (8, -1.01), (10, f32::INFINITY)] {
        let mut bad = features.clone();
        bad[i] = v;
        assert!(p.binding_item_spreads(5, &pairs, &bad).is_err());
    }
    Ok(())
}

#[test]
fn item_spread_can_route_from_a_weak_to_a_strong_profile() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [7, 1, 9, 0];
    let mut f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(2);
    f[8] = 0.5;
    f[9] = -0.5;
    let s = p.binding_item_spreads(2, &pairs, &f)?;
    assert_eq!(s, [0.5, 1.]);
    let mut row = [0.; 11];
    row[9] = 3f32.ln();
    row[0] = row[9];
    let r = 3f64.ln() / 4.;
    // At support +/-s the post-binding odds are 3^(s(1-s+2su)-1).
    let prob =
        [(0.5, 0.8), (1., 0.2)].map(|(s, u)| 1. / (1. + 3f64.powf(s * (1. - s + 2. * s * u) - 1.)));
    let [low, high, gain] = p.fit_soft_pair_binding_signed_path(
        2,
        &row.repeat(2),
        &[7; 2],
        &[0; 2],
        &prob,
        &pairs,
        &f,
        &[0., 2., 0., 0., 0., 0., 0., 0.],
        [[r, -r, 3. * r]; 2],
        [Some(&[0.; 2]), Some(&[1.; 2])],
        &[0.; 2],
        &[1.; 2],
        &s,
        [0.5, 1.],
    )?;
    assert!((low - 0.8).abs() < 1e-6 && (high - 0.2).abs() < 1e-6 && gain > 0.);
    Ok(())
}

#[test]
fn binding_lift_leaves_the_frozen_interval_and_preserves_unexposed_rows() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [7, 1, 9, 0];
    let mut row = [0.; 11];
    row[9] = 3f32.ln();
    row[0] = row[9];
    let z = row.repeat(3);
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 0.5, -0.5].repeat(3);
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let route = [0.25, 0.5, 1.];
    let x = [0.; 3];
    let y = [1.; 3];
    let axes = [Some(x.as_slice()), Some(y.as_slice())];
    let r = 3f64.ln() / 4.;
    let curves = [[r, -r, 3. * r]; 2];
    let exposure = [0., 1., 0.5];
    // At +/-0.5 the base gain is (0.5 + route) * r; even 1.5r loses.
    let prob: Vec<_> = route
        .iter()
        .zip(exposure)
        .map(|(&u, e)| {
            let g = (0.5 + u) * r;
            1. / (1. + (2. * (g + 0.4 * e * (1. - g)) - f64::from(row[9])).exp())
        })
        .collect();
    let fit = |exposure: &[f64], prob: &[f64]| {
        p.fit_soft_pair_binding_lift(
            3, &z, &[7; 3], &[0; 3], prob, &pairs, &f, &w, curves, axes, &route, exposure,
        )
    };
    let [fraction, gain] = fit(&exposure, &prob)?;
    assert!((fraction - 0.4).abs() < 1e-6 && gain > 0.);
    assert_eq!(fit(&[0.; 3], &prob)?, [0.; 2]);
    assert_eq!(fit(&exposure, &[1.; 3])?, [0.; 2]);
    assert_eq!(fit(&exposure, &[0.; 3])?[0], 1.);
    let read = |curves, e: &[f64], u| {
        p.lifted_binding_mix_logits(3, &z, &pairs, &f, &w, curves, axes, &route, e, u)
    };
    let before =
        p.routed_binding_mix_logits(3, &z, &pairs, &f, &w, curves, axes, &route, [0., 1.])?;
    assert_eq!(read(curves, &exposure, 0.)?, before);
    let after = read(curves, &exposure, fraction)?;
    assert_eq!(&after[..11], &before[..11]);
    assert!(before.chunks_exact(11).all(|row| row[7] < row[9]));
    assert!(after[18] > after[20]);
    let mut saved = 0.;
    for ((a, b), &p) in before
        .chunks_exact(11)
        .zip(after.chunks_exact(11))
        .zip(&prob)
    {
        saved += (1. - p) * f64::from(b[7] - a[7]) + p * f64::from(b[0] - a[0]);
        assert_eq!(a[2], b[2]);
    }
    assert!((saved / 3. - gain).abs() < 1e-6);
    // Equal curves must not trigger the constant fast path when exposure varies.
    let flat = read([[0.; 3]; 2], &exposure, 1.)?;
    assert_eq!(&flat[..11], &row);
    assert!(flat[18] > flat[20]);
    for bad in [f64::NAN, -0.1, 1.1] {
        assert!(read(curves, &exposure, bad).is_err());
        assert!(fit(&[0., bad, 0.], &prob).is_err());
        assert!(read(curves, &[0., bad, 0.], 0.).is_err());
    }
    assert!(fit(&exposure[..2], &prob).is_err());
    Ok(())
}

#[test]
fn binding_focus_sharpens_the_center_and_learns_an_interior_amount() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let focus = |xs: &[f64], slope| p.binding_focus_coordinates(xs.len(), xs, [0.25, 0.75], slope);
    let positions = [0., 0.25, 0.4375, 0.5, 0.5625, 0.75, 1.];
    assert_eq!(
        focus(&positions, 5.)?,
        [0., 0., 0.1875, 0.5, 0.8125, 1., 1.]
    );
    for slope in [1., 2., 32., f64::MAX] {
        let axis = focus(&positions, slope)?;
        assert!(axis.windows(2).all(|v| v[0] <= v[1]));
        assert!(axis.iter().zip(axis.iter().rev()).all(|(x, y)| x + y == 1.));
        assert_eq!(axis[3], 0.5);
    }
    let tiny = p.binding_focus_coordinates(1, &[1e-20], [0., 1.], 32.)?;
    assert_eq!(tiny[0], 1e-20 / 32.);
    for bad in [0., 0.99, f64::INFINITY, f64::NAN] {
        assert!(focus(&positions, bad).is_err());
    }
    assert!(p
        .binding_focus_coordinates(2, &[0.5], [0., 1.], 2.)
        .is_err());
    assert!(p
        .binding_focus_coordinates(1, &[0.5], [0.5, 0.5], 2.)
        .is_err());
    assert!(focus(&[f64::NAN], 2.).is_err());

    let x = [0.4375, 0.5625];
    let start = focus(&x, 1.)?;
    let end = focus(&x, 5.)?;
    assert_eq!(start, [0.375, 0.625]);
    let mut row = [0.; 11];
    row[9] = 3f32.ln();
    row[0] = row[9];
    let r = 3f64.ln() / 4.;
    let prob = [0.3, 0.7].map(|u| 1. / (1. + 3f64.powf(2. * u - 1.)));
    let [alpha, gain] = p.fit_soft_pair_binding_path(
        2,
        &row.repeat(2),
        &[7; 2],
        &[0; 2],
        &prob,
        &[7, 1, 9, 0],
        &[1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(2),
        &[0., 2., 0., 0., 0., 0., 0., 0.],
        [[r, -r, 3. * r]; 2],
        [Some(&[0.; 2]), Some(&[1.; 2])],
        &start,
        &end,
    )?;
    assert!((alpha - 0.4).abs() < 1e-7 && gain > 0.);
    let applied = p.binding_path_mix_weights(2, &start, &end, alpha)?;
    assert!((applied[0] - 0.3).abs() < 1e-7 && (applied[1] - 0.7).abs() < 1e-7);
    Ok(())
}

#[test]
fn signed_path_resolves_equal_radii_and_reflects_with_its_endpoints() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [7, 1, 9, 0];
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(4);
    let mut row = [0.; 11];
    row[9] = 3f32.ln();
    row[0] = row[9];
    let z = row.repeat(4);
    let r = 3f64.ln() / 4.;
    let curves = [[r, -r, 3. * r]; 2];
    let axes = [Some(&[0.; 4][..]), Some(&[1.; 4][..])];
    let start = [0.; 4];
    let end = [1.; 4];
    let span = [0.125, 0.625];
    let x = [0.25, 0.5, 0.25, 0.5];
    let prob = [0.3, 0.7, 0.3, 0.7].map(|u| 1. / (1. + 3f64.powf(2. * u - 1.)));
    let fit = |t: &[f64], s| {
        p.fit_soft_pair_binding_signed_path(
            4, &z, &[7; 4], &[0; 4], &prob, &pairs, &f, &w, curves, axes, &start, &end, t, s,
        )
    };
    let [low, high, gain] = fit(&x, span)?;
    assert!((low - 0.1).abs() < 1e-7 && (high - 0.9).abs() < 1e-7);
    let uniform = p.fit_soft_pair_binding_radial_path(
        4, &z, &[7; 4], &[0; 4], &prob, &pairs, &f, &w, curves, axes, &start, &end, &x, span,
    )?;
    assert_eq!(uniform[0], uniform[1]);
    assert!(gain > uniform[2]);
    assert_eq!(fit(&[0.375; 4], span)?, uniform);
    let [left, right, saved] = fit(&x.map(|t| 0.75 - t), span)?;
    assert!((left - high).abs() < 1e-8 && (right - low).abs() < 1e-8);
    assert!((saved - gain).abs() < 1e-12);
    let mix = |t: &[f64], s, fractions| {
        p.signed_binding_path_mix_weights(4, &start, &end, t, s, fractions)
    };
    assert_eq!(
        mix(&[0., 0.375, 0.5, 1.], span, [0.25, 0.75])?,
        [0.25, 0.5, 0.625, 0.75]
    );
    assert_eq!(mix(&[1e-20; 4], [0., 1.], [0., 1.])?, [1e-20; 4]);
    assert!(fit(&x[..3], span).is_err());
    assert!(fit(&x, [0.25, 0.25]).is_err());
    assert!(mix(&[f64::NAN; 4], span, [0., 1.]).is_err());
    assert!(mix(&x, span, [0., 1.1]).is_err());
    Ok(())
}

#[test]
fn radial_binding_path_fits_center_and_edge_and_falls_back_to_scalar() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [7, 1, 9, 0];
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(4);
    let mut row = [0.; 11];
    row[9] = 3f32.ln();
    row[0] = row[9];
    let z = row.repeat(4);
    let r = 3f64.ln() / 4.;
    let curves = [[r, -r, 3. * r]; 2];
    let axes = [Some(&[0.; 4][..]), Some(&[1.; 4][..])];
    let start = [1., 0.25, 0.5, 0.];
    let end = [0., 0.75, 0.5, 1.];
    let span = [0.125, 0.625];
    let positions = [0.375, 0.25, 0.5, 0.75];
    let mix = |x: &[f64], s, fractions| {
        p.radial_binding_path_mix_weights(4, &start, &end, x, s, fractions)
    };
    let expected = [0.25, 0.5, 0.5, 0.25];
    assert_eq!(mix(&positions, span, [0.75, 0.25])?, expected);
    assert_eq!(mix(&[0.375, 0.5, 0.25, 0.], span, [0.75, 0.25])?, expected);
    let labels = expected.map(|u| 1. / (1. + 3f64.powf(2. * u - 1.)));
    let fit = |x: &[f64], s, y: &[f64]| {
        p.fit_soft_pair_binding_radial_path(
            4, &z, &[7; 4], &[0; 4], y, &pairs, &f, &w, curves, axes, &start, &end, x, s,
        )
    };
    let [center, edge, gain] = fit(&positions, span, &labels)?;
    assert!((center - 0.75).abs() < 1e-7 && (edge - 0.25).abs() < 1e-7);
    let [one, common] = p.fit_soft_pair_binding_path(
        4, &z, &[7; 4], &[0; 4], &labels, &pairs, &f, &w, curves, axes, &start, &end,
    )?;
    assert!(gain > common);
    // The only row with a different radius has identical path endpoints.
    assert_eq!(
        fit(&[0.25, 0.5, 0.375, 0.25], span, &labels)?,
        [one, one, common]
    );
    assert_eq!(
        mix(&positions, span, [one; 2])?,
        p.binding_path_mix_weights(4, &start, &end, one)?
    );
    let fixed = start.map(|u| 1. / (1. + 3f64.powf(2. * u - 1.)));
    assert_eq!(fit(&positions, span, &fixed)?, [0.; 3]);
    for bad in [
        [0.5, 0.5],
        [0.9, 0.1],
        [0., f64::NAN],
        [-1., 1.],
        [1., 2.],
        [0., f64::from_bits(1)],
    ] {
        assert!(fit(&positions, bad, &labels).is_err());
        assert!(mix(&positions, bad, [0., 1.]).is_err());
    }
    assert!(fit(&positions[..3], span, &labels).is_err());
    assert!(fit(&[f64::INFINITY; 4], span, &labels).is_err());
    assert!(mix(&positions, span, [1.01, 0.]).is_err());
    Ok(())
}

#[test]
fn soft_binding_path_moves_both_ways_and_counts_fixed_rows() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [7, 1, 9, 0];
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(4);
    let mut row = [0.; 11];
    row[9] = 3f32.ln();
    row[0] = row[9];
    let z = row.repeat(4);
    let r = 3f64.ln() / 4.;
    let curves = [[r, -r, 3. * r]; 2];
    let axes = [Some(&[0.; 4][..]), Some(&[1.; 4][..])];
    let start = [0.25, 1., 0.5, 0.75];
    let end = [0.75, 0., 0.5, 0.25];
    let fit = |x: &[f64], y: &[f64], prob: &[f64]| {
        p.fit_soft_pair_binding_path(
            4, &z, &[7; 4], &[0; 4], prob, &pairs, &f, &w, curves, axes, x, y,
        )
    };
    let mix = |x| p.binding_path_mix_weights(4, &start, &end, x);
    assert_eq!(mix(0.)?, start);
    assert_eq!(mix(1.)?, end);
    let expected = [0.375, 0.75, 0.5, 0.625];
    assert_eq!(mix(0.25)?, expected);
    let prob = expected.map(|u| 1. / (1. + 3f64.powf(2. * u - 1.)));
    let [fraction, gain] = fit(&start, &end, &prob)?;
    assert!((fraction - 0.25).abs() < 1e-7);
    assert!((fit(&end, &start, &prob)?[0] + fraction - 1.).abs() < 1e-9);
    let loss = |route: &[f64]| -> CausalLmResult<f64> {
        let v =
            p.routed_binding_mix_logits(4, &z, &pairs, &f, &w, curves, axes, route, [0., 1.])?;
        Ok(v.chunks_exact(11)
            .zip(prob)
            .map(|(row, q)| {
                row.iter().map(|&x| f64::from(x).exp()).sum::<f64>().ln()
                    - (1. - q) * f64::from(row[7])
                    - q * f64::from(row[0])
            })
            .sum::<f64>()
            / 4.)
    };
    assert!(gain > 0. && (gain - (loss(&start)? - loss(&expected)?)).abs() < 1e-6);
    assert_eq!(fit(&start, &start, &prob)?, [0., 0.]);
    assert_eq!(fit(&[0.; 4], &[1.; 4], &[1.; 4])?, [0., 0.]);
    assert_eq!(fit(&[0.; 4], &[1.; 4], &[0.; 4])?[0], 1.);
    assert!(fit(&start, &end[..3], &prob).is_err());
    assert!(fit(&[1.1; 4], &end, &prob).is_err());
    assert!(fit(&start, &end, &[f64::NAN; 4]).is_err());
    assert!(p
        .binding_path_mix_weights(4, &start, &[f64::NAN; 4], 0.)
        .is_err());
    for x in [-0.1, 1.1, f64::NAN] {
        assert!(mix(x).is_err());
    }
    Ok(())
}

#[test]
fn center_width_is_calibrated_with_soft_token_loss() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(4);
    let mut row = [0.; 11];
    row[2..4].fill(3f32.ln());
    let z = row.repeat(4);
    let r = 3f64.ln() / 4.;
    let curves = [[r, -r, 3. * r]; 2];
    let axes = [Some(&[0.; 4][..]), Some(&[1.; 4][..])];
    let x = [0., 0.25, 0.75, 1.];
    let routers = [[0.1, 0.9], [0.9, 0.1]];
    let knots = [0.25, 0.375, 0.625, 0.75];
    let t = [0.46875025, 0.49, 0.51, 0.53124975];
    let keep = [0., 1.];
    let fit = |labels: &[f64], positions: &[f64], ends, bounds, fractions| {
        p.fit_soft_pair_binding_width(
            4, &z, &[0; 4], &[3; 4], labels, &pairs, &f, &w, curves, axes, &x, ends, positions,
            bounds, fractions,
        )
    };
    let prob = |u: f64| 1. / (1. + 3f64.powf(2. * u - 1.));
    for width in [0.375, 0.625, 1.] {
        let u =
            p.anchored_binding_mix_weights_with_width(4, &x, routers, &t, knots, keep, width)?;
        let labels: Vec<_> = u.iter().copied().map(prob).collect();
        let [got, gain] = fit(&labels, &t, routers, knots, keep)?;
        assert_eq!(got, width);
        let loss = |center_width| -> CausalLmResult<f64> {
            let route = p.anchored_binding_mix_weights_with_width(
                4,
                &x,
                routers,
                &t,
                knots,
                keep,
                center_width,
            )?;
            let result =
                p.routed_binding_mix_logits(4, &z, &pairs, &f, &w, curves, axes, &route, [0., 1.])?;
            Ok(result
                .chunks_exact(11)
                .zip(&labels)
                .map(|(row, &q)| {
                    row.iter().map(|&v| f64::from(v).exp()).sum::<f64>().ln()
                        - (1. - q) * f64::from(row[0])
                        - q * f64::from(row[3])
                })
                .sum::<f64>()
                / 4.)
        };
        assert!((gain - (loss(1.)? - loss(got)?)).abs() < 1e-6);
        assert_eq!(gain > 0., width < 1.);
    }
    let id = [[0.; 2], [1.; 2]];
    assert_eq!(fit(&[0.; 4], &[0.5; 4], id, knots, keep)?[0], 0.);
    assert_eq!(fit(&[0.; 4], &knots, id, knots, keep)?, [1., 0.]);
    assert_eq!(fit(&[0.; 4], &t, id, knots, [0.3; 2])?, [1., 0.]);
    assert_eq!(fit(&[0.; 4], &t, [id[0]; 2], knots, keep)?, [1., 0.]);
    // At t=.4375 every width <=.5 is saturated; select the widest tie.
    assert_eq!(fit(&[1.; 4], &[0.4375; 4], id, knots, keep)?[0], 0.5);
    assert!(fit(&[0.; 3], &t, id, knots, keep).is_err());
    assert!(fit(&[0.; 4], &t[..3], id, knots, keep).is_err());
    assert!(fit(&[0.; 4], &t, id, [0.5; 4], keep).is_err());
    assert!(fit(&[0.; 4], &t, id, knots, [0., f64::NAN]).is_err());
    Ok(())
}

#[test]
fn center_width_preserves_outer_ramps_and_resolves_the_inner_midpoint() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let routers = [[0.; 2], [1.; 2]];
    let knots = [0.125, 0.25, 0.5, 0.875];
    let mid = 0.375_f64;
    let quarter = (0.25 - 2e-6) / 8.;
    let t = [
        0.,
        0.1875,
        0.25,
        0.3,
        mid - quarter,
        mid.next_down(),
        mid,
        mid.next_up(),
        mid + quarter,
        0.45,
        0.5,
        0.6875,
        1.,
    ];
    let x = [0.; 13];
    let keep = [0.125, 0.875];
    let at = |width| {
        p.anchored_binding_mix_weights_with_width(t.len(), &x, routers, &t, knots, keep, width)
    };
    let full = p.anchored_binding_mix_weights(t.len(), &x, routers, &t, knots, keep)?;
    assert_eq!(at(1.)?, full);
    let half = at(0.5)?;
    let step = at(0.)?;
    for i in [0, 1, 2, 10, 11, 12] {
        assert_eq!(half[i], full[i]);
        assert_eq!(step[i], full[i]);
    }
    assert_eq!(step[2..6], [keep[0]; 4]);
    assert_eq!(step[6..11], [keep[1]; 5]);
    assert_eq!([half[3], half[9]], keep);
    assert!((half[4] - 0.3125).abs() < 1e-14);
    assert!((half[8] - 0.6875).abs() < 1e-14);
    assert!((half[6] - 0.5).abs() < 1e-14);
    assert!(half[5] < half[6] && half[6] < half[7]);
    for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY, f64::MIN_POSITIVE] {
        assert!(at(bad).is_err());
    }
    Ok(())
}

#[test]
fn anchored_retention_is_local_continuous_and_preserves_full_weights() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let knots = [0.125, 0.375, 0.5, 0.875];
    let id = [[0.; 2], [1.; 2]];
    let keep = [0., 0.75];
    let t = [
        0., 0.125, 0.1250009, 0.25, 0.375, 0.4375, 0.5, 0.6875, 0.8749991, 0.875, 1.,
    ];
    let x = [0.25; 11];
    let s = p.anchored_binding_mix_weights(t.len(), &x, id, &t, knots, keep)?;
    let want = [1., 1., 1., 0.5, 0., 0.375, 0.75, 0.875, 1., 1., 1.];
    for (got, expected) in s.iter().zip(want) {
        assert!((got - expected).abs() < 1e-14);
    }
    let routers = [[0.25, 0.75], [0.875, 0.125]];
    let u = p.anchored_binding_mix_weights(t.len(), &x, routers, &t, knots, keep)?;
    for i in (0..t.len()).rev() {
        let single = p.anchored_binding_mix_weights(1, &[x[i]], routers, &[t[i]], knots, keep)?;
        assert_eq!(single, [u[i]]);
        assert!((u[i] - (0.375 + 0.3125 * want[i])).abs() < 1e-14);
    }
    let q = [0.1, 0.3, 0.9, 1.];
    let at = p.anchored_binding_mix_weights(4, &q, routers, &knots, knots, keep)?;
    let close = knots.map(|v| v + 5e-7);
    assert_eq!(
        at,
        p.anchored_binding_mix_weights(4, &q, routers, &close, knots, keep)?
    );
    let full = p.retained_binding_mix_weights(4, &q, routers, &q, [1.; 2])?;
    let cal = p.retained_binding_mix_weights(4, &q, routers, &[0., 0., 1., 1.], keep)?;
    assert_eq!(at, [full[0], cal[1], cal[2], full[3]]);
    let edge = [0.125001 - 1e-10, 0.125001 + 1e-10];
    let smooth = p.anchored_binding_mix_weights(2, &[0.; 2], id, &edge, knots, keep)?;
    assert!(smooth[0] == 1. && smooth[1] < 1. && smooth[1] > 1. - 1e-8);
    for invalid in [
        [0., 0.6, 0.5, 1.],
        [0., 0.5, 0.500001, 1.],
        [0., 0., 0.7, 1.],
        [0., f64::NAN, 0.7, 1.],
        [0., 0.4, 0.7, 1.01],
    ] {
        assert!(p
            .anchored_binding_mix_weights(4, &q, routers, &knots, invalid, keep)
            .is_err());
    }
    assert!(p
        .anchored_binding_mix_weights(4, &q, id, &q[..3], knots, keep)
        .is_err());
    assert!(p
        .anchored_binding_mix_weights(4, &q, id, &q, knots, [-0.1, 0.])
        .is_err());
    Ok(())
}

#[test]
fn retention_learns_the_displacement_not_a_second_absolute_gain() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(4);
    let mut row = [0.; 11];
    row[2..4].fill(3f32.ln());
    let z = row.repeat(4);
    let r = 3f64.ln() / 4.;
    let curves = [[r, -r, 3. * r]; 2];
    let axes = [Some(&[0.; 4][..]), Some(&[1.; 4][..])];
    let x = [0., 0.25, 0.75, 1.];
    let routers = [[0.125, 0.875], [0.875, 0.125]];
    let fit = |labels: &[f64], routes, levels: &[f64]| {
        p.fit_soft_pair_binding_retention(
            4, &z, &[0; 4], &[3; 4], labels, &pairs, &f, &w, curves, axes, &x, routes, levels,
        )
    };
    for levels in [[0., 1., 0., 1.], [0., 0.8, 0.2, 1.]] {
        let expected: Vec<f64> = x
            .iter()
            .zip(levels)
            .map(|(&v, t)| {
                let base = 0.125 + 0.75 * v;
                base + (0.25 + 0.625 * t) * (1. - 2. * base)
            })
            .collect();
        let prob: Vec<_> = expected
            .iter()
            .map(|&u| 1. / (1. + 3f64.powf(2. * u - 1.)))
            .collect();
        let ends = fit(&prob, routers, &levels)?;
        assert!((ends[0] - 0.25).abs() < 1e-6 && (ends[1] - 0.875).abs() < 1e-6);
        let u = p.retained_binding_mix_weights(4, &x, routers, &levels, ends)?;
        assert!(u.iter().zip(&expected).all(|(v, y)| (v - y).abs() < 1e-6));
        let reverse = fit(&prob, [routers[1], routers[0]], &levels)?;
        assert!(ends
            .iter()
            .zip(reverse)
            .all(|(v, y)| (v + y - 1.).abs() < 1e-8));
    }
    let levels = [0., 0., 1., 1.];
    let flat = [routers[0]; 2];
    assert_eq!(fit(&[0.2; 4], flat, &levels)?, [0., 0.]);
    let one = fit(&[0.3; 4], routers, &[0.; 4])?;
    assert_eq!(one[0], one[1]);
    let id = [[0.; 2], [1.; 2]];
    let direct = p.fit_soft_pair_binding_router(
        4, &z, &[0; 4], &[3; 4], &[0.3; 4], &pairs, &f, &w, curves, axes, &levels,
    )?;
    assert_eq!(fit(&[0.3; 4], id, &levels)?, direct);
    for wrong in [f64::NAN, -0.01, 1.1] {
        assert!(fit(&[0.5; 4], [[0., wrong], routers[1]], &levels).is_err());
        assert!(fit(&[0.5; 4], routers, &[wrong; 4]).is_err());
        assert!(p
            .retained_binding_mix_weights(4, &x, flat, &levels, [0., wrong])
            .is_err());
    }
    assert!(fit(&[0.5; 4], routers, &levels[1..]).is_err());
    Ok(())
}

#[test]
fn binding_mix_support_attenuates_only_the_conditional_displacement() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let trust = |x: &[f64], t: &[f64], bounds| {
        p.supported_binding_mix_weights(x.len(), x, [0., 0.5], [1., 0.], t, bounds)
    };
    let anchors = [0.25, 0.75];
    let x = [0.25; 7];
    let t = [0., 0.25, 0.375, 0.5, 0.625, 0.75, 1.];
    let result = trust(&x, &t, anchors)?;
    assert_eq!(result, [0.125, 0.75, 0.4375, 0.125, 0.4375, 0.75, 0.125]);
    for (i, &value) in result.iter().enumerate() {
        assert_eq!(trust(&x[i..=i], &t[i..=i], anchors)?, [value]);
    }
    // Outside two interior modes, don't extrapolate the extra correction.
    assert_eq!(
        trust(&[1.; 3], &[0., 0.3125, 1.], [0.375, 0.625])?,
        [0.5, 0.25, 0.5]
    );
    for bounds in [
        [0., 0.],
        [0.5, 0.5000001],
        [1., 0.],
        [-0.1, 0.8],
        [0., 1.1],
        [f64::NAN, 1.],
    ] {
        assert!(trust(&x, &t, bounds).is_err());
    }
    assert!(trust(&[], &[], anchors).is_err());
    assert!(trust(&x, &t[1..], anchors).is_err());
    for bad in [f64::NAN, f64::INFINITY, 1.1, -0.01] {
        assert!(trust(&[bad], &[0.5], anchors).is_err());
        assert!(trust(&[0.], &[bad], anchors).is_err());
        assert!(p
            .supported_binding_mix_weights(1, &[0.], [0., bad], [0.; 2], &[0.25], anchors)
            .is_err());
        assert!(p
            .supported_binding_mix_weights(1, &[0.], [0.; 2], [bad, 0.], &[0.5], anchors)
            .is_err());
    }
    Ok(())
}

#[test]
fn binding_router_recovers_conditional_odds_without_refitting_either_curve() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(6);
    let mut row = [0.; 11];
    row[2..4].fill(3f32.ln());
    let z = row.repeat(6);
    let labels = [0, 2, 3, 0, 1, 2];
    let r = 3f64.ln() / 4.;
    let curves = [[r, -r, 3. * r]; 2];
    let axes = [Some(&[0.; 6][..]), Some(&[1.; 6][..])];
    let fit = |route: &[f64]| {
        p.fit_pair_binding_router(6, &z, &labels, &pairs, &f, &w, curves, axes, route)
    };
    let apply = |route: &[f64], ends| {
        p.routed_binding_mix_logits(6, &z, &pairs, &f, &w, curves, axes, route, ends)
    };
    // At .1 and .9 the data odds are 1:2 and 2:1, respectively.
    let route = [0.1, 0.1, 0.1, 0.9, 0.9, 0.9];
    let ends = fit(&route)?;
    for (level, expected) in [(0.25, ends), (0.5, [0.37; 2])] {
        let u =
            p.supported_binding_mix_weights(6, &route, [0.37; 2], ends, &[level; 6], [0.25, 0.75])?;
        assert_eq!(apply(&u, [0., 1.])?, apply(&route, expected)?);
    }
    let shift = 2f64.ln() / (1.6 * 3f64.ln());
    assert!((ends[0] - (0.5 - shift)).abs() < 1e-7);
    assert!((ends[1] - (0.5 + shift)).abs() < 1e-7);
    assert_eq!(fit(&[0.4, 0.4, 0.4, 0.6, 0.6, 0.6])?, [0., 1.]);
    let out = apply(&route, ends)?;
    for (i, s) in out.chunks_exact(11).enumerate() {
        let expected = if i < 3 { -2f32.ln() } else { 2f32.ln() };
        assert!((s[0] - s[2] - expected).abs() < 1e-6);
        assert_eq!(&s[4..], &row[4..]);
    }
    let scalar = p.fit_pair_binding_mix(6, &z, &labels, &pairs, &f, &w, curves, axes)?;
    assert_eq!(fit(&[0.25; 6])?, [scalar; 2]);
    assert_eq!(
        apply(&route, [scalar; 2])?,
        p.mixed_binding_logits(6, &z, &pairs, &f, &w, curves, axes, scalar)?
    );
    assert_eq!(
        p.fit_pair_binding_router(6, &z, &labels, &pairs, &f, &w, curves, [None, None], &route)?,
        [0.; 2]
    );
    // Only the first three rows distinguish the experts; the rest must not create span.
    let partial = [axes[0], Some(&[1., 1., 1., 0., 0., 0.][..])];
    let scalar = p.fit_pair_binding_mix(6, &z, &labels, &pairs, &f, &w, curves, partial)?;
    assert_eq!(
        p.fit_pair_binding_router(6, &z, &labels, &pairs, &f, &w, curves, partial, &route)?,
        [scalar; 2]
    );
    for bad in [f64::NAN, -0.01, 1.1] {
        assert!(fit(&[bad; 6]).is_err());
        assert!(apply(&[bad; 6], [0.; 2]).is_err());
        assert!(apply(&[0.; 6], [0., bad]).is_err());
    }
    assert!(fit(&route[..5]).is_err());
    assert!(apply(&[], ends).is_err());
    Ok(())
}

#[test]
fn binding_mix_fits_calibration_labels_and_normalizes_once() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(6);
    let mut row = [0.; 11];
    row[2..4].fill(3f32.ln());
    let z = row.repeat(6);
    let labels = [0, 1, 0, 1, 2, 3];
    let r = 3f64.ln() / 4.;
    let curves = [[r, -r, 3. * r]; 2];
    let lo = [0.; 6];
    let hi = [1.; 6];
    let axes = [Some(lo.as_slice()), Some(hi.as_slice())];
    let fit = |labels: &[usize], axes| {
        p.fit_pair_binding_mix(6, &z, labels, &pairs, &f, &w, curves, axes)
    };
    let u = fit(&labels, axes)?;
    // The pair log odds range from -ln(3) to ln(3); the empirical optimum is ln(2).
    assert!((u - (1. + 2f64.ln() / 3f64.ln()) / 2.).abs() < 1e-7);
    assert!((u + fit(&labels, [axes[1], axes[0]])? - 1.).abs() < 1e-9);
    assert_eq!(fit(&[0; 6], axes)?, 1.);
    assert_eq!(fit(&[3; 6], axes)?, 0.);
    assert_eq!(fit(&labels, [None, None])?, 0.);
    let apply = |s| p.mixed_binding_logits(6, &z, &pairs, &f, &w, curves, axes, s);
    let out = apply(u)?;
    assert!((out[0] - out[2] - 2f32.ln()).abs() < 1e-6);
    assert!((out[0].exp() + out[2].exp() - 4.).abs() < 1e-6);
    assert_eq!(&out[4..11], &z[4..11]);
    for (i, &axis) in axes.iter().enumerate() {
        assert_eq!(
            apply(i as f64)?,
            p.curved_binding_logits_on(6, &z, &pairs, &f, &w, curves[i], axis)?
        );
    }
    for bad in [f64::NAN, -0.01, 1.1] {
        assert!(apply(bad).is_err());
    }
    assert!(fit(&[0, 1], axes).is_err());
    assert!(fit(&[10; 6], axes).is_err());
    Ok(())
}

#[test]
fn binding_mix_validates_both_paths_even_when_an_endpoint_is_selected() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.];
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let pairs = [0, 1, 2, 3];
    let z = [1., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.];
    let g = [0.3, -1., 1.];
    let curves = [g, [0.3; 3]];
    let draw = |curves, axes, u| p.mixed_binding_logits(1, &z, &pairs, &f, &w, curves, axes, u);
    assert_eq!(
        draw(curves, [None, None], 0.7)?,
        p.curved_binding_logits(1, &z, &pairs, &f, &w, g)?
    );
    for other in [[0.4; 3], [0.3, 1.1, 0.], [0.3, 0., f64::NAN]] {
        assert!(draw([g, other], [None, None], 0.).is_err());
        assert!(p
            .fit_pair_binding_mix(1, &z, &[0], &pairs, &f, &w, [other, g], [None, None])
            .is_err());
    }
    assert!(draw(curves, [Some(&[]), None], 1.).is_err());
    assert!(draw(curves, [None, Some(&[f64::INFINITY])], 0.).is_err());
    Ok(())
}

#[test]
fn crossing_source_affinity_keeps_item_evidence_and_unpaired_logits() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let z = [0., 3f32.ln(), 4., -7., 0., 0., 0., 0., 0., 0., 900.].repeat(3);
    let targets = [0.2, 0.8, 1.];
    let adjust = |pairs: &[usize]| p.binding_source_affinity_logits(3, &z, pairs, &targets);
    let out = adjust(&pairs)?;
    assert_eq!(out, adjust(&[3, 2, 1, 0])?);
    let t = p.binding_source_affinities(3, &out, &pairs)?;
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(3);
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let axis = |z: &[f32]| p.binding_pair_concordances(3, z, &pairs, &f, &w);
    let before = axis(&z)?;
    let after = axis(&out)?;
    for (i, row) in out.chunks_exact(11).enumerate() {
        assert!((t[i] - targets[i]).abs() < 1e-6);
        assert!((before[i] - after[i]).abs() < 1e-6);
        assert_eq!(&row[4..], &z[4..11]);
        for (hi, lo) in [(1, 0), (2, 3)] {
            assert_eq!(row[hi] > row[lo], i != 2);
            let mass = |v: &[f32]| f64::from(v[lo]).exp() + f64::from(v[hi]).exp();
            assert!((mass(row) / mass(&z) - 1.).abs() < 1e-6);
            let gap = f64::from(row[hi]) - f64::from(row[lo]);
            assert!((1. / (gap / 2.).cosh() - targets[i]).abs() < 1e-6);
        }
    }
    Ok(())
}

#[test]
fn crossing_source_affinity_rejects_ambiguous_or_unrepresentable_rows() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let apply = |z: &[f32], t: &[f64]| p.binding_source_affinity_logits(1, z, &[0, 1], t);
    let mut z = [0.; 11];
    assert!(apply(&z, &[0.6]).is_err());
    assert_eq!(apply(&z, &[1.])?, z);
    z[0] = 1.;
    for bad in [0., -0.1, 1.01, f64::INFINITY, f64::NAN] {
        assert!(apply(&z, &[bad]).is_err());
    }
    assert!(apply(&z, &[]).is_err());
    assert!(apply(&z[..10], &[0.5]).is_err());
    z[0] = f32::MAX;
    assert!(apply(&z, &[1.]).is_err());
    z[0] = 1e6;
    assert!(apply(&z, &[1. - f64::EPSILON]).is_err());
    z[0] = f32::NAN;
    assert!(apply(&z, &[0.6]).is_err());
    Ok(())
}

#[test]
fn affinity_routes_two_controls_at_the_same_opposition() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(8);
    let r = 3f64.ln() / 4.;
    let mut z = vec![0f32; 88];
    for (i, row) in z.chunks_exact_mut(11).enumerate() {
        let gap = if i < 4 { 100. } else { 0. };
        row[..4].copy_from_slice(&[0., -gap, 3f32.ln(), 3f32.ln() - gap]);
        row[10] = 900.;
    }
    let t = p.binding_source_affinities(8, &z, &pairs)?;
    assert!(t[..4].iter().all(|&x| x > 0. && x < 1e-20));
    assert_eq!(t[4..], [1.; 4]);
    assert_eq!(p.binding_source_affinities(8, &z, &[3, 2, 1, 0])?, t);
    let u = p.binding_curve_factors_on(8, &z, &pairs, &f, &w, r, Some(&t))?;
    for (row, &v) in u.chunks_exact(2).zip(&t) {
        assert!((row[0] - (1. - v)).abs() < 1e-7 && (row[1] - v).abs() < 1e-7);
    }
    let y = [0, 2, 2, 2, 0, 0, 0, 2];
    let fit = |t: &[f64]| p.fit_pair_binding_curve_on(8, &z, &y, &pairs, &f, &w, Some(r), Some(t));
    let apply = |g, t: &[f64]| p.curved_binding_logits_on(8, &z, &pairs, &f, &w, g, Some(t));
    let g = fit(&t)?;
    assert_eq!(g[0], r);
    assert!((g[1] + r).abs() < 1e-6 && (g[2] - 3. * r).abs() < 1e-6);
    let old = p.fit_pair_binding_curve_at(8, &z, &y, &pairs, &f, &w, r)?;
    assert_eq!(old[1], old[2]);
    assert_eq!(fit(&[0.9; 8])?, old);
    let out = apply(g, &t)?;
    assert!((out[0] - out[2] + 3f32.ln()).abs() < 1e-6);
    assert!((out[44] - out[46] - 3f32.ln()).abs() < 1e-6);
    assert_eq!(
        apply(old, &t)?,
        p.curved_binding_logits(8, &z, &pairs, &f, &w, old)?
    );
    assert_eq!(apply([0., -1., 1.], &t)?, z);
    assert_eq!(apply([-r, -1., 1.], &t)?, apply([-r; 3], &t)?);
    for bad in [&[0.; 7][..], &[f64::NAN; 8], &[1.1; 8], &[-0.1; 8]] {
        assert!(fit(bad).is_err());
        assert!(apply([r; 3], bad).is_err());
        assert!(p
            .binding_curve_factors_on(8, &z, &pairs, &f, &w, r, Some(bad))
            .is_err());
    }
    assert!(p.binding_source_affinities(8, &z, &[0, 1, 1, 2]).is_err());
    assert!(p.binding_source_affinities(8, &z[1..], &pairs).is_err());
    z[10] = f32::NAN;
    assert!(p.binding_source_affinities(8, &z, &pairs).is_err());
    Ok(())
}

#[test]
fn source_affinity_uses_joint_mass_and_preserves_small_overlap() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let mut z = [0.; 11];
    z[3] = 9f32.ln();
    // Two pairs of masses 2 and 10; within-pair overlaps are 1 and 0.6.
    let t = p.binding_source_affinities(1, &z, &[0, 1, 2, 3])?[0];
    assert!((t - 2. / 3.).abs() < 1e-7);
    z[1] = -800.;
    let tiny = p.binding_source_affinities(1, &z, &[0, 1])?[0];
    assert!((tiny / (-400f64).exp() - 2.).abs() < 1e-12);
    Ok(())
}

#[test]
fn binding_design_uses_joint_information_and_skips_empty_groups() -> CausalLmResult<()> {
    let select = crate::causal_lm::QueryGeometryBlend::select_binding_curve_groups;
    let factors = [3., 0., 3., 0., 0., 2., 0., 0.];
    assert_eq!(select(&factors, 0, 1, 4)?, [0, 2, 1]);
    assert_eq!(select(&factors, 1, 1, 1)?, [1]);
    assert!(select(&factors, 3, 1, 1)?.is_empty());
    // det(I + diag(8,0)) = 9; det(I + diag(4,4)) = 25.
    assert_eq!(select(&[2., 0., 2., 0., 2., 0., 0., 2.], 0, 2, 2)?, [1, 0]);
    assert!(select(&factors, 0, 2, 0)?.is_empty());
    for (known, size, n) in [(5, 1, 1), (0, 0, 1), (1, 2, 1), (0, 2, 3)] {
        assert!(select(&factors, known, size, n).is_err());
    }
    for x in [-1., 9., f64::NAN, f64::INFINITY] {
        assert!(select(&[x, 0.], 0, 1, 1).is_err());
    }
    assert!(select(&[0.], 0, 1, 0).is_err());
    assert!(select(&vec![1.; 8194], 0, 1, 4097).is_err());
    Ok(())
}

#[test]
fn binding_design_curvature_ignores_unpaired_mass_and_map_orientation() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.];
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let mut z = [0.; 11];
    z[2..4].fill(3f32.ln());
    z[10] = 80.;
    let factors = |z: &[f32], w: &[f32], r| p.binding_curve_factors(1, z, &[0, 1, 2, 3], &f, w, r);
    // At r=ln(3)/4 the reference balances both pairs. Var(d)=4,
    // a=1/2, so the two entries of the Hessian factor are both 1/2.
    let r = 3f64.ln() / 4.;
    let u = factors(&z, &w, r)?;
    assert_eq!(u.len(), 2);
    assert!(u.iter().all(|v| (v - 0.5).abs() < 1e-7));
    assert_eq!(u, factors(&z, &w.map(|v| -v), -r)?);
    assert_eq!(factors(&z, &w, -r)?, [0., 0.]);
    assert_eq!(factors(&z, &w, 0.)?, [0., 0.]);
    assert!(factors(&z, &w, f64::NAN).is_err());
    z[10] = -80.;
    assert_eq!(u, factors(&z, &w, r)?);
    Ok(())
}

#[test]
fn binding_attention_only_charges_logits_for_real_rows() -> CausalLmResult<()> {
    let mut m = gradient_model();
    m.limits.max_logit_elements = 22;
    let [a, b, c] = experts(&m);
    let blend = a.blend(&b, &c, P.to_vec())?;
    let pairs = [7, 1, 9, 0];
    let fit = blend.fit_binding_attention(&X, [2, 5], &[7, 0], &pairs, 1)?;
    let read = blend.forward_binding_attention(&X, [2, 5], &pairs, 1, &fit)?;
    assert_eq!(read.logits.data().len(), 22);
    m.limits.max_logit_elements = 21;
    let [a, b, c] = experts(&m);
    let tight = a.blend(&b, &c, P.to_vec())?;
    assert!(tight
        .fit_binding_attention(&X, [2, 5], &[7, 0], &pairs, 1)
        .is_err());
    assert!(tight
        .forward_binding_attention(&X, [2, 5], &pairs, 1, &fit)
        .is_err());
    Ok(())
}

#[test]
fn matched_attention_rejects_broken_counterfactuals() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let blend = a.blend(&b, &c, P.to_vec())?;
    let ids = [2, 1, 0, 3, 2, 6, 0, 3];
    let fit = |x: &[usize], n, y: &[usize], cue| {
        blend.fit_matched_binding_attention(x, [n, 4], y, &[7, 1, 9, 0], cue)
    };
    let y = [7, 0];
    assert!(fit(&ids, 2, &y, 1).is_ok());
    for bad in [&[7, 7][..], &[7, 1], &[7, 8], &[7], &[7, 0, 7]] {
        assert!(fit(&ids, 2, bad, 1).is_err());
    }
    assert!(fit(&ids[..4], 1, &y[..1], 1).is_err());
    assert!(fit(&ids[..7], 2, &y, 1).is_err());
    assert!(fit(&ids, 2, &y, 4).is_err());
    for i in [0, 2, 3, 4, 6, 7] {
        let mut bad = ids;
        bad[i] += 1;
        assert!(fit(&bad, 2, &y, 1).is_err());
    }
    assert!(fit(&ids[..4].repeat(2), 2, &y, 1).is_err());
    let pairs = [7, 1, 9, 0];
    let calibrate = |x: &[usize], y: &[usize], p: &[f32]| {
        blend.calibrate_matched_binding_attention(x, [2, 4], y, &pairs, 1, p)
    };
    let mut silent = vec![0.; blend.binding_attention_parameter_count()?];
    silent[0] = 1.;
    assert_eq!(calibrate(&ids, &y, &silent)?, silent);
    assert!(calibrate(&ids, &[7, 1], &silent).is_err());
    assert!(calibrate(&ids[..4].repeat(2), &y, &silent).is_err());
    assert!(calibrate(&ids[..7], &y, &silent).is_err());
    assert!(calibrate(&ids, &y, &silent[1..]).is_err());
    silent[0] = f32::NAN;
    assert!(calibrate(&ids, &y, &silent).is_err());
    Ok(())
}

#[test]
fn cue_probe_matches_full_decoder_before_bias_without_running_the_vocab_head() -> CausalLmResult<()>
{
    #[cfg(not(target_arch = "wasm32"))]
    use crate::causal_lm::decoder::work_counts;
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let pairs = [7, 1, 9, 0];
    let prompts = [2, 2, 2, 4, 4, 4, 4, 2];
    for source in [
        QueryScoreBasis::Metric,
        QueryScoreBasis::SignedCosine,
        QueryScoreBasis::SignedTangent,
        QueryScoreBasis::SignedPoincare,
        QueryScoreBasis::OddPoincare,
        QueryScoreBasis::OddPoincarePast,
    ] {
        // The first expert only retains an axis. Use the second, just as
        // in a full binding scan, even under a nondefault selector.
        let blend = a
            .blend(&b.with_score_basis(source)?, &c, P.to_vec())?
            .with_key_tilt();
        let head = vec![0.; blend.binding_attention_parameter_count()?];
        let reader = blend.calibrate_binding_readout(
            &[2, 1, 0, 3, 2, 6, 0, 3],
            [2, 4],
            &[7, 9],
            &pairs,
            1,
            &head,
        )?;
        for cue in 0..5 {
            let (scores, lags) = blend.full_cue_scores(&X, [2, 5], &pairs, cue, &head)?;
            #[cfg(not(target_arch = "wasm32"))]
            work_counts::take();
            assert_eq!(reader.cue_match_scores(&X, [2, 5], cue)?, scores);
            assert_eq!(reader.cue_match_lags(&X, [2, 5], cue)?, lags);
            assert!(lags.iter().all(|&lag| lag <= cue));
            #[cfg(not(target_arch = "wasm32"))]
            assert_eq!(work_counts::take(), [0, 0, 0]);
        }
        assert_eq!(reader.mine_cue_negatives(&prompts, [2, 4], 2)?, [4, 2]);
        assert!(reader.cue_contrast_input_count([4097, 4], 1).is_err());
        assert!(reader.cue_contrast_input_count([2, 4], usize::MAX).is_err());
        assert!(reader.mine_cue_negatives(&prompts[..7], [2, 4], 2).is_err());
        assert!(reader.mine_cue_negatives(&[2; 8], [2, 4], 2).is_err());
        assert!(reader
            .mine_cue_negatives(&[2, 2, 4, 4, 4, 4, 2, 2], [2, 4], 2)
            .is_err());
    }
    Ok(())
}

fn check_record_boundary(
    blend: &QueryGeometryBlend,
    parent: &QueryBindingReadout,
    examples: &[usize],
) -> CausalLmResult<()> {
    let (old, pin) = parent.checkpoint()?;
    let wrap = |tag: u8, token: u32, gain: f32, body: &[u8]| {
        [
            &b"STQBRO15"[..],
            &[tag],
            &token.to_le_bytes(),
            &gain.to_le_bytes(),
            body,
        ]
        .concat()
    };
    let load =
        |p: &[u8]| blend.restore_binding_readout(p, &format!("sha256:{:x}", Sha256::digest(p)));
    let bytes = wrap(1, 6, 2., &old);
    for bad in [
        wrap(0, 6, 1., &old),
        wrap(4, 6, 1., &old),
        wrap(1, 1, 1., &old),
        wrap(2, 11, 1., &old),
        wrap(3, 6, 1., &old[13..]),
        wrap(2, 6, 1., &bytes),
    ] {
        assert!(load(&bad).is_err());
    }
    for n in 8..=17 {
        assert!(load(&bytes[..n]).is_err());
    }
    for v in [0., -1., 8_f32.next_up(), f32::INFINITY, f32::NAN] {
        assert!(load(&wrap(1, 6, v, &old)).is_err());
    }
    assert!(blend.restore_binding_readout(&bytes, &pin).is_err());
    let uniform = QueryRecordBoundary::Uniform;
    for bad in [&[1, 9][..], &[1], &[1, 11], &[5, 6], &[6, 6]] {
        assert!(parent
            .calibrate_record_boundary(examples, [2, 5], bad, 4, 6, uniform)
            .is_err());
    }
    let child = load(&bytes)?;
    assert_eq!(child.checkpoint()?.0, bytes);
    assert_eq!(child.record_boundary_rule(), Some(uniform));
    assert_eq!(child.record_direction_gain(), 0.);
    assert!(child.record_direction_pairs().is_empty());
    let directed = |gain: f32, tokens: &[u32], body: &[u8]| {
        let mut p = b"STQBRO18".to_vec();
        p.extend_from_slice(&gain.to_le_bytes());
        p.extend_from_slice(&((tokens.len() / 2) as u32).to_le_bytes());
        p.extend(tokens.iter().flat_map(|x| x.to_le_bytes()));
        p.extend_from_slice(body);
        p
    };
    let references = [2, 5, 4, 10];
    let tagged = directed(1., &references, &bytes);
    for n in 8..32 {
        assert!(load(&tagged[..n]).is_err());
    }
    for bad in [0., -0., 8_f32.next_up(), f32::NAN, f32::INFINITY] {
        assert!(load(&directed(bad, &references, &bytes)).is_err());
    }
    for bad in [
        &[][..],
        &[4, 5, 2, 10],
        &[2, 5, 2, 10],
        &[2, 5, 4, 5],
        &[2, 4, 4, 10],
        &[2, 2],
        &[2, 11],
        &[2, 1],
        &[6, 5],
    ] {
        assert!(load(&directed(1., bad, &bytes)).is_err());
    }
    assert!(load(&directed(1., &references, &tagged)).is_err());
    assert!(load(&directed(1., &references, &old)).is_err());
    let oriented = load(&tagged)?;
    assert!(!oriented.uses_fused_record_direction());
    assert!(!child.uses_fused_record_direction());
    let mut fused = tagged.clone();
    fused[..8].copy_from_slice(b"STQBRO19");
    let joint = load(&fused)?;
    assert!(joint.uses_fused_record_direction());
    assert_eq!(
        joint.record_direction_gain(),
        oriented.record_direction_gain()
    );
    assert_eq!(
        joint.record_direction_pairs(),
        oriented.record_direction_pairs()
    );
    assert_eq!(joint.checkpoint()?.0, fused);
    assert!(joint.record_direction_triples().is_empty());
    let consensus = |refs: &[u32], body: &[u8]| {
        let mut data = directed(1., refs, body);
        data[..8].copy_from_slice(b"STQBRO20");
        data[12..16].copy_from_slice(&((refs.len() / 3) as u32).to_le_bytes());
        data
    };
    let encoded = consensus(&[2, 5, 10], &bytes);
    let dual = load(&encoded)?;
    // The full 11-token fixture leaves only four spare IDs. Omit the
    // last item (8, 3) to make room for a pair and a disjoint triple.
    let two_items = &bytes[..bytes.len() - 12];
    assert_eq!(load(two_items)?.checkpoint()?.0, two_items);
    let mixed = |count: u32, refs: &[u32]| {
        let mut data = b"STQBRO21".to_vec();
        data.extend_from_slice(&1_f32.to_le_bytes());
        data.extend_from_slice(&2_u32.to_le_bytes());
        data.extend_from_slice(&count.to_le_bytes());
        data.extend(refs.iter().flat_map(|x| x.to_le_bytes()));
        data.extend_from_slice(two_items);
        data
    };
    let entries = [4, 5, 2, 3, 10];
    let combined = mixed(1, &entries);
    assert!(load(&[&combined[..40], &bytes].concat()).is_err()); // 3 is an item here
    let restored = load(&combined)?;
    assert!(restored.uses_fused_record_direction());
    assert_eq!(restored.record_direction_pairs(), &[4, 5]);
    assert_eq!(restored.record_direction_triples(), &[2, 3, 10]);
    assert_eq!(restored.checkpoint()?.0, combined);
    for n in 8..=40 {
        assert!(load(&combined[..n]).is_err());
    }
    for count in [0, 2, u32::MAX] {
        assert!(load(&mixed(count, &entries)).is_err());
    }
    for bad in [
        [4, 5, 4, 3, 10],
        [4, 5, 2, 5, 10],
        [4, 5, 2, 10, 3],
        [4, 6, 2, 3, 10],
    ] {
        assert!(load(&mixed(1, &bad)).is_err());
    }
    let source = [2, 5, 90, 10, 91];
    let contrast = [2, 4, 5];
    assert!(child.resolve_record_directions(&source, &contrast).is_err()); // reused reference
    assert!(child
        .resolve_record_directions(&[2, 5, 90, 10, 90], &contrast)
        .is_err());
    assert!(child
        .resolve_record_directions(&source, &[2, 4, 11])
        .is_err());
    assert!(child
        .resolve_record_directions(&source, &[2, 4, 6])
        .is_err());
    assert!(child
        .resolve_record_directions(&source, &[2, 4, 1])
        .is_err());
    assert!(dual.resolve_record_directions(&source, &contrast).is_err());
    assert_eq!(child.checkpoint()?.0, bytes);
    assert!(dual.uses_fused_record_direction());
    assert!(dual.record_direction_pairs().is_empty());
    assert_eq!(dual.record_direction_triples(), &[2, 5, 10]);
    assert_eq!(dual.checkpoint()?.0, encoded);
    for n in 8..=28 {
        assert!(load(&encoded[..n]).is_err());
    }
    for bad in [
        [2, 10, 5],
        [2, 5, 5],
        [2, 2, 10],
        [2, 1, 5],
        [2, 5, 6],
        [2, 5, 11],
    ] {
        assert!(load(&consensus(&bad, &bytes)).is_err());
    }
    for body in [&old, &tagged, &fused, &encoded] {
        assert!(load(&consensus(&[2, 5, 10], body)).is_err());
    }
    let fit = |refs: &[usize]| {
        child.calibrate_consensus_record_direction(examples, [2, 5], &[1, 6], 4, refs)
    };
    for bad in [&[][..], &[2, 5], &[2, 5, 5], &[2, 5, 10, 4], &[0; 769]] {
        assert!(fit(bad).is_err());
    }
    assert_eq!(fit(&[2, 10, 5])?.checkpoint()?.0, bytes);
    assert!(dual
        .calibrate_consensus_record_direction(examples, [2, 5], &[1, 6], 4, &[2, 5, 10])
        .is_err());
    assert_eq!(oriented.checkpoint()?.0, tagged);
    assert!(blend
        .restore_binding_readout(&fused, &oriented.checkpoint()?.1)
        .is_err());
    for n in 8..32 {
        assert!(load(&fused[..n]).is_err());
    }
    for body in [&tagged, &fused, &old] {
        assert!(load(&[&fused[..32], body].concat()).is_err());
    }
    assert!(oriented
        .calibrate_fused_record_direction(examples, [2, 5], &[1, 6], 4, &[2, 5])
        .is_err());
    assert!(joint
        .calibrate_record_direction(examples, [2, 5], &[1, 6], 4, &[2, 5])
        .is_err());
    assert_eq!(oriented.record_direction_gain(), 1.);
    assert_eq!(oriented.record_direction_pairs(), &[2, 5, 4, 10]);
    assert_eq!(oriented.checkpoint()?.0, tagged);
    for bad in [&[2, 5, 4][..], &[2, 5, 4, 10, 5, 2]] {
        assert!(child
            .calibrate_record_direction(examples, [2, 5], &[1, 6], 4, bad)
            .is_err());
    }
    assert!(oriented
        .calibrate_record_direction(examples, [2, 5], &[1, 6], 4, &[2, 5])
        .is_err());
    assert!(child
        .calibrate_record_direction(examples, [2, 5], &[6, 6], 4, &[2, 5])
        .is_err());
    // Both queries exactly match an anchor: no direction, no update.
    let declined =
        child.calibrate_record_direction(examples, [2, 5], &[1, 6], 4, &[2, 5, 4, 10])?;
    assert_eq!(declined.checkpoint()?.0, bytes);
    let unfused =
        child.calibrate_fused_record_direction(examples, [2, 5], &[1, 6], 4, &[2, 5, 4, 10])?;
    assert_eq!(unfused.checkpoint()?.0, bytes);
    assert!(!unfused.uses_fused_record_direction());
    let same = oriented.forward(examples, [2, 5], 4)?;
    assert_eq!(
        joint.forward(examples, [2, 5], 4)?.logits.data(),
        same.logits.data()
    );
    assert_eq!(
        same.logits.data(),
        child.forward(examples, [2, 5], 4)?.logits.data()
    );
    for (i, x) in examples.chunks_exact(5).enumerate() {
        let ctx = blend.prefill(x.to_vec(), 4096)?;
        assert_eq!(
            oriented.cached(&ctx, 4)?.logits.data(),
            &same.logits.data()[i * 11..(i + 1) * 11]
        );
        assert_eq!(
            joint.cached(&ctx, 4)?.logits.data(),
            &same.logits.data()[i * 11..(i + 1) * 11]
        );
        assert_eq!(
            dual.cached(&ctx, 4)?.logits.data(),
            &same.logits.data()[i * 11..(i + 1) * 11]
        );
    }
    assert_eq!(child.record_boundary_reject(), Some(6));
    assert_eq!(child.record_boundary_gain(), 2.);
    assert!(child
        .calibrate_record_boundary(examples, [2, 5], &[1, 6], 4, 6, uniform)
        .is_err());
    let before = parent.forward(examples, [2, 5], 4)?;
    let weights = parent.cue_lift_weights(examples, [2, 5], 4)?;
    assert_eq!(child.record_boundary_pivot(), None);
    let signed = |tag: u8, pivot: f32| {
        [
            &b"STQBRO16"[..],
            &[tag],
            &6_u32.to_le_bytes(),
            &2_f32.to_le_bytes(),
            &pivot.to_le_bytes(),
            &old,
        ]
        .concat()
    };
    for bad in [0., 1., -0.1, 1.1, f32::INFINITY, f32::NAN] {
        assert!(load(&signed(5, bad)).is_err());
        assert!(load(&signed(6, bad)).is_err());
    }
    for tag in [0, 1, 2, 3, 7, u8::MAX] {
        assert!(load(&signed(tag, 0.5)).is_err());
    }
    for tag in [4, 5, 6] {
        assert!(load(&wrap(tag, 6, 2., &old)).is_err());
        let payload = signed(tag, 0.5);
        for n in 8..=21 {
            assert!(load(&payload[..n]).is_err());
        }
        let r = load(&payload)?;
        assert_eq!(r.record_boundary_pivot(), Some(0.5));
        if tag == 6 {
            assert_eq!(
                r.record_boundary_rule(),
                Some(QueryRecordBoundary::SignedGeometricMobius)
            );
        }
        assert_eq!(r.checkpoint()?.0, payload);
        let full = r.forward(examples, [2, 5], 4)?;
        let (read, lift, lags) = r.forward_with_cue(examples, [2, 5], 4)?;
        assert_eq!(read.logits.data(), full.logits.data());
        assert_eq!(read.weights, full.weights);
        assert_eq!(lift, r.cue_lift_weights(examples, [2, 5], 4)?);
        assert_eq!(lags, r.cue_match_lags(examples, [2, 5], 4)?);
        assert_eq!(full.weights, before.weights);
        for (i, x) in examples.chunks_exact(5).enumerate() {
            let ctx = blend.prefill(x[..4].to_vec(), 4096)?.with_suffix(&x[4..])?;
            let mut expected = before.logits.data()[i * 11..(i + 1) * 11].to_vec();
            let c = f64::from(weights[i]);
            let scale = if tag == 4 { 0.75 } else { 1. - 0.5 * c };
            expected[6] = (f64::from(expected[6]) - 2. * c * (c - 0.5) / scale) as f32;
            assert_eq!(r.cached(&ctx, 4)?.logits.data(), expected.as_slice());
            assert_eq!(
                &full.logits.data()[i * 11..(i + 1) * 11],
                expected.as_slice()
            );
        }
    }
    let after = child.forward(examples, [2, 5], 4)?;
    assert_eq!(before.weights, after.weights);
    for (i, x) in examples.chunks_exact(5).enumerate() {
        let ctx = blend.prefill(x[..4].to_vec(), 4096)?.with_suffix(&x[4..])?;
        let mut expected = before.logits.data()[i * 11..(i + 1) * 11].to_vec();
        expected[6] = (f64::from(expected[6]) - 2. * f64::from(weights[i])) as f32;
        assert_eq!(
            &after.logits.data()[i * 11..(i + 1) * 11],
            expected.as_slice()
        );
        assert_eq!(child.cached(&ctx, 4)?.logits.data(), expected.as_slice());
    }
    assert_eq!(parent.checkpoint()?.0, old);
    Ok(())
}

fn check_record_alias_round_trip(
    blend: &QueryGeometryBlend,
    parent: &QueryBindingReadout,
    no_contrast: &[u8],
) -> CausalLmResult<()> {
    let rule = QueryRecordAlias::Mentioned;
    let examples = [2, 1, 4, 9, 2, 2, 1, 4, 9, 4];
    let (old, pin) = parent.checkpoint()?;
    let wrap = |tag: u8, gain: f32, body: &[u8]| {
        [&b"STQBRO14"[..], &[tag], &gain.to_le_bytes(), body].concat()
    };
    let load =
        |p: &[u8]| blend.restore_binding_readout(p, &format!("sha256:{:x}", Sha256::digest(p)));
    let bytes = wrap(1, 2., &old);
    for bad in [
        wrap(0, 1., &old),
        wrap(3, 1., &old),
        wrap(1, 1., &bytes),
        wrap(1, 1., no_contrast),
    ] {
        assert!(load(&bad).is_err());
    }
    for n in 8..=13 {
        assert!(load(&bytes[..n]).is_err());
    }
    for g in [-0., 0., -1., 8_f32.next_up(), f32::INFINITY, f32::NAN] {
        assert!(load(&wrap(2, g, &old)).is_err());
    }
    assert!(blend.restore_binding_readout(&bytes, &pin).is_err());
    let child = load(&bytes)?;
    assert_eq!(child.checkpoint()?.0, bytes);
    assert_eq!(child.record_alias_rule(), Some(rule));
    assert_eq!(child.record_alias_gain(), 2.);
    check_record_boundary(blend, &child, &examples)?;
    assert_eq!(parent.record_alias_rule(), None);
    assert_eq!(parent.record_alias_gain(), 0.);
    assert!(child
        .calibrate_record_aliases(&examples, [2, 5], &[1, 6], 4, rule)
        .is_err());
    assert!(child
        .calibrate_cue_response(&examples, [2, 5], &[1, 6], 4, QueryCueResponse::Mobius)
        .is_err());
    assert!(child
        .calibrate_record_mass(&examples, [2, 5], &[1, 6], 4)
        .is_err());
    for bad in [&[1, 9][..], &[1], &[1, 11], &[5, 6], &[8, 6]] {
        assert!(parent
            .calibrate_record_aliases(&examples, [2, 5], bad, 4, rule)
            .is_err());
    }
    let no_change = parent.calibrate_record_aliases(&examples, [2, 5], &[7, 6], 4, rule)?;
    assert_eq!(no_change.checkpoint()?.0, old);
    let before = parent.forward(&examples, [2, 5], 4)?;
    for (r, sign) in [(child, 1.), (load(&wrap(2, 2., &old))?, -1.)] {
        let out = r.forward(&examples, [2, 5], 4)?;
        assert_eq!(before.weights, out.weights);
        for (i, x) in examples.chunks_exact(5).enumerate() {
            let ctx = blend.prefill(x[..4].to_vec(), 4096)?.with_suffix(&x[4..])?;
            let raw = ctx.logit_values().to_vec();
            let z = &before.logits.data()[i * 11..(i + 1) * 11];
            let y = &out.logits.data()[i * 11..(i + 1) * 11];
            assert!((y[1] - y[7] - (z[1] - z[7]) - sign * 2.).abs() < 1e-5);
            assert!((y[9] - y[0] - (z[9] - z[0]) - 2.).abs() < 1e-5);
            for id in [2, 3, 4, 5, 6, 8, 10] {
                assert_eq!(y[id], z[id]);
            }
            assert_eq!(r.cached(&ctx, 4)?.logits.data(), y);
            assert_eq!(parent.cached(&ctx, 4)?.logits.data(), z);
            assert_eq!(ctx.logit_values(), raw);
        }
        for other in [7, 6] {
            let missing = [2, 1, 4, other, 2];
            assert_eq!(
                r.forward(&missing, [1, 5], 4)?.logits.data(),
                parent.forward(&missing, [1, 5], 4)?.logits.data()
            );
        }
    }
    Ok(())
}

#[test]
fn record_contrast_learns_a_relative_move_and_rejects_bad_layouts() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let blend = a.blend(&b, &c, P.to_vec())?;
    let examples = [2, 7, 4, 9, 2, 2, 7, 4, 9, 4];
    let params = vec![0.; blend.binding_attention_parameter_count()?];
    let reader = blend.calibrate_binding_readout(
        &examples,
        [2, 5],
        &[7, 9],
        &[7, 1, 9, 0, 8, 3],
        4,
        &params,
    )?;
    let site = reader.with_cue_swap_site(0, 2, 0)?;
    // Install a pooled, positive curve without an item-mass lift.
    let (mut bytes, _) = site.checkpoint()?;
    let gain_at = bytes.len() - 3 * 12 - 4;
    bytes[gain_at..gain_at + 4].copy_from_slice(&1f32.to_le_bytes());
    bytes[20..28].copy_from_slice(b"STQBRO04");
    bytes.splice(
        99..99,
        [0f32, 1., 2.].into_iter().flat_map(f32::to_le_bytes),
    );
    let load =
        |p: &[u8]| blend.restore_binding_readout(p, &format!("sha256:{:x}", Sha256::digest(p)));
    let base = load(&bytes)?;
    let fit = |r: &QueryBindingReadout, t: &[usize], o| {
        r.calibrate_record_contrast(&examples, [2, 5], t, 4, o)
    };
    assert!(fit(&site, &[7, 9], 1).is_err());
    assert!(fit(&base, &[7, 9], 0).is_err());
    assert!(fit(&base, &[7, 9], 2).is_err());
    assert!(fit(&base, &[7, 8], 1).is_err());
    assert!(fit(&base, &[7, 1], 1).is_err());
    assert_eq!(fit(&base, &[9, 7], 1)?.checkpoint()?.0, bytes);
    let fitted = fit(&base, &[1, 9], 1)?;
    assert_eq!(fitted.record_contrast_gain(), 8.);
    assert_eq!(fitted.record_item_offset(), Some(1));
    assert_eq!(base.record_item_offset(), None);
    assert_eq!(fitted.item_mass_gain(), 0.);
    assert!(fit(&fitted, &[7, 9], 1).is_err());
    assert!(fitted
        .calibrate_adaptive_item_mass(&examples, [2, 5], &[7, 6], 4)
        .is_err());
    let (payload, pin) = fitted.checkpoint()?;
    assert_eq!(&payload[..8], b"STQBRO11");
    assert_eq!(&payload[16..], bytes);
    let restored = blend.restore_binding_readout(&payload, &pin)?;
    let prior = base.forward(&examples, [2, 5], 4)?;
    assert_eq!(restored.record_mass_mix(), 0.);
    assert!(restored
        .calibrate_record_mass(&examples, [2, 5], &[7, 6], 4)
        .is_err());
    let wrap = |mix: f32, old: &[u8]| [&b"STQBRO12"[..], &mix.to_le_bytes(), old].concat();
    assert!(load(&wrap(0.5, &payload)).is_err()); // no common lift
    let mut lifted = payload.clone();
    let common = 16 + 20 + 79; // record, fixed site, curve header
    lifted[common..common + 4].copy_from_slice(&2_f32.to_le_bytes());
    let control = load(&lifted)?;
    assert_eq!(control.checkpoint()?.0, lifted);
    for bad in [0., -0., -1., 1.01, f32::NAN, f32::INFINITY] {
        assert!(load(&wrap(bad, &lifted)).is_err());
    }
    let mixed = wrap(0.5, &lifted);
    for len in 8..=12 {
        assert!(load(&mixed[..len]).is_err());
    }
    assert!(load(&wrap(1., &mixed)).is_err());
    assert!(load(&wrap(1., &lifted[16..])).is_err());
    let active = load(&mixed)?;
    assert_eq!(active.record_mass_mix(), 0.5);
    assert_eq!(active.read_batch_size(2, 5, 4)?, 2);
    assert!(active.read_batch_size(2, 5, 3).is_err());
    assert!(active.read_batch_size(2, 5, 5).is_err());
    assert!(active.read_batch_size(0, 5, 4).is_err());
    let rows = active.read_batch_size(usize::MAX, 5, 4)?;
    assert!(rows >= 2 && rows < usize::MAX);
    assert_eq!(active.read_batch_size(rows + 1, 5, 4)?, rows);
    assert!(
        active.input_count([rows + 1, 5]).is_err()
            || blend
                .check_binding_scan([rows + 1, 5], active.pairs(), 4)
                .is_err()
    );
    let respond = |kind: u8, mix: f32, inner: &[u8]| {
        [&b"STQBRO13"[..], &[kind], &mix.to_le_bytes(), inner].concat()
    };
    for bad in [0., -0., -1., 1.01, f32::NAN, f32::INFINITY] {
        assert!(load(&respond(1, bad, &mixed)).is_err());
    }
    let tagged = respond(1, 0.5, &mixed);
    for n in 0..=13 {
        assert!(load(&tagged[..n]).is_err());
    }
    for bad in [
        respond(0, 1., &mixed),
        respond(3, 1., &mixed),
        respond(2, 1., &tagged),
        respond(1, 0.5, &payload),
        respond(1, 0.5, &bytes),
    ] {
        assert!(load(&bad).is_err());
    }
    let mobilized = load(&tagged)?;
    check_record_alias_round_trip(&blend, &mobilized, &bytes)?;
    check_record_alias_round_trip(&blend, &control, &bytes)?;
    assert_eq!(mobilized.cue_response(), Some(QueryCueResponse::Mobius));
    assert_eq!(mobilized.cue_response_mix(), 0.5);
    assert_eq!(mobilized.checkpoint()?.0, tagged);
    assert!(mobilized
        .calibrate_cue_response(&examples, [2, 5], &[7, 6], 4, QueryCueResponse::Mobius)
        .is_err());
    assert!(load(&respond(2, 1., &lifted))?
        .calibrate_record_mass(&examples, [2, 5], &[7, 6], 4)
        .is_err());
    for old in [&lifted[16..], &lifted, &mixed] {
        let parent = load(old)?;
        assert_eq!(parent.cue_response(), None);
        assert_eq!(parent.cue_response_mix(), 0.);
        let observed = parent.cue_match_scores(&examples, [2, 5], 4)?;
        let original = parent.forward(&examples, [2, 5], 4)?;
        for kind in [QueryCueResponse::Mobius, QueryCueResponse::ClippedLinear] {
            let r = load(&respond(kind as u8, 1., old))?;
            assert_eq!(r.cue_match_scores(&examples, [2, 5], 4)?, observed);
            let weights = r.cue_lift_weights(&examples, [2, 5], 4)?;
            let full = r.forward(&examples, [2, 5], 4)?;
            assert_eq!(original.weights, full.weights);
            for i in 0..2 {
                let c = observed[i];
                let expected = match kind {
                    QueryCueResponse::Mobius => 2. * c / (1. + c * c),
                    QueryCueResponse::ClippedLinear => (2. * c).min(1.),
                };
                assert!((weights[i] - expected).abs() < 2e-7);
                let row = &examples[i * 5..(i + 1) * 5];
                let ctx = blend
                    .prefill(row[..4].to_vec(), 4096)?
                    .with_suffix(&row[4..])?;
                let cached = r.cached(&ctx, 4)?;
                assert_eq!(
                    cached.logits.data(),
                    &full.logits.data()[i * 11..(i + 1) * 11]
                );
                for id in 0..11 {
                    if !r.pairs().contains(&id) {
                        assert_eq!(
                            cached.logits.data()[id],
                            original.logits.data()[i * 11 + id]
                        );
                    }
                }
            }
            for bad in [&[7, 9][..], &[4, 6], &[7, 11], &[6]] {
                assert!(parent
                    .calibrate_cue_response(&examples, [2, 5], bad, 4, kind)
                    .is_err());
            }
            let fitted = parent.calibrate_cue_response(&examples, [2, 5], &[7, 6], 4, kind)?;
            assert_eq!(parent.checkpoint()?.0, old);
            let saved = fitted.checkpoint()?.0;
            assert_eq!(load(&saved)?.checkpoint()?.0, saved);
        }
    }
    assert_eq!(active.checkpoint()?.0, mixed);
    assert_eq!(active.item_mass_gain(), control.item_mass_gain());
    assert_eq!(
        active.record_contrast_gain(),
        control.record_contrast_gain()
    );
    assert!(active
        .calibrate_record_mass(&examples, [2, 5], &[7, 6], 4)
        .is_err());
    for bad in [&[7, 9][..], &[5, 6], &[7, 11], &[7]] {
        assert!(control
            .calibrate_record_mass(&examples, [2, 5], bad, 4)
            .is_err());
    }
    let no_change = [2, 7, 2, 9, 2, 2, 7, 2, 9, 4];
    let rejected = control.calibrate_record_mass(&no_change, [2, 5], &[7, 6], 4)?;
    assert_eq!(rejected.checkpoint()?.0, lifted);
    let adjusted = active.forward(&examples, [2, 5], 4)?;
    let original_lift = control.forward(&examples, [2, 5], 4)?;
    assert_eq!(adjusted.weights, original_lift.weights);
    assert_ne!(adjusted.logits.data(), original_lift.logits.data());
    let out = restored.forward(&examples, [2, 5], 4)?;
    assert_eq!(out.weights, prior.weights);
    for (i, (before, after)) in prior
        .logits
        .data()
        .chunks_exact(11)
        .zip(out.logits.data().chunks_exact(11))
        .enumerate()
    {
        assert!(after[[7, 9][i]] > before[[7, 9][i]]);
        assert!(after[[9, 7][i]] < before[[9, 7][i]]);
        for id in [2, 3, 4, 5, 6, 8, 10] {
            assert_eq!(before[id], after[id]);
        }
        let ctx = blend
            .prefill(examples[i * 5..i * 5 + 4].to_vec(), 4096)?
            .with_suffix(&examples[i * 5 + 4..i * 5 + 5])?;
        let original = ctx.logit_values().to_vec();
        let cached = active.cached(&ctx, 4)?;
        assert_eq!(
            cached.logits.data(),
            &adjusted.logits.data()[i * 11..(i + 1) * 11]
        );
        let dz = cached.logits.data()[7] - after[7];
        assert!((-1e-5..=2.00001).contains(&dz));
        for id in 0..11 {
            let shift = cached.logits.data()[id] - after[id];
            if active.pairs().contains(&id) {
                assert!((shift - dz).abs() < 1e-5);
            } else {
                assert_eq!(shift, 0.);
            }
        }
        assert_eq!(restored.cached(&ctx, 4)?.logits.data(), after);
        assert_eq!(fitted.cached(&ctx, 4)?.logits.data(), after);
        assert_eq!(ctx.logit_values(), original);
    }
    for x in [[2, 7, 4, 1, 2], [2, 7, 4, 6, 2], [2, 7, 2, 9, 2]] {
        assert_eq!(
            restored.forward(&x, [1, 5], 4)?.logits.data(),
            base.forward(&x, [1, 5], 4)?.logits.data()
        );
    }
    for n in 8..=16 {
        assert!(load(&payload[..n]).is_err());
    }
    for (at, bits) in [
        (8, 0),
        (8, u32::MAX),
        (12, 0),
        (12, 9f32.to_bits()),
        (12, f32::NAN.to_bits()),
    ] {
        let mut bad = payload.clone();
        bad[at..at + 4].copy_from_slice(&bits.to_le_bytes());
        assert!(load(&bad).is_err());
    }
    assert!(load(&[&payload[..16], &payload[..]].concat()).is_err());
    assert!(load(&[&payload[..16], &bytes[20..]].concat()).is_err());
    Ok(())
}

#[test]
fn cue_route_learns_from_presence_only_and_restores_without_examples() -> CausalLmResult<()> {
    let model = gradient_model();
    let [a, b, c] = experts(&model);
    let blend = a.blend(&b, &c, P.to_vec())?;
    let head = vec![0.; blend.binding_attention_parameter_count()?];
    let reader = blend
        .calibrate_binding_readout(
            &[2, 1, 0, 3, 2, 6, 0, 3],
            [2, 4],
            &[7, 9],
            &[7, 1, 9, 0],
            1,
            &head,
        )?
        .with_cue_swap(0, 2)?;
    let ids = [2, 2, 2, 2, 2, 2, 2, 2, 2, 4].repeat(4);
    let labels = [1, 0].repeat(4);
    let fitted = reader.calibrate_cue_route(&ids, [8, 5], &labels, 4)?;
    assert!(fitted.has_cue_calibration());
    assert!(!fitted.uses_cue_match());
    // Each aligned pair has the same token; word agreement cannot break a tie.
    assert_eq!(fitted.cue_route_weight(), Some(0.));
    let (bytes, id) = fitted.checkpoint()?;
    assert_eq!(&bytes[..8], b"STQBRO10");
    let restored = blend.restore_binding_readout(&bytes, &id)?;
    let scores = restored.cue_match_scores(&ids, [8, 5], 4)?;
    assert!(scores[0] > scores[1]);
    assert_eq!(scores, fitted.cue_match_scores(&ids, [8, 5], 4)?);
    assert!(restored.cue_route_fields().is_empty());
    for fields in [&[][..], &[0], &[0, 0], &[1, 0], &[0, 2]] {
        assert!(reader
            .calibrate_cue_route_fields(&ids, [8, 5], &labels, 4, fields)
            .is_err());
    }
    let restricted = reader.calibrate_cue_route_fields(&ids, [8, 5], &labels, 4, &[0, 1])?;
    let (schema, pin) = restricted.checkpoint()?;
    assert_eq!(&schema[..8], b"STQBRO17");
    let loaded = blend.restore_binding_readout(&schema, &pin)?;
    assert_eq!(loaded.cue_route_fields(), &[0, 1]);
    assert_eq!(loaded.cue_route_weight(), fitted.cue_route_weight());
    assert_eq!(loaded.cue_match_scores(&ids, [8, 5], 4)?, scores);
    assert_eq!(loaded.checkpoint()?, (schema, pin));
    assert!(loaded
        .calibrate_cue_route_fields(&ids, [8, 5], &labels, 4, &[0, 1])
        .is_err());
    assert!(restored
        .calibrate_cue_route(&ids, [8, 5], &labels, 4)
        .is_err());
    Ok(())
}

#[test]
fn cue_swap_reencodes_only_the_swapped_match_and_pins_the_span() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let blend = a.blend(&b, &c, P.to_vec())?;
    let ids = [2, 1, 0, 3, 2, 6, 0, 3];
    let mut head = vec![0.; blend.binding_attention_parameter_count()?];
    head[0] = 1.;
    let reader = blend.calibrate_binding_readout(&ids, [2, 4], &[7, 9], &[7, 1, 9, 0], 1, &head)?;
    let paired = reader.with_cue_swap(1, 1)?;
    assert_eq!(reader.cue_swap(), None);
    assert_eq!(paired.cue_swap(), Some([1, 1]));
    assert!(reader.with_cue_swap(usize::MAX, 1).is_err());
    assert!(reader.with_cue_swap(0, usize::MAX).is_err());
    assert!(paired.with_cue_swap(0, 1).is_err());
    assert!(paired.cue_contrast_input_count([2, 4], 3).is_err());
    assert!(paired
        .calibrate_item_mass(&ids, [2, 4], &[7, 2], 3)
        .is_err());
    assert!(paired.forward(&X, [2, 5], 2).is_err());
    assert!(paired.cue_match_scores(&X, [2, 5], 2).is_err());
    let mut exchanged = X;
    for row in exchanged.chunks_exact_mut(5) {
        row.swap(1, 2);
    }
    let scores = paired.cue_match_scores(&X, [2, 5], 3)?;
    let lags = paired.cue_match_lags(&X, [2, 5], 3)?;
    assert_eq!(scores, paired.cue_match_scores(&exchanged, [2, 5], 3)?);
    assert_eq!(lags, paired.cue_match_lags(&exchanged, [2, 5], 3)?);
    let left = reader.cue_match_scores(&X, [2, 5], 3)?;
    let right = reader.cue_match_scores(&exchanged, [2, 5], 3)?;
    for i in 0..2 {
        assert_eq!(
            scores[i],
            if left[i] == 0. || right[i] == 0. {
                0.
            } else {
                0.5 * (left[i] + right[i])
            }
        );
    }
    let (bytes, pin) = paired.checkpoint()?;
    assert_eq!(&bytes[..8], b"STQBRO08");
    assert_eq!(&bytes[16..], reader.checkpoint()?.0);
    let check = |payload: &[u8]| {
        let hash = format!("sha256:{:x}", Sha256::digest(payload));
        blend.restore_binding_readout(payload, &hash)
    };
    assert_eq!(paired.cue_sites(), None);
    assert!(reader.with_cue_swap_site(1, 1, 1).is_err());
    assert!(reader.with_cue_swap_site(0, 2, usize::MAX).is_err());
    let site = reader.with_cue_swap_site(0, 2, 1)?;
    assert_eq!(site.cue_sites(), Some([1, 3]));
    assert!(site.cue_match_scores(&X, [2, 5], 3).is_err());
    let (focused, _) = site.checkpoint()?;
    assert_eq!(&focused[..8], b"STQBRO09");
    assert_eq!(&focused[20..], reader.checkpoint()?.0);
    for len in 8..=20 {
        assert!(check(&focused[..len]).is_err());
    }
    let mut invalid = focused.clone();
    invalid[16..20].copy_from_slice(&2_u32.to_le_bytes());
    assert!(check(&invalid).is_err());
    assert!(check(&[&focused[..20], &bytes[..]].concat()).is_err());
    let restored = check(&focused)?;
    assert_eq!(restored.cue_sites(), Some([1, 3]));
    assert_eq!(restored.checkpoint()?.0, focused);
    let mut flipped = X;
    for row in flipped.chunks_exact_mut(5) {
        row[..4].rotate_left(2);
    }
    let restricted = restored.cue_match_scores(&X, [2, 5], 4)?;
    assert_eq!(restricted, site.cue_match_scores(&flipped, [2, 5], 4)?);
    let all = reader
        .with_cue_swap(0, 2)?
        .cue_match_scores(&X, [2, 5], 4)?;
    assert!(restricted.iter().zip(all).all(|(&s, a)| s <= a));
    for lag in restored.cue_match_lags(&X, [2, 5], 4)? {
        assert!(matches!(lag, 0 | 1 | 3));
    }
    for len in [8, 12, 15, 16, bytes.len() - 1] {
        assert!(check(&bytes[..len]).is_err());
    }
    assert!(check(&[&bytes[..16], &bytes[..]].concat()).is_err());
    for (offset, value) in [(8, u32::MAX), (12, 0), (12, u32::MAX)] {
        let mut bad = bytes.clone();
        bad[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        assert!(check(&bad).is_err());
    }
    assert_eq!(
        blend.restore_binding_readout(&bytes, &pin)?.checkpoint()?,
        (bytes.clone(), pin)
    );
    // Install a nonzero gain and a pooled curve. A cache stores the original
    // facts only; the second view must not mutate it or reroute the item read.
    let mut live = bytes;
    live[16..24].copy_from_slice(b"STQBRO04");
    live.splice(
        95..95,
        [2_f32, 1., 0.].into_iter().flat_map(f32::to_le_bytes),
    );
    let gain_at = live.len() - 28;
    live[gain_at..gain_at + 4].copy_from_slice(&1f32.to_le_bytes());
    let active = check(&live)?;
    assert!(active.with_cue_swap(0, 1).is_err());
    let ctx = blend
        .prefill(X[..3].to_vec(), 4096)?
        .with_suffix(&X[3..5])?;
    let cache = (
        ctx.token_ids().to_vec(),
        ctx.logit_values().to_vec(),
        ctx.cache_values(),
    );
    assert!(active.cached(&ctx, 2).is_err());
    let selected = check(&[&focused[..20], &live[16..]].concat())?;
    let unmasked = reader.with_cue_swap(0, 2)?;
    assert_eq!(unmasked.cue_route_weight(), None);
    assert!(unmasked
        .calibrate_cue_route(&X, [2, 5], &[1, 0], 4)
        .is_err());
    let samples = X.repeat(4);
    let labels = [1, 0].repeat(4);
    for invalid in [&reader, &paired, &site, &selected] {
        assert!(invalid
            .calibrate_cue_route(&samples, [8, 5], &labels, 4)
            .is_err());
    }
    assert!(unmasked
        .calibrate_cue_route(&samples, [8, 5], &labels, 3)
        .is_err());
    assert!(unmasked
        .calibrate_cue_route(&samples[..39], [8, 5], &labels, 4)
        .is_err());
    assert!(unmasked
        .calibrate_cue_route(&samples, [8, 5], &[1; 8], 4)
        .is_err());
    let mut routed = [&focused[..20], &live[16..]].concat();
    routed[..8].copy_from_slice(b"STQBRO10");
    let route = check(&routed)?;
    assert_eq!(route.cue_route_weight(), Some(1. / 64.));
    assert_eq!(route.cue_sites(), None);
    assert_eq!(route.checkpoint()?.0, routed);
    let mut scoped = routed.clone();
    scoped[..8].copy_from_slice(b"STQBRO17");
    scoped.splice(20..20, [2u32, 0, 1].into_iter().flat_map(u32::to_le_bytes));
    let scoped = check(&scoped)?;
    let scoped_read = scoped.forward_with_cue(&X[..5], [1, 5], 4)?;
    assert_eq!(
        scoped_read.0.logits.data(),
        scoped.cached(&ctx, 4)?.logits.data()
    );
    assert_eq!(scoped_read.2, route.cue_match_lags(&X[..5], [1, 5], 4)?);
    assert!(scoped
        .calibrate_record_contrast(&X, [2, 5], &[7, 9], 4, 1)
        .is_err());
    let full_route = route.forward(&X[..5], [1, 5], 4)?;
    let cached_route = route.cached(&ctx, 4)?;
    assert_eq!(full_route.logits.data(), cached_route.logits.data());
    assert_eq!(full_route.weights, cached_route.weights);
    assert_eq!(
        route.cue_match_lags(&X, [2, 5], 4)?,
        route.cue_match_lags(&flipped, [2, 5], 4)?
    );
    assert_eq!(
        route.cue_match_scores(&X, [2, 5], 4)?,
        route.cue_match_scores(&flipped, [2, 5], 4)?
    );
    assert!(check(&[&routed[..20], &focused[20..]].concat()).is_err());
    for (offset, value) in [(12, 1u32), (16, 7), (16, u32::MAX)] {
        let mut bad = routed.clone();
        bad[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        assert!(check(&bad).is_err());
    }
    let selected_full = selected.forward(&X[..5], [1, 5], 4)?;
    let selected_cache = selected.cached(&ctx, 4)?;
    assert_eq!(selected_full.logits.data(), selected_cache.logits.data());
    assert_eq!(selected_full.weights, selected_cache.weights);
    let full = active.forward(&X[..5], [1, 5], 3)?;
    let one_order = check(&live[16..])?.forward(&X[..5], [1, 5], 3)?;
    assert_eq!(full.weights, one_order.weights);
    for i in [2, 3, 4, 5, 6, 8, 10] {
        assert_eq!(full.logits.data()[i], one_order.logits.data()[i]);
    }
    let saved = active.cached(&ctx, 3)?;
    assert_eq!(full.logits.data(), saved.logits.data());
    assert_eq!(full.weights, saved.weights);
    assert_eq!(
        cache,
        (
            ctx.token_ids().to_vec(),
            ctx.logit_values().to_vec(),
            ctx.cache_values()
        )
    );
    Ok(())
}

#[test]
fn readout_rejects_mismatched_caches_and_invalid_companions() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let blend = a.blend(&b, &c, P.to_vec())?;
    let ids = [2, 1, 0, 3, 2, 6, 0, 3];
    let pairs = [7, 1, 9, 0];
    let mut silent = vec![0.; blend.binding_attention_parameter_count()?];
    silent[0] = 1.;
    let r = blend.calibrate_binding_readout(&ids, [2, 4], &[7, 9], &pairs, 1, &silent)?;
    let (data, id) = r.checkpoint()?;
    let (body, pin) = blend.checkpoint()?;
    let fresh = m.restore_query_blend(&body, &pin)?;
    let loaded = fresh.restore_binding_readout(&data, &id)?;
    assert_eq!(loaded.item_mass_gain(), 0.);
    assert_eq!(&data[..8], b"STQBRO01");
    let unchanged = loaded.calibrate_item_mass(&ids, [2, 4], &[7, 2], 1)?;
    assert_eq!(unchanged.checkpoint()?, (data.clone(), id.clone()));
    assert_eq!(loaded.pairs(), pairs);
    assert_eq!(loaded.parameters(), silent);
    assert_eq!(loaded.offsets(), [0., 0.]);
    assert_eq!(loaded.checkpoint()?, (data.clone(), id.clone()));
    let ctx = fresh
        .clone()
        .prefill(ids[..2].to_vec(), 4096)?
        .with_suffix(&ids[2..4])?;
    let read = loaded.cached(&ctx, 1)?;
    assert_eq!(read.logits.data(), ctx.logit_values());
    assert_eq!(loaded.cached(&ctx, 1)?.logits.data(), read.logits.data());
    assert!(r.cached(&ctx, 1).is_err());
    assert!(loaded
        .cached(&fresh.prefill_top1(ids[..4].to_vec(), 4096)?, 1)
        .is_err());
    let axis = fresh.with_query_axis(0)?;
    assert!(loaded
        .cached(&axis.prefill(ids[..4].to_vec(), 4096)?, 1)
        .is_err());
    assert!(axis.restore_binding_readout(&data, &id).is_err());
    assert!(fresh.restore_binding_readout(&data, &pin).is_err());
    // Recompute the digest after malformed edits to exercise the parser
    // independently of the external trusted digest check.
    let invalid = |bytes: &[u8]| {
        let hash = format!("sha256:{:x}", Sha256::digest(bytes));
        assert!(fresh.restore_binding_readout(bytes, &hash).is_err());
    };
    for len in [0, 8, data.len() - 1, data.len() - 12] {
        invalid(&data[..len]);
    }
    let mut lifted = data.clone();
    lifted[..8].copy_from_slice(b"STQBRO02");
    lifted.splice(79..79, 3f32.to_le_bytes());
    invalid(&lifted); // Nonzero mass gain without an active head.
    let gain_at = lifted.len() - 24 - 4;
    lifted[gain_at..gain_at + 4].copy_from_slice(&1f32.to_le_bytes());
    let hash = format!("sha256:{:x}", Sha256::digest(&lifted));
    let live = fresh.restore_binding_readout(&lifted, &hash)?;
    assert_eq!(live.item_mass_gain(), 3.);
    assert!(!live.uses_cue_match());
    let mut matched = lifted.clone();
    matched[..8].copy_from_slice(b"STQBRO03");
    assert!(fresh.restore_binding_readout(&matched, &hash).is_err());
    let match_pin = format!("sha256:{:x}", Sha256::digest(&matched));
    let matched_readout = fresh.restore_binding_readout(&matched, &match_pin)?;
    assert!(matched_readout.uses_cue_match());
    assert_eq!(matched_readout.checkpoint()?, (matched.clone(), match_pin));
    let witness = matched_readout.forward(&ids[..4], [1, 4], 1)?;
    assert_eq!(
        witness.logits.data(),
        matched_readout.cached(&ctx, 1)?.logits.data()
    );
    let mut curve = matched.clone();
    curve[..8].copy_from_slice(b"STQBRO04");
    curve.splice(83..83, [2_f32, -1.].into_iter().flat_map(f32::to_le_bytes));
    for (offset, bad) in [
        (79, -0_f32),
        (79, 9.),
        (83, 0.),
        (83, -1.),
        (83, 65.),
        (83, f32::NAN),
        (87, f32::NAN),
        (87, 769.),
        (87, f32::NEG_INFINITY),
    ] {
        let mut malformed = curve.clone();
        malformed[offset..offset + 4].copy_from_slice(&bad.to_le_bytes());
        invalid(&malformed);
    }
    let mut adaptive = curve.clone();
    adaptive[..8].copy_from_slice(b"STQBRO05");
    adaptive.splice(91..91, 0.5f32.to_le_bytes());
    let pin = format!("sha256:{:x}", Sha256::digest(&adaptive));
    let active = fresh.restore_binding_readout(&adaptive, &pin)?;
    assert_eq!(active.item_mass_mix(), 0.5);
    assert_eq!(active.checkpoint()?, (adaptive.clone(), pin));
    assert_eq!(
        active.cached(&ctx, 1)?.logits.data(),
        active.forward(&ids[..4], [1, 4], 1)?.logits.data()
    );
    for (offset, bad) in [
        (79, 0_f32),
        (83, 0.),
        (91, 0.),
        (91, -0.5),
        (91, 0.3),
        (91, f32::NAN),
        (91, 1.25),
        (adaptive.len() - 28, 0.),
    ] {
        let mut malformed = adaptive.clone();
        malformed[offset..offset + 4].copy_from_slice(&bad.to_le_bytes());
        invalid(&malformed);
    }
    assert!(active
        .calibrate_adaptive_item_mass(&ids, [2, 4], &[7, 2], 1)
        .is_err());
    assert!(!active.uses_cue_excess());
    assert_eq!(
        active.cue_lift_weights(&ids, [2, 4], 1)?,
        active.cue_match_scores(&ids, [2, 4], 1)?
    );
    let mut excess = adaptive.clone();
    excess[..8].copy_from_slice(b"STQBRO06");
    for (offset, bad) in [
        (79, 0_f32),
        (83, 0.),
        (91, -0.),
        (91, 0.6),
        (91, f32::NAN),
        (91, 1.25),
        (excess.len() - 28, 0.),
    ] {
        let mut malformed = excess.clone();
        malformed[offset..offset + 4].copy_from_slice(&bad.to_le_bytes());
        invalid(&malformed);
    }
    for mix in [0_f32, 0.25, 1.] {
        excess[91..95].copy_from_slice(&mix.to_le_bytes());
        let hash = format!("sha256:{:x}", Sha256::digest(&excess));
        let policy = fresh.restore_binding_readout(&excess, &hash)?;
        assert!(policy.uses_cue_excess() && policy.uses_cue_match());
        assert_eq!(policy.item_mass_mix(), mix);
        assert_eq!(policy.checkpoint()?, (excess.clone(), hash));
        let scores = policy.cue_match_scores(&ids, [2, 4], 1)?;
        assert_eq!(scores, active.cue_match_scores(&ids, [2, 4], 1)?);
        assert_eq!(
            policy.cue_lift_weights(&ids, [2, 4], 1)?,
            scores
                .into_iter()
                .map(|r| (2. * r - 1.).max(0.))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            policy.cached(&ctx, 1)?.logits.data(),
            policy.forward(&ids[..4], [1, 4], 1)?.logits.data()
        );
    }
    let mut wrapped = b"STQBRO07".to_vec();
    wrapped.extend(1u32.to_le_bytes());
    wrapped.extend(1u32.to_le_bytes());
    wrapped.extend(3f32.to_le_bytes());
    wrapped.extend((-2f32).to_le_bytes());
    for inner in [&curve, &adaptive, &excess] {
        let blob = [wrapped.as_slice(), inner.as_slice()].concat();
        let hash = format!("sha256:{:x}", Sha256::digest(&blob));
        let policy = fresh.restore_binding_readout(&blob, &hash)?;
        assert_eq!(policy.calibrated_cue_lags(), [1]);
        assert_eq!(policy.checkpoint()?, (blob.clone(), hash.clone()));
        assert_eq!(
            policy.cached(&ctx, 1)?.logits.data(),
            policy.forward(&ids[..4], [1, 4], 1)?.logits.data()
        );
        let mut changed = blob.clone();
        changed[20..24].copy_from_slice(&0f32.to_le_bytes());
        assert!(fresh.restore_binding_readout(&changed, &hash).is_err());
        for len in [8, 11, 12, 23, 24, blob.len() - 1] {
            invalid(&blob[..len]);
        }
        for (offset, word) in [
            (8, 0),
            (8, u32::MAX),
            (12, 0),
            (12, u32::MAX),
            (16, 0),
            (20, f32::NAN.to_bits()),
        ] {
            let mut bad = blob.clone();
            bad[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
            invalid(&bad);
        }
        invalid(&[wrapped.as_slice(), blob.as_slice()].concat());
    }
    invalid(&[wrapped.as_slice(), matched.as_slice()].concat());
    for gain in [3_f32, 0.] {
        curve[79..83].copy_from_slice(&gain.to_le_bytes());
        let digest = format!("sha256:{:x}", Sha256::digest(&curve));
        let policy = fresh.restore_binding_readout(&curve, &digest)?;
        assert!(policy.has_cue_calibration());
        assert_eq!(policy.uses_cue_match(), gain > 0.);
        assert_eq!(policy.checkpoint()?, (curve.clone(), digest));
        assert_eq!(
            policy.cached(&ctx, 1)?.logits.data(),
            policy.forward(&ids[..4], [1, 4], 1)?.logits.data()
        );
        assert_eq!(policy.cue_match_scores(&ids, [2, 4], 0)?, [0., 0.]);
    }
    for bad in [0., f32::NAN, 9.] {
        matched[79..83].copy_from_slice(&bad.to_le_bytes());
        invalid(&matched);
    }
    assert_eq!(live.checkpoint()?, (lifted.clone(), hash));
    assert!(live.calibrate_item_mass(&ids, [2, 4], &[7, 2], 1).is_err());
    let full = live.forward(&ids[..4], [1, 4], 1)?;
    let cached = live.cached(&ctx, 1)?;
    assert_eq!(full.logits.data(), cached.logits.data());
    assert_eq!(full.weights, cached.weights);
    assert_eq!(live.cached(&ctx, 1)?.logits.data(), cached.logits.data());
    for bad in [0., -1., 8.5, f32::NAN, f32::INFINITY] {
        lifted[79..83].copy_from_slice(&bad.to_le_bytes());
        invalid(&lifted);
    }
    let at = data.len() - 24;
    for (start, word) in [
        (at, 1u32),
        (at + 4, 11),
        (at - 4, f32::NAN.to_bits()),
        (at + 8, 1f32.to_bits()),
        (at + 20, 9f32.to_bits()),
    ] {
        let mut bad = data.clone();
        bad[start..start + 4].copy_from_slice(&word.to_le_bytes());
        invalid(&bad);
    }
    Ok(())
}

#[test]
fn binding_adjoint_preserves_direct_item_odds_with_active_and_frozen_lora() -> CausalLmResult<()> {
    // Variance and epsilon are both 1/2, so Q0 and V0 are exactly +/-1.
    // O maps V0 to channel 2; rank-one LoRA doubles it.
    let mut cfg = config();
    cfg["layer_norm_epsilon"] = serde_json::json!(0.5);
    let mut weights = decoder_parameters(4, |_, _| 0.);
    let tokens = &mut weights.get_mut("wte.weight").unwrap().1;
    for (id, sign) in [(2, 1.), (4, -1.)] {
        tokens[4 * id] = sign;
        tokens[4 * id + 1] = -sign;
    }
    for (id, sign) in [(7, 1.), (1, 1.), (9, -1.), (0, -1.)] {
        tokens[4 * id + 2] = sign;
    }
    let qkv = &mut weights.get_mut("h.0.attn.c_attn.weight").unwrap().1;
    qkv[0] = 1.;
    qkv[8] = 1.;
    weights.get_mut("h.0.attn.c_proj.weight").unwrap().1[2] = 0.5;
    let base = NativeCausalLm::from_gpt2_json(
        &serde_json::to_vec(&cfg)?,
        &archive(&weights),
        Default::default(),
    )?;
    let mut record: serde_json::Value =
        serde_json::from_str(&base.with_lora(0, 1, 1.)?.lora_to_json()?)?;
    record["a"] = serde_json::json!([1., 0., 0., 0.]);
    record["b"] = serde_json::json!([0., 0., 0.5, 0.]);
    let active = base.with_lora_json(&record.to_string())?;
    let frozen = active.freeze_lora()?;
    let pairs = [7, 1, 9, 0, 3, 5, 4, 8];
    let ids = [2, 4, 2, 2, 4, 2, 4, 4, 2, 4];
    let mut params = [0.; 17];
    params[0] = 1.;
    params[16] = 1.;
    let mut shifts = Vec::new();
    for (m, d) in [(&base, 0.5f64), (&active, 1.), (&frozen, 1.)] {
        let [a, b, c] = experts(m);
        let blend = a.blend(&b, &c, P.to_vec())?;
        let base = blend.forward(&ids, [2, 5], true)?;
        // The paired prompts differ only at the cue. Swapping the labels
        // must reverse the fitted log odds, including through the adapter.
        for (answers, sign) in [([7, 9], 1.), ([9, 7], -1.)] {
            let head = blend.fit_matched_binding_attention(&ids, [2, 5], &answers, &pairs, 2)?;
            assert_eq!(head[16], 8.);
            let held = [4, 2, 2, 4, 2, 4, 2, 4, 4, 2];
            let calibrated = blend.calibrate_matched_binding_attention(
                &held,
                [2, 5],
                &[7, 9],
                &pairs,
                2,
                &head,
            )?;
            assert_eq!(&calibrated[..16], &head[..16]);
            assert_eq!(calibrated[16], if sign > 0. { 8. } else { 0. });
            let guarded = blend.forward_binding_attention(&ids, [2, 5], &pairs, 2, &calibrated)?;
            let readout =
                blend.calibrate_binding_readout(&held, [2, 5], &[7, 9], &pairs, 2, &head)?;
            assert_eq!(readout.parameters(), calibrated);
            let reference = blend.forward(&held, [2, 5], true)?;
            let post = blend.forward_binding_attention(&held, [2, 5], &pairs, 2, &calibrated)?;
            let offsets = blend.fit_matched_binding_prior(
                2,
                reference.logits.data(),
                post.logits.data(),
                &[7, 9],
                &pairs,
            )?;
            assert_eq!(readout.offsets(), offsets);
            let combined = readout.forward(&ids, [2, 5], 2)?;
            assert_eq!(combined.weights, guarded.weights);
            assert_eq!(
                combined.logits.data(),
                blend.binding_prior_logits(2, guarded.logits.data(), &pairs, &offsets)?
            );
            let out = blend.forward_binding_attention(&ids, [2, 5], &pairs, 2, &head)?;
            assert_eq!(guarded.weights, out.weights);
            let expected = if sign > 0. { &out } else { &base };
            assert_eq!(guarded.logits.data(), expected.logits.data());
            for (r, side) in [sign, -sign].into_iter().enumerate() {
                let odds = |z: &[f32]| z[11 * r + 7] - z[11 * r + 9];
                assert!(side * (odds(out.logits.data()) - odds(base.logits.data())) > 1.);
            }
        }
        // Four items / four non-cue slots use O directly. Two items use
        // the adjoint. Dropping items changes only a common log offset.
        let direct = blend.forward_binding_attention(&ids, [2, 5], &pairs, 2, &params)?;
        let dual = blend.forward_binding_attention(&ids, [2, 5], &pairs[..4], 2, &params)?;
        assert_eq!(direct.weights, dual.weights);
        let odds = |z: &[f32]| z[7] - z[9];
        for (r, sign) in [1., -1.].into_iter().enumerate() {
            let row = r * 11..(r + 1) * 11;
            let a = odds(&direct.logits.data()[row.clone()]);
            let b = odds(&dual.logits.data()[row.clone()]);
            assert!((a - b).abs() < 2e-6);
            let shift = a - odds(&base.logits.data()[row]);
            // Two slots per sign, so their probability difference is tanh(1).
            let expected = 2. * sign * 1f64.tanh() * d / d.hypot(1.);
            assert!(
                (f64::from(shift) - expected).abs() < 2e-6,
                "{shift} != {expected}"
            );
            shifts.push(shift);
        }
    }
    assert!(shifts[..2]
        .iter()
        .zip(&shifts[2..4])
        .any(|(x, y)| (x - y).abs() > 1e-5));
    assert_eq!(shifts[2..4], shifts[4..]);
    Ok(())
}

#[test]
fn answer_only_attention_is_prefix_local_and_preserves_bank_odds() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let blend = a.blend(&b, &c, P.to_vec())?;
    let pin = blend.checkpoint()?;
    let pairs = [7, 1, 9, 0, 3, 5];
    let original = blend.forward(&X, [2, 5], true)?;
    let fit = blend.fit_binding_attention(&X, [2, 5], &[7, 0], &pairs, 1)?;
    assert_eq!(fit.len(), 17);
    assert_eq!(
        fit,
        blend.fit_binding_attention(&X, [2, 5], &[1, 9], &pairs, 1)?
    );
    let n = blend.binding_attention_parameter_count()?;
    let mut zero = vec![0.; n];
    zero[n - 1] = 8.;
    let null = blend.forward_binding_attention(&X, [2, 5], &pairs, 1, &zero)?;
    assert_eq!(null.logits.data(), original.logits.data());
    assert_eq!(null.weights, [0.25, 0., 0.25, 0.25, 0.25].repeat(2));
    for head in [fit, [vec![1.; 16], vec![2.]].concat()] {
        let out = blend.forward_binding_attention(&X, [2, 5], &pairs, 1, &head)?;
        for (i, prompt) in X.chunks_exact(5).enumerate() {
            let ctx = blend
                .prefill(prompt[..2].to_vec(), 4096)?
                .with_suffix(&prompt[2..])?;
            let words = ctx.cache_values();
            let cached = ctx.binding_attention(&pairs, 1, &head)?;
            let z = &out.logits.data()[i * 11..i * 11 + 11];
            let base = &original.logits.data()[i * 11..i * 11 + 11];
            close(z, cached.logits.data());
            close(&out.weights[i * 5..i * 5 + 5], &cached.weights);
            assert_eq!(cached.weights[1], 0.);
            assert!((cached.weights.iter().sum::<f32>() - 1.).abs() < 1e-6);
            assert_eq!(words, ctx.cache_values());
            for &[u, v] in pairs.as_chunks::<2>().0 {
                assert!(((z[u] - z[v]) - (base[u] - base[v])).abs() < 1e-5);
            }
            for j in [2, 4, 6, 8, 10] {
                assert_eq!(z[j], base[j]);
            }
            let mass = |s: &[f32]| pairs.iter().map(|&j| f64::from(s[j]).exp()).sum::<f64>();
            assert!((mass(z) / mass(base) - 1.).abs() < 1e-5);
        }
    }
    assert!(blend
        .prefill_top1(X[..5].to_vec(), 4096)?
        .binding_attention(&pairs, 1, &zero)
        .is_err());
    assert!(blend
        .fit_binding_attention(&X, [2, 5], &[7, 8], &pairs, 1)
        .is_err());
    assert!(blend
        .fit_binding_attention(&X, [2, 5], &[7], &pairs, 1)
        .is_err());
    assert!(blend
        .fit_binding_attention(&X[..2], [1, 2], &[7], &pairs, 0)
        .is_err());
    assert!(blend
        .forward_binding_attention(&X, [2, 5], &pairs, 5, &zero)
        .is_err());
    assert!(blend
        .forward_binding_attention(&X, [2, 5], &pairs, 1, &zero[1..])
        .is_err());
    for (j, x) in [(0, 9.), (0, f32::NAN), (16, -1.), (16, f32::INFINITY)] {
        let mut bad = zero.clone();
        bad[j] = x;
        assert!(blend
            .forward_binding_attention(&X, [2, 5], &pairs, 1, &bad)
            .is_err());
    }
    assert_eq!(pin, blend.checkpoint()?);
    Ok(())
}

#[test]
fn binding_uses_full_expert_and_cache_without_replay() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let blend = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 2, 1, 3];
    let (z, s, v, f) = blend.forward_pair_binding(&IDS, [2, 3], &pairs, [0, 1, 2])?;
    let (raw, signals, contrasts) = blend.forward_pair_evidence(&IDS, [2, 3], &pairs)?;
    assert_eq!(raw.data(), z.data());
    assert_eq!((signals, contrasts), (s, v));
    assert_eq!(f.len(), 20);
    assert!(f[8..10].iter().any(|&v| v != 0.));
    for (row, ids) in f.chunks_exact(10).zip(IDS.chunks_exact(3)) {
        let ctx = blend
            .prefill_pair(ids[..1].to_vec(), 4096)?
            .with_suffix(&ids[1..])?;
        let words = ctx.cache_values();
        let cached = ctx.pair_binding_features(&pairs, [0, 1, 2])?;
        close(row, &cached);
        assert_eq!(ctx.pair_binding_features(&[2, 0, 3, 1], [0, 1, 2])?, cached);
        let rev = ctx.pair_binding_features(&pairs, [0, 2, 1])?;
        let spread = blend.binding_item_spreads(1, &pairs, &cached)?[0];
        assert_eq!(spread, blend.binding_item_spreads(1, &pairs, &rev)?[0]);
        assert!((spread - blend.binding_item_spreads(1, &pairs, row)?[0]).abs() < 1e-6);
        assert_eq!(cached[..4], rev[..4]);
        assert!(cached[4..].iter().zip(&rev[4..]).all(|(&x, &y)| x == -y));
        assert_eq!(words, ctx.cache_values());
        assert!(ctx.pair_binding_features(&pairs, [0, 1, 3]).is_err());
    }
    assert!(blend
        .forward_pair_binding(&IDS, [2, 3], &pairs, [0, 1, 1])
        .is_err());
    assert!(a
        .blend(&a, &a, P.to_vec())?
        .forward_pair_binding(&IDS, [2, 3], &pairs, [0, 1, 2])
        .is_err());
    Ok(())
}

#[test]
fn binding_fits_direction_gain_and_preserves_conditional_odds() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let blend = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let z = [1., -1., 1., -1., 0., 0., 0., 0., 0., 0., 0.].repeat(4);
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(4);
    let fit = |labels: &[usize], features: &[f32]| {
        blend.fit_pair_binding(4, &z, labels, &pairs, features)
    };
    let w = fit(&[0, 1, 1, 2], &f)?;
    assert_eq!(w.len(), 8);
    assert!((w[1] - 3f32.ln() / 2.).abs() < 1e-6);
    assert_eq!(
        fit(&[2, 3, 3, 0], &f)?,
        w.iter().map(|x| -x).collect::<Vec<_>>()
    );
    assert_eq!(fit(&[0, 1, 2, 3], &f)?, [0.; 8]);
    let apply = |x: &[f32], weights: &[f32]| blend.binding_pair_logits(4, &z, &pairs, x, weights);
    let out = apply(&f, &w)?;
    let mut reversed = f.clone();
    for row in reversed.chunks_exact_mut(10) {
        for x in &mut row[4..] {
            *x = -*x;
        }
    }
    assert_eq!(apply(&reversed, &w)?, out);
    for row in out.chunks_exact(11) {
        assert!((row[0] - row[1] - 2.).abs() < 1e-6);
        assert!((row[2] - row[3] - 2.).abs() < 1e-6);
        assert!((row[0] - row[2] - 3f32.ln()).abs() < 1e-6);
        let mass = |v: &[f32]| v[..4].iter().map(|x| x.exp()).sum::<f32>();
        assert!((mass(row) - mass(&z)).abs() < 1e-6);
        assert_eq!(row[4..], z[4..11]);
    }
    assert_eq!(apply(&f, &[0.; 8])?, z);
    assert_eq!(fit(&[0; 4], &f)?[1], 8.);
    assert!(fit(&[4; 4], &f).is_err());
    assert!(fit(&[0; 3], &f).is_err());
    assert!(apply(&f[1..], &w).is_err());
    assert!(apply(&[1.; 40], &w).is_err());
    assert!(apply(&f, &[f32::NAN; 8]).is_err());
    assert!(apply(&f, &[8.; 8]).is_err());
    assert!(apply(&f, &w[..7]).is_err());
    assert!(blend
        .binding_pair_logits(4, &[1e12; 44], &pairs, &f, &w)
        .is_err());
    assert!(blend.binding_feature_count(usize::MAX, 4).is_err());
    Ok(())
}

#[test]
fn supervised_orientation_shrinks_or_reverses_the_whole_transported_map() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let z = [1., -1., 1., -1., 0., 0., 0., 0., 0., 0., 0.].repeat(4);
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(4);
    // Only the first head is observed in the labeled examples.
    let w = [0., -2., 0., 0., 0., 0., 1.5, 0.];
    let fit = |labels: &[usize], features: &[f32], weights: &[f32]| {
        p.calibrate_pair_binding(4, &z, labels, &pairs, features, weights)
    };
    let labels = [0, 1, 1, 2];
    let tuned = fit(&labels, &f, &w)?;
    let expected = -3f64.ln() / 4.;
    assert!((tuned.gain - expected).abs() < 1e-10);
    assert_eq!(tuned.informative_rows, 4);
    assert_eq!(tuned.weights, w.map(|v| (f64::from(v) * expected) as f32));
    let opposite = fit(&labels, &f, &w.map(|v| -v))?;
    assert_eq!(opposite.gain, -tuned.gain);
    assert_eq!(opposite.weights, tuned.weights);
    assert_eq!(fit(&[0; 4], &f, &w)?.gain, -1.);
    assert_eq!(fit(&[2; 4], &f, &w)?.gain, 1.);
    let off = fit(&[0, 1, 2, 3], &f, &w)?;
    assert_eq!((off.gain, off.informative_rows), (0., 4));
    assert_eq!(off.weights, [0.; 8]);
    let empty = fit(&labels, &f, &[0.; 8])?;
    assert_eq!((empty.gain, empty.informative_rows), (0., 0));
    assert_eq!(fit(&labels, &[0.; 40], &w)?.informative_rows, 0);
    assert!(fit(&[4; 4], &f, &w).is_err());
    assert!(fit(&labels[1..], &f, &w).is_err());
    assert!(fit(&labels, &f, &w[1..]).is_err());
    assert!(fit(&labels, &f, &[f32::NAN; 8]).is_err());
    assert!(fit(&labels, &f, &[4.; 8]).is_err());
    assert!(fit(&labels, &f[1..], &w).is_err());
    Ok(())
}

#[test]
fn profile_handles_opposite_residuals_and_is_row_local() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let mut z = vec![0.; 88];
    let y = [0, 0, 1, 2, 0, 1, 2, 3];
    for row in z[44..].chunks_exact_mut(11) {
        row[..2].fill(3f32.ln());
        row[10] = 80.; // Even a dominant token outside the union cannot drive the gate.
    }
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(8);
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let x = p.binding_pair_commitments(8, &z, &pairs, &f)?;
    assert_eq!(x[..4], [0.; 4]);
    assert!(x[4..].iter().all(|v| (v - 0.5).abs() < 1e-7));
    // At x=0 the label odds are 3:1 vs 1:1, at x=1/2 they are 1:1 vs 3:1.
    let gains = p.fit_pair_binding_profile(8, &z, &y, &pairs, &f, &w)?;
    let low = 3f64.ln() / 4.;
    assert!((gains[0] - low).abs() < 1e-7 && (gains[1] + 3. * low).abs() < 1e-7);
    let apply = |g| p.profiled_binding_logits(8, &z, &pairs, &f, &w, g);
    let out = apply(gains)?;
    for (i, (row, orig)) in out.chunks_exact(11).zip(z.chunks_exact(11)).enumerate() {
        let expected = if i < 4 { 3f32.ln() } else { 0. };
        assert!((row[0] - row[2] - expected).abs() < 1e-6);
        assert_eq!(row[4..], orig[4..]);
        let single = p.profiled_binding_logits(1, orig, &pairs, &f[..10], &w, gains)?;
        assert_eq!(row, single);
    }
    let mut rev = f.clone();
    for row in rev.chunks_exact_mut(10) {
        for value in &mut row[4..] {
            *value = -*value;
        }
    }
    assert_eq!(x, p.binding_pair_commitments(8, &z, &pairs, &rev)?);
    assert_eq!(
        out,
        p.profiled_binding_logits(8, &z, &pairs, &rev, &w, gains)?
    );
    assert_eq!(apply([0.; 2])?, z);
    assert_eq!(
        apply([1.; 2])?,
        p.binding_pair_logits(8, &z, &pairs, &f, &w)?
    );
    assert_eq!(
        p.fit_pair_binding_profile(8, &z, &y, &pairs, &f, &[0.; 8])?,
        [0.; 2]
    );
    let scalar = p.calibrate_pair_binding(4, &z[..44], &y[..4], &pairs, &f[..40], &w)?;
    assert_eq!(
        p.fit_pair_binding_profile(4, &z[..44], &y[..4], &pairs, &f[..40], &w)?,
        [scalar.gain; 2]
    );
    assert_eq!(
        p.fit_pair_binding_profile(8, &z, &[0; 8], &pairs, &f, &w)?,
        [1.; 2]
    );
    assert!(apply([0., f64::NAN]).is_err());
    assert!(apply([-1.01, 0.]).is_err());
    assert!(p
        .fit_pair_binding_profile(8, &z, &[4; 8], &pairs, &f, &w)
        .is_err());
    assert!(p.binding_pair_commitments(8, &z, &pairs, &f[1..]).is_err());
    Ok(())
}

#[test]
fn concordance_resolves_opposed_preferences_at_equal_commitment() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let mut z = vec![0.; 44];
    for (i, row) in z.chunks_exact_mut(11).enumerate() {
        let k = 2 * (i / 2);
        row[k..k + 2].fill(3f32.ln());
        row[10] = 80.;
    }
    let y = [0, 2, 0, 2];
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(4);
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let signed = |features: &[f32], weights: &[f32]| {
        p.binding_pair_concordances(4, &z, &pairs, features, weights)
    };
    let x = signed(&f, &w)?;
    let abs = p.binding_pair_commitments(4, &z, &pairs, &f)?;
    assert_eq!(abs, x.iter().map(|q| q.abs()).collect::<Vec<_>>());
    assert!(x[0] > 0. && x[0] == -x[2]);
    assert_eq!(signed(&f, &[0.; 8])?, [0.; 4]);
    let reverse = w.map(|v| -v);
    assert_eq!(
        signed(&f, &reverse)?,
        x.iter().map(|q| -q).collect::<Vec<_>>()
    );
    let mut swapped = f.clone();
    for row in swapped.chunks_exact_mut(10) {
        for value in &mut row[4..] {
            *value = -*value;
        }
    }
    assert_eq!(signed(&swapped, &w)?, x);
    let fit = |features: &[f32], weights: &[f32]| {
        p.fit_pair_binding_concordance(4, &z, &y, &pairs, features, weights)
    };
    let g = fit(&f, &w)?;
    assert_eq!(g, fit(&swapped, &w)?);
    assert_eq!(fit(&f, &[0.; 8])?, [0.; 2]);
    // Both groups have 1:1 label odds. A magnitude-only profile cannot
    // remove opposite 3:1 and 1:3 decoder odds with the same multiplier.
    let flat = p.fit_pair_binding_profile(4, &z, &y, &pairs, &f, &w)?;
    assert_eq!(flat[0], flat[1]);
    assert!((g[0] - 3f64.ln() / 2.).abs() < 1e-7 && (g[0] + g[1]).abs() < 1e-7);
    let apply = |features: &[f32], weights: &[f32], gains| {
        p.concordant_binding_logits(4, &z, &pairs, features, weights, gains, None)
    };
    let out = apply(&f, &w, g)?;
    assert_eq!(out, apply(&swapped, &w, g)?);
    assert_eq!(out, apply(&f, &reverse, [-g[1], -g[0]])?);
    for row in out.chunks_exact(11) {
        assert!((row[0] - row[2]).abs() < 1e-6);
        assert_eq!(row[10], 80.);
    }
    assert_eq!(
        out[..11],
        p.concordant_binding_logits(1, &z[..11], &pairs, &f[..10], &w, g, None)?
    );
    assert!(apply(&f, &w, [f64::NAN, 0.]).is_err());
    assert!(signed(&f, &w[1..]).is_err());
    assert!(fit(&f[1..], &w).is_err());
    Ok(())
}

#[test]
fn opposition_keeps_agreement_and_orients_by_the_calibrated_map() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let mut z = vec![0.; 88];
    for (i, row) in z.chunks_exact_mut(11).enumerate() {
        let k = 2 * (i / 4);
        row[k..k + 2].fill(3f32.ln());
        row[10] = 60.;
    }
    let y = [0, 1, 2, 3, 0, 1, 0, 2];
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(8);
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let fit =
        |labels: &[usize], w: &[f32]| p.fit_pair_binding_opposition(8, &z, labels, &pairs, &f, w);
    let apply = |w: &[f32], g| p.opposition_binding_logits(8, &z, &pairs, &f, w, g);
    let r = p.calibrate_pair_binding(8, &z, &y, &pairs, &f, &w)?.gain;
    let gains = fit(&y, &w)?;
    assert_eq!(gains[0], r);
    assert!(r > 0. && r < gains[1] && gains[1] < 1.);
    // Opposed rows start at -ln(3) with opposition 1/2. Their labels
    // have odds 3:1. The endpoint must satisfy 2*(r+h) = 2*ln(3).
    assert!((r + gains[1] - 3f64.ln()).abs() < 1e-7);
    let out = apply(&w, gains)?;
    let tied = p.fit_pair_binding_curve(8, &z, &y, &pairs, &f, &w)?;
    assert_eq!(tied, [r, gains[1], gains[1]]);
    let fixed = p.fit_pair_binding_opposition_at(8, &z, &y, &pairs, &f, &w, 0.4)?;
    assert_eq!(fixed[0], 0.4);
    assert!((fixed[1] - (3f64.ln() - 0.4)).abs() < 1e-7);
    assert_eq!(
        p.fit_pair_binding_curve_at(8, &z, &y, &pairs, &f, &w, 0.4)?,
        [0.4, fixed[1], fixed[1]]
    );
    assert_eq!(p.curved_binding_logits(8, &z, &pairs, &f, &w, tied)?, out);
    let scalar = p.profiled_binding_logits(8, &z, &pairs, &f, &w, [r; 2])?;
    assert_eq!(out[..44], scalar[..44]);
    for row in out[44..].chunks_exact(11) {
        assert!((row[0] - row[2] - 3f32.ln()).abs() < 1e-6);
        assert_eq!(row[10], 60.);
    }
    let reverse = w.map(|v| -v);
    assert_eq!(fit(&y, &reverse)?, gains.map(|v| -v));
    assert_eq!(apply(&reverse, fit(&y, &reverse)?)?, out);
    assert_eq!(apply(&w, [0., 1.])?, z);
    assert_eq!(fit(&y, &[0.; 8])?, [0.; 2]);
    assert_eq!(apply(&w, [r, r])?, scalar);
    let neutral =
        p.fit_pair_binding_opposition(4, &[0.; 44], &[0, 0, 1, 2], &pairs, &f[..40], &w)?;
    assert!(neutral[0] > 0.);
    assert_eq!(neutral[0], neutral[1]);
    let same = p.fit_pair_binding_opposition(4, &z[..44], &[0; 4], &pairs, &f[..40], &w)?;
    assert_eq!(same, [1.; 2]);
    assert!(apply(&w, [0., f64::NAN]).is_err());
    assert!(fit(&[0; 7], &w).is_err());
    assert!(fit(&[4; 8], &w).is_err());
    Ok(())
}

#[test]
fn curved_binding_equalizes_two_opposition_levels_without_changing_the_reference(
) -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let mut z = vec![0.; 88];
    for (i, row) in z.chunks_exact_mut(11).enumerate() {
        row[2..4].fill(if i < 4 { 3f32.ln() } else { 7f32.ln() });
        row[10] = 60.;
    }
    let y = [0, 1, 2, 3, 0, 1, 2, 3];
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(8);
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let fit = |w: &[f32]| p.fit_pair_binding_curve(8, &z, &y, &pairs, &f, w);
    let apply = |w: &[f32], g| p.curved_binding_logits(8, &z, &pairs, &f, w, g);
    let gains = fit(&w)?;
    let [r, weak, strong] = gains;
    assert!((r - 21f64.ln() / 8.).abs() < 1e-7);
    assert!(weak < 0. && strong > r);
    let fixed = |w: &[f32], r| p.fit_pair_binding_curve_at(8, &z, &y, &pairs, &f, w, r);
    assert_eq!(fixed(&w, r)?, gains);
    assert_eq!(fixed(&w, 0.)?, [0.; 3]);
    // Both sets of rows agree with a negative reference.
    assert_eq!(fixed(&w, -0.4)?, [-0.4; 3]);
    let adapted = fixed(&w, 0.4)?;
    assert_eq!(adapted[0], 0.4);
    let reverse = w.map(|v| -v);
    assert_eq!(
        apply(&w, adapted)?,
        apply(&reverse, fixed(&reverse, -0.4)?)?
    );
    for row in apply(&w, adapted)?.chunks_exact(11) {
        assert!((row[0] - row[2]).abs() < 1e-6);
    }
    for bad in [1.01, -1.01, f64::NAN, f64::INFINITY] {
        assert!(fixed(&w, bad).is_err());
        assert!(p
            .fit_pair_binding_opposition_at(8, &z, &y, &pairs, &f, &w, bad)
            .is_err());
    }
    assert!(p
        .fit_pair_binding_curve_at(8, &z, &[0; 7], &pairs, &f, &w, 0.)
        .is_err());
    let out = apply(&w, gains)?;
    // At opposition 1/2 and 3/4 the learned shifts must cancel ln(3) and ln(7).
    for row in out.chunks_exact(11) {
        assert!((row[0] - row[2]).abs() < 1e-6);
        assert_eq!(row[10], 60.);
    }
    assert_eq!(apply(&reverse, fit(&reverse)?)?, out);
    assert_eq!(fit(&[0.; 8])?, [0.; 3]);
    assert_eq!(apply(&w, [0., 1., -1.])?, z);
    assert!(apply(&w, [r, f64::NAN, strong]).is_err());
    assert!(apply(&w, [r, weak, 1.01]).is_err());
    Ok(())
}

#[test]
fn guarded_profile_preserves_the_full_winner_set_without_pooling_rows() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let f = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.].repeat(3);
    let w = [0., 2., 0., 0., 0., 0., 0., 0.];
    let mut z = [0.; 33];
    // Break the all-token tie, overtake an unpaired token, then keep
    // the same two tied winners. Only the third proposed row is safe.
    z[11 + 10] = 0.5;
    z[22..24].fill(1.);
    let candidate = p.profiled_binding_logits(3, &z, &pairs, &f, &w, [1.; 2])?;
    let guard = |r| p.guarded_binding_logits(3, &z, &pairs, &f, &w, [1.; 2], r);
    let out = guard(0.)?;
    assert!(candidate[11] > z[21]);
    assert_ne!(candidate[..11], z[..11]);
    assert_ne!(candidate[22..], z[22..]);
    assert_eq!(out[..22], z[..22]);
    assert_eq!(out[22..], candidate[22..]);
    assert_eq!(guard(1.)?, candidate);
    assert!(guard(f64::NAN).is_err());
    assert!(guard(1.01).is_err());
    Ok(())
}

#[test]
fn a_global_flip_can_transfer_to_an_unlabeled_head_but_not_fix_mixed_signs() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let z = [0.; 11];
    let first = [1., 0., 0., 0., 0., 1., 0., 0., 1., -1.];
    let other = [0., 0., 0., 1., 0., 0., 1., 0., 1., -1.];
    let raw = [0., -2., 0., 0., 0., 0., -1., 0.];
    let calibrated = p.calibrate_pair_binding(1, &z, &[0], &pairs, &first, &raw)?;
    let refit = p.fit_pair_binding(1, &z, &[0], &pairs, &first)?;
    let apply = |weights: &[f32]| p.binding_pair_logits(1, &z, &pairs, &other, weights);
    assert!(apply(&calibrated.weights)?[0] > 0.);
    assert_eq!(apply(&refit)?, z);
    let mut mixed = raw;
    mixed[6] = 1.;
    let wrong = p.calibrate_pair_binding(1, &z, &[0], &pairs, &first, &mixed)?;
    assert!(apply(&wrong.weights)?[0] < 0.);
    Ok(())
}

#[test]
fn read_pairs_from_two_heads_last_vs_strict_prefix() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let blend = a.blend(&b, &c, P.to_vec())?.with_query_axis(1)?;
    let pairs = [0, 2, 1, 3];
    let (z, s, v) = blend.forward_pair_evidence(&IDS, [2, 3], &pairs)?;
    let (raw, signals) = blend.forward_pair_rows(&IDS, [2, 3])?;
    assert_eq!(z.data(), raw.data());
    assert_eq!(s, signals);
    assert!(v.iter().any(|d| d.abs() > 1e-4));
    let (_, fused) = m.normalized_qkv(0, &m.embed(&IDS, [2, 3])?)?;
    for (r, ids) in IDS.chunks_exact(3).enumerate() {
        let rows = &fused.data()[r * 36..(r + 1) * 36];
        for (k, &[i, j]) in pairs.as_chunks::<2>().0.iter().enumerate() {
            // Fixture W_O = 0.35 I. Recover the response directly from the
            // unshuffled QKV matrix, not the head-major implementation.
            let sat = |t: usize| {
                let mut d = 0.;
                for u in 0..4 {
                    let value = if t == 2 {
                        rows[32 + u]
                    } else {
                        (rows[8 + u] + rows[20 + u]) * 0.5
                    };
                    let w = m.head.as_slice();
                    d += 0.35 * value * (w[i * 4 + u] - w[j * 4 + u]);
                }
                d / (1. + d * d).sqrt()
            };
            assert!((v[2 * r + k] - (sat(2) - sat(0)) * 0.5).abs() < 1e-6);
        }
        let ctx = blend.prefill_pair(ids[..1].to_vec(), 4096)?;
        assert_eq!(ctx.pair_value_contrasts(&pairs)?, [0., 0.]);
        let tail = ctx.with_suffix(&ids[1..])?;
        let words = tail.cache_values();
        let values = tail.pair_value_contrasts(&pairs)?;
        close(&values, &v[r * 2..r * 2 + 2]);
        assert_eq!(
            tail.pair_value_contrasts(&[3, 1, 2, 0])?,
            [-values[1], -values[0]]
        );
        assert_eq!(tail.cache_values(), words);
        assert!(tail.pair_value_contrasts(&[0, 1, 0, 2]).is_err());
    }
    assert!(blend.forward_pair_evidence(&IDS, [2, 3], &[0, 11]).is_err());
    Ok(())
}

#[test]
fn signed_gain_can_reverse_odds_without_changing_symbol_mass() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let blend = a.blend(&b, &c, P.to_vec())?;
    let mut z = vec![0.; 22];
    z[1] = 1.;
    z[11] = 1.;
    let mut t = z.clone();
    t.swap(0, 1);
    t.swap(11, 12);
    let s = [0.5, -0.5];
    let v = [1., -0.5, 1., 0.5];
    let pairs = [0, 1, 2, 3];
    let gain = blend.fit_pair_residual(2, &z, &t, &[0, 1], &s, &[1., 1.])?;
    assert!((gain - 4.).abs() < 1e-7);
    assert_eq!(
        blend.fit_pair_residual(2, &z, &t, &[0, 1], &s, &[0., 0.])?,
        0.
    );
    let result = blend.pair_residual_logits(2, &z, &pairs, &s, &v, gain)?;
    let reversed = blend.pair_residual_logits(2, &z, &[1, 0, 3, 2], &s, &v.map(|u| -u), gain)?;
    assert_eq!(result, reversed);
    assert_eq!(blend.pair_residual_logits(2, &z, &pairs, &s, &v, 0.)?, z);
    for (i, (a, b)) in z.chunks_exact(11).zip(result.chunks_exact(11)).enumerate() {
        close(&b[..2], &t[i * 11..i * 11 + 2]);
        for j in [0, 2] {
            let mass = |u: &[f32]| u[j].exp() + u[j + 1].exp();
            assert!((mass(a) - mass(b)).abs() < 1e-6);
        }
        assert_eq!(&a[4..], &b[4..]);
    }
    for g in [8.001, -9., f64::NAN] {
        assert!(blend
            .pair_residual_logits(2, &z, &pairs, &s, &v, g)
            .is_err());
    }
    assert!(blend
        .fit_pair_residual(2, &z, &t, &pairs, &s, &v[1..])
        .is_err());
    assert!(blend
        .fit_pair_residual(2, &z, &t, &pairs, &[0., f32::NAN], &v)
        .is_err());
    assert!(blend
        .fit_pair_residual(2, &z, &t, &pairs, &s, &[2.; 4])
        .is_err());
    let huge = vec![2_f32.powi(30); 11];
    assert!(blend
        .pair_residual_logits(1, &huge, &[0, 1], &[1.], &[1.], 1.)
        .is_err());
    Ok(())
}

#[test]
fn tempering_fits_ce_and_releases_only_contested_pairs() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let blend = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let mut z = vec![0.; 44];
    for row in z.chunks_exact_mut(11) {
        row[..5].copy_from_slice(&[2., 0., -2., 4., 5.]);
    }
    let labels = [0, 0, 1, 0];
    let v = [1., 0., -1., 0.5, 1., 1., -1., -0.5];
    let fit = |targets: &[usize], contrasts: &[f32]| {
        blend.fit_pair_tempering(4, &z, targets, &pairs, contrasts)
    };
    let alpha = fit(&labels, &v)?;
    // With three wins in four trials the optimal retained log odds are log(3).
    assert!((alpha - (1. - 3f64.ln() / 2.)).abs() < 1e-12);
    assert_eq!(fit(&[0; 4], &v)?, 0.);
    assert_eq!(fit(&[1; 4], &v)?, 1.);
    assert_eq!(fit(&labels, &[0.; 8])?, 0.);
    assert_eq!(fit(&[2, 3, 2, 2], &[1.; 8])?, 1.);
    assert!(fit(&[4; 4], &v).is_err());
    assert!(fit(&labels[..3], &v).is_err());
    let apply = |s| blend.tempered_pair_logits(4, &z, &pairs, &v, s);
    assert_eq!(apply(0.)?, z);
    let out = apply(1.)?;
    assert_eq!(
        out,
        blend.tempered_pair_logits(4, &z, &[1, 0, 3, 2], &v.map(|u| -u), 1.)?
    );
    assert_eq!(&out[2..4], &z[2..4]);
    for (r, row) in out.chunks_exact(11).enumerate() {
        assert_eq!(&row[4..], &z[4..11]);
        for (k, [i, j]) in [[0, 1], [2, 3]].into_iter().enumerate() {
            let expected = (1. - v[2 * r + k].powi(2)) * (z[i] - z[j]);
            assert!((row[i] - row[j] - expected).abs() < 1e-6);
            let mass = |a: &[f32]| f64::from(a[i]).exp() + f64::from(a[j]).exp();
            assert!((mass(row) / mass(&z) - 1.).abs() < 1e-6);
        }
    }
    close(
        &blend.tempered_pair_logits(4, &z, &pairs, &[1.; 8], alpha)?,
        &blend.pair_scale_logits(4, &z, &pairs, [1., 1. - alpha])?,
    );
    for s in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        assert!(apply(s).is_err());
    }
    for bad in [2., f32::NAN, f32::INFINITY] {
        assert!(fit(&labels, &[bad; 8]).is_err());
    }
    assert!(fit(&labels, &v[1..]).is_err());
    assert!(blend
        .tempered_pair_logits(4, &z, &[0, 1, 1, 2], &v, 0.)
        .is_err());
    assert!(blend
        .tempered_pair_logits(4, &z[..43], &pairs, &v, 1.)
        .is_err());
    let mut huge = vec![0.; 11];
    huge[0] = 1e20;
    huge[2] = -1e20;
    assert!(blend
        .tempered_pair_logits(1, &huge, &[2, 3], &[1.], 1.)
        .is_ok());
    huge[3] = -1e20;
    huge[2] = -2e20;
    assert!(blend
        .tempered_pair_logits(1, &huge, &pairs, &[0., 1.], 1.)
        .is_err());
    Ok(())
}

#[test]
fn supervised_coupling_learns_opposite_rules_with_identical_inputs() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let blend = a.blend(&b, &c, P.to_vec())?;
    let raw = [0.; 44];
    let s = [-0.5, 0.5, -0.5, 0.5];
    let anchor = [-0.25, -0.25, 0.25, 0.25];
    let pairs = [3, 2, 0, 1];
    let v = [0., 1., 0., 1., 0., 1., 0., 1.];
    let fit = |labels: &[usize], t: &[f32], interact| {
        blend.fit_pair_coupling(4, &raw, labels, &pairs, &s, t, &v, interact)
    };
    let labels = [0, 1, 1, 0];
    let w = fit(&labels, &anchor, true)?;
    let inv = fit(&[1, 0, 0, 1], &anchor, true)?;
    assert!(w[3] > 1. && w[3] == -inv[3]);
    assert_eq!(fit(&labels, &anchor, false)?, [0.; 4]);
    let apply = |w| blend.coupled_pair_logits(4, &raw, &pairs, &s, &anchor, &v, w, true);
    let out = apply(w)?;
    let reversed = apply(inv)?;
    for (r, &y) in labels.iter().enumerate() {
        let row = &out[11 * r..11 * r + 11];
        assert!(row[y] > row[1 - y]);
        assert_eq!(row[y], reversed[11 * r + 1 - y]);
        assert!((row[0].exp() + row[1].exp() - 2.).abs() < 1e-6);
        assert_eq!(row[2..], [0.; 9]);
    }
    let flipped = blend.fit_pair_coupling(
        4,
        &raw,
        &labels,
        &[2, 3, 1, 0],
        &s,
        &anchor,
        &v.map(|u| -u),
        true,
    )?;
    assert_eq!(flipped, w);
    assert_eq!(apply([0.; 4])?, raw);
    assert!(apply([2.01; 4]).is_err());
    assert!(apply([f64::NAN; 4]).is_err());
    assert!(fit(&labels, &[1.; 3], true).is_err());
    assert!(fit(&labels, &[f32::NAN; 4], true).is_err());
    assert!(fit(&labels, &[1.1; 4], true).is_err());
    assert!(fit(&labels[..3], &anchor, true).is_err());
    assert!(fit(&[0, 1, 4, 0], &anchor, true).is_err());
    Ok(())
}

#[test]
fn residual_uses_full_teacher_mass_and_respects_the_box() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let blend = a.blend(&b, &c, P.to_vec())?;
    let z = vec![0.; 22];
    let mut t = z.clone();
    t[0] = 1.;
    t[12] = 1.;
    let fit = |t: &[f32], x| blend.fit_pair_residual(2, &z, t, &[0, 1], &[x, x], &[1.; 2]);
    assert_eq!(fit(&t, 1.)?, 0.);
    t[13] = 100.;
    assert!((fit(&t, 1.)? - 1.).abs() < 1e-7);
    assert_eq!(fit(&t, 0.01)?, 8.);
    assert_eq!(fit(&t, -0.01)?, -8.);
    Ok(())
}

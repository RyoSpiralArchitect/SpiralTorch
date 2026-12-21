// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

fn gate() -> CausalLmResult<QueryGeometryBlend> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    a.blend(&b, &c, P.to_vec())
}

fn row(first: f32, second: f32) -> [f32; 11] {
    let mut z = [-2.; 11];
    z[7] = first;
    z[9] = second;
    z
}

#[test]
fn switch_gate_keeps_full_rows_and_abstains_on_ties() -> CausalLmResult<()> {
    let p = gate()?;
    let mut outside = row(0., 4.);
    outside[10] = 4.;
    let a = [
        row(1., 0.),
        row(3., 0.),
        row(1., 1.),
        row(1., 0.),
        row(1., 0.),
    ];
    let b = [row(0., 3.), row(0., 1.), row(0., 3.), outside, row(5., 0.)];
    let read = |t| p.switch_gate_logits(5, a.as_flattened(), b.as_flattened(), t);
    assert_eq!(read(1.)?, a.concat());
    assert_eq!(read(0.75)?, a.concat());
    assert_eq!(read(0.25)?, [b[0], a[1], a[2], a[3], a[4]].concat());
    assert_eq!(read(0.)?, [b[0], b[1], a[2], a[3], a[4]].concat());
    assert_eq!(p.switch_gate_logits(1, &a[0], &b[0], 0.5)?, b[0]);
    Ok(())
}

#[test]
fn switch_gate_fits_full_soft_loss_not_clean_accuracy() -> CausalLmResult<()> {
    let p = gate()?;
    let a = [row(1., 0.), row(3., 0.), row(1., 0.)];
    let b = [row(0., 3.), row(0., 1.), row(2., 0.)];
    let fit = |prob: &[f64]| {
        p.fit_soft_switch_gate(
            3,
            a.as_flattened(),
            b.as_flattened(),
            &[9; 3],
            &[7; 3],
            prob,
        )
    };
    let [threshold, gain] = fit(&[0.125, 1., 0.])?;
    assert_eq!(threshold, 0.5);
    let ce = |z: [f32; 11]| {
        z.iter().map(|&v| f64::from(v).exp()).sum::<f64>().ln()
            - 0.875 * f64::from(z[9])
            - 0.125 * f64::from(z[7])
    };
    assert!((gain - (ce(a[0]) - ce(b[0])) / 3.).abs() < 1e-12);
    assert_eq!(fit(&[1., 1., 0.])?, [1., 0.]);
    assert_eq!(fit(&[0.; 3])?[0], 0.);
    // Both rows are correctable, but the first candidate has become
    // overconfident relative to the supplied target distribution.
    let extreme = row(0., 100.);
    assert_eq!(
        p.fit_soft_switch_gate(1, &a[0], &extreme, &[9], &[7], &[0.125])?,
        [1., 0.]
    );
    Ok(())
}

#[test]
fn switch_gate_cannot_split_a_tied_score_group() -> CausalLmResult<()> {
    let p = gate()?;
    let a = row(1., 0.).repeat(2);
    let b = row(0., 1.).repeat(2);
    for targets in [[7, 9], [9, 7]] {
        assert_eq!(
            p.fit_soft_switch_gate(2, &a, &b, &targets, &[10; 2], &[0.; 2])?,
            [1., 0.]
        );
    }
    // f32 subtraction of the two largest finite magnitudes would overflow.
    let mut x = [f32::MIN; 11];
    x[9] = f32::MAX;
    let mut y = x;
    y.swap(7, 9);
    assert_eq!(p.switch_gate_logits(1, &x, &y, 0.5)?, x);
    let [t, g] = p.fit_soft_switch_gate(1, &x, &y, &[7], &[9], &[0.])?;
    assert_eq!([t, g], [0., 2. * f64::from(f32::MAX)]);
    Ok(())
}

#[test]
fn switch_gate_validates_even_rows_it_would_never_accept() -> CausalLmResult<()> {
    let p = gate()?;
    let r = row(1., 1.);
    for bad in [f64::NAN, f64::INFINITY, -0.01, 1.01] {
        assert!(p.switch_gate_logits(1, &r, &r, bad).is_err());
        assert!(p
            .fit_soft_switch_gate(1, &r, &r, &[1], &[2], &[bad])
            .is_err());
    }
    for z in [row(f32::NAN, 0.), row(0., f32::NEG_INFINITY)] {
        assert!(p.switch_gate_logits(1, &r, &z, 1.).is_err());
        assert!(p
            .fit_soft_switch_gate(1, &z, &r, &[1], &[2], &[0.])
            .is_err());
    }
    assert!(p.switch_gate_logits(0, &[], &[], 1.).is_err());
    assert!(p.switch_gate_logits(1, &r[..10], &r, 0.).is_err());
    assert!(p
        .fit_soft_switch_gate(1, &r, &r, &[11], &[2], &[1.])
        .is_err());
    assert!(p
        .fit_soft_switch_gate(1, &r, &r, &[1], &[11], &[0.])
        .is_err());
    assert!(p.fit_soft_switch_gate(1, &r, &r, &[1], &[], &[0.]).is_err());
    Ok(())
}

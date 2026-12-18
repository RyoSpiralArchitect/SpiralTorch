// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

#[test]
fn learns_head_local_polar_factors_without_value_support() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let frame = [0., -1., 1., 0., 0.6, 0.8, 0.8, -0.6];
    // Different scales and non-orthogonal observations, including a reflection.
    let x = [0.5, 0., 0.5, 0., 0.25, 0.25, 0., 0.25, 1., -1.];
    let y = [0., 0.5, 0.3, 0.4, -0.25, 0.25, 0.2, -0.15, 0., 0.];
    let t = p.fit_pair_alignment(1, &pairs, &x, &y)?;
    assert_eq!(t.ranks(), &[2, 2]);
    assert!(t.max_relative_errors().iter().all(|&e| e < 1e-6));
    close(t.frame().unwrap(), &frame);
    let w = [1., 2., -3., 0., 0., 1., 0., -1.];
    let moved = t.transport_pair_binding(&w)?;
    close(&moved, &p.transport_pair_binding(&w, &frame)?);
    let reverse = p.fit_pair_alignment(1, &pairs, &y, &x)?;
    close(&reverse.transport_pair_binding(&moved)?, &w);
    Ok(())
}

#[test]
fn incomplete_alignment_requires_support_on_both_sides_of_each_map() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let x = [1., 0., 0., 0., 0., 0., 1., 0., 0., 0.];
    let y = [0., -1., 0., 0., 0., 0., 0., 1., 0., 0.];
    let t = p.fit_pair_alignment(1, &pairs, &x, &y)?;
    assert_eq!(t.ranks(), &[1, 1]);
    assert!(t.frame().is_none());
    let w = [2., 0., 0., 0., 1., 0., 0., 0.];
    close(
        &t.transport_pair_binding(&w)?,
        &[0., 0., 0., 2., 0., 0., 0., 1.],
    );
    for i in [1, 2, 3, 5, 6, 7] {
        let mut bad = w;
        bad[i] = 0.001;
        assert!(t.transport_pair_binding(&bad).is_err());
    }
    assert!(t.transport_pair_binding(&w[1..]).is_err());
    assert!(t.transport_pair_binding(&[f32::NAN; 8]).is_err());
    let mut one = x;
    one[6] = 0.;
    let single = p.fit_pair_alignment(1, &pairs, &one, &one)?;
    assert_eq!(single.ranks(), &[1, 0]);
    assert!(single.transport_pair_binding(&w).is_err());
    let only = [8., 0., 0., 0., 0., 0., 0., 0.];
    close(&single.transport_pair_binding(&only)?, &only);
    Ok(())
}

#[test]
fn alignment_rejects_empty_conflicting_or_unresolved_observations() -> CausalLmResult<()> {
    let m = gradient_model();
    let [a, b, c] = experts(&m);
    let p = a.blend(&b, &c, P.to_vec())?;
    let pairs = [0, 1, 2, 3];
    let x = [1., 0., 0., 0., 1., 0., 0., 0., 0., 0.];
    let mut bad = x;
    bad[4] = 0.;
    bad[5] = 1.;
    let zero = [0.; 10];
    let unresolved = [1., 0., 0., 0., 0., 0.0001, 0., 0., 0., 0.];
    for (a, b) in [
        (zero, zero),
        (zero, x),
        (x, bad),
        (unresolved, unresolved),
        (x, [f32::NAN; 10]),
    ] {
        assert!(p.fit_pair_alignment(1, &pairs, &a, &b).is_err());
    }
    assert!(p.fit_pair_alignment(0, &pairs, &[], &[]).is_err());
    assert!(p.fit_pair_alignment(1, &pairs, &x, &x[1..]).is_err());
    assert!(p.fit_pair_alignment(1, &[0, 1, 2, 1], &x, &x).is_err());
    Ok(())
}

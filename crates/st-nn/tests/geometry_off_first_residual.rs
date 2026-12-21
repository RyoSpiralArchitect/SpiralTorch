#[path = "../examples/support/byte_decoder/first_residual.rs"]
mod first_residual;
use first_residual::compare;

const X: [f32; 4] = [1., -2., 3., 4.];
const V: [f32; 4] = [0.5, 1., 2., -1.];
const W: [f32; 16] = [
    1., 2., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., -1., 0.,
];
const B: [f32; 4] = [0.5, 0., -1., 1.];
const P: [f32; 4] = [1., 2., 0., 3.];

fn observe(merged: [f32; 4], p: [f32; 4], r: [f32; 4]) -> first_residual::Differences {
    compare(
        &X.map(f32::to_bits),
        &V.map(f32::to_bits),
        &merged.map(f32::to_bits),
        &p.map(f32::to_bits),
        &r.map(f32::to_bits),
        (&W.map(f32::to_bits), &B.map(f32::to_bits)),
        (&W, &B),
    )
    .unwrap()
}

#[test]
fn distinguishes_projection_loss_from_losing_a_correct_projection_at_the_add() {
    let ok = observe(V, P, [2., 0., 3., 7.]);
    assert_eq!(
        (
            ok.binding,
            ok.merged_vs_v,
            ok.projection_vs_linear,
            ok.residual_vs_sum
        ),
        (0., 0., 0., 0.)
    );
    assert_eq!((ok.residual_vs_input, ok.projection_span), (3., 3.));
    let producer = observe(V, [0.; 4], X);
    assert_eq!(
        (producer.projection_vs_linear, producer.residual_vs_sum),
        (3., 0.)
    );
    let consumer = observe(V, P, X);
    assert_eq!(
        (consumer.projection_vs_linear, consumer.residual_vs_sum),
        (0., 3.)
    );
    assert_eq!(observe([0.; 4], P, X).merged_vs_v, 2.);
}

#[test]
fn detects_changed_bindings_but_does_not_diagnose_zero_or_constant_projection_from_logits() {
    let zero = [0; 4];
    for offset in [0.0_f32, 2.0] {
        let bias = [offset; 4].map(f32::to_bits);
        let r = X.map(|v| (v + offset).to_bits());
        let d = compare(
            &X.map(f32::to_bits),
            &zero,
            &zero,
            &bias,
            &r,
            (&[0; 16], &bias),
            (&W, &[offset; 4]),
        )
        .unwrap();
        assert_eq!(
            (
                d.binding,
                d.projection_vs_linear,
                d.residual_vs_sum,
                d.projection_span
            ),
            (2., 0., 0., 0.)
        );
        assert_eq!(d.residual_vs_input, f64::from(offset));
    }
}

#[test]
fn reports_invalid_operands_and_overflow_instead_of_folding_them_away() {
    let zero = [0; 4];
    for (x, p) in [(f32::NAN, 0.), (f32::MAX, f32::MAX)] {
        assert!(compare(
            &[x.to_bits(); 4],
            &zero,
            &zero,
            &[p.to_bits(); 4],
            &zero,
            (&[0; 16], &zero),
            (&[0.; 16], &[0.; 4])
        )
        .is_err());
    }
}

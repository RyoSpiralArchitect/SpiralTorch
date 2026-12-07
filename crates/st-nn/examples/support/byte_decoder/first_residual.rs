//! First causal row of the four-lane public fixture. These are observations, not pass gates.
use std::fmt;

#[derive(Default)]
pub(crate) struct Differences {
    pub(crate) binding: f64,
    pub(crate) merged_vs_v: f64,
    pub(crate) projection_vs_linear: f64,
    pub(crate) residual_vs_sum: f64,
    pub(crate) residual_vs_input: f64,
    pub(crate) projection_span: f64,
}

impl fmt::Display for Differences {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "max_abs(binding-fixture)={:e} max_abs(merged-V)={:e} max_abs(P-linear)={:e} \
             max_abs(R-f32(X+P))={:e} max_abs(R-X)={:e} span(P)={:e}",
            self.binding,
            self.merged_vs_v,
            self.projection_vs_linear,
            self.residual_vs_sum,
            self.residual_vs_input,
            self.projection_span
        )
    }
}

pub(crate) fn compare(
    input: &[u32; 4],
    value: &[u32; 4],
    merged: &[u32; 4],
    projection: &[u32; 4],
    residual: &[u32; 4],
    (weight, bias): (&[u32; 16], &[u32; 4]),
    (ref_w, ref_b): (&[f32; 16], &[f32; 4]),
) -> Result<Differences, &'static str> {
    let finite = |v: &u32| f32::from_bits(*v).is_finite();
    if ![input, value, merged, projection, residual, bias]
        .iter()
        .all(|row| row.iter().all(finite))
        || !weight.iter().all(finite)
        || !ref_w.iter().chain(ref_b).all(|v| v.is_finite())
    {
        return Err("non-finite first-token operand");
    }
    let f = |bits: u32| f64::from(f32::from_bits(bits));
    let mut d = Differences::default();
    for (&word, &expected) in weight.iter().chain(bias).zip(ref_w.iter().chain(ref_b)) {
        d.binding = d.binding.max((f(word) - f64::from(expected)).abs());
    }
    let mut lo = f(projection[0]);
    let mut hi = lo;
    for i in 0..4 {
        let p = f(projection[i]);
        let r = f(residual[i]);
        let sum = f32::from_bits(input[i]) + f32::from_bits(projection[i]);
        if !sum.is_finite() {
            return Err("non-finite residual reference sum");
        }
        let linear = (0..4).fold(f(bias[i]), |acc, j| {
            acc + f(merged[j]) * f(weight[j * 4 + i])
        });
        d.merged_vs_v = d.merged_vs_v.max((f(merged[i]) - f(value[i])).abs());
        d.projection_vs_linear = d.projection_vs_linear.max((p - linear).abs());
        d.residual_vs_sum = d.residual_vs_sum.max((r - f64::from(sum)).abs());
        d.residual_vs_input = d.residual_vs_input.max((r - f(input[i])).abs());
        lo = lo.min(p);
        hi = hi.max(p);
    }
    d.projection_span = hi - lo;
    Ok(d)
}

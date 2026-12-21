//! Trace-matched direct sum: two independent decoder-width parameter blocks per field.
use super::*;

pub(super) fn factors([polar, governed]: [f64; 2]) -> CausalLmResult<[f64; 2]> {
    if !(polar.is_finite() && governed.is_finite() && polar > 0. && governed > 0.) {
        return Err("both governor blocks need positive finite training trace".into());
    }
    let ratio = polar / governed;
    if !(1. / 4096. ..=4096.).contains(&ratio) {
        return Err("governor block trace ratio exceeds scale budget".into());
    }
    Ok([std::f64::consts::FRAC_1_SQRT_2, libm::sqrt(0.5 * ratio)])
}

pub(super) fn traces(t: &Table, cases: &[fit::Example]) -> [f64; 2] {
    let d = t.rows[0].len() / 2;
    let mut trace = [0.; 2];
    for e in cases.iter().filter(|e| e.y < 3) {
        for r in (0..3).filter(|&r| r != e.y) {
            for l in 0..2 {
                let a = &t.rows[e.m[e.y][l]];
                let b = &t.rows[e.m[r][l]];
                for (k, v) in trace.iter_mut().enumerate() {
                    for j in k * d..(k + 1) * d {
                        let diff = f64::from(a[j]) - f64::from(b[j]);
                        *v += diff * diff;
                    }
                }
            }
        }
    }
    trace
}

pub(super) fn scale(t: &mut Table, traces: [f64; 2]) -> CausalLmResult<()> {
    let [a, b] = factors(traces)?;
    for row in &mut t.rows {
        let half = row.len() / 2;
        let (polar, governed) = row.split_at_mut(half);
        for (block, factor) in [(polar, a), (governed, b)] {
            for x in block {
                *x = (f64::from(*x) * factor) as f32;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_independent_blocks_share_trace_not_weights() {
        let mut t = Table::new(1, Feature::LocalPolarizedGoverned);
        t.rows.extend([vec![2., 0.], vec![0., 4.]]);
        let cases = [fit::Example {
            lexical: [0.; 3],
            m: [[0, 0], [1, 0], [0, 2]],
            y: 0,
        }];
        let energy = traces(&t, &cases);
        assert_eq!(energy, [4., 16.]);
        scale(&mut t, energy).unwrap();
        let after = traces(&t, &cases);
        assert!((after[0] - 2.).abs() < 1e-6 && (after[1] - 2.).abs() < 1e-6);
        let w = [0.1, 0.2, -0.3, 0.4];
        let pass = |w: &[f64]| {
            fit::gradients(
                &t,
                &cases,
                Mode::Both,
                w,
                0.,
                &[],
                residual::Objective::None,
            )
        };
        let (_, g, _, _) = pass(&w);
        for j in 0..4 {
            let at = |dx: f64| {
                let mut x = w;
                x[j] += dx;
                pass(&x).0
            };
            assert!((g[j] - (at(1e-5) - at(-1e-5)) / 2e-5).abs() < 1e-9);
        }
        assert_ne!(g[0], 0.);
        assert_ne!(g[3], 0.);
        assert_eq!(g[1], 0.);
        assert_eq!(g[2], 0.);
        for e in [[0., 1.], [1., 0.], [f64::INFINITY, 1.], [1., 1e-99]] {
            assert!(factors(e).is_err());
        }
    }
}

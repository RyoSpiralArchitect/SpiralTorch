// SPDX-License-Identifier: AGPL-3.0-or-later
//! Part of an expert's slope displacement not tested by the rank inputs.
use super::*;

pub(super) struct Span {
    width: usize,
    basis: Vec<Vec<f64>>,
    pub(super) limit: f64,
}

impl Span {
    pub(super) fn new(features: &[f32], width: usize, limit: f64) -> CausalLmResult<Self> {
        if width == 0
            || !features.len().is_multiple_of(width)
            || features.iter().any(|x| !x.is_finite())
        {
            return Err("invalid reference features for slope projection".into());
        }
        Ok(Self {
            width,
            basis: alignment::feature_basis(features, width),
            limit,
        })
    }

    pub(super) fn rank(&self) -> usize {
        self.basis.len()
    }

    pub(super) fn measure(
        &self,
        before: &[f32],
        trial: &[f32],
    ) -> CausalLmResult<(Option<f64>, f64)> {
        let stride = self.width + 1;
        if before.len() != trial.len() || !before.len().is_multiple_of(stride) {
            return Err("incompatible reference slope matrices".into());
        }
        let mut total = 0.;
        let mut visible = 0.;
        let mut unseen = 0.;
        let mut residual = vec![0.; self.width];
        for (old, new) in before.chunks_exact(stride).zip(trial.chunks_exact(stride)) {
            // Column zero is the frozen intercept. Difference after rounding,
            // not the intended step, and accumulate across all output rows.
            let delta = old[1..]
                .iter()
                .zip(&new[1..])
                .map(|(&a, &b)| f64::from(b) - f64::from(a));
            for (x, change) in residual.iter_mut().zip(delta.clone()) {
                *x = change;
                total += change * change;
            }
            if self.rank() == self.width {
                continue;
            }
            alignment::remove_span(&mut residual, &self.basis);
            // Do not recover a small residual by subtracting squared norms.
            for (change, &rest) in delta.zip(&residual) {
                visible += (change - rest).powi(2);
                unseen += rest * rest;
            }
        }
        if !total.is_finite() || !visible.is_finite() || !unseen.is_finite() {
            return Err("nonfinite reference slope displacement".into());
        }
        if self.rank() == self.width {
            visible = total;
        }
        let fraction = (total > 0.).then(|| (visible / total).sqrt().min(1.));
        Ok((fraction, unseen.sqrt()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_measures_the_rounded_slope_not_the_radius_or_intercept() {
        let span = Span::new(&[2., 0., -3., 0., 0., 0.], 2, 0.).unwrap();
        assert_eq!(span.rank(), 1);
        let start = [9., 1., 0., 7., 0., 0.];
        let end = [9., 4., 0., 7., 0., 4.];
        assert_eq!(span.measure(&start, &end).unwrap(), (Some(0.6), 4.));
        assert_eq!(span.measure(&start, &start).unwrap(), (None, 0.));
        let tiny = [9., 2., 1e-20, 7., 0., 0.];
        assert_eq!(span.measure(&start, &tiny).unwrap().1, f64::from(tiny[2]));
        let rounded = [9., 1. + f32::EPSILON / 4., 1., 7., 0., 0.];
        assert_eq!(span.measure(&start, &rounded).unwrap(), (Some(0.), 1.));
        let empty = Span::new(&[0., 0.], 2, 0.).unwrap();
        assert_eq!(empty.measure(&start, &end).unwrap(), (Some(0.), 5.));
        let full = Span::new(&[1., 0., 1., 1e-6], 2, 0.).unwrap();
        assert_eq!(full.measure(&start, &end).unwrap(), (Some(1.), 0.));
        assert!(Span::new(&[f32::NAN], 1, 0.).is_err());
        assert!(span.measure(&start, &[f32::INFINITY; 6]).is_err());
        assert!(span.measure(&start, &[0.; 3]).is_err());
    }

    #[test]
    fn protecting_a_coordinate_can_hide_motion_from_a_different_reference() {
        let span = Span::new(&[-0.6, 0.6, 0.28_f32.sqrt()], 3, 0.).unwrap();
        let before = [0.; 4];
        for (t, u, expected) in [(1., 0., 0.6), (0.8, 0.6, 0.12)] {
            let (seen, rest) = span.measure(&before, &[0., t, u, 0.]).unwrap();
            assert!((seen.unwrap() - expected).abs() < 1e-7);
            assert!((rest.powi(2) + expected.powi(2) - 1.).abs() < 1e-7);
        }
    }
}

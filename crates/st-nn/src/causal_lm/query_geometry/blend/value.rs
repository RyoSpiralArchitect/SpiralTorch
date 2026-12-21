// SPDX-License-Identifier: AGPL-3.0-or-later
//! Couple a projected query to agreement between the current and past values.
use super::*;
use st_kernel_contracts::attention::AttentionMask;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryValueAlignment {
    /// Signed agreement and its interaction with the projected query.
    Signed,
    /// Matched feature count without the sign of agreement.
    Magnitude,
    /// Preserve the sign but omit the product.
    Additive,
    /// Signed agreement plus the bounded query radius instead of the product.
    Amplitude,
    /// Signed agreement plus the bounded pre-geometry best-past minus self QK score.
    Competition,
    /// Signed agreement plus the square of the bounded query projection.
    Square,
    /// Signed V agreement, query radius r, and x*r for projected query x.
    RadialOdd,
    /// Matched control using |x|*r, keeping the same signed linear x slope.
    RadialEven,
}

impl QueryValueAlignment {
    pub fn parse(mode: &str) -> CausalLmResult<Self> {
        match mode {
            "signed" => Ok(Self::Signed),
            "magnitude" => Ok(Self::Magnitude),
            "additive" => Ok(Self::Additive),
            "amplitude" => Ok(Self::Amplitude),
            "competition" => Ok(Self::Competition),
            "square" => Ok(Self::Square),
            "radial_odd" => Ok(Self::RadialOdd),
            "radial_even" => Ok(Self::RadialEven),
            _ => Err(
                "expected signed, magnitude, additive, amplitude, competition, square, radial_odd or radial_even value alignment"
                    .into(),
            ),
        }
    }
    pub(super) fn feature_kind(self) -> &'static str {
        match self {
            Self::Signed => "query_value_signed",
            Self::Magnitude => "query_value_magnitude",
            Self::Additive => "query_value_additive",
            Self::Amplitude => "query_value_amplitude",
            Self::Competition => "query_value_competition",
            Self::Square => "query_value_square",
            Self::RadialOdd => "query_value_radial_odd",
            Self::RadialEven => "query_value_radial_even",
        }
    }
}

impl QueryGeometryBlend {
    /// Append zero coefficients for strict-prefix V agreement. The existing
    /// direction, its slope and the intercept are preserved in each row.
    pub fn with_value_alignment(&self, mode: QueryValueAlignment) -> CausalLmResult<Self> {
        let Selector::Directions(v) = &self.selector else {
            return Err("value alignment requires a scalar query direction per head".into());
        };
        let selector = Selector::Aligned(v.clone(), mode);
        let n = self.experts[0].selector_count(&selector)?;
        let mut parameters = vec![0.; n];
        for (to, from) in parameters
            .chunks_exact_mut(selector.stride())
            .zip(self.parameters.chunks_exact(2))
        {
            to[..2].copy_from_slice(from);
        }
        Ok(Self {
            selector,
            parameters: Arc::new(parameters),
            experts: self.experts.clone(),
        })
    }

    /// Substitute `offset + slope * x^2` for the amplitude feature, with x
    /// the bounded projection. Fold into a normal square checkpoint without
    /// retraining. Predictions need not match outside the assumed relation.
    pub fn with_amplitude_proxy(&self, offset: f32, slope: f32) -> CausalLmResult<Self> {
        let Selector::Aligned(v, QueryValueAlignment::Amplitude) = &self.selector else {
            return Err("expected an amplitude value alignment selector".into());
        };
        if !offset.is_finite() || !slope.is_finite() {
            return Err("expected finite amplitude proxy coefficients".into());
        }
        let mut parameters = self.parameters().to_vec();
        for row in parameters.chunks_exact_mut(4) {
            let z = row[3];
            row[0] = z.mul_add(offset, row[0]);
            row[3] = z * slope;
            if !row[0].is_finite() || !row[3].is_finite() {
                return Err("amplitude proxy coefficient overflow".into());
            }
        }
        Ok(Self {
            selector: Selector::Aligned(v.clone(), QueryValueAlignment::Square),
            parameters: Arc::new(parameters),
            experts: self.experts.clone(),
        })
    }

    /// Drop the alignment and its companions, retaining the learned Q slope and bias.
    pub fn without_value_alignment(&self) -> CausalLmResult<Self> {
        let Selector::Aligned(v, _) = &self.selector else {
            return Err("expected a value alignment selector".into());
        };
        let parameters = self
            .parameters
            .chunks_exact(self.selector.stride())
            .flat_map(|p| [p[0], p[1]])
            .collect();
        Ok(Self {
            selector: Selector::Directions(v.clone()),
            parameters: Arc::new(parameters),
            experts: self.experts.clone(),
        })
    }
}

impl Selector {
    // V is already head-major in the decoder's KV cache, including the
    // prefix. Rebuild the sum in the same order for full and suffix reads.
    pub(super) fn visit_alignment(
        &self,
        input: decoder::QueryInput<'_>,
        last_only: bool,
        mut visit: impl FnMut(usize, &[f32]),
    ) -> CausalLmResult<()> {
        let Self::Aligned(directions, mode) = self else {
            return Err("expected a value alignment selector".into());
        };
        let spec = input.spec;
        let AttentionMask::Causal {
            query_offset: start,
        } = spec.mask()
        else {
            return Err("value alignment requires causal attention".into());
        };
        let (n, q, k, d) = (
            spec.contexts(),
            spec.queries(),
            spec.keys(),
            spec.head_dim(),
        );
        if q == 0
            || d == 0
            || start.checked_add(q) != Some(k)
            || input.value.len() != n * k * d
            || input.key.len() != n * k * d
            || input.query.len() != n * q * d
            || directions.is_empty()
            || !directions.len().is_multiple_of(d)
        {
            return Err("invalid value alignment shape".into());
        }
        let heads = directions.len() / d;
        if !n.is_multiple_of(heads) {
            return Err("incomplete value alignment heads".into());
        }
        let first = if last_only { k - 1 } else { start };
        let columns = self.stride() - 1;
        let mut prefix = vec![0.; d];
        for (ctx, values) in input.value.chunks_exact(k * d).enumerate() {
            prefix.fill(0.);
            for (j, current) in values.chunks_exact(d).enumerate() {
                if j >= first {
                    let offset = (ctx * q + j - start) * d;
                    let query = &input.query[offset..offset + d];
                    let x = self.query_input(query, ctx % heads);
                    let cosine = cosine(&prefix, current);
                    let a = if *mode == QueryValueAlignment::Magnitude {
                        cosine.abs()
                    } else {
                        cosine
                    };
                    let companion = match mode {
                        QueryValueAlignment::Competition => {
                            let base = ctx * k * d;
                            let last = j.saturating_sub(input.lag);
                            competition(
                                query,
                                &input.key[base..base + (last + 1) * d],
                                spec.scale(),
                            )
                        }
                        QueryValueAlignment::Amplitude
                        | QueryValueAlignment::RadialOdd
                        | QueryValueAlignment::RadialEven => radial_feature(query),
                        QueryValueAlignment::Square => x * x,
                        QueryValueAlignment::Signed | QueryValueAlignment::Magnitude => x * a,
                        QueryValueAlignment::Additive => 0.,
                    };
                    if !x.is_finite() || !a.is_finite() || !companion.is_finite() {
                        return Err("nonfinite value alignment".into());
                    }
                    let interaction = match mode {
                        QueryValueAlignment::RadialOdd => x * companion,
                        QueryValueAlignment::RadialEven => x.abs() * companion,
                        _ => 0.,
                    };
                    let row = [x, a, companion, interaction];
                    visit(ctx * (k - first) + (j - first), &row[..columns]);
                }
                for (p, &v) in prefix.iter_mut().zip(current) {
                    *p += f64::from(v);
                }
            }
        }
        Ok(())
    }
}

// Lag maps the first positions to repeated copies of K[0]. A max needs
// each distinct past key just once. With only K[0] there is no gap.
fn competition(query: &[f32], visible: &[f32], scale: f32) -> f32 {
    let (past, current) = visible.split_at(visible.len() - query.len());
    if past.is_empty() {
        return 0.;
    }
    let mut best = f64::NEG_INFINITY;
    for key in past.chunks_exact(query.len()) {
        // Subtract before projecting to cancel common key offsets.
        let mut gap = 0.;
        for ((&q, &k), &own) in query.iter().zip(key).zip(current) {
            gap += f64::from(q) * (f64::from(k) - f64::from(own));
        }
        if !gap.is_finite() {
            return f32::NAN;
        }
        best = best.max(gap * f64::from(scale));
    }
    (best / (1. + best * best).sqrt()) as f32
}

fn cosine(prefix: &[f64], current: &[f32]) -> f32 {
    let (mut dot, mut left, mut right) = (0., 0., 0.);
    for (&x, &y) in prefix.iter().zip(current) {
        let y = f64::from(y);
        dot += x * y;
        left += x * x;
        right += y * y;
    }
    if left == 0. || right == 0. {
        0.
    } else {
        (dot / (left * right).sqrt()).clamp(-1., 1.) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use st_kernel_contracts::attention::AttentionSpec;

    fn rows<const N: usize>(
        s: &Selector,
        input: decoder::QueryInput<'_>,
        last_only: bool,
    ) -> CausalLmResult<Vec<[f32; N]>> {
        let mut out = Vec::new();
        s.visit_alignment(input, last_only, |i, row| {
            assert_eq!(i, out.len());
            out.push(row.try_into().unwrap());
        })?;
        Ok(out)
    }

    #[test]
    fn radial_parity_flips_only_the_projected_factor() -> CausalLmResult<()> {
        let shape = [1, 1, 2, 1];
        let spec = AttentionSpec::new(
            &shape,
            &shape,
            &shape,
            1.,
            AttentionMask::Causal { query_offset: 0 },
        )?;
        for q in [0.5, 2.] {
            let input = decoder::QueryInput {
                spec,
                query: &[q, -q],
                key: &[0.; 2],
                value: &[0.; 2],
                lag: 0,
            };
            let read = |mode| rows::<4>(&Selector::Aligned(vec![1.].into(), mode), input, false);
            let odd = read(QueryValueAlignment::RadialOdd)?;
            let even = read(QueryValueAlignment::RadialEven)?;
            assert_eq!(odd[0], even[0]);
            assert_eq!(odd[1][..3], even[1][..3]);
            assert_eq!(odd[1][3], -odd[0][3]);
            assert_eq!(even[1][3], even[0][3]);
            assert_eq!(odd[0][3], odd[0][0] * odd[0][2]);
            assert_eq!(odd[0][3] > 0., q > 1.);
        }
        Ok(())
    }

    #[test]
    fn square_cannot_distinguish_equal_projections_at_different_radii() -> CausalLmResult<()> {
        let shape = [1, 1, 2, 2];
        let spec = AttentionSpec::new(
            &shape,
            &shape,
            &shape,
            1.,
            AttentionMask::Causal { query_offset: 0 },
        )?;
        // Both projections are 1/sqrt(2), but ||Q||^2 changes from 1 to 7.
        let input = decoder::QueryInput {
            spec,
            query: &[1., 0., 2., 3f32.sqrt()],
            key: &[0.; 4],
            value: &[0.; 4],
            lag: 0,
        };
        let read = |mode| -> CausalLmResult<Vec<[f32; 3]>> {
            rows(&Selector::Aligned(vec![1., 0.].into(), mode), input, false)
        };
        let square = read(QueryValueAlignment::Square)?;
        let radius = read(QueryValueAlignment::Amplitude)?;
        assert_eq!(square[0], square[1]);
        assert!((square[0][2] - 0.5).abs() < 1e-6);
        assert_eq!(radius[0][2], 0.);
        assert!((radius[1][2] - 0.75).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn competition_tracks_the_best_visible_key_before_geometry() -> CausalLmResult<()> {
        let shape = [1, 2, 4, 1];
        let spec = AttentionSpec::new(
            &shape,
            &shape,
            &shape,
            0.5,
            AttentionMask::Causal { query_offset: 0 },
        )?;
        let input = decoder::QueryInput {
            spec,
            query: &[2.; 8],
            key: &[3., 2., 4., 0., 0., 1., 1., 2.],
            value: &[0.; 8],
            lag: 0,
        };
        let read = |mode, input| -> CausalLmResult<Vec<f32>> {
            let s = Selector::Aligned(vec![1., 1.].into(), mode);
            Ok(rows::<3>(&s, input, false)?
                .into_iter()
                .map(|r| r[2])
                .collect())
        };
        let mode = QueryValueAlignment::Competition;
        let a = std::f32::consts::FRAC_1_SQRT_2;
        let b = (16.0_f64 / 17.).sqrt() as f32;
        assert_eq!(read(mode, input)?, [0., a, -a, b, 0., -a, 0., -a]);
        assert_eq!(
            read(mode, decoder::QueryInput { lag: 1, ..input })?,
            [0., 0., a, -a, 0., 0., -a, 0.]
        );
        assert_eq!(read(QueryValueAlignment::Amplitude, input)?, [0.6; 8]);
        assert!(read(
            mode,
            decoder::QueryInput {
                key: &[1.; 7],
                ..input
            }
        )
        .is_err());
        assert!(read(
            mode,
            decoder::QueryInput {
                key: &[f32::NAN; 8],
                ..input
            }
        )
        .is_err());
        assert_eq!(competition(&[1., 1.], &[f32::MAX, 1., f32::MAX, 0.], 1.), a);
        Ok(())
    }

    #[test]
    fn prefix_is_strict_head_local_and_does_not_shift_with_lag() -> CausalLmResult<()> {
        let values = [
            1., 0., 1., 0., -2., 0., 0., 1., 0., -1., 0., 1., 1., 0., 1., 1.,
        ];
        let select = Selector::Aligned(vec![1., 0., 0., 1.].into(), QueryValueAlignment::Signed);
        let read = |n, last_only| -> CausalLmResult<Vec<[f32; 3]>> {
            let shape = [1, 2, 4, 2];
            let spec = AttentionSpec::new(
                &[1, 2, n, 2],
                &shape,
                &shape,
                1.,
                AttentionMask::Causal {
                    query_offset: 4 - n,
                },
            )?;
            let queries = [1., 0., 1., 0.].repeat(n);
            rows(
                &select,
                decoder::QueryInput {
                    spec,
                    query: &queries,
                    key: &[0.; 16],
                    value: &values,
                    lag: 2,
                },
                last_only,
            )
        };
        let all = read(4, false)?;
        assert_eq!(
            all.iter().map(|r| r[1]).collect::<Vec<_>>(),
            [
                0.,
                1.,
                -1.,
                0.,
                0.,
                -1.,
                0.,
                std::f32::consts::FRAC_1_SQRT_2
            ]
        );
        assert_eq!(read(2, false)?, [all[2], all[3], all[6], all[7]]);
        assert_eq!(read(4, true)?, [all[3], all[7]]);
        assert_eq!(all[2][2], -all[2][0]);
        assert_eq!(all[7][0], 0.);
        assert_eq!(cosine(&[1., 2.], &[0., 0.]), 0.);
        Ok(())
    }
}

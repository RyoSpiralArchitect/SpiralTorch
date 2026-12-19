use super::{finite, score, validate_inputs, AttentionError, AttentionMask, AttentionSpec};
use crate::compensated::Sum;

/// Gradients have the exact input shapes; absent biases have no gradient buffer.
#[derive(Clone, Debug)]
pub struct AttentionGradients {
    pub query: Vec<f32>,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub z_bias: Option<Vec<f32>>,
    pub pair_bias: Option<Vec<f32>>,
}

/// First-order VJP of the same scaled, biased, structurally masked softmax map
/// as `attention_reference`. Scores retain its checked f32 arithmetic; softmax
/// normalization and gradient accumulation use f64 before checked f32 output.
/// This is an algebraic derivative, not differentiation of floating-point
/// rounding. It uses O(K) row scratch, no retained quadratic probability matrix.
pub fn attention_vjp_reference(
    spec: AttentionSpec,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    z_bias: Option<&[f32]>,
    pair_bias: Option<&[f32]>,
    upstream: &[f32],
) -> Result<AttentionGradients, AttentionError> {
    attention_key_lag_vjp_reference(spec, query, key, value, z_bias, pair_bias, upstream, 0)
}

/// Adjoint of a key-lagged read. Reused keys accumulate at their source row;
/// values and biases accumulate at the attended slot, not the key's origin.
#[allow(clippy::too_many_arguments)]
pub fn attention_key_lag_vjp_reference(
    spec: AttentionSpec,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    z_bias: Option<&[f32]>,
    pair_bias: Option<&[f32]>,
    upstream: &[f32],
    lag: usize,
) -> Result<AttentionGradients, AttentionError> {
    let scores = ScorePullback::new(spec, query, key, value, z_bias, pair_bias, upstream, lag)?;
    qkv_pullback::<false>(scores, |_| Ok(()))
}

/// QKV pullback for a learned pair bias. Return the score gradient in
/// `[B,H,Q,S]` order separately in f64, not in the f32 pair_bias field.
/// Contract each query row before dividing, including without key lag.
pub fn routed_attention_vjp_reference(
    spec: AttentionSpec,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    pair_bias: &[f32],
    upstream: &[f32],
    lag: usize,
) -> Result<(AttentionGradients, Vec<f64>), AttentionError> {
    let scores = ScorePullback::new(
        spec,
        query,
        key,
        value,
        None,
        Some(pair_bias),
        upstream,
        lag,
    )?;
    let mut precise = vec![0.; pair_bias.len()];
    let gradients = scores.visit_with_qkv(|s| {
        precise[s.row * spec.keys() + s.slot] = s.derivative;
        Ok(())
    })?;
    Ok((gradients, precise))
}

fn qkv_pullback<const ROUTED: bool>(
    scores: ScorePullback<'_>,
    mut route: impl FnMut(ScoreDerivative<'_>) -> Result<(), AttentionError>,
) -> Result<AttentionGradients, AttentionError> {
    let ScorePullback {
        spec,
        query,
        key,
        value,
        z_bias,
        pair_bias,
        upstream,
        lag,
    } = scores;
    // Each key/value can receive many query rows. Retain the low part
    // of their sum without allocating an expansion per output element.
    #[derive(Clone, Copy, Default)]
    struct Acc(f64, f64);
    impl Acc {
        fn add(&mut self, term: f64) {
            let sum = self.0 + term;
            self.1 += if self.0.abs() >= term.abs() {
                (self.0 - sum) + term
            } else {
                (term - sum) + self.0
            };
            self.0 = sum;
        }
    }
    let mut dq = vec![0.0_f32; query.len()];
    let mut dk = vec![Acc::default(); key.len()];
    let mut dv = vec![Acc::default(); value.len()];
    let mut dz = z_bias.map(|v| vec![Acc::default(); v.len()]);
    let mut dpair = pair_bias
        .filter(|_| !ROUTED)
        .map(|v| vec![0.0_f32; v.len()]);
    let d = spec.head_dim();
    let mut row_query = Vec::<Sum>::new();
    let mut repeated_key = Sum::default();
    scores.visit::<true>(|s| {
        let ds = s.derivative;
        let source = s.key_row - s.slot.min(lag);
        let scale = f64::from(spec.scale());
        // Every slot contributes to one query. Dividing each contribution
        // separately can leave a large false dQ when identical keys cancel.
        if row_query.is_empty() {
            row_query.resize_with(d, Sum::default);
        }
        for (i, acc) in row_query.iter_mut().enumerate() {
            acc.add_scaled(s.numerator, f64::from(key[source * d + i]));
            if s.last_visible {
                dq[s.row * d + i] = finite((scale * acc.total() / s.denominator) as f32)?;
                acc.clear();
            }
        }
        // With lag, slots 0..=lag all contribute to key zero.
        let dk_score = if lag != 0 && s.slot <= lag {
            repeated_key.add_scaled(s.numerator, 1.);
            if s.slot == lag || s.last_visible {
                let reduced = repeated_key.total() / s.denominator;
                repeated_key.clear();
                reduced
            } else {
                0.
            }
        } else {
            ds
        };
        for i in 0..d {
            dk[source * d + i].add(scale * dk_score * f64::from(query[s.row * d + i]));
            dv[s.key_row * d + i].add(s.probability * f64::from(upstream[s.row * d + i]));
        }
        if let Some(values) = &mut dz {
            values[s.key_row].add(ds);
        }
        if ROUTED {
            route(s)?;
        } else if let Some(values) = &mut dpair {
            values[s.row * spec.keys() + s.slot] = finite(ds as f32)?;
        }
        Ok(())
    })?;
    fn narrow(values: Vec<Acc>) -> Result<Vec<f32>, AttentionError> {
        values
            .into_iter()
            .map(|v| finite((v.0 + v.1) as f32))
            .collect()
    }
    Ok(AttentionGradients {
        query: dq,
        key: narrow(dk)?,
        value: narrow(dv)?,
        z_bias: dz.map(narrow).transpose()?,
        pair_bias: dpair,
    })
}

/// Differentiate only the additive pair scores `[B,H,Q,S]`. Frozen Q/K/V and
/// slot biases incur no gradient buffers, accumulation, or narrowing failures.
/// Masked slots stay zero; lag changes the key source, never the bias slot.
#[allow(clippy::too_many_arguments)]
pub fn attention_key_lag_pair_vjp_reference(
    spec: AttentionSpec,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    z_bias: Option<&[f32]>,
    pair_bias: &[f32],
    upstream: &[f32],
    lag: usize,
) -> Result<Vec<f32>, AttentionError> {
    let scores = ScorePullback::new(
        spec,
        query,
        key,
        value,
        z_bias,
        Some(pair_bias),
        upstream,
        lag,
    )?;
    let mut pair = vec![0.; pair_bias.len()];
    scores.visit::<false>(|s| {
        pair[s.row * spec.keys() + s.slot] = finite(s.derivative as f32)?;
        Ok(())
    })?;
    Ok(pair)
}

pub(crate) struct ScorePullback<'a> {
    spec: AttentionSpec,
    query: &'a [f32],
    key: &'a [f32],
    value: &'a [f32],
    z_bias: Option<&'a [f32]>,
    pair_bias: Option<&'a [f32]>,
    upstream: &'a [f32],
    lag: usize,
}

pub(crate) struct ScoreDerivative<'a> {
    pub row: usize,
    pub slot: usize,
    pub last_visible: bool,
    key_row: usize,
    probability: f64,
    // Share the scalar across consumers, retaining the expansion for contractions.
    pub derivative: f64,
    pub numerator: &'a Sum,
    pub denominator: f64,
}

impl<'a> ScorePullback<'a> {
    /// Share expanded derivatives between QKV and a learned pair bias.
    /// The consumer owns any score storage; no f32 pair buffer is created.
    pub(crate) fn visit_with_qkv(
        self,
        emit: impl FnMut(ScoreDerivative<'_>) -> Result<(), AttentionError>,
    ) -> Result<AttentionGradients, AttentionError> {
        qkv_pullback::<true>(self, emit)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        spec: AttentionSpec,
        query: &'a [f32],
        key: &'a [f32],
        value: &'a [f32],
        z_bias: Option<&'a [f32]>,
        pair_bias: Option<&'a [f32]>,
        upstream: &'a [f32],
        lag: usize,
    ) -> Result<Self, AttentionError> {
        if lag != 0 && spec.mask() == AttentionMask::None {
            return Err(AttentionError::KeyLagMask);
        }
        validate_inputs(spec, query, key, value, z_bias, pair_bias)?;
        if upstream.len() != query.len() {
            return Err(AttentionError::Length);
        }
        if upstream.iter().any(|v| !v.is_finite()) {
            return Err(AttentionError::NonFinite);
        }
        Ok(Self {
            spec,
            query,
            key,
            value,
            z_bias,
            pair_bias,
            upstream,
            lag,
        })
    }

    /// With unnormalized masses e, `Z=sum(e)`, and `t[k]=seed dot V[k]`,
    /// `ds[k] = e[k] * (Z*t[k] - sum(e*t)) / Z^2`. Keep the numerator
    /// expanded through cancellation. A consumer can contract a whole row
    /// before dividing, without storing a quadratic table of expansions.
    pub(crate) fn visit<const CONTRACT_KEYS: bool>(
        self,
        mut emit: impl FnMut(ScoreDerivative<'_>) -> Result<(), AttentionError>,
    ) -> Result<(), AttentionError> {
        let Self {
            spec,
            query,
            key,
            value,
            z_bias,
            pair_bias,
            upstream,
            lag,
        } = self;
        let d = spec.head_dim();
        if query.is_empty() {
            return Ok(());
        }
        let mut masses = vec![0.; spec.keys()];
        let mut dots = if CONTRACT_KEYS {
            Vec::new()
        } else {
            vec![0.; spec.keys()]
        };
        let mut dot = Sum::default();
        let mut z = Sum::default();
        let mut weighted = Sum::default();
        let mut centered = Sum::default();
        let mut numerator = Sum::default();
        for context in 0..spec.contexts() {
            for q in 0..spec.queries() {
                let row = context * spec.queries() + q;
                let visible = match spec.mask() {
                    AttentionMask::None => spec.keys(),
                    AttentionMask::Causal { query_offset } => query_offset + q + 1,
                };
                let mut maximum = f64::NEG_INFINITY;
                let slot_start = context * spec.keys();
                for (k, e) in masses[..visible].iter_mut().enumerate() {
                    *e = f64::from(score(
                        spec,
                        query,
                        key,
                        (z_bias, pair_bias),
                        row,
                        (slot_start + k, k),
                        lag,
                    )?);
                    maximum = maximum.max(*e);
                }
                // A product of two finite f32 inputs is exact in f64. Revisit
                // the terms rather than allocating a Sum for every key.
                let terms = |k: usize| {
                    (0..d).map(move |i| {
                        f64::from(upstream[row * d + i])
                            * f64::from(value[(slot_start + k) * d + i])
                    })
                };
                let mut total = 0.;
                for e in &mut masses[..visible] {
                    *e = super::adjoint_exp(*e - maximum);
                    total += *e;
                }
                // Keep the ordinary f64 VJP for well-separated scalar
                // derivatives. If subtraction risks losing f32 precision,
                // recompute the whole row with expansions. A router contracts
                // across keys, so local separation is never sufficient there.
                if !CONTRACT_KEYS {
                    let mut center = 0.;
                    let mut magnitude = 0f64;
                    for (k, &e) in masses[..visible].iter().enumerate() {
                        let mut value = 0.;
                        let mut absolute = 0.;
                        for term in terms(k) {
                            value += term;
                            absolute += term.abs();
                        }
                        dots[k] = value;
                        magnitude = magnitude.max(absolute);
                        center += (e / total) * value;
                    }
                    // Roundoff screen, not a claim of correctly rounded outputs.
                    let guard = magnitude
                        * (d as f64 + visible as f64 + 4.)
                        * (4. * f64::EPSILON / f64::from(f32::EPSILON));
                    if visible == 1
                        || magnitude == 0.
                        || dots[..visible].iter().all(|x| (x - center).abs() > guard)
                    {
                        for (k, &e) in masses[..visible].iter().enumerate() {
                            let probability = e / total;
                            numerator.clear();
                            numerator.add(probability * (dots[k] - center));
                            emit(ScoreDerivative {
                                row,
                                slot: k,
                                last_visible: k + 1 == visible,
                                key_row: slot_start + k,
                                probability,
                                derivative: numerator.total(),
                                numerator: &numerator,
                                denominator: 1.,
                            })?;
                        }
                        continue;
                    }
                }
                z.clear();
                weighted.clear();
                for (k, &e) in masses[..visible].iter().enumerate() {
                    z.add(e);
                    dot.clear();
                    for term in terms(k) {
                        dot.add(term);
                    }
                    weighted.add_scaled(&dot, e);
                }
                let denominator = z.total().powi(2);
                for (k, &e) in masses[..visible].iter().enumerate() {
                    dot.clear();
                    for term in terms(k) {
                        dot.add(term);
                    }
                    centered.clear();
                    centered.add_product(&z, &dot);
                    centered.add_scaled(&weighted, -1.);
                    numerator.clear();
                    numerator.add_scaled(&centered, e);
                    emit(ScoreDerivative {
                        row,
                        slot: k,
                        last_visible: k + 1 == visible,
                        key_row: slot_start + k,
                        probability: e / total,
                        derivative: numerator.total() / denominator,
                        numerator: &numerator,
                        denominator,
                    })?;
                }
            }
        }
        Ok(())
    }
}

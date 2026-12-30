use super::{finite, score, validate_inputs, AttentionError, AttentionMask, AttentionSpec};
use crate::compensated::Sum;
mod retained;
mod rounding;
mod rows;
use rounding::Ratios;
use rows::{narrow, zeros, Acc};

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
/// In the rare case of an unresolved f32 rounding boundary, exact rational
/// replay groups contributions by reduced denominator (at most 1,024 distinct
/// keys and 262,144 denominator bits per lane). Each denominator and the
/// combined reduced denominator are limited to 65,536 bits. A replay pass
/// across all output lanes allows at most 262,144 denominator buckets and
/// 33,554,432 denominator bits in total. Exceeding any of
/// these limits returns Overflow, never a silently rounded approximation.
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
    let mut precise = zeros::<f64>(pair_bias.len())?;
    let gradients = scores.visit_with_qkv(|s| {
        precise[s.row * spec.keys() + s.slot] = s.derivative;
        Ok(())
    })?;
    Ok((gradients, precise))
}

/// Score bias with a small fixed basis shared across heads. For a supplied
/// bias [B,H,Q,K] and basis [B,Q,K,N], differentiate the coefficients [H,N]
/// alongside QKV. Basis coordinates belong to attended slots, not lagged keys.
/// The caller provides the exact bias from its forward pass. The result
/// contains the Q/K/V gradients and one coefficient gradient per head and
/// basis column, not the per-slot `pair_bias` gradient. All axes must be
/// nonempty, with `1 <= N <= 64` and `H * N <= 2^20`. The same rational
/// replay limit as [`attention_vjp_reference`] applies.
///
/// Unlike materializing a matrix of score adjoints, this reduces each row's
/// expanded numerator before division. Slot zero is always visible. Subtract
/// its features algebraically: a constant logit shift is a null direction.
#[allow(clippy::too_many_arguments)]
pub fn linear_pair_attention_vjp_reference<const N: usize>(
    spec: AttentionSpec,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    pair_bias: &[f32],
    features: &[f32],
    upstream: &[f32],
    lag: usize,
) -> Result<(AttentionGradients, Vec<f32>), AttentionError> {
    let [batch, heads, queries, _] = spec.query_shape();
    if batch == 0 || heads == 0 || queries == 0 || !(1..=64).contains(&N) {
        return Err(AttentionError::Shape);
    }
    let keys = spec.keys();
    let parameters = super::product(&[heads, N])?;
    if parameters > 1 << 20 || features.len() != super::product(&[batch, queries, keys, N])? {
        return Err(AttentionError::Length);
    }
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
    if !features.iter().all(|v| v.is_finite()) {
        return Err(AttentionError::NonFinite);
    }
    let mut total = zeros::<Ratios>(parameters)?;
    let mut budget = rounding::ReplayBudget::default();
    let mut row = vec![Sum::default(); N];
    let mut contract = |s: ScoreDerivative<'_>, totals: &mut [Ratios], replay: bool| {
        let context = s.row / queries;
        let head = context % heads;
        let offset = ((context / heads) * queries + s.row % queries) * keys * N;
        for (j, acc) in row.iter_mut().enumerate() {
            let coefficient = &mut totals[head * N + j];
            if replay && !coefficient.replaying() {
                continue;
            }
            let origin = features[offset + j];
            let x = features[offset + s.slot * N + j];
            if x != origin {
                acc.add_scaled(s.numerator, f64::from(x));
                acc.add_scaled(s.numerator, -f64::from(origin));
            }
            if s.last_visible {
                coefficient.add(&mut budget, acc, s.square, s.raw, |raw| {
                    raw.contract(|k| features[offset + k * N + j])
                })?;
                acc.clear();
            }
        }
        Ok(())
    };
    let direct = scores.visit_with_qkv(|s| contract(s, &mut total, false))?;
    let mut replay = false;
    for sum in &mut total {
        replay |= sum.prepare();
    }
    if replay {
        scores.visit::<true>(|s| contract(s, &mut total, true))?;
    }
    let weights = total
        .into_iter()
        .map(|s| finite(s.finish()?))
        .collect::<Result<_, _>>()?;
    Ok((direct, weights))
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
    let d = spec.head_dim();
    rows::check_workspace(
        spec.keys(),
        d,
        key.len(),
        !query.is_empty(),
        isize::MAX as usize,
    )?;
    let mut dk = zeros::<Acc>(key.len())?;
    let mut dv = zeros::<Acc>(value.len())?;
    let mut dz = z_bias.map(|v| zeros::<Acc>(v.len())).transpose()?;
    let mut dq = zeros::<f32>(query.len())?;
    let mut dpair = pair_bias
        .filter(|_| !ROUTED)
        .map(|v| zeros::<f32>(v.len()))
        .transpose()?;
    let mut row_query = zeros::<Sum>(if query.is_empty() { 0 } else { d })?;
    let mut repeated_key = Sum::default();
    scores.visit::<true>(|s| {
        let ds = s.derivative;
        // A shared key adds the same score to every visible slot. Its
        // derivative vanishes before contraction, even for tiny masses.
        if !s.one_source {
            let source = s.key_row - s.slot.min(lag);
            let scale = f64::from(spec.scale());
            // Every slot contributes to one query. Dividing each contribution
            // separately can leave a large false dQ when identical keys cancel.
            for (i, acc) in row_query.iter_mut().enumerate() {
                acc.add_scaled(s.numerator, f64::from(key[source * d + i]));
                if s.last_visible {
                    let estimate = scale * acc.total() / s.denominator;
                    dq[s.row * d + i] = finite(rounding::single(
                        acc,
                        scale,
                        s.square,
                        estimate,
                        s.raw,
                        |raw| {
                            let start = s.key_row - s.slot;
                            raw.contract(|k| key[(start + k.saturating_sub(lag)) * d + i])
                        },
                    ))?;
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
            if s.slot >= lag {
                let scaled = scale * dk_score;
                for i in 0..d {
                    let x = f64::from(query[s.row * d + i]);
                    let contribution = scaled * x;
                    // A shared key's quotient can be tiny after cancellation
                    // even if all the individual masses were well scaled.
                    // Screen both products before +0 can erase their sign.
                    let underflow = dk_score != 0.
                        && x != 0.
                        && (scaled.abs() < f64::MIN_POSITIVE
                            || contribution.abs() < f64::MIN_POSITIVE);
                    dk[source * d + i].add_score(contribution, s.raw.is_some() || underflow);
                }
            }
        }
        for i in 0..d {
            dv[s.key_row * d + i].add_value(s.mass, s.probability, upstream[s.row * d + i]);
        }
        if let Some(values) = &mut dz {
            values[s.key_row].add_score(ds, s.raw.is_some());
        }
        if ROUTED {
            route(s)?;
        } else if let Some(values) = &mut dpair {
            values[s.row * spec.keys() + s.slot] = finite(s.narrow())?;
        }
        Ok(())
    })?;
    rows::refine(
        scores,
        &mut dk,
        &mut dv,
        dz.as_deref_mut().unwrap_or_default(),
    )?;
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
        pair[s.row * spec.keys() + s.slot] = finite(s.narrow())?;
        Ok(())
    })?;
    Ok(pair)
}

#[derive(Clone, Copy)]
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
    one_source: bool,
    key_row: usize,
    probability: f64,
    mass: f64,
    raw: Option<&'a retained::RawRow<'a>>,
    normalizer: &'a Sum,
    square: &'a Sum,
    // Share the scalar across consumers, retaining the expansion for contractions.
    pub derivative: f64,
    pub numerator: &'a Sum,
    pub denominator: f64,
}

impl ScoreDerivative<'_> {
    fn narrow(&self) -> f32 {
        rounding::single(
            self.numerator,
            1.,
            self.square,
            self.derivative,
            self.raw,
            |raw| raw.slot(self.slot),
        )
    }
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
        let mut masses = zeros::<f64>(spec.keys())?;
        let mut dots = if CONTRACT_KEYS {
            Vec::new()
        } else {
            zeros::<f64>(spec.keys())?
        };
        let mut dot = Sum::default();
        let mut z = Sum::default();
        let mut square = Sum::default();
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
                let mut tiny_mass = false;
                for e in &mut masses[..visible] {
                    *e = super::adjoint_exp(*e - maximum);
                    total += *e;
                    // At most two masses and four f32 operands enter a
                    // product. Above 2^-180 its lowest possible bit is
                    // -2*(180+52)-4*149 = -1060, within binary64.
                    tiny_mass |= *e > 0. && *e < 2f64.powi(-180);
                }
                // Keep the ordinary f64 VJP for well-separated scalar
                // derivatives. If subtraction risks losing f32 precision,
                // recompute the whole row with expansions. A router contracts
                // across keys, so local separation is never sufficient there.
                // A separated dot cannot protect the sign of a product
                // that underflows. Retain tiny masses for pair-only VJPs too.
                if !CONTRACT_KEYS && !tiny_mass {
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
                        || dots[..visible].iter().zip(&masses).all(|(&x, &mass)| {
                            let p = mass / total;
                            (x - center).abs() > guard
                                && !rounding::near_boundary(
                                    p * (x - center),
                                    p * guard * f64::from(f32::EPSILON),
                                )
                        })
                    {
                        z.clear();
                        z.add(total);
                        square.clear();
                        square.add(1.);
                        for (k, &e) in masses[..visible].iter().enumerate() {
                            let probability = e / total;
                            numerator.clear();
                            numerator.add(probability * (dots[k] - center));
                            emit(ScoreDerivative {
                                row,
                                slot: k,
                                last_visible: k + 1 == visible,
                                one_source: visible.saturating_sub(1) <= lag,
                                key_row: slot_start + k,
                                probability,
                                mass: e,
                                raw: None,
                                normalizer: &z,
                                square: &square,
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
                let raw = tiny_mass
                    .then(|| {
                        retained::RawRow::new(
                            &masses[..visible],
                            &upstream[row * d..(row + 1) * d],
                            &value[slot_start * d..(slot_start + visible) * d],
                        )
                    })
                    .transpose()?;
                let normalizer = z.total();
                square.clear();
                square.add_product(&z, &z);
                let denominator = square.total();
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
                        one_source: visible.saturating_sub(1) <= lag,
                        key_row: slot_start + k,
                        probability: e / normalizer,
                        mass: e,
                        raw: raw.as_ref(),
                        normalizer: &z,
                        square: &square,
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

//! Query-local convex routing. Each batch/head/query has its own logits;
//! the selected mixture is shared only over that query's keys.
use super::{HeadwiseMixtureForward, HeadwiseMixtureSpec, MixtureError};
mod key_margin;
use crate::{
    attention::{
        AttentionError, AttentionGradients, AttentionSpec, ScoreDerivative, ScorePullback,
    },
    compensated::Sum,
};
pub use key_margin::KeyMargin;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuerywiseMixtureSpec {
    shape: [usize; 5],
    grouped: HeadwiseMixtureSpec,
}

impl QuerywiseMixtureSpec {
    /// Components `[batch,heads,queries,keys,components]`; logits `[B,H,Q,K]`.
    /// This operation does not impose a causal mask or validate the provenance
    /// of the logits. The attention mask and causal router remain caller-owned.
    pub fn new(shape: [usize; 5]) -> Result<Self, MixtureError> {
        if shape.contains(&0) {
            return Err(MixtureError::Shape);
        }
        let [batch, heads, queries, keys, components] = shape;
        let groups = batch
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(queries))
            .ok_or(MixtureError::Overflow)?;
        let grouped = HeadwiseMixtureSpec::new([1, groups, keys, components])?;
        Ok(Self { shape, grouped })
    }

    pub fn shape(self) -> [usize; 5] {
        self.shape
    }
    /// Attention-local weights or logits in logical order.
    pub fn logits_shape(self) -> [usize; 4] {
        let [b, h, q, _, k] = self.shape;
        [b, h, q, k]
    }
    /// Output of the tokenwise router, with the head and component axes fused.
    pub fn projection_shape(self) -> [usize; 3] {
        let [b, h, q, _, k] = self.shape;
        [b, q, h * k]
    }
    // Map a logical [batch,head,query] group to a contiguous projection row.
    // Nonzero axes and the full product were checked by new().
    fn projection_row(self, group: usize) -> usize {
        let [_, heads, queries, _, _] = self.shape;
        let bh = group / queries;
        let query = group % queries;
        (bh / heads * queries + query) * heads + bh % heads
    }
    /// Equivalent contiguous `[1,B*H*Q,S,K]` contract; no numerical reinterpretation.
    pub fn grouped_spec(self) -> HeadwiseMixtureSpec {
        self.grouped
    }
    pub fn len(self) -> usize {
        self.grouped.len()
    }
    pub fn is_empty(self) -> bool {
        false
    }
    pub fn output_len(self) -> usize {
        self.grouped.output_len()
    }
    pub fn router_len(self) -> usize {
        self.grouped.router_len()
    }
    pub fn validate_lengths(self, input: usize, logits: usize) -> Result<(), MixtureError> {
        self.grouped.validate_lengths(input, logits)
    }
}

#[derive(Clone, Debug)]
pub struct QuerywiseMixtureForward {
    spec: QuerywiseMixtureSpec,
    inner: HeadwiseMixtureForward,
    self_bias: f32,
}

fn unique_peak(weights: &[f32]) -> Option<usize> {
    let peak = weights.iter().copied().fold(0., f32::max);
    let mut winners = weights.iter().enumerate().filter(|(_, x)| **x == peak);
    let (index, _) = winners.next()?;
    winners.next().is_none().then_some(index)
}

/// Inference only. This read has no softmax pullback.
#[derive(Debug)]
pub struct QuerywiseSelection {
    /// Effective weights in `[B,H,Q,K]` order.
    pub weights: Vec<f32>,
    /// Selected scores in `[B,H,Q,S]` order, before masking and attention.
    pub output: Vec<f32>,
}

#[derive(Debug)]
pub struct QuerywiseMixtureVjp {
    pub input: Vec<f32>,
    pub logits: Vec<f32>,
}

#[derive(Debug)]
pub struct QuerywiseProjectionVjp {
    /// Component gradient in `[B,H,Q,S,K]` order.
    pub input: Vec<f32>,
    /// Tokenwise linear output gradient in `[B,Q,H*K]` order.
    pub projection: Vec<f32>,
}

impl QuerywiseMixtureForward {
    pub fn new(
        spec: QuerywiseMixtureSpec,
        input: &[f32],
        logits: &[f32],
    ) -> Result<Self, MixtureError> {
        Ok(Self {
            spec,
            inner: HeadwiseMixtureForward::new(spec.grouped_spec(), input, logits)?,
            self_bias: 0.,
        })
    }
    /// Read `[B,Q,H*K]` without allocating a transposed copy. As with
    /// `new`, weights remain `[B,H,Q,K]` and outputs remain `[B,H,Q,S]`.
    pub fn from_projection(
        spec: QuerywiseMixtureSpec,
        input: &[f32],
        projection: &[f32],
    ) -> Result<Self, MixtureError> {
        Ok(Self {
            spec,
            inner: HeadwiseMixtureForward::from_rows(
                spec.grouped_spec(),
                input,
                projection,
                |g| spec.projection_row(g),
            )?,
            self_bias: 0.,
        })
    }

    /// Add a shared, signed score after routing. Queries are the suffix of
    /// the key sequence, so even cached chunks use slot S-Q+i, not i.
    /// The underlying components stay unshifted for the gain pullback.
    pub fn from_projection_with_self_bias(
        spec: QuerywiseMixtureSpec,
        input: &[f32],
        projection: &[f32],
        bias: f32,
    ) -> Result<Self, MixtureError> {
        let [_, _, q, s, k] = spec.shape();
        if q > s {
            return Err(MixtureError::Shape);
        }
        super::finite(bias)?;
        let mut tape = Self::from_projection(spec, input, projection)?;
        if bias != 0. {
            for (row, out) in tape.inner.output.chunks_exact_mut(s).enumerate() {
                let j = s - q + row % q;
                out[j] = super::finite(out[j] + bias)?;
                // Hard selection must also remain representable.
                let start = (row * s + j) * k;
                for &v in &input[start..start + k] {
                    super::finite(v + bias)?;
                }
            }
            tape.self_bias = bias;
        }
        Ok(tape)
    }

    // Only a consuming, inference-only selection may materialize the
    // shared offset in each expert score. No gradient tape survives.
    fn selection_inner(mut self) -> HeadwiseMixtureForward {
        if self.self_bias != 0. {
            let [_, _, q, s, k] = self.spec.shape();
            for (row, scores) in self.inner.input.chunks_exact_mut(s * k).enumerate() {
                let start = (s - q + row % q) * k;
                for v in &mut scores[start..start + k] {
                    *v += self.self_bias;
                }
            }
        }
        self.inner
    }
    pub fn spec(&self) -> QuerywiseMixtureSpec {
        self.spec
    }
    pub fn output(&self) -> &[f32] {
        self.inner.output()
    }
    pub fn weights(&self) -> &[f32] {
        self.inner.weights()
    }

    /// Select the unique maximum stored f32 weight per query and head.
    /// Keep the original mixture on ties, including ties caused by rounding.
    /// Consume the tape to reuse both buffers and avoid exposing a false VJP.
    pub fn into_top1(self) -> QuerywiseSelection {
        let [_, _, _, keys, k] = self.spec.shape();
        let HeadwiseMixtureForward {
            input,
            mut weights,
            mut output,
            ..
        } = self.selection_inner();
        for ((w, rows), dest) in weights
            .chunks_exact_mut(k)
            .zip(input.chunks_exact(keys * k))
            .zip(output.chunks_exact_mut(keys))
        {
            if let Some(i) = unique_peak(w) {
                w.fill(0.);
                w[i] = 1.;
                for (y, row) in dest.iter_mut().zip(rows.chunks_exact(k)) {
                    *y = row[i];
                }
            }
        }
        QuerywiseSelection { weights, output }
    }

    /// Component pullback `[B,H,Q,S,K]` and local-logit pullback `[B,H,Q,K]`.
    /// Reduction is over keys only, never other queries, heads or batches.
    pub fn backward(&self, seed: &[f32]) -> Result<QuerywiseMixtureVjp, MixtureError> {
        let g = self.inner.backward(seed)?;
        Ok(QuerywiseMixtureVjp {
            input: g.input,
            logits: g.logits,
        })
    }

    /// Return the derivative in projection order, regardless of which
    /// constructor supplied the logits. No intermediate logit transpose.
    pub fn backward_projection(
        &self,
        seed: &[f32],
    ) -> Result<QuerywiseProjectionVjp, MixtureError> {
        let g = self
            .inner
            .backward_rows(seed, |h| self.spec.projection_row(h))?;
        Ok(QuerywiseProjectionVjp {
            input: g.input,
            projection: g.logits,
        })
    }
    /// Frozen-QKV read pullback. Accumulate each component's response over
    /// visible keys *before* narrowing. A shared key-independent bias cannot
    /// drive the router, even when the rounded pair gradients do not sum to zero.
    pub fn backward_attention(
        &self,
        attention: AttentionSpec,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        upstream: &[f32],
        lag: usize,
    ) -> Result<QuerywiseProjectionVjp, AttentionError> {
        let (scores, mut local) =
            self.attention_scores(attention, query, key, value, upstream, lag)?;
        scores.visit::<true>(self.attention_contract(&mut local, None))?;
        Ok(local)
    }

    /// Also differentiate a shared multiplier at one on all components.
    /// Contract before narrowing and without retaining a score-gradient table.
    pub fn backward_attention_and_scale(
        &self,
        attention: AttentionSpec,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        upstream: &[f32],
        lag: usize,
    ) -> Result<(QuerywiseProjectionVjp, f64), AttentionError> {
        self.backward_attention_and_controls(attention, query, key, value, upstream, lag)
            .map(|(local, [scale, _])| (local, scale))
    }

    /// Derivatives of `[component multiplier, additive suffix self bias]`.
    /// No score table or rounded f32 component gradients in either reduction.
    pub fn backward_attention_and_controls(
        &self,
        attention: AttentionSpec,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        upstream: &[f32],
        lag: usize,
    ) -> Result<(QuerywiseProjectionVjp, [f64; 2]), AttentionError> {
        let (scores, mut local) =
            self.attention_scores(attention, query, key, value, upstream, lag)?;
        let mut controls = Default::default();
        scores.visit::<true>(self.attention_contract(&mut local, Some(&mut controls)))?;
        Ok((local, controls.map(|v| v.total())))
    }

    /// Direct Q/K/V and routing derivatives from a single score traversal.
    /// Components and projection logits are independent inputs to this VJP.
    pub fn backward_attention_joint(
        &self,
        attention: AttentionSpec,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        upstream: &[f32],
        lag: usize,
    ) -> Result<(QuerywiseProjectionVjp, AttentionGradients), AttentionError> {
        let (scores, mut local) =
            self.attention_scores(attention, query, key, value, upstream, lag)?;
        let direct = scores.visit_with_qkv(self.attention_contract(&mut local, None))?;
        Ok((local, direct))
    }

    /// As above, retaining the f64 score adjoint in `[B,H,Q,S]` order for
    /// geometry derived from the query. Masked scores remain exactly zero.
    pub fn backward_attention_with_scores(
        &self,
        attention: AttentionSpec,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        upstream: &[f32],
        lag: usize,
    ) -> Result<(QuerywiseProjectionVjp, AttentionGradients, Vec<f64>), AttentionError> {
        self.backward_attention_with_scores_and_scale(attention, query, key, value, upstream, lag)
            .map(|(local, direct, precise, _)| (local, direct, precise))
    }

    /// Same joint read, including the shared multiplier derivative.
    pub fn backward_attention_with_scores_and_scale(
        &self,
        attention: AttentionSpec,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        upstream: &[f32],
        lag: usize,
    ) -> Result<(QuerywiseProjectionVjp, AttentionGradients, Vec<f64>, f64), AttentionError> {
        self.backward_attention_with_scores_and_controls(
            attention, query, key, value, upstream, lag,
        )
        .map(|(local, direct, scores, [scale, _])| (local, direct, scores, scale))
    }

    /// Joint counterpart of `backward_attention_and_controls`.
    pub fn backward_attention_with_scores_and_controls(
        &self,
        attention: AttentionSpec,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        upstream: &[f32],
        lag: usize,
    ) -> Result<
        (
            QuerywiseProjectionVjp,
            AttentionGradients,
            Vec<f64>,
            [f64; 2],
        ),
        AttentionError,
    > {
        let (scores, mut local) =
            self.attention_scores(attention, query, key, value, upstream, lag)?;
        let mut precise = vec![0.; self.spec.output_len()];
        let mut controls = Default::default();
        let direct = {
            let mut contract = self.attention_contract(&mut local, Some(&mut controls));
            scores.visit_with_qkv(|ds| {
                precise[ds.row * attention.keys() + ds.slot] = ds.derivative;
                contract(ds)
            })?
        };
        Ok((local, direct, precise, controls.map(|v| v.total())))
    }

    fn attention_scores<'a>(
        &'a self,
        attention: AttentionSpec,
        query: &'a [f32],
        key: &'a [f32],
        value: &'a [f32],
        upstream: &'a [f32],
        lag: usize,
    ) -> Result<(ScorePullback<'a>, QuerywiseProjectionVjp), AttentionError> {
        let [b, h, q, s, _] = self.spec.shape();
        if attention.pair_bias_shape() != [b, h, q, s] {
            return Err(AttentionError::BiasShape);
        }
        let scores = ScorePullback::new(
            attention,
            query,
            key,
            value,
            None,
            Some(self.output()),
            upstream,
            lag,
        )?;
        Ok((
            scores,
            QuerywiseProjectionVjp {
                input: vec![0.; self.spec.len()],
                projection: vec![0.; self.spec.router_len()],
            },
        ))
    }

    fn attention_contract<'a>(
        &'a self,
        local: &'a mut QuerywiseProjectionVjp,
        mut controls: Option<&'a mut [Sum; 2]>,
    ) -> impl FnMut(ScoreDerivative<'_>) -> Result<(), AttentionError> + 'a {
        let [_, _, q, s, k] = self.spec.shape();
        let QuerywiseProjectionVjp { input, projection } = local;
        let mut responses: [Sum; super::MAX_COMPONENTS] = Default::default();
        let mut total = Sum::default();
        move |ds| {
            let weights = &self.weights()[ds.row * k..(ds.row + 1) * k];
            let first = (ds.row * s + ds.slot) * k;
            let score_grad = ds.derivative;
            if q <= s && ds.slot == s - q + ds.row % q {
                if let Some([_, bias]) = controls.as_deref_mut() {
                    bias.add(score_grad);
                }
            }
            for (i, &w) in weights.iter().enumerate() {
                let dx = (score_grad * f64::from(w)) as f32;
                if !dx.is_finite() {
                    return Err(AttentionError::NonFinite);
                }
                input[first + i] = dx;
                responses[i].add_scaled(ds.numerator, f64::from(self.inner.input[first + i]));
            }
            if ds.last_visible {
                let base = self.spec.projection_row(ds.row) * k;
                // Same pairwise softmax identity as backward_projection,
                // with a shared denominator for the whole attention row.
                for (i, &wi) in weights.iter().enumerate() {
                    total.clear();
                    for (j, &wj) in weights.iter().enumerate() {
                        if i != j {
                            let weight = f64::from(wi) * f64::from(wj);
                            total.add_scaled(&responses[i], weight);
                            total.add_scaled(&responses[j], -weight);
                        }
                    }
                    let grad = (total.total() / ds.denominator) as f32;
                    if !grad.is_finite() {
                        return Err(AttentionError::NonFinite);
                    }
                    projection[base + i] = grad;
                }
                if let Some([scale, _]) = controls.as_deref_mut() {
                    // Opposite channels must cancel before division, not after
                    // independently rounding the component adjoints to f32.
                    total.clear();
                    for (response, &w) in responses.iter().zip(weights) {
                        total.add_scaled(response, f64::from(w));
                    }
                    let row = total.total() / ds.denominator;
                    if !row.is_finite() {
                        return Err(AttentionError::NonFinite);
                    }
                    scale.add(row);
                }
                for response in &mut responses[..k] {
                    response.clear();
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_bias_is_suffix_aligned_and_not_scaled_or_selected() {
        use crate::attention::AttentionMask;
        let shape = QuerywiseMixtureSpec::new([1, 2, 2, 3, 2]).unwrap();
        let make = |bias| {
            QuerywiseMixtureForward::from_projection_with_self_bias(
                shape,
                &[0.; 24],
                &[0.5, -1.].repeat(4),
                bias,
            )
        };
        let mix = make(1.).unwrap();
        let expected = [0., 1., 0., 0., 0., 1.].repeat(2);
        assert_eq!(mix.output(), expected);
        assert_eq!(mix.clone().into_top1().output, expected);
        let spec = AttentionSpec::new(
            &[1, 2, 2, 1],
            &[1, 2, 3, 1],
            &[1, 2, 3, 1],
            1.,
            AttentionMask::Causal { query_offset: 1 },
        )
        .unwrap();
        let q = [0.; 4];
        let k = [0.; 6];
        let v = [0., 1., 2.].repeat(2);
        let (local, controls) = mix
            .backward_attention_and_controls(spec, &q, &k, &v, &[1.; 4], 0)
            .unwrap();
        let (_, _, scores, joint) = mix
            .backward_attention_with_scores_and_controls(spec, &q, &k, &v, &[1.; 4], 0)
            .unwrap();
        assert_eq!(local.projection, [0.; 8]);
        assert_eq!(controls, joint);
        assert_eq!(controls[0], 0.);
        assert!(controls[1] > 0.);
        let sum = scores[1] + scores[5] + scores[7] + scores[11];
        assert!((controls[1] - sum).abs() < 1e-14);
        assert_eq!(
            mix.into_key_margin(spec, &q, &k, 0, KeyMargin::new(1.).unwrap())
                .unwrap()
                .output,
            expected
        );
        assert!(make(f32::INFINITY).is_err());
        assert!(QuerywiseMixtureForward::from_projection_with_self_bias(
            shape,
            &[f32::MAX; 24],
            &[0.; 8],
            f32::MAX,
        )
        .is_err());
    }

    #[test]
    fn top1_selects_each_projected_head_and_keeps_ties_soft() {
        let spec = QuerywiseMixtureSpec::new([2, 2, 3, 4, 3]).unwrap();
        let input: Vec<_> = (0..spec.len()).map(|i| i as f32 * 0.25).collect();
        let mut logits = vec![0.; spec.router_len()];
        for (i, row) in logits.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            match i {
                1 => row.copy_from_slice(&[0., 0., -1.]),
                4 => row.copy_from_slice(&[0., 1e-10, 0.]),
                _ => row[(i + 1) % 3] = 0.25,
            }
        }
        let soft = QuerywiseMixtureForward::from_projection(spec, &input, &logits).unwrap();
        let selected = soft.clone().into_top1();
        for g in 0..12 {
            let i = (g / 6 * 3 + g % 3) * 2 + g / 3 % 2;
            let w = &selected.weights[g * 3..][..3];
            let y = &selected.output[g * 4..][..4];
            if i == 1 || i == 4 {
                assert_eq!(w, &soft.weights()[g * 3..][..3]);
                assert_eq!(y, &soft.output()[g * 4..][..4]);
                assert!(w.iter().all(|&x| x > 0.));
            } else {
                let winner = (i + 1) % 3;
                assert_eq!(w[winner], 1.);
                assert_eq!(w.iter().sum::<f32>(), 1.);
                for (j, v) in y.iter().enumerate() {
                    assert_eq!(*v, input[(g * 4 + j) * 3 + winner]);
                }
            }
        }
    }

    #[test]
    fn joint_read_preserves_both_separate_pullbacks_bit_for_bit() {
        use crate::attention::{routed_attention_vjp_reference, AttentionMask};
        let spec = AttentionSpec::new(
            &[2, 2, 3, 2],
            &[2, 2, 4, 2],
            &[2, 2, 4, 2],
            0.7,
            AttentionMask::Causal { query_offset: 1 },
        )
        .unwrap();
        let data = |n: usize, stride: usize| {
            (0..n)
                .map(|i| ((i * stride % 31) as f32 - 15.) / 11.)
                .collect::<Vec<_>>()
        };
        let (q, k, v, dy) = (data(24, 7), data(32, 13), data(32, 17), data(24, 19));
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for channels in 2..=super::super::MAX_COMPONENTS {
            let shape = QuerywiseMixtureSpec::new([2, 2, 3, 4, channels]).unwrap();
            let mix = QuerywiseMixtureForward::from_projection(
                shape,
                &data(shape.len(), 3),
                &data(shape.router_len(), 11),
            )
            .unwrap();
            for lag in [0, 1, 5] {
                let router = mix.backward_attention(spec, &q, &k, &v, &dy, lag).unwrap();
                let (scaled, ds) = mix
                    .backward_attention_and_scale(spec, &q, &k, &v, &dy, lag)
                    .unwrap();
                let (joint, _, _, ds_joint) = mix
                    .backward_attention_with_scores_and_scale(spec, &q, &k, &v, &dy, lag)
                    .unwrap();
                assert_eq!(ds.to_bits(), ds_joint.to_bits());
                for local in [scaled, joint] {
                    assert_eq!(bits(&local.input), bits(&router.input));
                    assert_eq!(bits(&local.projection), bits(&router.projection));
                }
                let (direct, expected) =
                    routed_attention_vjp_reference(spec, &q, &k, &v, mix.output(), &dy, lag)
                        .unwrap();
                let numerical: f64 = expected
                    .iter()
                    .zip(mix.output())
                    .map(|(&s, &x)| s * f64::from(x))
                    .sum();
                assert!((numerical - ds).abs() < 2e-6);
                let (r, g, scores) = mix
                    .backward_attention_with_scores(spec, &q, &k, &v, &dy, lag)
                    .unwrap();
                assert_eq!(scores.len(), expected.len());
                for (i, (&a, &b)) in scores.iter().zip(&expected).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits());
                    if i % 4 > 1 + (i / 4) % 3 {
                        assert_eq!(a.to_bits(), 0);
                    }
                }
                for (local, qkv) in [
                    (r, g),
                    mix.backward_attention_joint(spec, &q, &k, &v, &dy, lag)
                        .unwrap(),
                ] {
                    assert_eq!(bits(&local.input), bits(&router.input));
                    assert_eq!(bits(&local.projection), bits(&router.projection));
                    assert_eq!(bits(&qkv.query), bits(&direct.query));
                    assert_eq!(bits(&qkv.key), bits(&direct.key));
                    assert_eq!(bits(&qkv.value), bits(&direct.value));
                    assert!(qkv.z_bias.is_none() && qkv.pair_bias.is_none());
                }
            }
        }
    }

    #[test]
    fn shared_scale_cancels_opposite_channels_and_constant_offsets() {
        use crate::attention::AttentionMask;
        let shape = QuerywiseMixtureSpec::new([1, 1, 1, 3, 2]).unwrap();
        let spec = AttentionSpec::new(
            &[1, 1, 1, 1],
            &[1, 1, 3, 1],
            &[1, 1, 3, 1],
            1.,
            AttentionMask::None,
        )
        .unwrap();
        for (x, p) in [
            ([1., -1., 3., -3., -7., 7.], [0., 0.]),
            ([2., -4., 2., -4., 2., -4.], [-1., 2.]),
        ] {
            let mix = QuerywiseMixtureForward::from_projection(shape, &x, &p).unwrap();
            let (_, scale) = mix
                .backward_attention_and_scale(
                    spec,
                    &[1.],
                    &[-1., 0.3, 1.2],
                    &[0.2, 1., -0.75],
                    &[2.],
                    0,
                )
                .unwrap();
            assert_eq!(scale, 0.);
        }
    }

    #[test]
    fn projected_pullback_preserves_equal_sized_head_and_query_axes() {
        let spec = QuerywiseMixtureSpec::new([1, 2, 2, 1, 2]).unwrap();
        let x = [0., 2., 0., 4., 0., 8., 0., 16.];
        let f = QuerywiseMixtureForward::from_projection(spec, &x, &[0.; 8]).unwrap();
        assert_eq!(f.output(), [1., 2., 4., 8.]);
        let g = f.backward_projection(&[1.; 4]).unwrap();
        assert_eq!(g.input, [0.5; 8]);
        assert_eq!(g.projection, [-0.5, 0.5, -2., 2., -1., 1., -4., 4.]);
        assert_eq!(
            f.backward(&[1.; 4]).unwrap().logits,
            [-0.5, 0.5, -1., 1., -2., 2., -4., 4.]
        );
        let m = f32::MAX;
        let selected =
            QuerywiseMixtureForward::from_projection(spec, &x, &[0., 0., m, -m, -m, m, 0., 0.])
                .unwrap();
        assert_eq!(selected.output(), [1., 4., 0., 8.]);
        assert_eq!(selected.weights(), [0.5, 0.5, 0., 1., 1., 0., 0.5, 0.5]);
    }

    #[test]
    fn projection_matches_explicit_transpose_in_both_directions() {
        for shape in [
            [1, 2, 4, 4, 3],
            [2, 3, 5, 2, 8],
            [2, 1, 3, 1, 2],
            [1, 4, 1, 3, 5],
        ] {
            let [b, h, q, _, k] = shape;
            let s = QuerywiseMixtureSpec::new(shape).unwrap();
            assert_eq!(s.logits_shape(), [b, h, q, k]);
            assert_eq!(s.projection_shape(), [b, q, h * k]);
            let values = |n| {
                (0..n)
                    .map(|i| ((i * 13 % 41) as f32 - 20.) / 16.)
                    .collect::<Vec<_>>()
            };
            let x = values(s.len());
            let logical = values(s.router_len());
            let seed = values(s.output_len());
            let project = |data: &[f32]| {
                let mut out = Vec::with_capacity(data.len());
                for batch in data.chunks_exact(h * q * k) {
                    for t in 0..q {
                        for head in batch.chunks_exact(q * k) {
                            out.extend_from_slice(&head[t * k..(t + 1) * k]);
                        }
                    }
                }
                out
            };
            let old = QuerywiseMixtureForward::new(s, &x, &logical).unwrap();
            let new = QuerywiseMixtureForward::from_projection(s, &x, &project(&logical)).unwrap();
            assert_eq!(new.spec(), s);
            assert_eq!(new.weights(), old.weights());
            assert_eq!(new.output(), old.output());
            let expected = old.backward(&seed).unwrap();
            for tape in [&old, &new] {
                let g = tape.backward_projection(&seed).unwrap();
                assert_eq!(g.input, expected.input);
                assert_eq!(g.projection, project(&expected.logits));
                assert_eq!(tape.backward(&seed).unwrap().logits, expected.logits);
            }
        }
    }

    #[test]
    fn projection_rejects_bad_buffers_and_nonfinite_cotangents() {
        let s = QuerywiseMixtureSpec::new([1, 2, 3, 1, 2]).unwrap();
        let forward = |p: &[f32]| QuerywiseMixtureForward::from_projection(s, &[1.; 12], p);
        assert_eq!(forward(&[0.; 11]).unwrap_err(), MixtureError::Length);
        let mut invalid = [0.; 12];
        invalid[11] = f32::NAN;
        assert_eq!(forward(&invalid).unwrap_err(), MixtureError::NonFinite);
        let f = forward(&[0.; 12]).unwrap();
        assert_eq!(
            f.backward_projection(&[0.; 5]).unwrap_err(),
            MixtureError::Length
        );
        assert_eq!(
            f.backward_projection(&[f32::INFINITY; 6]).unwrap_err(),
            MixtureError::NonFinite
        );
    }

    #[test]
    fn portable_shapes_and_exact_router_coverage() {
        let s = QuerywiseMixtureSpec::new([2, 3, 4, 5, 3]).unwrap();
        assert_eq!(s.shape(), [2, 3, 4, 5, 3]);
        assert_eq!((s.len(), s.output_len(), s.router_len()), (360, 120, 72));
        assert_eq!(s.grouped_spec().shape(), [1, 24, 5, 3]);
        assert!(!s.is_empty());
        assert!(s.validate_lengths(360, 72).is_ok());
        assert!(s.validate_lengths(360, 9).is_err());
        for dim in 0..5 {
            let mut shape = [2, 3, 4, 5, 3];
            shape[dim] = 0;
            assert_eq!(QuerywiseMixtureSpec::new(shape), Err(MixtureError::Shape));
        }
        for k in [1, 9] {
            assert_eq!(
                QuerywiseMixtureSpec::new([1, 1, 1, 1, k]),
                Err(MixtureError::Shape)
            );
        }
        assert_eq!(
            QuerywiseMixtureSpec::new([usize::MAX, 2, 2, 1, 2]),
            Err(MixtureError::Overflow)
        );
        assert_eq!(
            QuerywiseMixtureSpec::new([1, 1, 1, u32::MAX as usize, 2]),
            Err(MixtureError::Overflow)
        );
    }

    #[test]
    fn isolated_query_has_no_other_batch_head_or_query_pullback() {
        let s = QuerywiseMixtureSpec::new([2, 3, 4, 5, 3]).unwrap();
        let x: Vec<_> = (0..s.len()).map(|i| (i % 17) as f32 * 0.2).collect();
        let logits: Vec<_> = (0..s.router_len())
            .map(|i| (i as f32 * 0.7).sin())
            .collect();
        let f = QuerywiseMixtureForward::new(s, &x, &logits).unwrap();
        let (batch, head, query) = (1, 2, 1);
        let selected = (batch * 3 + head) * 4 + query;
        let mut seed = vec![0.; s.output_len()];
        seed[selected * 5..(selected + 1) * 5].copy_from_slice(&[0.1, -0.2, 0.4, 0.3, -0.1]);
        let g = f.backward(&seed).unwrap();
        for (group, grad) in g.logits.as_chunks::<3>().0.iter().enumerate() {
            if group != selected {
                assert_eq!(grad, &[0.; 3]);
            } else {
                assert!(grad.iter().any(|v| v.abs() > 1e-5));
                assert!(grad.iter().sum::<f32>().abs() < 1e-6);
            }
        }
        for (group, grad) in g.input.as_chunks::<{ 5 * 3 }>().0.iter().enumerate() {
            if group != selected {
                assert!(grad.iter().all(|&v| v == 0.));
            }
        }
        // Check the mapping against an explicit per-query dot product.
        for group in 0..24 {
            let l = &logits[group * 3..(group + 1) * 3];
            let denom: f32 = l.iter().map(|x| x.exp()).sum();
            for key in 0..5 {
                let row = (group * 5 + key) * 3;
                let expected: f32 = (0..3).map(|k| x[row + k] * l[k].exp() / denom).sum();
                assert!((f.output()[group * 5 + key] - expected).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn query_logit_vjp_matches_finite_differences() {
        let s = QuerywiseMixtureSpec::new([2, 2, 3, 4, 3]).unwrap();
        let x: Vec<_> = (0..s.len()).map(|i| (i as f32 * 0.4).cos()).collect();
        let logits: Vec<_> = (0..s.router_len())
            .map(|i| (i as f32 * 0.2).sin())
            .collect();
        let seed: Vec<_> = (0..s.output_len())
            .map(|i| (i as f32 * 0.3).cos())
            .collect();
        let g = QuerywiseMixtureForward::new(s, &x, &logits)
            .unwrap()
            .backward(&seed)
            .unwrap();
        let loss = |l: &[f32]| -> f64 {
            QuerywiseMixtureForward::new(s, &x, l)
                .unwrap()
                .output()
                .iter()
                .zip(&seed)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum()
        };
        for (i, &actual) in g.logits.iter().enumerate() {
            let mut plus = logits.clone();
            let mut minus = logits.clone();
            plus[i] += 0.002;
            minus[i] -= 0.002;
            let numeric = (loss(&plus) - loss(&minus)) / 0.004;
            assert!((numeric - f64::from(actual)).abs() < 1e-4);
        }
    }
}

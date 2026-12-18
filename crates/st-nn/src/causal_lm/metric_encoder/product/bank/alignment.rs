// SPDX-License-Identifier: AGPL-3.0-or-later
//! Low-rank calibration of a search chart with fixed bank landmarks.
use super::*;
use nalgebra::DMatrix;
use std::collections::BTreeSet;

#[derive(Clone, Debug)]
pub struct ProductMetricAlignment {
    /// Original chart when the candidate did not improve the search metric.
    pub chart: MetricEncoder,
    pub applied: bool,
    pub protected_rank: usize,
    pub paired_tokens: usize,
    pub before_squared: f64,
    pub proposal_squared: f64,
    /// Maximum absolute coordinate change on any stored token of any key.
    pub anchor_drift: f64,
}

impl ProductMetricBank {
    pub const MAX_ALIGNMENT_TOKENS: usize = 128;

    /// Admit both flat arrays before copying either from a client.
    pub fn check_alignment(
        &self,
        chart: &MetricEncoder,
        tokens: usize,
        ridge: f64,
    ) -> CausalLmResult<()> {
        self.check_pair_budget(chart, tokens, ridge, 1)
    }

    /// Two unregistered views need space for both feature matrices.
    pub fn check_view_alignment(
        &self,
        chart: &MetricEncoder,
        tokens: usize,
        ridge: f64,
    ) -> CausalLmResult<()> {
        self.check_pair_budget(chart, tokens, ridge, 2)
    }

    fn check_pair_budget(
        &self,
        chart: &MetricEncoder,
        tokens: usize,
        ridge: f64,
        views: usize,
    ) -> CausalLmResult<()> {
        self.check_search_chart(chart)?;
        if self.suffix_len == 0
            || self.routes.is_empty()
            || !(1..=Self::MAX_ALIGNMENT_TOKENS).contains(&tokens)
            || !tokens.is_multiple_of(self.suffix_len)
        {
            return Err("alignment requires registered keys and complete nonempty suffixes".into());
        }
        if !(ridge > 0. && (ridge * tokens as f64).is_finite()) {
            return Err("alignment needs finite positive ridge regularization".into());
        }
        let w = chart.model.config.width;
        let k = self.contexts() * self.suffix_len;
        let rows = k + views * tokens;
        let limits = chart.model.limits;
        let scratch = MAX_VALUES.min(limits.max_activation_elements);
        chart.coordinate_input_count([rows / self.suffix_len, self.suffix_len])?;
        product(&[rows, w], scratch, "alignment features")?;
        product(
            &[2, tokens, chart.config.dimension],
            scratch,
            "alignment coordinates",
        )?;
        product(&[tokens, tokens], scratch, "alignment Gram matrix")?;
        product(
            &[rows, k.min(w), w],
            16 * MAX_VALUES,
            "alignment projection",
        )?;
        product(
            &[tokens, tokens, w.max(tokens).max(chart.config.dimension)],
            16 * MAX_VALUES,
            "alignment solve",
        )?;
        product(
            &[2, tokens, chart.pair_work(false)?],
            16 * MAX_VALUES,
            "alignment distances",
        )?;
        Ok(())
    }

    /// Fit each alias to a registered key, position by position. The intercept
    /// and all directions spanned by stored features are protected. No LM
    /// forward, policy step or bank insertion. Ridge is for a mean objective.
    pub fn align_chart(
        &self,
        chart: &MetricEncoder,
        aliases: &[usize],
        anchors: &[usize],
        ridge: f64,
    ) -> CausalLmResult<ProductMetricAlignment> {
        let n = aliases.len();
        self.check_alignment(chart, n, ridge)?;
        if anchors.len() != n {
            return Err("alias and anchor lengths must match".into());
        }
        let t = self.suffix_len;
        let keys: BTreeMap<_, _> = self
            .routes
            .keys()
            .enumerate()
            .map(|(i, k)| (k.as_slice(), i * t))
            .collect();
        let mut used = BTreeSet::new();
        let mut targets = Vec::with_capacity(n);
        for (alias, anchor) in aliases.chunks_exact(t).zip(anchors.chunks_exact(t)) {
            if keys.contains_key(alias) || !used.insert(alias) {
                return Err("expected distinct unregistered alias suffixes".into());
            }
            let start = *keys
                .get(anchor)
                .ok_or("alignment anchor is not registered")?;
            targets.extend(start..start + t);
        }
        self.fit_pairs(chart, aliases, &targets, ridge)
    }

    /// Make two views of the same cues agree without naming a target key.
    /// Both arrays contain complete suffixes, paired in order. All suffixes
    /// across the two arrays must be distinct and absent from the bank.
    /// The bank and the decoder are unchanged.
    pub fn align_views(
        &self,
        chart: &MetricEncoder,
        first: &[usize],
        second: &[usize],
        ridge: f64,
    ) -> CausalLmResult<ProductMetricAlignment> {
        let n = first.len();
        self.check_view_alignment(chart, n, ridge)?;
        if second.len() != n {
            return Err("view lengths must match".into());
        }
        let mut used = BTreeSet::new();
        let t = self.suffix_len;
        for key in first.chunks_exact(t).chain(second.chunks_exact(t)) {
            if self.routes.contains_key(key) || !used.insert(key) {
                return Err("expected distinct unregistered view suffixes".into());
            }
        }
        let start = self.contexts() * t + n;
        let targets: Vec<_> = (start..start + n).collect();
        self.fit_pairs(chart, &[first, second].concat(), &targets, ridge)
    }

    fn fit_pairs(
        &self,
        chart: &MetricEncoder,
        inputs: &[usize],
        targets: &[usize],
        ridge: f64,
    ) -> CausalLmResult<ProductMetricAlignment> {
        let t = self.suffix_len;
        let k = self.contexts() * t;
        let n = targets.len();
        let ids: Vec<_> = self
            .routes
            .keys()
            .flatten()
            .chain(inputs)
            .copied()
            .collect();
        let features = chart.features(&ids, [ids.len() / t, t])?;
        let w = chart.model.config.width;
        let d = chart.config.dimension;
        let spec = chart.config.spec(w)?;
        let before = spec.encode(features.data(), chart.parameters())?;
        let (slopes, rank) = fit(chart, features.data(), targets, k, ridge)?;
        let candidate = MetricEncoder {
            parameters: Arc::new(slopes),
            ..chart.clone()
        };
        let after = spec.encode(features.data(), candidate.parameters())?;
        let drift = anchor_drift(&before[..k * d], &after[..k * d])?;

        // Check the rounded proposal in the actual retrieval geometry, not
        // just the affine least-squares surrogate used for the solve.
        let measure = |coords: &[f32]| -> CausalLmResult<f64> {
            let mut pairs = Vec::with_capacity(2 * n * d);
            for (i, &j) in targets.iter().enumerate() {
                pairs.extend_from_slice(&coords[j * d..(j + 1) * d]);
                pairs.extend_from_slice(&coords[(k + i) * d..(k + i + 1) * d]);
            }
            let mut scores = vec![0.; 2 * n];
            chart.distance_rows([n, 2, d], 1, &pairs, &[0.], &mut scores)?;
            Ok(scores
                .iter()
                .step_by(2)
                .map(|&v| -f64::from(v))
                .sum::<f64>()
                / (n as f64 * std::f64::consts::LN_2))
        };
        let before_squared = measure(&before)?;
        let proposal_squared = measure(&after)?;
        let applied = proposal_squared < before_squared;
        Ok(ProductMetricAlignment {
            chart: if applied { candidate } else { chart.clone() },
            applied,
            protected_rank: rank,
            paired_tokens: n,
            before_squared,
            proposal_squared,
            anchor_drift: drift,
        })
    }
}

// Twice-reorthogonalized modified Gram-Schmidt. Zero numerical residuals
// explicitly: ridge must not amplify a spurious free direction.
pub(super) fn complement(mut z: Vec<f64>, basis: &[Vec<f64>]) -> (Vec<f64>, f64) {
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let scale = norm(&z);
    for _ in 0..2 {
        for u in basis {
            let dot = z.iter().zip(u).map(|(a, b)| a * b).sum::<f64>();
            for (x, y) in z.iter_mut().zip(u) {
                *x -= dot * y;
            }
        }
    }
    let size = norm(&z);
    if size <= 32. * f64::EPSILON * z.len() as f64 * scale {
        z.fill(0.);
        return (z, 0.);
    }
    (z, size)
}

pub(super) fn anchor_drift(before: &[f32], after: &[f32]) -> CausalLmResult<f64> {
    let mut drift = 0f64;
    for (&a, &b) in before.iter().zip(after) {
        let change = (f64::from(a) - f64::from(b)).abs();
        if !change.is_finite() || change > bend::resolution(a) {
            return Err("alignment moved a protected coordinate".into());
        }
        drift = drift.max(change);
    }
    Ok(drift)
}

pub(super) fn feature_basis(features: &[f32], w: usize) -> Vec<Vec<f64>> {
    let mut basis = Vec::new();
    for row in features.chunks_exact(w) {
        let (mut z, size) = complement(row.iter().copied().map(f64::from).collect(), &basis);
        if size > 0. {
            for x in &mut z {
                *x /= size;
            }
            basis.push(z);
            if basis.len() == w {
                break;
            }
        }
    }
    basis
}

fn fit(
    chart: &MetricEncoder,
    features: &[f32],
    targets: &[usize],
    keys: usize,
    ridge: f64,
) -> CausalLmResult<(Vec<f32>, usize)> {
    let n = targets.len();
    let w = chart.model.config.width;
    let d = chart.config.dimension;
    let row = |i: usize| &features[i * w..(i + 1) * w];
    let basis = feature_basis(&features[..keys * w], w);
    if basis.len() == w {
        return Ok((chart.parameters().to_vec(), w));
    }
    // Both endpoints move for paired views. Project the difference, not
    // either endpoint alone. A registered target is already protected,
    // so omit it from the projection to retain the anchored solve exactly.
    let mut z = DMatrix::zeros(n, w);
    for (i, &target) in targets.iter().enumerate() {
        let mut direction: Vec<_> = row(keys + i).iter().copied().map(f64::from).collect();
        if target >= keys {
            for (x, &y) in direction.iter_mut().zip(row(target)) {
                *x -= f64::from(y);
            }
        }
        let (v, _) = complement(direction, &basis);
        for (j, value) in v.into_iter().enumerate() {
            z[(i, j)] = value;
        }
    }
    if z.iter().all(|&x| x == 0.) {
        return Ok((chart.parameters().to_vec(), basis.len()));
    }
    let mut gram = &z * z.transpose();
    let penalty = n as f64 * ridge;
    for i in 0..n {
        let diag = gram[(i, i)];
        if diag + penalty == diag {
            return Err("alignment ridge is below Gram matrix precision".into());
        }
        gram[(i, i)] += penalty;
    }
    let rhs = DMatrix::from_fn(n, d, |i, j| {
        let offset = j * (w + 1) + 1;
        chart.parameters()[offset..offset + w]
            .iter()
            .zip(row(targets[i]).iter().zip(row(keys + i)))
            .map(|(&v, (&a, &b))| f64::from(v) * (f64::from(a) - f64::from(b)))
            .sum::<f64>()
    });
    let dual = gram
        .cholesky()
        .ok_or("singular alignment system")?
        .solve(&rhs);
    let delta = dual.transpose() * z;
    let mut params = chart.parameters().to_vec();
    for (i, block) in params.chunks_exact_mut(w + 1).enumerate() {
        for (j, value) in block[1..].iter_mut().enumerate() {
            *value = (f64::from(*value) + delta[(i, j)]) as f32;
            if !value.is_finite() {
                return Err("nonfinite alignment proposal".into());
            }
        }
    }
    Ok((params, basis.len()))
}

// SPDX-License-Identifier: AGPL-3.0-or-later
//! Fit a one-cut selector per head from a separate calibration batch.
use super::*;
mod stability;
pub use stability::QueryGeometryStability;

/// Whole-expert losses are a proxy, not a causal attribution to individual heads.
/// Only the resulting selector and the three frozen policies enter the checkpoint.
#[derive(Debug)]
pub struct QueryGeometryCalibration {
    blend: QueryGeometryBlend,
    features: Vec<f32>,
    risks: Vec<f64>,
    choices: Vec<usize>,
    best: usize,
}

impl QueryGeometryCalibration {
    /// Final prompt selector features, `[rows, heads]`, before seeing the target.
    pub fn features(&self) -> &[f32] {
        &self.features
    }
    /// Per-pair costs, `[rows/2, 3]`, in the original expert order.
    pub fn risks(&self) -> &[f64] {
        &self.risks
    }
    /// Low and high feature expert IDs per head. Equal IDs mean no switch.
    pub fn choices(&self) -> &[usize] {
        &self.choices
    }
    pub fn best_expert(&self) -> usize {
        self.best
    }

    /// Reverse the two assignments without changing the boundary or sharpness.
    pub fn selector(&self, swapped: bool) -> QueryGeometryBlend {
        selector(&self.blend, &self.choices, swapped)
    }
}

fn selector(blend: &QueryGeometryBlend, choices: &[usize], swapped: bool) -> QueryGeometryBlend {
    let mut blend = blend.clone();
    if swapped {
        for (p, ids) in Arc::make_mut(&mut blend.parameters)
            .chunks_exact_mut(6)
            .zip(choices.chunks_exact(2))
        {
            for j in 0..2 {
                p.swap(2 * ids[0] + j, 2 * ids[1] + j);
            }
        }
    }
    blend
}

fn pair_means(features: &[f32], heads: usize, h: usize) -> Vec<f64> {
    // Both questions about the same assignment stay on the same side.
    features
        .chunks_exact(2 * heads)
        .map(|pair| 0.5 * (f64::from(pair[h]) + f64::from(pair[heads + h])))
        .collect()
}

// Capture the read feature in the first expert pass, without an extra prefix pass.
struct ReadFeatures<'a> {
    pass: QueryPass,
    // None captures every bounded coordinate for a supervised direction fit.
    selector: Option<&'a Selector>,
    out: Option<&'a mut Vec<f32>>,
}

impl decoder::QueryRoute for ReadFeatures<'_> {
    fn scores(&mut self, input: decoder::QueryInput<'_>) -> CausalLmResult<&[f32]> {
        let query = input.query;
        let c = &self.pass.gate.model.config;
        let [_, _, steps, _, _] = self.pass.spec.shape();
        let heads = c.heads;
        let d = c.width / heads;
        let scores = self.pass.route(query)?;
        if let Some(out) = self.out.take() {
            if let Some(selector @ Selector::Aligned(..)) = self.selector {
                selector.visit_alignment(input, true, |_, row| out.extend_from_slice(row))?;
            } else if let Some(selector) = self.selector.filter(|s| s.uses_key_tilt()) {
                let (tilt, radii) = key_tilt::read(input, &[], true)?;
                for (v, group) in tilt.into_iter().zip(radii.chunks_exact(steps)) {
                    let inputs = selector.inputs(group[steps - 1], v);
                    out.extend_from_slice(&inputs[..selector.stride() - 1]);
                }
            } else {
                for (i, group) in query.chunks_exact(steps * d).enumerate() {
                    let q = &group[group.len() - d..];
                    if let Some(selector) = self.selector {
                        out.push(selector.query_input(q, i % heads));
                    } else {
                        let norm =
                            (1. + q.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>()).sqrt();
                        out.extend(q.iter().map(|&v| (f64::from(v) / norm) as f32));
                    }
                }
            }
        }
        Ok(scores)
    }
}

impl QueryGeometryBlend {
    pub fn calibration_input_count(
        &self,
        [rows, width]: [usize; 2],
        pair_mix: f64,
    ) -> CausalLmResult<usize> {
        if self.selector.stride() != 2 {
            return Err("calibrate a scalar blend before adding residuals".into());
        }
        if rows < 8
            || rows > 4096
            || !rows.is_multiple_of(2)
            || width < 2
            || !(0.0..=1.0).contains(&pair_mix)
        {
            return Err(
                "calibration needs 4..=2048 complete pairs, a prefix and pair_mix in [0,1]".into(),
            );
        }
        self.expert_window_count([rows, width])
    }

    pub(super) fn expert_window_count(&self, [rows, width]: [usize; 2]) -> CausalLmResult<usize> {
        self.input_count([rows, width - 1], true)?;
        product(&[rows, width], MAX_VALUES, "expert query windows")
    }

    /// Refit the selector (not the experts) from adjacent, opposed answers.
    /// Hold out both the calibration data and expert training data from evaluation.
    pub fn calibrate_pairs(
        &self,
        windows: &[usize],
        shape: [usize; 2],
        pair_mix: f64,
    ) -> CausalLmResult<QueryGeometryCalibration> {
        self.calibration_input_count(shape, pair_mix)?;
        let (features, risks) = self.expert_observations(windows, shape, pair_mix)?;
        let heads = self.experts[0].model.config.heads;
        let all: Vec<_> = (0..shape[0] / 2).collect();
        let (best, best_cost) = winner(&risks, &all);
        let mut choices = Vec::with_capacity(2 * heads);
        let mut parameters = Vec::with_capacity(6 * heads);
        for h in 0..heads {
            let x = pair_means(&features, heads, h);
            let (ids, p) = split(&x, &risks, best, best_cost);
            choices.extend(ids);
            parameters.extend(p);
        }
        let mut blend = self.clone();
        blend.parameters = Arc::new(parameters);
        Ok(QueryGeometryCalibration {
            blend,
            features,
            risks,
            choices,
            best,
        })
    }

    pub(super) fn expert_observations(
        &self,
        windows: &[usize],
        shape: [usize; 2],
        pair_mix: f64,
    ) -> CausalLmResult<(Vec<f32>, Vec<f64>)> {
        self.collect_observations(windows, shape, pair_mix, Some(&self.selector))
    }

    // Callers validate shape and budget before entering this pass.
    pub(super) fn collect_observations(
        &self,
        windows: &[usize],
        [rows, width]: [usize; 2],
        pair_mix: f64,
        selector: Option<&Selector>,
    ) -> CausalLmResult<(Vec<f32>, Vec<f64>)> {
        let n = rows * width;
        let model = &self.experts[0].model;
        let c = &model.config;
        if windows.len() != n || windows.iter().any(|&v| v >= c.vocabulary) {
            return Err("invalid query calibration tokens".into());
        }
        let mut ids = Vec::with_capacity(n - rows);
        let mut answers = Vec::with_capacity(rows / 2);
        let objective = CausalLmPairedGapObjective::WeakestLane;
        for pair in windows.chunks_exact(2 * width) {
            let tokens = [pair[width - 1], pair[2 * width - 1]];
            paired_token_gap::validate(c.vocabulary, tokens, objective)?;
            answers.push(tokens);
            ids.extend_from_slice(&pair[..width - 1]);
            ids.extend_from_slice(&pair[width..2 * width - 1]);
        }
        let fields = selector.map_or(c.width, |s| c.heads * (s.stride() - 1));
        let count = product(&[rows, fields], MAX_VALUES, "expert query observations")?;
        let mut features = Vec::with_capacity(count);
        let mut risks = vec![0.; 3 * answers.len()];
        let prefix = [rows, width - 1];
        for (i, gate) in self.experts.iter().enumerate() {
            let mut probe = ReadFeatures {
                pass: QueryPass::new(gate, prefix, None, false)?,
                selector,
                out: (i == 0).then_some(&mut features),
            };
            probe.pass.retain_sources = false;
            let hidden = model.routed_hidden(
                prefix,
                gate.config.layer,
                &ids,
                decoder::PairBias::Query(&mut probe),
                None,
            )?;
            probe.pass.tape()?;
            drop(probe);
            let logits = model.logits_from_hidden(hidden, prefix, true)?;
            let pairs = logits.data().chunks_exact(2 * c.vocabulary);
            if pairs.len() != answers.len() || !pairs.remainder().is_empty() {
                return Err("unexpected query calibration logit shape".into());
            }
            for ((pair, &tokens), cost) in pairs.zip(&answers).zip(risks.chunks_exact_mut(3)) {
                let (a, b) = pair.split_at(c.vocabulary);
                let ce = 0.5
                    * (TargetClassScore::from_logits(a, tokens[0])?.nll
                        + TargetClassScore::from_logits(b, tokens[1])?.nll);
                let scores = [a, b].map(|row| tokens.map(|t| row[t]));
                let weakest = paired_token_gap::selected_score(scores, tokens, objective)?.loss;
                cost[i] = (1. - pair_mix) * ce + pair_mix * weakest;
            }
        }
        if features.len() != count
            || !features.iter().all(|x| x.is_finite())
            || !risks.iter().all(|x| x.is_finite())
        {
            return Err("incomplete or nonfinite calibration read".into());
        }
        Ok((features, risks))
    }
}

fn winner(risks: &[f64], rows: &[usize]) -> (usize, f64) {
    let mut totals = [sum::Sum::default(); 3];
    for &i in rows {
        for (j, total) in totals.iter_mut().enumerate() {
            total.add(risks[3 * i + j]);
        }
    }
    totals
        .into_iter()
        .map(|v| v.value())
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
}

fn constant(best: usize) -> [f32; 6] {
    let mut p = [-6., 0., -6., 0., -6., 0.];
    p[2 * best] = 6.;
    p
}

fn sorted(x: &[f64]) -> Vec<usize> {
    let mut order: Vec<_> = (0..x.len()).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    order
}

fn split(x: &[f64], risks: &[f64], best: usize, best_cost: f64) -> ([usize; 2], [f32; 6]) {
    split_ordered(x, risks, best, best_cost, &sorted(x))
}

fn split_ordered(
    x: &[f64],
    risks: &[f64],
    best: usize,
    best_cost: f64,
    order: &[usize],
) -> ([usize; 2], [f32; 6]) {
    let fallback = ([best; 2], constant(best));
    // Choose the closest admissible gap to the median without using labels.
    let n = order.len();
    let floor = n.div_ceil(4).max(2);
    let Some(cut) = (floor..=n - floor)
        .filter(|&i| x[order[i - 1]] < x[order[i]])
        .min_by_key(|&i| (2 * i).abs_diff(n))
    else {
        return fallback;
    };
    let (low, high) = order.split_at(cut);
    let (a, ca) = winner(risks, low);
    let (b, cb) = winner(risks, high);
    if a == b || best_cost - (ca + cb) <= 32. * f64::EPSILON * best_cost {
        return fallback;
    }
    let mean = |g: &[usize]| g.iter().map(|&i| x[i]).sum::<f64>() / g.len() as f64;
    let span = mean(high) - mean(low);
    if span < 1. / 4096. {
        return fallback;
    }
    let pivot = 0.5 * (x[order[cut - 1]] + x[order[cut]]);
    let slope = 9f64.ln() / span;
    let mut p = [-6., 0., -6., 0., -6., 0.];
    for (i, w) in [(a, -slope), (b, slope)] {
        p[2 * i] = (-w * pivot) as f32;
        p[2 * i + 1] = w as f32;
    }
    ([a, b], p)
}

#[test]
fn split_preserves_ties_and_rejects_spurious_or_unresolved_cuts() {
    let losses = [0., 1., 3., 0., 1., 3., 1., 0., 3., 1., 0., 3.];
    let (ids, p) = split(&[-0.4, -0.4, 0.6, 0.6], &losses, 0, 2.);
    assert_eq!(ids, [0, 1]);
    for x in [-0.4, 0.6] {
        let diff = p[0] - p[2] + x * (p[1] - p[3]);
        assert!((diff.abs() - 9f32.ln()).abs() < 1e-5 && diff * x < 0.);
    }
    for x in [
        [0.; 4],
        [0., 0., 0., 1.],
        [0., 0., 1e-6, 1e-6],
        [-1., 1., -1., 1.],
    ] {
        let (ids, p) = split(&x, &losses, 0, 2.);
        assert_eq!(ids, [0, 0]);
        assert_eq!(p, [6., 0., -6., 0., -6., 0.]);
    }
}

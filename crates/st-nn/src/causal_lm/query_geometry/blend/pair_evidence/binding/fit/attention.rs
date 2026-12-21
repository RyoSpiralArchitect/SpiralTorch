// SPDX-License-Identifier: AGPL-3.0-or-later
//! Cue-conditioned attention over the completed prefix, outside the decoder.
//! No ordered candidate IDs or supervised position labels are required.
use super::*;
mod cue_match;
mod matched;
mod plan;
#[cfg(test)]
mod tests;
use plan::Plan;

struct Scan<'a> {
    queries: Binding<'a>,
    cues: &'a [f32],
    steps: usize,
    cue: usize,
}

fn normalize_coordinate(v: &mut [f32]) -> CausalLmResult<()> {
    let scale = norm(v);
    if !scale.is_finite() {
        return Err("nonfinite binding attention coordinate".into());
    }
    if scale > 0. {
        for a in v {
            *a = (f64::from(*a) / scale) as f32;
        }
    }
    Ok(())
}

impl QueryGeometryBlend {
    pub(in crate::causal_lm) fn check_binding_scan(
        &self,
        shape: [usize; 2],
        pairs: &[usize],
        cue: usize,
    ) -> CausalLmResult<()> {
        self.scan_plan(shape, pairs, cue).map(|_| ())
    }

    /// Two head-local bilinear maps (cue-Q to Q and K), then one V gain.
    pub fn binding_attention_parameter_count(&self) -> CausalLmResult<usize> {
        let n = self.binding_weight_count()?;
        let limit = self.experts[0]
            .model
            .limits
            .max_parameter_elements
            .min(MAX_VALUES);
        if 2 * n + 1 > limit {
            return Err("binding attention parameters exceed budget".into());
        }
        Ok(2 * n + 1)
    }

    fn scan_plan(
        &self,
        [rows, steps]: [usize; 2],
        pairs: &[usize],
        cue: usize,
    ) -> CausalLmResult<Plan> {
        if steps < 3 || cue >= steps || steps > self.experts[0].model.config.positions {
            return Err("binding attention requires a cue and at least two other positions".into());
        }
        self.binding_expert()?;
        self.binding_attention_parameter_count()?;
        self.pair_contrast_count(rows, pairs)?;
        let model = &self.experts[0].model;
        let width = model.config.width;
        Plan::new(
            rows,
            steps - 1,
            width,
            width / model.config.heads,
            pairs.len() / 2,
            model.limits.max_activation_elements,
        )
    }

    // <delta O, centroid> = <delta, centroid O^T>. Reuse the decoder
    // pullback so the attention adapter is included on either path.
    fn fill_adjoint_supports(
        &self,
        pairs: &[usize],
        diff: &[f32],
        out: &mut [f32],
    ) -> CausalLmResult<()> {
        let gate = &self.experts[0];
        let width = gate.model.config.width;
        let tokens = self.token_rows()?;
        let items = pairs.len() / 2;
        let mut centers = Vec::with_capacity(width * items);
        for &[a, b] in pairs.as_chunks::<2>().0 {
            for j in 0..width {
                let x = f64::from(tokens[a * width + j]);
                let y = f64::from(tokens[b * width + j]);
                centers.push(((x + y) * 0.5) as f32);
            }
        }
        let pulled = gate.model.attention_output_pullback(
            gate.config.layer,
            &Tensor::from_vec(items, width, centers)?,
        )?;
        for (row, delta) in out
            .chunks_exact_mut(2 * width + items)
            .zip(diff.chunks_exact(width))
        {
            for (dst, center) in row[2 * width..]
                .iter_mut()
                .zip(pulled.data().chunks_exact(width))
            {
                let mut gap = sum::Sum::default();
                for (&v, &c) in delta.iter().zip(center) {
                    gap.add(f64::from(v) * f64::from(c));
                }
                *dst = bounded_support(gap.value())?;
            }
        }
        Ok(())
    }

    pub(in crate::causal_lm) fn binding_attention_features(
        &self,
        rows: usize,
        history: &QueryHistory,
        keys: &[f32],
        values: &[f32],
        pairs: &[usize],
        cue: usize,
    ) -> CausalLmResult<Vec<f32>> {
        let steps = history.steps;
        let plan = self.scan_plan([rows, steps], pairs, cue)?;
        let c = &self.experts[0].model.config;
        let width = c.width;
        let dim = width / c.heads;
        let sites = steps - 1;
        let n = rows * sites;
        let stride = plan.stride;
        let len = rows * steps * width;
        if [keys.len(), values.len(), history.sources.len()] != [len; 3] {
            return Err("binding attention needs a full Q/K/V history".into());
        }
        let mut out = vec![0.; plan.features];
        let (cues, slots) = out.split_at_mut(rows * width);
        let mut diff = vec![0.; n * width];
        for r in 0..rows {
            for j in 0..width {
                let at = |t: usize| (r * width + (j / dim) * dim) * steps + t * dim + j % dim;
                cues[r * width + j] = history.sources[at(cue)];
                let mut sum = sum::Sum::default();
                for t in 0..steps {
                    if t != cue {
                        sum.add(f64::from(values[at(t)]));
                    }
                }
                let mean = sum.value() / sites as f64;
                for i in 0..sites {
                    let t = i + usize::from(i >= cue);
                    let row = r * sites + i;
                    let off = row * stride + j;
                    slots[off] = history.sources[at(t)];
                    slots[off + width] = keys[at(t)];
                    diff[row * width + j] = (f64::from(values[at(t)]) - mean) as f32;
                }
            }
        }
        let coordinates = slots
            .chunks_exact_mut(stride)
            .flat_map(|row| row[..2 * width].chunks_exact_mut(width));
        for v in cues.chunks_exact_mut(width).chain(coordinates) {
            normalize_coordinate(v)?;
        }
        if !diff.iter().all(|v| v.is_finite()) {
            return Err("nonfinite binding attention displacement".into());
        }
        if plan.adjoint {
            self.fill_adjoint_supports(pairs, &diff, slots)?;
        } else {
            self.fill_item_supports(n, pairs, diff, slots)?;
        }
        Ok(out)
    }

    fn attention_batch(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        pairs: &[usize],
        cue: usize,
    ) -> CausalLmResult<(Tensor, Vec<f32>)> {
        self.read_with_probe(
            ids,
            shape,
            true,
            BlendMode::Soft,
            Some(PairProbe {
                pairs,
                positions: Some(BindingSites::Attention(cue)),
            }),
            |pass| Ok(pass.binding_features),
        )
    }

    fn attention_scan<'a>(
        &self,
        shape: [usize; 2],
        pairs: &'a [usize],
        cue: usize,
        features: &'a [f32],
    ) -> CausalLmResult<Scan<'a>> {
        let size = self.scan_plan(shape, pairs, cue)?.features;
        if size != features.len() {
            return Err("wrong attention scan size".into());
        }
        let c = &self.experts[0].model.config;
        let (cues, slots) = features.split_at(shape[0] * c.width);
        let queries = Binding {
            width: c.width,
            dim: c.width / c.heads,
            cols: c.vocabulary,
            pairs: pairs.as_chunks::<2>().0,
            features: slots,
        };
        Ok(Scan {
            queries,
            cues,
            steps: shape[1],
            cue,
        })
    }

    /// Fit a separate attention readout once using prompt-only rows and
    /// next-token labels. Neither the blend nor decoder parameters change.
    pub fn fit_binding_attention(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        pairs: &[usize],
        cue: usize,
    ) -> CausalLmResult<Vec<f32>> {
        self.scan_plan(shape, pairs, cue)?;
        if targets.len() != shape[0] || targets.iter().any(|id| !pairs.contains(id)) {
            return Err("expected one in-pair answer per prompt".into());
        }
        let (logits, features) = self.attention_batch(ids, shape, pairs, cue)?;
        self.attention_scan(shape, pairs, cue, &features)?
            .fit(logits.data(), targets)
    }

    pub(in crate::causal_lm) fn check_attention_parameters(
        &self,
        parameters: &[f32],
    ) -> CausalLmResult<()> {
        let n = self.binding_attention_parameter_count()? - 1;
        if parameters.len() != n + 1 || !(0.0..=8.0).contains(&parameters[n]) {
            return Err("expected binding attention maps and a gain in [0,8]".into());
        }
        Self::validate_binding_weights(n, &parameters[..n])
    }

    /// One final distribution and one position distribution per prefix.
    pub fn forward_binding_attention(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        pairs: &[usize],
        cue: usize,
        parameters: &[f32],
    ) -> CausalLmResult<QueryGeometryRead> {
        self.binding_read(ids, shape, pairs, cue, parameters, None)
            .map(|(read, _)| read)
    }

    pub(in crate::causal_lm::query_geometry::blend) fn binding_read(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        pairs: &[usize],
        cue: usize,
        parameters: &[f32],
        scope: Option<CueScope>,
    ) -> CausalLmResult<(QueryGeometryRead, Option<CueProjections>)> {
        self.check_attention_parameters(parameters)?;
        self.scan_plan(shape, pairs, cue)?;
        let (logits, features) = self.attention_batch(ids, shape, pairs, cue)?;
        self.attention_scan(shape, pairs, cue, &features)?
            .read(logits.data(), parameters, scope)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::causal_lm) fn cached_binding_attention(
        &self,
        steps: usize,
        pairs: &[usize],
        cue: usize,
        features: &[f32],
        logits: &[f32],
        parameters: &[f32],
        scope: Option<CueScope>,
    ) -> CausalLmResult<(QueryGeometryRead, Option<CueProjections>)> {
        self.attention_scan([1, steps], pairs, cue, features)?
            .read(logits, parameters, scope)
    }
}

impl Scan<'_> {
    fn sites(&self, row: usize) -> impl Iterator<Item = &[f32]> + Clone {
        let n = self.steps - 1;
        let stride = 2 * self.queries.width + self.queries.pairs.len();
        let range = row * n * stride..(row + 1) * n * stride;
        self.queries.features[range].chunks_exact(stride)
    }

    // Each cue row is shared by every non-cue position in the prompt.
    // The operator and its adjoint use exactly the same head-local indexing.
    fn visit_maps(&self, row: usize, mut visit: impl FnMut(usize, usize, f64)) {
        let b = &self.queries;
        let cue = &self.cues[row * b.width..(row + 1) * b.width];
        for (i, &v) in cue.iter().enumerate() {
            if v == 0. {
                continue;
            }
            let start = (i / b.dim) * b.dim;
            for j in 0..b.dim {
                visit(i * b.dim + j, start + j, f64::from(v));
            }
        }
    }

    fn direction(&self, logits: &[f32], targets: &[usize]) -> Vec<f64> {
        let b = &self.queries;
        self.map_direction(targets.len(), |r, weights| {
            let row = &logits[r * b.cols..(r + 1) * b.cols];
            let mut den = 0.;
            for (dst, mass) in weights.iter_mut().zip(b.masses(row)) {
                *dst = mass;
                den += mass;
            }
            for (w, pair) in weights.iter_mut().zip(b.pairs) {
                *w = f64::from(u8::from(pair.contains(&targets[r]))) - *w / den;
            }
        })
    }

    // Both objectives supply d(log likelihood)/d(item shift) at zero maps
    // and unit gain. The centered position-softmax pullback is shared.
    fn map_direction(
        &self,
        rows: usize,
        mut coefficients: impl FnMut(usize, &mut [f64]),
    ) -> Vec<f64> {
        let b = &self.queries;
        let n = b.width * b.dim;
        let mut grad = vec![0.; 2 * n];
        let mut scale = 0.;
        let mut utility = Vec::with_capacity(self.steps - 1);
        let mut weights = vec![0.; b.pairs.len()];
        let mut weighted = vec![sum::Sum::default(); 2 * b.width];
        for r in 0..rows {
            coefficients(r, &mut weights);
            utility.clear();
            for q in self.sites(r) {
                let v = &q[2 * b.width..];
                let mut dot = sum::Sum::default();
                for (&weight, &value) in weights.iter().zip(v) {
                    let term = weight * f64::from(value);
                    dot.add(term);
                    scale += term.abs();
                }
                utility.push(dot.value());
            }
            let mean = utility.iter().sum::<f64>() / utility.len() as f64;
            weighted.fill(sum::Sum::default());
            for (slot, &u) in self.sites(r).zip(&utility) {
                for (acc, &x) in weighted.iter_mut().zip(slot) {
                    acc.add((u - mean) * f64::from(x));
                }
            }
            self.visit_maps(r, |i, j, v| {
                grad[i] += v * weighted[j].value();
                grad[n + i] += v * weighted[b.width + j].value();
            });
        }
        let length = grad.iter().map(|x| x * x).sum::<f64>().sqrt();
        if length <= 32. * f64::EPSILON * scale * rows as f64 {
            grad.fill(0.);
        } else {
            for w in &mut grad {
                *w = 8. * (*w / length);
            }
        }
        grad
    }

    fn attend(&self, rows: usize, maps: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let b = &self.queries;
        let (wq, wk) = maps.split_at(maps.len() / 2);
        let mut projected = vec![sum::Sum::default(); 2 * b.width];
        let mut attention = vec![0.; rows * self.steps];
        let mut support = vec![0.; rows * b.pairs.len()];
        let mut scores = Vec::with_capacity(self.steps - 1);
        let mut accum = vec![0.; b.pairs.len()];
        for (r, output) in support.chunks_exact_mut(b.pairs.len()).enumerate() {
            scores.clear();
            projected.fill(sum::Sum::default());
            self.visit_maps(r, |i, j, v| {
                projected[j].add(v * f64::from(wq[i]));
                projected[b.width + j].add(v * f64::from(wk[i]));
            });
            for slot in self.sites(r) {
                let mut dot = sum::Sum::default();
                for (c, &x) in projected.iter().zip(slot) {
                    dot.add(c.value() * f64::from(x));
                }
                scores.push(dot.value());
            }
            let high = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for s in &mut scores {
                *s = (*s - high).exp();
            }
            let total = scores.iter().sum::<f64>();
            let uniform = 1. / scores.len() as f64;
            accum.fill(0.);
            for (i, (q, &s)) in self.sites(r).zip(&scores).enumerate() {
                let p = s / total;
                attention[r * self.steps + i + usize::from(i >= self.cue)] = p as f32;
                // Contrast with uniform: zero maps must give exactly no shift.
                for (a, &v) in accum.iter_mut().zip(&q[2 * b.width..]) {
                    *a += (p - uniform) * f64::from(v);
                }
            }
            for (dst, &v) in output.iter_mut().zip(&accum) {
                *dst = v as f32;
            }
        }
        (attention, support)
    }

    fn fit(&self, logits: &[f32], targets: &[usize]) -> CausalLmResult<Vec<f32>> {
        let mut params: Vec<_> = self
            .direction(logits, targets)
            .iter()
            .map(|&x| x as f32)
            .collect();
        let (_, support) = self.attend(targets.len(), &params);
        // Calibrate the actual rounded map, not the higher-precision direction.
        params.push(self.token_gain(logits, targets, &support, 8.)?);
        Ok(params)
    }

    fn token_gain(
        &self,
        logits: &[f32],
        targets: &[usize],
        support: &[f32],
        cap: f32,
    ) -> CausalLmResult<f32> {
        let b = &self.queries;
        let mut terms = Vec::with_capacity(support.len());
        for ((z, y), v) in logits
            .chunks_exact(b.cols)
            .zip(targets)
            .zip(support.chunks_exact(b.pairs.len()))
        {
            let target = b
                .pairs
                .iter()
                .position(|pair| pair.contains(y))
                .ok_or("missing answer pair")?;
            for (mass, &value) in b.masses(z).zip(v) {
                terms.push((mass, f64::from(value) - f64::from(v[target])));
            }
        }
        Ok(solve(&terms, b.pairs.len(), 0., f64::from(cap)) as f32)
    }

    fn apply_support(&self, output: &mut [f32], support: &[f32], gain: f32) -> CausalLmResult<()> {
        let b = &self.queries;
        for (z, v) in output
            .chunks_exact_mut(b.cols)
            .zip(support.chunks_exact(b.pairs.len()))
        {
            if gain > 0. && v.iter().any(|&s| s != v[0]) {
                b.shift(z, v, f64::from(gain))?;
            }
        }
        Ok(())
    }

    fn read(
        &self,
        logits: &[f32],
        params: &[f32],
        scope: Option<CueScope>,
    ) -> CausalLmResult<(QueryGeometryRead, Option<CueProjections>)> {
        let b = &self.queries;
        let rows = logits.len() / b.cols;
        let (&gain, maps) = params.split_last().ok_or("missing attention gain")?;
        let (weights, support) = self.attend(rows, maps);
        let mut output = logits.to_vec();
        self.apply_support(&mut output, &support, gain)?;
        let read = QueryGeometryRead {
            logits: Tensor::from_vec(rows, b.cols, output)?,
            weights,
        };
        Ok((read, scope.map(|s| self.cue_matches(s))))
    }
}

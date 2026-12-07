//! Full-batch categorical CE on three candidate omissions and an explicit null class.
use super::*;
const MAX_CASES: usize = 128;
pub(super) const DECAY: f64 = 1. / 512.;

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Target {
    Exclude { token_id: usize },
    Abstain,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Case {
    pub(super) prefix_ids: Vec<usize>,
    pub(super) header_ids: Vec<usize>,
    target: Target,
}

impl Case {
    pub(super) fn new(
        prefix_ids: Vec<usize>,
        header_ids: Vec<usize>,
        exclude: Option<usize>,
    ) -> CausalLmResult<Self> {
        if prefix_ids.len() > 128 || header_ids.len() > DeclaredKeyHeader::CAPACITY {
            return Err("selector case exceeds field bound".into());
        }
        Ok(Self {
            prefix_ids,
            header_ids,
            target: exclude.map_or(Target::Abstain, |token_id| Target::Exclude { token_id }),
        })
    }
    pub(super) fn observe(
        &self,
        policy: CausalLmSpanInventoryPolicy,
        span: ValueSpans,
        vocab: usize,
    ) -> CausalLmResult<(Vec<usize>, [Shared; 3], usize)> {
        let case = self;
        if case.prefix_ids.len() > policy.max_prefix_tokens
            || case.header_ids.len() > DeclaredKeyHeader::CAPACITY
            || case
                .prefix_ids
                .iter()
                .chain(&case.header_ids)
                .any(|&id| id >= vocab)
            || case
                .header_ids
                .iter()
                .any(|&id| [policy.boundary_id, span.start, span.delimiter].contains(&id))
        {
            return Err("invalid selector training field".into());
        }
        let InventoryWindow::Observed { start, ids } =
            InventoryWindow::read(&case.prefix_ids, policy, span)
        else {
            return Err("invalid selector prefix".into());
        };
        let cs = shared(&ids, start, &case.header_ids)?;
        let c: [Shared; 3] = cs
            .try_into()
            .map_err(|_| "selector needs exactly three individually unique shared IDs")?;
        let y = match case.target {
            Target::Exclude { token_id } => c
                .iter()
                .position(|v| v.id == token_id)
                .ok_or("excluded ID is not a shared candidate")?,
            Target::Abstain => 3,
        };
        Ok((ids, c, y))
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmSpanKeyFitPlan {
    pub(super) mode: Mode,
    #[serde(default, skip_serializing_if = "Feature::is_embedding")]
    pub(super) features: Feature,
    pub(super) epochs: usize,
    pub(super) learning_rate: f64,
    pub(super) min_margin: f32,
    pub(super) cases: Vec<Case>,
}
impl CausalLmSpanKeyFitPlan {
    pub const MAX_BYTES: usize = 128 * 1024;
    pub fn new(
        mode: &str,
        epochs: usize,
        learning_rate: f64,
        min_margin: f32,
    ) -> CausalLmResult<Self> {
        let mode = match mode {
            "both" => Mode::Both,
            "prefix_only" => Mode::PrefixOnly,
            "header_only" => Mode::HeaderOnly,
            _ => return Err("invalid span key selector mode".into()),
        };
        let s = Self {
            mode,
            features: Feature::TokenEmbedding,
            epochs,
            learning_rate,
            min_margin,
            cases: Vec::new(),
        };
        s.controls()?;
        Ok(s)
    }
    pub fn with_features(mut self, name: &str) -> CausalLmResult<Self> {
        self.features = Feature::parse(name)?;
        Ok(self)
    }
    pub(super) fn controls(&self) -> CausalLmResult<()> {
        if self.features.is_scope()
            || !(1..=128).contains(&self.epochs)
            || !(self.learning_rate > 0. && self.learning_rate <= 4.)
            || !(self.min_margin > 0. && self.min_margin <= 16.)
        {
            return Err("invalid span selector fit controls".into());
        }
        Ok(())
    }
    pub fn add_case(
        &mut self,
        prefix_ids: Vec<usize>,
        header_ids: Vec<usize>,
        exclude: Option<usize>,
    ) -> CausalLmResult<()> {
        if self.cases.len() >= MAX_CASES
            || prefix_ids.len() > 128
            || header_ids.len() > DeclaredKeyHeader::CAPACITY
        {
            return Err("span selector case exceeds budget".into());
        }
        self.cases.push(Case::new(prefix_ids, header_ids, exclude)?);
        Ok(())
    }
    pub fn from_json(raw: &[u8]) -> CausalLmResult<Self> {
        if raw.len() > Self::MAX_BYTES {
            return Err("span selector fit exceeds wire budget".into());
        }
        let p: Self = serde_json::from_slice(raw)?;
        p.controls()?;
        Ok(p)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CausalLmSpanKeyFitReport {
    pub plan_id: String,
    pub cases: usize,
    pub null_cases: usize,
    pub updates: usize,
    pub initial_mean_ce: f64,
    pub final_mean_ce: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feature_work: Option<CausalLmSpanMarkerWork>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crossed_quartets: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_final_crossed_loss: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polar_frame: Option<CausalLmSpanPolarFrameReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_margin: Option<CausalLmSpanDecisionMarginReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_final_hardest_rival: Option<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_final_empty_guard: Option<[f64; 2]>,
}
impl CausalLmSpanKeyFitReport {
    #[cfg(test)]
    pub(super) fn valid(&self) -> bool {
        self.valid_for_origin(false)
    }
    pub(super) fn valid_for_origin(&self, inherited: bool) -> bool {
        valid_id(&self.plan_id)
            && self
                .decision_margin
                .as_ref()
                .is_none_or(CausalLmSpanDecisionMarginReport::valid)
            && (2..=MAX_CASES).contains(&self.cases)
            && self.polar_frame.as_ref().is_none_or(|frame| {
                frame.valid()
                    && (inherited || frame.governors.iter().all(|&n| n <= 3 * self.cases))
                    && frame.block_traces.is_none_or(|t| {
                        t.iter().all(|&v| {
                            v <= 16.0001 * self.cases.saturating_sub(self.null_cases) as f64
                        })
                    })
            })
            && match (self.crossed_quartets, self.initial_final_crossed_loss) {
                (None, None) => true,
                (Some(n), Some(loss)) => {
                    (1..=32).contains(&n)
                        && n * 4 <= self.cases.saturating_sub(self.null_cases)
                        && loss.iter().all(|x| x.is_finite() && *x >= 0.)
                }
                _ => false,
            }
            && self
                .feature_work
                .as_ref()
                .is_none_or(CausalLmSpanMarkerWork::valid)
            && (1..self.cases).contains(&self.null_cases)
            && (1..=128).contains(&self.updates)
            && [self.initial_mean_ce, self.final_mean_ce]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.)
    }
}
// JSON-safe u32 limbs preserve the exact diagnostic floats across client parsers.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredFit {
    pub(super) plan_id: String,
    pub(super) cases: usize,
    pub(super) null_cases: usize,
    pub(super) updates: usize,
    pub(super) ce_bits: [[u32; 2]; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) feature_work: Option<CausalLmSpanMarkerWork>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) crossed: Option<crossed::Stored>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) polar_frame: Option<polar::Frame>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) decision_margin: Option<decision_margin::Stored>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) candidate_gap: Option<candidate_gap::Stored>,
}
impl StoredFit {
    pub(super) fn decode(&self) -> CausalLmSpanKeyFitReport {
        let [initial_mean_ce, final_mean_ce] = self
            .ce_bits
            .map(|[lo, hi]| f64::from_bits(u64::from(lo) | (u64::from(hi) << 32)));
        CausalLmSpanKeyFitReport {
            plan_id: self.plan_id.clone(),
            cases: self.cases,
            null_cases: self.null_cases,
            updates: self.updates,
            initial_mean_ce,
            final_mean_ce,
            feature_work: self.feature_work.clone(),
            initial_final_hardest_rival: self.candidate_gap.as_ref().and_then(|v| v.term(0)),
            initial_final_empty_guard: self.candidate_gap.as_ref().and_then(|v| v.term(1)),
            crossed_quartets: self.crossed.as_ref().map(|g| g.count),
            initial_final_crossed_loss: self.crossed.as_ref().map(crossed::Stored::loss),
            polar_frame: self.polar_frame.as_ref().map(polar::Frame::report),
            decision_margin: self
                .decision_margin
                .as_ref()
                .map(decision_margin::Stored::report),
        }
    }
}
pub(super) struct Example {
    pub(super) lexical: [f64; 3],
    pub(super) m: [[usize; 2]; 3],
    pub(super) y: usize,
}

/// Accumulate each repeated governor's adjoint before the dense embedding VJP.
pub(super) fn gradients(
    table: &Table,
    cases: &[Example],
    mode: Mode,
    w: &[f64],
    bias: f64,
    pairs: &[[usize; 2]],
    objective: residual::Objective,
) -> (f64, Vec<f64>, f64, f64) {
    let out = full_gradient(table, cases, mode, w, bias, pairs, objective, None);
    (out.ce, out.grad, out.db, out.pair)
}

pub(super) struct Pass {
    pub(super) ce: f64,
    pub(super) grad: Vec<f64>,
    pub(super) db: f64,
    pub(super) pair: f64,
    pub(super) bce: f64,
    pub(super) anchor_mse: f64,
    pub(super) margins: [f64; 2],
    pub(super) candidate_losses: [f64; 2],
}

#[derive(Default)]
pub(super) struct Auxiliary<'a> {
    pub(super) decision: Option<&'a decision_margin::Batch<'a>>,
    pub(super) anchor_lanes: Option<&'a [[f64; 2]]>,
    pub(super) candidate_gap: Option<&'a candidate_gap::Batch>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn full_gradient(
    table: &Table,
    cases: &[Example],
    mode: Mode,
    w: &[f64],
    bias: f64,
    pairs: &[[usize; 2]],
    objective: residual::Objective,
    sets: Option<&eligibility::Targets>,
) -> Pass {
    grouped_gradient(
        table,
        cases,
        mode,
        w,
        bias,
        pairs,
        objective,
        sets,
        &[],
        &Auxiliary::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn grouped_gradient(
    table: &Table,
    cases: &[Example],
    mode: Mode,
    w: &[f64],
    bias: f64,
    pairs: &[[usize; 2]],
    objective: residual::Objective,
    sets: Option<&eligibility::Targets>,
    quartets: &[[usize; 4]],
    aux: &Auxiliary<'_>,
) -> Pass {
    let d = w.len() / 2;
    let proj: Vec<[f64; 2]> = table
        .rows
        .iter()
        .map(|row| {
            std::array::from_fn(|side| {
                if mode.active(side) {
                    w[side * d..(side + 1) * d]
                        .iter()
                        .zip(row)
                        .map(|(&a, &b)| a * f64::from(b))
                        .sum()
                } else {
                    0.
                }
            })
        })
        .collect();
    let mut adj = vec![[0.; 2]; table.rows.len()];
    let mut loss = 0.;
    let mut db = 0.;
    let scores = |e: &Example| {
        std::array::from_fn::<_, 3, _>(|i| {
            let [a, b] = e.m[i];
            e.lexical[i] + (bias + proj[a][0] + proj[b][1])
        })
    };
    let mut bce = 0.;
    let mut margins = [0.; 2];
    let mut candidate_losses = [0.; 2];
    for (row, e) in cases.iter().enumerate() {
        let z = scores(e);
        if let Some((term, l, g)) = aux.candidate_gap.and_then(|b| b.contribution(row, z)) {
            candidate_losses[term] += l;
            for (i, [a, b]) in e.m.iter().copied().enumerate() {
                adj[a][0] += g[i];
                adj[b][1] += g[i];
            }
        }
        if let Some(batch) = aux.decision {
            let (null, dn) = batch.gate.null_vjp(z, batch.lanes[row], batch.required);
            let (ls, gs) = decision_margin::row(z, e.y, batch.required, null, dn);
            let n = cases.len() as f64;
            let pos = batch.positives as f64;
            let mass = if e.y < 3 {
                [n / pos, 0.5 * n / pos]
            } else {
                [0., 0.5 * n / (n - pos)]
            };
            for k in 0..2 {
                margins[k] += mass[k] * ls[k];
                for (i, [a, b]) in e.m.iter().copied().enumerate() {
                    let dy = mass[k] * gs[k][i];
                    adj[a][0] += dy;
                    adj[b][1] += dy;
                    db += dy;
                }
            }
        }
        let peak = z.into_iter().fold(0_f64, f64::max);
        let exp = z.map(|s| libm::exp(s - peak));
        let sum = exp.iter().sum::<f64>() + libm::exp(-peak);
        loss += peak + libm::log(sum) - z.get(e.y).copied().unwrap_or(0.);
        for (i, [a, b]) in e.m.iter().copied().enumerate() {
            let delta = if let Some(sets) = sets {
                let sign = if sets.eligible[row][i] { -1. } else { 1. };
                let err = sign * z[i];
                let a = libm::exp(-err.abs());
                bce += (err.max(0.) + libm::log1p(a)) / 3.;
                sign * (if err >= 0. { 1. } else { a }) / (3. * (1. + a))
            } else {
                exp[i] / sum - f64::from(i == e.y)
            };
            adj[a][0] += delta;
            adj[b][1] += delta;
            db += delta;
        }
    }
    let inv = 1. / cases.len() as f64;
    let mut pair_loss = 0.;
    if !quartets.is_empty() {
        let mass = cases.len() as f64 / quartets.len() as f64;
        for q in quartets {
            let margins = std::array::from_fn(|j| {
                let e = &cases[q[j]];
                let z = scores(e);
                z[e.y] - z[cases[q[j ^ 1]].y]
            });
            let (loss, gradient) = crossed::penalty(margins);
            pair_loss += loss;
            for (j, g) in gradient.into_iter().enumerate() {
                let e = &cases[q[j]];
                let other = cases[q[j ^ 1]].y;
                for side in 0..2 {
                    adj[e.m[e.y][side]][side] += mass * g;
                    adj[e.m[other][side]][side] -= mass * g;
                }
            }
        }
        pair_loss /= quartets.len() as f64;
    } else if let Some(direction) = objective.direction() {
        for &[i, j] in pairs {
            let (a, b) = (&cases[i], &cases[j]);
            let (za, zb) = (scores(a), scores(b));
            let m = ((za[a.y] - za[b.y]) + (zb[b.y] - zb[a.y])) * 0.5;
            let err = 2. - direction * m;
            pair_loss += err.max(0.) + libm::log1p(libm::exp(-err.abs()));
            let sigmoid = if err >= 0. {
                1. / (1. + libm::exp(-err))
            } else {
                let f = libm::exp(err);
                f / (1. + f)
            };
            let d = -0.5 * direction * sigmoid * cases.len() as f64 / pairs.len() as f64;
            for (e, other) in [(a, b), (b, a)] {
                for side in 0..2 {
                    adj[e.m[e.y][side]][side] += d;
                    adj[e.m[other.y][side]][side] -= d;
                }
            }
        }
        pair_loss /= pairs.len() as f64;
    }
    let mut anchor_mse = 0.;
    if let Some(sets) = sets {
        for &[row, c, side] in &sets.anchors {
            let ix = cases[row].m[c][side];
            let diff = aux
                .anchor_lanes
                .map_or(proj[ix][side], |a| a[ix][side] + proj[ix][side]);
            anchor_mse += diff * diff;
            adj[ix][side] += diff * cases.len() as f64 / sets.anchors.len() as f64;
        }
        if !sets.anchors.is_empty() {
            anchor_mse /= sets.anchors.len() as f64;
        }
    }
    let mut grad = vec![0.; w.len()];
    for (row, dy) in table.rows.iter().zip(adj) {
        for side in 0..2 {
            if mode.active(side) {
                for (g, &v) in grad[side * d..(side + 1) * d].iter_mut().zip(row) {
                    *g += dy[side] * inv * f64::from(v);
                }
            }
        }
    }
    Pass {
        ce: loss * inv,
        grad,
        db: db * inv,
        pair: pair_loss,
        bce: bce * inv,
        anchor_mse,
        margins: margins.map(|v| v * inv),
        candidate_losses: candidate_losses.map(|v| v * inv),
    }
}

fn batch(t: &Table, c: &[Example], mode: Mode, w: &[f64], bias: f64) -> (f64, Vec<f64>, f64) {
    let (ce, g, db, _) = gradients(t, c, mode, w, bias, &[], residual::Objective::None);
    (ce, g, db)
}

impl NativeCausalLmBoundRoleArtifact {
    /// Fit just the selector from two declaration fields. This API has no question,
    /// value, gold answer, or mutable model weights. Contextual features use frozen forwards.
    pub fn fit_span_key_selector(
        &self,
        model: &NativeCausalLm,
        site: &str,
        policy: CausalLmSpanInventoryPolicy,
        plan: &CausalLmSpanKeyFitPlan,
    ) -> CausalLmResult<NativeCausalLmSpanKeySelector> {
        let (_, span) = self.inventory_admission(
            model,
            site,
            1,
            NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
            policy,
        )?;
        plan.controls()?;
        let width = model.config.width;
        let vocab = model.config.vocabulary;
        if !(1..=MAX_WIDTH).contains(&width)
            || !(2..=MAX_CASES).contains(&plan.cases.len())
            || plan.epochs * width * 6 * plan.cases.len() > 128 * 1024 * 1024
        {
            return Err("span selector fit exceeds parameter or work budget".into());
        }
        let mut table = Table::new(width, plan.features);
        let mut cases = Vec::new();
        let mut null_cases = 0;
        for case in &plan.cases {
            let (ids, c, y) = case.observe(policy, span, vocab)?;
            null_cases += usize::from(y == 3);
            cases.push(Example {
                lexical: [0.; 3],
                m: table.markers(&c, [&ids, &case.header_ids], span.start),
                y,
            });
        }
        if null_cases == 0 || null_cases == cases.len() {
            return Err(
                "selector fitting requires both omission and abstention supervision".into(),
            );
        }
        let feature_work = table.materialize(model, span.start)?;
        let plan_id = format!("sha256:{:x}", Sha256::digest(serde_json::to_vec(plan)?));
        let mut w = vec![0.; 2 * width];
        let mut bias = 0.;
        let mut initial = 0.;
        for step in 0..plan.epochs {
            let (ce, grad, db) = batch(&table, &cases, plan.mode, &w, bias);
            if step == 0 {
                initial = ce;
            }
            for (v, g) in w.iter_mut().zip(grad) {
                *v -= plan.learning_rate * (g + DECAY * *v);
            }
            bias -= plan.learning_rate * db;
        }
        let rounded: Vec<_> = w.into_iter().map(|v| f64::from(v as f32)).collect();
        let bias = bias as f32;
        let (ce, _, _) = batch(&table, &cases, plan.mode, &rounded, f64::from(bias));
        NativeCausalLmSpanKeySelector::new(Wire {
            schema: (if plan.features == Feature::GovernorCarrierDelta {
                CARRIER_SCHEMA
            } else if plan.features.is_embedding() {
                SCHEMA
            } else {
                CONTEXT_SCHEMA
            })
            .into(),
            features: plan.features,
            parent_id: self.artifact_id().into(),
            policy,
            width,
            mode: plan.mode,
            min_margin_bits: plan.min_margin.to_bits(),
            bias_bits: bias.to_bits(),
            weight_bits: rounded.into_iter().map(|v| (v as f32).to_bits()).collect(),
            set: None,
            frozen: None,
            transfer: None,
            admission: None,
            support: None,
            anchor: None,
            report: StoredFit {
                plan_id,
                feature_work,
                crossed: None,
                polar_frame: None,
                decision_margin: None,
                candidate_gap: None,
                cases: cases.len(),
                null_cases,
                updates: plan.epochs,
                ce_bits: [initial, ce].map(|x| [x.to_bits() as u32, (x.to_bits() >> 32) as u32]),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fitted_frame_cannot_report_more_distinct_governors_than_observed_slots() {
        let mut report = CausalLmSpanKeyFitReport {
            plan_id: format!("sha256:{}", "a".repeat(64)),
            cases: 2,
            null_cases: 1,
            updates: 1,
            initial_mean_ce: 1.,
            final_mean_ce: 1.,
            feature_work: None,
            crossed_quartets: None,
            initial_final_crossed_loss: None,
            polar_frame: Some(CausalLmSpanPolarFrameReport {
                governors: [6, 6],
                center: [0.; 2],
                radius: [1.; 2],
                block_traces: None,
            }),
            decision_margin: None,
            initial_final_hardest_rival: None,
            initial_final_empty_guard: None,
        };
        assert!(report.valid());
        for side in 0..2 {
            report.polar_frame.as_mut().unwrap().governors[side] = 7;
            assert!(!report.valid());
            report.polar_frame.as_mut().unwrap().governors[side] = 6;
        }
        report.cases = usize::MAX;
        assert!(!report.valid());
    }
    #[test]
    fn null_class_bias_and_both_embedding_lanes_match_central_differences() {
        let mut t = Table::new(2, Feature::TokenEmbedding);
        t.rows = vec![vec![0., 0.], vec![1., 0.], vec![0., 1.]];
        let cases = [
            Example {
                lexical: [0.; 3],
                m: [[1, 2], [2, 2], [0, 1]],
                y: 0,
            },
            Example {
                lexical: [0.; 3],
                m: [[2, 1], [1, 1], [2, 0]],
                y: 3,
            },
        ];
        let w = [0.2, -0.15, 0.7, -0.03];
        let b = 0.1;
        let eps = 1e-5;
        for mode in [Mode::Both, Mode::PrefixOnly, Mode::HeaderOnly] {
            let (_, g, db) = batch(&t, &cases, mode, &w, b);
            for j in 0..4 {
                let at = |a: f64| {
                    let mut w = w;
                    w[j] += a;
                    batch(&t, &cases, mode, &w, b).0
                };
                assert!(((at(eps) - at(-eps)) / (2. * eps) - g[j]).abs() < 1e-8);
            }
            let at = |d| batch(&t, &cases, mode, &w, b + d).0;
            assert!(((at(eps) - at(-eps)) / (2. * eps) - db).abs() < 1e-8);
        }
    }
}

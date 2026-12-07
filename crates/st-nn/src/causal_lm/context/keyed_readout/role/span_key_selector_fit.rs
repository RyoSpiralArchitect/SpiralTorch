//! Full-batch categorical CE on three candidate omissions and an explicit null class.
use super::*;
const MAX_CASES: usize = 128;
const DECAY: f64 = 1. / 512.;

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Target {
    Exclude { token_id: usize },
    Abstain,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    prefix_ids: Vec<usize>,
    header_ids: Vec<usize>,
    target: Target,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmSpanKeyFitPlan {
    mode: Mode,
    epochs: usize,
    learning_rate: f64,
    min_margin: f32,
    cases: Vec<Case>,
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
            epochs,
            learning_rate,
            min_margin,
            cases: Vec::new(),
        };
        s.controls()?;
        Ok(s)
    }
    fn controls(&self) -> CausalLmResult<()> {
        if !(1..=128).contains(&self.epochs)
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
        self.cases.push(Case {
            prefix_ids,
            header_ids,
            target: exclude.map_or(Target::Abstain, |token_id| Target::Exclude { token_id }),
        });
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
}
impl CausalLmSpanKeyFitReport {
    pub(super) fn valid(&self) -> bool {
        valid_id(&self.plan_id)
            && (2..=MAX_CASES).contains(&self.cases)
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
    plan_id: String,
    cases: usize,
    null_cases: usize,
    updates: usize,
    ce_bits: [[u32; 2]; 2],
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
        }
    }
}
struct Example {
    m: [[usize; 2]; 3],
    y: usize,
}

/// Accumulate each repeated governor's adjoint before the dense embedding VJP.
fn batch(
    table: &Table,
    cases: &[Example],
    mode: Mode,
    w: &[f64],
    bias: f64,
) -> (f64, Vec<f64>, f64) {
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
    for e in cases {
        let z = e.m.map(|[a, b]| bias + proj[a][0] + proj[b][1]);
        let peak = z.into_iter().fold(0_f64, f64::max);
        let exp = z.map(|s| libm::exp(s - peak));
        let sum = exp.iter().sum::<f64>() + libm::exp(-peak);
        loss += peak + libm::log(sum) - z.get(e.y).copied().unwrap_or(0.);
        for (i, [a, b]) in e.m.iter().copied().enumerate() {
            let delta = exp[i] / sum - f64::from(i == e.y);
            adj[a][0] += delta;
            adj[b][1] += delta;
            db += delta;
        }
    }
    let inv = 1. / cases.len() as f64;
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
    (loss * inv, grad, db * inv)
}

impl NativeCausalLmBoundRoleArtifact {
    /// Fit just the selector from two declaration fields. This API has no question,
    /// value, gold answer, decoder forward pass, or mutable path to model weights.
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
        let mut table = Table::new(width);
        let mut cases = Vec::new();
        let mut null_cases = 0;
        for case in &plan.cases {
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
                Target::Abstain => {
                    null_cases += 1;
                    3
                }
            };
            cases.push(Example {
                m: table.markers(model, &c)?,
                y,
            });
        }
        if null_cases == 0 || null_cases == cases.len() {
            return Err(
                "selector fitting requires both omission and abstention supervision".into(),
            );
        }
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
            schema: SCHEMA.into(),
            parent_id: self.artifact_id().into(),
            policy,
            width,
            mode: plan.mode,
            min_margin_bits: plan.min_margin.to_bits(),
            bias_bits: bias.to_bits(),
            weight_bits: rounded.into_iter().map(|v| (v as f32).to_bits()).collect(),
            report: StoredFit {
                plan_id,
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
    fn null_class_bias_and_both_embedding_lanes_match_central_differences() {
        let t = Table {
            rows: vec![vec![0., 0.], vec![1., 0.], vec![0., 1.]],
            ids: BTreeMap::new(),
        };
        let cases = [
            Example {
                m: [[1, 2], [2, 2], [0, 1]],
                y: 0,
            },
            Example {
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

//! Learn only an additive modifier effect. The lexical selector and its null boundary stay frozen.
use super::*;

#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum Objective {
    None,
    Aligned,
    Opposed,
}
impl Objective {
    pub(super) fn direction(self) -> Option<f64> {
        match self {
            Self::None => None,
            Self::Aligned => Some(1.),
            Self::Opposed => Some(-1.),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matched_and_inverted_pair_gradients_agree_with_central_differences() {
        let mut t = Table::new(2, Feature::LocalScopeEffect);
        t.rows = vec![vec![0., 0.], vec![0.2, -0.8], vec![0.7, 0.3]];
        let c = [
            fit::Example {
                lexical: [0.4, -1., 0.2],
                m: [[1, 2], [2, 1], [0, 1]],
                y: 0,
            },
            fit::Example {
                lexical: [0.4, -1., 0.2],
                m: [[2, 2], [1, 1], [0, 1]],
                y: 1,
            },
            fit::Example {
                lexical: [-0.2, 1., 0.1],
                m: [[2, 1], [2, 2], [0, 0]],
                y: 3,
            },
        ];
        let w = [0.9, -0.4, 0.2, 0.7];
        for obj in [Objective::None, Objective::Aligned, Objective::Opposed] {
            let pass = |w: &[f64]| fit::gradients(&t, &c, Mode::Both, w, 0., &[[0, 1]], obj);
            let (_, g, _, _) = pass(&w);
            for i in 0..4 {
                let at = |d: f64| {
                    let mut v = w;
                    v[i] += d;
                    let (ce, _, _, pair) = pass(&v);
                    ce + pair
                };
                assert!(((at(1e-5) - at(-1e-5)) / 2e-5 - g[i]).abs() < 1e-8);
            }
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmSpanKeyResidualPlan {
    fit: CausalLmSpanKeyFitPlan,
    pair_objective: Objective,
    pairs: Vec<[usize; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    set_supervision: Option<eligibility::Supervision>,
}
impl CausalLmSpanKeyResidualPlan {
    pub const MAX_BYTES: usize = CausalLmSpanKeyFitPlan::MAX_BYTES;
    pub fn new(
        fit: CausalLmSpanKeyFitPlan,
        pair_objective: &str,
        pairs: Vec<[usize; 2]>,
    ) -> CausalLmResult<Self> {
        let pair_objective = match pair_objective {
            "none" => Objective::None,
            "aligned" => Objective::Aligned,
            "opposed" => Objective::Opposed,
            _ => return Err("unknown scope pair objective".into()),
        };
        let plan = Self {
            fit,
            pair_objective,
            pairs,
            set_supervision: None,
        };
        plan.admit()?;
        Ok(plan)
    }
    /// Eligibility IDs are training labels only. Each equivalence is [modified row, bare row].
    pub fn with_eligibility(
        mut self,
        eligible_ids: Vec<Vec<usize>>,
        equivalences: Vec<[usize; 2]>,
    ) -> CausalLmResult<Self> {
        self.set_supervision = Some(eligibility::Supervision {
            eligible_ids,
            equivalences,
        });
        self.admit()?;
        Ok(self)
    }
    pub fn from_json(raw: &[u8]) -> CausalLmResult<Self> {
        if raw.len() > Self::MAX_BYTES {
            return Err("scope residual plan exceeds wire budget".into());
        }
        let plan: Self = serde_json::from_slice(raw)?;
        plan.admit()?;
        Ok(plan)
    }
    fn admit(&self) -> CausalLmResult<()> {
        self.fit.controls()?;
        let n = self.fit.cases.len();
        if self.fit.mode != Mode::Both
            || !self.fit.features.is_embedding()
            || !(2..=128).contains(&n)
            || self.pairs.len() > n / 2
            || (self.pair_objective != Objective::None && self.pairs.is_empty())
        {
            return Err("invalid scope fit or pair count".into());
        }
        if let Some(s) = &self.set_supervision {
            s.admit(n)?;
        }
        let mut seen = vec![false; n];
        for &pair in &self.pairs {
            for i in pair {
                if i >= n || std::mem::replace(&mut seen[i], true) {
                    return Err("invalid or reused scope pair row".into());
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Frozen {
    lexical_selector_id: String,
    lexical_json: String,
    pair_objective: Objective,
    pair_count: usize,
}
impl Frozen {
    pub(super) fn restore(
        &self,
        w: &Wire,
        report: &CausalLmSpanKeyFitReport,
    ) -> CausalLmResult<Box<NativeCausalLmSpanKeySelector>> {
        if w.bias_bits != 0
            || w.mode != Mode::Both
            || !valid_id(&self.lexical_selector_id)
            || self.pair_count > (report.cases - report.null_cases) / 2
            || (self.pair_objective != Objective::None && self.pair_count == 0)
        {
            return Err("invalid frozen scope controls".into());
        }
        let inner: Wire = serde_json::from_str(&self.lexical_json)?;
        if inner.admission.is_some()
            || inner.frozen.is_some()
            || inner.transfer.is_some()
            || inner.schema != SCHEMA
            || !inner.features.is_embedding()
            || inner.mode != Mode::Both
            || inner.policy != w.policy
            || inner.width != w.width
            || inner.parent_id != w.parent_id
            || inner.min_margin_bits != w.min_margin_bits
            || serde_json::to_string(&inner)? != self.lexical_json
        {
            return Err(
                "scope residual needs a matching canonical nonnested lexical selector".into(),
            );
        }
        let base = NativeCausalLmSpanKeySelector::new(inner)?;
        if base.id != self.lexical_selector_id {
            return Err("frozen lexical selector pin mismatch".into());
        }
        Ok(Box::new(base))
    }
}

pub(super) struct Observed<'a> {
    pub(super) complete_prefix: &'a [usize],
    pub(super) prefix: Vec<usize>,
    pub(super) header: &'a [usize],
    pub(super) keys: [Shared; 3],
    pub(super) y: usize,
}
impl Observed<'_> {
    pub(super) fn fields(&self) -> [&[usize]; 2] {
        [&self.prefix, self.header]
    }
}

fn swapped(a: &Observed<'_>, b: &Observed<'_>) -> bool {
    if a.y >= 3
        || b.y >= 3
        || a.y == b.y
        || a.keys.map(|v| (v.id, v.position, v.offsets))
            != b.keys.map(|v| (v.id, v.position, v.offsets))
        || a.complete_prefix.len() != b.complete_prefix.len()
        || a.prefix.len() != b.prefix.len()
        || a.header.len() != b.header.len()
    {
        return false;
    }
    let pre = a.complete_prefix.len() - a.prefix.len() - 1;
    if a.complete_prefix[..pre] != b.complete_prefix[..pre] {
        return false;
    }
    let mut diffs = Vec::new();
    for (side, (x, y)) in a.fields().into_iter().zip(b.fields()).enumerate() {
        for (i, (&u, &v)) in x.iter().zip(y).enumerate() {
            if u != v {
                diffs.push((side, i, u, v));
            }
        }
    }
    let &[(side, i, u, v), (other, j, t, z)] = diffs.as_slice() else {
        return false;
    };
    if side != other || (u, v) != (z, t) {
        return false;
    }
    // Each exchanged token must modify one of the two differently labelled candidates,
    // not the immediate governor, a discarded preamble, or an unrelated third key.
    let names = a.keys.map(|v| v.id);
    let owns = |candidate: usize, pos: usize| {
        let at = a.keys[candidate].offsets[side];
        pos + 1 < at && pos >= context_features::local_start(a.fields()[side], at, names)
    };
    (owns(a.y, i) && owns(b.y, j)) || (owns(a.y, j) && owns(b.y, i))
}

impl NativeCausalLmSpanKeySelector {
    /// Fit a bias-free decoder residual without modifying the supplied lexical artifact, bound head or LM.
    pub fn fit_scope_residual(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        model: &NativeCausalLm,
        site: &str,
        plan: &CausalLmSpanKeyResidualPlan,
    ) -> CausalLmResult<Self> {
        let policy = self.wire.policy;
        self.admit(head, policy)?;
        plan.admit()?;
        let p = &plan.fit;
        if self.wire.admission.is_some()
            || !self.wire.features.is_embedding()
            || self.wire.mode != Mode::Both
            || self.wire.min_margin_bits != p.min_margin.to_bits()
        {
            return Err(
                "scope fit needs the original lexical selector and unchanged margin".into(),
            );
        }
        let (_, span) = head.inventory_admission(
            model,
            site,
            1,
            NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
            policy,
        )?;
        let width = self.wire.width;
        if p.epochs * width * 6 * p.cases.len() > 128 * 1024 * 1024 {
            return Err("scope fit exceeds parameter work budget".into());
        }
        let mut observations = Vec::with_capacity(p.cases.len());
        let mut nulls = 0;
        for case in &p.cases {
            let (prefix, keys, y) = case.observe(policy, span, model.config.vocabulary)?;
            nulls += usize::from(y == 3);
            observations.push(Observed {
                complete_prefix: &case.prefix_ids,
                prefix,
                header: &case.header_ids,
                keys,
                y,
            });
        }
        if nulls == 0 || nulls == observations.len() {
            return Err("scope fit requires omission and abstention cases".into());
        }
        for &[i, j] in &plan.pairs {
            if !swapped(&observations[i], &observations[j]) {
                return Err(
                    "scope pair must exchange two local modifiers and opposite omissions".into(),
                );
            }
        }
        let targets = plan
            .set_supervision
            .as_ref()
            .map(|s| s.resolve(&observations))
            .transpose()?;
        let mut lex = Table::new(width, Feature::TokenEmbedding);
        let mut ctx = Table::new(width, Feature::LocalScopeEffect);
        let indices: Vec<_> = observations
            .iter()
            .map(|r| {
                (
                    lex.markers(&r.keys, r.fields(), span.start),
                    ctx.markers(&r.keys, r.fields(), span.start),
                    r.y,
                )
            })
            .collect();
        let feature_work = ctx.materialize(model, span.start)?;
        lex.materialize(model, span.start)?;
        let cases: Vec<_> = indices
            .into_iter()
            .map(|(keys, m, y)| fit::Example {
                lexical: self.project(&lex, keys),
                m,
                y,
            })
            .collect();
        let mut w = vec![0.; 2 * width];
        let pass = |w: &[f64]| {
            fit::full_gradient(
                &ctx,
                &cases,
                Mode::Both,
                w,
                0.,
                &plan.pairs,
                plan.pair_objective,
                targets.as_ref(),
            )
        };
        let mut initial = 0.;
        let mut first = [0.; 2];
        for step in 0..p.epochs {
            let result = pass(&w);
            if step == 0 {
                initial = result.ce;
                first = [result.bce, result.anchor_mse];
            }
            for (v, d) in w.iter_mut().zip(result.grad) {
                *v -= p.learning_rate * (d + fit::DECAY * *v);
            }
        }
        let rounded: Vec<_> = w.into_iter().map(|v| f64::from(v as f32)).collect();
        let last = pass(&rounded);
        let ce = last.ce;
        let set = targets
            .as_ref()
            .map(|s| eligibility::Stored::new(s, first, [last.bce, last.anchor_mse]));
        Self::new(Wire {
            schema: if set.is_some() {
                SET_SCHEMA
            } else {
                RESIDUAL_SCHEMA
            }
            .into(),
            set,
            parent_id: self.parent_id().into(),
            policy,
            width,
            mode: Mode::Both,
            features: Feature::LocalScopeEffect,
            min_margin_bits: self.wire.min_margin_bits,
            bias_bits: 0,
            weight_bits: rounded.into_iter().map(|v| (v as f32).to_bits()).collect(),
            transfer: None,
            admission: None,
            frozen: Some(Frozen {
                lexical_selector_id: self.id.clone(),
                lexical_json: self.to_json()?,
                pair_objective: plan.pair_objective,
                pair_count: plan.pairs.len(),
            }),
            report: fit::StoredFit {
                plan_id: format!("sha256:{:x}", Sha256::digest(serde_json::to_vec(plan)?)),
                cases: cases.len(),
                null_cases: nulls,
                updates: p.epochs,
                ce_bits: [initial, ce].map(|v| [v.to_bits() as u32, (v.to_bits() >> 32) as u32]),
                feature_work,
            },
        })
    }
}

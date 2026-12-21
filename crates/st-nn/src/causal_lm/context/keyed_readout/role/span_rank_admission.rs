//! Learn the null competitor without moving any candidate score or changing the rank margin.
use super::*;

const N: usize = 8;
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Evidence {
    Offset,
    Scores,
    Lanes,
}
impl Evidence {
    fn parse(name: &str) -> CausalLmResult<Self> {
        match name {
            "offset" => Ok(Self::Offset),
            "scores" => Ok(Self::Scores),
            "lanes" => Ok(Self::Lanes),
            _ => Err("unknown rank admission evidence".into()),
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Offset => "offset",
            Self::Scores => "scores",
            Self::Lanes => "lanes",
        }
    }
    fn active(self) -> usize {
        match self {
            Self::Offset => 0,
            Self::Scores => 2,
            Self::Lanes => N,
        }
    }
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Stored {
    source_selector_id: String,
    lexical_selector_id: String,
    plan_id: String,
    evidence: Evidence,
    bias_bits: u32,
    weight_bits: [u32; N],
    cases: usize,
    positives: usize,
    null_cases: usize,
    updates: usize,
    bce_bits: [u32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) scope_null: Option<scope_null::Stored>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CausalLmSpanRankAdmissionReport {
    pub source_selector_id: String,
    pub lexical_selector_id: String,
    pub plan_id: String,
    pub evidence: &'static str,
    pub cases: usize,
    pub actionable: usize,
    pub explicit_nulls: usize,
    pub incorrect_or_tied_winner: usize,
    pub updates: usize,
    // Widen the stored binary32 exactly for clients whose JSON number is binary64.
    pub initial_balanced_bce: f64,
    pub final_balanced_bce: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scope_null: Option<CausalLmSpanNullResidualReport>,
}
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CausalLmSpanRankAdmissionDecision {
    pub source_selector_id: String,
    pub lexical_selector_id: String,
    pub evidence: &'static str,
    pub null_score: f64,
    pub winner_vs_null: f64,
    pub winner_vs_runner_up: f64,
    pub complete_markers: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unadjusted_null_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scope_null_logit_shift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scope_null_features: Option<Vec<f64>>,
}

fn squash(x: f64) -> f64 {
    x / (1. + x.abs())
}
fn features(scores: [f64; 3], lanes: [[f64; 2]; 3], required: f64) -> [f64; N] {
    let (j, second) = leader(scores);
    let gap = scores[j] - second;
    let mut x = [0.; N];
    x[0] = squash(scores[j]);
    x[1] = squash(gap);
    if gap == 0. {
        return x;
    } // No winner-specific feature can depend on an arbitrary tie order.
    let mut rel = [0.; 2];
    let mut range = [0.; 2];
    for l in 0..2 {
        let low = lanes.iter().map(|r| r[l]).fold(f64::INFINITY, f64::min);
        let high = lanes.iter().map(|r| r[l]).fold(f64::NEG_INFINITY, f64::max);
        range[l] = high - low;
        rel[l] = ((lanes[j][l] - low) - (high - lanes[j][l])) / (range[l] + required / 4.);
    }
    x[2] = rel[0].min(rel[1]);
    x[3] = rel[0].max(rel[1]);
    x[4] = squash(lanes[j][0]);
    x[5] = squash(lanes[j][1]);
    x[6] = squash(range[0].min(range[1]));
    x[7] = rel[0] * rel[1];
    x
}
fn shift(x: &[f64; N], w: &[f64; N], b: f64, mode: Evidence) -> f64 {
    b + x
        .iter()
        .zip(w)
        .take(mode.active())
        .map(|(a, w)| a * w)
        .sum::<f64>()
}

struct Row {
    top: f64,
    x: [f64; N],
    good: bool,
}
fn batch(
    rows: &[Row],
    positive: usize,
    w: &[f64; N],
    b: f64,
    mode: Evidence,
) -> (f64, [f64; N], f64) {
    let mut loss = 0.;
    let mut dw = [0.; N];
    let mut db = 0.;
    for r in rows {
        let z = r.top + shift(&r.x, w, b, mode);
        let sign = if r.good { 1. } else { -1. };
        let err = -sign * z;
        let mass = 0.5
            / (if r.good {
                positive
            } else {
                rows.len() - positive
            }) as f64;
        loss += mass * (err.max(0.) + libm::log1p(libm::exp(-err.abs())));
        let p = if err >= 0. {
            1. / (1. + libm::exp(-err))
        } else {
            let q = libm::exp(err);
            q / (1. + q)
        };
        let d = -mass * sign * p;
        db += d;
        for (v, x) in dw.iter_mut().zip(r.x).take(mode.active()) {
            *v += d * x;
        }
    }
    (loss, dw, db)
}

impl Stored {
    pub(super) fn validate(&self, s: &NativeCausalLmSpanKeySelector) -> CausalLmResult<()> {
        let mut original = s.wire.clone();
        original.admission = None;
        original.support = None;
        original.schema = original.rank_schema().into();
        let source = format!(
            "sha256:{:x}",
            Sha256::digest(serde_json::to_vec(&original)?)
        );
        let lex = s.lexical_for_admission()?;
        let lex_id = if std::ptr::eq(lex, s) {
            source.as_str()
        } else {
            lex.selector_id()
        };
        if source != self.source_selector_id
            || lex_id != self.lexical_selector_id
            || !valid_id(&self.plan_id)
            || !(2..=128).contains(&self.cases)
            || !(1..self.cases).contains(&self.null_cases)
            || self.positives == 0
            || self.positives > self.cases - self.null_cases
            || !(1..=128).contains(&self.updates)
            || !(f32::from_bits(self.bias_bits).abs() <= 1024.)
            || !self.weight_bits.iter().enumerate().all(|(j, &v)| {
                f32::from_bits(v).abs() <= 1024. && (j < self.evidence.active() || v == 0)
            })
            || !self.bce_bits.iter().all(|&v| {
                let x = f32::from_bits(v);
                x.is_finite() && x >= 0.
            })
        {
            return Err("invalid rank admission contract or frozen source pin".into());
        }
        if let Some(n) = &self.scope_null {
            n.validate(s)?;
        }
        Ok(())
    }
    fn report(&self) -> CausalLmSpanRankAdmissionReport {
        CausalLmSpanRankAdmissionReport {
            source_selector_id: self.source_selector_id.clone(),
            lexical_selector_id: self.lexical_selector_id.clone(),
            plan_id: self.plan_id.clone(),
            evidence: self.evidence.name(),
            cases: self.cases,
            actionable: self.positives,
            explicit_nulls: self.null_cases,
            incorrect_or_tied_winner: self.cases - self.null_cases - self.positives,
            updates: self.updates,
            initial_balanced_bce: f64::from(f32::from_bits(self.bce_bits[0])),
            final_balanced_bce: f64::from(f32::from_bits(self.bce_bits[1])),
            scope_null: self.scope_null.as_ref().map(scope_null::Stored::report),
        }
    }
    fn null_score(&self, scores: [f64; 3], lanes: [[f64; 2]; 3], margin: f64) -> f64 {
        let x = features(scores, lanes, margin);
        let w = self.weight_bits.map(|v| f64::from(f32::from_bits(v)));
        -shift(
            &x,
            &w,
            f64::from(f32::from_bits(self.bias_bits)),
            self.evidence,
        )
    }
    /// Lanes and weights are fixed. Only the top score and its lead vary inside a winner region.
    pub(super) fn null_vjp(
        &self,
        scores: [f64; 3],
        lanes: [[f64; 2]; 3],
        margin: f64,
    ) -> (f64, [f64; 3]) {
        let null = self.null_score(scores, lanes, margin);
        if self.evidence == Evidence::Offset {
            return (null, [0.; 3]);
        }
        let (j, runner) = leader(scores);
        let (top, dt) = decision_margin::extrema(scores, None);
        let slope = |idx: usize, x: f64| {
            -f64::from(f32::from_bits(self.weight_bits[idx])) / ((1. + x.abs()) * (1. + x.abs()))
        };
        let a = slope(0, top);
        if top == runner {
            return (null, dt.map(|d| d * a));
        }
        let (_, dr) = decision_margin::extrema(scores, Some(j));
        let b = slope(1, top - runner);
        (
            null,
            std::array::from_fn(|i| a * dt[i] + b * (dt[i] - dr[i])),
        )
    }
    pub(super) fn decision(
        &self,
        scores: [f64; 3],
        lanes: [[f64; 2]; 3],
        margin: f64,
        complete_markers: bool,
    ) -> CausalLmSpanRankAdmissionDecision {
        let (best, second) = leader(scores);
        let null_score = self.null_score(scores, lanes, margin);
        CausalLmSpanRankAdmissionDecision {
            source_selector_id: self.source_selector_id.clone(),
            lexical_selector_id: self.lexical_selector_id.clone(),
            evidence: self.evidence.name(),
            null_score,
            winner_vs_null: scores[best] - null_score,
            winner_vs_runner_up: scores[best] - second,
            complete_markers,
            unadjusted_null_score: None,
            scope_null_logit_shift: None,
            scope_null_features: None,
        }
    }
}
impl NativeCausalLmSpanKeySelector {
    fn lexical_for_admission(&self) -> CausalLmResult<&Self> {
        if self.wire.mode != Mode::Both {
            return Err("rank admission requires both lexical lanes".into());
        }
        let lex = if self.wire.features.is_embedding() {
            self
        } else if self.wire.set.is_some() {
            self.transfer_base
                .as_deref()
                .or(self.base.as_deref())
                .ok_or("missing frozen lexical ranker")?
        } else {
            return Err("unsupported rank source for admission".into());
        };
        if !lex.wire.features.is_embedding() || lex.wire.mode != Mode::Both {
            return Err("rank admission needs the pinned two-lane embedding geometry".into());
        }
        Ok(lex)
    }
    pub fn rank_admission_report(&self) -> Option<CausalLmSpanRankAdmissionReport> {
        self.wire.admission.as_ref().map(Stored::report)
    }
    fn attach_admission(&self, mut gate: Stored) -> CausalLmResult<Self> {
        if self.wire.admission.is_some()
            || self.lexical_for_admission()?.selector_id() != gate.lexical_selector_id
        {
            return Err("nested or mismatched rank admission source".into());
        }
        gate.source_selector_id = self.id.clone();
        let mut w = self.wire.clone();
        w.schema = w.admission_schema().into();
        w.admission = Some(gate);
        Self::new(w)
    }
    /// Reuse a gate fitted on the exact same lexical ranker. A scoped singleton policy
    /// may only veto its decision; neither the candidate ranks nor the null score are refitted.
    pub fn with_rank_admission(&self, trained: &Self) -> CausalLmResult<Self> {
        if !trained.wire.features.is_embedding() {
            return Err("provide the original fitted lexical admission".into());
        }
        self.attach_admission(
            trained
                .wire
                .admission
                .clone()
                .ok_or("rank admission not fitted")?,
        )
    }
    /// Fit class-balanced binary CE on declaration-only supervision. The unique correctly ranked
    /// exclusion is positive; explicit abstentions, incorrect winners and ties are negatives.
    pub fn fit_rank_admission(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        model: &NativeCausalLm,
        site: &str,
        plan: &CausalLmSpanKeyFitPlan,
        evidence: &str,
    ) -> CausalLmResult<Self> {
        let mode = Evidence::parse(evidence)?;
        plan.controls()?;
        if self.wire.schema != SCHEMA
            || self.wire.mode != Mode::Both
            || plan.mode != Mode::Both
            || !plan.features.is_embedding()
            || plan.min_margin.to_bits() != self.wire.min_margin_bits
            || !(2..=128).contains(&plan.cases.len())
        {
            return Err(
                "rank admission requires unchanged two-lane lexical scores and margin".into(),
            );
        }
        let policy = self.wire.policy;
        self.admit(head, policy)?;
        let (_, span) = head.inventory_admission(
            model,
            site,
            1,
            NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
            policy,
        )?;
        let mut table = Table::new(self.wire.width, Feature::TokenEmbedding);
        let mut maps = Vec::with_capacity(plan.cases.len());
        for case in &plan.cases {
            let (prefix, keys, y) = case.observe(policy, span, model.config.vocabulary)?;
            let m = table.markers(&keys, [&prefix, &case.header_ids], span.start);
            if m.iter().flatten().any(|&v| v == 0) {
                return Err("admission fit needs complete governor evidence".into());
            }
            maps.push((m, y));
        }
        table.materialize(model, span.start)?;
        let null_cases = maps.iter().filter(|(_, y)| *y == 3).count();
        let rows: Vec<_> = maps
            .into_iter()
            .map(|(m, y)| {
                let (scores, lanes) = self.projections(&table, m);
                let (j, r) = leader(scores);
                Row {
                    top: scores[j],
                    x: features(scores, lanes, f64::from(plan.min_margin)),
                    good: j == y && scores[j] > r,
                }
            })
            .collect();
        let positives = rows.iter().filter(|r| r.good).count();
        if positives == 0 || null_cases == 0 {
            return Err("rank admission needs actionable and explicit null declarations".into());
        }
        let (mut w, mut b) = ([0.; N], 0.);
        let mut initial = 0.;
        for i in 0..plan.epochs {
            let (loss, dw, db) = batch(&rows, positives, &w, b, mode);
            if i == 0 {
                initial = loss;
            }
            for j in 0..mode.active() {
                w[j] -= plan.learning_rate * (dw[j] + fit::DECAY * w[j]);
            }
            b -= plan.learning_rate * db;
        }
        w = w.map(|v| f64::from(v as f32));
        b = f64::from(b as f32);
        let (last, _, _) = batch(&rows, positives, &w, b, mode);
        let plan_id = format!(
            "sha256:{:x}",
            Sha256::digest(serde_json::to_vec(&(
                ADMISSION_SCHEMA,
                self.selector_id(),
                mode,
                plan
            ))?)
        );
        self.attach_admission(Stored {
            scope_null: None,
            source_selector_id: self.id.clone(),
            lexical_selector_id: self.id.clone(),
            plan_id,
            evidence: mode,
            bias_bits: (b as f32).to_bits(),
            weight_bits: w.map(|v| (v as f32).to_bits()),
            cases: rows.len(),
            positives,
            null_cases,
            updates: plan.epochs,
            bce_bits: [initial, last].map(|v| (v as f32).to_bits()),
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_margin_heads_match_dense_and_score_space_differences() {
        let mut gate = Stored {
            scope_null: None,
            source_selector_id: String::new(),
            lexical_selector_id: String::new(),
            plan_id: String::new(),
            evidence: Evidence::Lanes,
            bias_bits: 0.2f32.to_bits(),
            weight_bits: [0.4f32, -0.3, 0.27, -0.2, 0.1, 0.2, 0.1, -0.1].map(f32::to_bits),
            cases: 4,
            positives: 2,
            null_cases: 2,
            updates: 1,
            bce_bits: [0; 2],
        };
        let lanes = [[0.5, -0.3], [0.2, 0.4], [-0.1, -0.8]];
        for mode in [Evidence::Offset, Evidence::Scores, Evidence::Lanes] {
            gate.evidence = mode;
            for y in [0, 2, 3] {
                let at = |z| {
                    let (null, dn) = gate.null_vjp(z, lanes, 0.75);
                    decision_margin::row(z, y, 0.75, null, dn)
                };
                let z = [0.8, 0.1, -0.3];
                let (_, g) = at(z);
                for (k, grad) in g.iter().enumerate() {
                    for i in 0..3 {
                        let measure = |d: f64| {
                            let mut zz = z;
                            zz[i] += d;
                            at(zz).0[k]
                        };
                        assert!(((measure(1e-5) - measure(-1e-5)) / 2e-5 - grad[i]).abs() < 1e-8);
                    }
                }
            }
        }
        let z = [1., 1., 0.];
        let (_, dn) = gate.null_vjp(z, lanes, 0.75);
        assert_eq!(dn[0], dn[1]);
        let mut t = Table::new(2, Feature::LocalScopeEffect);
        t.rows
            .extend([vec![1., -0.2], vec![-0.3, 0.5], vec![0.1, 0.7]]);
        let c = std::array::from_fn::<_, 4, _>(|i| fit::Example {
            lexical: [0.25, -0.5, 0.7],
            m: [[1, 2], [3, 2], [2, 1]],
            y: [1, 3, 3, 3][i],
        });
        let lane_rows = [lanes; 4];
        let aux = decision_margin::Batch {
            gate: &gate,
            lanes: &lane_rows,
            required: 0.75,
            positives: 1,
        };
        let pass = |w: &[f64], b| {
            fit::grouped_gradient(
                &t,
                &c,
                Mode::Both,
                w,
                b,
                &[],
                residual::Objective::None,
                None,
                &[],
                &fit::Auxiliary {
                    decision: Some(&aux),
                    ..Default::default()
                },
            )
        };
        let w = [0.4, -0.1, 0.2, 0.3];
        let b = 0.15;
        let v = pass(&w, b);
        assert!(v.margins.iter().all(|v| *v > 0.));
        for j in 0..5 {
            let measure = |d: f64| {
                let mut w = w;
                let mut b = b;
                if j == 4 {
                    b += d
                } else {
                    w[j] += d
                }
                let p = pass(&w, b);
                p.ce + p.margins.iter().sum::<f64>()
            };
            let expected = if j == 4 { v.db } else { v.grad[j] };
            assert!(((measure(1e-5) - measure(-1e-5)) / 2e-5 - expected).abs() < 1e-8);
        }
    }
    #[test]
    fn report_json_and_value_expose_the_same_stored_loss() {
        let init = 0.6184724_f32;
        let last = 0.61498225_f32;
        let stored = Stored {
            scope_null: None,
            source_selector_id: String::new(),
            lexical_selector_id: String::new(),
            plan_id: String::new(),
            evidence: Evidence::Offset,
            bias_bits: 0,
            weight_bits: [0; N],
            cases: 4,
            positives: 1,
            null_cases: 2,
            updates: 1,
            bce_bits: [init.to_bits(), last.to_bits()],
        };
        let report = stored.report();
        let value = serde_json::to_value(&report).unwrap();
        let serialized = serde_json::to_string(&report).unwrap();
        for (name, v) in [("initial_balanced_bce", init), ("final_balanced_bce", last)] {
            let exact = f64::from(v);
            assert_eq!(value[name].as_f64(), Some(exact));
            assert!(serialized.contains(&format!(
                "\"{name}\":{}",
                serde_json::to_string(&exact).unwrap()
            )));
        }
    }
    #[test]
    fn geometry_distinguishes_conjunctions_with_identical_totals() {
        let s = [1., 0., -1.];
        let joint = [[0.5, 0.5], [0., 0.], [-0.5, -0.5]];
        let crossed = [[2., -1.], [-2., 2.], [0., -1.]];
        let f = features(s, joint, 0.75);
        let g = features(s, crossed, 0.75);
        assert_eq!(f[..2], g[..2]);
        assert!(f[2] > 0. && g[2] < 0.);
        assert_eq!(
            features([s[2], s[0], s[1]], [joint[2], joint[0], joint[1]], 0.75),
            f
        );
        assert_eq!(features([1., 1., 0.], joint, 0.75)[2..], [0.; 6]);
        assert_eq!(choose_against([-2., -2.1, -4.], -10., 0.75).1, None);
        assert_eq!(choose_against([-2., -3., -4.], -2.75, 0.75).1, Some(0));
    }
    #[test]
    fn balanced_loss_gradient_includes_the_frozen_winner_offset() {
        let rows = [
            Row {
                top: -0.9,
                x: [0.3; N],
                good: true,
            },
            Row {
                top: 0.4,
                x: [-0.2; N],
                good: false,
            },
            Row {
                top: 3.,
                x: [0.1; N],
                good: false,
            },
        ];
        let w = [0.15; N];
        let b = -0.2;
        let eps = 1e-5;
        for mode in [Evidence::Offset, Evidence::Scores, Evidence::Lanes] {
            let (_, dw, db) = batch(&rows, 1, &w, b, mode);
            for j in 0..N {
                let f = |d: f64| {
                    let mut p = w;
                    p[j] += d;
                    batch(&rows, 1, &p, b, mode).0
                };
                assert!(((f(eps) - f(-eps)) / (2. * eps) - dw[j]).abs() < 1e-8);
            }
            let f = |d: f64| batch(&rows, 1, &w, b + d, mode).0;
            assert!(((f(eps) - f(-eps)) / (2. * eps) - db).abs() < 1e-8);
        }
    }
}

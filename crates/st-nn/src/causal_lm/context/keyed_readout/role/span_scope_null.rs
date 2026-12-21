//! Fit a correction to the null competitor, never to the three frozen candidate scores.
use super::*;

const D: usize = 10;
#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Evidence {
    Offset,
    Scores,
    ScopeScores,
    ScopeGeometry,
}
impl Evidence {
    fn parse(s: &str) -> CausalLmResult<Self> {
        match s {
            "offset" => Ok(Self::Offset),
            "scores" => Ok(Self::Scores),
            "scope_scores" => Ok(Self::ScopeScores),
            "scope_geometry" => Ok(Self::ScopeGeometry),
            _ => Err("unknown scope null evidence".into()),
        }
    }
    fn size(self) -> usize {
        match self {
            Self::Offset => 0,
            Self::Scores => 2,
            Self::ScopeScores => 4,
            Self::ScopeGeometry => D,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Offset => "offset",
            Self::Scores => "scores",
            Self::ScopeScores => "scope_scores",
            Self::ScopeGeometry => "scope_geometry",
        }
    }
}
fn squash(x: f64) -> f64 {
    x / (1. + x.abs())
}
pub(super) struct Observation {
    logit: f64,
    x: [f64; D],
}
impl Observation {
    pub(super) fn read(
        scores: [f64; 3],
        margin: f64,
        scoped: bool,
        residual: &CausalLmSpanResidualDecision,
        gate: &CausalLmSpanRankAdmissionDecision,
        t: &Table,
        m: [[usize; 2]; 3],
        geometry: bool,
    ) -> Option<Self> {
        let (w, r) = leader(scores);
        let gap = scores[w] - r;
        if !scoped || !gate.complete_markers || gap < margin {
            return None;
        }
        let polar = residual.polar_multipliers?;
        let other = [(w + 1) % 3, (w + 2) % 3];
        let [u, v] = other;
        let logit = (scores[w] - gate.null_score) - margin;
        let c = residual.corrections;
        let mut x = [0.; D];
        x[0] = squash(logit);
        x[1] = squash(gap - margin);
        x[2] = squash(c[w]);
        x[3] = squash(c[w] - 0.5 * (c[u] + c[v]));
        if geometry {
            for l in 0..2 {
                let (mut energy, mut separation) = (0., 0.);
                for ((&a, &b), &c) in t.rows[m[w][l]]
                    .iter()
                    .zip(&t.rows[m[u][l]])
                    .zip(&t.rows[m[v][l]])
                {
                    let (a, b, c) = (f64::from(a), f64::from(b), f64::from(c));
                    energy += a * a - 0.5 * (b * b + c * c);
                    separation += (a - b) * (a - c);
                }
                x[4 + l] = squash(energy);
                x[6 + l] = squash(separation);
                x[8 + l] = squash(polar[w][l] - 0.5 * (polar[u][l] + polar[v][l]));
            }
        }
        Some(Self { logit, x })
    }
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Stored {
    base_gate_id: String,
    plan_id: String,
    evidence: Evidence,
    bias: u32,
    weights: [u32; D],
    cases: usize,
    reachable: usize,
    actionable: usize,
    updates: usize,
    loss: [u32; 2],
}
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CausalLmSpanNullResidualReport {
    pub base_gate_id: String,
    pub plan_id: String,
    pub evidence: &'static str,
    pub cases: usize,
    pub reachable: usize,
    pub actionable: usize,
    pub updates: usize,
    pub initial_balanced_bce: f64,
    pub final_balanced_bce: f64,
}
fn shift(o: &Observation, w: &[f64; D], b: f64, e: Evidence) -> f64 {
    b + w
        .iter()
        .zip(o.x)
        .take(e.size())
        .map(|(a, x)| a * x)
        .sum::<f64>()
}
fn batch(
    rows: &[(Observation, bool)],
    pos: usize,
    w: &[f64; D],
    b: f64,
    e: Evidence,
) -> (f64, [f64; D], f64) {
    let mut loss = 0.;
    let mut dw = [0.; D];
    let mut db = 0.;
    for (o, good) in rows {
        let sign = if *good { -1. } else { 1. };
        let mass = 0.5 / (if *good { pos } else { rows.len() - pos }) as f64;
        let (l, p) = decision_margin::logistic(sign * (o.logit + shift(o, w, b, e)));
        loss += mass * l;
        let d = mass * sign * p;
        db += d;
        for (g, x) in dw.iter_mut().zip(o.x).take(e.size()) {
            *g += d * x;
        }
    }
    (loss, dw, db)
}
impl Stored {
    pub(super) fn geometry(&self) -> bool {
        self.evidence == Evidence::ScopeGeometry
    }
    pub(super) fn apply(
        &self,
        o: &Observation,
        scores: [f64; 3],
        gate: &mut CausalLmSpanRankAdmissionDecision,
    ) {
        let delta = shift(
            o,
            &self.weights.map(|x| f64::from(f32::from_bits(x))),
            f64::from(f32::from_bits(self.bias)),
            self.evidence,
        );
        gate.unadjusted_null_score = Some(gate.null_score);
        gate.scope_null_logit_shift = Some(delta);
        gate.scope_null_features = Some(o.x[..self.evidence.size()].to_vec());
        if delta != 0. {
            gate.null_score -= delta;
            gate.winner_vs_null = scores[leader(scores).0] - gate.null_score;
        }
    }
    pub(super) fn validate(&self, s: &NativeCausalLmSpanKeySelector) -> CausalLmResult<()> {
        if !s
            .wire
            .set
            .as_ref()
            .is_some_and(eligibility::Stored::gap_only)
            || s.wire.report.polar_frame.is_none()
            || !valid_id(&self.base_gate_id)
            || !valid_id(&self.plan_id)
            || !(2..=128).contains(&self.cases)
            || !(2..=self.cases).contains(&self.reachable)
            || !(1..self.reachable).contains(&self.actionable)
            || !(1..=128).contains(&self.updates)
            || !(f32::from_bits(self.bias).abs() <= 1024.)
            || !self.weights.iter().enumerate().all(|(i, &w)| {
                f32::from_bits(w).abs() <= 1024. && (i < self.evidence.size() || w == 0)
            })
            || !self
                .loss
                .iter()
                .all(|&b| f32::from_bits(b).is_finite() && !f32::from_bits(b).is_sign_negative())
        {
            return Err("invalid scope null residual controls".into());
        }
        let mut original = s.wire.clone();
        original
            .admission
            .as_mut()
            .ok_or("missing frozen gate")?
            .scope_null = None;
        original.schema = original.admission_schema().into();
        if format!(
            "sha256:{:x}",
            Sha256::digest(serde_json::to_vec(&original)?)
        ) != self.base_gate_id
        {
            return Err("scope null base gate mismatch".into());
        }
        Ok(())
    }
    pub(super) fn report(&self) -> CausalLmSpanNullResidualReport {
        CausalLmSpanNullResidualReport {
            base_gate_id: self.base_gate_id.clone(),
            plan_id: self.plan_id.clone(),
            evidence: self.evidence.name(),
            cases: self.cases,
            reachable: self.reachable,
            actionable: self.actionable,
            updates: self.updates,
            initial_balanced_bce: f64::from(f32::from_bits(self.loss[0])),
            final_balanced_bce: f64::from(f32::from_bits(self.loss[1])),
        }
    }
}
impl NativeCausalLmSpanKeySelector {
    /// Fit only a null-logit correction around this exact gated selector on scoped rows that can clear the rival.
    pub fn fit_scope_null_residual(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        model: &NativeCausalLm,
        site: &str,
        plan: &CausalLmSpanKeyFitPlan,
        evidence: &str,
    ) -> CausalLmResult<Self> {
        let evidence = Evidence::parse(evidence)?;
        if self.wire.support.is_some() {
            return Err("fit the unmodified rank gate, not a supported selector".into());
        }
        plan.controls()?;
        if !self
            .wire
            .admission
            .as_ref()
            .is_some_and(|g| g.scope_null.is_none())
            || !self
                .wire
                .set
                .as_ref()
                .is_some_and(eligibility::Stored::gap_only)
            || self.wire.report.polar_frame.is_none()
            || plan.mode != Mode::Both
            || !plan.features.is_embedding()
            || plan.min_margin.to_bits() != self.wire.min_margin_bits
            || !(2..=128).contains(&plan.cases.len())
        {
            return Err(
                "scope null fit requires the unchanged gap-only polarized rank gate and margin"
                    .into(),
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
        let mut total = CausalLmSpanMarkerWork::default();
        let mut prepared = Vec::with_capacity(plan.cases.len());
        for case in &plan.cases {
            let (prefix, c, y) = case.observe(policy, span, model.config.vocabulary)?;
            self.preflight_projection(
                model,
                &c,
                [&prefix, &case.header_ids],
                span.start,
                &mut total,
            )?;
            prepared.push((case, prefix, c, y));
        }
        let mut rows = Vec::new();
        for (case, prefix, c, y) in prepared {
            let (s, obs) = self.decide_inner(
                model,
                &c,
                [&prefix, &case.header_ids],
                span.start,
                None,
                (Coordinates::Served, |_, _| ()),
                Some(evidence == Evidence::ScopeGeometry),
            )?;
            if let Some(o) = obs {
                rows.push((o, leader(s.scores).0 == y));
            }
        }
        let pos = rows.iter().filter(|r| r.1).count();
        if pos == 0 || pos == rows.len() {
            return Err("scope null fit needs both actionable and unsafe reachable rows".into());
        }
        let (mut w, mut b) = ([0.; D], 0.);
        let mut first = 0.;
        for step in 0..plan.epochs {
            let (l, dw, db) = batch(&rows, pos, &w, b, evidence);
            if step == 0 {
                first = l;
            }
            for k in 0..evidence.size() {
                w[k] -= plan.learning_rate * (dw[k] + fit::DECAY * w[k]);
            }
            b -= plan.learning_rate * db;
        }
        w = w.map(|v| f64::from(v as f32));
        b = f64::from(b as f32);
        let last = batch(&rows, pos, &w, b, evidence).0;
        let data = Stored {
            base_gate_id: self.id.clone(),
            plan_id: format!(
                "sha256:{:x}",
                Sha256::digest(serde_json::to_vec(&(
                    SCOPE_NULL_SCHEMA,
                    &self.id,
                    evidence,
                    plan
                ))?)
            ),
            evidence,
            bias: (b as f32).to_bits(),
            weights: w.map(|v| (v as f32).to_bits()),
            cases: plan.cases.len(),
            reachable: rows.len(),
            actionable: pos,
            updates: plan.epochs,
            loss: [first, last].map(|x| (x as f32).to_bits()),
        };
        let mut wire = self.wire.clone();
        wire.admission
            .as_mut()
            .ok_or("missing frozen gate")?
            .scope_null = Some(data);
        wire.schema = SCOPE_NULL_SCHEMA.into();
        Self::new(wire)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn geometry_is_permutation_invariant_and_inactive_on_unreachable_or_bare_rows() {
        let mut t = Table::new(2, Feature::LocalPolarizedCarrier);
        t.rows.extend([vec![1., 0.], vec![0., 2.], vec![-1., 0.]]);
        let m = [[1, 0], [2, 0], [3, 0]];
        let z = [2., 0.1, -0.2];
        let p = [[0.6, 0.], [-0.1, 0.], [0.3, 0.]];
        let mut res = CausalLmSpanResidualDecision {
            lexical_selector_id: String::new(),
            lexical_scores: [0.; 3],
            corrections: z,
            anchor_corrections: None,
            learned_corrections: None,
            polar_multipliers: Some(p),
            source_scope_selector_id: None,
            lexical_feature_work: None,
        };
        let mut g = CausalLmSpanRankAdmissionDecision {
            source_selector_id: String::new(),
            lexical_selector_id: String::new(),
            evidence: "lanes",
            null_score: 1.5,
            winner_vs_null: 0.5,
            winner_vs_runner_up: 1.9,
            complete_markers: true,
            unadjusted_null_score: None,
            scope_null_logit_shift: None,
            scope_null_features: None,
        };
        let a = Observation::read(z, 0.75, true, &res, &g, &t, m, true).unwrap();
        assert_eq!(a.x[4], squash(-1.5));
        assert_eq!(a.x[6], squash(2.));
        assert!(Observation::read(z, 0.75, false, &res, &g, &t, m, true).is_none());
        assert!(Observation::read([1., 1., 0.], 0.75, true, &res, &g, &t, m, true).is_none());
        let perm = [2, 1, 0];
        res.corrections = perm.map(|i| z[i]);
        res.polar_multipliers = Some(perm.map(|i| p[i]));
        let b = Observation::read(
            res.corrections,
            0.75,
            true,
            &res,
            &g,
            &t,
            perm.map(|i| m[i]),
            true,
        )
        .unwrap();
        assert_eq!(a.x, b.x);
        g.complete_markers = false;
        assert!(Observation::read(z, 0.75, true, &res, &g, &t, m, true).is_none());
    }
    #[test]
    fn null_logit_gradient_is_balanced_and_respects_enabled_coordinates() {
        let rows = vec![
            (
                Observation {
                    logit: -0.8,
                    x: [0.2; D],
                },
                true,
            ),
            (
                Observation {
                    logit: 0.4,
                    x: [-0.7; D],
                },
                false,
            ),
            (
                Observation {
                    logit: 0.2,
                    x: [0.4; D],
                },
                false,
            ),
        ];
        for mode in [
            Evidence::Offset,
            Evidence::Scores,
            Evidence::ScopeScores,
            Evidence::ScopeGeometry,
        ] {
            let w = [0.3; D];
            let b = 0.02;
            let (_, g, db) = batch(&rows, 1, &w, b, mode);
            for i in 0..=D {
                let f = |d| {
                    let mut v = w;
                    let mut bias = b;
                    if i == D {
                        bias += d
                    } else {
                        v[i] += d
                    };
                    batch(&rows, 1, &v, bias, mode).0
                };
                assert!(
                    ((f(1e-5) - f(-1e-5)) / 2e-5 - if i == D { db } else { g[i] }).abs() < 1e-9
                );
            }
        }
    }
}

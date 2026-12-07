//! Fixed-radius candidates with a measured floor on the probability of either observed value.
use super::*;
use st_tensor::classification::{DeclaredRivalRow, DeclaredSetComponent};

#[derive(Debug, Clone, Copy, Serialize)]
pub struct CausalLmSuffixMassMetric {
    pub mean_set_nll: f64,
    pub mean_set_probability: f64,
}
#[derive(Debug, Serialize)]
pub struct CausalLmSuffixMassProbe {
    pub kind: &'static str,
    pub artifact_id: String,
    pub weight_bits: Vec<u32>,
    pub distance: f64,
    pub ce: f64,
    pub objective: f64,
    pub mass: CausalLmSuffixMassMetric,
    pub feasible: bool,
}
#[derive(Debug, Serialize)]
pub struct CausalLmSuffixMassGuardReport {
    pub before: CausalLmSuffixMassMetric,
    /// Ascent on mean log set mass, using the direct coverage VJP (not full minus conditional).
    pub log_mass_gradient: Vec<f64>,
    pub reference_cosine: Option<f64>,
    /// Reference first. Identical stored endpoints are measured only once.
    pub probes: Vec<CausalLmSuffixMassProbe>,
    pub selected: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search: Option<CausalLmSuffixMassSearchReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trajectory: Option<CausalLmSuffixCeFloor>,
}

pub(super) struct MassRows<'a> {
    spec: &'a key_swap::PairSpec,
    count: usize,
    nll: Sum,
    probability: Sum,
    gradient: [Sum; 8],
}
impl<'a> MassRows<'a> {
    pub(super) fn new(spec: &'a key_swap::PairSpec) -> Self {
        Self {
            spec,
            count: 0,
            nll: Sum::default(),
            probability: Sum::default(),
            gradient: [Sum::default(); 8],
        }
    }
    pub(super) fn observe(
        &mut self,
        z: &Tensor,
        target: usize,
        credit: Option<(
            &NativeCausalLmBoundRoleReadout,
            StoredSuffixReadout,
            &[Vec<f64>; 4],
        )>,
    ) -> CausalLmResult<()> {
        let &[a, b] = self
            .spec
            .values
            .get(self.count / 2)
            .ok_or("extra guard row")?;
        let rival = if target == a {
            b
        } else if target == b {
            a
        } else {
            return Err("guard target outside observed values".into());
        };
        let labels = [i64::try_from(target)?];
        let plan = [DeclaredRivalRow {
            position: 0,
            target,
            rivals: vec![rival],
        }];
        let loss = if let Some((v, slot, axes)) = credit {
            let (loss, seed) =
                z.declared_set_nll_gradient(&labels, &plan, DeclaredSetComponent::Coverage)?;
            let hidden = v.layout().0.head_pullback(&seed)?;
            let signal = slot.modulation.map(|m| m.signal.value(v)).transpose()?;
            for (i, axis) in axes.iter().enumerate() {
                let g = -dot(axis, hidden.data().iter().copied().map(f64::from));
                self.gradient[i].add(g);
                if let Some(s) = signal {
                    self.gradient[i + 4].add(s * g);
                }
            }
            loss
        } else {
            z.declared_set_nll(&labels, &plan)?
        };
        self.nll.add(loss.coverage_nll);
        self.probability.add((-loss.coverage_nll).exp());
        self.count += 1;
        Ok(())
    }
    pub(super) fn finish(self, n: usize) -> CausalLmResult<(CausalLmSuffixMassMetric, Vec<f64>)> {
        if self.count != 2 * self.spec.values.len() || self.count == 0 {
            return Err("incomplete guard batch".into());
        }
        let count = self.count as u64;
        let score = CausalLmSuffixMassMetric {
            mean_set_nll: self.nll.mean(count),
            mean_set_probability: self.probability.mean(count),
        };
        let grad = self.gradient[..n]
            .iter()
            .map(|s| s.mean(count))
            .collect::<Vec<_>>();
        if !score.mean_set_nll.is_finite()
            || score.mean_set_nll < 0.
            || !(0.0..=1.0).contains(&score.mean_set_probability)
            || grad.iter().any(|x| !x.is_finite())
        {
            return Err("nonfinite value-set statistic or pullback".into());
        }
        Ok((score, grad))
    }
}

fn unit(x: &[f64]) -> Option<Vec<f64>> {
    let n = norm(x.iter().copied());
    (n > 0. && n.is_finite()).then(|| x.iter().map(|v| v / n).collect())
}
fn cosine(x: &[f64], y: &[f64]) -> f64 {
    dot(x, y.iter().copied()).clamp(-1., 1.)
}
fn tangent(x: &[f64], axis: &[f64]) -> Option<Vec<f64>> {
    let c = cosine(x, axis);
    let t = x
        .iter()
        .zip(axis)
        .map(|(&u, &v)| (-c).mul_add(v, u))
        .collect::<Vec<_>>();
    (norm(t.iter().copied()) > f64::EPSILON.sqrt())
        .then(|| unit(&t))
        .flatten()
}
fn constrained(wanted: &[f64], reference: &[f64], axis: &[f64], c: f64) -> Vec<f64> {
    if cosine(wanted, axis) >= c {
        return wanted.to_vec();
    }
    let Some(t) = tangent(wanted, axis).or_else(|| tangent(reference, axis)) else {
        return axis.to_vec();
    };
    let s = ((1. - c) * (1. + c)).max(0.).sqrt();
    axis.iter()
        .zip(t)
        .map(|(&a, b)| c.mul_add(a, s * b))
        .collect()
}

fn mass_safe(
    before: CausalLmSuffixMassMetric,
    reference: CausalLmSuffixMassMetric,
    trial: CausalLmSuffixMassMetric,
) -> bool {
    trial.mean_set_nll <= before.mean_set_nll.min(reference.mean_set_nll)
        && trial.mean_set_probability
            >= before
                .mean_set_probability
                .max(reference.mean_set_probability)
}
fn admissible(
    before: CausalLmSuffixMassMetric,
    reference: &CausalLmSuffixMassProbe,
    trial: &CausalLmSuffixMassProbe,
    ce: f64,
    objective: f64,
) -> bool {
    reference.ce < ce
        && trial.distance > 0.
        && trial.ce < ce
        && trial.objective < objective
        && mass_safe(before, reference.mass, trial.mass)
}

impl NativeCausalLmBoundRoleArtifact {
    pub(super) fn frontier_trial(
        &self,
        slot: StoredSuffixReadout,
        step: &[f32],
    ) -> CausalLmResult<Self> {
        let mut p = self.payload.clone();
        p.suffix_readout = Some(StoredSuffixReadout {
            tap_bits: std::array::from_fn(|i| step[i].to_bits()),
            modulation: slot.modulation.map(|m| StoredSuffixModulation {
                weight_bits: std::array::from_fn(|i| step[i + 4].to_bits()),
                ..m
            }),
            ..slot
        });
        Self::admit(p)
    }
    pub(super) fn mass_frontier(
        &self,
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        slot: StoredSuffixReadout,
        point: &[f32],
        spec: &key_swap::PairSpec,
        mass: MassRows<'_>,
        search: Option<CausalLmSuffixMassSearch>,
        trajectory: Option<CausalLmSuffixCeFloor>,
        mut report: CausalLmSuffixReadoutReport,
    ) -> CausalLmResult<CausalLmSuffixReadoutUpdate> {
        let (before, grad) = mass.finish(point.len())?;
        let required = trajectory.as_ref().map_or(before, |t| t.join_mass(before));
        let mut ce = report.logp_gradient.to_vec();
        if let Some(m) = &report.modulation {
            ce.extend(m.logp_gradient)
        }
        let bias = report
            .pair_bias
            .as_ref()
            .ok_or("missing paired objective")?;
        let parent_objective = bias.before.objective;
        let mut reference_cosine = None;
        let mut search = search.map(CausalLmSuffixMassSearchReport::new);
        let mut probes = Vec::<CausalLmSuffixMassProbe>::new();
        let mut best: Option<(usize, Self, CausalLmSuffixPairBiasScore)> = None;
        let mut measure = |kind: &'static str, dir: &[f64]| -> CausalLmResult<(usize, bool)> {
            let length = norm(dir.iter().copied());
            let cap = report.max_distance;
            if !length.is_finite() {
                return Err("nonfinite frontier direction".into());
            }
            let mut w = rounded_step(point, dir, length, cap, cap);
            for v in &mut w {
                *v = v.clamp(-StoredSuffixReadout::LIMIT, StoredSuffixReadout::LIMIT);
            }
            let bits = w.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            if let Some(i) = probes.iter().position(|t| t.weight_bits == bits) {
                return Ok((i, mass_safe(required, probes[0].mass, probes[i].mass)));
            }
            let distance = role_step_distance(point, &w);
            if !distance.is_finite() || distance > cap {
                return Err("frontier exceeded stored radius".into());
            }
            let trial = self.frontier_trial(slot, &w)?;
            let mut rows = MassRows::new(spec);
            let mut bias_rows = pair_rows::PairRows::new(spec);
            let mut total = Sum::default();
            for c in cases {
                let z = c.decision_logit_tensor(&trial, 1, None)?;
                let target = c.point(1)?.2.token_id;
                total.add(raw_score(z.data(), target).nll);
                bias_rows.candidate(z.data())?;
                rows.observe(&z, target, None)?;
            }
            let loss = total.mean(cases.len() as u64);
            let (pair, _) = bias_rows.finish_bias(loss)?;
            let (mass, _) = rows.finish(point.len())?;
            let mut t = CausalLmSuffixMassProbe {
                kind,
                artifact_id: trial.id.clone(),
                weight_bits: bits,
                distance,
                ce: loss,
                objective: pair.objective,
                mass,
                feasible: false,
            };
            t.feasible = admissible(
                required,
                probes.first().unwrap_or(&t),
                &t,
                report.before_nll,
                parent_objective,
            ) && trajectory.as_ref().is_none_or(|f| f.permits_ce(t.ce));
            if t.feasible
                && best
                    .as_ref()
                    .is_none_or(|(i, _, _)| t.objective < probes[*i].objective)
            {
                best = Some((probes.len(), trial, pair));
            }
            let side = mass_safe(required, probes.first().unwrap_or(&t).mass, t.mass);
            let i = probes.len();
            probes.push(t);
            Ok((i, side))
        };
        measure("ce_reference", &ce)?;
        if spec.strength > 0. {
            if let (Some(reference), Some(wanted)) = (unit(&ce), unit(&bias.direction)) {
                if let Some(axis) = unit(&grad) {
                    let c = cosine(&reference, &axis);
                    reference_cosine = Some(c);
                    let hi = 0.5 * (1. + c);
                    let steer = |level| constrained(&wanted, &reference, &axis, level);
                    let left = measure("boundary", &steer(c))?;
                    let right = measure("interior", &steer(hi))?;
                    if let Some(s) = &mut search {
                        s.measure(left, right, |tick| {
                            let fraction =
                                f64::from(tick) / f64::from(CausalLmSuffixMassSearchReport::DEN);
                            measure("refinement", &steer((hi - c).mul_add(fraction, c)))
                        })?;
                    }
                } else {
                    measure("unconstrained", &wanted)?;
                }
            }
        }
        let selected = best.as_ref().map(|(i, _, _)| *i);
        let artifact = if let Some((i, a, pair)) = best {
            let t = &probes[i];
            report.trial_nll = Some(t.ce);
            report.trial_distance = t.distance;
            report.trial_weights = Some(std::array::from_fn(|i| f32::from_bits(t.weight_bits[i])));
            if let Some(m) = &mut report.modulation {
                m.trial_weights = Some(std::array::from_fn(|i| {
                    f32::from_bits(t.weight_bits[4 + i])
                }));
            }
            report
                .pair_bias
                .as_mut()
                .ok_or("missing paired report")?
                .trial = Some(pair);
            report.trial_id = Some(a.id.clone());
            report.deployed_id = a.id.clone();
            report.status = CausalLmPairedRoleCommonStatus::Accepted;
            Some(a)
        } else {
            report.status = if probes.iter().all(|p| p.distance == 0.) {
                CausalLmPairedRoleCommonStatus::RoundedToOrigin
            } else {
                CausalLmPairedRoleCommonStatus::NoMeasuredGain
            };
            None
        };
        report.mass_guard = Some(CausalLmSuffixMassGuardReport {
            before,
            log_mass_gradient: grad,
            reference_cosine,
            probes,
            selected,
            search,
            trajectory,
        });
        Ok(CausalLmSuffixReadoutUpdate { report, artifact })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projected_direction_respects_floor_and_retains_tangent() {
        let a = [1., 0., 0.];
        let r = [0.6, 0.8, 0.];
        let w = [0., 0., 1.];
        for c in [0.6, 0.8, 1.] {
            let t = constrained(&w, &r, &a, c);
            assert!((norm(t.iter().copied()) - 1.).abs() < 1e-14);
            assert!((cosine(&t, &a) - c).abs() < 1e-14 && t[1] == 0. && t[2] >= 0.);
        }
        assert_eq!(constrained(&a, &r, &a, 0.6), a);
        assert_eq!(constrained(&[-1., 0., 0.], &a, &a, 1.), a);
    }
    #[test]
    fn logarithmic_and_arithmetic_gates_are_independent_and_strict_ce_is_required() {
        let m = CausalLmSuffixMassMetric {
            mean_set_nll: 1.5,
            mean_set_probability: 0.4,
        };
        let probe = || CausalLmSuffixMassProbe {
            kind: "test",
            artifact_id: String::new(),
            weight_bits: vec![],
            distance: 1.,
            ce: 1.,
            objective: 1.,
            mass: m,
            feasible: false,
        };
        let r = probe();
        let mut t = probe();
        assert!(admissible(m, &r, &t, 2., 2.));
        t.mass.mean_set_probability -= 1e-15;
        assert!(!admissible(m, &r, &t, 2., 2.));
        t.mass = m;
        t.mass.mean_set_nll += 1e-15;
        assert!(!admissible(m, &r, &t, 2., 2.));
        assert!(!admissible(m, &r, &r, 1., 2.) && !admissible(m, &r, &r, 2., 1.));
    }
}

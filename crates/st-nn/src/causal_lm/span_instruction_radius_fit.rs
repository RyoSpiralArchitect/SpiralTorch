//! Learn the displacement inside a training decision cell from complete pairs only.
use super::*;

#[cfg(test)]
#[path = "span_instruction_radius_tests.rs"]
mod tests;

#[derive(Debug, Serialize)]
pub struct CausalLmInstructionRadiusBand {
    /// Inclusive. Every omitted command makes the same decision throughout this band.
    pub radius_interval: [u16; 2],
    pub mean_omitted_cost: f64,
    pub changed_commands_vs_zero_radius: usize,
}

#[derive(Debug, Serialize)]
pub struct CausalLmInstructionRadiusFitReport {
    pub schema: &'static str,
    pub loss_kind: &'static str,
    pub selected_radius_ticks: u16,
    pub training_pairs_per_fold: usize,
    /// Selection diagnostics on training pairs, not independent evaluation.
    pub calibration_curve: Vec<CausalLmInstructionRadiusBand>,
    pub deployed_fit: CausalLmInstructionTiltReport,
}

struct Path {
    at_zero: bool,
    flip: Option<u16>,
    costs: [f64; 2],
}
impl Path {
    fn new(
        row: &Observation,
        objective: InstructionObjective,
        nearest: i16,
        cell: [i16; 2],
        cap: u16,
    ) -> Self {
        let open = |r| row.open(margin::within(nearest, cell, r).0);
        let at_zero = open(0);
        // The coefficient moves monotonically toward the cell centre, then stays there.
        // On this linear gate even a negative slope can cross the strict cut only once.
        let flip = (open(cap) != at_zero).then(|| {
            let (mut lo, mut hi) = (1, cap);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if open(mid) == at_zero {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        });
        Self {
            at_zero,
            flip,
            costs: [row.closed_cost(objective), row.source],
        }
    }
}

fn calibrate(
    cases: &BTreeMap<[u8; 32], CollectedPair>,
    limit: i16,
    objective: InstructionObjective,
) -> CausalLmResult<(u16, Vec<CausalLmInstructionRadiusBand>)> {
    if cases.len() < 2 {
        return Err("radius fit needs at least two complete physical pairs".into());
    }
    let cap = limit as u16;
    let mut starts = BTreeSet::from([0]);
    let mut paths = Vec::with_capacity(2 * cases.len());
    for (key, p) in cases {
        let opt = holdout::omitted_optimum(cases, key, limit, objective);
        let cell = margin::select(&opt.trial, opt.winner, limit, 0)
            .1
            .decision_interval;
        for row in &p.rows {
            let path = Path::new(row, objective, opt.winner, cell, cap);
            if let Some(first) = path.flip {
                starts.insert(first);
            }
            paths.push(path);
        }
    }
    let starts: Vec<_> = starts.into_iter().collect();
    let mut bands = Vec::with_capacity(starts.len());
    let mut best = f64::INFINITY;
    let mut chosen = 0;
    for (i, &start) in starts.iter().enumerate() {
        let mut sum = Sum::default();
        let mut changed = 0;
        for p in &paths {
            let flipped = p.flip.is_some_and(|at| at <= start);
            changed += usize::from(flipped);
            sum.add(p.costs[usize::from(p.at_zero ^ flipped)]);
        }
        let cost = sum.mean(paths.len() as u64);
        if cost < best {
            best = cost;
            chosen = start;
        }
        bands.push(CausalLmInstructionRadiusBand {
            radius_interval: [start, starts.get(i + 1).map_or(cap, |x| x - 1)],
            mean_omitted_cost: cost,
            changed_commands_vs_zero_radius: changed,
        });
    }
    Ok((chosen, bands))
}

impl NativeCausalLmInstructionPairFit {
    /// Pick the smallest radius minimizing complete-pair cross-fitted cost, then refit
    /// on all collected pairs. No decoder work and no change to default selection.
    pub fn propose_cross_fit_step(
        &self,
        objective: InstructionObjective,
    ) -> CausalLmResult<CausalLmSpanResponseRouteUpdate<CausalLmInstructionRadiusFitReport>> {
        let (radius, calibration_curve) = calibrate(&self.cases, self.limit, objective)?;
        let step = self.propose_stable_step(objective, usize::from(radius))?;
        Ok(CausalLmSpanResponseRouteUpdate {
            route: step.route,
            report: CausalLmInstructionRadiusFitReport {
                schema: "spiraltorch.instruction_cross_fit_radius.v1",
                loss_kind: loss_kind(self.concordant_choices.is_some()),
                selected_radius_ticks: radius,
                training_pairs_per_fold: self.cases.len() - 1,
                calibration_curve,
                deployed_fit: step.report,
            },
        })
    }
}

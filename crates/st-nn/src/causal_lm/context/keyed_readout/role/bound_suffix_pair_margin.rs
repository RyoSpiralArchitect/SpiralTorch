//! Supervised conditional loss on the two actual counterfactual headers.
//! Labels are read from sealed training continuations, never from inference.
use super::super::matched::logistic;
use super::key_swap::PairSpec;
use super::pair_rows::PairRows;
use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmSuffixPairReduction {
    Mean,
    Worst,
    /// Worst conditional NLL minus the mean already counted in full-vocabulary CE.
    WorstExcess,
    /// Fixed physical headers, for supervised negative controls.
    FixedLeft,
    FixedRight,
}
impl CausalLmSuffixPairReduction {
    pub fn from_name(s: &str) -> CausalLmResult<Self> {
        match s {
            "mean" => Ok(Self::Mean),
            "worst" => Ok(Self::Worst),
            "worst_excess" => Ok(Self::WorstExcess),
            "fixed_left" => Ok(Self::FixedLeft),
            "fixed_right" => Ok(Self::FixedRight),
            _ => Err("unknown pair margin reduction (mean, worst, worst_excess, fixed_left, fixed_right)".into()),
        }
    }
}
#[derive(Debug, Serialize)]
pub struct CausalLmSuffixPairMarginScore {
    /// Supervised gold minus its declared foil, in each row's own orientation.
    pub gold_margins: Vec<[f64; 2]>,
    /// Strictly weaker left, strictly weaker right, and exact ties.
    pub weaker_counts: [usize; 3],
    pub mean_worst_margin: f64,
    /// Mean auxiliary term before multiplying by strength (excess only for WorstExcess).
    pub mean_pair_loss: f64,
    pub objective: f64,
}
#[derive(Debug, Serialize)]
pub struct CausalLmSuffixPairMarginReport {
    pub reduction: CausalLmSuffixPairReduction,
    pub strength: f64,
    pub right_order: Vec<usize>,
    pub value_ids: Vec<[usize; 2]>,
    /// Labels in the original physical pair order, before any right permutation.
    pub row_targets: Vec<[usize; 2]>,
    /// Derivative of mean_pair_loss, without CE or strength.
    pub loss_gradient: Vec<f64>,
    pub direction: Vec<f64>,
    pub before: CausalLmSuffixPairMarginScore,
    pub trial: Option<CausalLmSuffixPairMarginScore>,
}
pub(super) struct MarginPlan {
    pub reduction: CausalLmSuffixPairReduction,
    pub targets: Vec<[usize; 2]>,
}
/// Integer half-units, including the symmetric subgradient at an exact tie.
pub(super) fn worst_left_halves(l: f64, r: f64) -> u8 {
    if l < r {
        2
    } else if r < l {
        0
    } else {
        1
    }
}

fn reduce(m: [f64; 2], mode: CausalLmSuffixPairReduction) -> (f64, [f64; 2], usize) {
    use CausalLmSuffixPairReduction::*;
    let weak = worst_left_halves(m[0], m[1]);
    let side = match weak {
        2 => 0,
        0 => 1,
        _ => 2,
    };
    let [(l, dl), (r, dr)] = m.map(logistic);
    let left = match mode {
        Mean => 1,
        Worst => weak,
        WorstExcess => {
            if weak == 1 {
                return (0., [0.; 2], side);
            }
            let (q, sign) = if weak == 2 { (dl, 1.) } else { (dr, -1.) };
            let delta = (m[0] - m[1]).abs();
            // The loss gap is -log(1 - q * (1 - exp(-delta))). Near a tie,
            // subtracting two rounded softpluses can instead give exactly zero.
            let gap = if delta <= 1. {
                -libm::log1p(q * libm::expm1(-delta))
            } else {
                (l - r).abs()
            };
            return (0.5 * gap, [-0.5 * sign * dl, 0.5 * sign * dr], side);
        }
        FixedLeft => 2,
        FixedRight => 0,
    };
    let w = [0.5 * f64::from(left), 0.5 * f64::from(2 - left)];
    (w[0] * l + w[1] * r, [-w[0] * dl, -w[1] * dr], side)
}
impl PairRows<'_> {
    pub(super) fn finish_margin(
        self,
        nll: f64,
        plan: &MarginPlan,
    ) -> CausalLmResult<(CausalLmSuffixPairMarginScore, [f64; 8])> {
        let n = self.count()?;
        let mut grads: [Sum; 8] = std::array::from_fn(|_| Sum::default());
        let mut penalty = Sum::default();
        let mut worst = Sum::default();
        let mut counts = [0; 3];
        let mut margins = Vec::with_capacity(n);
        for (i, &j) in self.spec.order.iter().enumerate() {
            let rows = [&self.rows[2 * i], &self.rows[2 * j + 1]];
            let signs = [(i, 0), (j, 1)].map(|(p, h)| {
                if plan.targets[p][h] == self.spec.values[p][0] {
                    1.
                } else {
                    -1.
                }
            });
            let m = std::array::from_fn(|h| rows[h].gap * signs[h]);
            let (loss, d, side) = reduce(m, plan.reduction);
            counts[side] += 1;
            worst.add(m[0].min(m[1]));
            penalty.add(loss);
            for (k, g) in grads.iter_mut().enumerate() {
                g.add((d[0] * signs[0]) * rows[0].jac[k] + (d[1] * signs[1]) * rows[1].jac[k]);
            }
            margins.push(m);
        }
        let mean_pair_loss = penalty.mean(n as u64);
        let objective = nll + self.spec.strength * mean_pair_loss;
        let grad = grads.map(|g| g.mean(n as u64));
        if !objective.is_finite() || grad.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite paired margin loss or derivative".into());
        }
        Ok((
            CausalLmSuffixPairMarginScore {
                gold_margins: margins,
                weaker_counts: counts,
                mean_worst_margin: worst.mean(n as u64),
                mean_pair_loss,
                objective,
            },
            grad,
        ))
    }
}
impl NativeCausalLmBoundRoleArtifact {
    /// Add the selected conditional loss to full CE. With WorstExcess and strength
    /// one this is the mean two-value set NLL plus the worst conditional NLL:
    /// the mean conditional NLL in CE is replaced, not counted twice.
    /// A candidate must strictly improve both CE and the combined objective.
    /// Equal worst margins split their subgradient symmetrically.
    pub fn propose_suffix_pair_margin_step(
        &self,
        pairs: &[&NativeCausalLmSuffixKeySwapPair],
        max_distance: f64,
        strength: f64,
        reduction: CausalLmSuffixPairReduction,
        right_order: Option<&[usize]>,
    ) -> CausalLmResult<CausalLmSuffixReadoutUpdate> {
        let (cases, spec) = self.key_swap_bank(pairs, strength, right_order)?;
        let plan = MarginPlan::new(&cases, &spec, reduction)?;
        self.suffix_step_inner(&cases, max_distance, SuffixObjective::Margins(spec, plan))
    }
}
impl MarginPlan {
    pub(super) fn new(
        cases: &[&NativeCausalLmPreparedBoundRoleContinuation],
        spec: &PairSpec,
        reduction: CausalLmSuffixPairReduction,
    ) -> CausalLmResult<Self> {
        let mut targets = Vec::with_capacity(spec.order.len());
        for c in cases.chunks_exact(2) {
            targets.push([c[0].point(1)?.2.token_id, c[1].point(1)?.2.token_id]);
        }
        for (i, &j) in spec.order.iter().enumerate() {
            let t = [targets[i][0], targets[j][1]];
            let [a, b] = spec.values[i];
            if t != [a, b] && t != [b, a] {
                return Err(
                    "paired margin needs opposite observed labels on the same two values".into(),
                );
            }
        }
        Ok(Self { reduction, targets })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn excess_is_symmetric_with_zero_tie_credit_and_resolves_sub_ulp_loss_gaps() {
        use CausalLmSuffixPairReduction::{Mean, Worst, WorstExcess};
        assert_eq!(
            CausalLmSuffixPairReduction::from_name("worst_excess").unwrap(),
            WorstExcess
        );
        for m in [-1e30, 0., 900.] {
            assert_eq!(reduce([m, m], WorstExcess), (0., [0., 0.], 2));
        }
        let delta = 2.0_f64.powi(-60);
        assert_eq!(logistic(0.).0, logistic(delta).0);
        assert!((reduce([0., delta], WorstExcess).0 / delta - 0.25).abs() < 1e-15);
        for m in [[-0.75, -0.5], [2., -3.], [-1e30, 1e30], [100., 100.125]] {
            let (e, g, _) = reduce(m, WorstExcess);
            let (rev, adj, _) = reduce([m[1], m[0]], WorstExcess);
            assert_eq!((e, g), (rev, [adj[1], adj[0]]));
            let (w, wg, _) = reduce(m, Worst);
            let (a, ag, _) = reduce(m, Mean);
            assert!(e > 0. && (e - (w - a)).abs() < 1e-12 * e);
            for i in 0..2 {
                assert_eq!(g[i], wg[i] - ag[i]);
            }
        }
    }
    #[test]
    fn interleaved_margins_change_the_worst_pullback_but_not_the_mean() {
        use super::super::pair_rows::Row;
        use CausalLmSuffixPairReduction::{Mean, Worst};
        let observe = |order: [usize; 2], reduction| {
            let spec = PairSpec {
                strength: 1.,
                order: order.to_vec(),
                values: vec![[1, 2]; 2],
                signs: vec![1.; 2],
            };
            let plan = MarginPlan {
                reduction,
                targets: vec![[1, 2]; 2],
            };
            // Signed gold margins are (-2, 0) and (1, -3). Independent axes
            // make the selected physical rows visible in the pullback.
            let rows = [-2., 0., 1., 3.]
                .into_iter()
                .enumerate()
                .map(|(i, gap)| {
                    let mut jac = [0.; 8];
                    jac[i] = 1.;
                    Row { gap, jac }
                })
                .collect();
            PairRows { spec: &spec, rows }
                .finish_margin(2., &plan)
                .unwrap()
        };
        let (a, g) = observe([0, 1], Worst);
        let (b, h) = observe([1, 0], Worst);
        assert_eq!(a.weaker_counts, [1, 1, 0]);
        assert_eq!(b.weaker_counts, [0, 2, 0]);
        assert!(
            a.mean_pair_loss > b.mean_pair_loss
                && g[0] < 0.
                && g[1] == 0.
                && h[0] == 0.
                && h[1] > 0.
        );
        assert_eq!(g[3], h[3]);
        assert!(g[3] > 0.);
        let (a, g) = observe([0, 1], Mean);
        let (b, h) = observe([1, 0], Mean);
        assert!((a.mean_pair_loss - b.mean_pair_loss).abs() < 1e-15);
        assert_eq!(g, h);
    }
    #[test]
    fn ties_are_symmetric_and_worse_is_selected_by_margin_even_in_the_tails() {
        use CausalLmSuffixPairReduction::{Mean, Worst};
        assert_eq!(
            reduce([0., 0.], Worst),
            (std::f64::consts::LN_2, [-0.25, -0.25], 2)
        );
        for x in [0.25, -0.25, 1e30, -1e30] {
            let (l, d, h) = reduce([x, x + 4.], Worst);
            assert!(l.is_finite() && d.iter().all(|v| v.is_finite()));
            if x.abs() < 1. {
                assert_eq!(h, 0);
                assert_eq!(d[1], 0.);
                let dx = 1e-5;
                for mode in [Mean, Worst] {
                    let fd = (reduce([x + dx, x + 4.], mode).0 - reduce([x - dx, x + 4.], mode).0)
                        / (2. * dx);
                    assert!((fd - reduce([x, x + 4.], mode).1[0]).abs() < 1e-9);
                }
            }
        }
        assert_eq!(reduce([1001., 1000.], Worst).2, 1);
        assert_eq!(reduce([-1e30, 1e30], Worst), (1e30, [-1., 0.], 0));
    }
}

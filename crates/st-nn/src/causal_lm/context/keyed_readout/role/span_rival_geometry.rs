//! Jacobian of observed target-minus-rival scores with respect to the shared scope weights.
use super::*;

const MAX_CASES: usize = 128;
const MAX_DOT_WORK: usize = 64 * 1024 * 1024;
const REL_TOL: f64 = 1e-5;

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmSpanRivalPlan {
    cases: Vec<fit::Case>,
}
impl CausalLmSpanRivalPlan {
    pub const MAX_BYTES: usize = 128 * 1024;
    pub fn add_case(
        &mut self,
        prefix: Vec<usize>,
        header: Vec<usize>,
        exclude: Option<usize>,
    ) -> CausalLmResult<()> {
        if self.cases.len() >= MAX_CASES {
            return Err("too many rival probe cases".into());
        }
        self.cases.push(fit::Case::new(prefix, header, exclude)?);
        Ok(())
    }
    pub fn from_json(raw: &[u8]) -> CausalLmResult<Self> {
        if raw.len() > Self::MAX_BYTES {
            return Err("rival probe exceeds byte budget".into());
        }
        let plan: Self = serde_json::from_slice(raw)?;
        plan.admit()?;
        Ok(plan)
    }
    fn admit(&self) -> CausalLmResult<()> {
        if !(1..=MAX_CASES).contains(&self.cases.len()) {
            return Err("invalid rival probe case count".into());
        }
        Ok(())
    }
}

#[derive(Debug, Serialize, PartialEq)]
pub struct CausalLmSpanRivalRow {
    pub case_index: usize,
    pub target_id: usize,
    /// Two Gram rows per case, in ascending rival token ID order.
    pub rival_ids: [usize; 2],
    pub gaps: [f64; 2],
    pub norms: [f64; 2],
    /// Largest first-order gap change per unit norm while holding the other rival gap fixed.
    pub exclusive_norms: [f64; 2],
}
#[derive(Debug, Serialize, PartialEq)]
pub struct CausalLmSpanRivalReport {
    pub selector_id: String,
    pub feature_source: String,
    pub parameter_count: usize,
    pub cases: usize,
    pub abstentions: usize,
    pub rows: Vec<CausalLmSpanRivalRow>,
    /// Lower triangle, row-major, including diagonal. The null gate is not a third rival.
    pub gram_lower: Vec<f64>,
    pub relative_norm_cutoff: f64,
    /// Pivoted Cholesky basis; number of pivots estimates shared row span at the stated cutoff.
    pub pivot_rows: Vec<usize>,
    pub max_unexplained_norm_ratio: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn exclusive(a: &[f64], b: &[f64]) -> f64 {
    let bb = dot(b, b);
    if bb == 0. {
        return libm::sqrt(dot(a, a));
    }
    let t = dot(a, b) / bb;
    libm::sqrt(
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - t * y) * (x - t * y))
            .sum(),
    )
}
fn tri(i: usize, j: usize) -> usize {
    let n = i.max(j);
    n * (n + 1) / 2 + i.min(j)
}
fn shared_basis(rows: &[Vec<f64>]) -> (Vec<f64>, Vec<usize>, f64) {
    let n = rows.len();
    let gram: Vec<f64> = (0..n)
        .flat_map(|i| (0..=i).map(move |j| dot(&rows[i], &rows[j])))
        .collect();
    let mut diagonal: Vec<_> = (0..n).map(|i| gram[tri(i, i)]).collect();
    let largest = diagonal.iter().copied().fold(0., f64::max);
    let mut pivots = Vec::new();
    let mut factors: Vec<Vec<f64>> = Vec::new();
    while pivots.len() < n {
        // Strict comparison keeps the first row on an exact tie.
        let p = (1..n).fold(0, |j, i| if diagonal[i] > diagonal[j] { i } else { j });
        let d = diagonal[p];
        if d <= largest * REL_TOL * REL_TOL {
            break;
        }
        let root = libm::sqrt(d);
        let column: Vec<_> = (0..n)
            .map(|i| {
                if i == p {
                    root
                } else {
                    (gram[tri(p, i)] - factors.iter().map(|v| v[p] * v[i]).sum::<f64>()) / root
                }
            })
            .collect();
        for (i, v) in column.iter().enumerate() {
            diagonal[i] = (diagonal[i] - v * v).max(0.);
        }
        diagonal[p] = 0.;
        pivots.push(p);
        factors.push(column);
    }
    let remaining = diagonal.into_iter().fold(0., f64::max);
    (
        gram,
        pivots,
        if largest == 0. {
            0.
        } else {
            libm::sqrt(remaining / largest)
        },
    )
}

impl NativeCausalLmSpanKeySelector {
    /// Observe the exact serving feature rows, with no optimizer, token generation or artifact mutation.
    /// Each positive contributes two gap Jacobians in the concatenated prefix/header parameter space.
    pub fn scope_rival_geometry(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        model: &NativeCausalLm,
        path: &str,
        plan: &CausalLmSpanRivalPlan,
    ) -> CausalLmResult<CausalLmSpanRivalReport> {
        plan.admit()?;
        if !self.wire.features.is_scope() || self.wire.mode != Mode::Both || self.base.is_none() {
            return Err("rival geometry needs a fitted two-lane scope residual".into());
        }
        let policy = self.wire.policy;
        self.admit(head, policy)?;
        let (_, span) = head.inventory_admission(
            model,
            path,
            1,
            NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
            policy,
        )?;
        let mut positive = Vec::new();
        let mut total = CausalLmSpanMarkerWork::default();
        for (i, c) in plan.cases.iter().enumerate() {
            let (prefix, keys, y) = c.observe(policy, span, model.config.vocabulary)?;
            if y < 3 {
                self.preflight_projection(
                    model,
                    &keys,
                    [&prefix, &c.header_ids],
                    span.start,
                    &mut total,
                )?;
                positive.push((i, prefix, keys, y));
            }
        }
        let n = 2 * positive.len();
        let width = self.wire.features.parameter_width(self.wire.width);
        let start = self
            .wire
            .anchor
            .as_ref()
            .map_or(0, |a| a.plan.shared.start(self.wire.width));
        let trainable = 2 * (width - start);
        if n == 0 || (n * (n + 1) / 2) * trainable > MAX_DOT_WORK {
            return Err("rival geometry needs positives within the Gram work budget".into());
        }
        let mut jac: Vec<Vec<f64>> = Vec::with_capacity(n);
        let mut rows = Vec::with_capacity(n / 2);
        for (i, prefix, keys, y) in positive {
            let mut rivals = [(y + 1) % 3, (y + 2) % 3];
            rivals.sort_by_key(|&r| keys[r].id);
            let s = self.decide_observing(
                model,
                &keys,
                [&prefix, &plan.cases[i].header_ids],
                span.start,
                None,
                |table, m| {
                    for &r in &rivals {
                        let mut row = Vec::with_capacity(trainable);
                        for side in 0..2 {
                            row.extend(
                                table.rows[m[y][side]][start..]
                                    .iter()
                                    .zip(&table.rows[m[r][side]][start..])
                                    .map(|(&t, &x)| f64::from(t) - f64::from(x)),
                            );
                        }
                        jac.push(row);
                    }
                },
            )?;
            let (a, b) = (&jac[jac.len() - 2], &jac[jac.len() - 1]);
            rows.push(CausalLmSpanRivalRow {
                case_index: i,
                target_id: keys[y].id,
                rival_ids: rivals.map(|j| keys[j].id),
                gaps: rivals.map(|j| s.scores[y] - s.scores[j]),
                norms: [libm::sqrt(dot(a, a)), libm::sqrt(dot(b, b))],
                exclusive_norms: [exclusive(a, b), exclusive(b, a)],
            });
        }
        let (gram_lower, pivot_rows, max_unexplained_norm_ratio) = shared_basis(&jac);
        Ok(CausalLmSpanRivalReport {
            selector_id: self.id.clone(),
            feature_source: self.feature_source().into(),
            parameter_count: trainable,
            cases: plan.cases.len(),
            abstentions: plan.cases.len() - rows.len(),
            rows,
            gram_lower,
            relative_norm_cutoff: REL_TOL,
            pivot_rows,
            max_unexplained_norm_ratio,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_collinear_zero_and_shared_conflicts() {
        let x = vec![3., 4.];
        let y = vec![-4., 3.];
        let z = vec![0., 0.];
        let neg = vec![-3., -4.];
        assert_eq!(exclusive(&x, &y), 5.);
        assert_eq!(exclusive(&x, &neg), 0.);
        assert_eq!(exclusive(&x, &z), 5.);
        let (g, p, t) = shared_basis(&[x.clone(), y.clone(), neg, y, z.clone()]);
        assert_eq!(p, [0, 1]);
        assert_eq!(g[tri(0, 2)], -25.);
        assert_eq!(t, 0.);
        assert_eq!(shared_basis(&[z.clone(), z]), (vec![0.; 3], vec![], 0.));
        for scale in [0.01, 1., 10.] {
            let (a, b) = (vec![scale, 0.], vec![scale, scale * 1e-6]);
            let (_, p, t) = shared_basis(&[a, b]);
            assert_eq!(p.len(), 1);
            assert!(t > 0. && t <= REL_TOL);
        }
    }
}

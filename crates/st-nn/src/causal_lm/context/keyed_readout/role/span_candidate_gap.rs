//! Class-balanced score-gap losses on set labels. No dependence on token ids or the null model.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Mode {
    HardestRival,
    EmptyGuard,
    Both,
}
impl Mode {
    pub(super) fn parse(s: &str) -> CausalLmResult<Self> {
        match s {
            "hardest_rival" => Ok(Self::HardestRival),
            "empty_guard" => Ok(Self::EmptyGuard),
            "both" => Ok(Self::Both),
            _ => Err("unknown candidate gap objective".into()),
        }
    }
    fn enabled(self, term: usize) -> bool {
        matches!(
            (self, term),
            (Self::HardestRival, 0) | (Self::EmptyGuard, 1) | (Self::Both, 0 | 1)
        )
    }
}
fn row(z: [f64; 3], target: Option<usize>, margin: f64) -> (f64, [f64; 3]) {
    let (err, deriv) = if let Some(y) = target {
        let (rival, mut g) = decision_margin::extrema(z, Some(y));
        g[y] = -1.;
        (margin + (rival - z[y]), g)
    } else {
        let (best, runner) = leader(z);
        let gap = z[best] - runner;
        if gap == 0. {
            // The gap is minimized at a top tie. Never choose a direction based on array order.
            return (decision_margin::logistic(-margin).0, [0.; 3]);
        }
        let (_, rivals) = decision_margin::extrema(z, Some(best));
        (
            gap - margin,
            std::array::from_fn(|i| f64::from(i == best) - rivals[i]),
        )
    };
    let (loss, slope) = decision_margin::logistic(err);
    (loss, deriv.map(|d| d * slope))
}

pub(super) struct Batch {
    rows: Vec<Option<(usize, Option<usize>, f64)>>,
    margin: f64,
}
impl Batch {
    pub(super) fn new(mode: Mode, labels: &[[bool; 3]], margin: f64) -> CausalLmResult<Self> {
        let count = |r: &[bool; 3]| r.iter().filter(|&&x| x).count();
        let classes = [
            labels.iter().filter(|r| count(r) == 1).count(),
            labels.iter().filter(|r| count(r) == 0).count(),
        ];
        if classes
            .iter()
            .enumerate()
            .any(|(k, &n)| mode.enabled(k) && n == 0)
        {
            return Err("candidate gap loss lacks supervised examples".into());
        }
        let rows = labels
            .iter()
            .map(|r| {
                let k = match count(r) {
                    1 => 0,
                    0 => 1,
                    _ => return None,
                };
                mode.enabled(k).then(|| {
                    (
                        k,
                        r.iter().position(|&v| v),
                        labels.len() as f64 / classes[k] as f64,
                    )
                })
            })
            .collect();
        Ok(Self { rows, margin })
    }
    pub(super) fn contribution(&self, i: usize, z: [f64; 3]) -> Option<(usize, f64, [f64; 3])> {
        self.rows[i].map(|(k, y, mass)| {
            let (l, g) = row(z, y, self.margin);
            (k, mass * l, g.map(|x| mass * x))
        })
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Stored {
    mode: Mode,
    losses: [[[u32; 2]; 2]; 2],
}
impl Stored {
    pub(super) fn new(mode: Mode, first: [f64; 2], last: [f64; 2]) -> Self {
        Self {
            mode,
            losses: std::array::from_fn(|i| {
                [first[i], last[i]].map(|v| [v.to_bits() as u32, (v.to_bits() >> 32) as u32])
            }),
        }
    }
    pub(super) fn term(&self, i: usize) -> Option<[f64; 2]> {
        self.mode.enabled(i).then(|| {
            self.losses[i].map(|[a, b]| f64::from_bits(u64::from(a) | (u64::from(b) << 32)))
        })
    }
    pub(super) fn valid(&self) -> bool {
        (0..2).all(|k| match self.term(k) {
            None => self.losses[k] == [[0; 2]; 2],
            Some(v) => v.iter().all(|x| x.is_finite() && !x.is_sign_negative()),
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_terms_reach_the_dense_parameter_gradient() {
        let mut t = Table::new(2, Feature::LocalScopeEffect);
        t.rows.extend([vec![0.3, -0.8], vec![0.9, 0.4]]);
        let cases = [
            fit::Example {
                lexical: [0.1, 1., -1.],
                m: [[1, 0], [0, 2], [2, 0]],
                y: 0,
            },
            fit::Example {
                lexical: [1., 0.1, -1.],
                m: [[2, 0], [0, 2], [1, 0]],
                y: 3,
            },
            fit::Example {
                lexical: [-1., 1., 0.1],
                m: [[1, 2], [0, 1], [2, 0]],
                y: 3,
            },
        ];
        let labels = [[true, false, false], [false; 3], [true, true, false]];
        let w = [0.24, -0.27, 0.68, -0.46];
        for mode in [Mode::HardestRival, Mode::EmptyGuard, Mode::Both] {
            let batch = Batch::new(mode, &labels, 0.75).unwrap();
            let pass = |v: &[f64]| {
                fit::grouped_gradient(
                    &t,
                    &cases,
                    super::super::Mode::Both,
                    v,
                    0.,
                    &[],
                    residual::Objective::None,
                    None,
                    &[],
                    &fit::Auxiliary {
                        candidate_gap: Some(&batch),
                        ..Default::default()
                    },
                )
            };
            let grad = pass(&w).grad;
            for i in 0..w.len() {
                let loss = |d| {
                    let mut v = w;
                    v[i] += d;
                    let x = pass(&v);
                    x.ce + x.candidate_losses.iter().sum::<f64>()
                };
                assert!(((loss(1e-5) - loss(-1e-5)) / 2e-5 - grad[i]).abs() < 1e-8);
            }
        }
    }
    #[test]
    fn active_surfaces_match_derivatives_and_tie_rules() {
        for y in [Some(0), Some(2), None] {
            let z = [3.0, 1.5, -0.2];
            let (loss, g) = row(z, y, 0.75);
            assert!((row(z.map(|x| x + 7.), y, 0.75).0 - loss).abs() < 1e-12);
            for i in 0..3 {
                let f = |dx| {
                    let mut w = z;
                    w[i] += dx;
                    row(w, y, 0.75).0
                };
                assert!(((f(1e-5) - f(-1e-5)) / 2e-5 - g[i]).abs() < 1e-9);
            }
        }
        let (_, g) = row([1., 2., 2.], Some(0), 0.75);
        assert!(g[1] == g[2] && g[1] > 0. && g[0] == -2. * g[1]);
        let (_, g) = row([9., 1., 1.], None, 0.75);
        assert!(g[1] == g[2] && g[0] > 0. && g[0] == -2. * g[1]);
        assert_eq!(row([1., 2., 2.], None, 0.75).1, [0.; 3]);
        for z in [[-1e4, 0., 1e4], [1e4; 3]] {
            assert!(row(z, Some(0), 0.75).0.is_finite());
        }
    }
    #[test]
    fn no_pressure_on_ambiguous_sets_and_each_enabled_class_has_unit_mass() {
        let labels = [
            [true, false, false],
            [false, true, false],
            [false; 3],
            [true, true, false],
        ];
        for mode in [Mode::HardestRival, Mode::EmptyGuard, Mode::Both] {
            let b = Batch::new(mode, &labels, 0.75).unwrap();
            assert!(b.rows[3].is_none());
            for k in 0..2 {
                assert_eq!(
                    b.rows
                        .iter()
                        .flatten()
                        .filter(|(i, _, _)| *i == k)
                        .map(|(_, _, v)| *v)
                        .sum::<f64>()
                        / 4.,
                    f64::from(mode.enabled(k))
                );
            }
        }
        assert!(Batch::new(Mode::Both, &labels[..2], 0.75).is_err());
        assert!(!Stored::new(Mode::HardestRival, [0., 1.], [0., 1.]).valid());
    }
}

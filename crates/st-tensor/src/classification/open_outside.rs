// SPDX-License-Identifier: AGPL-3.0-or-later
//! Gold versus the open vocabulary outside two observed roles. Never a decoding mask.
use super::{PureResult, TensorError};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum OpenOutsidePressure {
    Hardest,
    Uniform,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct OpenOutsideScore {
    pub loss: f64,
    pub eligible: usize,
    /// Diagnostic only: lowest tied ID. A hardest VJP is symmetric across ties.
    pub strongest_id: usize,
    pub strongest_ties: usize,
    pub gold_minus_strongest: f64,
}

#[derive(Default)]
struct PositiveSum {
    total: f64,
    correction: f64,
}
impl PositiveSum {
    fn add(&mut self, x: f64) {
        let next = self.total + x;
        self.correction += if self.total >= x {
            (self.total - next) + x
        } else {
            (x - next) + self.total
        };
        self.total = next;
    }
    fn value(self) -> f64 {
        self.total + self.correction
    }
}

fn binary(d: f64) -> (f64, f64) {
    let t = libm::exp(-d.abs());
    (
        d.max(0.) + libm::log1p(t),
        if d >= 0. { 1. / (1. + t) } else { t / (1. + t) },
    )
}

impl OpenOutsidePressure {
    pub fn from_name(s: &str) -> PureResult<Self> {
        match s {
            "hardest" => Ok(Self::Hardest),
            "uniform" => Ok(Self::Uniform),
            _ => Err(TensorError::InvalidValue {
                label: "outside pressure must be hardest or uniform",
            }),
        }
    }
    /// Score one row. If requested, fill the unscaled *descent* seed, i.e.
    /// gradient of minus loss; the caller owns objective and batch weights.
    pub fn row(
        self,
        logits: &[f32],
        gold: usize,
        other: usize,
        mut descent: Option<&mut [f32]>,
    ) -> PureResult<OpenOutsideScore> {
        let n = logits.len();
        if n < 3
            || gold == other
            || gold >= n
            || other >= n
            || descent.as_ref().is_some_and(|v| v.len() != n)
            || !logits.iter().all(|x| x.is_finite())
        {
            return Err(TensorError::InvalidValue{label:"open outsiders need distinct in-range bound IDs, finite logits and a same-size seed"});
        }
        let mut best = f32::NEG_INFINITY;
        let (mut strongest_id, mut strongest_ties) = (0, 0);
        for (j, &z) in logits.iter().enumerate() {
            if j == gold || j == other {
                continue;
            }
            if z > best {
                best = z;
                strongest_id = j;
                strongest_ties = 1;
            } else if z == best {
                strongest_ties += 1;
            }
        }
        let g = f64::from(logits[gold]);
        if let Some(out) = &mut descent {
            out.fill(0.);
        }
        let loss = match self {
            Self::Hardest => {
                let (loss, p) = binary(f64::from(best) - g);
                if let Some(out) = descent {
                    let share = -(p / strongest_ties as f64) as f32;
                    for (j, &z) in logits.iter().enumerate() {
                        if j != gold && j != other && z == best {
                            out[j] = share;
                        }
                    }
                    out[gold] = p as f32;
                }
                loss
            }
            Self::Uniform => {
                let inv = 1. / (n - 2) as f64;
                let (mut losses, mut ps) = (PositiveSum::default(), PositiveSum::default());
                for (j, &z) in logits.iter().enumerate() {
                    if j == gold || j == other {
                        continue;
                    }
                    let (loss, p) = binary(f64::from(z) - g);
                    losses.add(loss);
                    if let Some(out) = &mut descent {
                        ps.add(p);
                        out[j] = -(p * inv) as f32;
                    }
                }
                if let Some(out) = descent {
                    out[gold] = (ps.value() * inv) as f32;
                }
                losses.value() * inv
            }
        };
        Ok(OpenOutsideScore {
            loss,
            eligible: n - 2,
            strongest_id,
            strongest_ties,
            gold_minus_strongest: g - f64::from(best),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::OpenOutsidePressure::{Hardest, Uniform};
    #[test]
    fn open_pressure_matches_differences_and_never_moves_the_bound_alternative() {
        let row = [0.75, 9., 1.25, -0.25, 0.];
        for p in [Hardest, Uniform] {
            let mut g = [55.; 5];
            let report = p.row(&row, 0, 1, Some(&mut g)).unwrap();
            assert_eq!(
                (report.strongest_id, report.strongest_ties, report.eligible),
                (2, 1, 3)
            );
            assert_eq!(g[1], 0.);
            for i in 0..row.len() {
                let mut a = row;
                let mut b = row;
                let h = 1. / 1024.;
                a[i] += h;
                b[i] -= h;
                let fd = (p.row(&b, 0, 1, None).unwrap().loss
                    - p.row(&a, 0, 1, None).unwrap().loss)
                    / (2. * f64::from(h));
                assert!((fd - f64::from(g[i])).abs() < 1e-7);
            }
            let eq = p.row(&[3., 4., 2.], 0, 1, None).unwrap();
            assert_eq!(
                eq.loss,
                Hardest.row(&[3., 4., 2.], 0, 1, None).unwrap().loss
            );
        }
    }
    #[test]
    fn open_pressure_ties_tail_and_validation() {
        let mut g = [0.; 5];
        let s = Hardest
            .row(&[0., 2., 8., 2., 2.], 0, 2, Some(&mut g))
            .unwrap();
        assert_eq!((s.strongest_id, s.strongest_ties), (1, 3));
        assert_eq!(g[1], g[3]);
        assert_eq!(g[3], g[4]);
        assert!((g[0] + 3. * g[1]).abs() < 1e-7);
        let mut g = [0.; 4];
        let s = Hardest
            .row(&[100., 1000., 10., 9.], 0, 1, Some(&mut g))
            .unwrap();
        assert!(s.loss > 0. && s.loss < 1e-38 && g[0] > 0. && g[2] < 0. && g[3] == 0.);
        for p in [Hardest, Uniform] {
            let s = p.row(&[f32::MIN, f32::MAX, f32::MAX], 0, 1, None).unwrap();
            assert_eq!(s.loss, f64::from(f32::MAX) * 2.);
            let mut keep = [5.; 3];
            assert!(p.row(&[0., 1., f32::NAN], 0, 1, Some(&mut keep)).is_err());
            assert_eq!(keep, [5.; 3]);
            assert!(p.row(&[0., 1.], 0, 1, None).is_err());
            assert!(p.row(&[0.; 3], 1, 1, None).is_err());
            assert!(p.row(&[0.; 3], 0, 4, None).is_err());
            assert!(p.row(&[0.; 3], 1, 2, Some(&mut [])).is_err());
        }
    }
}

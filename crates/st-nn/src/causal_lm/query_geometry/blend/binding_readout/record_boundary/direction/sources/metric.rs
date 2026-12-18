// SPDX-License-Identifier: AGPL-3.0-or-later
//! Alternative head-to-head tests for the same two labeled spellings.
use super::super::{tangent, CausalLmResult};
use super::SourceVote;

/// Only determines the vote of one support anchor, not the serving metric.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuerySourceRule {
    /// Require opposite signed tangent agreements of magnitude at least 0.5.
    StrongTangent,
    /// Compare cosine similarities of the original token vectors.
    Cosine,
    /// Prefer the larger positive-minus-negative raw cosine gap.
    PairedCosine,
    /// Cosine between differences of unit vectors from the unit anchor.
    ChordCosine,
    /// Cosine after removing each vector's component along the anchor.
    TangentCosine,
    /// Rank by tangent agreement, retaining its angular-length penalty.
    TangentAgreement,
}

impl QuerySourceRule {
    pub(super) const ALL: [Self; 6] = [
        Self::StrongTangent,
        Self::Cosine,
        Self::PairedCosine,
        Self::ChordCosine,
        Self::TangentCosine,
        Self::TangentAgreement,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::StrongTangent => "strong_tangent",
            Self::Cosine => "cosine",
            Self::PairedCosine => "paired_cosine",
            Self::ChordCosine => "chord_cosine",
            Self::TangentCosine => "tangent_cosine",
            Self::TangentAgreement => "tangent_agreement",
        }
    }

    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        Self::ALL
            .into_iter()
            .find(|r| r.name() == name)
            .ok_or_else(|| "unknown query source rule".into())
    }

    pub(super) fn score(self, o: &[f32], r: &[f32], q: &[f32]) -> Option<f64> {
        // Keep the admissible hemisphere and angular resolution fixed even
        // for raw cosine. A degenerate comparison vetoes the entire vote.
        let t = tangent(o, r, q)?;
        Some(match self {
            Self::StrongTangent | Self::TangentAgreement => t.agreement(),
            Self::TangentCosine => {
                (t.twice_dot / (2. * (t.ref_sq * t.query_sq).sqrt())).clamp(-1., 1.)
            }
            Self::Cosine | Self::PairedCosine => cosine(
                r.iter().map(|&x| f64::from(x)),
                q.iter().map(|&x| f64::from(x)),
            )?,
            Self::ChordCosine => {
                let on = norm(o);
                cosine(chord(o, on, r), chord(o, on, q))?
            }
        })
    }
}

impl SourceVote for QuerySourceRule {
    fn winner(
        self,
        o: &[f32],
        a: &[f32],
        b: &[f32],
        positive: &[f32],
        negative: &[f32],
    ) -> Option<usize> {
        let ap = self.score(o, a, positive)?;
        let an = self.score(o, a, negative)?;
        let bp = self.score(o, b, positive)?;
        let bn = self.score(o, b, negative)?;
        if self == Self::StrongTangent {
            return if ap >= 0.5 && an <= -0.5 && bp <= -0.5 && bn >= 0.5 {
                Some(0)
            } else if bp >= 0.5 && bn <= -0.5 && ap <= -0.5 && an >= 0.5 {
                Some(1)
            } else {
                None
            };
        }
        let (da, db) = (ap - an, bp - bn);
        let eps = f64::from(f32::EPSILON);
        if self == Self::PairedCosine {
            return ((da - db).abs() > eps).then_some(usize::from(db > da));
        }
        if da > eps && db < -eps {
            Some(0)
        } else if db > eps && da < -eps {
            Some(1)
        } else {
            None
        }
    }
}

fn norm(v: &[f32]) -> f64 {
    v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt()
}

fn chord<'a>(o: &'a [f32], on: f64, v: &'a [f32]) -> impl Iterator<Item = f64> + 'a {
    let n = norm(v);
    o.iter()
        .zip(v)
        .map(move |(&a, &b)| f64::from(b) / n - f64::from(a) / on)
}

fn cosine(u: impl Iterator<Item = f64>, v: impl Iterator<Item = f64>) -> Option<f64> {
    let (mut uu, mut vv, mut uv) = (0., 0., 0.);
    for (x, y) in u.zip(v) {
        uu += x * x;
        vv += y * y;
        uv += x * y;
    }
    let denom = (uu * vv).sqrt();
    (denom > 0.).then(|| (uv / denom).clamp(-1., 1.))
}

#[cfg(test)]
mod tests {
    use super::QuerySourceRule::*;
    use super::SourceVote;

    #[test]
    fn both_distance_orders_and_candidate_orders() {
        let point = |t: f64| [t.cos() as f32, t.sin() as f32];
        let (o, a, b) = (point(0.), point(0.1), point(-0.1));
        for (p, n) in [(point(0.3), point(-0.05)), (point(0.05), point(-0.3))] {
            assert_eq!(Cosine.winner(&o, &a, &b, &p, &n), None);
            for rule in [
                StrongTangent,
                ChordCosine,
                TangentCosine,
                TangentAgreement,
                PairedCosine,
            ] {
                assert_eq!(rule.winner(&o, &a, &b, &p, &n), Some(0));
                assert_eq!(rule.winner(&o, &b, &a, &p, &n), Some(1));
                assert_eq!(rule.winner(&o, &a, &b, &n, &p), Some(1));
            }
        }
    }

    #[test]
    fn direction_only_and_length_sensitive_are_distinct() {
        let (o, r, q) = ([2., 0.], [4., 3.], [3., 4.]);
        assert!((TangentCosine.score(&o, &r, &q).unwrap() - 1.).abs() < 1e-12);
        assert!((TangentAgreement.score(&o, &r, &q).unwrap() - 0.96).abs() < 1e-12);
        assert!((ChordCosine.score(&o, &r, &q).unwrap() - (0.98_f64).sqrt()).abs() < 1e-7);
        let p = [100., 1.];
        assert_eq!(
            StrongTangent.winner(&o, &r, &[4., -3.], &p, &[100., -1.]),
            None
        );
        assert_eq!(
            TangentCosine.winner(&o, &r, &[4., -3.], &p, &[100., -1.]),
            Some(0)
        );
    }

    #[test]
    fn shared_validation_and_ties() {
        use super::QuerySourceRule;
        let (o, a, b) = ([1., 0.], [4., 3.], [4., -3.]);
        for rule in QuerySourceRule::ALL {
            assert_eq!(QuerySourceRule::from_name(rule.name()).unwrap(), rule);
            assert_eq!(rule.winner(&o, &a, &b, &a, &a), None);
            assert_eq!(rule.winner(&o, &a, &a, &a, &b), None);
            assert_eq!(rule.winner(&o, &a, &b, &a, &b), Some(0));
            for bad in [o, [0., 0.], [1., 1e-9], [-1., 2.]] {
                assert_eq!(rule.winner(&o, &a, &b, &bad, &b), None);
                assert_eq!(rule.winner(&o, &bad, &b, &a, &b), None);
            }
            assert_eq!(
                rule.winner(&[2., 0.], &[12., 9.], &[8., -6.], &a, &b),
                Some(0)
            );
        }
        assert!(QuerySourceRule::from_name("Cosine").is_err());
    }
}

// SPDX-License-Identifier: AGPL-3.0-or-later
//! Read a cue directly against nearby labeled directions, not an alias proxy.
use super::super::groups;
use super::{carry, dot, neighbors, ray, unit, AngularGuard, CausalLmResult, EPS, MIN_ANCHORS};

/// Coordinate comparison for a local query field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum QueryFieldRule {
    /// Compare tangents in the original embedding coordinates (control).
    Ambient = 1,
    /// Move each tangent along the shortest arc to the matched anchor.
    Parallel = 2,
}

impl QueryFieldRule {
    pub fn name(self) -> &'static str {
        match self {
            Self::Ambient => "ambient",
            Self::Parallel => "parallel",
        }
    }

    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "ambient" => Ok(Self::Ambient),
            "parallel" => Ok(Self::Parallel),
            _ => Err("unknown query field rule".into()),
        }
    }

    pub(crate) fn from_tag(tag: u32) -> CausalLmResult<Self> {
        match tag {
            1 => Ok(Self::Ambient),
            2 => Ok(Self::Parallel),
            _ => Err("invalid query field rule".into()),
        }
    }
}

// Derived only after checking every token against the bound model. Keep IDs
// rather than allocating support_count * width vectors per deployment anchor.
#[derive(Debug)]
pub(crate) struct Index {
    guard: AngularGuard,
    rule: QueryFieldRule,
    neighborhoods: Vec<Vec<[usize; 3]>>,
}

impl Index {
    pub(crate) fn new<'a>(
        anchors: &[usize],
        contrasts: &[usize],
        rule: QueryFieldRule,
        max_turn: f64,
        word: impl Fn(usize) -> &'a [f32],
    ) -> CausalLmResult<Self> {
        let guard = AngularGuard::new(max_turn)?;
        groups::<1>(anchors)?;
        let labels = groups::<3>(contrasts)?;
        if labels.len() < MIN_ANCHORS {
            return Err("query field requires at least three labeled support anchors".into());
        }
        for &[k, p, n] in labels {
            let Some(s) = unit(word(k)) else {
                return Err("invalid query field support anchor".into());
            };
            let (Some(a), Some(b)) = (ray(&s, word(p)), ray(&s, word(n))) else {
                return Err("invalid query field contrast tangent".into());
            };
            if 1. - dot(&a, &b) <= EPS {
                return Err("indistinguishable query field contrast".into());
            }
        }
        let mut neighborhoods = Vec::with_capacity(anchors.len());
        for &id in anchors {
            let x = unit(word(id)).ok_or("invalid query field deployment anchor")?;
            neighborhoods.push(neighbors(&x, labels, &word));
        }
        if neighborhoods.iter().all(Vec::is_empty) {
            return Err("query field has no supported deployment anchors".into());
        }
        Ok(Self {
            guard,
            rule,
            neighborhoods,
        })
    }

    pub(crate) fn signal<'a>(
        &self,
        index: usize,
        anchor: &[f32],
        query: &[f32],
        word: &impl Fn(usize) -> &'a [f32],
    ) -> f64 {
        let selected = &self.neighborhoods[index];
        if selected.is_empty() {
            return 0.;
        }
        let Some(x) = unit(anchor) else { return 0. };
        let Some(q) = ray(&x, query) else { return 0. };
        let mut weakest: Option<f64> = None;
        for &[k, p, n] in selected {
            let Some(s) = unit(word(k)) else { return 0. };
            let (Some(mut pos), Some(mut neg)) = (ray(&s, word(p)), ray(&s, word(n))) else {
                return 0.;
            };
            if self.rule == QueryFieldRule::Parallel {
                carry(&s, &x, &mut pos);
                carry(&s, &x, &mut neg);
            }
            let a = dot(&q, &pos).clamp(-1., 1.);
            let b = dot(&q, &neg).clamp(-1., 1.);
            if !(self.guard.beats(a, b) || self.guard.beats(b, a)) {
                return 0.;
            }
            // Half the signed cosine gap is bounded by one even for
            // antipodal labels. A tie or a dissenting neighbor abstains.
            let gap = 0.5 * (a - b);
            if let Some(old) = weakest {
                if old.signum() != gap.signum() {
                    return 0.;
                }
                if old.abs() <= gap.abs() {
                    continue;
                }
            }
            weakest = Some(gap);
        }
        weakest.unwrap_or(0.)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use QueryFieldRule::{Ambient, Parallel};

    const X: [f32; 3] = [1., 0., 0.];
    const P: [f32; 3] = [2., 1., 0.];
    const N: [f32; 3] = [2., -1., 0.];

    #[test]
    fn both_signs_ties_and_missing_neighbors() -> CausalLmResult<()> {
        let mut table = [X, P, N].repeat(4);
        table.push(X);
        table.push([-1., 0., 0.]);
        let labels: Vec<_> = (0..12).collect();
        for rule in [Ambient, Parallel] {
            let word = |i: usize| &table[i][..];
            let field = Index::new(&[12, 13], &labels, rule, 0.008, word)?;
            for (query, expected) in [
                (P, 1.),
                (N, -1.),
                (X, 0.),
                ([2., 0., 1.], 0.),
                ([0.; 3], 0.),
                ([-1., 1., 0.], 0.),
            ] {
                assert_eq!(field.signal(0, &X, &query, &word), expected);
                assert_eq!(field.signal(1, &table[13], &query, &word), 0.);
            }
            let mut swapped = labels.clone();
            swapped.swap(10, 11);
            let dissent = Index::new(&[12], &swapped, rule, 0., word)?;
            assert_eq!(dissent.signal(0, &X, &P, &word), 0.);
            let weak = Index::new(&[12], &labels, rule, 0.1, word)?;
            assert_eq!(weak.signal(0, &X, &[1., 0.01, 1.], &word), 0.);
        }
        Ok(())
    }

    #[test]
    fn angle_and_strength_follow_the_weakest_contrast() -> CausalLmResult<()> {
        let mut t = [X, P, N].repeat(3);
        t.extend([X, P, [2., -3., 4.], X]);
        let labels: Vec<_> = (0..12).collect();
        let word = |i: usize| &t[i][..];
        let field = Index::new(&[12], &labels, Parallel, 0., word)?;
        assert!((field.signal(0, &X, &P, &word) - 0.8).abs() < 1e-12);
        assert!((field.signal(0, &X, &N, &word) + 0.8).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn ambient_and_parallel_can_disagree() -> CausalLmResult<()> {
        let mut t = [[3., 4., 0.], [-1., 7., -5.], [7., 1., 5.]].repeat(3);
        t.push(X);
        let labels: Vec<_> = (0..9).collect();
        let word = |i: usize| &t[i][..];
        let score = |r| -> CausalLmResult<f64> {
            let field = Index::new(&[9], &labels, r, 0.008, word)?;
            Ok(field.signal(0, &X, &[8., 4., 3.], &word))
        };
        assert!(score(Parallel)? > 0.14);
        assert!(score(Ambient)? < -0.08);
        Ok(())
    }

    #[test]
    fn invalid_banks_are_not_silently_truncated() {
        let mut t = [X, P, N].repeat(3);
        t.extend([X, [-1., 0., 0.]]);
        let labels: Vec<_> = (0..9).collect();
        let invalid = |t: &[[f32; 3]], ids: &[usize], c: &[usize], turn| {
            Index::new(ids, c, Parallel, turn, |i| &t[i]).is_err()
        };
        for c in [&labels[..6], &labels[..8], &[3, 4, 5, 0, 1, 2, 6, 7, 8][..]] {
            assert!(invalid(&t, &[9], c, 0.));
        }
        assert!(invalid(&t, &[9], &labels, f64::NAN));
        assert!(invalid(&t, &[10], &labels, 0.));
        assert!(invalid(&t, &[10, 9], &labels, 0.));
        for v in [P, X, [-1., 1., 0.], [0.; 3]] {
            t[2] = v;
            assert!(invalid(&t, &[9], &labels, 0.));
        }
    }
}

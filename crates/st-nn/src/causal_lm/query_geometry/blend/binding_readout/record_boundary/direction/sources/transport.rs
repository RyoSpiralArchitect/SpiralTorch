// SPDX-License-Identifier: AGPL-3.0-or-later
//! Infer a local alias orientation from labeled neighbors on the unit sphere.
use super::{drift::AngularGuard, CausalLmResult, Fallback, QueryBindingReadout, MIN_ANCHORS};

pub(super) mod queries;

const EPS: f64 = f32::EPSILON as f64;

impl QueryBindingReadout {
    /// Like `calibrate_guarded_record_direction`, but local fallback also
    /// requires both references to prefer the known alias to the outsider
    /// after spherical parallel transport from each of the nearest three
    /// support anchors (including ties). Assumes locally coherent directions.
    /// No label or neighbor lookup is needed after fitting.
    #[allow(clippy::too_many_arguments)]
    pub fn calibrate_transported_record_direction(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
        sources: &[usize],
        contrasts: &[usize],
        max_turn: f64,
    ) -> CausalLmResult<Self> {
        let guard = AngularGuard::new(max_turn)?;
        let (tokens, mode) = self
            .resolve_sources(sources, contrasts, guard, Fallback::Transport(guard))?
            .layout()?;
        self.fit_direction(ids, shape, targets, cue, &tokens, mode)
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn unit(v: &[f32]) -> Option<Vec<f64>> {
    let len = v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    (len > 0. && len.is_finite()).then(|| v.iter().map(|&x| f64::from(x) / len).collect())
}

fn ray(o: &[f64], v: &[f32]) -> Option<Vec<f64>> {
    let mut r = unit(v)?;
    let radial = dot(o, &r);
    if radial <= 0. {
        return None;
    }
    for (x, a) in r.iter_mut().zip(o) {
        *x -= radial * a;
    }
    let len = dot(&r, &r).sqrt();
    if len <= EPS {
        return None;
    }
    for x in &mut r {
        *x /= len;
    }
    Some(r)
}

// Parallel transport of v at s along the shorter great circle to x:
// v - (v.x)/(1+s.x) * (s+x). We only use s.x > 0.
fn carry(s: &[f64], x: &[f64], v: &mut [f64]) {
    let scale = dot(v, x) / (1. + dot(s, x));
    for ((a, b), c) in v.iter_mut().zip(s).zip(x) {
        *a -= scale * (b + c);
    }
}

fn neighbors<'a>(
    x: &[f64],
    labels: &[[usize; 3]],
    word: &impl Fn(usize) -> &'a [f32],
) -> Vec<[usize; 3]> {
    // Rank before inspecting labels. Never replace a dissenting neighbor
    // with a more distant one, or use token order to break boundary ties.
    let mut neighbors = Vec::new();
    for &[k, p, n] in labels {
        let (mut projection, mut norm_sq) = (0., 0.);
        for (&u, &v) in x.iter().zip(word(k)) {
            let v = f64::from(v);
            projection += u * v;
            norm_sq += v * v;
        }
        if projection > 0. {
            neighbors.push((projection / norm_sq.sqrt(), [k, p, n]));
        }
    }
    if neighbors.len() < MIN_ANCHORS {
        return Vec::new();
    }
    let (_, third, _) =
        neighbors.select_nth_unstable_by(MIN_ANCHORS - 1, |a, b| b.0.total_cmp(&a.0));
    let cutoff = third.0;

    neighbors
        .into_iter()
        .filter(|(similarity, _)| similarity + EPS >= cutoff)
        .map(|(_, ids)| ids)
        .collect()
}

pub(super) struct Field {
    guard: AngularGuard,
    labels: Vec<[usize; 3]>,
}

impl Field {
    pub(super) fn new(guard: AngularGuard) -> Self {
        Self {
            guard,
            labels: Vec::new(),
        }
    }

    pub(super) fn push(&mut self, contrast: [usize; 3]) {
        self.labels.push(contrast);
    }

    pub(super) fn accepts<'a>(
        &self,
        o: &[f32],
        a: &[f32],
        b: &[f32],
        word: &impl Fn(usize) -> &'a [f32],
    ) -> bool {
        let Some(x) = unit(o) else { return false };
        let (Some(a), Some(b)) = (ray(&x, a), ray(&x, b)) else {
            return false;
        };

        let selected = neighbors(&x, &self.labels, word);
        if selected.is_empty() {
            return false;
        }
        for [k, p, n] in selected {
            let Some(s) = unit(word(k)) else { return false };
            let (Some(mut positive), Some(mut negative)) = (ray(&s, word(p)), ray(&s, word(n)))
            else {
                return false;
            };
            carry(&s, &x, &mut positive);
            carry(&s, &x, &mut negative);
            for r in [&a, &b] {
                if !self.guard.beats(
                    dot(r, &positive).clamp(-1., 1.),
                    dot(r, &negative).clamp(-1., 1.),
                ) {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::plan;
    use super::*;

    const X: [f32; 3] = [1., 0., 0.];
    const A: [f32; 3] = [4., 1., 0.];
    const B: [f32; 3] = [2., 1., 0.];
    const NEG: [f32; 3] = [4., -1., 0.];

    #[test]
    fn great_circle_transport_can_reverse_the_ambient_vote() -> CausalLmResult<()> {
        let s = unit(&[3., 4., 0.]).unwrap();
        let x = unit(&X).unwrap();
        let a = [8., 4., 3.];
        let pos = [-1., 7., -5.];
        let neg = [7., 1., 5.];
        let u = ray(&x, &a).unwrap();
        let mut v = ray(&s, &pos).unwrap();
        let original = v.clone();
        assert!(dot(&u, &v) < -0.08);
        carry(&s, &x, &mut v);
        assert!(dot(&u, &v) > 0.14);
        assert!(dot(&v, &x).abs() < 1e-14);
        assert!((dot(&v, &v) - 1.).abs() < 1e-14);
        carry(&x, &s, &mut v);
        assert!(v.iter().zip(original).all(|(a, b)| (a - b).abs() < 1e-14));

        let mut field = Field::new(AngularGuard::new(0.008)?);
        let table = [[3., 4., 0.], pos, neg].repeat(3);
        for k in [0, 3, 6] {
            field.push([k, k + 1, k + 2]);
        }
        let word = |i: usize| &table[i][..];
        assert!(field.accepts(&X, &a, &a, &word));
        field.guard = AngularGuard::new(0.2)?;
        assert!(!field.accepts(&X, &a, &a, &word));
        Ok(())
    }

    #[test]
    fn neither_slot_nor_id_order_breaks_a_tie() -> CausalLmResult<()> {
        let mut field = Field::new(AngularGuard::new(0.)?);
        let mut t = [X, A, NEG].repeat(4);
        for k in [0, 3] {
            field.push([k, k + 1, k + 2]);
        }
        assert!(!field.accepts(&X, &A, &B, &|i| &t[i]));
        field.push([6, 7, 8]);
        assert!(field.accepts(&X, &A, &B, &|i| &t[i]));
        for v in [X, NEG, [0.; 3], [0., 1., 0.], [-1., 1., 0.]] {
            assert!(!field.accepts(&X, &A, &v, &|i| &t[i]));
            assert!(!field.accepts(&X, &v, &A, &|i| &t[i]));
        }
        field.push([9, 11, 10]);
        for _ in 0..4 {
            field.labels.rotate_left(1);
            assert!(!field.accepts(&X, &A, &B, &|i| &t[i]));
        }
        t[9] = [2., 0., 1.];
        assert!(field.accepts(&X, &A, &B, &|i| &t[i]));
        t[0] = [0., 1., 0.];
        t[3] = [-1., 0., 0.];
        assert!(!field.accepts(&X, &A, &B, &|i| &t[i]));
        Ok(())
    }

    #[test]
    fn contrast_orientation_is_local_to_a_source_pair() -> CausalLmResult<()> {
        let mut sources = Vec::new();
        let mut labels = Vec::new();
        let mut table = Vec::new();
        for other in 1..=3 {
            for j in 0..4 {
                let k = table.len();
                table.extend([X, A, if other == 3 { NEG } else { B }, A, NEG]);
                sources.push(if j == 2 {
                    [k, k + 2, other, k + 1, 0]
                } else {
                    [k, k + 1, 0, k + 2, other]
                });
                if j < 3 {
                    labels.push(if other == 2 {
                        [k, k + 4, k + 3]
                    } else {
                        [k, k + 3, k + 4]
                    });
                }
            }
        }
        let guard = AngularGuard::new(0.008)?;
        let run = |fallback| plan(&sources, &labels, guard, fallback, |i| &table[i]);
        let old = run(Fallback::Consensus)?;
        assert_eq!(old.triples, [15, 16, 17, 35, 36, 37]);
        let result = run(Fallback::Transport(guard))?;
        assert_eq!(result.pairs, [55, 56]);
        assert_eq!(old.pairs, result.pairs);
        assert_eq!(result.triples, [15, 16, 17]);
        Ok(())
    }
}

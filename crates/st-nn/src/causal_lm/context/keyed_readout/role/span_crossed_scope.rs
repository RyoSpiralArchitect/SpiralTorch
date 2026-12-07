//! Four matched declarations tie a modifier-placement swap to a uniform governor reversal.
use super::*;
use residual::Observed;
use std::collections::BTreeSet;

pub(super) fn partition(groups: &[[usize; 4]], pairs: &[[usize; 2]]) -> bool {
    if groups.is_empty() || groups.len() > 32 || groups.len() * 2 != pairs.len() {
        return false;
    }
    let edge = |[a, b]: [usize; 2]| [a.min(b), a.max(b)];
    let mut left: BTreeSet<_> = pairs.iter().copied().map(edge).collect();
    left.len() == pairs.len()
        && groups
            .iter()
            .all(|&[a, b, c, d]| left.remove(&edge([a, b])) && left.remove(&edge([c, d])))
        && left.is_empty()
}

fn governor_flip(a: &Observed<'_>, b: &Observed<'_>, side: usize) -> bool {
    let signature = |k: &Shared| (k.id, k.position, k.offsets);
    let names = a.keys.map(|k| k.id);
    let [x, y] = [a.fields(), b.fields()];
    let preamble_len = |r: &Observed<'_>| r.complete_prefix.len() - r.prefix.len() - 1;
    if a.keys.each_ref().map(signature) != b.keys.each_ref().map(signature)
        || x[side].len() != y[side].len()
        || x[1 - side] != y[1 - side]
        || a.complete_prefix[..preamble_len(a)] != b.complete_prefix[..preamble_len(b)]
    {
        return false;
    }
    let [Some(i), Some(j), Some(k)] = a.keys.map(|k| k.offsets[side].checked_sub(1)) else {
        return false;
    };
    let offsets = [i, j, k];
    let (u, v) = (x[side][offsets[0]], y[side][offsets[0]]);
    if u == v || names.contains(&u) || names.contains(&v) {
        return false;
    }
    x[side]
        .iter()
        .zip(y[side])
        .enumerate()
        .all(|(i, (&s, &t))| {
            if offsets.contains(&i) {
                (s, t) == (u, v)
            } else {
                s == t
            }
        })
}

pub(super) fn matched(obs: &[Observed<'_>], [i, j, k, l]: [usize; 4]) -> bool {
    let (a, b, c, d) = (&obs[i], &obs[j], &obs[k], &obs[l]);
    if !residual::swapped(a, b) || !residual::swapped(c, d) || a.y != d.y || b.y != c.y {
        return false;
    }
    let side = usize::from(a.prefix == b.prefix);
    governor_flip(a, c, side) && governor_flip(b, d, side)
}

/// log(1 + mean(exp(2 - margin_i))). A bad leg cannot be cancelled by a large opposing margin.
/// Returns loss and its exact four margin derivatives, with no differentiation through argmax.
pub(super) fn penalty(margins: [f64; 4]) -> (f64, [f64; 4]) {
    let terms = margins.map(|m| 2. - m - std::f64::consts::LN_2 * 2.);
    let peak = terms.into_iter().fold(0., f64::max);
    let numer = terms.map(|x| libm::exp(x - peak));
    let den = libm::exp(-peak) + numer.iter().sum::<f64>();
    (peak + libm::log(den), numer.map(|x| -x / den))
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Stored {
    pub(super) count: usize,
    loss_bits: [[u32; 2]; 2],
}

impl Stored {
    pub(super) fn new(count: usize, loss: [f64; 2]) -> Self {
        Self {
            count,
            loss_bits: loss.map(|v| [v.to_bits() as u32, (v.to_bits() >> 32) as u32]),
        }
    }
    pub(super) fn loss(&self) -> [f64; 2] {
        self.loss_bits
            .map(|[lo, hi]| f64::from_bits(u64::from(lo) | (u64::from(hi) << 32)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gradients_match_fd_and_weight_the_weakest_leg() {
        let m = [-4., 4., 2., -0.5];
        let (loss, grad) = penalty(m);
        assert!(grad[0].abs() > grad[1].abs() && loss > penalty([0.375; 4]).0);
        for j in 0..4 {
            let at = |d: f64| {
                let mut x = m;
                x[j] += d;
                penalty(x).0
            };
            assert!(((at(1e-5) - at(-1e-5)) / 2e-5 - grad[j]).abs() < 1e-9);
        }
        for z in [-1e4, 0., 2., 1e4] {
            let (loss, g) = penalty([z; 4]);
            let e = 2. - z;
            assert!((loss - (e.max(0.) + libm::log1p(libm::exp(-e.abs())))).abs() < 1e-10);
            assert!(g
                .into_iter()
                .all(|v| v.is_finite() && (-0.25..=0.).contains(&v)));
        }
    }
    #[test]
    fn groups_partition_the_registered_swap_pairs() {
        let p = [[1, 2], [4, 5], [8, 9], [11, 12]];
        assert!(partition(&[[2, 1, 5, 4], [8, 9, 12, 11]], &p));
        assert!(!partition(&[[1, 2, 4, 5], [1, 2, 11, 12]], &p));
        assert!(!partition(&[[1, 4, 2, 5], [8, 9, 11, 12]], &p));
        assert!(!partition(&[], &[]));
    }
    #[test]
    fn quartet_requires_actual_same_field_governor_replacement() {
        let header = [62, 10, 62, 11, 63, 12];
        let prefixes = [
            [1, 25, 40, 70, 10, 41, 70, 11, 70, 12, 13],
            [1, 25, 41, 70, 10, 40, 70, 11, 70, 12, 13],
            [1, 25, 40, 71, 10, 41, 71, 11, 71, 12, 13],
            [1, 25, 41, 71, 10, 40, 71, 11, 71, 12, 13],
        ];
        let rows = |pre: &[[usize; 11]; 4]| {
            // The observations borrow the immutable originals rather than rewriting the prefix metadata.
            let keys = std::array::from_fn(|i| Shared {
                id: 10 + i,
                position: [4, 7, 9][i],
                offsets: [[2, 5, 7][i], [1, 3, 5][i]],
            });
            let obs: Vec<_> = pre
                .iter()
                .enumerate()
                .map(|(i, p)| Observed {
                    complete_prefix: p,
                    prefix: p[2..10].to_vec(),
                    header: &header,
                    keys,
                    y: [0, 1, 1, 0][i],
                })
                .collect();
            matched(&obs, [0, 1, 2, 3])
        };
        assert!(rows(&prefixes));
        for pos in [0, 8] {
            let mut wrong = prefixes;
            wrong[2][pos] = 99;
            wrong[3][pos] = 99;
            assert!(!rows(&wrong));
        }
        assert!(!rows(&[prefixes[0], prefixes[1], prefixes[0], prefixes[1]]));
    }
    #[test]
    fn quartet_gradient_reaches_the_shared_feature_weights() {
        let mut table = Table::new(2, Feature::LocalScopeEffect);
        table.rows = vec![
            vec![0., 0.],
            vec![-0.3, 0.9],
            vec![0.7, 0.1],
            vec![0.4, -0.55],
        ];
        let c: [fit::Example; 5] = std::array::from_fn(|i| fit::Example {
            lexical: [0.2, -0.1, 0.4],
            m: [
                [1 + i % 3, (i + 2) % 4],
                [(2 + i) % 4, 1],
                [(i + 1) % 4, i % 4],
            ],
            y: [0, 1, 1, 0, 3][i],
        });
        let pass = |w: &[f64]| {
            fit::grouped_gradient(
                &table,
                &c,
                Mode::Both,
                w,
                0.,
                &[[0, 1], [2, 3]],
                residual::Objective::Aligned,
                None,
                &[[0, 1, 2, 3]],
                &fit::Auxiliary::default(),
            )
        };
        let w = [0.2, 0.55, -0.42, 0.3];
        let result = pass(&w);
        for j in 0..w.len() {
            let at = |delta: f64| {
                let mut v = w;
                v[j] += delta;
                let r = pass(&v);
                r.ce + r.pair
            };
            assert!(((at(1e-5) - at(-1e-5)) / 2e-5 - result.grad[j]).abs() < 1e-8);
        }
    }
}

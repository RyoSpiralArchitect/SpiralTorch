//! Contrast duplicate chronological observations using existing final-block KV values.
use super::super::source_plane::dot;
use super::*;

// In a single cached branch V is [head, physical step, channel], regardless of WPE ids.
fn tail_rows(values: &[f32], steps: usize, heads: usize, width: usize) -> CausalLmResult<Tensor> {
    if steps < 4
        || heads == 0
        || width == 0
        || width % heads != 0
        || steps.checked_mul(width) != Some(values.len())
    {
        return Err("invalid suffix occurrence value cache".into());
    }
    let dim = width / heads;
    let mut rows = Vec::with_capacity(4 * width);
    for t in steps - 4..steps {
        for h in 0..heads {
            let i = (h * steps + t) * dim;
            rows.extend_from_slice(&values[i..i + dim]);
        }
    }
    Ok(Tensor::from_vec(4, width, rows)?)
}

// An involution within each token's own occurrences. Unique tokens never move.
fn context_indices(ids: [usize; 4], reverse: bool) -> [usize; 4] {
    let mut index = [0, 1, 2, 3];
    if reverse {
        for i in 0..4 {
            if ids[..i].contains(&ids[i]) {
                continue;
            }
            let mut members = [0; 4];
            let mut count = 0;
            for j in i..4 {
                if ids[i] == ids[j] {
                    members[count] = j;
                    count += 1;
                }
            }
            for j in 0..count {
                index[members[j]] = members[count - 1 - j];
            }
        }
    }
    index
}

pub(super) fn contrasts(
    view: &NativeCausalLmBoundRoleReadout,
    reverse_on_descending_binding: bool,
    ids: [usize; 4],
    axes: &[Vec<f64>; 4],
) -> CausalLmResult<Vec<(usize, usize, Vec<f64>)>> {
    let mut pairs = Vec::new();
    if !(0..4).any(|i| ids[i + 1..].contains(&ids[i])) {
        return Ok(pairs);
    }
    let keyed = view.layout().0;
    let branch = &keyed.branch;
    let layer = branch
        .blocks
        .len()
        .checked_sub(1)
        .ok_or("missing suffix value cache")?;
    let width = keyed.width();
    let raw = tail_rows(
        &branch.blocks[layer].value,
        branch.steps,
        keyed.model.config.heads,
        width,
    )?;
    let projected = keyed.model.project_attention_output(layer, &raw)?;
    if projected.shape() != (4, width) || projected.data().iter().any(|x| !x.is_finite()) {
        return Err("invalid suffix occurrence projection".into());
    }
    let cached: Vec<_> = projected.data().chunks_exact(width).collect();
    let [a, b] = view.bound_token_ids();
    let rows = context_indices(ids, reverse_on_descending_binding && a > b).map(|idx| cached[idx]);
    for i in 0..4 {
        let peers = ids.iter().filter(|x| **x == ids[i]).count() - 1;
        for j in i + 1..4 {
            if ids[i] != ids[j] {
                continue;
            }
            let mut q: Vec<_> = rows[i]
                .iter()
                .zip(rows[j])
                .map(|(&a, &b)| f64::from(a) - f64::from(b))
                .collect();
            let parallel = dot(&axes[i], q.iter().copied());
            let scale = (norm(rows[i].iter().copied().map(f64::from))
                + norm(rows[j].iter().copied().map(f64::from)))
            .max(f64::from(f32::EPSILON))
                * peers as f64;
            for (x, u) in q.iter_mut().zip(&axes[i]) {
                *x = (*x - parallel * u) / scale;
            }
            pairs.push((i, j, q));
        }
    }
    Ok(pairs)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn permutation_reverses_only_equal_token_groups() {
        for (ids, want) in [
            ([1, 2, 3, 4], [0, 1, 2, 3]),
            ([2, 3, 2, 3], [2, 3, 0, 1]),
            ([2, 3, 2, 2], [3, 1, 2, 0]),
            ([5; 4], [3, 2, 1, 0]),
        ] {
            assert_eq!(context_indices(ids, false), [0, 1, 2, 3]);
            assert_eq!(context_indices(ids, true), want);
            for k in 0..4 {
                assert_eq!(ids[k], ids[want[k]]);
                assert_eq!(want[want[k]], k);
            }
        }
    }
    #[test]
    fn gathers_head_major_cache_in_physical_order_without_prefix_rows() {
        let values: Vec<_> = (0..24).map(|i| i as f32).collect();
        assert_eq!(
            tail_rows(&values, 6, 2, 4).unwrap().data(),
            &[4., 5., 16., 17., 6., 7., 18., 19., 8., 9., 20., 21., 10., 11., 22., 23.]
        );
        assert!(tail_rows(&values[..23], 6, 2, 4).is_err());
        assert!(tail_rows(&values, 6, 3, 4).is_err());
        assert!(tail_rows(&values, 3, 2, 8).is_err());
    }
}

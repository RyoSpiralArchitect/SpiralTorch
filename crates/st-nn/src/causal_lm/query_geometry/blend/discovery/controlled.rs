// SPDX-License-Identifier: AGPL-3.0-or-later
//! Use a supplied factorial design instead of guessing which attribute matters.
use super::*;

impl QueryGeometryBlend {
    /// Learn answer pairs from consecutive quartets of supervised windows:
    /// `[off-A, on-A, off-B, on-B]`. A/B is a negative control. The four
    /// treatments must use distinct IDs at one common prompt position.
    /// Count a context once, and only if a within-quartet switch changed
    /// the answer. Return no pairs if controls change answers, support is
    /// insufficient or partners conflict. Malformed designs are errors.
    pub fn discover_controlled_mass_pairs(
        &self,
        windows: &[usize],
        shape: [usize; 2],
        min_contexts: usize,
    ) -> CausalLmResult<Vec<usize>> {
        self.check_discovery_ids(windows, shape, min_contexts)?;
        controlled(windows, shape[1], min_contexts)
    }
}

#[derive(Default)]
struct Evidence {
    labels: BTreeSet<usize>,
    switched: bool,
}

fn controlled(windows: &[usize], width: usize, min_contexts: usize) -> CausalLmResult<Vec<usize>> {
    if windows.len() % (4 * width) != 0 {
        return Err("controlled discovery needs complete quartets".into());
    }
    let (_, n_answers) = supervised_prompts(windows, width)?;
    let mut column = None;
    let mut neighbors = BTreeMap::new();
    let mut evidence = BTreeMap::new();
    let mut invariant = true;
    let last = width - 1;
    for block in windows.chunks_exact(4 * width) {
        let rows: [_; 4] = std::array::from_fn(|i| &block[i * width..(i + 1) * width]);
        let prompt = &rows[0][..last];
        let mut varying = (0..last).filter(|&j| rows[1..].iter().any(|r| r[j] != prompt[j]));
        let site = varying.next().ok_or("quartet has no intervention")?;
        let ids = rows.map(|r| r[site]);
        if varying.next().is_some()
            || *column.get_or_insert(site) != site
            || ids.iter().enumerate().any(|(i, id)| ids[..i].contains(id))
        {
            return Err("expected four distinct treatments at one common prompt site".into());
        }
        // Flipping either axis is harmless. Exchanging axes or assigning a
        // different partner to a reused treatment changes the experiment.
        for (i, id) in ids.iter().enumerate() {
            let axes = [ids[i ^ 1], ids[i ^ 2]];
            if neighbors.insert(*id, axes).is_some_and(|old| old != axes) {
                return Err("inconsistent intervention or control pairing".into());
            }
        }
        let [a, b, c, d] = rows.map(|r| r[last]);
        invariant &= a == c && b == d;
        let outside = (&prompt[..site], &prompt[site + 1..]);
        let context = evidence.entry(outside).or_insert_with(Evidence::default);
        context.labels.extend([a, b, c, d]);
        context.switched |= a != b;
    }
    if !invariant || evidence.values().any(|e| e.labels.len() > 2) {
        return Ok(Vec::new());
    }
    // Two constant quartets with different labels are not a switch.
    let contrasts = evidence.into_values().filter(|e| e.switched).map(|e| {
        let mut labels = e.labels.into_iter();
        (labels.next().unwrap(), labels.next(), 1)
    });
    Ok(supported_matching(contrasts, n_answers, min_contexts)
        .map(|(_, pairs)| pairs)
        .unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(context: usize, offset: usize, labels: [usize; 4]) -> Vec<usize> {
        labels
            .into_iter()
            .enumerate()
            .flat_map(|(i, label)| [context, offset + i, label])
            .collect()
    }

    #[test]
    fn require_actual_switches_not_marginal_variation() {
        let mut rows = Vec::new();
        for context in 0..8 {
            rows.extend(block(context, 10, [2; 4]));
            rows.extend(block(context, 14, [7; 4]));
        }
        assert_eq!(discover(&rows, 3, 2).unwrap(), [2, 7]);
        assert!(controlled(&rows, 3, 2).unwrap().is_empty());
        rows.extend(block(0, 20, [2, 7, 2, 7]).repeat(12));
        rows.extend(block(0, 24, [7, 2, 7, 2]));
        assert!(controlled(&rows, 3, 2).unwrap().is_empty());
        rows.extend(block(1, 20, [7, 2, 7, 2]));
        assert_eq!(controlled(&rows, 3, 2).unwrap(), [2, 7]);
        rows.extend(block(2, 20, [2, 7, 7, 2]));
        assert!(controlled(&rows, 3, 2).unwrap().is_empty());
    }

    #[test]
    fn validate_design_even_after_a_failed_control() {
        let base = block(1, 10, [3, 3, 5, 5]);
        let mut mixed = block(2, 10, [3, 5, 3, 5]);
        mixed.swap(4, 7);
        assert!(controlled(&[base.clone(), mixed].concat(), 3, 2).is_err());
        let swapped = block(2, 10, [3, 5, 3, 5])
            .chunks_exact(3)
            .flat_map(|r| [r[1], r[0], r[2]])
            .collect::<Vec<_>>();
        assert!(controlled(&[base.clone(), swapped].concat(), 3, 2).is_err());
        assert!(controlled(&base[..9], 3, 2).is_err());
        assert!(controlled(&[base, block(1, 10, [5; 4])].concat(), 3, 2).is_err());
    }

    #[test]
    fn every_observed_label_needs_a_unique_supported_partner() {
        let rows = [block(0, 10, [7, 2, 7, 2]), block(1, 10, [2, 7, 2, 7])].concat();
        for extra in [
            block(2, 10, [8; 4]),
            block(2, 10, [2, 8, 2, 8]),
            block(1, 20, [8; 4]),
        ] {
            assert!(controlled(&[rows.clone(), extra].concat(), 3, 2)
                .unwrap()
                .is_empty());
        }
    }
}

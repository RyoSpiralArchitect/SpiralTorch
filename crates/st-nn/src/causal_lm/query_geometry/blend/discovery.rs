// SPDX-License-Identifier: AGPL-3.0-or-later
//! Discover a disjoint answer matching from exact training contrasts.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

mod controlled;

impl QueryGeometryBlend {
    /// Bound snapshot size and total context-key lengths across the site scan.
    pub fn mass_discovery_input_count(
        &self,
        [rows, width]: [usize; 2],
        min_contexts: usize,
    ) -> CausalLmResult<usize> {
        if rows == 0
            || width < 2
            || width - 1 > self.experts[0].model.config.positions
            || min_contexts < 2
        {
            return Err("expected supervised windows and at least two contexts per pair".into());
        }
        rows.checked_mul(width)
            .filter(|&n| n <= 65_536 && n <= 4_194_304 / (width - 1))
            .ok_or_else(|| "mass discovery window budget exceeded".into())
    }

    /// Scan each prompt position as the sole varying site. The last column
    /// is the supervised answer. Return flat ordered pairs, or an empty vector
    /// for incomplete evidence or equally supported, incompatible matchings.
    /// Fit once on training rows; reuse the result for both loss and readout.
    pub fn discover_mass_pairs(
        &self,
        windows: &[usize],
        shape: [usize; 2],
        min_contexts: usize,
    ) -> CausalLmResult<Vec<usize>> {
        self.check_discovery_ids(windows, shape, min_contexts)?;
        discover(windows, shape[1], min_contexts)
    }

    fn check_discovery_ids(
        &self,
        windows: &[usize],
        shape: [usize; 2],
        min_contexts: usize,
    ) -> CausalLmResult<()> {
        let expected = self.mass_discovery_input_count(shape, min_contexts)?;
        let vocab = self.pair_mass_logit_count(1)?;
        if windows.len() != expected || windows.iter().any(|&x| x >= vocab) {
            return Err("invalid mass discovery windows".into());
        }
        Ok(())
    }
}

fn supervised_prompts(
    windows: &[usize],
    width: usize,
) -> CausalLmResult<(BTreeMap<&[usize], usize>, usize)> {
    let mut prompts = BTreeMap::new();
    let mut answers = BTreeSet::new();
    for row in windows.chunks_exact(width) {
        let (answer, prompt) = row.split_last().unwrap();
        if prompts
            .insert(prompt, *answer)
            .is_some_and(|old| old != *answer)
        {
            return Err("one prompt has contradictory answers".into());
        }
        answers.insert(*answer);
    }
    Ok((prompts, answers.len()))
}

fn discover(windows: &[usize], width: usize, min_contexts: usize) -> CausalLmResult<Vec<usize>> {
    let (prompts, n_answers) = supervised_prompts(windows, width)?;
    if n_answers % 2 != 0 {
        return Ok(Vec::new());
    }
    let mut best = Vec::new();
    let mut covered = 0;
    for site in 0..width - 1 {
        let Some((count, pairs)) = matching(&prompts, site, n_answers, min_contexts) else {
            continue;
        };
        if count > covered {
            covered = count;
            best = pairs;
        } else if count == covered && pairs != best {
            // Keep the high-water mark so a later tied site cannot break a tie.
            best.clear();
        }
    }
    Ok(best)
}

fn matching(
    prompts: &BTreeMap<&[usize], usize>,
    site: usize,
    n_answers: usize,
    min_contexts: usize,
) -> Option<(usize, Vec<usize>)> {
    // Borrow both halves of the key; no sentinel ID or per-window copies.
    let mut contexts = BTreeMap::new();
    for (&prompt, &answer) in prompts {
        let key = (&prompt[..site], &prompt[site + 1..]);
        let (first, second, count) = contexts.entry(key).or_insert((answer, None, 0));
        if answer != *first && *second.get_or_insert(answer) != answer {
            return None;
        }
        *count += 1;
    }
    supported_matching(contexts.into_values(), n_answers, min_contexts)
}

fn supported_matching(
    contexts: impl Iterator<Item = (usize, Option<usize>, usize)>,
    n_answers: usize,
    min_contexts: usize,
) -> Option<(usize, Vec<usize>)> {
    let mut partner = BTreeMap::new();
    let mut support = BTreeMap::new();
    let mut covered = 0;
    for (a, other, count) in contexts {
        let Some(b) = other else { continue };
        if partner.insert(a, b).is_some_and(|old| old != b)
            || partner.insert(b, a).is_some_and(|old| old != a)
        {
            return None;
        }
        *support.entry([a.min(b), a.max(b)]).or_insert(0) += 1;
        covered += count;
    }
    if partner.len() != n_answers || support.values().any(|&n| n < min_contexts) {
        return None;
    }
    Some((covered, support.into_keys().flatten().collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_prompts_do_not_add_evidence() {
        let rows = [
            0, 0, 50, 0, 1, 3, 1, 2, 8, 1, 3, 27, 2, 4, 3, 2, 5, 50, 3, 6, 27, 3, 7, 8,
        ];
        assert_eq!(discover(&rows, 3, 2).unwrap(), [3, 50, 8, 27]);
        assert!(discover(&rows.repeat(8), 3, 3).unwrap().is_empty());
        let mut bad = rows.to_vec();
        bad.extend([0, 0, 3]);
        assert!(discover(&bad, 3, 2).is_err());
        let mut extra = rows.to_vec();
        extra.extend([4, 8, 10, 5, 9, 11]);
        assert!(discover(&extra, 3, 2).unwrap().is_empty());
        for new_rows in [vec![0, 8, 8], vec![4, 8, 3, 4, 9, 27]] {
            let mut multi = rows.to_vec();
            multi.extend(new_rows);
            assert!(discover(&multi, 3, 2).unwrap().is_empty());
        }
    }

    #[test]
    fn conflicting_best_sites_abstain_even_when_one_map_repeats() {
        let mut grid = Vec::new();
        for x in 0..2 {
            for y in 0..2 {
                for z in 0..2 {
                    grid.extend([x, y, z, 2 * (x ^ z) + y]);
                }
            }
        }
        assert!(discover(&grid, 4, 2).unwrap().is_empty());
        // Two x-only contrasts break the tie without new y or z votes.
        grid.extend([0, 3, 3, 0, 1, 3, 3, 2, 0, 4, 4, 1, 1, 4, 4, 3]);
        assert_eq!(discover(&grid, 4, 2).unwrap(), [0, 2, 1, 3]);
    }
}

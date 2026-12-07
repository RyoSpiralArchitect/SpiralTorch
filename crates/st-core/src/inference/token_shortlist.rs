//! Exact raw-logit shortlists. Callers validate finite scores and 1 <= k <= len first.
use std::cmp::Ordering;

fn rank<T: PartialOrd>(a: usize, b: usize, scores: &[T]) -> Ordering {
    // Numeric comparison intentionally treats -0 and +0 as equal.
    scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b))
}

pub(super) fn best_id<T: PartialOrd>(scores: &[T]) -> usize {
    let mut best = 0;
    for id in 1..scores.len() {
        if scores[id] > scores[best] {
            best = id;
        }
    }
    best
}

fn keep_k<T: PartialOrd>(ids: &mut Vec<usize>, scores: &[T], k: usize) -> usize {
    let cutoff = *ids
        .select_nth_unstable_by(k - 1, |&a, &b| rank(a, b, scores))
        .1;
    ids.truncate(k);
    cutoff
}

fn bounded<T: PartialOrd>(scores: &[T], k: usize) -> Vec<usize> {
    let end = scores.len() - k;
    let mut ids = Vec::with_capacity(2 * k);
    ids.extend(0..k);
    ids.extend(end..scores.len());
    let mut cutoff = keep_k(&mut ids, scores, k);
    let mut id = k;
    while id < end {
        let threshold = &scores[cutoff];
        // The seeds come from both ends, so an earlier ID can still win a tie.
        while id < end && ids.len() < 2 * k {
            let value = &scores[id];
            if value > threshold || (id < cutoff && value == threshold) {
                ids.push(id);
            }
            id += 1;
        }
        if ids.len() == k {
            break;
        }
        if ids.len() == 2 * k {
            let first = ids[k];
            // A whole consecutive ascending run can replace many compactions.
            // Its best k are the high tail plus the earliest equal-cutoff IDs.
            if id - first == k && scores[first..id].is_sorted_by(|a, b| a <= b) {
                let mut next = id;
                while next < end && scores[next] >= scores[next - 1] {
                    next += 1;
                }
                if next != id {
                    let pivot = next - k;
                    let floor = &scores[pivot];
                    let start = first + scores[first..pivot].partition_point(|v| v < floor);
                    let ties = scores[pivot..next].partition_point(|v| v == floor);
                    ids.truncate(k);
                    ids.extend(start..start + ties);
                    ids.extend(pivot + ties..next);
                    id = next;
                }
            }
        }
        cutoff = keep_k(&mut ids, scores, k);
    }
    ids
}

pub(super) fn raw_shortlist<T: PartialOrd>(scores: &[T], k: usize) -> Vec<usize> {
    if k == 1 {
        return vec![best_id(scores)];
    }
    if k <= scores.len() / 8 {
        return bounded(scores, k);
    }
    let mut ids: Vec<_> = (0..scores.len()).collect();
    if k < ids.len() {
        ids.select_nth_unstable_by(k - 1, |&a, &b| rank(a, b, scores));
        ids.truncate(k);
    }
    ids
}

pub(super) fn raw_top_k<T: PartialOrd>(scores: &[T], k: usize) -> Vec<usize> {
    let mut ids = raw_shortlist(scores, k);
    ids.sort_unstable_by(|&a, &b| rank(a, b, scores));
    ids
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check<T: PartialOrd>(s: &[T], k: usize) {
        let mut reference: Vec<_> = (0..s.len()).collect();
        reference.sort_unstable_by(|&a, &b| s[b].partial_cmp(&s[a]).unwrap().then(a.cmp(&b)));
        assert_eq!(raw_top_k(s, k), reference[..k]);
    }

    #[test]
    fn exact_at_every_cut_and_across_multiple_compactions() {
        for n in [1, 2, 15, 16, 17, 47, 64, 71, 72, 73, 193, 513] {
            let ascending: Vec<_> = (0..n).map(|i| (i / 3) as f32).collect();
            let descending: Vec<_> = ascending.iter().rev().copied().collect();
            let mixed: Vec<_> = (0..n)
                .map(|i| match (i * 13 + i / 5) % 17 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => f32::MAX,
                    3 => -f32::MAX,
                    x => (x as f32 - 7.) % 4.,
                })
                .collect();
            for s in [&ascending, &descending, &mixed] {
                for k in 1..=n {
                    check(s, k);
                }
            }
        }
    }

    #[test]
    fn preserves_f64_precision_signed_zeros_and_late_cutoff_ties() {
        let base = 1.0f64.to_bits();
        let rows: Vec<_> = (0..1103)
            .map(|i| {
                [
                    1.,
                    f64::from_bits(base + 1),
                    f64::from_bits(base - 1),
                    -0.,
                    0.,
                ][(i * 7 + i / 13) % 5]
            })
            .collect();
        for k in [1, 2, 8, 63, 64, 137, 138, 139, 1103] {
            check(&rows, k);
        }
        let zeros: Vec<_> = (0..50257)
            .map(|i| if i % 2 == 0 { -0.0 } else { 0.0 })
            .collect();
        assert_eq!(raw_top_k(&zeros, 64), (0..64).collect::<Vec<_>>());
    }

    #[test]
    fn sparse_and_dense_branches_match_on_repeated_and_irregular_finite_bits() {
        let mut state = 0x5ca1_ab1eu32;
        for n in [511, 512, 513, 1537] {
            for mode in 0..4 {
                let z: Vec<_> = (0..n)
                    .map(|i| {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        match mode {
                            0 => f32::from_bits(state & 0xfeff_ffff),
                            1 => ((state >> 25) as f32) - 64.,
                            2 => (i / 29) as f32 - ((state % 13) as f32),
                            _ => {
                                if (state & 7) == 0 {
                                    f32::from_bits(1)
                                } else {
                                    -0.
                                }
                            }
                        }
                    })
                    .collect();
                for k in [2, 3, 7, 31, 63, 64, 65, n / 8, n / 8 + 1, n - 1] {
                    check(&z, k);
                }
            }
        }
    }

    #[test]
    fn earlier_cutoff_ties_displace_right_seeds_and_middle_runs() {
        for n in [513, 1057, 2048] {
            let mountain: Vec<_> = (0..n).map(|i| (i.min(n - 1 - i) / 9) as f32).collect();
            let mut end_ties = vec![0.0f32; n];
            end_ties[n - 64..].fill(5.0);
            end_ties[91..176].fill(5.0);
            for k in [2, 3, 7, 32, 63, 64] {
                check(&mountain, k);
                check(&end_ties, k);
            }
        }
    }
}

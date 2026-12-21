use super::*;

fn cases(spec: &[(f64, f64, f64, f64)]) -> BTreeMap<[u8; 32], CollectedPair> {
    spec.iter()
        .enumerate()
        .map(|(i, &(s, a, src, closed))| {
            (
                [i as u8; 32],
                CollectedPair {
                    index: i,
                    lengths: [1; 2],
                    eligible: true,
                    concordant: None,
                    rows: [
                        Observation {
                            precise: None,
                            score: s / 1024.,
                            alignment: a,
                            cut: 0.,
                            source: src,
                            ordinary: src,
                            response: closed,
                        },
                        Observation {
                            precise: None,
                            score: 0.,
                            alignment: 0.,
                            cut: 0.,
                            source: 1.,
                            ordinary: 1.,
                            response: 1.,
                        },
                    ],
                },
            )
        })
        .collect()
}

fn check_grid(all: &BTreeMap<[u8; 32], CollectedPair>, cap: i16, obj: InstructionObjective) -> u16 {
    // All coefficient ticks and all requested radii, independent of production cell boundaries.
    let mut tracks = Vec::new();
    for (key, omitted) in all {
        let train: Vec<_> = all
            .iter()
            .filter(|(k, _)| *k != key)
            .flat_map(|(_, p)| &p.rows)
            .collect();
        let mask = |t: i16| {
            train
                .iter()
                .map(|r| r.score + (f64::from(t) / 1024.) * r.alignment > r.cut)
                .collect::<Vec<_>>()
        };
        let loss = |t: i16| {
            train
                .iter()
                .zip(mask(t))
                .map(|(r, on)| if on { r.source } else { r.closed_cost(obj) })
                .sum::<f64>()
        };
        let near = (-cap..=cap)
            .min_by(|a, b| {
                loss(*a)
                    .total_cmp(&loss(*b))
                    .then_with(|| (a.unsigned_abs(), a).cmp(&(b.unsigned_abs(), b)))
            })
            .unwrap();
        let cell: Vec<_> = (-cap..=cap).filter(|t| mask(*t) == mask(near)).collect();
        let segment = [cell[0], *cell.last().unwrap()];
        for r in &omitted.rows {
            let at = |rad: u16| {
                let t = if near == 0 {
                    0
                } else {
                    *cell
                        .iter()
                        .min_by_key(|&&t| {
                            (
                                i32::from(rad)
                                    .saturating_sub(i32::from((t - segment[0]).min(segment[1] - t)))
                                    .max(0),
                                t.unsigned_abs(),
                                t,
                            )
                        })
                        .unwrap()
                };
                r.score + (f64::from(t) / 1024.) * r.alignment > r.cut
            };
            tracks.push((
                (0..=cap as u16).map(at).collect::<Vec<_>>(),
                [r.closed_cost(obj), r.source],
            ));
        }
    }
    let (pick, bands) = calibrate(all, cap, obj).unwrap();
    let mut winner = 0;
    let mut best = f64::INFINITY;
    for rad in 0..=cap as usize {
        let here: Vec<_> = bands
            .iter()
            .filter(|b| (b.radius_interval[0]..=b.radius_interval[1]).contains(&(rad as u16)))
            .collect();
        assert_eq!(here.len(), 1);
        let b = here[0];
        let value = tracks
            .iter()
            .map(|(xs, c)| c[usize::from(xs[rad])])
            .sum::<f64>()
            / tracks.len() as f64;
        assert_eq!(b.mean_omitted_cost, value);
        assert_eq!(
            b.changed_commands_vs_zero_radius,
            tracks.iter().filter(|(xs, _)| xs[rad] != xs[0]).count()
        );
        if rad > 0 {
            assert_eq!(
                rad == usize::from(b.radius_interval[0]),
                tracks.iter().any(|(xs, _)| xs[rad] != xs[rad - 1])
            );
        }
        if value < best {
            best = value;
            winner = rad;
        }
    }
    assert_eq!(usize::from(pick), winner);
    assert!(bands.len() <= 1 + 2 * all.len());
    pick
}

#[test]
fn learns_the_first_useful_radius_with_either_signed_axis_and_strict_ties() {
    for sign in [-1., 1.] {
        let all = cases(&[(-2., sign, 0., 1.), (-4., sign, 0., 1.)]);
        assert_eq!(check_grid(&all, 12, InstructionObjective::Response), 2);
        assert_eq!(check_grid(&all, 12, InstructionObjective::Ordinary), 0);
        assert_eq!(check_grid(&all, 0, InstructionObjective::Response), 0);
    }
}

#[test]
fn compact_curve_matches_every_radius_with_clipping_conflicts_and_noops() {
    for sign in [-1., 1.] {
        let all = cases(&[
            (-1., sign, 1., 4.),
            (-7., sign, 3., 0.),
            (0., -sign, 4., 1.),
            (-6., sign / 2., 2., 8.),
            (-2., sign, 0., 1.),
            (-2., sign, 0., 1.),
            (3., 0., 1., 1.),
            (-3., -sign, 4., 1.),
        ]);
        for obj in [
            InstructionObjective::Ordinary,
            InstructionObjective::Response,
        ] {
            for cap in [0, 1, 7, 32] {
                check_grid(&all, cap, obj);
            }
        }
    }
    assert!(calibrate(&cases(&[]), 32, InstructionObjective::Response).is_err());
    assert!(calibrate(
        &cases(&[(0., 1., 0., 1.)]),
        32,
        InstructionObjective::Response
    )
    .is_err());
}

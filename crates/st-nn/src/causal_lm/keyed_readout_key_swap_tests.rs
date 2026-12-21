use super::*;

#[test]
fn migrating_a_trained_address_never_reanchors_its_differential_gain() {
    use CausalLmSuffixKeyValueInit::Keep;
    let m = model();
    let p = m
        .prepare_bound_role_prefix(
            SITE,
            &[2, 1, 5],
            CAP,
            CausalLmRoleBinding {
                positions: [0, 2],
                axes: vec![0, 1, 2, 3],
            },
        )
        .unwrap();
    let v = p.bind_suffix(&[2, 2, 5, 4, 6, 1, 6], route()).unwrap();
    let bare = residual(&v)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_modulation(Cue)
        .unwrap();
    let warm = mod_weights(
        &weighted(&bare, [1., 0.5, 2., -1.]).unwrap(),
        [-1., 0.25, 1., 0.5],
    )
    .unwrap();
    assert!(warm.with_observed_suffix_key_source().is_err());
    assert!(warm
        .with_suffix_occurrence_contrast()
        .unwrap()
        .with_observed_suffix_key_source()
        .is_err());
    for (mode, slots) in [(Aligned, [0, 2]), (BoundOrderControl, [2, 0])] {
        let c = case(&v, 4);
        let train = |a: &NativeCausalLmBoundRoleArtifact| {
            a.propose_suffix_readout_step(&[&c], 0.125)
                .unwrap()
                .artifact
                .unwrap()
        };
        let fixed = train(
            &warm
                .with_suffix_key_value_readout([1, 2], slots, mode)
                .unwrap(),
        );
        let direct = train(
            &warm
                .with_observed_suffix_key_value_readout(slots, mode, Keep)
                .unwrap(),
        );
        let before = fixed.to_json().unwrap();
        let next = fixed.with_observed_suffix_key_source().unwrap();
        assert_eq!(fixed.to_json().unwrap(), before);
        assert_eq!(next.to_json().unwrap(), direct.to_json().unwrap());
        assert_eq!(
            next.with_observed_suffix_key_source()
                .unwrap()
                .artifact_id(),
            next.artifact_id()
        );
        let reset = fixed
            .without_suffix_key_value_readout()
            .unwrap()
            .with_observed_suffix_key_value_readout(slots, mode, Keep)
            .unwrap();
        assert_ne!(next.artifact_id(), reset.artifact_id());
    }
}

#[test]
fn observed_headers_shift_and_refuse_duplicates_without_changing_fixed_checkpoints() {
    use CausalLmSuffixKeyValueInit::Keep;
    let m = model();
    let p = m
        .prepare_bound_role_prefix(
            SITE,
            &[2, 1, 5],
            CAP,
            CausalLmRoleBinding {
                positions: [0, 2],
                axes: vec![0, 1, 2, 3],
            },
        )
        .unwrap();
    let old = [2, 2, 5, 0, 4, 6, 1, 6];
    let shift = [2, 0, 2, 5, 4, 6, 1, 6];
    let duplicates = [2, 2, 5, 2, 4, 6, 1, 6];
    let v = p.bind_suffix(&old, route()).unwrap();
    let a = residual(&v)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_modulation(Cue)
        .unwrap();
    let auto = a
        .with_observed_suffix_key_value_readout([0, 2], Aligned, Keep)
        .unwrap();
    let raw = auto.to_json().unwrap();
    assert!(raw.contains("artifact.v19") && !raw.contains("key_offsets"));
    assert_eq!(rehydrate(&raw).unwrap().artifact_id(), auto.artifact_id());
    for bad in [
        raw.replace("artifact.v19", "artifact.v18"),
        raw.replace("unique_bound_header", "guess"),
        raw.replace("\"key_source\":", "\"key_offsets\":[1,2],\"key_source\":"),
    ] {
        assert!(rehydrate(&bad).is_err());
    }
    let act = weighted(&auto, [0., 1., 0., -1.]).unwrap();
    let off = act.without_suffix_key_value_readout().unwrap();
    for (ids, keys) in [(&old, [1, 2]), (&shift, [2, 3])] {
        let v = p.bind_suffix(ids, route()).unwrap();
        let split = p
            .bind_suffix(&ids[..2], route())
            .unwrap()
            .with_suffix(&ids[2..])
            .unwrap();
        assert_eq!(
            v.observed_suffix_bound_keys().unwrap().located(),
            Some((keys, [2, 5]))
        );
        assert_eq!(
            split.observed_suffix_bound_keys().unwrap(),
            v.observed_suffix_bound_keys().unwrap()
        );
        let manual = a
            .with_suffix_key_value_readout(keys, [0, 2], Aligned)
            .unwrap();
        assert!(manual.to_json().unwrap().contains("artifact.v18"));
        let fixed = weighted(&manual, [0., 1., 0., -1.]).unwrap();
        assert_eq!(act.role_logits(&v).unwrap(), fixed.role_logits(&v).unwrap());
        assert_eq!(
            act.role_logits(&v).unwrap(),
            act.role_logits(&split).unwrap()
        );
        assert_ne!(act.role_logits(&v).unwrap(), off.role_logits(&v).unwrap());
        let pair = p
            .prepare_observed_suffix_key_swap_pair(ids, route(), [0, 2], [4, 1])
            .unwrap();
        let control = p
            .prepare_suffix_key_swap_pair(ids, route(), keys, [0, 2], [4, 1])
            .unwrap();
        assert_eq!(pair.preparation_ids(), control.preparation_ids());
        let spans = auto.with_suffix_value_spans(0, 6, 2, true).unwrap();
        assert!(auto.suffix_pairing_preflight(&[&pair], None).is_ok());
        assert!(spans.suffix_pairing_preflight(&[&pair], None).is_err());
        let pair = std::sync::Arc::new(pair);
        let begin = |parent: &NativeCausalLmBoundRoleArtifact| {
            parent.begin_suffix_ce_track(
                vec![pair.clone()],
                0.125,
                1.,
                crate::causal_lm::CausalLmSuffixCeGate::Observe,
                3,
                None,
            )
        };
        assert!(begin(&auto).is_ok());
        assert!(begin(&spans).is_err());
        let u = auto.propose_suffix_pair_ce_step(&[&pair], 0.25).unwrap();
        let f = manual
            .propose_suffix_pair_ce_step(&[&control], 0.25)
            .unwrap();
        assert_eq!(u.report.logp_gradient, f.report.logp_gradient);
        assert_eq!(u.report.trial_weights, f.report.trial_weights);
        assert_eq!(u.report.trial_nll, f.report.trial_nll);
        assert!(auto
            .propose_suffix_pair_margin_step(
                &[&pair],
                0.125,
                1.,
                CausalLmSuffixPairReduction::Worst,
                None
            )
            .is_ok());
    }
    let amb = p.bind_suffix(&duplicates, route()).unwrap();
    assert!(amb
        .observed_suffix_bound_keys()
        .unwrap()
        .located()
        .is_none());
    assert_eq!(
        act.role_logits(&amb).unwrap(),
        off.role_logits(&amb).unwrap()
    );
    assert!(p
        .prepare_observed_suffix_key_swap_pair(&duplicates, route(), [0, 2], [4, 1])
        .is_err());
    let bad = p
        .prepare_suffix_key_swap_pair(&duplicates, route(), [1, 2], [0, 2], [4, 1])
        .unwrap();
    assert!(auto
        .propose_suffix_pair_margin_step(
            &[&bad],
            0.125,
            1.,
            CausalLmSuffixPairReduction::Worst,
            None
        )
        .is_err());
}

#[test]
fn cached_key_pairs_are_exact_plain_ce_even_before_addressing() {
    let m = model();
    let p = prefix(&m);
    let left = [2, 2, 5, 4, 6, 1, 6];
    let right = [2, 5, 2, 4, 6, 1, 6];
    let views = [left, right].map(|z| p.bind_suffix(&z, route()).unwrap());
    let build = |labels| {
        p.prepare_suffix_key_swap_pair(&left, route(), [1, 2], [0, 2], labels)
            .unwrap()
    };
    let pair = build([4, 1]);
    let relabeled = build([1, 4]);
    let origin = residual(&views[0])
        .with_suffix_readout(Position, Scope)
        .unwrap();
    let addressed = origin
        .with_suffix_modulation(Cue)
        .unwrap()
        .with_suffix_key_value_readout([1, 2], [0, 2], Aligned)
        .unwrap();
    let cases = [case(&views[0], 4), case(&views[1], 1)];
    for art in [&origin, &addressed] {
        assert_eq!(
            pair.role_logits(art).unwrap(),
            views.each_ref().map(|v| art.role_logits(v).unwrap())
        );
        assert_eq!(
            pair.role_logits(art).unwrap(),
            relabeled.role_logits(art).unwrap()
        );
        let cached = art.propose_suffix_pair_ce_step(&[&pair], 0.125).unwrap();
        let direct = art
            .propose_suffix_readout_step(&cases.each_ref(), 0.125)
            .unwrap();
        assert_eq!(
            serde_json::to_vec(&cached.report).unwrap(),
            serde_json::to_vec(&direct.report).unwrap()
        );
        assert_eq!(
            cached.artifact.map(|x| x.to_json().unwrap()),
            direct.artifact.map(|x| x.to_json().unwrap())
        );
        assert!(art
            .propose_suffix_pair_ce_step(&[&pair, &relabeled], 0.125)
            .is_err());
        assert!(art.propose_suffix_pair_ce_step(&[], 0.125).is_err());
    }
}

#[test]
fn paired_loss_matches_direct_rows_and_all_gradients_in_both_pairings() {
    let m = model();
    let p = prefix(&m);
    let wires = [
        [2, 2, 5, 4, 6, 1, 6],
        [2, 5, 2, 4, 6, 1, 6],
        [2, 2, 5, 1, 6, 4, 6],
        [2, 5, 2, 1, 6, 4, 6],
    ];
    let views = wires.map(|ids| p.bind_suffix(&ids, route()).unwrap());
    let gold = [4, 1, 1, 4];
    let direct: Vec<_> = views.iter().zip(gold).map(|(v, t)| case(v, t)).collect();
    let rows: Vec<_> = direct.iter().collect();
    let pairs = [
        p.prepare_suffix_key_swap_pair(&wires[0], route(), [1, 2], [0, 2], [4, 1])
            .unwrap(),
        p.prepare_suffix_key_swap_pair(&wires[2], route(), [1, 2], [0, 2], [1, 4])
            .unwrap(),
    ];
    assert_eq!(
        pairs[0].preparation_ids(),
        [direct[0].preparation_id(), direct[1].preparation_id()]
    );
    let a = residual(&views[0])
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_modulation(Cue)
        .unwrap()
        .with_suffix_key_value_readout([1, 2], [0, 2], Aligned)
        .unwrap();
    let original = a.artifact_id().to_owned();
    let w = [0.25, -0.5, 0.125, 0.375, -0.25, 0.125, 0.5, 0.25];
    let weights = |w: [f32; 8]| {
        mod_weights(
            &weighted(&a, w[..4].try_into().unwrap()).unwrap(),
            w[4..].try_into().unwrap(),
        )
        .unwrap()
    };
    let at = weights(w);
    let old = at.propose_suffix_readout_step(&rows, 0.125).unwrap();
    let zero = at
        .propose_suffix_key_swap_step(&pairs.each_ref(), 0.125, 0., None)
        .unwrap();
    assert_eq!(old.report.deployed_id, zero.report.deployed_id);
    assert_eq!(old.report.logp_gradient, zero.report.logp_gradient);
    let guarded = at
        .propose_suffix_mass_guard_step(&pairs.each_ref(), 0.125, 1., None)
        .unwrap();
    let g = guarded.report.mass_guard.as_ref().unwrap();
    assert_eq!(
        g.probes[0].artifact_id,
        *old.report.trial_id.as_ref().unwrap()
    );
    assert!(g.probes.len() <= 3);
    let logmass = |t: &NativeCausalLmBoundRoleArtifact| {
        views
            .iter()
            .map(|v| {
                let z = t.role_logits(v).unwrap();
                let m = f64::from(*z.iter().max_by(|a, b| a.total_cmp(b)).unwrap());
                let e = |x: f32| (f64::from(x) - m).exp();
                ((e(z[1]) + e(z[4])) / z.iter().copied().map(e).sum::<f64>()).ln()
            })
            .sum::<f64>()
            / 4.
    };
    assert!((g.before.mean_set_nll + logmass(&at)).abs() < 1e-12);
    for i in 0..8 {
        let (mut hi, mut lo) = (w, w);
        hi[i] += 0.01;
        lo[i] -= 0.01;
        let fd = (logmass(&weights(hi)) - logmass(&weights(lo))) / f64::from(hi[i] - lo[i]);
        assert!((fd - g.log_mass_gradient[i]).abs() < 6e-5);
    }
    for t in &g.probes {
        let a = weights(std::array::from_fn(|i| f32::from_bits(t.weight_bits[i])));
        assert_eq!(a.artifact_id(), t.artifact_id);
        assert!((t.mass.mean_set_nll + logmass(&a)).abs() < 1e-12);
    }
    assert_eq!(g.selected.is_some(), guarded.artifact.is_some());
    use crate::causal_lm::CausalLmSuffixMassSearch as Search;
    let fixed = at
        .propose_suffix_mass_search_step(&pairs.each_ref(), 0.125, 1., Search::Fixed, None)
        .unwrap();
    assert_eq!(
        serde_json::to_vec(&fixed.report).unwrap(),
        serde_json::to_vec(&guarded.report).unwrap()
    );
    for policy in [Search::Bracket, Search::Grid] {
        let u = at
            .propose_suffix_mass_search_step(&pairs.each_ref(), 0.125, 1., policy, None)
            .unwrap();
        assert_eq!(u.report.schema, "spiraltorch.suffix_readout_step.v8");
        let m = u.report.mass_guard.as_ref().unwrap();
        let search = m.search.as_ref().unwrap();
        assert_eq!(search.policy, policy);
        assert!(search.visits.len() <= 6 && m.probes.len() <= 7);
        for (coarse, measured) in g.probes.iter().zip(&m.probes) {
            assert_eq!(coarse.weight_bits, measured.weight_bits);
            assert_eq!(coarse.ce, measured.ce);
        }
        for visit in &search.visits {
            let t = &m.probes[visit.probe];
            let reference = &m.probes[0];
            assert_eq!(
                visit.mass_safe,
                t.mass.mean_set_nll <= m.before.mean_set_nll.min(reference.mass.mean_set_nll)
                    && t.mass.mean_set_probability
                        >= m.before
                            .mean_set_probability
                            .max(reference.mass.mean_set_probability)
            );
            let a = weights(std::array::from_fn(|i| f32::from_bits(t.weight_bits[i])));
            assert!((t.mass.mean_set_nll + logmass(&a)).abs() < 1e-12);
        }
        if let Some(j) = g.selected {
            assert!(m.probes[m.selected.unwrap()].objective <= g.probes[j].objective);
        }
        let zero = at
            .propose_suffix_mass_search_step(&pairs.each_ref(), 0.125, 0., policy, None)
            .unwrap();
        let m = zero.report.mass_guard.unwrap();
        assert_eq!(m.probes.len(), 1);
        let s = m.search.unwrap();
        assert_eq!(s.stop, "no_direction");
        assert!(s.visits.is_empty());
    }
    let single = at
        .propose_suffix_mass_guard_step(&pairs.each_ref(), 0.125, 0., None)
        .unwrap();
    assert_eq!(single.report.mass_guard.unwrap().probes.len(), 1);
    assert!(at
        .propose_suffix_mass_guard_step(&pairs.each_ref(), 0.125, 1., Some(&[0, 0]))
        .is_err());
    for order in [[0, 1], [1, 0]] {
        let eval = |t: &NativeCausalLmBoundRoleArtifact| {
            let z: Vec<_> = views.iter().map(|v| t.role_logits(v).unwrap()).collect();
            let ce = z
                .iter()
                .zip(gold)
                .map(|(r, id)| {
                    let mx = f64::from(*r.iter().max_by(|a, b| a.total_cmp(b)).unwrap());
                    mx - f64::from(r[id])
                        + r.iter()
                            .map(|&x| (f64::from(x) - mx).exp())
                            .sum::<f64>()
                            .ln()
                })
                .sum::<f64>()
                / 4.;
            let gaps: Vec<_> = order
                .iter()
                .enumerate()
                .map(|(i, j)| {
                    let [u, v] = if i == 0 { [4, 1] } else { [1, 4] };
                    let gap = |r: &Vec<f32>| f64::from(r[u]) - f64::from(r[v]);
                    0.5 * (gap(&z[2 * i]) + gap(&z[2 * j + 1]))
                })
                .collect();
            let reg = gaps.iter().map(|b| b.hypot(1.) - 1.).sum::<f64>() / 2.;
            (ce, reg, gaps)
        };
        let u = at
            .propose_suffix_key_swap_step(&pairs.each_ref(), 0.125, 0.75, Some(&order))
            .unwrap();
        let rpt = &u.report;
        let h = rpt.pair_bias.as_ref().unwrap();
        let (ce, reg, gaps) = eval(&at);
        assert_eq!(h.before.common_gaps, gaps);
        assert!((h.before.mean_penalty - reg).abs() < 1e-12);
        assert!((h.before.objective - ce - 0.75 * reg).abs() < 1e-12);
        for i in 0..8 {
            let (mut plus, mut minus) = (w, w);
            plus[i] += 0.01;
            minus[i] -= 0.01;
            let (cl, pl, _) = eval(&weights(plus));
            let (cr, pr, _) = eval(&weights(minus));
            let dist = f64::from(plus[i]) - f64::from(minus[i]);
            assert!(((pl - pr) / dist - h.penalty_gradient[i]).abs() < 6e-5);
            assert!(((cr - cl + 0.75 * (pr - pl)) / dist - h.direction[i]).abs() < 6e-5);
        }
        if let Some(t) = u.artifact {
            let (ce, reg, g) = eval(&t);
            let new = h.trial.as_ref().unwrap();
            assert_eq!(new.common_gaps, g);
            assert!((new.objective - ce - 0.75 * reg).abs() < 1e-12);
            assert!(ce < rpt.before_nll && new.objective < h.before.objective);
        }
    }
    assert_eq!(a.artifact_id(), original);
}

#[test]
fn supervised_pair_margins_use_true_ids_and_the_stored_weight_vjp() {
    use crate::causal_lm::CausalLmSuffixPairReduction::{
        FixedLeft, FixedRight, Mean, Worst, WorstExcess,
    };
    let m = model();
    let p = prefix(&m);
    let wires = [
        [2, 2, 5, 4, 6, 1, 6],
        [2, 5, 2, 4, 6, 1, 6],
        [2, 2, 5, 1, 6, 4, 6],
        [2, 5, 2, 1, 6, 4, 6],
    ];
    let views = wires.map(|x| p.bind_suffix(&x, route()).unwrap());
    let make = |i: usize, t| {
        p.prepare_suffix_key_swap_pair(&wires[i], route(), [1, 2], [0, 2], t)
            .unwrap()
    };
    // The second pair lists the two value slots in reverse, but has the SAME
    // physical left target. Never infer a label from slot order or permutation.
    let pairs = [make(0, [4, 1]), make(2, [4, 1])];
    let a = residual(&views[0])
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_modulation(Cue)
        .unwrap()
        .with_suffix_key_value_readout([1, 2], [0, 2], Aligned)
        .unwrap();
    let w = [0.25, -0.5, 0.125, 0.375, -0.25, 0.125, 0.5, 0.25];
    let at = |x: [f32; 8]| {
        mod_weights(
            &weighted(&a, x[..4].try_into().unwrap()).unwrap(),
            x[4..].try_into().unwrap(),
        )
        .unwrap()
    };
    let root = at(w);
    let gold = [4, 1, 4, 1];
    let ce_rows: Vec<_> = views.iter().zip(gold).map(|(v, t)| case(v, t)).collect();
    let ce = root
        .propose_suffix_readout_step(&ce_rows.iter().collect::<Vec<_>>(), 0.125)
        .unwrap();
    for mode in [Worst, WorstExcess] {
        let zero = root
            .propose_suffix_pair_margin_step(&pairs.each_ref(), 0.125, 0., mode, None)
            .unwrap();
        assert_eq!(ce.report.trial_id, zero.report.trial_id);
        assert_eq!(ce.report.deployed_id, zero.report.deployed_id);
    }
    let invalid = make(2, [1, 4]);
    assert!(root
        .propose_suffix_pair_margin_step(&[&pairs[0], &invalid], 0.125, 1., Worst, Some(&[1, 0]))
        .is_err());
    assert!(root
        .suffix_pairing_preflight(&[&pairs[0], &invalid], Some(&[1, 0]))
        .is_err());
    assert!(root
        .suffix_pairing_preflight(&[&pairs[0], &pairs[0]], None)
        .is_err());
    assert!(root.suffix_pairing_preflight(&[], None).is_err());
    let split = root
        .suffix_pairing_preflight(&[&pairs[0], &invalid], None)
        .unwrap();
    assert_eq!(split.legal_blocks.len(), 2);
    assert_eq!(split.maximum.changed_rows, 0);
    let parent = root.artifact_id().to_string();
    for order in [[0, 1], [1, 0]] {
        let screen = root
            .suffix_pairing_preflight(&pairs.each_ref(), Some(&order))
            .unwrap();
        assert_eq!(screen.parent_id, parent);
        assert_eq!(screen.legal_blocks, [vec![0, 1]]);
        assert_eq!(screen.tested.right_order, order);
        assert!(screen.tested.changed_rows <= screen.maximum.changed_rows);
        for mode in [Mean, Worst, WorstExcess, FixedLeft, FixedRight] {
            let eval = |artifact: &NativeCausalLmBoundRoleArtifact| {
                let gaps: Vec<_> = views
                    .iter()
                    .zip(gold)
                    .map(|(v, id)| {
                        let z = artifact.role_logits(v).unwrap();
                        let foil = if id == 4 { 1 } else { 4 };
                        f64::from(z[id]) - f64::from(z[foil])
                    })
                    .collect();
                let mut margins = [[0.; 2]; 2];
                let mut loss = 0.;
                for (i, &j) in order.iter().enumerate() {
                    let d = [gaps[2 * i], gaps[2 * j + 1]];
                    margins[i] = d;
                    let [x, y] = d.map(|m| (-m).exp().ln_1p());
                    loss += match mode {
                        Mean => (x + y) / 2.,
                        Worst => x.max(y),
                        WorstExcess => 0.5 * (x - y).abs(),
                        FixedLeft => x,
                        FixedRight => y,
                    };
                }
                (margins, loss / 2.)
            };
            let u = root
                .propose_suffix_pair_margin_step(&pairs.each_ref(), 0.125, 0.75, mode, Some(&order))
                .unwrap();
            assert_eq!(
                u.report.schema,
                if mode == WorstExcess {
                    "spiraltorch.suffix_readout_step.v12"
                } else if matches!(mode, FixedLeft | FixedRight) {
                    "spiraltorch.suffix_readout_step.v11"
                } else {
                    "spiraltorch.suffix_readout_step.v10"
                }
            );
            let h = u.report.pair_margin.unwrap();
            let (direct, loss) = eval(&root);
            for (i, &j) in order.iter().enumerate() {
                assert_eq!(
                    direct[i],
                    [
                        screen.physical_gold_margins[i][0],
                        screen.physical_gold_margins[j][1]
                    ]
                );
            }
            assert_eq!(h.before.gold_margins, direct);
            assert!((loss - h.before.mean_pair_loss).abs() < 1e-14);
            assert!((h.before.objective - (u.report.before_nll + 0.75 * loss)).abs() < 1e-14);
            assert_eq!(h.row_targets, [[4, 1], [4, 1]]);
            for i in 0..8 {
                let (mut hi, mut lo) = (w, w);
                hi[i] += 0.005;
                lo[i] -= 0.005;
                let num = (eval(&at(hi)).1 - eval(&at(lo)).1) / f64::from(hi[i] - lo[i]);
                assert!(
                    (num - h.loss_gradient[i]).abs() < 8e-5,
                    "{mode:?} {order:?} tap {i}: {num} vs {}",
                    h.loss_gradient[i]
                );
            }
            if let Some(child) = u.artifact {
                let (gaps, loss) = eval(&child);
                let s = h.trial.unwrap();
                assert_eq!(gaps.as_slice(), s.gold_margins);
                assert!((loss - s.mean_pair_loss).abs() < 1e-14);
                assert!(
                    s.objective < h.before.objective
                        && u.report.trial_nll.unwrap() < u.report.before_nll
                );
            }
        }
    }
    assert_eq!(parent, root.artifact_id());
}

#[test]
fn ce_track_uses_an_independent_reference_and_replay_cannot_replace_a_cursor_on_mismatch() {
    use crate::causal_lm::CausalLmSuffixCeGate as Gate;
    use std::sync::Arc;
    let m = model();
    let p = prefix(&m);
    let left = [2, 2, 5, 4, 6, 1, 6];
    let right = [2, 5, 2, 4, 6, 1, 6];
    let v = p.bind_suffix(&left, route()).unwrap();
    let vr = p.bind_suffix(&right, route()).unwrap();
    let a = residual(&v)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_modulation(Cue)
        .unwrap()
        .with_suffix_key_value_readout([1, 2], [0, 2], Aligned)
        .unwrap();
    let pair = Arc::new(
        p.prepare_suffix_key_swap_pair(&left, route(), [1, 2], [0, 2], [4, 1])
            .unwrap(),
    );
    let rows = [case(&v, 4), case(&vr, 1)];
    let begin = |radius, gate| {
        a.begin_suffix_ce_track(vec![Arc::clone(&pair)], radius, 1., gate, 3, None)
            .unwrap()
    };
    let mut t = begin(0.125, Gate::Observe);
    let mut cursor = begin(0.125, Gate::Observe);
    let first = t.advance().unwrap();
    let direct = a
        .propose_suffix_readout_step(&rows.each_ref(), 0.125)
        .unwrap();
    assert_eq!(
        serde_json::to_vec(&first.reference_proposal).unwrap(),
        serde_json::to_vec(&direct.report).unwrap()
    );
    assert!(first.student_proposal.is_some());
    let root = cursor.checkpoint_id().to_owned();
    assert!(cursor
        .replay_to_checkpoint(1, &format!("sha256:{}", "0".repeat(64)))
        .is_err());
    assert_eq!(cursor.attempts(), 0);
    assert_eq!(cursor.checkpoint_id(), root);
    cursor.replay_to_checkpoint(1, t.checkpoint_id()).unwrap();
    assert_eq!(cursor.student().artifact_id(), t.student().artifact_id());
    let mut other = begin(0.125, Gate::Mass);
    assert!(other.replay_to_checkpoint(1, t.checkpoint_id()).is_err());
    assert_eq!(other.attempts(), 0);
    if !t.finished() {
        let d = t
            .reference()
            .propose_suffix_readout_step(&rows.each_ref(), 0.125)
            .unwrap();
        let s = t.advance().unwrap();
        assert_eq!(s.reference_proposal.deployed_id, d.report.deployed_id);
        assert_eq!(cursor.advance().unwrap().checkpoint_id, s.checkpoint_id);
    }
    let mut stopped = begin(0., Gate::MassAndCe);
    let h = stopped.advance().unwrap();
    assert_eq!(h.status, "reference_refused");
    assert!(h.student_proposal.is_none());
    assert!(stopped.finished() && stopped.committed_steps() == 0);
    assert_eq!(stopped.student().artifact_id(), a.artifact_id());
    assert_eq!(stopped.reference().artifact_id(), a.artifact_id());
    assert!(stopped.advance().is_err());
    let mut r = begin(0., Gate::MassAndCe);
    r.replay_to_checkpoint(1, stopped.checkpoint_id()).unwrap();
    assert!(r.finished());
    assert!(a
        .begin_suffix_ce_track(
            vec![Arc::clone(&pair), Arc::clone(&pair)],
            0.5,
            1.,
            Gate::Mass,
            8,
            None
        )
        .is_err());
    assert!(a
        .begin_suffix_ce_track(vec![pair], 0.5, 1., Gate::Mass, 65, None)
        .is_err());
}

#[test]
fn ce_track_does_not_commit_a_real_teacher_if_the_student_refuses() {
    use crate::causal_lm::CausalLmSuffixCeGate as Gate;
    use std::sync::Arc;
    // Only the declared values have nonzero output embeddings: their logits
    // are +h and -h. Reducing a strong shared bias can improve CE while lowering
    // 2*cosh(h)/(9+2*cosh(h)), the mass on the two values.
    let mut weights = parameters();
    let (_, wte) = weights.get_mut("wte.weight").unwrap();
    let mut head = vec![0.; 11 * 4];
    head[4 * 4] = 1.;
    head[4] = -1.;
    // Preserve the distinct input embeddings required by the cue router.
    for id in [1, 4] {
        wte[4 * id..4 * id + 4].copy_from_slice(&head[4 * id..4 * id + 4]);
    }
    weights.insert("lm_head.weight".into(), (vec![11, 4], head));
    let (shape, wpe) = weights.get_mut("wpe.weight").unwrap();
    shape[0] *= 2;
    wpe.extend_from_within(..);
    let mut cfg = config();
    cfg["n_positions"] = 16.into();
    cfg["tie_word_embeddings"] = false.into();
    let model = NativeCausalLm::from_gpt2_json(
        &serde_json::to_vec(&cfg).unwrap(),
        &archive(&weights),
        Default::default(),
    )
    .unwrap();
    let m = attach(model, SITE);
    let p = prefix(&m);
    let left = [2, 2, 5, 4, 6, 1, 6];
    let v = p.bind_suffix(&left, route()).unwrap();
    let start = residual(&v)
        .with_suffix_readout(Position, Scope)
        .unwrap()
        .with_suffix_modulation(Cue)
        .unwrap()
        .with_suffix_key_value_readout([1, 2], [0, 2], Aligned)
        .unwrap();
    let a = weighted(&start, [4., 0., 0., 0.]).unwrap();
    let pair = Arc::new(
        p.prepare_suffix_key_swap_pair(&left, route(), [1, 2], [0, 2], [4, 1])
            .unwrap(),
    );
    let begin = || {
        a.begin_suffix_ce_track(vec![Arc::clone(&pair)], 0.125, 0., Gate::Mass, 3, None)
            .unwrap()
    };
    let mut track = begin();
    let before = track.checkpoint_id().to_owned();
    let step = track.advance().unwrap();
    let trial = step.reference_proposal.trial_id.unwrap();
    assert_ne!(trial, a.artifact_id());
    assert!(step.reference_proposal.trial_nll.unwrap() < step.reference_proposal.before_nll);
    let guard = step.student_proposal.unwrap().mass_guard.unwrap();
    assert_eq!(guard.probes.len(), 1);
    let t = &guard.probes[0];
    assert_eq!(t.artifact_id, trial);
    assert!(
        t.mass.mean_set_nll > guard.before.mean_set_nll
            && t.mass.mean_set_probability < guard.before.mean_set_probability
    );
    assert_eq!(step.status, "student_refused");
    assert!(guard.selected.is_none() && !t.feasible);
    assert!(track.finished() && track.attempts() == 1 && track.committed_steps() == 0);
    assert_ne!(track.checkpoint_id(), before);
    assert_eq!(track.reference().artifact_id(), a.artifact_id());
    assert_eq!(track.student().artifact_id(), a.artifact_id());
    let mut replay = begin();
    replay
        .replay_to_checkpoint(1, track.checkpoint_id())
        .unwrap();
    assert_eq!(replay.reference().artifact_id(), a.artifact_id());
    assert_eq!(replay.student().artifact_id(), a.artifact_id());
    assert!(replay.finished() && replay.advance().is_err());
}

#[test]
fn swap_pairs_refuse_unobserved_duplicate_or_incompatible_evidence() {
    let m = model();
    let p = prefix(&m);
    let ids = [2, 2, 5, 4, 6, 1, 6];
    let mk = |u: &[usize], k, v, t| p.prepare_suffix_key_swap_pair(u, route(), k, v, t);
    for (keys, slots, targets) in [
        ([1, 2], [0, 2], [4, 4]),
        ([1, 3], [0, 2], [4, 1]),
        ([1, 9], [0, 2], [4, 1]),
        ([1, 2], [0, 0], [4, 1]),
        ([1, 2], [0, 2], [7, 4]),
    ] {
        assert!(mk(&ids, keys, slots, targets).is_err());
    }
    assert!(mk(&[2, 5, 5, 4, 6, 1, 6], [1, 2], [0, 2], [4, 1]).is_err());
    assert!(mk(&[2, 2, 5, 4, 6, 1, 3], [1, 2], [0, 2], [4, 1]).is_err());
    let p0 = mk(&ids, [1, 2], [0, 2], [4, 1]).unwrap();
    let p1 = mk(&[2, 2, 5, 3, 6, 4, 6], [1, 2], [0, 2], [3, 4]).unwrap();
    let backwards = mk(&[2, 5, 2, 4, 6, 1, 6], [1, 2], [0, 2], [1, 4]).unwrap();
    let lex = residual(&p.bind_suffix(&ids, route()).unwrap())
        .with_suffix_readout(Position, Scope)
        .unwrap();
    let a = lex
        .with_suffix_key_value_readout([1, 2], [0, 2], Aligned)
        .unwrap();
    assert!(lex
        .propose_suffix_key_swap_step(&[&p0], 0.1, 1., None)
        .is_err());
    assert!(lex
        .with_suffix_key_value_readout([1, 2], [2, 0], Aligned)
        .unwrap()
        .propose_suffix_key_swap_step(&[&p0], 0.1, 1., None)
        .is_err());
    assert!(a
        .propose_suffix_key_swap_step(&[&p0, &backwards], 0.1, 1., None)
        .is_err());
    for ord in [&[1, 0][..], &[0, 0], &[0], &[0, 2]] {
        assert!(a
            .propose_suffix_key_swap_step(&[&p0, &p1], 0.1, 1., Some(ord))
            .is_err());
    }
    for s in [f64::NAN, -0.01, 1.01] {
        assert!(a
            .propose_suffix_key_swap_step(&[&p0], 0.1, s, None)
            .is_err());
    }
}

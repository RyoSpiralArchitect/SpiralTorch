use super::*;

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

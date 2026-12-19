// SPDX-License-Identifier: AGPL-3.0-or-later
//! Hold the readout fixed to distinguish a learned change from a read-time one.
use super::*;
use std::collections::BTreeMap;

type Pairs = [usize; ANSWERS];
type Logits = [f64; ANSWERS];
type Panel = BTreeMap<&'static str, Vec<Logits>>;
const FITS: [&str; 3] = ["parent", "coverage", "controlled"];
const READS: [&str; 2] = ["coverage", "controlled"];
const K: usize = 32;

pub(super) struct Maps {
    coverage: Pairs,
    controlled: Pairs,
}

impl Maps {
    pub(super) fn calibrate(anchor: &QueryGeometryBlend, train: &[Row]) -> CausalLmResult<Self> {
        // The training generator puts all conflicts before agreements.
        if train.len() != 8192 {
            return Err("expected the balanced switch training set".into());
        }
        let (conflict, agree) = train.split_at(train.len() / 2);
        let rows = [agree, &conflict[..8 * K]].concat();
        let windows = mass::quartets(&rows)?;
        let shape = [rows.len(), 5];
        let coverage: Pairs = anchor
            .discover_mass_pairs(&windows, shape, 8)?
            .try_into()
            .map_err(|_| "missing coverage matching")?;
        let controlled: Pairs = anchor
            .discover_controlled_mass_pairs(&windows, shape, 8)?
            .try_into()
            .map_err(|_| "missing controlled matching")?;
        if coverage == controlled {
            return Err("cross requires two distinct training maps".into());
        }
        Ok(Self {
            coverage,
            controlled,
        })
    }

    pub(super) fn describe(&self, plan: &mut Value) {
        plan["schema"] = json!("st.query_compass_cross.v1");
        plan["calibration"] =
            json!({"agreement_octets":512, "conflict_prefix":K, "min_contexts":8});
        plan["maps"] = json!({"coverage":self.coverage,"controlled":self.controlled});
        plan["arms"] = json!(FITS);
        plan["projected_reads"] = json!(READS);
        plan["step"] = json!(mass::DISTANCE);
        plan["reference_training_rows"] = json!(3 * 8192);
        plan["predictions"] = json!(7 * 3 * 6144);
        plan["decoder_predictions"] = json!(3 * 3 * 6144);
        plan["primary"] = json!("Every order: with controlled read, controlled training lowers conflict NLL and high-q current bit NLL vs coverage training and parent. No lost complete quartets vs either; no worse high-q current symbol, high-q past or agreement NLL vs parent (1e-6 slack).");
    }

    fn read(&self, policies: &[QueryGeometryBlend], rows: &[Row]) -> CausalLmResult<Panel> {
        let mut out = Panel::new();
        for row in rows {
            let prior = policies[0].forward(&row[..4], [1, 4], true)?;
            let reference = prior.logits.data();
            out.entry("parent").or_default().push(pack(reference)?);
            for (policy, raw, a, c) in [
                (
                    &policies[1],
                    "coverage/raw",
                    "coverage/coverage",
                    "coverage/controlled",
                ),
                (
                    &policies[2],
                    "controlled/raw",
                    "controlled/coverage",
                    "controlled/controlled",
                ),
            ] {
                let candidate = policy.forward(&row[..4], [1, 4], true)?;
                let logits = candidate.logits.data();
                out.entry(raw).or_default().push(pack(logits)?);
                for (name, pairs) in [(a, &self.coverage), (c, &self.controlled)] {
                    let composed = policy.pair_mass_logits(reference, logits, pairs)?;
                    out.entry(name).or_default().push(pack(&composed)?);
                }
            }
        }
        Ok(out)
    }

    fn fit(
        &self,
        parent: &QueryGeometryBlend,
        train: &[Row],
        order: &Order,
    ) -> CausalLmResult<Vec<Trial>> {
        mass::fit_branches(
            parent,
            train,
            order,
            FITS[0],
            &[
                (FITS[1], false, Some(&self.coverage)),
                (FITS[2], false, Some(&self.controlled)),
            ],
        )
    }

    pub(super) fn run(
        &self,
        model: &NativeCausalLm,
        orders: &[Order],
        parents: &[QueryGeometryBlend],
        train: &[Row],
        conflict: &[Row],
        agree: &[Row],
    ) -> CausalLmResult<Value> {
        if orders.len() != 3 || parents.len() != orders.len() {
            return Err("expected three aligned parents and orders".into());
        }
        let mut fits = Vec::new();
        for (order, parent) in orders.iter().zip(parents) {
            fits.push(self.fit(parent, train, order)?);
        }
        let mut groups = Vec::new();
        let mut primary = true;
        for (order, group) in orders.iter().zip(fits) {
            let mut policies = Vec::new();
            let mut checkpoints = Vec::new();
            for (seed, arm, trace, (checkpoint, id)) in group {
                policies.push(model.restore_query_blend(&checkpoint, &id)?);
                checkpoints.push(
                    json!({"seed":seed,"arm":arm,"trace":trace,"checkpoint":checkpoint,"id":id}),
                );
            }
            let seed = order.seed;
            let mut a = self.read(&policies, conflict)?;
            let mut b = self.read(&policies, agree)?;
            let mut scores = BTreeMap::new();
            for (&name, left) in &a {
                scores.insert(
                    name,
                    metrics::Scores::from_logits(seed, name, left, &b[name], conflict, agree)?,
                );
            }
            let c = &scores["controlled/controlled"];
            let same_read = c.improves_without_drops(&scores["coverage/controlled"]);
            let vs_parent = c.preserves_parent(&scores["parent"]);
            primary &= same_read && vs_parent;
            // Only raw rows are needed to reconstruct every readout.
            for panel in [&mut a, &mut b] {
                panel.retain(|name, _| *name == "parent" || name.ends_with("/raw"));
            }
            groups.push(
                json!({"seed":seed,"fits":checkpoints,"conflict":a,"agree":b,
                "scores":scores,"same_read":same_read,"vs_parent":vs_parent,
                "passed":same_read && vs_parent}),
            );
        }
        Ok(json!({"primary":primary, "orders":groups}))
    }
}

fn pack(logits: &[f32]) -> CausalLmResult<Logits> {
    if logits.len() != SWITCH_VOCAB || logits[ANSWERS..].iter().any(|&x| x != 0.) {
        return Err("cannot omit nonzero vocabulary logits".into());
    }
    Ok(std::array::from_fn(|i| f64::from(logits[i])))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_roles_match_plan_even_for_the_unchanged_checkpoint() -> CausalLmResult<()> {
        let archive = decoder::switch_frame(decoder::SwitchFrame::FixedProjection)?;
        let (model, _, _) = fixture::load_decoder(SWITCH_VOCAB, archive)?;
        let mut direction = [0.; WIDTH];
        direction[3] = 1.;
        let parent = experts(&model, vec![0.; 6])?
            .with_query_directions(&direction)?
            .with_value_alignment(st_nn::causal_lm::QueryValueAlignment::Amplitude)?;
        let maps = Maps {
            coverage: [0, 2, 1, 3, 4, 6, 5, 7],
            controlled: mass::PAIRS,
        };
        let mut plan = json!({});
        maps.describe(&mut plan);
        let trials = maps.fit(
            &parent,
            &[],
            &Order {
                seed: 17,
                indices: vec![],
            },
        )?;
        assert_eq!(
            plan["arms"],
            json!(trials.iter().map(|t| t.1).collect::<Vec<_>>())
        );
        assert_eq!(trials[0].3, parent.checkpoint()?);
        Ok(())
    }

    #[test]
    fn pack_only_omits_zero_logits() {
        let mut row = [0.; SWITCH_VOCAB];
        row[2] = -3.;
        assert_eq!(pack(&row).unwrap()[2], -3.);
        row[ANSWERS] = 0.01;
        assert!(pack(&row).is_err());
        assert!(pack(&row[..ANSWERS]).is_err());
    }
}

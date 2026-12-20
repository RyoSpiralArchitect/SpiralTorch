// SPDX-License-Identifier: AGPL-3.0-or-later
//! Template-bound learned state. Never serialize a decoder, cache or training tape.
use super::*;
use sha2::{Digest, Sha256};

const MAGIC: &[u8] = b"spiraltorch.product_metric_bank.v1\0";
const COUNTERS: usize = 7;

fn id(bytes: &[u8]) -> String {
    format!("sha256:{:x}", Sha256::digest(bytes))
}

fn put(out: &mut Vec<u8>, value: usize) -> CausalLmResult<()> {
    out.extend_from_slice(&u32::try_from(value)?.to_le_bytes());
    Ok(())
}

fn count(raw: &mut &[u8]) -> CausalLmResult<usize> {
    let word = raw.split_off(..4).ok_or("short metric bank checkpoint")?;
    Ok(u32::from_le_bytes(word.try_into()?) as usize)
}

fn values(raw: &mut &[u8], n: usize) -> CausalLmResult<Vec<f32>> {
    // All lengths come from the local product, never from a foreign shape.
    let bytes = raw
        .split_off(..4 * n)
        .ok_or("short metric bank parameters")?;
    let result: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    if result.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite metric bank value".into());
    }
    Ok(result)
}

impl ProductMetricBank {
    // Seven counters, at most three losses and one metric per route. All
    // gates and overrides together fit the product's parameter budget.
    pub const MAX_CHECKPOINT_BYTES: usize =
        MAGIC.len() + 32 + 4 * (COUNTERS + 3 + MAX_CONTEXTS * (MAX_SUFFIX + 1) + MAX_VALUES);

    fn checkpoint_owner(&self) -> CausalLmResult<[u8; 32]> {
        let model = &self.base.left.model;
        let gate = self.base.gate();
        let cfg = gate.config();
        let mut hash = Sha256::new();
        hash.update(MAGIC);
        hash.update(serde_json::to_vec(&(
            model.base_model_identity(),
            model.lora_artifact_id(),
            model.geometry_artifact_id(),
            model.readout_accumulator().as_str(),
            model.host_attention_exp(),
            model.host_gelu_tanh(),
            self.factor,
            self.suffix_len,
            self.separate_gates,
            gate.uses_innovation_energy(),
            gate.score_basis().key(),
            [cfg.curvature, cfg.radius, cfg.raw_gain, cfg.decay].map(f32::to_bits),
        ))?);
        for chart in [&self.base.left, &self.base.right] {
            let c = chart.config;
            hash.update(serde_json::to_vec(&(
                c.layer,
                c.dimension,
                c.curvature.to_bits(),
                c.radius.to_bits(),
                chart.chart_source().key(),
                chart.product_metric().key(),
                chart.masked_chart_tokens().len(),
                chart.parameters.len(),
                chart.raw_gain.len(),
            ))?);
            for &token in chart.masked_chart_tokens() {
                hash.update(u32::try_from(token)?.to_le_bytes());
            }
            for value in chart.parameters().iter().chain(chart.raw_gain()) {
                hash.update(value.to_le_bytes());
            }
        }
        Ok(hash.finalize().into())
    }

    /// Save a bounded bank, including every suffix, gate and specialized
    /// chart. Keep the SHA-256 ID independently; the bytes include token IDs.
    pub fn checkpoint(&self) -> CausalLmResult<(Vec<u8>, String)> {
        let order = self.base.metric_candidates(self.factor)?;
        let index = |metric| {
            order
                .iter()
                .position(|&m| m == metric)
                .expect("bank metric")
        };
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&self.checkpoint_owner()?);
        let mask = self
            .charts
            .iter()
            .fold(0, |bits, (m, _)| bits | (1 << index(*m)));
        for value in [
            self.steps,
            self.refinements,
            self.forwards,
            self.contexts(),
            index(self.metrics[0]),
            self.selected,
            mask,
        ] {
            put(&mut out, value)?;
        }
        out.extend(self.losses.iter().flat_map(|x| x.to_le_bytes()));
        for (key, &metric) in &self.routes {
            for &token in key {
                put(&mut out, token)?;
            }
            put(&mut out, index(metric))?;
        }
        // Stable base-first ordering, independent of last trial and insertion order.
        for (i, &metric) in order.iter().enumerate() {
            if i == 0 || self.separate_gates {
                out.extend(
                    self.gate_for(metric)
                        .parameters()
                        .iter()
                        .flat_map(|x| x.to_le_bytes()),
                );
            }
            if mask & (1 << i) != 0 {
                out.extend(
                    self.parameters_for(metric)
                        .iter()
                        .flat_map(|x| x.to_le_bytes()),
                );
            }
        }
        let pin = id(&out);
        Ok((out, pin))
    }

    /// Restore into a fresh matching policy bank. A ranked session's original
    /// constraints and step limit are NOT state of the bank.
    pub fn restore_checkpoint(&self, bytes: &[u8], expected_id: &str) -> CausalLmResult<Self> {
        if self.steps != 0
            || bytes.len() > Self::MAX_CHECKPOINT_BYTES
            || expected_id.len() != 71
            || id(bytes) != expected_id
        {
            return Err("expected an empty bank and a pinned metric bank checkpoint".into());
        }
        let owner = self.checkpoint_owner()?;
        let mut raw = bytes
            .strip_prefix(MAGIC)
            .and_then(|b| b.strip_prefix(&owner))
            .ok_or("metric bank schema or owner mismatch")?;
        let order = &self.metrics;
        let metric = |i: usize| order.get(i).copied().ok_or("invalid bank metric index");
        let mut bank = self.clone();
        bank.steps = count(&mut raw)?;
        bank.refinements = count(&mut raw)?;
        bank.forwards = count(&mut raw)?;
        let contexts = count(&mut raw)?;
        let incumbent = metric(count(&mut raw)?)?;
        bank.selected = count(&mut raw)?;
        let mask = count(&mut raw)?;
        if contexts > MAX_CONTEXTS
            || contexts > bank.steps
            || (contexts == 0) != (bank.steps == 0)
            || bank.selected >= order.len()
            || mask >> order.len() != 0
            || mask.count_ones() as usize > bank.refinements
            || (bank.steps == 0
                && (bank.forwards != 0 || bank.refinements != 0 || bank.selected != 0))
            || (bank.steps <= 1 && incumbent != order[0])
        {
            return Err("invalid metric bank counters".into());
        }
        if bank.refinements > 0 {
            self.check_chart_budget()?;
        }
        if bank.steps > 0 {
            let chart = self
                .base
                .factor(self.factor)?
                .with_product_metric(incumbent)?;
            bank.metrics = self
                .base
                .replacing(self.factor, chart)
                .metric_candidates(self.factor)?;
            bank.losses = values(&mut raw, order.len())?;
            if bank.losses.iter().any(|&loss| loss < 0.) {
                return Err("negative metric bank cross-entropy".into());
            }
            let passes = bank.steps as u64 * order.len() as u64
                + bank.refinements as u64
                + u64::from(bank.selected + 1 != order.len());
            if choice::choose(&bank.losses) != bank.selected || passes > bank.forwards as u64 {
                return Err("inconsistent metric bank trial".into());
            }
        }
        for _ in 0..contexts {
            let key = (0..self.suffix_len)
                .map(|_| count(&mut raw))
                .collect::<CausalLmResult<Vec<_>>>()?;
            if key
                .iter()
                .any(|&v| v >= self.base.left.model.config.vocabulary)
                || bank
                    .routes
                    .last_key_value()
                    .is_some_and(|(prev, _)| prev >= &key)
            {
                return Err("invalid or unordered metric bank suffix".into());
            }
            bank.routes.insert(key, metric(count(&mut raw)?)?);
        }
        if contexts > 0
            && !bank
                .routes
                .values()
                .any(|&m| m == bank.metrics[bank.selected])
        {
            return Err("missing last metric bank route".into());
        }
        let base_chart = self.base.factor(self.factor)?;
        let width = base_chart.model.config.width + 1;
        for (i, &m) in order.iter().enumerate() {
            if i == 0 || self.separate_gates {
                let gate = self.gate_for(m);
                let next = gate.with_policy_rows(values(&mut raw, gate.parameters().len())?)?;
                if i == 0 {
                    bank.base.left.policy = Some(next);
                } else {
                    bank.others[i - 1].1 = next;
                }
            }
            if mask & (1 << i) != 0 {
                let weights = values(&mut raw, base_chart.parameters.len())?;
                if weights
                    .iter()
                    .zip(base_chart.parameters())
                    .step_by(width)
                    .any(|(a, b)| a.to_bits() != b.to_bits())
                {
                    return Err("bank refinement changed an intercept".into());
                }
                bank.charts.push((m, Arc::new(weights)));
            }
        }
        if !raw.is_empty() {
            return Err("trailing metric bank bytes".into());
        }
        Ok(bank)
    }
}

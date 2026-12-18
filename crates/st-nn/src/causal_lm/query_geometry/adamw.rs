// SPDX-License-Identifier: AGPL-3.0-or-later
//! An immutable optimizer and the exact query snapshot for its next loss.
use super::*;
use st_kernel_contracts::adamw::{AdamWConfig, AdamWSlot, AdamWStep};

mod checkpoint;

#[derive(Clone, Debug)]
pub struct QueryGeometryAdamW {
    router: QueryGeometryRouter,
    config: AdamWConfig,
    gate: Arc<AdamWSlot>,
    qkv: Arc<AdamWSlot>,
    revision: u64,
}

// Both clients transport doubles. In particular, a positive rate must not
// silently turn into a frozen slot when converted to the f32 kernel contract.
fn narrow(x: f64) -> CausalLmResult<f32> {
    let v = x as f32;
    if !v.is_finite() || (x != 0. && v == 0.) {
        return Err("query AdamW control outside f32 range".into());
    }
    Ok(v)
}

fn shapes(router: &QueryGeometryRouter) -> [Vec<usize>; 2] {
    let c = &router.model.config;
    [
        vec![c.heads, 1 + router.feature_width()],
        vec![3 * c.width, c.width],
    ]
}

impl QueryGeometryRouter {
    /// Start fresh moments on this snapshot, not necessarily the original base.
    pub fn adamw(&self, config: AdamWConfig) -> CausalLmResult<QueryGeometryAdamW> {
        self.qkv_weights()?;
        let [gate, qkv] = shapes(self).map(|shape| {
            let n = shape.iter().product();
            Arc::new(AdamWSlot {
                shape,
                first: vec![0.; n],
                second: vec![0.; n],
                steps: 0,
            })
        });
        Ok(QueryGeometryAdamW {
            router: self.clone(),
            config,
            gate,
            qkv,
            revision: 0,
        })
    }

    pub fn adamw_from_f64(
        &self,
        beta1: f64,
        beta2: f64,
        epsilon: f64,
    ) -> CausalLmResult<QueryGeometryAdamW> {
        if !(0.0..1.0).contains(&beta1) || !(0.0..1.0).contains(&beta2) {
            return Err("query AdamW beta outside [0,1)".into());
        }
        self.adamw(AdamWConfig::new(
            narrow(beta1)?,
            narrow(beta2)?,
            narrow(epsilon)?,
        )?)
    }
}

impl QueryGeometryAdamW {
    pub fn router(&self) -> &QueryGeometryRouter {
        &self.router
    }
    pub fn config(&self) -> AdamWConfig {
        self.config
    }
    /// Accepted nonzero-rate steps in `[gate,QKV]` order.
    pub fn steps(&self) -> [u32; 2] {
        [self.gate.steps, self.qkv.steps]
    }
    /// Number of calls that updated at least one block since initialization.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// An immutable step. The loss must belong to this exact router and
    /// include the routed projection, even when one block is frozen.
    pub fn step(
        &self,
        loss: &QueryGeometryLoss,
        gate: AdamWStep,
        qkv: AdamWStep,
    ) -> CausalLmResult<Self> {
        loss.validate_for(&self.router)?;
        let q = loss
            .qkv
            .as_deref()
            .ok_or("query AdamW needs a joint QKV loss")?;
        let mut next = self.clone();
        if let Some((values, slot)) = self.candidate(
            &self.gate,
            gate,
            self.router.parameters(),
            loss.gradients.iter().copied(),
        )? {
            next.router.parameters = Arc::new(values);
            next.gate = Arc::new(slot);
        }
        if let Some((values, slot)) = self.candidate(
            &self.qkv,
            qkv,
            self.router.qkv_weights()?,
            q.iter().map(|&x| x as f32),
        )? {
            NativeCausalLmQkvAdamW::install_projection(
                Arc::make_mut(&mut next.router.model),
                self.router.config.layer,
                values,
            )?;
            next.qkv = Arc::new(slot);
        }
        // Two u32 clocks bound this count by their sum.
        if gate.rate() != 0. || qkv.rate() != 0. {
            next.revision += 1;
        }
        Ok(next)
    }

    pub fn step_from_f64(
        &self,
        loss: &QueryGeometryLoss,
        gate_rate: f64,
        qkv_rate: f64,
        gate_decay: f64,
        qkv_decay: f64,
    ) -> CausalLmResult<Self> {
        self.step(
            loss,
            AdamWStep::new(narrow(gate_rate)?, narrow(gate_decay)?)?,
            AdamWStep::new(narrow(qkv_rate)?, narrow(qkv_decay)?)?,
        )
    }

    fn candidate(
        &self,
        slot: &AdamWSlot,
        step: AdamWStep,
        weights: &[f32],
        mut gradients: impl ExactSizeIterator<Item = f32>,
    ) -> CausalLmResult<Option<(Vec<f32>, AdamWSlot)>> {
        let n = weights.len();
        if gradients.len() != n || slot.first.len() != n || slot.second.len() != n {
            return Err("query AdamW gradient or moment shape mismatch".into());
        }
        if step.rate() == 0. {
            if gradients.any(|x| !x.is_finite()) {
                return Err("invalid frozen query AdamW gradient".into());
            }
            return Ok(None);
        }
        let mut values = Vec::with_capacity(n);
        let mut first = Vec::with_capacity(n);
        let mut second = Vec::with_capacity(n);
        let steps = slot
            .steps
            .checked_add(1)
            .ok_or("query AdamW clock exhausted")?;
        for (i, gradient) in gradients.enumerate() {
            let update = step.candidate(
                self.config,
                weights[i],
                gradient,
                slot.first[i],
                slot.second[i],
                slot.steps,
            )?;
            values.push(update.value);
            first.push(update.first);
            second.push(update.second);
        }
        Ok(Some((
            values,
            AdamWSlot {
                shape: slot.shape.clone(),
                first,
                second,
                steps,
            },
        )))
    }
}

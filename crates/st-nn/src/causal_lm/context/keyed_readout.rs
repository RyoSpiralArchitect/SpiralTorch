use super::*;

/// An opt-in read head at the final residual, with one ordinary hidden row in addition
/// to the normal KV/geometry cache. The selected site's state is never rewritten by a cue.
pub struct NativeCausalLmKeyedReadout {
    model: NativeCausalLm,
    branch: KvBranch,
    last: Tensor,
    slot: (usize, usize),
    kv_limit: usize,
    use_existing_pack: bool,
}

#[derive(Debug, Serialize)]
pub struct CausalLmCueTokenGradient {
    pub score: TargetClassScore,
    pub cue_gradient: Vec<f32>,
}

impl NativeCausalLm {
    fn keyed_readout_slot(&self, path: &str) -> CausalLmResult<(usize, usize)> {
        let slot = self
            .geometry_history_slot(path)
            .ok_or("invalid decoder geometry site")?;
        if self
            .runtime_at(path)
            .map(|r| r.cache_kind(path))
            .transpose()?
            != Some(GeometryCacheKind::KeyedTransport)
        {
            return Err("keyed readout requires a keyed transport at the selected site".into());
        }
        Ok(slot)
    }

    /// Admit the prompt and all persistent numeric state before extracting caller-owned IDs.
    pub fn keyed_readout_input_count(
        &self,
        path: &str,
        steps: usize,
        cap: usize,
    ) -> CausalLmResult<usize> {
        self.keyed_readout_slot(path)?;
        if cap > isize::MAX as usize / 4 {
            return Err("unaddressable keyed readout cache budget".into());
        }
        let ordinary = cap
            .checked_sub(self.config.width)
            .ok_or("keyed readout needs a terminal hidden row")?;
        self.context_prefill_count(steps, ordinary)
    }

    pub fn prepare_keyed_readout(
        &self,
        path: &str,
        ids: &[usize],
        cap: usize,
    ) -> CausalLmResult<NativeCausalLmKeyedReadout> {
        self.keyed_readout_input_count(path, ids.len(), cap)?;
        let slot = self.keyed_readout_slot(path)?;
        let kv_limit = cap - self.config.width;
        let (branch, h) =
            NativeCausalLmContext::prefill_hidden(self, ids, kv_limit, LastBlockWork::Full)?;
        NativeCausalLmKeyedReadout::finish(
            self,
            branch,
            h,
            slot,
            kv_limit,
            self.backward_head.get().is_some_and(Result::is_ok),
        )
    }
}

impl NativeCausalLmKeyedReadout {
    fn finish(
        model: &NativeCausalLm,
        branch: KvBranch,
        hidden: Option<Tensor>,
        slot: (usize, usize),
        kv_limit: usize,
        use_existing_pack: bool,
    ) -> CausalLmResult<Self> {
        let h = hidden.ok_or("missing terminal keyed readout row")?;
        let last = if h.shape().0 == 1 {
            h
        } else {
            h.gather_rows(&[h.shape().0 - 1])?
        };
        if !last.data().iter().all(|v| v.is_finite()) {
            return Err("non-finite terminal hidden state".into());
        }
        let prepared = Self {
            model: model.clone(),
            branch,
            last,
            slot,
            kv_limit,
            use_existing_pack,
        };
        prepared.history()?;
        Ok(prepared)
    }

    fn history(&self) -> CausalLmResult<&KeyedTransportState> {
        match self
            .branch
            .blocks
            .get(self.slot.0)
            .and_then(|b| b.history.get(self.slot.1))
            .and_then(Option::as_ref)
        {
            Some(GeometryHistory::KeyedTransport(state)) => Ok(state),
            _ => Err("missing prepared keyed readout history".into()),
        }
    }
    pub fn width(&self) -> usize {
        self.last.shape().1
    }
    pub fn token_count(&self) -> usize {
        self.branch.steps
    }
    pub fn cache_values(&self) -> usize {
        block_cache_values(&self.branch.blocks) + self.width()
    }
    pub fn suffix_input_count(&self, added: usize) -> CausalLmResult<usize> {
        checked_suffix_end(&self.model, self.token_count(), added, self.kv_limit)?;
        Ok(added)
    }
    pub fn with_suffix(&self, ids: &[usize]) -> CausalLmResult<Self> {
        let (branch, h) = NativeCausalLmContext::suffix_hidden_for(
            &self.model,
            self.kv_limit,
            self.branch.prefix(),
            ids,
            None,
            LastBlockWork::Full,
        )?;
        Self::finish(
            &self.model,
            branch,
            h,
            self.slot,
            self.kv_limit,
            self.use_existing_pack,
        )
    }

    fn project(&self, cue: &[f32], gain: f32) -> CausalLmResult<(Tensor, Tensor)> {
        let row = self.history()?.cued_residual(self.last.data(), cue, gain)?;
        let h = Tensor::from_vec(1, self.width(), row)?;
        let norm = self
            .model
            .final_norm
            .forward(&h, self.model.config.norm_epsilon)?;
        // A first gradient can initialize the optional backward pack. It must not
        // change this already-prepared readout's forward traversal or its forks.
        let pack = if self.use_existing_pack {
            self.model.backward_head.get().and_then(|p| p.as_ref().ok())
        } else {
            None
        };
        let logits = self.model.project_readout_rows(&norm, 1, pack)?;
        if logits.data().iter().any(|v| !v.is_finite()) {
            return Err("non-finite keyed readout logits".into());
        }
        Ok((h, logits))
    }

    /// Ordinary vocabulary logits of h_last + gain*(read(cue)-read(0)), after final LN.
    pub fn logits(&self, cue: &[f32], gain: f32) -> CausalLmResult<Vec<f32>> {
        Ok(self.project(cue, gain)?.1.data().to_vec())
    }

    /// Full-vocabulary next-token NLL; only the external cue is differentiated.
    pub fn token_nll_gradient(
        &self,
        cue: &[f32],
        target: usize,
        gain: f32,
    ) -> CausalLmResult<CausalLmCueTokenGradient> {
        TargetClassScore::validate_domain(self.model.config.vocabulary, target)?;
        let (h, logits) = self.project(cue, gain)?;
        let score = TargetClassScore::from_logits(logits.data(), target)?;
        let cue_gradient = if gain == 0. {
            vec![0.; self.width()]
        } else {
            let seed = logits.cross_entropy_with_logits_backward(
                &[i64::try_from(target)?],
                Default::default(),
                &Tensor::from_vec(1, 1, vec![1.])?,
            )?;
            let norm = self.model.vocabulary_head_pullback_as(
                &seed,
                self.model.readout_accumulator.backward_precision(),
            )?;
            let residual = h.layer_norm_input_backward(
                &self.model.final_norm.gamma,
                &norm,
                self.model.config.norm_epsilon,
            )?;
            self.history()?.scaled_cue_vjp(cue, residual.data(), gain)?
        };
        Ok(CausalLmCueTokenGradient {
            score,
            cue_gradient,
        })
    }
}

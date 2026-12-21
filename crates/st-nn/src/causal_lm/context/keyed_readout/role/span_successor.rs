//! A soft successor prior, derived only from the source and the already emitted value prefix.
use super::*;

#[derive(Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Mode {
    UniformEmbedding,
    AddressedEmbedding,
    UniformLogit,
    AddressedLogit,
}

#[derive(Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in super::super) struct Successor {
    mode: Mode,
    weight_bits: u32,
}

impl Successor {
    pub(in super::super) fn zero(name: &str) -> CausalLmResult<Self> {
        let mode = match name {
            "uniform_embedding" => Mode::UniformEmbedding,
            "addressed_embedding" => Mode::AddressedEmbedding,
            "uniform_logit" => Mode::UniformLogit,
            "addressed_logit" => Mode::AddressedLogit,
            _ => return Err("unknown source successor mode".into()),
        };
        Ok(Self {
            mode,
            weight_bits: 0,
        })
    }
    pub(in super::super) fn name(self) -> &'static str {
        match self.mode {
            Mode::UniformEmbedding => "uniform_embedding",
            Mode::AddressedEmbedding => "addressed_embedding",
            Mode::UniformLogit => "uniform_logit",
            Mode::AddressedLogit => "addressed_logit",
        }
    }
    pub(in super::super) fn weight(self) -> f32 {
        f32::from_bits(self.weight_bits)
    }
    pub(in super::super) fn set_weight(&mut self, w: f32) {
        self.weight_bits = w.to_bits();
    }
    pub(super) fn validate(self, slot: StoredSuffixReadout) -> CausalLmResult<()> {
        if !slot.value_spans.is_some_and(|p| p.follow && p.prefix_keys)
            || !slot.span_layout_valid()
            || !slot.uses_observed_keys()
            || !self.weight().is_finite()
            || self.weight().abs() > StoredSuffixReadout::LIMIT
        {
            return Err("successor requires a following observed prefix-key span and one finite bounded coefficient".into());
        }
        Ok(())
    }

    fn left_mass(self, address: impl FnOnce() -> CausalLmResult<f64>) -> CausalLmResult<f64> {
        if matches!(self.mode, Mode::UniformLogit | Mode::UniformEmbedding) {
            Ok(0.5)
        } else {
            Ok((1. + address()?) * 0.5)
        }
    }

    fn columns(
        self,
        left: usize,
        right: usize,
        delimiter: usize,
        address: impl FnOnce() -> CausalLmResult<f64>,
    ) -> CausalLmResult<[(usize, f64); 2]> {
        // Identical survivors are one observation, not two bonuses. At a mixed
        // endpoint leave the ended side's mass unassigned rather than renormalizing.
        let p = if left == right {
            1.
        } else {
            self.left_mass(address)?
        };
        Ok([
            (left, if left == delimiter { 0. } else { p }),
            (right, if right == delimiter { 0. } else { 1. - p }),
        ])
    }
}

pub(in super::super) enum SuccessorBasis {
    Embedding(Vec<f64>),
    Logit([(usize, f64); 2]),
}
impl SuccessorBasis {
    pub(in super::super) fn hidden_shift(&self, weight: f32) -> Option<Vec<f32>> {
        match self {
            Self::Embedding(axis) => Some(
                axis.iter()
                    .map(|x| (x * f64::from(weight)) as f32)
                    .collect(),
            ),
            Self::Logit(_) => None,
        }
    }
    pub(in super::super) fn shift_logits(
        &self,
        logits: &mut [f32],
        scale: f64,
    ) -> CausalLmResult<()> {
        if let Self::Logit(columns) = self {
            for &(id, mass) in columns {
                if mass != 0. {
                    let z = logits
                        .get_mut(id)
                        .ok_or("source successor outside vocabulary")?;
                    *z = crate::causal_lm::span_crossover::shifted(*z, scale, mass);
                    if !z.is_finite() {
                        return Err("nonfinite source successor logit".into());
                    }
                }
            }
        }
        Ok(())
    }
}

impl StoredSuffixReadout {
    // Validate a copy label against the initial addresses. A teacher token can
    // eliminate the addressed alternative and leave the other as sole survivor.
    pub(in super::super) fn check_copy_source(
        self,
        origin: &NativeCausalLmBoundRoleReadout,
        body: &[usize],
    ) -> CausalLmResult<()> {
        let span = self.value_spans.ok_or("missing copy span")?;
        let cue = origin.layout().0.role_route()?.selector.position;
        let (before, [left, right]) = origin
            .post_cue_recent(cue)
            .and_then(|s| span.source_values(s))
            .ok_or("missing copy values")?;
        let keys = origin
            .bound_keys_before(before)
            .ok_or("missing copy keys")?;
        let p = self
            .successor
            .ok_or("missing copy successor")?
            .left_mass(|| {
                self.occurrence_origin
                    .and_then(|o| o.key_value)
                    .ok_or("missing copy key address")?
                    .address(origin, keys)
            })?;
        if (p > 0. && body == left) || (p < 1. && body == right) {
            Ok(())
        } else {
            Err("copy target is not the addressed source".into())
        }
    }

    pub(in super::super) fn successor_basis(
        self,
        view: &NativeCausalLmBoundRoleReadout,
        completed: usize,
    ) -> CausalLmResult<Option<SuccessorBasis>> {
        // A projected field starts inside its source value without appending
        // the skipped tokens to the LM. The full-value path still starts unaided.
        let Some(successor) = self
            .successor
            .filter(|_| completed != 0 || view.span_field_start != 0)
        else {
            return Ok(None);
        };
        let Some((ids, Some(before))) = self.lexical_column(view, completed)? else {
            return Ok(None);
        };
        let Some(keys) = view.bound_keys_before(before) else {
            return Ok(None);
        };
        let delimiter = self.value_spans.ok_or("missing successor span")?.delimiter;
        let cols = successor.columns(ids[0], ids[2], delimiter, || {
            self.occurrence_origin
                .and_then(|o| o.key_value)
                .ok_or("missing successor key address")?
                .address(view, keys)
        })?;
        if cols.iter().all(|(_, m)| *m == 0.) {
            return Ok(None);
        }
        if matches!(successor.mode, Mode::AddressedLogit | Mode::UniformLogit) {
            return Ok(Some(SuccessorBasis::Logit(cols)));
        }
        let mut axis = vec![0.; view.layout().0.width()];
        for (id, mass) in cols {
            if mass != 0. {
                for (total, x) in axis.iter_mut().zip(Self::unit_axis(view, id)?) {
                    *total += mass * x;
                }
            }
        }
        Ok(Some(SuccessorBasis::Embedding(axis)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mass_is_not_duplicated_or_renormalized_and_never_credits_the_delimiter() {
        let addr = Successor::zero("addressed_logit").unwrap();
        let flat = Successor::zero("uniform_embedding").unwrap();
        assert_eq!(
            addr.columns(3, 3, 6, || panic!()).unwrap(),
            [(3, 1.), (3, 0.)]
        );
        assert_eq!(
            addr.columns(6, 6, 6, || panic!()).unwrap(),
            [(6, 0.), (6, 0.)]
        );
        assert_eq!(
            addr.columns(6, 4, 6, || Ok(0.5)).unwrap(),
            [(6, 0.), (4, 0.25)]
        );
        assert_eq!(
            addr.columns(3, 4, 6, || Ok(-1.)).unwrap(),
            [(3, 0.), (4, 1.)]
        );
        assert_eq!(
            flat.columns(3, 4, 6, || panic!()).unwrap(),
            [(3, 0.5), (4, 0.5)]
        );
    }
}

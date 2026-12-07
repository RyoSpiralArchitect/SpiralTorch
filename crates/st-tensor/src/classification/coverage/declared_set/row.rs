//! One supervised row: the conditional seed has support only on the declared IDs.
use super::*;

pub struct DeclaredSetRowGradient {
    pub loss: DeclaredSetNll,
    /// Vocabulary IDs in ascending order, including the target. Unlisted IDs have +0 seed.
    pub within: Vec<(usize, f32)>,
    /// Membership covers the whole vocabulary and is never approximated by selected rows.
    pub coverage: Option<Tensor>,
}

impl Tensor {
    /// Unit logit VJP for one declared row. Computes both forward losses; only
    /// allocates a vocabulary-sized coverage seed when explicitly requested.
    pub fn declared_set_row_gradient(
        &self,
        plan: &DeclaredRivalRow,
        include_coverage: bool,
    ) -> PureResult<DeclaredSetRowGradient> {
        let label = i64::try_from(plan.target).map_err(|_| TensorError::InvalidValue {
            label: "declared set target exceeds label range",
        })?;
        let labels = [label];
        let b = Batch::new(self, &labels, std::slice::from_ref(plan))?;
        let mut parts = None;
        let loss = b.components(None, |_, split, part| parts = Some((split, part)))?;
        let mut ids = Vec::with_capacity(plan.rivals.len() + 1);
        members(plan, &mut ids);
        let vocab = self.shape().1;
        let mut coverage = include_coverage
            .then(|| Tensor::zeros(1, vocab))
            .transpose()?;
        let within = if let Some((split, part)) = parts {
            let row = b.input.data();
            if let Some(seed) = &mut coverage {
                split.add_gradient(row, &ids, seed.data_mut(), 1.)?;
            }
            ids.into_iter()
                .map(|i| Ok((i, part.unit_member_seed(row, plan.target, i)?)))
                .collect::<PureResult<Vec<_>>>()?
        } else {
            // The full-set contract uses ordinary CE, not the restricted partition.
            let seed = b.initial_within_seed()?;
            ids.into_iter().zip(seed.data().iter().copied()).collect()
        };
        Ok(DeclaredSetRowGradient {
            loss,
            within,
            coverage,
        })
    }
}

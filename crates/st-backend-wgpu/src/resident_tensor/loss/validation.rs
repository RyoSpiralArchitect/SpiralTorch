//! Validate reduced CE values and their immutable guard inputs in one snapshot.
use super::*;

/// Raw cross-entropy guard inputs at publication. Nonzero words can also
/// mean missing work, not a numerical error. Each starts at `u32::MAX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrossEntropyGuardWords {
    /// Outstanding visits (mask or count) and sticky invalid bit.
    pub local: u32,
    pub prediction: u32,
    pub target: u32,
}

impl CrossEntropyGuardWords {
    pub(crate) fn decode(words: &[u32]) -> Option<Self> {
        let &[local, prediction, target] = words else {
            return None;
        };
        Some(Self {
            local: u32::from_le(local),
            prediction: u32::from_le(prediction),
            target: u32::from_le(target),
        })
    }

    pub(crate) fn is_clear(self) -> bool {
        self.local | self.prediction | self.target == 0
    }
}

impl std::fmt::Display for CrossEntropyGuardWords {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ce_local={:#x}, ce_prediction={:#x}, ce_target={:#x}",
            self.local, self.prediction, self.target
        )
    }
}

/// One failed scalar in a structurally complete readback. No logits, labels
/// or loss values are exposed. These words are observations, not a diagnosis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrossEntropyScalarIssue {
    /// Zero-based index in the slice passed to [`CrossEntropyScalar::read_batch`].
    pub index: usize,
    pub scalar_finite: bool,
    /// Strictly below zero; neither signed zero is negative here.
    pub scalar_negative: bool,
    pub guard: u32,
    pub sources: CrossEntropyGuardWords,
}

impl CrossEntropyScalarIssue {
    /// The scalar alone violated CE nonnegativity. Do not mask a failed
    /// publication or a non-finite value with this domain error.
    pub fn negative_only(self) -> bool {
        self.scalar_finite && self.scalar_negative && self.guard == 0 && self.sources.is_clear()
    }
}

/// A scalar CE result with both its published guard and pre-capture inputs.
/// Does not keep the prediction cotangent alive.
pub struct CrossEntropyScalar {
    value: ResidentTensor,
    sources: Shared<wgpu::Buffer>,
}

impl ResidentLoss {
    /// Retain the checked scalar without copying data or retaining a vocabulary-
    /// sized gradient. Returns `None` for MSE and multi-value CE losses.
    pub fn into_cross_entropy_scalar(self) -> Option<CrossEntropyScalar> {
        let sources = self.ce_guards?;
        if self.value.layout().len() != 1 {
            return None;
        }
        Some(CrossEntropyScalar {
            value: self.value,
            sources,
        })
    }
}

impl CrossEntropyScalar {
    /// Read all scalars in order or return no values. One copy submission,
    /// blocking on native and asynchronous on WebGPU. The callback runs at
    /// most once, for the first invalid item after checking all span lengths.
    /// The callback identifies the first bad row in input order. The returned
    /// error describes the entire batch: any non-finite value or uncleared
    /// published guard takes precedence over a finite negative loss or an
    /// inconsistent clear publication. Both signed zeros are valid.
    pub async fn read_batch(
        items: &[Self],
        inspect: impl FnOnce(CrossEntropyScalarIssue),
    ) -> Result<Vec<f32>, TensorError> {
        let Some(first) = items.first() else {
            return Ok(Vec::new());
        };
        let context = first.value.device().runtime().context();
        let mut spans = Vec::with_capacity(items.len() * 3);
        for item in items {
            item.value.require_context(context)?;
            if item.value.layout().offset() != 0
                || item.value.flags().size() != 4
                || item.sources.size() != 12
            {
                return Err(TensorError::Readback);
            }
            spans.push((item.value.values(), 1));
            spans.push((item.value.flags(), 1));
            spans.push((&*item.sources, 3));
        }
        let batch = runtime::ReadbackBatch::<u32>::copy(context, &spans, "loss.ce.scalars")?;
        #[cfg(not(target_arch = "wasm32"))]
        let words = batch.read()?;
        #[cfg(target_arch = "wasm32")]
        let words = batch.read_async().await?;
        Self::decode(&words, items.len(), inspect)
    }

    fn decode(
        words: &[Vec<u32>],
        count: usize,
        inspect: impl FnOnce(CrossEntropyScalarIssue),
    ) -> Result<Vec<f32>, TensorError> {
        let (rows, tail) = words.as_chunks::<3>();
        if !tail.is_empty() || rows.len() != count {
            return Err(TensorError::Readback);
        }
        let mut values = Vec::with_capacity(count);
        let mut first = None;
        let mut tensor_failed = false;
        for (index, [value, guard, sources]) in rows.iter().enumerate() {
            let (&[bits], &[flag]) = (value.as_slice(), guard.as_slice()) else {
                return Err(TensorError::Readback);
            };
            let sources = CrossEntropyGuardWords::decode(sources).ok_or(TensorError::Readback)?;
            let value = f32::from_bits(u32::from_le(bits));
            let guard = u32::from_le(flag);
            let invalid = !value.is_finite() || guard != 0;
            tensor_failed |= invalid;
            if invalid || value < 0. || !sources.is_clear() {
                first.get_or_insert(CrossEntropyScalarIssue {
                    index,
                    scalar_finite: value.is_finite(),
                    scalar_negative: value < 0.,
                    guard,
                    sources,
                });
            }
            values.push(value);
        }
        if let Some(issue) = first {
            inspect(issue);
            // Preserve the original all-tensor check, independently of
            // which row was the first to violate the stricter CE contract.
            return Err(if tensor_failed {
                TensorError::NonFinite
            } else {
                TensorError::Readback
            });
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> Vec<Vec<u32>> {
        [0.0f32, 3.25, -0.0]
            .into_iter()
            .flat_map(|x| [vec![x.to_bits().to_le()], vec![0], vec![0; 3]])
            .collect()
    }

    #[test]
    fn validation_keeps_order_and_exact_scalar_bits() {
        let values = CrossEntropyScalar::decode(&rows(), 3, |_| panic!()).unwrap();
        assert_eq!(
            values.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            [0.0f32, 3.25, -0.0].map(f32::to_bits)
        );
        assert!(CrossEntropyScalar::decode(&[], 0, |_| panic!())
            .unwrap()
            .is_empty());
    }

    #[test]
    fn negative_before_a_later_guard_is_reported_in_batch_order() {
        for negative_first in [true, false] {
            let mut words = rows();
            let (negative, guard) = if negative_first { (0, 1) } else { (1, 0) };
            words[negative * 3][0] = (-0.5f32).to_bits().to_le();
            words[guard * 3 + 1][0] = INVALID_TENSOR_FLAG.to_le();
            let mut observed = None;
            let result = CrossEntropyScalar::decode(&words, 3, |i| observed = Some(i));
            let issue = observed.unwrap();
            assert_eq!(issue.index, 0);
            assert_eq!(issue.negative_only(), negative_first);
            assert!(matches!(result, Err(TensorError::NonFinite)));
        }
    }

    #[test]
    fn negative_only_fails_but_does_not_hide_later_nan() {
        let mut words = rows();
        words[0][0] = (-0.5f32).to_bits().to_le();
        let mut issue = None;
        let result = CrossEntropyScalar::decode(&words, 3, |i| issue = Some(i));
        assert!(matches!(result, Err(TensorError::Readback)));
        assert!(issue.unwrap().negative_only());
        words[6][0] = f32::NAN.to_bits().to_le();
        let mut mixed = None;
        let result = CrossEntropyScalar::decode(&words, 3, |i| mixed = Some(i));
        assert!(matches!(result, Err(TensorError::NonFinite)));
        assert_eq!(mixed, issue);
    }

    #[test]
    fn validation_checks_all_sources_even_if_published_guard_is_clear() {
        for (slot, word) in [2, INVALID_TENSOR_FLAG, INVALID_TENSOR_FLAG]
            .into_iter()
            .enumerate()
        {
            let mut words = rows();
            words[5][slot] = word.to_le();
            let mut observed = None;
            let result = CrossEntropyScalar::decode(&words, 3, |i| observed = Some(i));
            assert!(matches!(result, Err(TensorError::Readback)));
            let issue = observed.unwrap();
            assert!(issue.scalar_finite);
            assert_eq!((issue.index, issue.guard), (1, 0));
            let ce = issue.sources;
            let mut expected = [0; 3];
            expected[slot] = word;
            assert_eq!([ce.local, ce.prediction, ce.target], expected);
        }
    }

    #[test]
    fn validation_preserves_nonfinite_and_published_failures() {
        for (value, flag) in [(f32::INFINITY, 0), (0., INVALID_TENSOR_FLAG), (f32::NAN, 1)] {
            let mut words = rows();
            words[6][0] = value.to_bits().to_le();
            words[7][0] = flag.to_le();
            let mut observed = None;
            let result = CrossEntropyScalar::decode(&words, 3, |i| observed = Some(i));
            assert!(matches!(result, Err(TensorError::NonFinite)));
            let issue = observed.unwrap();
            assert_eq!(issue.index, 2);
            assert_eq!(issue.guard, flag);
            assert_eq!(issue.scalar_finite, value.is_finite());
            assert!(issue.sources.is_clear());
        }
    }

    #[test]
    fn malformed_tail_disallows_attributing_an_earlier_failure() {
        let mut words = rows();
        words[1][0] = 1u32.to_le();
        assert!(matches!(
            CrossEntropyScalar::decode(&words[..7], 2, |_| panic!()),
            Err(TensorError::Readback)
        ));
        for count in [0, 2, 4, usize::MAX] {
            assert!(matches!(
                CrossEntropyScalar::decode(&words, count, |_| panic!()),
                Err(TensorError::Readback)
            ));
        }
        for slot in 6..9 {
            for size in [0, words[slot].len() + 1] {
                let mut bad = words.clone();
                bad[slot].resize(size, 0);
                assert!(matches!(
                    CrossEntropyScalar::decode(&bad, 3, |_| panic!()),
                    Err(TensorError::Readback)
                ));
            }
        }
    }
}

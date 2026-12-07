//! The bounded, question-addressed difference of two mean token embeddings.
//! Its sparse coefficients can be captured before gold is observed; token order is not retained.
use super::{declaration::DeclarationSlot, *};
use crate::causal_lm::sum::Sum;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub(crate) struct DeclaredValues<'a> {
    pub(crate) slot: DeclarationSlot,
    pub(crate) values: [&'a [usize]; 2],
}

/// A field reader needs an actual item on both sides of the declaration.
pub(crate) fn readable_items([left, right]: [&[usize]; 2], skip: usize) -> Option<[&[usize]; 2]> {
    Some([
        left.get(skip..).filter(|v| !v.is_empty())?,
        right.get(skip..).filter(|v| !v.is_empty())?,
    ])
}

pub(crate) struct ValueContrast(Vec<(usize, f64)>);

impl DeclaredValues<'_> {
    pub(crate) fn contrast(self) -> ValueContrast {
        let [l, r] = self.values;
        // The span parser admitted two nonempty spans of at most eight tokens.
        let mut counts = BTreeMap::<usize, i32>::new();
        for &id in l {
            *counts.entry(id).or_default() += r.len() as i32;
        }
        for &id in r {
            *counts.entry(id).or_default() -= l.len() as i32;
        }
        let sign = self.slot.sign();
        let scale = sign / (2 * l.len() * r.len()) as f64;
        ValueContrast(
            counts
                .into_iter()
                .filter(|(_, n)| *n != 0)
                .map(|(id, n)| (id, f64::from(n) * scale))
                .collect(),
        )
    }
}

impl ValueContrast {
    pub(crate) fn weighted(&self, leverage: f64) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.0
            .iter()
            .filter(move |_| leverage != 0.)
            .map(move |&(id, c)| (id, c * leverage))
    }
}

pub(crate) fn project(model: &NativeCausalLm, axis: &[f64], id: usize) -> CausalLmResult<f64> {
    Ok(unit(model, id)?.map_or(0., |v| dot(&v, axis)))
}

pub(crate) fn slope(
    terms: impl Iterator<Item = (usize, f64)>,
    mut projection: impl FnMut(usize) -> CausalLmResult<f64>,
) -> CausalLmResult<f64> {
    let mut sum = Sum::default();
    for (id, c) in terms {
        sum.add(c * projection(id)?);
    }
    Ok(sum.value())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frequency_contrast_reverses_with_address_and_ignores_common_content_and_order() {
        let f = |l: &[usize], r: &[usize], slot| {
            DeclaredValues {
                values: [l, r],
                slot,
            }
            .contrast()
            .0
        };
        use DeclarationSlot::{First, Second};
        assert_eq!(f(&[2, 2, 3, 3], &[2, 3], First), vec![]);
        assert_eq!(
            f(&[9, 2, 2], &[9, 3, 2], First),
            vec![(2, 1. / 6.), (3, -1. / 6.)]
        );
        assert_eq!(
            f(&[2, 9, 2], &[2, 9, 3], Second),
            vec![(2, -1. / 6.), (3, 1. / 6.)]
        );
    }
}

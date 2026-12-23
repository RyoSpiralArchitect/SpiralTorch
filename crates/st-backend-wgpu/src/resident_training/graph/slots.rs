//! Keep logical boundary numbers stable even when the caller owns both ends.
use super::{NdLayout, Preparation};

pub(super) struct TapeSlots<T> {
    pub(super) input: Option<T>,
    pub(super) stages: Vec<T>,
}

impl<T> TapeSlots<T> {
    /// A validated graph has an input layout and at least one stage.
    pub(super) fn prepare<E>(
        layouts: &[NdLayout],
        mode: Preparation,
        mut allocate: impl FnMut(usize) -> Result<T, E>,
    ) -> Result<Self, E> {
        let fixed = matches!(mode, Preparation::MseSgd(_));
        let input = fixed.then(|| allocate(layouts[0].len())).transpose()?;
        let end = layouts.len() - usize::from(!fixed);
        let stages = layouts[1..end]
            .iter()
            .map(|layout| allocate(layout.len()))
            .collect::<Result<_, _>>()?;
        Ok(Self { input, stages })
    }

    pub(super) fn get(&self, boundary: usize) -> Option<&T> {
        match boundary {
            0 => self.input.as_ref(),
            n => self.stages.get(n - 1),
        }
    }
}

impl<T> std::ops::Index<usize> for TapeSlots<T> {
    type Output = T;

    fn index(&self, boundary: usize) -> &T {
        self.get(boundary).expect("prepared graph boundary")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident_training::graph::GraphGradientPolicy;

    #[test]
    fn owning_tapes_only_allocate_internal_boundaries() {
        let policy = GraphGradientPolicy::Exact;
        for count in [1, 2, 3, 4096] {
            let layouts: Vec<_> = (0..=count)
                .map(|i| NdLayout::contiguous(&[2, i + 1]).unwrap())
                .collect();
            for mode in [
                Preparation::Autograd,
                Preparation::Learner(policy),
                Preparation::MseSgd(policy),
            ] {
                let fixed = matches!(mode, Preparation::MseSgd(_));
                let mut requested = Vec::new();
                let slots = TapeSlots::prepare(&layouts, mode, |len| {
                    requested.push(len);
                    Ok::<_, ()>(len)
                })
                .unwrap();
                let mut expected = Vec::new();
                for i in 0..=count {
                    if fixed || (i > 0 && i < count) {
                        let len = 2 * (i + 1);
                        expected.push(len);
                        assert_eq!(slots[i], len);
                    } else {
                        assert!(slots.get(i).is_none());
                    }
                }
                assert_eq!(requested, expected);
                assert!(slots.get(count + 1).is_none());
            }
        }
    }
}

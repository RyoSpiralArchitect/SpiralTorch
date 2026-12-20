// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;

/// One cue per prompt followed by a bank of (slot Q, slot K, item supports).
pub(super) struct Plan {
    pub features: usize,
    pub adjoint: bool,
    pub stride: usize,
}

impl Plan {
    pub fn new(
        rows: usize,
        sites: usize,
        width: usize,
        dim: usize,
        items: usize,
        activation_limit: usize,
    ) -> CausalLmResult<Self> {
        let work = 16 * MAX_VALUES;
        // Branch on per-prefix shape, not batch size: cached and full reads
        // must agree on where to round the output projection.
        let adjoint = items < sites;
        let n = product(&[rows, sites], MAX_VALUES, "attention sites")?;
        product(
            &[if adjoint { items } else { n }, width, width],
            work,
            "binding attention projection",
        )?;
        product(&[n, width, items], work, "binding attention support")?;
        // Each map is contracted with the cue once per row. Its head-local
        // gradient likewise uses one weighted site sum per prompt.
        product(&[2, rows, width, dim], work, "binding attention maps")?;
        let limit = MAX_VALUES.min(activation_limit);
        let cues = product(&[rows, width], limit, "binding attention cues")?;
        let stride = 2 * width + items;
        let slots = product(&[n, stride], limit - cues, "binding attention slots")?;
        Ok(Self {
            features: cues + slots,
            adjoint,
            stride,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charge_real_contractions_and_one_cue_per_prompt() {
        // Shape-only: no real model or input. Prior V projection limit was
        // floor(16 * MAX_VALUES / 768^2) = 28 positions over the whole batch.
        let plan = Plan::new(48, 10, 768, 64, 4, MAX_VALUES).unwrap();
        assert!(plan.adjoint);
        assert_eq!(plan.features, 48 * 768 + 480 * (1536 + 4));
        assert!(Plan::new(48, 10, 768, 64, 4, plan.features - 1).is_err());
        assert!(!Plan::new(2, 4, 16, 8, 4, MAX_VALUES).unwrap().adjoint);
        assert!(Plan::new(1, 120, 768, 64, 40, MAX_VALUES).is_err()); // projection
        assert!(Plan::new(1, 100, 768, 64, 240, MAX_VALUES).is_err()); // support
        assert!(Plan::new(16, 3, 768, 768, 2, MAX_VALUES).is_err()); // maps
        assert!(Plan::new(usize::MAX, 2, 768, 64, 4, MAX_VALUES).is_err());
    }
}

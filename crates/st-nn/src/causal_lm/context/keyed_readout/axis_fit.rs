//! Fit a discrete embedding axis to the local next-token training objective.
use super::*;
use crate::causal_lm::sum::Sum;
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug)]
pub struct CausalLmCueAxisOptions {
    pub position: usize,
    pub gain: f32,
    /// Per-prefix numeric budget, including space to use the resulting route.
    pub max_cache_values: usize,
}

#[derive(Debug, Serialize)]
pub struct CausalLmCueAxisCandidate {
    pub route: CausalLmTokenCueRoute,
    pub mean_gradient_l2: f64,
}

#[derive(Debug, Serialize)]
pub struct CausalLmCueAxisFit {
    pub schema: &'static str,
    pub base_id: String,
    pub geometry_id: Option<String>,
    pub lora_id: Option<String>,
    pub site: String,
    pub gain: f64,
    pub examples: usize,
    pub observed_ids: Vec<usize>,
    pub skipped_coincident_pairs: usize,
    pub shared_mean_gradient_l2: f64,
    pub candidates: Vec<CausalLmCueAxisCandidate>,
    /// No nonzero local descent estimate: do not invent a winner.
    pub route: Option<CausalLmTokenCueRoute>,
}

impl NativeCausalLm {
    pub const MAX_CUE_AXIS_ROWS: usize = 256;
    pub const MAX_CUE_AXIS_IDS: usize = 16_384;
    pub const MAX_CUE_AXIS_MARKERS: usize = 16;
    const MAX_CUE_AXIS_ATTENTION_PAIRS: usize = 1 << 20;

    pub fn cue_axis_input_count(
        &self,
        path: &str,
        lengths: &[usize],
        options: CausalLmCueAxisOptions,
    ) -> CausalLmResult<usize> {
        if !(2..=Self::MAX_CUE_AXIS_ROWS).contains(&lengths.len()) || !options.gain.is_finite() {
            return Err("cue axis fit requires 2..256 training rows and a finite gain".into());
        }
        if options.max_cache_values > isize::MAX as usize / 4 {
            return Err("unaddressable cue axis cache budget".into());
        }
        let shared_cap = options
            .max_cache_values
            .checked_sub(1)
            .ok_or("cue axis needs route capacity")?;
        let mut total = 0usize;
        let mut attention = 0usize;
        for &n in lengths {
            total = total
                .checked_add(n)
                .filter(|&v| v <= Self::MAX_CUE_AXIS_IDS)
                .ok_or("cue axis training token budget exceeded")?;
            // Charge the same rectangular pairs as one real decoder call, across the bank.
            attention += self.full_attention_pairs(
                [1, n],
                Self::MAX_CUE_AXIS_ATTENTION_PAIRS - attention,
                "cue axis attention",
            )?;
            if options.position >= n {
                return Err("cue axis position outside a training prefix".into());
            }
            self.keyed_readout_input_count(path, n, shared_cap)?;
        }
        Ok(total)
    }

    /// Rank the unordered pairs of observed IDs by the norm of the mean origin cue
    /// gradient after applying that pair's signed multiplier. Labels are used only
    /// here. A fitted route is directly usable with `prepare_token_routed_readout`.
    pub fn fit_token_cue_axis(
        &self,
        path: &str,
        flat: &[usize],
        lengths: &[usize],
        targets: &[usize],
        options: CausalLmCueAxisOptions,
    ) -> CausalLmResult<CausalLmCueAxisFit> {
        let expected = self.cue_axis_input_count(path, lengths, options)?;
        if flat.len() != expected
            || lengths.len() != targets.len()
            || flat
                .iter()
                .chain(targets)
                .any(|&id| id >= self.config.vocabulary)
        {
            return Err("invalid cue axis training IDs, lengths or targets".into());
        }
        let mut rest = flat;
        let mut rows = Vec::with_capacity(lengths.len());
        let mut markers = BTreeSet::new();
        for &n in lengths {
            let (row, next) = rest.split_at(n);
            rest = next;
            rows.push(row);
            markers.insert(row[options.position]);
        }
        let ids: Vec<_> = markers.into_iter().collect();
        let k = ids.len();
        if !(2..=Self::MAX_CUE_AXIS_MARKERS).contains(&k) {
            return Err("cue axis needs 2..16 distinct token IDs at the observed position".into());
        }
        let width = self.config.width;
        let pairs = k * (k - 1) / 2;
        product(&[pairs, k, width], 1 << 22, "cue axis candidate work")?;
        product(&[k, width], 1 << 18, "cue axis gradient bank")?;
        let table = self.token.gather_rows(&ids)?;
        let embeddings: Vec<_> = table.data().chunks_exact(width).collect();
        let mut axes = Vec::with_capacity(pairs);
        for a in 0..k {
            for b in a + 1..k {
                if embeddings[a] == embeddings[b] {
                    continue;
                }
                let scales = embeddings
                    .iter()
                    .map(|x| token_route::contrast(x, embeddings[a], embeddings[b]))
                    .collect::<CausalLmResult<Vec<_>>>()?;
                axes.push((
                    CausalLmTokenCueRoute {
                        position: options.position,
                        positive_id: ids[a],
                        negative_id: ids[b],
                    },
                    scales,
                ));
            }
        }
        if axes.is_empty() {
            return Err("all observed cue axis embeddings coincide".into());
        }

        // Do not let initialization of the backward head change the forward
        // traversal halfway through a calibration bank or on a subsequent fit.
        let model = self.with_forward_readout_storage(CausalLmForwardStorage::OriginalPacked);
        let zero = vec![0.; width];
        let mut by_marker: Vec<Vec<Sum>> = (0..k)
            .map(|_| (0..width).map(|_| Sum::default()).collect())
            .collect();
        for (row, &target) in rows.iter().zip(targets) {
            let p = model.prepare_keyed_readout(path, row, options.max_cache_values - 1)?;
            let grad = p.token_nll_gradient(&zero, target, options.gain)?;
            let bin = ids
                .binary_search(&row[options.position])
                .expect("admitted training marker");
            for (sum, g) in by_marker[bin].iter_mut().zip(grad.cue_gradient) {
                sum.add(f64::from(g));
            }
        }
        let n = rows.len() as f64;
        let norm = |scales: &[f32]| {
            let mut squares = Sum::default();
            for j in 0..width {
                let mut component = Sum::default();
                for (bucket, &s) in by_marker.iter().zip(scales) {
                    component.add_scaled(&bucket[j], f64::from(s));
                }
                squares.add((component.value() / n).powi(2));
            }
            squares.value().sqrt()
        };
        let shared_mean_gradient_l2 = norm(&vec![1.; k]);
        let skipped_coincident_pairs = pairs - axes.len();
        let mut candidates = Vec::with_capacity(axes.len());
        let (mut best, mut route) = (0., None);
        for (selector, scales) in axes {
            let mean_gradient_l2 = norm(&scales);
            if !mean_gradient_l2.is_finite() || !shared_mean_gradient_l2.is_finite() {
                return Err("nonfinite cue axis training slope".into());
            }
            if mean_gradient_l2 > best {
                best = mean_gradient_l2;
                route = Some(selector);
            }
            candidates.push(CausalLmCueAxisCandidate {
                route: selector,
                mean_gradient_l2,
            });
        }
        Ok(CausalLmCueAxisFit {
            schema: "spiraltorch.token_cue_axis_fit.v1",
            base_id: self.base_model_identity().to_owned(),
            geometry_id: self.geometry_artifact_id().map(str::to_owned),
            lora_id: self.lora_artifact_id().map(str::to_owned),
            site: path.to_owned(),
            gain: f64::from(options.gain),
            examples: rows.len(),
            observed_ids: ids,
            skipped_coincident_pairs,
            shared_mean_gradient_l2,
            candidates,
            route,
        })
    }
}

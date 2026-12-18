// SPDX-License-Identifier: AGPL-3.0-or-later
//! Mine token-level hard negatives without evaluating the vocabulary head.
use super::*;

pub(in crate::causal_lm::query_geometry::blend) struct CueBatch {
    pub(in crate::causal_lm::query_geometry::blend) projections: CueProjections,
    width: usize,
    queries: Vec<f32>,
}

fn check_work(rows: usize, width: usize, cue: usize) -> CausalLmResult<()> {
    // Each prospective donor costs at most one membership scan and a dot
    // product. The search streams the candidates; no rows x rows matrix.
    let cost = width.checked_add(cue).ok_or("cue contrast work overflow")?;
    product(&[rows, rows, cost], 16 * MAX_VALUES, "cue contrast work")?;
    Ok(())
}

impl QueryGeometryBlend {
    #[cfg(test)]
    pub(in crate::causal_lm) fn full_cue_scores(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        pairs: &[usize],
        cue: usize,
        head: &[f32],
    ) -> CausalLmResult<(Vec<f32>, Vec<usize>)> {
        let projections = self
            .binding_read(ids, shape, pairs, cue, head, Some(CueScope::Prefix))?
            .1
            .unwrap();
        Ok((projections.scores, projections.lags))
    }

    pub(in crate::causal_lm::query_geometry::blend) fn check_cue_contrast(
        &self,
        shape: [usize; 2],
        pairs: &[usize],
        cue: usize,
    ) -> CausalLmResult<usize> {
        self.scan_plan(shape, pairs, cue)?;
        check_work(shape[0], self.experts[0].model.config.width, cue)?;
        self.input_count(shape, true)
    }

    pub(in crate::causal_lm::query_geometry::blend) fn cue_batch(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        pairs: &[usize],
        cue: usize,
        scope: CueScope,
    ) -> CausalLmResult<CueBatch> {
        // Keep the full readout's admission limits, including on the short path.
        self.scan_plan(shape, pairs, cue)?;
        self.input_count(shape, true)?;
        let gate = &self.experts[self.binding_expert()?];
        let model = &gate.model;
        let width = model.config.width;
        let layer = gate.config.layer;
        let mut pass = QueryPass::new(gate, shape, None, false)?;
        {
            let input = model.forward_blocks(model.embed(ids, shape)?, shape, 0..layer)?;
            let (_, fused) = model.normalized_qkv(layer, &input)?;
            let [query, _, _] = model.split_heads::<3>(&fused, shape)?;
            // This expert sees the same Q as in BlendPass. Reuse its exact
            // source transform, including signed cosine and odd bases.
            pass.route(&query)?;
        }
        let mut coordinates = model.merge_heads([&pass.next.sources], shape)?;
        drop(pass);
        let mut projections = CueProjections::for_scope(shape[0], scope);
        let mut queries = Vec::with_capacity(shape[0] * width);
        for row in coordinates.data_mut().chunks_exact_mut(width * shape[1]) {
            let (prefix, rest) = row.split_at_mut(cue * width);
            let question = &mut rest[..width];
            normalize_coordinate(question)?;
            for site in prefix.chunks_exact_mut(width) {
                normalize_coordinate(site)?;
            }
            projections.append(question, prefix.chunks_exact(width), cue, scope);
            queries.extend_from_slice(question);
        }
        Ok(CueBatch {
            projections,
            width,
            queries,
        })
    }
}

impl CueBatch {
    pub(in crate::causal_lm::query_geometry::blend) fn negatives(
        &self,
        ids: &[usize],
        steps: usize,
        cue: usize,
    ) -> CausalLmResult<Vec<usize>> {
        let prompts = ids.chunks_exact(steps);
        let queries = self.queries.chunks_exact(self.width);
        if queries.clone().any(|q| q.iter().all(|&x| x == 0.)) {
            return Err("cue contrast requires nonzero cue coordinates".into());
        }
        let mut tokens = Vec::with_capacity(prompts.len());
        for (row, q) in prompts.clone().zip(queries.clone()) {
            let mut best = None;
            for (donor, other) in prompts.clone().zip(queries.clone()) {
                let token = donor[cue];
                if row[..cue].contains(&token) {
                    continue;
                }
                let similarity = dot(q, other);
                // Repeated donors and exact ties are independent of row order.
                if best.is_none_or(|(s, t)| similarity > s || (similarity == s && token < t)) {
                    best = Some((similarity, token));
                }
            }
            let (_, token) = best.ok_or("no in-batch cue is absent from this prefix")?;
            tokens.push(token);
        }
        Ok(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_absent_donors_compete_and_suffix_does_not_veto_a_negative() -> CausalLmResult<()> {
        // Row 0 excludes token 2 (closer); tokens 4 and 3 tie. Token 3
        // is allowed because its only occurrence is after the question.
        let batch = CueBatch {
            projections: CueProjections {
                scores: vec![1.; 4],
                lags: vec![1; 4],
            },
            width: 2,
            queries: vec![1., 0., 1., 0., 0.6, 0.8, 0.6, -0.8],
        };
        let ids = [1, 2, 1, 3, 2, 2, 2, 1, 4, 4, 4, 4, 3, 3, 3, 3];
        assert_eq!(batch.negatives(&ids, 4, 2)?, [3, 1, 1, 1]);
        assert!(batch.negatives(&[1; 16], 4, 2).is_err());
        Ok(())
    }

    #[test]
    fn contrast_checks_the_quadratic_work_without_allocating() {
        assert!(check_work(48, 768, 8).is_ok());
        assert!(check_work(2048, 4, 1).is_err());
        assert!(check_work(2, usize::MAX, 1).is_err());
        assert!(check_work(usize::MAX, 4, 2).is_err());
    }
}

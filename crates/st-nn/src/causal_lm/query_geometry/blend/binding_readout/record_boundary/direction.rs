// SPDX-License-Identifier: AGPL-3.0-or-later
//! Corroborate a field match with references or a local contrast field.
//! Only the rejection logit moves; the underlying boundary is frozen.
mod consensus;
mod fallback;
mod sources;
use super::{signed, CausalLmResult, QueryBindingReadout, Signal, MAX_GAIN};
pub use sources::{QueryFieldRule, QuerySourceRule};
use std::sync::Arc;

const MAGIC: &[u8; 8] = b"STQBRO18";
const FUSED_MAGIC: &[u8; 8] = b"STQBRO19";
const CONSENSUS_MAGIC: &[u8; 8] = b"STQBRO20";
const MIXED_MAGIC: &[u8; 8] = b"STQBRO21";
const FIELD_MAGIC: &[u8; 8] = b"STQBRO22";

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Mode {
    Additive,
    Fused,
    Consensus,
    Mixed {
        pairs: usize,
    },
    QueryField {
        anchors: usize,
        rule: QueryFieldRule,
        max_turn: f64,
    },
}

impl Mode {
    // Mixed sections are canonical: sorted pairs, then sorted triples.
    // Only constructed after validating the section lengths.
    fn sections(self, ids: &[usize]) -> (&[usize], &[usize]) {
        let offset = match self {
            Self::QueryField { .. } => return (&[], &[]),
            Self::Consensus => 0,
            Self::Additive | Self::Fused => ids.len(),
            Self::Mixed { pairs } => 2 * pairs,
        };
        ids.split_at(offset)
    }

    // Keep the objective affine in the fitted gain. Fused mode interpolates
    // from the deployed parent to base - MAX_GAIN * sign(evidence), with
    // fraction gain * |evidence| / MAX_GAIN. No independent second budget.
    pub(super) fn weight(self, base: f32, parent: f32, evidence: f64) -> f64 {
        match self {
            Self::Additive => evidence,
            Self::Fused | Self::Consensus | Self::Mixed { .. } | Self::QueryField { .. } => {
                let shift = f64::from(parent) - f64::from(base);
                evidence + evidence.abs() * (shift / f64::from(MAX_GAIN))
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(in super::super) struct Direction {
    ids: Arc<[usize]>,
    field: Option<Arc<sources::Index>>,
    pub(super) gain: f32,
    pub(super) mode: Mode,
}

impl Direction {
    // Field header, deployment IDs, then disjoint labeled triples.
    pub(in super::super) const MAX_BYTES: usize =
        32 + 16 * QueryBindingReadout::MAX_RECORD_DIRECTIONS;

    pub(in super::super) fn prepare_for(
        &mut self,
        reader: &QueryBindingReadout,
    ) -> CausalLmResult<super::Boundary> {
        if let Mode::QueryField {
            anchors,
            rule,
            max_turn,
        } = self.mode
        {
            let policy = reader.direction_parent()?;
            reader.check_direction_ids(self.ids.to_vec(), policy.reject)?;
            let (keys, labels) = self.ids.split_at(anchors);
            let model = &reader.blend.experts[0].model;
            let width = model.config.width;
            let table = model.token.data();
            self.field = Some(Arc::new(sources::Index::new(
                keys,
                labels,
                rule,
                max_turn,
                |id| &table[id * width..(id + 1) * width],
            )?));
            Ok(policy)
        } else {
            reader.check_direction(&self.ids, self.mode)
        }
    }

    pub(in super::super) fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(match self.mode {
            Mode::Additive => MAGIC,
            Mode::Fused => FUSED_MAGIC,
            Mode::Consensus => CONSENSUS_MAGIC,
            Mode::Mixed { .. } => MIXED_MAGIC,
            Mode::QueryField { .. } => FIELD_MAGIC,
        });
        out.extend_from_slice(&self.gain.to_le_bytes());
        if let Mode::QueryField {
            anchors,
            rule,
            max_turn,
        } = self.mode
        {
            out.extend_from_slice(&(anchors as u32).to_le_bytes());
            out.extend_from_slice(&(((self.ids.len() - anchors) / 3) as u32).to_le_bytes());
            out.extend_from_slice(&(rule as u32).to_le_bytes());
            out.extend_from_slice(&max_turn.to_le_bytes());
        } else {
            let (pairs, triples) = self.mode.sections(&self.ids);
            let count = pairs.len() / 2 + triples.len() / 3;
            out.extend_from_slice(&(count as u32).to_le_bytes());
            if let Mode::Mixed { pairs } = self.mode {
                out.extend_from_slice(&(pairs as u32).to_le_bytes());
            }
        }
        for &token in self.ids.iter() {
            out.extend_from_slice(&(token as u32).to_le_bytes());
        }
    }

    pub(in super::super) fn decode(bytes: &[u8]) -> CausalLmResult<(Option<Self>, &[u8])> {
        let Some((tag, rest)) = bytes.split_first_chunk::<8>() else {
            return Ok((None, bytes));
        };
        if !matches!(
            tag,
            MAGIC | FUSED_MAGIC | CONSENSUS_MAGIC | MIXED_MAGIC | FIELD_MAGIC
        ) {
            return Ok((None, bytes));
        }
        let (header, bytes) = rest
            .split_first_chunk::<8>()
            .ok_or("truncated record direction")?;
        let [g, n] = header.as_chunks::<4>().0 else {
            unreachable!()
        };
        let gain = f32::from_le_bytes(*g);
        let count = u32::from_le_bytes(*n) as usize;
        if !(gain > 0.
            && gain <= MAX_GAIN
            && (1..=QueryBindingReadout::MAX_RECORD_DIRECTIONS).contains(&count))
        {
            return Err("invalid record direction header".into());
        }
        let (mode, words, bytes) = match tag {
            MAGIC => (Mode::Additive, 2 * count, bytes),
            FUSED_MAGIC => (Mode::Fused, 2 * count, bytes),
            CONSENSUS_MAGIC => (Mode::Consensus, 3 * count, bytes),
            FIELD_MAGIC => {
                let (head, tail) = bytes
                    .split_first_chunk::<16>()
                    .ok_or("truncated query field")?;
                let (n, head) = head.split_first_chunk::<4>().unwrap();
                let (rule, angle) = head.split_first_chunk::<4>().unwrap();
                let supports = u32::from_le_bytes(*n) as usize;
                let rule = QueryFieldRule::from_tag(u32::from_le_bytes(*rule))?;
                let max_turn = f64::from_le_bytes(angle.try_into().unwrap());
                if !(3..=QueryBindingReadout::MAX_RECORD_DIRECTIONS).contains(&supports)
                    || !(0.0..=std::f64::consts::PI).contains(&max_turn)
                {
                    return Err("invalid query field header".into());
                }
                (
                    Mode::QueryField {
                        anchors: count,
                        rule,
                        max_turn,
                    },
                    count + 3 * supports,
                    tail,
                )
            }
            MIXED_MAGIC => {
                let (n, tail) = bytes
                    .split_first_chunk::<4>()
                    .ok_or("truncated pair count")?;
                let pairs = u32::from_le_bytes(*n) as usize;
                if !(1..count).contains(&pairs) {
                    return Err("invalid mixed direction counts".into());
                }
                (Mode::Mixed { pairs }, 3 * count - pairs, tail)
            }
            _ => unreachable!(),
        };
        let (data, tail) = bytes
            .split_at_checked(4 * words)
            .ok_or("truncated record directions")?;
        let ids = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| u32::from_le_bytes(*x) as usize)
            .collect();
        Ok((
            Some(Self {
                gain,
                ids,
                mode,
                field: None,
            }),
            tail,
        ))
    }
}

// Orthogonally project the two unit vectors into the tangent plane at
// the anchor. Opposite displacements should disagree even at equal radii.
fn agreement(anchor: &[f32], reference: &[f32], query: &[f32]) -> f64 {
    tangent(anchor, reference, query).map_or(0., |t| t.agreement())
}

struct Tangent {
    twice_dot: f64,
    ref_sq: f64,
    query_sq: f64,
}

impl Tangent {
    fn agreement(&self) -> f64 {
        (self.twice_dot / (self.ref_sq + self.query_sq)).clamp(-1., 1.)
    }
}

fn tangent(anchor: &[f32], reference: &[f32], query: &[f32]) -> Option<Tangent> {
    let (mut aa, mut ar, mut aq, mut rr, mut qq) = (0., 0., 0., 0., 0.);
    for ((&a, &r), &q) in anchor.iter().zip(reference).zip(query) {
        let (a, r, q) = (f64::from(a), f64::from(r), f64::from(q));
        aa += a * a;
        ar += a * r;
        aq += a * q;
        rr += r * r;
        qq += q * q;
    }
    if ar <= 0. || aq <= 0. {
        return None;
    }
    let (sr, sq) = (ar / aa, aq / aa);
    let (mut uu, mut vv, mut uv) = (0., 0., 0.);
    for ((&a, &r), &q) in anchor.iter().zip(reference).zip(query) {
        let u = f64::from(r) - sr * f64::from(a);
        let v = f64::from(q) - sq * f64::from(a);
        uu += u * u;
        vv += v * v;
        uv += u * v;
    }
    let (s, t) = (uu / rr, vv / qq);
    // Do not infer orientation below the angular precision of the f32 table.
    if s.min(t) <= f64::from(f32::EPSILON).powi(2) {
        return None;
    }
    Some(Tangent {
        twice_dot: 2. * uv / (rr * qq).sqrt(),
        ref_sq: s,
        query_sq: t,
    })
}

impl QueryBindingReadout {
    /// Maximum number of anchors, with one or two references each.
    pub const MAX_RECORD_DIRECTIONS: usize = 256;

    /// A zero gain means this reader has no directional correction.
    pub fn record_direction_gain(&self) -> f32 {
        self.direction.as_ref().map_or(0., |d| d.gain)
    }

    /// False for additive readers and for parents without a fitted direction.
    pub fn uses_fused_record_direction(&self) -> bool {
        self.direction
            .as_ref()
            .is_some_and(|d| d.mode != Mode::Additive)
    }

    /// Interleaved anchor and reference token IDs in increasing anchor order.
    pub fn record_direction_pairs(&self) -> &[usize] {
        self.direction
            .as_ref()
            .map_or(&[], |d| d.mode.sections(&d.ids).0)
    }

    /// Flat (anchor, lower reference ID, higher reference ID) triples, or empty
    /// for readers without a fitted two-reference correction.
    pub fn record_direction_triples(&self) -> &[usize] {
        self.direction
            .as_ref()
            .map_or(&[], |d| d.mode.sections(&d.ids).1)
    }

    /// Ordered deployment IDs. Empty unless a query field was fitted.
    pub fn record_query_field_anchors(&self) -> &[usize] {
        self.field_direction().map_or(&[], |d| match d.mode {
            Mode::QueryField { anchors, .. } => &d.ids[..anchors],
            _ => &[],
        })
    }

    /// Flat (support anchor, known alias, outsider) triples, not deployment references.
    pub fn record_query_field_contrasts(&self) -> &[usize] {
        self.field_direction().map_or(&[], |d| match d.mode {
            Mode::QueryField { anchors, .. } => &d.ids[anchors..],
            _ => &[],
        })
    }

    pub fn record_query_field_rule(&self) -> Option<QueryFieldRule> {
        match self.field_direction()?.mode {
            Mode::QueryField { rule, .. } => Some(rule),
            _ => None,
        }
    }

    pub fn record_query_field_max_turn(&self) -> Option<f64> {
        match self.field_direction()?.mode {
            Mode::QueryField { max_turn, .. } => Some(max_turn),
            _ => None,
        }
    }

    fn direction_parent(&self) -> CausalLmResult<super::Boundary> {
        let policy = self
            .boundary
            .ok_or("record direction requires a fitted boundary")?;
        if self.direction.is_some()
            || (self.cue_sites().is_none() && self.cue_route_fields().is_empty())
        {
            return Err(
                "record direction requires fixed or restricted fields and no prior direction"
                    .into(),
            );
        }
        Ok(policy)
    }

    fn check_direction(&self, tokens: &[usize], mode: Mode) -> CausalLmResult<super::Boundary> {
        let policy = self.direction_parent()?;
        let (pairs, triples) = mode.sections(tokens);
        let (pairs, p_tail) = pairs.as_chunks::<2>();
        let (triples, t_tail) = triples.as_chunks::<3>();
        if !p_tail.is_empty()
            || !t_tail.is_empty()
            || !(1..=Self::MAX_RECORD_DIRECTIONS).contains(&(pairs.len() + triples.len()))
            || !pairs.is_sorted_by(|a, b| a[0] < b[0])
            || !triples.is_sorted_by(|a, b| a[0] < b[0])
            || triples.iter().any(|t| t[1] >= t[2])
        {
            return Err(
                "expected 1..256 canonical reference groups sorted by unique anchor".into(),
            );
        }
        self.check_direction_ids(tokens.to_vec(), policy.reject)?;
        Ok(policy)
    }

    fn check_direction_ids(&self, mut ids: Vec<usize>, reject: usize) -> CausalLmResult<()> {
        let vocab = self.blend.experts[0].model.config.vocabulary;
        ids.sort_unstable();
        if ids.windows(2).any(|p| p[0] == p[1])
            || ids
                .iter()
                .any(|&v| v >= vocab || v == reject || u32::try_from(v).is_err())
            || self.pairs.iter().any(|v| ids.binary_search(v).is_ok())
        {
            return Err(
                "expected disjoint in-vocabulary references outside items and rejection".into(),
            );
        }
        Ok(())
    }

    pub(super) fn direction_signal<'a>(
        &'a self,
        row: &[usize],
        cue: usize,
        lag: usize,
        score: f32,
        direction: &'a Direction,
    ) -> CausalLmResult<(&'a Direction, f64)> {
        let swap = self.cue_swap.as_ref().ok_or("missing record layout")?;
        let item = self.record_item_offset().ok_or("missing record item")?;
        let model = &self.blend.experts[0].model;
        let width = model.config.width;
        let table = model.token.data();
        let word = |id: usize| &table[id * width..(id + 1) * width];
        let Some((left, right, delta)) = swap.record_match(row, cue, lag, item, word) else {
            return Ok((direction, 0.));
        };
        if delta == 0. {
            return Ok((direction, 0.));
        }
        let anchor = if delta > 0. { left } else { right };
        let direction = direction.route(anchor, self.query_fallback.as_ref());
        let query = word(row[cue]);
        let weight = f64::from(self.effective_cue_weight(score));
        if let Mode::QueryField { anchors, .. } = direction.mode {
            let Ok(i) = direction.ids[..anchors].binary_search(&anchor) else {
                return Ok((direction, 0.));
            };
            let field = direction
                .field
                .as_ref()
                .ok_or("missing query field index")?;
            return Ok((
                direction,
                weight * field.signal(i, word(anchor), query, &word),
            ));
        }
        let (pairs, triples) = direction.mode.sections(&direction.ids);
        let pairs = pairs.as_chunks::<2>().0;
        let triples = triples.as_chunks::<3>().0;
        let alignment = if let Ok(i) = pairs.binary_search_by_key(&anchor, |p| p[0]) {
            agreement(word(anchor), word(pairs[i][1]), query)
        } else if let Ok(i) = triples.binary_search_by_key(&anchor, |p| p[0]) {
            let [_, a, b] = triples[i];
            consensus::agreement(word(anchor), word(a), word(b), query)
        } else {
            return Ok((direction, 0.));
        };
        Ok((direction, weight * alignment))
    }

    /// Fit a signed residual on top of a frozen rejection boundary. Provide
    /// trusted reference pairs separately from calibration or evaluation rows.
    /// Accepted checkpoints include these token IDs; do not use private IDs
    /// if the checkpoint will be shared.
    pub fn calibrate_record_direction(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
        pairs: &[usize],
    ) -> CausalLmResult<Self> {
        self.fit_direction(ids, shape, targets, cue, pairs, Mode::Additive)
    }

    /// Learn how far to interpolate from the frozen boundary to the
    /// directional decision. Both share one logit budget. As in additive
    /// mode, accepted checkpoints contain the supplied reference IDs.
    pub fn calibrate_fused_record_direction(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
        pairs: &[usize],
    ) -> CausalLmResult<Self> {
        self.fit_direction(ids, shape, targets, cue, pairs, Mode::Fused)
    }

    /// Fit a shared-budget correction from (anchor, reference, reference)
    /// triples in increasing anchor order. Disagreement keeps the parent
    /// decision. Accepted checkpoints store the IDs in canonical order.
    pub fn calibrate_consensus_record_direction(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
        triples: &[usize],
    ) -> CausalLmResult<Self> {
        if triples.len() > 3 * Self::MAX_RECORD_DIRECTIONS {
            return Err("too many record direction triples".into());
        }
        let mut tokens = triples.to_vec();
        for group in tokens.chunks_exact_mut(3) {
            group[1..].sort_unstable();
        }
        self.fit_direction(ids, shape, targets, cue, &tokens, Mode::Consensus)
    }

    /// Fit a direct query orientation from a single bank of disjoint labeled
    /// support anchors. No reference or label for a deployment anchor is needed.
    /// Checkpoints include the deployment and support token IDs.
    #[allow(clippy::too_many_arguments)]
    pub fn calibrate_record_query_field(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
        anchors: &[usize],
        contrasts: &[usize],
        max_turn: f64,
        rule: QueryFieldRule,
    ) -> CausalLmResult<Self> {
        if !(1..=Self::MAX_RECORD_DIRECTIONS).contains(&anchors.len())
            || contrasts.len() > 3 * Self::MAX_RECORD_DIRECTIONS
        {
            return Err("invalid query field size".into());
        }
        let mode = Mode::QueryField {
            anchors: anchors.len(),
            max_turn,
            rule,
        };
        self.fit_direction(
            ids,
            shape,
            targets,
            cue,
            &[anchors, contrasts].concat(),
            mode,
        )
    }

    fn fit_direction(
        &self,
        ids: &[usize],
        shape: [usize; 2],
        targets: &[usize],
        cue: usize,
        tokens: &[usize],
        mode: Mode,
    ) -> CausalLmResult<Self> {
        if tokens.len() > 4 * Self::MAX_RECORD_DIRECTIONS {
            return Err("too many record direction IDs".into());
        }
        let mut direction = Direction {
            ids: Arc::from(tokens),
            mode,
            gain: 0.,
            field: None,
        };
        let policy = direction.prepare_for(self)?;
        let (rows, tails) = self.boundary_examples(
            ids,
            shape,
            targets,
            cue,
            policy.reject,
            Signal::Direction(&direction, policy),
        )?;
        if !rows.iter().any(|r| r.positive) || !rows.iter().any(|r| !r.positive) {
            return Err("record direction requires answers and rejections".into());
        }
        let mut result = self.clone();
        if let Some(gain) = signed::fit_gain(&rows, &tails)? {
            direction.gain = gain;
            result.direction = Some(direction);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_field_header_is_bounded_and_round_trips() -> CausalLmResult<()> {
        for rule in [QueryFieldRule::Parallel, QueryFieldRule::Ambient] {
            let mode = Mode::QueryField {
                anchors: 2,
                rule,
                max_turn: 0.008,
            };
            let d = Direction {
                ids: Arc::from((0..11).collect::<Vec<_>>()),
                gain: 1.75,
                mode,
                field: None,
            };
            let mut raw = Vec::new();
            d.encode(&mut raw);
            assert_eq!(raw.len(), 32 + 4 * 11);
            assert_eq!(&raw[..8], b"STQBRO22");
            for n in 8..raw.len() {
                assert!(Direction::decode(&raw[..n]).is_err());
            }
            raw.extend(b"tail");
            let (decoded, rest) = Direction::decode(&raw)?;
            let got = decoded.unwrap();
            assert_eq!(rest, b"tail");
            assert_eq!((got.mode, got.gain, &got.ids), (mode, d.gain, &d.ids));
            for (offset, n) in [
                (12, 0u32),
                (12, 257),
                (16, 2),
                (16, u32::MAX),
                (20, 0),
                (20, 3),
            ] {
                let mut bad = raw.clone();
                bad[offset..offset + 4].copy_from_slice(&n.to_le_bytes());
                assert!(Direction::decode(&bad).is_err());
            }
            for turn in [f64::NAN, -0.01, 4., f64::INFINITY] {
                let mut bad = raw.clone();
                bad[24..32].copy_from_slice(&turn.to_le_bytes());
                assert!(Direction::decode(&bad).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn shared_budget_replaces_instead_of_stacking() -> CausalLmResult<()> {
        use super::super::adjust;
        for base in [-7.25_f32, 0., 1.125, 8.] {
            for delta in [-8., -3., 0., 0.125, 8.] {
                let parent = base + delta;
                for evidence in [-1_f64, -0.75, 0., 0.25, 1.] {
                    for gain in [0_f32, 2., 8.] {
                        let t = f64::from(gain) * evidence.abs() / 8.;
                        let end = f64::from(base) - 8. * evidence.signum();
                        let expected = (1. - t) * f64::from(parent) + t * end;
                        let w = Mode::Fused.weight(base, parent, evidence);
                        assert_eq!(w, Mode::Consensus.weight(base, parent, evidence));
                        assert_eq!(w, Mode::Mixed { pairs: 1 }.weight(base, parent, evidence));
                        let z = adjust(parent, gain, w)?;
                        assert_eq!(z, expected as f32);
                        assert!((z - base).abs() <= 8.);
                        assert_eq!(Mode::Additive.weight(base, parent, evidence), evidence);
                    }
                }
            }
        }
        // Saturated acceptance plus strong contrary evidence: the old
        // rule can only undo the shift. Fusion can reject the wrong item.
        let w = |mode: Mode| mode.weight(0., -8., -0.875);
        assert_eq!(adjust(-8., 8., w(Mode::Additive))?, -1.);
        assert_eq!(adjust(-8., 8., w(Mode::Fused))?, 6.);
        Ok(())
    }

    #[test]
    fn shared_gain_needs_help_in_both_directions() -> CausalLmResult<()> {
        use super::super::Example;
        let w = |base, parent, s| Mode::Fused.weight(base, parent, s);
        let pos = || Example::new(&[1., 2.], 0, 1, w(3., 2., 0.5));
        let neg = || Example::new(&[3., -8.], 1, 1, w(0., -8., -0.875));
        assert_eq!(signed::fit_gain(&[pos(), neg()], &[0.; 2])?, Some(8.));
        // Mirrored evidence with identical logits and targets contains
        // no usable direction. Do not retain a gain or move a winner.
        let indifferent =
            [0, 1].map(|t| [1., -1.].map(|s| Example::new(&[1., 2.], t, 1, w(2., 2., s))));
        assert_eq!(
            signed::fit_gain(indifferent.as_flattened(), &[0.; 4])?,
            None
        );
        let tie = Example::new(&[3., 3.], 1, 1, w(3., 3., 1.));
        assert_eq!(signed::fit_gain(&[pos(), neg(), tie], &[0.; 3])?, None);
        Ok(())
    }

    #[test]
    fn agreement_preserves_orientation_not_scale() {
        let a = [2., 0., 0.];
        let r = [4., 3., 0.];
        assert!((agreement(&a, &r, &[8., 6., 0.]) - 1.).abs() < 1e-14);
        assert!((agreement(&a, &r, &[8., -6., 0.]) + 1.).abs() < 1e-14);
        assert!((agreement(&a, &r, &[3., 4., 0.]) - 0.96).abs() < 1e-14);
        for q in [
            [0.; 3],
            a,
            [0., 1., 0.],
            [-1., 2., 0.],
            [8., 0., 6.],
            [1., 1e-9, 0.],
        ] {
            assert_eq!(agreement(&a, &r, &q), 0.);
            assert_eq!(agreement(&a, &q, &r), 0.);
        }
        assert_eq!(agreement(&[0.; 3], &r, &r), 0.);
    }
}

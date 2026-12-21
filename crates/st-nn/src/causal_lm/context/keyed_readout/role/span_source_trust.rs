//! Contract only the soft copy bonus. A tag is read from the physical source header,
//! never from an emitted prefix, target token, or vocabulary rival.
use super::*;
#[path = "span_trust_transfer.rs"]
mod transfer;
use transfer::Transfer;

#[derive(Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Feature {
    Constant,
    TagContrast,
    TagIdentity,
}

#[derive(Clone, Copy, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in super::super) struct SourceTrust {
    feature: Feature,
    #[serde(default, skip_serializing_if = "Transfer::is_sigmoid")]
    transfer: Transfer,
    marker: usize,
    anchors: [usize; 2],
    weight_bits: [u32; 2],
}

#[derive(Clone, Copy)]
pub(in super::super) struct Signal {
    pub(in super::super) state: &'static str,
    pub(in super::super) tag: Option<usize>,
    pub(in super::super) coordinate: Option<f64>,
    pub(in super::super) gain: f64,
    pub(in super::super) derivative: f64,
}
impl Signal {
    fn fixed(state: &'static str, gain: f64) -> Self {
        Self {
            state,
            tag: None,
            coordinate: None,
            gain,
            derivative: 0.,
        }
    }
}
impl SourceTrust {
    pub(in super::super) fn new(
        feature: &str,
        link: &str,
        marker: usize,
        anchors: [usize; 2],
    ) -> CausalLmResult<Self> {
        let feature = match feature {
            "constant" => Feature::Constant,
            "tag_contrast" => Feature::TagContrast,
            "tag_identity" => Feature::TagIdentity,
            _ => return Err("unknown source trust feature".into()),
        };
        Ok(Self {
            feature,
            transfer: Transfer::parse(link).ok_or("unknown source trust transfer")?,
            marker,
            anchors,
            weight_bits: [0; 2],
        })
    }
    pub(in super::super) fn weights(self) -> [f32; 2] {
        self.weight_bits.map(f32::from_bits)
    }
    pub(in super::super) fn set_weights(&mut self, w: [f32; 2]) {
        self.weight_bits = w.map(f32::to_bits);
    }
    pub(in super::super) fn same_policy(self, other: Self) -> bool {
        self.feature == other.feature
            && self.transfer == other.transfer
            && self.anchors == other.anchors
            && self.marker == other.marker
    }
    pub(in super::super) fn validate(
        self,
        slot: StoredSuffixReadout,
        vocab: usize,
    ) -> CausalLmResult<()> {
        let p = slot.value_spans.ok_or("missing trust span")?;
        let s = slot
            .successor
            .ok_or("source trust requires a fitted positive direct-logit successor")?;
        let [a, b] = self.anchors;
        if !matches!(s.name(), "uniform_logit" | "addressed_logit")
            || s.weight() <= 0.
            || [a, b, self.marker]
                .iter()
                .any(|&id| id >= vocab || id == p.start || id == p.delimiter)
            || a == b
            || [a, b].contains(&self.marker)
            || !self
                .weights()
                .iter()
                .all(|w| w.abs() <= StoredSuffixReadout::LIMIT)
            || (self.feature == Feature::Constant && self.weight_bits[1] != 0)
        {
            return Err("invalid source trust layout, anchor IDs or coefficients".into());
        }
        Ok(())
    }
    pub(in super::super) fn extended(self) -> bool {
        self.feature == Feature::TagIdentity || !self.transfer.is_sigmoid()
    }
    pub(in super::super) fn policy(self) -> (&'static str, &'static str, usize, [usize; 2]) {
        let feature = match self.feature {
            Feature::Constant => "constant",
            Feature::TagContrast => "tag_contrast",
            Feature::TagIdentity => "tag_identity",
        };
        (feature, self.transfer.name(), self.marker, self.anchors)
    }
    pub(in super::super) fn signal(
        self,
        slot: StoredSuffixReadout,
        view: &NativeCausalLmBoundRoleReadout,
        completed: usize,
    ) -> CausalLmResult<Signal> {
        let cue = view.layout().0.role_route()?;
        let p = slot.value_spans.ok_or("missing trust span")?;
        let source = view
            .post_cue_recent(cue.selector.position)
            .and_then(|r| r.len().checked_sub(completed).map(|n| &r[..n]));
        let header = source.and_then(|s| p.column(s, 0).map(|(_, n)| &s[..n]));
        let Some((head, keys)) =
            header.and_then(|h| view.bound_keys_before(h.len()).map(|keys| (h, keys)))
        else {
            return Ok(Signal::fixed("invalid_source", 0.));
        };
        if !slot.scope.accepts(cue, Some(false)) || keys.contains(&self.marker) {
            return Ok(Signal::fixed("invalid_source", 0.));
        }
        let mut matches = head
            .iter()
            .enumerate()
            .filter(|(_, id)| **id == self.marker);
        let Some((i, _)) = matches.next() else {
            return Ok(Signal::fixed("unmarked", 1.));
        };
        let Some(tag) = head
            .get(i + 1)
            .copied()
            .filter(|t| !keys.contains(t) && ![p.start, p.delimiter, self.marker].contains(t))
        else {
            return Ok(Signal::fixed("invalid_tag", 0.));
        };
        if matches.next().is_some() {
            return Ok(Signal::fixed("invalid_tag", 0.));
        }
        let x = match self.feature {
            Feature::Constant => 0.,
            Feature::TagIdentity if tag == self.anchors[0] => 1.,
            Feature::TagIdentity if tag == self.anchors[1] => -1.,
            Feature::TagIdentity => 0.,
            Feature::TagContrast => key_value::embedding_coordinate(view, tag, self.anchors)?,
        };
        let [b, w] = self.weights().map(f64::from);
        let (gain, derivative) = self.transfer.value_and_derivative(b + w * x);
        Ok(Signal {
            state: "tagged",
            tag: Some(tag),
            coordinate: Some(x),
            gain,
            derivative,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn logistic_derivative_stays_finite_on_saturated_positive_and_negative_tags() {
        for z in [0., 4., 64., 128.] {
            let (lo, ld) = Transfer::Sigmoid.value_and_derivative(-z);
            let (hi, hd) = Transfer::Sigmoid.value_and_derivative(z);
            assert!((lo + hi - 1.).abs() < 1e-15 && hd > 0. && hd == ld);
        }
    }
}

//! Fit the decision surfaces of a specific, frozen serving gate without moving either threshold.
use super::*;

pub(super) struct Batch<'a> {
    pub gate: &'a admission::Stored,
    pub lanes: &'a [[[f64; 2]; 3]],
    pub required: f64,
    pub positives: usize,
}

// The Clarke choice for max alone is symmetric. At a change of winning lane the
// gate itself can jump; use the tied branch's value, not a derivative across that jump.
pub(super) fn extrema(z: [f64; 3], omit: Option<usize>) -> (f64, [f64; 3]) {
    let v = (0..3)
        .filter(|i| Some(*i) != omit)
        .map(|i| z[i])
        .fold(f64::NEG_INFINITY, f64::max);
    let count = (0..3).filter(|&i| Some(i) != omit && z[i] == v).count();
    (
        v,
        std::array::from_fn(|i| {
            if Some(i) != omit && z[i] == v {
                1. / count as f64
            } else {
                0.
            }
        }),
    )
}

pub(super) fn logistic(x: f64) -> (f64, f64) {
    let e = libm::exp(-x.abs());
    (
        x.max(0.) + libm::log1p(e),
        (if x >= 0. { 1. } else { e }) / (1. + e),
    )
}

pub(super) fn row(
    z: [f64; 3],
    y: usize,
    required: f64,
    null: f64,
    dnull: [f64; 3],
) -> ([f64; 2], [[f64; 3]; 2]) {
    let mut loss = [0.; 2];
    let mut g = [[0.; 3]; 2];
    if y < 3 {
        // Normalize over both other candidates; the loss scale does not double.
        let errs = z.map(|v| required + v - z[y] - std::f64::consts::LN_2);
        let peak = (0..3)
            .filter(|&i| i != y)
            .map(|i| errs[i])
            .fold(0., f64::max);
        let exp = std::array::from_fn::<_, 3, _>(|i| {
            if i == y {
                0.
            } else {
                libm::exp(errs[i] - peak)
            }
        });
        let den = libm::exp(-peak) + exp.iter().sum::<f64>();
        loss[0] = peak + libm::log(den);
        g[0] = exp.map(|v| v / den);
        g[0][y] = -g[0].iter().sum::<f64>();
        let (n, v) = logistic(required + null - z[y]);
        loss[1] = n;
        g[1] = std::array::from_fn(|i| v * (dnull[i] - f64::from(i == y)));
    } else {
        let (top, dt) = extrema(z, None);
        let (n, v) = logistic(top - null - required);
        loss[1] = n;
        g[1] = std::array::from_fn(|i| v * (dt[i] - dnull[i]));
    }
    (loss, g)
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Stored {
    gate: String,
    // competitor and null, each with initial/final binary64 in portable u32 limbs
    losses: [[[u32; 2]; 2]; 2],
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CausalLmSpanDecisionMarginReport {
    pub training_gate_id: String,
    pub initial_final_competitor: [f64; 2],
    pub initial_final_null: [f64; 2],
}
impl Stored {
    pub(super) fn new(gate: &str, first: [f64; 2], last: [f64; 2]) -> Self {
        Self {
            gate: gate.into(),
            losses: std::array::from_fn(|i| {
                [first[i], last[i]].map(|x| [x.to_bits() as u32, (x.to_bits() >> 32) as u32])
            }),
        }
    }
    pub(super) fn report(&self) -> CausalLmSpanDecisionMarginReport {
        let [initial_final_competitor, initial_final_null] = self
            .losses
            .map(|a| a.map(|[l, h]| f64::from_bits(u64::from(l) | (u64::from(h) << 32))));
        CausalLmSpanDecisionMarginReport {
            training_gate_id: self.gate.clone(),
            initial_final_competitor,
            initial_final_null,
        }
    }
}
impl CausalLmSpanDecisionMarginReport {
    pub(super) fn valid(&self) -> bool {
        valid_id(&self.training_gate_id)
            && self
                .initial_final_competitor
                .iter()
                .chain(&self.initial_final_null)
                .all(|x| x.is_finite() && *x >= 0.)
    }
}

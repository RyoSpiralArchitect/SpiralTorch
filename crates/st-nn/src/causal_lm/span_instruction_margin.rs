//! Choose a quantized instruction amplitude inside the winning training decision cell.
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct CausalLmInstructionMargin {
    pub nearest_ticks: i16,
    /// Inclusive bounds: every training observation selects the same branch throughout.
    pub decision_interval: [i16; 2],
    pub requested_radius_ticks: u16,
    /// Largest symmetric tick perturbation inside both the decision cell and the fit budget.
    pub certified_radius_ticks: u16,
}

/// The search already records the nearest-to-zero tick of each distinct decision pattern.
/// A positive representative starts a cell; a negative representative ends one.
pub(super) fn select(
    candidates: &[i16],
    nearest: i16,
    limit: i16,
    request: u16,
) -> (i16, CausalLmInstructionMargin) {
    let (mut lo, mut hi) = (-i32::from(limit), i32::from(limit));
    for &rep in candidates.iter().filter(|&&t| t != 0) {
        let start = i32::from(rep) + i32::from(rep < 0);
        if start <= i32::from(nearest) {
            lo = lo.max(start);
        } else {
            hi = hi.min(start - 1);
        }
    }
    within(nearest, [lo as i16, hi as i16], request)
}

pub(super) fn within(
    nearest: i16,
    interval: [i16; 2],
    request: u16,
) -> (i16, CausalLmInstructionMargin) {
    let [lo, hi] = interval.map(i32::from);
    let radius = i32::from(request).min((hi - lo) / 2);
    // Without a strict cost improvement, stability is diagnostic only: keep the parent.
    let chosen = if nearest == 0 {
        0
    } else {
        0i32.clamp(lo + radius, hi - radius)
    };
    (
        chosen as i16,
        CausalLmInstructionMargin {
            nearest_ticks: nearest,
            decision_interval: interval,
            requested_radius_ticks: request,
            certified_radius_ticks: (chosen - lo).min(hi - chosen) as u16,
        },
    )
}

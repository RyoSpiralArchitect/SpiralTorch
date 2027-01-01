// SPDX-License-Identifier: AGPL-3.0-or-later
// © 2025 Ryo ∴ SpiralArchitect (kishkavsesvit@icloud.com)
// Part of SpiralTorch — Licensed under AGPL-3.0-or-later.
// Unauthorized derivative works or closed redistribution prohibited under AGPL §13.

//! Multi-branch MetaMEMB synchronisation primitives for Z-space PSI pipelines.
//!
//! This module ports the `MetaMEMB_SynchroMonolith.py` prototype to Rust so that
//! the PSI-capable Z-space coherence engine can synchronise several branches in
//! lockstep.  The original Python version combined an in-process pub/sub bus,
//! MetaMEMB samplers, κ(γ) identification, and Arnold tongue visualisation.
//! Live users can subscribe to each stage on a threaded event bus. Finite
//! learning passes use the same sampler, estimator and map with a local
//! clock, so thread scheduling cannot alter the requested sample window.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::f64::consts::PI;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::Duration;

#[cfg(feature = "golden")]
use crate::golden::{GoldenBlackcatPulse, GoldenCooperativeDirective};
use st_core::telemetry::atlas::AtlasFragment;
use st_core::telemetry::hub::merge_atlas_fragment;
#[cfg(feature = "psi")]
use st_core::telemetry::hub::set_last_psi;
#[cfg(feature = "psi")]
use st_core::telemetry::psi::{PsiComponent, PsiReading};
#[cfg(test)]
use st_core::theory::circle_map::fit_phase_increments;
use st_core::theory::circle_map::{
    checked_grid_size, drive_detuning, first_section_tick, fit_observations, grid_axis,
    measure_rotation, phase_modulation, section_reached, CircleRotation, PhaseObservation,
    SectionDeadline,
};
use st_core::theory::zpulse::{ZPulse, ZScale, ZSource, ZSupport};
use st_tensor::{emit_tensor_op, emit_tensor_op_meta};

fn lock_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            let guard = poisoned.into_inner();
            mutex.clear_poison();
            guard
        }
    }
}

fn finite_nonnegative_strength(value: f64) -> f64 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

// Zero has one drive identity. For dormant NaN drives, preserve the
// observation stream only when the payload is unchanged.
fn same_drive(a: f64, b: f64) -> bool {
    a == b || a.to_bits() == b.to_bits()
}

/// Per-branch dynamical parameters used to synthesise PSI samples.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PsiBranchState {
    pub branch_id: String,
    pub gamma: f64,
    pub lambda: f64,
    pub wd: f64,
    pub omega0: f64,
    pub drift_coupled: f64,
    pub phase0: f64,
}

impl PsiBranchState {
    pub fn new(branch_id: impl Into<String>) -> Self {
        Self {
            branch_id: branch_id.into(),
            gamma: 1.3,
            lambda: 1.0,
            wd: 0.7,
            omega0: 0.72,
            drift_coupled: 1.05,
            phase0: 0.0,
        }
    }

    fn starts_section_after(&self, previous: &Self, clock_moved: bool) -> bool {
        clock_moved || !same_drive(previous.wd, self.wd)
    }

    /// Period between successive section crossings for a driven branch.
    /// Nonpositive or nonfinite drive frequencies have no finite section.
    pub fn poincare_period(&self) -> f64 {
        if self.wd.is_finite() && self.wd > 0.0 {
            2.0 * PI / self.wd
        } else {
            f64::INFINITY
        }
    }
}

/// Global synchronisation state shared across branches.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SyncState {
    pub tau: f64,
    pub step: f64,
    pub seed: u64,
    pub epoch: u64,
    pub branches: BTreeMap<String, PsiBranchState>,
}

impl Default for SyncState {
    fn default() -> Self {
        Self {
            tau: 0.0,
            step: 0.01,
            seed: 42,
            epoch: 0,
            branches: BTreeMap::new(),
        }
    }
}

impl SyncState {
    // A callback edits a snapshot, not the stream. Retain the latest
    // value of every untouched field, including NaNs and signed zeros.
    fn rebase(&mut self, before: &Self, started: u64, clock: &StreamClock) {
        let live = &clock.committed;
        let merge = |draft: &mut f64, old: f64, current: f64| {
            if draft.to_bits() == old.to_bits() {
                *draft = current;
            }
        };
        merge(&mut self.tau, before.tau, live.tau);
        merge(&mut self.step, before.step, live.step);
        if self.epoch == before.epoch {
            self.epoch = live.epoch;
        }
        if self.seed == before.seed {
            self.seed = live.seed;
        }
        self.branches.retain(|id, draft| {
            let Some(old) = before.branches.get(id) else {
                return true; // Explicit addition by the callback.
            };
            let Some(now) = live.branches.get(id) else {
                return false; // Do not resurrect a removed registration.
            };
            if draft.branch_id == old.branch_id {
                draft.branch_id.clone_from(&now.branch_id);
            }
            merge(&mut draft.gamma, old.gamma, now.gamma);
            merge(&mut draft.lambda, old.lambda, now.lambda);
            merge(&mut draft.wd, old.wd, now.wd);
            merge(&mut draft.omega0, old.omega0, now.omega0);
            merge(
                &mut draft.drift_coupled,
                old.drift_coupled,
                now.drift_coupled,
            );
            merge(&mut draft.phase0, old.phase0, now.phase0);
            true
        });
        for (id, branch) in &live.branches {
            if !before.branches.contains_key(id) {
                self.branches
                    .entry(id.clone())
                    .or_insert_with(|| branch.clone());
            } else if clock.registrations[id].opened > started {
                // Both edits and explicit removals applied to the old ID.
                // A delete followed by reinsertion is a different branch,
                // even if all its parameter values happen to be identical.
                self.branches.insert(id.clone(), branch.clone());
            }
        }
    }
}

/// Events exchanged via the [`SynchroBus`].
#[derive(Clone, Debug)]
pub enum SynchroEvent {
    /// A complete snapshot. Missing branches leave the sampler and
    /// estimator; reusing an ID later starts a new observation window.
    State(SyncState),
    BranchState(PsiBranchState),
    /// Starts at tau, then advances the bus to tau + step. A manual
    /// jump or rewind begins a fresh sampling section on every branch.
    /// With fixed step, either repeated addition or origin + i * step
    /// (i counts received ticks) can keep the same section. Also accepts
    /// integer-rate division and a grid in decimal notation. Integer
    /// clocks may convert operands to binary64 first, or divide two
    /// u64s and round only the quotient (including the step 1/rate).
    /// The origin and step may each have several shortest round-trip spellings
    /// (fewest significant digits); the chosen pair must stay fixed.
    /// When the initial index matches the first reading, multiplication
    /// and integer-rate division can start at that index rather than zero.
    /// A split clock separates whole seconds and a remainder. The latter
    /// is divided by the rate or multiplied by the step (optionally
    /// fused with its adjacent addition). For a relative split clock the
    /// three terms (origin, whole seconds, fractional seconds) may be
    /// added in any fixed order. The same clock rule, divisor, conversion
    /// and addition order must explain the entire manual fixed-step run.
    /// A change of step may also start exactly at the
    /// committed endpoint. The built-in [`Ticker`] always starts at
    /// that endpoint. A manual run after it starts with new clock rules
    /// and preserves observations only at the exact endpoint.
    /// Moving backwards always restarts the section, even when the new
    /// step is larger.
    /// A finite clock saturates at the largest finite time, just as a
    /// positive step below one ulp may leave the current time unchanged.
    Tick {
        index: u64,
        tau: f64,
        step: f64,
    },
    /// A manually published sample belongs to the current registration,
    /// or to a standalone stream if there is none. A complete State
    /// snapshot ends standalone windows and releases their drive stamps.
    /// A reported drive change retires pending fits and heatmaps of that ID.
    /// Sampler output belongs to the registration at the original tick.
    /// Raw subscribers can still receive a delayed sample after removal;
    /// estimators do not reuse it for a new registration of the same ID.
    PhaseSample {
        branch_id: String,
        sample_index: u64,
        t: f64,
        phi: f64,
        params: PsiBranchState,
    },
    KappaUpdate {
        branch_id: String,
        omega_hat: f64,
        k_hat: f64,
        kappa_hat: f64,
        rmse: f64,
        params: PsiBranchState,
    },
    HeatmapUpdate(HeatmapResult),
    Shutdown,
}

// Changing the drive or moving the clock starts a new section,
// but only leaving and rejoining invalidates edits to a registration.
#[derive(Clone, Copy)]
struct Registration {
    opened: u64,
    section: u64,
}

// Keep invalid readings invalid. Only positive overflow lands on the
// last finite clock value, for both snapshots and indexed predictions.
fn finite_endpoint(t: f64) -> f64 {
    if t == f64::INFINITY {
        f64::MAX
    } else {
        t
    }
}

fn tick_end(tau: f64, step: f64) -> f64 {
    finite_endpoint(tau + step)
}

// The public index may restart without moving the clock. Track the
// current fixed-step run by delivery order instead. At coarse absolute
// times rounding of a single addition can exceed a quarter step.
#[derive(Clone, Copy)]
struct Cadence {
    first_index: u64,
    origin: f64,
    last: f64,
    step: f64,
    count: u64,
}

// All shortest decimals mapping to a binary64 lie in one contiguous
// rounding interval. Walk it in both directions, including across powers
// of ten (e.g. 9e-324 and 1e-323). A binary64 needs at most 17 digits.
#[derive(Clone, Copy)]
struct DecimalTerm {
    coefficient: i64,
    power: i32,
}

impl DecimalTerm {
    fn spellings(x: f64) -> Vec<Self> {
        if x == 0. {
            return vec![Self {
                coefficient: 0,
                power: 0,
            }];
        }
        let text = format!("{:e}", x.abs());
        let (m, e) = text.split_once('e').expect("finite clock");
        let digits = m.replace('.', "");
        let first = 10_i64.pow(digits.len() as u32 - 1);
        let last = 10 * first - 1;
        let coefficient = digits.parse::<i64>().expect("binary64 significand");
        let power = e.parse::<i32>().expect("binary64 exponent") - digits.len() as i32 + 1;
        let sign = if x < 0. { -1 } else { 1 };
        let mut terms = vec![Self {
            coefficient: sign * coefficient,
            power,
        }];
        for direction in [-1, 1] {
            let (mut value, mut scale) = (coefficient, power);
            loop {
                value += direction;
                if value < first {
                    value = last;
                    scale -= 1;
                } else if value > last {
                    value = first;
                    scale += 1;
                }
                if format!("{value}e{scale}").parse::<f64>().ok() != Some(x.abs()) {
                    break;
                }
                terms.push(Self {
                    coefficient: sign * value,
                    power: scale,
                });
            }
        }
        terms
    }

    // Even the largest 17-digit significand times a u64 fits in i128.
    // Multiply the absolute index before the first binary64 rounding.
    fn multiple(self, index: u64) -> Option<f64> {
        let v = i128::from(self.coefficient) * i128::from(index);
        format!("{v}e{}", self.power).parse().ok()
    }

    fn endpoint(self, step: Self, count: u64) -> Option<f64> {
        use num_bigint::BigInt;
        let power = self.power.min(step.power);
        let align =
            |t: Self| BigInt::from(t.coefficient) * BigInt::from(10).pow((t.power - power) as u32);
        let value = align(self) + align(step) * count;
        format!("{value}e{power}").parse().ok()
    }
}

// The same counter can be converted by division, multiplication by the
// tick duration, or a fused multiply-add with an adjacent time origin.
// Select the arithmetic once, not afresh at every second boundary.
// Divide before rounding either input. For two positive u64s the result
// is normal in binary64, and the scaled dividend fits in 117 bits.
fn tick_ratio(index: u64, divisor: u64) -> f64 {
    debug_assert_ne!(divisor, 0);
    if index == 0 || (index <= 1 << 53 && divisor <= 1 << 53) {
        return index as f64 / divisor as f64;
    }
    let i = index.leading_zeros();
    let d = divisor.leading_zeros();
    let a = index << i;
    let b = divisor << d;
    let adjust = u32::from(a < b);
    let scaled = u128::from(a) << (52 + adjust);
    let denominator = u128::from(b);
    let mantissa = (scaled / denominator) as u64;
    let remainder = 2 * (scaled % denominator);
    let up = remainder > denominator || (remainder == denominator && mantissa & 1 != 0);
    // Include the leading significand bit in the addition. Rounding
    // through the next power of two then carries into the exponent.
    let exponent = 1022 + d - i - adjust;
    f64::from_bits((u64::from(exponent) << 52) + mantissa + u64::from(up))
}

// The reciprocal of the rounded step is only a starting point: an
// integer rate need not itself be representable. Intersect the interval
// of reciprocals that round to this step with the positive u64s.
fn once_rounded_rates(step: f64) -> impl Iterator<Item = u64> {
    let mut next = if (1. / u64::MAX as f64..=1.).contains(&step) {
        let mut d = step.recip() as u64;
        while d > 1 && tick_ratio(1, d - 1) <= step {
            d -= 1;
        }
        Some(d)
    } else {
        None
    };
    std::iter::from_fn(move || {
        while let Some(d) = next {
            let duration = tick_ratio(1, d);
            if duration < step {
                next = None;
                return None;
            }
            next = d.checked_add(1);
            if duration == step {
                return Some(d);
            }
        }
        None
    })
}

#[derive(Clone, Copy)]
enum Fraction {
    Divide,
    Quotient,
    Product,
    Fused,
}

#[derive(Clone, Copy)]
struct SplitTick {
    divisor: u64,
    conversion: Fraction,
}

impl SplitTick {
    fn whole(self, k: u64) -> f64 {
        (k / self.divisor) as f64
    }

    fn add_part(self, k: u64, base: f64, step: f64) -> f64 {
        let remainder = k % self.divisor;
        let ticks = remainder as f64;
        match self.conversion {
            Fraction::Quotient => base + tick_ratio(remainder, self.divisor),
            Fraction::Divide => base + ticks / self.divisor as f64,
            Fraction::Product => base + ticks * step,
            Fraction::Fused => ticks.mul_add(step, base),
        }
    }

    fn seconds(self, k: u64, step: f64) -> f64 {
        self.add_part(k, self.whole(k), step)
    }
}

#[derive(Clone, Copy)]
enum SplitOrder {
    OriginLast,
    WholeFirst,
    PartFirst,
    Absolute,
}

// A section needs one explanation for its *whole* history. Do not mix
// relative and absolute clocks, or choose another integer divisor after
// rounding happens to make the two clocks agree for one tick.
#[derive(Clone, Copy)]
enum ClockRule {
    Repeated,
    Relative,
    Fused,
    Absolute,
    Decimal {
        origin: DecimalTerm,
        step: DecimalTerm,
    },
    AbsoluteDecimal(DecimalTerm),
    Split {
        tick: SplitTick,
        order: SplitOrder,
    },
    Quotient {
        divisor: u64,
        absolute: bool,
    },
    Rate {
        rate: f64,
        absolute: bool,
    },
}

impl Cadence {
    fn allow_split(self, rules: &mut Vec<ClockRule>, tick: SplitTick) {
        let mut allow = |order| rules.push(ClockRule::Split { tick, order });
        allow(SplitOrder::OriginLast);
        if self.origin != 0. {
            allow(SplitOrder::WholeFirst);
            allow(SplitOrder::PartFirst);
        }
        if self.first_index != 0 && tick.seconds(self.first_index, self.step) == self.origin {
            allow(SplitOrder::Absolute);
        }
    }

    fn rules(self, rules: &mut Vec<ClockRule>) {
        use ClockRule::*;
        rules.clear();
        rules.extend([Repeated, Relative, Fused]);
        if finite_endpoint(self.first_index as f64 * self.step) == self.origin {
            rules.push(Absolute);
        }
        let steps = DecimalTerm::spellings(self.step);
        if self.first_index != 0 {
            for &step in &steps {
                if step.multiple(self.first_index).map(finite_endpoint) == Some(self.origin) {
                    rules.push(AbsoluteDecimal(step));
                }
            }
        }
        for origin in DecimalTerm::spellings(self.origin) {
            rules.extend(steps.iter().map(|&step| Decimal { origin, step }));
        }

        // Inverting 1/49, for example, gives the float just above 49.
        // Generate only exact reciprocal preimages once per run.
        let mut add_rate = |rate: f64| {
            if rate.fract() != 0. || rate < 1. {
                return;
            }
            rules.push(Rate {
                rate,
                absolute: false,
            });
            if self.first_index != 0 && self.first_index as f64 / rate == self.origin {
                rules.push(Rate {
                    rate,
                    absolute: true,
                });
            }
            if rate > u64::MAX as f64 {
                return;
            }
            // Large integer rates need not be exactly representable. The
            // wider adjacent half-spacing bounds the interval (at most
            // 2049 candidates); the cast resolves ties at either end.
            let rounded = rate as u64;
            let radius = ((rate.next_up() - rate) * 0.5) as u64;
            for v in rounded.saturating_sub(radius)..=rounded.saturating_add(radius) {
                if v as f64 == rate {
                    // Dividing by a binary power is exact here, so all
                    // three conversions give one and the same result.
                    let conversions: &[Fraction] =
                        if rate.to_bits() & ((1 << (f64::MANTISSA_DIGITS - 1)) - 1) == 0 {
                            &[Fraction::Divide]
                        } else {
                            &[Fraction::Divide, Fraction::Product, Fraction::Fused]
                        };
                    for &conversion in conversions {
                        let tick = SplitTick {
                            divisor: v,
                            conversion,
                        };
                        self.allow_split(rules, tick);
                    }
                }
            }
        };
        let rate = self.step.recip();
        if rate.recip() == self.step {
            add_rate(rate);
        }
        for next in [f64::next_down, f64::next_up] {
            let mut r = next(rate);
            while r.is_finite() && r >= 1. && r.recip() == self.step {
                add_rate(r);
                r = next(r);
            }
        }
        // Keep the cast-first rules: index as f64 / rate and a
        // once-rounded integer quotient are different clock histories.
        for divisor in once_rounded_rates(self.step) {
            rules.push(Quotient {
                divisor,
                absolute: false,
            });
            if self.first_index != 0 && tick_ratio(self.first_index, divisor) == self.origin {
                rules.push(Quotient {
                    divisor,
                    absolute: true,
                });
            }
            // Below this limit the split remainder fits exactly too.
            if divisor > 1 << 53 {
                self.allow_split(
                    rules,
                    SplitTick {
                        divisor,
                        conversion: Fraction::Quotient,
                    },
                );
                // A step obtained before rounding the divisor can still
                // scale the remainder. If both reciprocals agree,
                // add_rate already included these clocks.
                if (divisor as f64).recip() != self.step {
                    for conversion in [Fraction::Product, Fraction::Fused] {
                        self.allow_split(
                            rules,
                            SplitTick {
                                divisor,
                                conversion,
                            },
                        );
                    }
                }
            }
        }
    }

    fn accepts(self, rule: ClockRule, expected: f64, tau: f64) -> bool {
        if tau < self.last {
            return false;
        }
        if self.last == f64::MAX {
            return true;
        }
        let i = self.count as f64;
        let absolute = || self.first_index.checked_add(self.count);
        let predicted = match rule {
            ClockRule::Repeated => Some(expected),
            ClockRule::Relative => Some(self.origin + i * self.step),
            ClockRule::Fused => Some(i.mul_add(self.step, self.origin)),
            ClockRule::Absolute => absolute().map(|k| k as f64 * self.step),
            ClockRule::Decimal { origin, step } => origin.endpoint(step, self.count),
            ClockRule::AbsoluteDecimal(step) => absolute().and_then(|k| step.multiple(k)),
            ClockRule::Split { tick, order } => {
                let k = self.count;
                match order {
                    SplitOrder::OriginLast => Some(self.origin + tick.seconds(k, self.step)),
                    SplitOrder::WholeFirst => {
                        Some(tick.add_part(k, self.origin + tick.whole(k), self.step))
                    }
                    SplitOrder::PartFirst => {
                        Some(tick.add_part(k, self.origin, self.step) + tick.whole(k))
                    }
                    SplitOrder::Absolute => absolute().map(|j| tick.seconds(j, self.step)),
                }
            }
            ClockRule::Quotient {
                divisor,
                absolute: anchored,
            } => {
                if anchored {
                    absolute().map(|k| tick_ratio(k, divisor))
                } else {
                    Some(self.origin + tick_ratio(self.count, divisor))
                }
            }
            ClockRule::Rate {
                rate,
                absolute: anchored,
            } => {
                if anchored {
                    absolute().map(|k| k as f64 / rate)
                } else {
                    Some(self.origin + i / rate)
                }
            }
        };
        predicted.map(finite_endpoint) == Some(tau)
    }

    #[cfg(test)]
    fn follows(self, expected: f64, tau: f64) -> bool {
        let mut rules = Vec::new();
        self.rules(&mut rules);
        rules
            .into_iter()
            .any(|rule| self.accepts(rule, expected, tau))
    }
}

// The last committed state is part of the ordered stream. A worker
// joining during an edit sees that snapshot, not an uncommitted draft.
#[derive(Clone, Default)]
struct StreamClock {
    committed: SyncState,
    cadence: Option<(Cadence, Vec<ClockRule>)>,
    revision: u64,
    standalone: u64,
    registrations: BTreeMap<String, Registration>,
    // Only manual streams without a matching registered drive need
    // extra state. Retire missing IDs on the next full snapshot.
    observations: BTreeMap<String, (f64, u64)>,
}

impl StreamClock {
    fn advance(&mut self) {
        self.revision = self
            .revision
            .checked_add(1)
            .expect("stream revision overflow");
    }

    fn register(&mut self, id: &str, params: &PsiBranchState, clock_moved: bool) {
        if self
            .committed
            .branches
            .get(id)
            .is_some_and(|current| !params.starts_section_after(current, clock_moved))
        {
            return;
        }
        self.observations.remove(id);
        self.advance();
        let revision = self.revision;
        self.registrations
            .entry(id.to_owned())
            .or_insert(Registration {
                opened: revision,
                section: revision,
            })
            .section = revision;
    }

    // Do not change registration lifetimes when a producer switches
    // its reported drive. Delayed estimates only read, never open, a
    // window. In particular A -> B -> A cannot revive a pending A map.
    fn window(
        &mut self,
        event: &SynchroEvent,
        registered: Option<u64>,
        producer: Option<&Origin>,
    ) -> u64 {
        let fallback = registered.unwrap_or(self.standalone);
        let (id, drive) = match event {
            SynchroEvent::PhaseSample {
                branch_id, params, ..
            }
            | SynchroEvent::KappaUpdate {
                branch_id, params, ..
            } => (branch_id, Some(params.wd)),
            SynchroEvent::HeatmapUpdate(map) => (&map.branch_id, None),
            _ => return fallback,
        };
        let observed = self.observations.get(id).copied();
        if let (Some(wd), Some(source)) = (drive, producer) {
            let previous = observed
                .map(|(v, _)| v)
                .or_else(|| self.committed.branches.get(id).map(|p| p.wd));
            if !previous.is_some_and(|v| same_drive(v, wd)) {
                self.advance();
                // A manual switch retires ticks queued under the old
                // drive, even for A -> B -> A. A sampler resuming the
                // registered drive must not retire its own queued ticks.
                if matches!(source, Origin::Direct) {
                    if let Some(reg) = self.registrations.get_mut(id) {
                        reg.section = self.revision;
                    }
                }
                self.observations.insert(id.clone(), (wd, self.revision));
                return self.revision;
            }
        }
        observed.map_or(fallback, |(_, start)| start)
    }

    fn tick(&mut self, index: u64, tau: f64, step: f64) -> bool {
        let expected = self.committed.tau;
        self.committed.tau = tick_end(tau, step);
        let mut rules = Vec::new();
        let moved = if let Some((mut grid, previous)) = self.cadence.take() {
            rules = previous;
            rules.retain(|&rule| grid.accepts(rule, expected, tau));
            if !rules.is_empty() && grid.step == step {
                grid.last = tau;
                grid.count = grid.count.saturating_add(1);
                self.cadence = Some((grid, rules));
                return false;
            }
            // A new step may either continue the old formula or resume
            // from the exact published endpoint. Do not revive repeated
            // addition inside a manual run with unchanged step.
            rules.is_empty() && (grid.step == step || tau != expected)
        } else {
            tau != expected
        };
        let grid = Cadence {
            first_index: index,
            origin: tau,
            last: tau,
            step,
            count: 1,
        };
        grid.rules(&mut rules);
        self.cadence = Some((grid, rules));
        moved
    }

    fn observe(&mut self, event: &SynchroEvent, origin: &Origin) -> Option<u64> {
        match event {
            SynchroEvent::State(state) => {
                // A snapshot ends all standalone windows, even when an
                // external producer becomes a registered branch.
                self.advance();
                self.standalone = self.revision;
                let moved = self.committed.tau != state.tau;
                if moved {
                    self.cadence = None;
                }
                self.observations
                    .retain(|id, _| state.branches.contains_key(id));
                self.registrations
                    .retain(|id, _| state.branches.contains_key(id));
                for (id, params) in &state.branches {
                    self.register(id, params, moved);
                }
                self.committed.clone_from(state);
            }
            SynchroEvent::BranchState(params) => {
                self.register(&params.branch_id, params, false);
                self.committed
                    .branches
                    .insert(params.branch_id.clone(), params.clone());
            }
            SynchroEvent::Tick { tau, step, .. } if matches!(origin, Origin::Ticker) => {
                // A ticker reads and advances the committed clock under
                // this same lock. Its known additions neither inherit nor
                // constrain the cadence of a manual producer.
                debug_assert_eq!(*tau, self.committed.tau);
                self.committed.tau = tick_end(*tau, *step);
                self.cadence = None;
            }
            SynchroEvent::Tick { index, tau, step } => {
                if self.tick(*index, *tau, *step) {
                    self.advance();
                    self.standalone = self.revision;
                    self.observations.clear();
                    for entry in self.registrations.values_mut() {
                        entry.section = self.revision;
                    }
                }
            }
            SynchroEvent::PhaseSample { branch_id, .. }
            | SynchroEvent::KappaUpdate { branch_id, .. } => {
                return self.registrations.get(branch_id).map(|r| r.section);
            }
            SynchroEvent::HeatmapUpdate(map) => {
                return self.registrations.get(&map.branch_id).map(|r| r.section);
            }
            SynchroEvent::Shutdown => {}
        }
        None
    }
}

// Neither registration metadata nor the unrounded angular inputs leak
// into the public event type.
struct Delivery {
    event: SynchroEvent,
    sample: Option<PhaseObservation>,
    revision: u64,
    birth: u64,
    tick_moved: bool,
}

enum Origin {
    Direct,
    Ticker,
    Tick(u64),
    Estimate(u64),
}

enum Subscriber {
    Public(Sender<SynchroEvent>),
    Worker(Sender<Delivery>),
}

/// Lightweight in-process pub/sub bus for the synchroniser components.
#[derive(Clone)]
pub struct SynchroBus {
    edits: Arc<Mutex<()>>,
    stream: Arc<Mutex<StreamClock>>,
    subscribers: Arc<Mutex<Vec<Arc<Subscriber>>>>,
}

impl SynchroBus {
    pub fn new() -> Self {
        Self {
            edits: Arc::new(Mutex::new(())),
            stream: Arc::new(Mutex::new(StreamClock::default())),
            subscribers: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn subscribe(&self) -> Receiver<SynchroEvent> {
        let (tx, rx) = mpsc::channel();
        lock_recover(&self.subscribers).push(Arc::new(Subscriber::Public(tx)));
        rx
    }

    /// Publish in stream order. A State or BranchState commits that
    /// snapshot or registration. A Tick advances the shared time to
    /// the saturating sum of tau and step without changing the configured
    /// step for future ticks. A Tick or State with non-finite time or
    /// non-positive or non-finite step is ignored in full: no clock
    /// change, section reset, branch edits or delivery.
    pub fn publish(&self, event: SynchroEvent) {
        self.dispatch(event, None);
    }

    fn worker(&self) -> (StreamClock, Receiver<Delivery>) {
        let (tx, rx) = mpsc::channel();
        let clock = lock_recover(&self.stream);
        lock_recover(&self.subscribers).push(Arc::new(Subscriber::Worker(tx)));
        (clock.clone(), rx)
    }

    fn dispatch(&self, event: SynchroEvent, sample: Option<PhaseObservation>) {
        self.deliver(event, sample, Origin::Direct);
    }

    fn deliver(&self, event: SynchroEvent, sample: Option<PhaseObservation>, origin: Origin) {
        self.deliver_locked(&mut lock_recover(&self.stream), event, sample, origin);
    }

    // Lock order: edits (for state transactions), stream, registry.
    // Never call user code while holding the stream or registry lock.
    fn deliver_locked(
        &self,
        clock: &mut StreamClock,
        event: SynchroEvent,
        sample: Option<PhaseObservation>,
        origin: Origin,
    ) {
        match &event {
            SynchroEvent::Tick { tau, step, .. }
            | SynchroEvent::State(SyncState { tau, step, .. })
                if !tau.is_finite() || !step.is_finite() || *step <= 0. =>
            {
                return;
            }
            _ => {}
        }
        let before = clock.standalone;
        let registered = clock.observe(&event, &origin);
        // Decide continuity once at publication, including for a sampler
        // joining an already advanced clock.
        let tick_moved = matches!(event, SynchroEvent::Tick { .. }) && before != clock.standalone;
        let stale =
            matches!(origin,Origin::Tick(at) if !matches!(registered,Some(start) if start<=at));
        let producer = (!stale && !matches!(origin, Origin::Estimate(_))).then_some(&origin);
        let birth = clock.window(&event, registered, producer);
        if matches!(origin, Origin::Estimate(source) if source!=birth) {
            return;
        }
        let revision = clock.revision;
        self.publish_with(event, |subscriber, event| match subscriber {
            Subscriber::Public(tx) => tx.send(event.clone()).is_ok(),
            // Old ticks remain visible to observers but cannot seed a
            // different registration's fit, even if its first sample arrived.
            Subscriber::Worker(tx) => {
                stale
                    || tx
                        .send(Delivery {
                            event: event.clone(),
                            sample,
                            revision,
                            birth,
                            tick_moved,
                        })
                        .is_ok()
            }
        });
    }

    fn publish_with<F>(&self, event: SynchroEvent, mut deliver: F)
    where
        F: FnMut(&Subscriber, &SynchroEvent) -> bool,
    {
        let subscribers = lock_recover(&self.subscribers).clone();
        let failed = subscribers
            .into_iter()
            .filter(|subscriber| !deliver(subscriber.as_ref(), &event))
            .collect::<Vec<_>>();
        if !failed.is_empty() {
            lock_recover(&self.subscribers)
                .retain(|subscriber| !failed.iter().any(|failed| Arc::ptr_eq(subscriber, failed)));
        }
    }

    /// Commit the changes to a private snapshot in one State event.
    /// Ticks, registrations and direct publications can arrive during an
    /// edit. Unchanged fields keep their latest values. A field changed
    /// from its starting value wins a conflict, as does a newly inserted
    /// branch. Deleting a pre-existing branch on either side removes it.
    /// If that ID was removed and registered again during the callback,
    /// neither edits nor deletions of the old branch affect its replacement.
    ///
    /// Edit callbacks are serialized. Do not start or wait for another
    /// update_state callback on this bus from inside the callback. A panic
    /// discards the draft, not independent publications. A draft with an invalid
    /// clock is discarded under the same rules as [`Self::publish`].
    pub fn update_state<F>(&self, mut f: F)
    where
        F: FnMut(&mut SyncState),
    {
        let guard = lock_recover(&self.edits);
        let (before, started) = {
            let clock = lock_recover(&self.stream);
            (clock.committed.clone(), clock.revision)
        };
        let mut draft = before.clone();
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| f(&mut draft))) {
            drop(guard);
            resume_unwind(payload);
        }
        let mut clock = lock_recover(&self.stream);
        draft.rebase(&before, started, &clock);
        self.deliver_locked(&mut clock, SynchroEvent::State(draft), None, Origin::Direct);
    }

    /// Insert or update a branch. Repeating the same drive preserves the
    /// section clock and estimator window. Changing the drive or moving
    /// the clock via `update_state` starts a new section and a fresh fit.
    pub fn insert_branch(&self, branch: PsiBranchState) {
        self.publish(SynchroEvent::BranchState(branch));
    }

    pub fn snapshot(&self) -> SyncState {
        lock_recover(&self.stream).committed.clone()
    }
}

impl Default for SynchroBus {
    fn default() -> Self {
        Self::new()
    }
}

/// Periodic ticker that drives the synchronisation bus.
pub struct Ticker {
    handle: Option<JoinHandle<()>>,
}

impl Ticker {
    pub fn spawn(bus: SynchroBus, steps: usize, interval: Option<Duration>) -> Self {
        let handle = thread::spawn(move || {
            for index in 0..steps {
                {
                    let mut clock = lock_recover(&bus.stream);
                    let event = SynchroEvent::Tick {
                        index: index as u64,
                        tau: clock.committed.tau,
                        step: clock.committed.step,
                    };
                    bus.deliver_locked(&mut clock, event, None, Origin::Ticker);
                }
                if let Some(delay) = interval {
                    thread::sleep(delay);
                }
            }
        });
        Self {
            handle: Some(handle),
        }
    }

    pub fn join(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// MetaMEMB oscillator used to generate φ samples.
#[derive(Debug, Clone)]
pub struct MetaMembConfig {
    pub delta: [f64; 3],
    pub omega: [f64; 3],
    pub theta: [f64; 3],
}

impl Default for MetaMembConfig {
    fn default() -> Self {
        Self {
            delta: [0.03, 0.05, 0.02],
            omega: [1.2, 0.9, 1.6],
            theta: [0.0, 1.0, 2.5],
        }
    }
}

#[derive(Debug, Clone)]
struct MetaMembModel {
    config: MetaMembConfig,
}

impl MetaMembModel {
    fn new(config: MetaMembConfig) -> Self {
        Self { config }
    }

    #[cfg(test)]
    fn phi_sample(&self, t: f64, params: &PsiBranchState) -> f64 {
        self.observation(t, params).turns()
    }

    fn observation(&self, t: f64, params: &PsiBranchState) -> PhaseObservation {
        let gain = params.lambda * libm::pow(params.drift_coupled, params.gamma);
        let m = &self.config;
        let modulation = phase_modulation(t, gain, &m.delta, &m.omega, &m.theta);
        PhaseObservation::sampled(t, params.omega0, params.wd, params.phase0, modulation)
    }
}

struct BranchSamplerState {
    params: PsiBranchState,
    td: f64,
    origin: f64,
    deadline: SectionDeadline,
    sample_index: u64,
}

impl BranchSamplerState {
    fn new(params: PsiBranchState, current_tau: f64) -> Self {
        let td = params.poincare_period();
        Self {
            params,
            td,
            origin: current_tau,
            deadline: SectionDeadline::default(),
            sample_index: 0,
        }
    }

    fn restart(&mut self, tau: f64) {
        self.origin = tau;
        self.deadline = SectionDeadline::default();
    }

    fn update(&mut self, params: PsiBranchState, current_tau: f64, clock_moved: bool) {
        if params.starts_section_after(&self.params, clock_moved) {
            self.td = params.poincare_period();
            self.restart(current_tau);
        }
        self.params = params;
    }

    fn reached(&self, tau: f64, step: f64) -> bool {
        self.deadline.reached(self.origin, tau, step)
    }

    fn advance(&mut self) {
        self.sample_index += 1;
        self.deadline.advance(self.td);
    }
}

/// Threaded MetaMEMB sampler that listens to ticks and emits φ samples.
pub struct MetaMembSampler {
    handle: Option<JoinHandle<()>>,
}

impl MetaMembSampler {
    pub fn spawn(bus: SynchroBus, config: MetaMembConfig) -> Self {
        let (initial, rx) = bus.worker();
        let model = MetaMembModel::new(config);
        let bus_clone = bus.clone();
        let handle = thread::spawn(move || {
            let mut sampler_state: HashMap<String, BranchSamplerState> = HashMap::new();
            let mut current_tau = initial.committed.tau;
            for (branch_id, params) in initial.committed.branches {
                sampler_state.insert(branch_id, BranchSamplerState::new(params, current_tau));
            }

            while let Ok(Delivery {
                event,
                revision,
                tick_moved,
                ..
            }) = rx.recv()
            {
                match event {
                    SynchroEvent::State(state) => {
                        let moved = current_tau != state.tau;
                        current_tau = state.tau;
                        sampler_state.retain(|id, _| state.branches.contains_key(id));
                        for (branch_id, params) in state.branches.into_iter() {
                            sampler_state
                                .entry(branch_id)
                                .and_modify(|branch| {
                                    branch.update(params.clone(), current_tau, moved)
                                })
                                .or_insert_with(|| BranchSamplerState::new(params, current_tau));
                        }
                    }
                    SynchroEvent::BranchState(params) => {
                        sampler_state
                            .entry(params.branch_id.clone())
                            .and_modify(|branch| branch.update(params.clone(), current_tau, false))
                            .or_insert_with(|| BranchSamplerState::new(params, current_tau));
                    }
                    SynchroEvent::Tick { tau, step, .. } => {
                        current_tau = tick_end(tau, step);
                        for (branch_id, branch_state) in sampler_state.iter_mut() {
                            // The first actual tick can be one ulp earlier than
                            // the end predicted when the branch registered.
                            if tick_moved || branch_state.deadline.elapsed_from_zero() == 0. {
                                branch_state.restart(tau);
                            }
                            while tau.is_finite()
                                && branch_state.td.is_finite()
                                && branch_state.reached(tau, step)
                            {
                                let sample = model.observation(tau, &branch_state.params);
                                bus_clone.deliver(
                                    SynchroEvent::PhaseSample {
                                        branch_id: branch_id.clone(),
                                        sample_index: branch_state.sample_index,
                                        t: tau,
                                        phi: sample.turns(),
                                        params: branch_state.params.clone(),
                                    },
                                    Some(sample),
                                    Origin::Tick(revision),
                                );
                                branch_state.advance();
                            }
                        }
                    }
                    SynchroEvent::Shutdown => break,
                    _ => {}
                }
            }
        });

        Self {
            handle: Some(handle),
        }
    }

    pub fn join(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Summary of a single Arnold tongue peak.
#[derive(Clone, Debug)]
pub struct ArnoldTongueSummary {
    pub ratio_p: i64,
    pub ratio_q: i64,
    pub rotation: f64,
    pub lam: f64,
    pub wd: f64,
    pub strength: f64,
    pub peak_strength: f64,
    pub error: f64,
}

impl ArnoldTongueSummary {
    fn compare_peak(&self, other: &Self) -> std::cmp::Ordering {
        finite_nonnegative_strength(other.peak_strength)
            .total_cmp(&finite_nonnegative_strength(self.peak_strength))
            .then_with(|| self.error.total_cmp(&other.error))
    }

    pub fn ratio(&self) -> f64 {
        if self.ratio_q == 0 {
            0.0
        } else {
            self.ratio_p as f64 / self.ratio_q as f64
        }
    }
}

/// Analytics derived from an Arnold tongue heatmap.
#[derive(Clone, Debug)]
pub struct HeatmapAnalytics {
    pub total_energy: f64,
    pub leading_sum: f64,
    pub central_sum: f64,
    pub trailing_sum: f64,
    pub leading_norm: f32,
    pub central_norm: f32,
    pub trailing_norm: f32,
    pub dominant_lam: f64,
    pub dominant_wd: f64,
    pub peak_value: f64,
    pub peak_ratio: f32,
    pub radius: f32,
    pub log_radius: f32,
    pub bias: f32,
    pub drift: f32,
    pub quality: f32,
    pub stderr: f32,
    pub entropy: f32,
}

/// Resulting heatmap for a particular branch.
#[derive(Clone, Debug)]
pub struct HeatmapResult {
    pub branch_id: String,
    pub gamma: f64,
    pub kappa_hat: f64,
    pub lam_grid: Vec<f64>,
    pub wd_grid: Vec<f64>,
    pub matrix: Vec<Vec<f64>>,
    pub tongues: Vec<ArnoldTongueSummary>,
}

impl HeatmapResult {
    /// Strongest peak, preferring lower error and then the first peak
    /// visited by the grid scan, as in the monolithic circle map.
    pub fn dominant_tongue(&self) -> Option<&ArnoldTongueSummary> {
        self.tongues.iter().min_by(|a, b| a.compare_peak(b))
    }

    /// Computes aggregate analytics derived from the Arnold tongue matrix.
    pub fn analyse(&self) -> Option<HeatmapAnalytics> {
        if self.matrix.is_empty() || self.matrix[0].is_empty() {
            return None;
        }

        let lam_bins = self.matrix.len();
        let mut lam_profile = vec![0.0f64; lam_bins];
        let mut total_energy = 0.0f64;
        let mut max_value = f64::MIN;
        let mut max_pos = (0usize, 0usize);

        for (row_idx, row) in self.matrix.iter().enumerate() {
            let mut row_sum = 0.0f64;
            for (col_idx, value) in row.iter().enumerate() {
                let clamped = if value.is_finite() {
                    value.max(0.0)
                } else {
                    0.0
                };
                row_sum += clamped;
                total_energy += clamped;
                if clamped > max_value {
                    max_value = clamped;
                    max_pos = (row_idx, col_idx);
                }
            }
            lam_profile[row_idx] = row_sum;
        }

        if !total_energy.is_finite() || total_energy <= f64::EPSILON {
            return None;
        }

        let mut leading_sum = 0.0f64;
        let mut central_sum = 0.0f64;
        let mut trailing_sum = 0.0f64;
        if lam_bins < 3 {
            central_sum = total_energy;
        } else {
            let leading_end = lam_bins / 3;
            let trailing_start = lam_bins.saturating_sub(lam_bins / 3);
            for (idx, sum) in lam_profile.iter().copied().enumerate() {
                if idx < leading_end {
                    leading_sum += sum;
                } else if idx >= trailing_start {
                    trailing_sum += sum;
                } else {
                    central_sum += sum;
                }
            }
        }

        let normalise = |value: f64| -> f32 {
            if total_energy <= f64::EPSILON {
                0.0
            } else {
                (value / total_energy).clamp(0.0, 1.0) as f32
            }
        };

        let leading_norm = normalise(leading_sum);
        let central_norm = normalise(central_sum);
        let trailing_norm = normalise(trailing_sum);

        let (dominant_lam, dominant_wd, peak_value) = if let Some(tongue) = self.dominant_tongue() {
            (tongue.lam, tongue.wd, tongue.peak_strength)
        } else {
            let lam = self
                .lam_grid
                .get(max_pos.0)
                .copied()
                .or_else(|| self.lam_grid.first().copied())
                .unwrap_or(0.0);
            let wd = self
                .wd_grid
                .get(max_pos.1)
                .copied()
                .or_else(|| self.wd_grid.first().copied())
                .unwrap_or(0.0);
            (lam, wd, max_value)
        };

        let radius = (dominant_lam + 1.0).max(1e-3) as f32;
        let log_radius = radius.ln();

        let bias = if (leading_sum + trailing_sum).abs() <= f64::EPSILON {
            0.0
        } else {
            ((leading_sum - trailing_sum) / (leading_sum + trailing_sum)).clamp(-1.0, 1.0) as f32
        };

        let drift = self.kappa_hat.tanh() as f32;
        let peak_ratio = (peak_value / total_energy).clamp(0.0, 1.0) as f32;
        let quality = peak_ratio;
        let stderr = (1.0 - quality).clamp(0.0, 1.0);

        let mut entropy = 0.0f32;
        let distribution = [leading_norm, central_norm, trailing_norm];
        let normaliser = (distribution.len() as f32).ln().max(f32::EPSILON);
        for &p in distribution.iter() {
            if p > f32::EPSILON {
                entropy -= p * p.ln();
            }
        }
        entropy = (entropy / normaliser).clamp(0.0, 1.0);

        emit_tensor_op(
            "psi_heatmap_distribution",
            &[lam_bins, self.matrix[0].len()],
            &[1, distribution.len()],
        );
        emit_tensor_op_meta("psi_heatmap_distribution", || {
            serde_json::json!({
                "backend": "summary_cpu",
                "requested_backend": "host",
                "kind": "psi_synchro_heatmap_distribution",
                "branch_id": self.branch_id.as_str(),
                "lam_bins": lam_bins,
                "wd_bins": self.matrix[0].len(),
                "total_energy": total_energy,
                "leading_sum": leading_sum,
                "central_sum": central_sum,
                "trailing_sum": trailing_sum,
                "leading_norm": leading_norm,
                "central_norm": central_norm,
                "trailing_norm": trailing_norm,
                "dominant_lam": dominant_lam,
                "dominant_wd": dominant_wd,
                "peak_value": peak_value,
                "peak_ratio": peak_ratio,
                "bias": bias,
                "drift": drift,
                "quality": quality,
                "stderr": stderr,
                "entropy": entropy,
                "distribution_sum": distribution.iter().copied().sum::<f32>(),
            })
        });

        Some(HeatmapAnalytics {
            total_energy,
            leading_sum,
            central_sum,
            trailing_sum,
            leading_norm,
            central_norm,
            trailing_norm,
            dominant_lam,
            dominant_wd,
            peak_value,
            peak_ratio,
            radius,
            log_radius,
            bias,
            drift,
            quality,
            stderr,
            entropy,
        })
    }

    /// Converts the heatmap into a synthetic ZPulse snapshot for downstream Z-space consumers.
    pub fn to_zpulse(&self, ts: u64) -> ZPulse {
        let mut pulse = ZPulse {
            source: ZSource::Other("psi"),
            ts,
            ..ZPulse::default()
        };

        let Some(analytics) = self.analyse() else {
            return pulse;
        };

        pulse.band_energy = (
            analytics.leading_norm,
            analytics.central_norm,
            analytics.trailing_norm,
        );
        pulse.density_fluctuation = ZPulse::density_fluctuation_for(pulse.band_energy);
        pulse.support = ZSupport::new(
            analytics.leading_norm,
            analytics.central_norm,
            analytics.trailing_norm,
        );
        let scale =
            ZScale::from_components(analytics.radius, analytics.log_radius).unwrap_or(ZScale::ONE);
        pulse.scale = Some(scale);
        pulse.tempo = analytics.dominant_wd as f32;
        pulse.z_bias = analytics.bias;
        pulse.drift = analytics.drift;
        pulse.quality = analytics.quality;
        pulse.stderr = analytics.stderr;
        pulse.latency_ms = 0.0;
        pulse
    }

    /// Builds an atlas fragment carrying the synchroniser metrics.
    pub fn to_atlas_fragment(&self, timestamp: Option<f32>) -> Option<AtlasFragment> {
        let analytics = self.analyse()?;
        let mut fragment = AtlasFragment {
            timestamp,
            ..AtlasFragment::default()
        };
        fragment.push_metric_with_district("psi.synchro.gamma", self.gamma as f32, "psi");
        fragment.push_metric_with_district("psi.synchro.kappa_hat", self.kappa_hat as f32, "psi");
        fragment.push_metric_with_district(
            "psi.synchro.energy.leading",
            analytics.leading_norm,
            "psi",
        );
        fragment.push_metric_with_district(
            "psi.synchro.energy.central",
            analytics.central_norm,
            "psi",
        );
        fragment.push_metric_with_district(
            "psi.synchro.energy.trailing",
            analytics.trailing_norm,
            "psi",
        );
        fragment.push_metric_with_district("psi.synchro.bias", analytics.bias, "psi");
        fragment.push_metric_with_district("psi.synchro.drift", analytics.drift, "psi");
        fragment.push_metric_with_district("psi.synchro.quality", analytics.quality, "psi");
        fragment.push_metric_with_district("psi.synchro.entropy", analytics.entropy, "psi");
        fragment.push_metric_with_district("psi.synchro.radius", analytics.radius, "psi");
        fragment.push_metric_with_district("psi.synchro.log_radius", analytics.log_radius, "psi");
        fragment.push_note(format!("psi.synchro.branch:{}", self.branch_id));
        if let Some(tongue) = self.dominant_tongue() {
            fragment.push_metric_with_district(
                "psi.synchro.tongue.peak",
                tongue.peak_strength as f32,
                "psi",
            );
            fragment.push_metric_with_district(
                "psi.synchro.tongue.error",
                tongue.error as f32,
                "psi",
            );
            fragment.push_metric_with_district(
                "psi.synchro.tongue.rotation",
                tongue.rotation as f32,
                "psi",
            );
            fragment.push_note(format!(
                "psi.synchro.tongue:{}:{}/{}",
                self.branch_id, tongue.ratio_p, tongue.ratio_q
            ));
        }
        Some(fragment)
    }

    #[cfg(feature = "psi")]
    pub fn to_psi_reading(&self, step: u64) -> Option<PsiReading> {
        let analytics = self.analyse()?;
        let mut breakdown = HashMap::new();
        breakdown.insert(PsiComponent::BAND_ENERGY, analytics.central_norm);
        breakdown.insert(
            PsiComponent::LOSS,
            (1.0 - analytics.quality).clamp(0.0, 1.0),
        );
        breakdown.insert(PsiComponent::GRAD_NORM, analytics.drift.abs().min(1.0));
        breakdown.insert(PsiComponent::UPDATE_RATIO, analytics.peak_ratio);
        breakdown.insert(PsiComponent::ACT_DRIFT, analytics.bias.abs().min(1.0));
        breakdown.insert(PsiComponent::ATTN_ENTROPY, analytics.entropy);
        let total = breakdown.values().copied().sum::<f32>().max(f32::EPSILON);
        Some(PsiReading {
            total,
            breakdown,
            step,
        })
    }

    #[cfg(feature = "golden")]
    pub fn to_golden_pulse(&self) -> Option<GoldenBlackcatPulse> {
        let analytics = self.analyse()?;
        let coverage =
            self.matrix.len() * self.matrix.first().map(|row| row.len()).unwrap_or_default();
        let heuristics_contributions = self.tongues.len();
        let dominant_plan = self
            .dominant_tongue()
            .map(|tongue| format!("{}:{}/{}", self.branch_id, tongue.ratio_p, tongue.ratio_q));

        Some(GoldenBlackcatPulse {
            exploration_drive: analytics.leading_norm,
            optimization_gain: analytics.central_norm,
            synergy_score: analytics.trailing_norm,
            reinforcement_weight: analytics.quality,
            mean_support: analytics.central_norm,
            mean_reward: analytics.peak_ratio as f64,
            mean_psi: analytics.drift,
            mean_confidence: (1.0 - analytics.stderr).clamp(0.0, 1.0),
            coverage,
            heuristics_contributions,
            append_weight: analytics.radius,
            retract_count: 0,
            annotate_count: heuristics_contributions,
            dominant_plan,
        })
    }
}

/// PSI branch pulse derived from the Arnold tongue heatmap.
#[derive(Clone, Debug)]
pub struct PsiSynchroPulse {
    pub branch_id: String,
    pub pulse: ZPulse,
}

/// Atlas fragment paired with the originating PSI branch.
#[derive(Clone, Debug)]
pub struct BranchAtlasFragment {
    pub branch_id: String,
    pub fragment: AtlasFragment,
}

/// PSI telemetry snapshot tagged with the source branch.
#[cfg(feature = "psi")]
#[derive(Clone, Debug)]
pub struct BranchPsiReading {
    pub branch_id: String,
    pub reading: PsiReading,
}

/// Combined outputs from a multi-branch synchronisation run.
#[derive(Clone, Debug)]
pub struct PsiSynchroResult {
    pub heatmaps: Vec<HeatmapResult>,
    pub pulses: Vec<PsiSynchroPulse>,
    pub atlas_fragments: Vec<BranchAtlasFragment>,
    /// Readings with representable step numbers. An overflow at the
    /// requested base omits the suffix, never the corresponding heatmaps.
    #[cfg(feature = "psi")]
    pub psi_readings: Vec<BranchPsiReading>,
    #[cfg(feature = "golden")]
    pub golden_baseline_interval: Duration,
    #[cfg(feature = "golden")]
    pub golden_baseline_window: usize,
    #[cfg(feature = "golden")]
    pub golden_telemetry: Vec<PsiGoldenTelemetry>,
}

/// Converts heatmap outputs into ZPulse snapshots tagged with their originating branch.
pub fn heatmaps_to_zpulses(heatmaps: &[HeatmapResult]) -> Vec<PsiSynchroPulse> {
    heatmaps
        .iter()
        .enumerate()
        .map(|(idx, heatmap)| PsiSynchroPulse {
            branch_id: heatmap.branch_id.clone(),
            pulse: heatmap.to_zpulse(idx as u64),
        })
        .collect()
}

#[cfg(feature = "golden")]
#[derive(Clone, Debug)]
pub struct PsiGoldenTelemetry {
    pub branch_id: String,
    pub pulse: GoldenBlackcatPulse,
    pub directive: GoldenCooperativeDirective,
}

#[cfg(feature = "golden")]
pub fn heatmaps_to_golden_telemetry(
    heatmaps: &[HeatmapResult],
    baseline_interval: Duration,
    baseline_window: usize,
) -> Vec<PsiGoldenTelemetry> {
    heatmaps
        .iter()
        .filter_map(|heatmap| {
            let pulse = heatmap.to_golden_pulse()?;
            let directive = pulse.directive(baseline_interval, baseline_window);
            Some(PsiGoldenTelemetry {
                branch_id: heatmap.branch_id.clone(),
                pulse,
                directive,
            })
        })
        .collect()
}

/// Parameters controlling the Arnold tongue heatmap computation.
#[derive(Clone, Debug)]
pub struct CircleLockMapConfig {
    pub lam_min: f64,
    pub lam_max: f64,
    pub lam_bins: usize,
    pub wd_min: f64,
    pub wd_max: f64,
    pub wd_bins: usize,
    pub burn_in: usize,
    pub samples: usize,
    pub qmax: usize,
}

impl Default for CircleLockMapConfig {
    fn default() -> Self {
        Self {
            lam_min: 0.0,
            lam_max: 2.0,
            lam_bins: 60,
            wd_min: 0.3,
            wd_max: 1.2,
            wd_bins: 80,
            burn_in: 200,
            samples: 300,
            qmax: 8,
        }
    }
}

impl CircleLockMapConfig {
    /// Evaluate a single cell without the oscillator or online estimator.
    /// Supply omega = omega0 / wd - 1 and kappa = kappa_hat * lambda.
    pub fn measure(&self, omega: f64, kappa: f64) -> Option<CircleRotation> {
        measure_rotation(omega, kappa, self.burn_in, self.samples, self.qmax)
    }

    /// Check representable grid layouts before reserving either axis,
    /// the row headers or a flattened copy. This is not a memory budget.
    pub fn checked_cell_count(&self) -> Option<usize> {
        checked_grid_size(self.lam_bins, self.wd_bins)
    }

    fn heatmap(
        &self,
        branch_id: String,
        params: &PsiBranchState,
        kappa_hat: f64,
    ) -> Option<HeatmapResult> {
        self.checked_cell_count()?;
        let lam_grid = grid_axis(self.lam_min, self.lam_max, self.lam_bins)?;
        let wd_grid = grid_axis(self.wd_min, self.wd_max, self.wd_bins)?;
        let mut matrix = Vec::new();
        matrix.try_reserve_exact(lam_grid.len()).ok()?;
        for _ in 0..lam_grid.len() {
            let mut row = Vec::new();
            row.try_reserve_exact(wd_grid.len()).ok()?;
            row.resize(wd_grid.len(), 0.);
            matrix.push(row);
        }
        #[derive(Clone, Copy)]
        struct TongueAccumulator {
            total_strength: f64,
            peak_strength: f64,
            peak_cell: (usize, usize),
            error: f64,
            lam: f64,
            wd: f64,
            rotation: f64,
        }
        let mut tongues: BTreeMap<(i64, i64), TongueAccumulator> = BTreeMap::new();
        for (il, lam) in lam_grid.iter().copied().enumerate() {
            let kappa = kappa_hat * lam;
            for (iw, wd) in wd_grid.iter().copied().enumerate() {
                let Some(omega) = drive_detuning(params.omega0, wd) else {
                    continue;
                };
                let Some(cell) = self.measure(omega, kappa) else {
                    continue;
                };
                let (p, q) = (i64::from(cell.ratio_p), i64::from(cell.ratio_q));
                let (rho, err, strength) = (cell.rotation, cell.error, cell.strength);
                matrix[il][iw] = strength;
                let entry = tongues.entry((p, q)).or_insert(TongueAccumulator {
                    total_strength: 0.0,
                    peak_strength: f64::MIN,
                    peak_cell: (il, iw),
                    error: err,
                    lam,
                    wd,
                    rotation: rho,
                });
                entry.total_strength += strength;
                let is_better_peak = strength > entry.peak_strength
                    || (strength == entry.peak_strength && err < entry.error);
                if is_better_peak {
                    entry.peak_strength = strength;
                    entry.peak_cell = (il, iw);
                    entry.error = err;
                    entry.lam = lam;
                    entry.wd = wd;
                    entry.rotation = rho;
                }
            }
        }
        // Grouping by rational ratio loses traversal order. Retain the
        // location of each actual peak, not the group's first occurrence.
        let mut peaks: Vec<_> = tongues
            .into_iter()
            .map(|((p, q), acc)| {
                (
                    acc.peak_cell,
                    ArnoldTongueSummary {
                        ratio_p: p,
                        ratio_q: q,
                        rotation: acc.rotation,
                        lam: acc.lam,
                        wd: acc.wd,
                        strength: acc.total_strength,
                        peak_strength: acc.peak_strength,
                        error: acc.error,
                    },
                )
            })
            .collect();
        peaks.sort_unstable_by(|(i, a), (j, b)| a.compare_peak(b).then(i.cmp(j)));
        let tongues = peaks.into_iter().map(|(_, t)| t).collect();
        Some(HeatmapResult {
            branch_id,
            gamma: params.gamma,
            kappa_hat,
            lam_grid,
            wd_grid,
            matrix,
            tongues,
        })
    }
}

#[derive(Default)]
struct ObservationWindow {
    birth: u64,
    drive: f64,
    samples: VecDeque<PhaseObservation>,
}

/// Least-squares κ̂(γ) estimator for each branch.
pub struct KappaIdentifier {
    handle: Option<JoinHandle<()>>,
}

impl KappaIdentifier {
    pub fn spawn(bus: SynchroBus, min_points: usize, max_points: usize) -> Self {
        let (_, rx) = bus.worker();
        let bus_clone = bus.clone();
        let handle = thread::spawn(move || {
            let mut buffers: HashMap<String, ObservationWindow> = HashMap::new();
            let capacity = max_points.max(min_points).max(2);

            while let Ok(Delivery {
                event,
                sample,
                birth,
                ..
            }) = rx.recv()
            {
                match event {
                    SynchroEvent::State(state) => {
                        buffers.retain(|id, _| state.branches.contains_key(id));
                    }
                    SynchroEvent::PhaseSample {
                        branch_id,
                        phi,
                        params,
                        ..
                    } => {
                        // max_points limits retention, not the initial allocation
                        // for every branch (which may only see a few samples).
                        let window = buffers.entry(branch_id.clone()).or_default();
                        // A producer can also publish phases directly,
                        // without registering its new drive on the bus.
                        if window.birth != birth || !same_drive(window.drive, params.wd) {
                            window.birth = birth;
                            window.drive = params.wd;
                            window.samples.clear();
                        }
                        let buf = &mut window.samples;
                        if buf.len() == capacity {
                            buf.pop_front();
                        }
                        buf.push_back(sample.unwrap_or_else(|| PhaseObservation::from_turns(phi)));
                        if buf.len() >= min_points {
                            if let Some(fit) =
                                fit_observations(buf.make_contiguous(), params.lambda)
                            {
                                bus_clone.deliver(
                                    SynchroEvent::KappaUpdate {
                                        branch_id,
                                        omega_hat: fit.omega_hat,
                                        k_hat: fit.k_hat,
                                        kappa_hat: fit.kappa_hat,
                                        rmse: fit.rmse,
                                        params,
                                    },
                                    None,
                                    Origin::Estimate(birth),
                                );
                            }
                        }
                    }
                    SynchroEvent::Shutdown => break,
                    _ => {}
                }
            }
        });

        Self {
            handle: Some(handle),
        }
    }

    pub fn join(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Arnold tongue estimator that emits heatmap matrices for each branch.
pub struct CircleLockMap {
    handle: Option<JoinHandle<()>>,
}

impl CircleLockMap {
    /// Unrepresentable grids produce an inactive worker.
    pub fn spawn(bus: SynchroBus, config: CircleLockMapConfig) -> Self {
        if config.checked_cell_count().is_none() {
            return Self { handle: None };
        }
        let (_, rx) = bus.worker();
        let bus_clone = bus.clone();
        let handle = thread::spawn(move || {
            while let Ok(Delivery { event, birth, .. }) = rx.recv() {
                match event {
                    SynchroEvent::KappaUpdate {
                        branch_id,
                        params,
                        kappa_hat,
                        ..
                    } => {
                        if let Some(result) = config.heatmap(branch_id, &params, kappa_hat) {
                            bus_clone.deliver(
                                SynchroEvent::HeatmapUpdate(result),
                                None,
                                Origin::Estimate(birth),
                            );
                        }
                    }
                    SynchroEvent::Shutdown => break,
                    _ => {}
                }
            }
        });

        Self {
            handle: Some(handle),
        }
    }

    pub fn join(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Controls how the synchroniser reports atlas/PSI telemetry.
#[derive(Clone, Debug)]
pub struct PsiTelemetryConfig {
    pub emit_atlas: bool,
    pub atlas_timestamp: Option<f32>,
    #[cfg(feature = "psi")]
    pub emit_psi: bool,
    /// Step of the first heatmap. Later readings whose offset would
    /// exceed `u64::MAX` are omitted rather than wrapped or duplicated.
    #[cfg(feature = "psi")]
    pub psi_step_base: u64,
    #[cfg(feature = "golden")]
    pub emit_golden: bool,
    #[cfg(feature = "golden")]
    pub golden_baseline_interval: Duration,
    #[cfg(feature = "golden")]
    pub golden_baseline_window: usize,
}

impl Default for PsiTelemetryConfig {
    fn default() -> Self {
        Self {
            emit_atlas: true,
            atlas_timestamp: None,
            #[cfg(feature = "psi")]
            emit_psi: true,
            #[cfg(feature = "psi")]
            psi_step_base: 0,
            #[cfg(feature = "golden")]
            emit_golden: true,
            #[cfg(feature = "golden")]
            golden_baseline_interval: Duration::from_secs(30),
            #[cfg(feature = "golden")]
            golden_baseline_window: 32,
        }
    }
}

/// Orchestration parameters for the multi-branch synchroniser.
#[derive(Clone, Debug)]
pub struct PsiSynchroConfig {
    pub step: f64,
    /// Number of section samples per branch, including the sample at t=0.
    pub samples: usize,
    pub ticker_interval: Option<Duration>,
    pub min_ident_points: usize,
    pub max_ident_points: usize,
    pub metamemb: MetaMembConfig,
    pub circle_map: CircleLockMapConfig,
    pub telemetry: Option<PsiTelemetryConfig>,
}

impl Default for PsiSynchroConfig {
    fn default() -> Self {
        Self {
            step: 0.01,
            samples: 1_000,
            ticker_interval: None,
            min_ident_points: 600,
            max_ident_points: 2_400,
            metamemb: MetaMembConfig::default(),
            circle_map: CircleLockMapConfig::default(),
            telemetry: None,
        }
    }
}

/// Run a finite pass on each driven branch. Only the complete terminal
/// fit is returned, in branch ID order. Duplicate IDs use the last state.
pub fn run_multibranch_demo(
    config: PsiSynchroConfig,
    branches: Vec<PsiBranchState>,
) -> Vec<HeatmapResult> {
    let result = run_zspace_learning_pass(config, branches);
    result.heatmaps
}

#[cfg(test)]
const CROSSING_TOLERANCE: f64 = 1e-12;

/// Move to the first additive tick reaching a section, not step * index:
/// rounding the product changes some sample times by a full tick.
fn tick_at_or_after(
    mut tau: f64,
    deadline: f64,
    step: f64,
    delay: Option<Duration>,
) -> Option<f64> {
    let Some(duration) = delay.filter(|d| !d.is_zero()) else {
        return first_section_tick(0., tau, deadline, step);
    };
    // A real-time ticker must still wait once per advance.
    while !section_reached(tau, deadline, step) {
        let next = tau + step;
        if !next.is_finite() || next <= tau {
            return None;
        }
        tau = next;
        thread::sleep(duration);
    }
    Some(tau)
}

impl PsiSynchroConfig {
    /// Actual terminal storage, not the user-supplied upper bound. This
    /// checks addressability; allocation can still fail on a smaller host.
    pub fn checked_observation_count(&self) -> Option<usize> {
        let capacity = self.max_ident_points.max(self.min_ident_points).max(2);
        let count = self.samples.min(capacity);
        std::alloc::Layout::array::<PhaseObservation>(count).ok()?;
        Some(count)
    }

    /// Half-open range of logical sample indices in every successful fit.
    /// No earlier prefix is substituted when the terminal window is singular.
    pub fn identification_range(&self) -> Option<std::ops::Range<usize>> {
        let count = self.checked_observation_count()?;
        if count < self.min_ident_points.max(3) || !self.step.is_finite() || self.step <= 0.0 {
            return None;
        }
        Some(self.samples - count..self.samples)
    }
}

/// A batch owns its clock. There are no external events in this path, so
/// consume the requested samples before fitting and build only the final
/// map. Live Ticker/Sampler/Identifier/Map users can still stream updates.
fn execute_multibranch(
    config: &PsiSynchroConfig,
    branches: &[PsiBranchState],
) -> Vec<HeatmapResult> {
    let Some(window) = config.identification_range() else {
        return Vec::new();
    };
    if config.circle_map.checked_cell_count().is_none() {
        return Vec::new();
    }
    let model = MetaMembModel::new(config.metamemb.clone());
    let mut batch = BTreeMap::new();
    for branch in branches {
        if branch.poincare_period().is_finite() {
            batch.insert(
                branch.branch_id.clone(),
                (BranchSamplerState::new(branch.clone(), 0.0), Vec::new()),
            );
        } else {
            batch.remove(&branch.branch_id);
        }
    }

    // Each branch owns one deadline. Their nonnegative f64 bit patterns
    // preserve time order. The stable index breaks ties in branch ID order.
    let mut batch: Vec<_> = batch.into_iter().collect();
    // Reserve only for surviving branch IDs and only for retained data.
    for (_, (_, phases)) in &mut batch {
        if phases.try_reserve_exact(window.len()).is_err() {
            return Vec::new();
        }
    }
    let mut agenda: BinaryHeap<_> = (0..batch.len()).map(|i| Reverse((0_u64, i))).collect();
    let mut tau = 0.0;
    while let Some(Reverse((bits, index))) = agenda.pop() {
        let deadline = f64::from_bits(bits);
        if !deadline.is_finite() {
            break;
        }
        let Some(next) = tick_at_or_after(tau, deadline, config.step, config.ticker_interval)
        else {
            // No later section is representable. Keep only completed fits.
            break;
        };
        tau = next;
        let (_, (state, phases)) = &mut batch[index];
        // Several sections may be crossed in the same coarse tick.
        while state.sample_index < window.end as u64 && state.reached(tau, config.step) {
            if state.sample_index >= window.start as u64 {
                phases.push(model.observation(tau, &state.params));
            }
            state.advance();
        }
        if state.sample_index < window.end as u64 {
            agenda.push(Reverse((
                state.deadline.elapsed_from_zero().to_bits(),
                index,
            )));
        }
    }

    batch
        .into_iter()
        .filter_map(|(id, (state, phases))| {
            if phases.len() != window.len() {
                return None;
            }
            let fit = fit_observations(&phases, state.params.lambda)?;
            config.circle_map.heatmap(id, &state.params, fit.kappa_hat)
        })
        .collect()
}

/// Executes a PSI synchronisation pass and returns telemetry suitable for Z-space learning.
pub fn run_zspace_learning_pass(
    config: PsiSynchroConfig,
    branches: Vec<PsiBranchState>,
) -> PsiSynchroResult {
    let telemetry_cfg = config.telemetry.clone();
    let heatmaps = execute_multibranch(&config, &branches);
    let pulses = heatmaps_to_zpulses(&heatmaps);

    let atlas_fragments: Vec<BranchAtlasFragment> = heatmaps
        .iter()
        .filter_map(|heatmap| {
            heatmap
                .to_atlas_fragment(telemetry_cfg.as_ref().and_then(|cfg| cfg.atlas_timestamp))
                .map(|fragment| BranchAtlasFragment {
                    branch_id: heatmap.branch_id.clone(),
                    fragment,
                })
        })
        .collect();

    #[cfg(feature = "psi")]
    let psi_readings: Vec<BranchPsiReading> = {
        let base = telemetry_cfg
            .as_ref()
            .map(|cfg| cfg.psi_step_base)
            .unwrap_or(0);
        heatmaps
            .iter()
            .enumerate()
            .filter_map(|(idx, heatmap)| {
                heatmap
                    .to_psi_reading(base.checked_add(idx as u64)?)
                    .map(|reading| BranchPsiReading {
                        branch_id: heatmap.branch_id.clone(),
                        reading,
                    })
            })
            .collect()
    };

    #[cfg(feature = "golden")]
    let (golden_baseline_interval, golden_baseline_window, golden_telemetry) = {
        let baseline_interval = telemetry_cfg
            .as_ref()
            .map(|cfg| cfg.golden_baseline_interval)
            .unwrap_or_else(|| Duration::from_secs(30));
        let baseline_window = telemetry_cfg
            .as_ref()
            .map(|cfg| cfg.golden_baseline_window)
            .unwrap_or(32);
        let telemetry = heatmaps_to_golden_telemetry(&heatmaps, baseline_interval, baseline_window);
        (baseline_interval, baseline_window, telemetry)
    };

    if let Some(cfg) = telemetry_cfg {
        if cfg.emit_atlas {
            for fragment in &atlas_fragments {
                let atlas_fragment: AtlasFragment = fragment.fragment.clone();
                merge_atlas_fragment(atlas_fragment);
            }
        }
        #[cfg(feature = "psi")]
        if cfg.emit_psi {
            for reading in &psi_readings {
                set_last_psi(&reading.reading);
            }
        }
    }

    PsiSynchroResult {
        heatmaps,
        pulses,
        atlas_fragments,
        #[cfg(feature = "psi")]
        psi_readings,
        #[cfg(feature = "golden")]
        golden_baseline_interval,
        #[cfg(feature = "golden")]
        golden_baseline_window,
        #[cfg(feature = "golden")]
        golden_telemetry,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn three_sections(step: f64) -> PsiSynchroConfig {
        PsiSynchroConfig {
            step,
            samples: 3,
            min_ident_points: 3,
            max_ident_points: 3,
            circle_map: CircleLockMapConfig {
                lam_bins: 1,
                wd_bins: 1,
                ..CircleLockMapConfig::default()
            },
            ..PsiSynchroConfig::default()
        }
    }

    fn half_turn_branch() -> PsiBranchState {
        let mut branch = PsiBranchState::new("antipodes");
        branch.wd = 2.0 * PI;
        branch.omega0 = PI;
        branch.phase0 = -(PI / 2.0 + 2.0_f64.powi(-52));
        branch.drift_coupled = 0.0;
        branch
    }

    fn ticker_then_manual(keep_prior: bool, reset_index: bool, jump: bool) -> Vec<f64> {
        let bus = SynchroBus::new();
        bus.update_state(|s| s.step = 0.1);
        let mut ticker = Ticker::spawn(bus.clone(), 7, None);
        ticker.join();
        assert_eq!(bus.snapshot().tau, 0.7);
        let params = half_turn_branch();
        bus.insert_branch(params.clone());
        let rx = bus.subscribe();
        let mut worker = KappaIdentifier::spawn(bus.clone(), 3, 3);
        let sample = |sample_index: u64, t| {
            bus.publish(SynchroEvent::PhaseSample {
                branch_id: params.branch_id.clone(),
                sample_index,
                t,
                phi: sample_index as f64 / 4.,
                params: params.clone(),
            })
        };
        if keep_prior {
            sample(0, 0.6);
        }
        let count = if keep_prior { 2 } else { 3 };
        for j in 0..count {
            let index = if reset_index { j } else { 7 + j };
            let mut tau = (7 + j) as f64 / 10.;
            if jump && j == 0 {
                tau = tau.next_up();
            }
            bus.publish(SynchroEvent::Tick {
                index,
                tau,
                step: 0.1,
            });
            sample(u64::from(keep_prior) + j, tau);
        }
        bus.publish(SynchroEvent::Shutdown);
        worker.join();
        rx.try_iter()
            .filter_map(|e| match e {
                SynchroEvent::KappaUpdate { omega_hat, .. } => Some(omega_hat),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn integer_time_ratios_round_midpoints_and_preserve_endpoint_rates() {
        let one = 1u64 << 53;
        assert_eq!(tick_ratio(0, u64::MAX), 0.);
        assert_eq!(tick_ratio(one + 1, one), 1.);
        assert_eq!(tick_ratio(one + 3, one), f64::from_bits(1f64.to_bits() + 2));
        assert_eq!(tick_ratio(u64::MAX, 1), 2f64.powi(64));
        assert_eq!(tick_ratio(1, u64::MAX), 2f64.powi(-64));
        assert_eq!(tick_ratio(u64::MAX, u64::MAX), 1.);
        let first = 2f64.powi(-64);
        assert!(once_rounded_rates(first.next_down()).next().is_none());
        assert_eq!(once_rounded_rates(first).last(), Some(u64::MAX));
        assert_eq!(once_rounded_rates(1.).collect::<Vec<_>>(), [1]);
        assert!(once_rounded_rates(1f64.next_up()).next().is_none());
        let rate = 1u64 << 55;
        assert_eq!(
            once_rounded_rates(2f64.powi(-55)).collect::<Vec<_>>(),
            (rate - 3..=rate + 2).collect::<Vec<_>>()
        );
    }

    #[test]
    fn replay_psi_integer_split_once_product_crosses_second_boundary() {
        let r = 1u64 << 55;
        let d = r - 3;
        let step = 2f64.powi(-55);
        assert_ne!(1. / d as f64, step);
        check_tick_fit(r - 6, r - 5, step, |k| {
            (k / d) as f64 + (k % d) as f64 * step
        });
    }

    #[test]
    fn replay_psi_integer_split_once_fused_crosses_second_boundary() {
        let r = 1u64 << 55;
        let d = r - 3;
        let step = 2f64.powi(-55);
        assert_ne!(1. / d as f64, step);
        check_tick_fit(r - 6, r - 5, step, |k| {
            ((k % d) as f64).mul_add(step, (k / d) as f64)
        });
    }

    #[test]
    fn replay_psi_split_rounding_distinguishes_a_fused_second() {
        let d = (1_u64 << 53) + 3;
        let step = tick_ratio(1, d);
        assert_ne!(1. / d as f64, step);
        let k = d + d / 4 + 2;
        let seconds = |i: u64| (i / d) as f64 + (i % d) as f64 * step;
        let fused = |i: u64| ((i % d) as f64).mul_add(step, (i / d) as f64);
        assert_eq!(seconds(k), 1.25);
        assert_eq!(fused(k), 1.25f64.next_up());
        for convert in [&seconds as &dyn Fn(u64) -> f64, &fused] {
            let mut clock = StreamClock::default();
            let start = k - 64;
            for i in start..=k + 64 {
                assert_eq!(clock.tick(i, convert(i), step), i == start, "tick {i}");
            }
        }
    }

    #[test]
    fn replay_psi_integer_rate_tick_rounds_a_nonrepresentable_divisor_once() {
        let r = 1u64 << 55;
        let rate = r - 3;
        let step = 2f64.powi(-55);
        assert_ne!(1. / rate as f64, step);
        // 1/(2^55-3) rounds to 2^-55. At tick 2^55+1+8j the
        // offset from one is (4+8j)/(2^55-3), just above a midpoint.
        let mut clock = StreamClock::default();
        for j in 0..32_u64 {
            let time = f64::from_bits(1f64.to_bits() + 1 + j / 8);
            assert_eq!(clock.tick(r + 1 + j, time, step), j == 0, "offset {j}");
        }
    }

    #[test]
    fn replay_psi_integer_rate_tick_rounds_only_after_exact_division() {
        let start = 500_000_000_000_000_054;
        // The first two times lie within half an ulp of 1/2.
        // The third exceeds it, although all three indices cast identically.
        let tau = [0.5_f64, 0.5, 0.5_f64.next_up()];
        check_tick_fit(start, start, 1e-18, |i| tau[(i - start) as usize]);
    }

    #[test]
    fn replay_psi_tick_product_split_preserves_fit_on_second_boundary() {
        check_integer_rate_fit(0, 10, 10., |i| (i / 10) as f64 + (i % 10) as f64 * 0.1);
    }

    #[test]
    fn replay_psi_late_clock_keeps_the_absolute_decimal_origin() {
        let first = 8_000_000_000_000_001;
        let times = [
            6_400_000_000_000_001.,
            6_400_000_000_000_002.,
            6_400_000_000_000_002.,
        ];
        check_tick_fit(first, first, 0.8, |k| times[(k - first) as usize]);
        let mut clock = StreamClock::default();
        for k in first..first + 100 {
            let reading = tick_ratio(k * 4, 5);
            assert_eq!(clock.tick(k, reading, 0.8), k == first);
        }
        let k = first + 100;
        assert!(clock.tick(k, tick_ratio(k * 4, 5).next_up(), 0.8));
    }

    #[test]
    fn replay_psi_tick_product_split_preserves_absolute_fit_on_late_start() {
        let time = |i: u64| (i / 10) as f64 + (i % 10) as f64 * 0.1;
        check_integer_rate_fit(3, 10, 10., time);
        for start in [1, 3, 11, 33, 1_000_000_000_000_000_059] {
            let mut clock = StreamClock::default();
            for i in start..start + 100 {
                assert_eq!(clock.tick(i, time(i), 0.1), i == start);
            }
        }
    }

    #[test]
    fn replay_psi_tick_product_split_preserves_each_fixed_order() {
        for origin in [-1., -0.4, 0.1, 1.1] {
            for rate in [3_u64, 10, 49, 1000] {
                let step = 1. / rate as f64;
                for order in 0..6 {
                    let mut clock = StreamClock::default();
                    for i in 0..=4 * rate {
                        let whole = (i / rate) as f64;
                        let part = (i % rate) as f64;
                        let tau = match order {
                            0 => origin + (whole + part * step),
                            1 => (origin + whole) + part * step,
                            2 => (origin + part * step) + whole,
                            3 => origin + part.mul_add(step, whole),
                            4 => part.mul_add(step, origin + whole),
                            _ => part.mul_add(step, origin) + whole,
                        };
                        assert_eq!(
                            clock.tick(i, tau, step),
                            i == 0,
                            "origin={origin} rate={rate} order={order} index={i}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn replay_psi_tick_product_split_cannot_switch_conversion() {
        let mut clock = StreamClock::default();
        for i in 0..6 {
            assert!(!clock.tick(i, i as f64 / 10., 0.1));
        }
        // Division and product agree at indices 4 and 5, but not 3 or 6.
        assert_ne!(6. / 10., 6. * 0.1);
        assert!(clock.tick(6, 6. * 0.1, 0.1));
    }

    #[test]
    fn replay_psi_producer_ticker_then_indexed_manual() {
        assert_eq!(ticker_then_manual(false, false, false), [0.25]);
    }

    #[test]
    fn replay_psi_producer_ticker_then_reindexed_manual() {
        assert_eq!(ticker_then_manual(false, true, false), [0.25]);
    }

    #[test]
    fn replay_psi_producer_handoff_preserves_only_exact_continuation() {
        assert!(ticker_then_manual(true, false, true).is_empty());
        assert_eq!(ticker_then_manual(true, false, false), [0.25]);
    }

    fn manual_then_ticker(same_step: bool) {
        let bus = SynchroBus::new();
        if same_step {
            bus.update_state(|s| s.step = 0.1);
        }
        let params = half_turn_branch();
        bus.insert_branch(params.clone());
        let rx = bus.subscribe();
        let mut worker = KappaIdentifier::spawn(bus.clone(), 3, 3);
        let sample = |sample_index: u64, t| {
            bus.publish(SynchroEvent::PhaseSample {
                branch_id: params.branch_id.clone(),
                sample_index,
                t,
                phi: sample_index as f64 / 4.,
                params: params.clone(),
            })
        };
        for index in 0..8 {
            let tau = index as f64 / 10.;
            bus.publish(SynchroEvent::Tick {
                index,
                tau,
                step: 0.1,
            });
            if index >= 6 {
                sample(index - 6, tau);
            }
        }
        let at = bus.snapshot().tau;
        assert_ne!(at, 0.8);
        let mut ticker = Ticker::spawn(bus.clone(), 1, None);
        ticker.join();
        sample(2, at);
        bus.publish(SynchroEvent::Shutdown);
        worker.join();
        let fits: Vec<_> = rx
            .try_iter()
            .filter_map(|e| match e {
                SynchroEvent::KappaUpdate { omega_hat, .. } => Some(omega_hat),
                _ => None,
            })
            .collect();
        assert_eq!(fits, [0.25]);
    }

    #[test]
    fn replay_psi_handoff_ticker_new_step_preserves_fit() {
        manual_then_ticker(false);
    }

    #[test]
    fn replay_psi_handoff_ticker_same_step_preserves_fit() {
        manual_then_ticker(true);
    }

    #[test]
    fn replay_psi_handoff_new_step_accepts_the_committed_time_only_at_transition() {
        let mut clock = StreamClock::default();
        for index in 0..8 {
            assert!(!clock.tick(index, index as f64 / 10., 0.1));
        }
        let at = clock.committed.tau;
        assert_ne!(at, 0.8);
        assert!(clock.clone().tick(8, at, 0.1));
        assert!(clock.clone().tick(8, at.next_down(), 0.01));
        assert!(!clock.clone().tick(8, 0.8, 0.01));
        assert!(!clock.tick(8, at, 0.01));
    }

    #[test]
    fn replay_psi_saturation_preserves_the_last_manual_window() {
        let step = 0.2 * 2f64.powi(1023);
        let bus = SynchroBus::new();
        let params = half_turn_branch();
        bus.insert_branch(params.clone());
        let rx = bus.subscribe();
        let mut worker = KappaIdentifier::spawn(bus.clone(), 3, 3);
        for index in 0..=10 {
            let tau = (index as f64 * step).min(f64::MAX);
            bus.publish(SynchroEvent::Tick { index, tau, step });
            if index >= 8 {
                bus.publish(SynchroEvent::PhaseSample {
                    branch_id: params.branch_id.clone(),
                    sample_index: index,
                    t: tau,
                    phi: (index - 8) as f64 / 4.,
                    params: params.clone(),
                });
            }
        }
        bus.publish(SynchroEvent::Shutdown);
        worker.join();
        let fits: Vec<_> = rx
            .try_iter()
            .filter_map(|e| match e {
                SynchroEvent::KappaUpdate { omega_hat, .. } => Some(omega_hat),
                _ => None,
            })
            .collect();
        assert_eq!(fits, [0.25]);
    }

    #[test]
    fn replay_psi_saturation_only_accepts_real_overflow() {
        let step = 0.2 * 2f64.powi(1023);
        let mut clock = StreamClock::default();
        for index in 0..9 {
            assert!(!clock.tick(index, index as f64 * step, step));
        }
        assert!(clock.clone().tick(9, f64::MAX, step));
        assert!(!clock.tick(9, 9. * step, step));
        assert!(clock.clone().tick(10, f64::MAX.next_down(), step));
        assert!(!clock.tick(10, f64::MAX, step));
        assert!(!clock.tick(11, f64::MAX, step));
        assert!(clock.tick(12, f64::MAX.next_down(), step));
    }

    #[test]
    fn replay_psi_saturation_applies_to_all_indexed_clocks() {
        let step = 0.2 * 2f64.powi(1023);
        let grid = Cadence {
            origin: 0.,
            last: 9. * step,
            first_index: 0,
            count: 10,
            step,
        };
        for rule in [
            ClockRule::Relative,
            ClockRule::Fused,
            ClockRule::Absolute,
            ClockRule::Decimal {
                origin: DecimalTerm::spellings(grid.origin)[0],
                step: DecimalTerm::spellings(step)[0],
            },
        ] {
            assert!(grid.accepts(rule, f64::MAX, f64::MAX));
            assert!(!grid.accepts(rule, f64::MAX, f64::MAX.next_down()));
        }
    }

    #[test]
    fn replay_psi_clock_rule_jump_cannot_complete_a_manual_fit() {
        let start = 2f64.powi(52);
        let fits = |offsets: [u64; 5]| {
            let bus = SynchroBus::new();
            let params = half_turn_branch();
            bus.insert_branch(params.clone());
            let rx = bus.subscribe();
            let mut worker = KappaIdentifier::spawn(bus.clone(), 3, 3);
            for (j, index) in offsets.into_iter().enumerate() {
                let tau = start + index as f64;
                bus.publish(SynchroEvent::Tick {
                    index,
                    tau,
                    step: 1.25,
                });
                if j >= 2 {
                    bus.publish(SynchroEvent::PhaseSample {
                        branch_id: params.branch_id.clone(),
                        sample_index: j as u64,
                        t: tau,
                        phi: (j - 2) as f64 / 4.,
                        params: params.clone(),
                    });
                }
            }
            bus.publish(SynchroEvent::Shutdown);
            worker.join();
            rx.try_iter()
                .filter_map(|e| match e {
                    SynchroEvent::KappaUpdate { omega_hat, .. } => Some(omega_hat),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(fits([0, 1, 2, 3, 4]), [0.25]);
        assert_eq!(fits([0, 1, 2, 4, 5]), [0.25]);
        // The pre-jump 3 rules out indexed multiplication. Addition
        // would give 4, not the 5 from a different clock.
        assert!(fits([0, 1, 2, 3, 5]).is_empty());
    }

    #[test]
    fn replay_psi_clock_rule_does_not_revive_after_readings_coincide() {
        let mut clock = StreamClock::default();
        for (i, tau) in [0., 0.1, 0.2, 0.3, 0.4, 0.5].into_iter().enumerate() {
            assert!(!clock.tick(i as u64, tau, 0.1));
        }
        // Only a decimal clock and division by 10 match 0.3 exactly.
        // 0.4 and 0.5 cannot restore the other models.
        assert!(clock.tick(6, 6. * 0.1, 0.1));
    }

    #[test]
    fn replay_psi_clock_rule_keeps_the_same_rounded_divisor() {
        let r = 1u64 << 55;
        let first = r + 1;
        let step = 1. / (r as f64);
        let time = |k: u64, rate: u64| (k / rate) as f64 + (k % rate) as f64 / rate as f64;
        for rate in r - 2..=r + 4 {
            let mut clock = StreamClock::default();
            for index in first..first + 128 {
                let moved = clock.tick(index, time(index, rate), step);
                assert_eq!(moved, index == first);
            }
        }
        let mut clock = StreamClock::default();
        for index in first..first + 9 {
            assert_eq!(clock.tick(index, time(index, r - 2), step), index == first);
        }
        // Among cast-first split clocks, only r-2 explains the
        // first jump at offset two. Keep that negative control.
        let k = first + 9;
        assert_ne!(time(k, r - 2), time(k, r - 1));
        let mut split = clock.clone();
        let rules = &mut split.cadence.as_mut().unwrap().1;
        rules.retain(|rule| {
            matches!(
                rule,
                ClockRule::Split {
                    tick: SplitTick {
                        conversion: Fraction::Divide,
                        ..
                    },
                    ..
                }
            )
        });
        assert!(!rules.is_empty());
        assert!(split.tick(k, time(k, r - 1), step));

        // But rounding the full integer ratio once with divisor r-1
        // explains all ten readings. Its jumps are at 2,10,18,26.
        // Going back to the r-2 split would jump too early at 25.
        assert!(!clock.tick(k, time(k, r - 1), step));
        for offset in 10..25 {
            let at = f64::from_bits(1f64.to_bits() + if offset < 18 { 2 } else { 3 });
            assert!(!clock.tick(first + offset, at, step));
        }
        let k = first + 25;
        assert!(clock.clone().tick(k, time(k, r - 2), step));
        assert!(!clock.tick(k, f64::from_bits(1f64.to_bits() + 3), step));
        assert!(!clock.tick(k + 1, f64::from_bits(1f64.to_bits() + 4), step));
    }

    #[test]
    fn replay_psi_zero_axis_cell_never_wins_the_tongue() {
        let h = f64::MIN_POSITIVE / 2.;
        let mut branch = PsiBranchState::new("zero");
        branch.omega0 = 1.25 * h;
        let config = CircleLockMapConfig {
            lam_min: 0.,
            lam_max: 0.,
            lam_bins: 1,
            wd_min: -8. * h,
            wd_max: 2. * h,
            wd_bins: 11,
            burn_in: 0,
            samples: 1,
            qmax: 1,
        };
        let map = config.heatmap("zero".into(), &branch, 0.).unwrap();
        assert_eq!(map.dominant_tongue().unwrap().wd, h);
        assert_eq!(map.matrix[0][8], 0.);
        assert_eq!(map.wd_grid[8], 0.);
    }

    #[test]
    fn replay_psi_exact_ties_choose_the_first_peak_in_grid_order() {
        let mut branch = PsiBranchState::new("tie");
        branch.omega0 = 1.;
        for (wd_min, wd_max, expected) in [(1., 2., (0, 1)), (2., 1., (1, 2))] {
            let config = CircleLockMapConfig {
                lam_min: 0.,
                lam_max: 0.,
                lam_bins: 1,
                wd_min,
                wd_max,
                wd_bins: 2,
                qmax: 2,
                burn_in: 0,
                samples: 1,
            };
            let heat = config.heatmap("tie".into(), &branch, 0.).unwrap();
            assert_eq!(heat.tongues.len(), 2);
            let peak = heat.dominant_tongue().unwrap();
            assert_eq!((peak.ratio_p, peak.ratio_q), expected);
            assert_eq!(heat.analyse().unwrap().dominant_wd, wd_min);
        }
    }

    #[test]
    fn replay_psi_mixed_sources_reach_the_live_identifier() {
        let bus = SynchroBus::new();
        let rx = bus.subscribe();
        let mut identifier = KappaIdentifier::spawn(bus.clone(), 3, 3);
        let d = 2f64.powi(-55);
        let sample = PhaseObservation::sampled(1., 1., 1., 3. * PI / 4., 2. * PI * d);
        let event = |sample_index, phi| SynchroEvent::PhaseSample {
            branch_id: "mixed".into(),
            sample_index,
            t: sample_index as f64,
            phi,
            params: PsiBranchState::new("mixed"),
        };
        bus.publish(event(0, 0.125 + d));
        for n in 1..=2 {
            bus.dispatch(event(n, sample.turns()), Some(sample));
        }
        bus.publish(SynchroEvent::Shutdown);
        identifier.join();
        let k = rx
            .try_iter()
            .find_map(|e| match e {
                SynchroEvent::KappaUpdate { kappa_hat, .. } => Some(kappa_hat),
                _ => None,
            })
            .unwrap();
        assert!((k - PI / 2f64.sqrt()).abs() < 1e-14, "{k}");
    }

    #[test]
    fn replay_psi_removed_branch_starts_a_new_lifetime() {
        let bus = SynchroBus::new();
        bus.update_state(|s| s.step = 1.);
        let mut branch = half_turn_branch();
        branch.wd = PI / 2.;
        bus.insert_branch(branch.clone());
        let mut other = branch.clone();
        other.branch_id = "steady".into();
        bus.insert_branch(other);

        let rx = bus.subscribe();
        let mut sampler = MetaMembSampler::spawn(bus.clone(), MetaMembConfig::default());
        Ticker::spawn(bus.clone(), 1, None).join();
        bus.update_state(|s| {
            s.branches.remove(&branch.branch_id);
        });
        Ticker::spawn(bus.clone(), 1, None).join();
        bus.update_state(|s| {
            s.branches.insert(branch.branch_id.clone(), branch.clone());
        });
        Ticker::spawn(bus.clone(), 5, None).join();
        bus.update_state(|s| s.branches.clear());
        Ticker::spawn(bus.clone(), 5, None).join();
        bus.publish(SynchroEvent::Shutdown);
        sampler.join();
        let mut ticks = BTreeMap::<_, Vec<_>>::new();
        for e in rx.try_iter() {
            if let SynchroEvent::PhaseSample {
                branch_id,
                sample_index,
                t,
                ..
            } = e
            {
                ticks.entry(branch_id).or_default().push((sample_index, t));
            }
        }
        assert_eq!(ticks["antipodes"], [(0, 0.), (0, 2.), (1, 6.)]);
        assert_eq!(ticks["steady"], [(0, 0.), (1, 4.)]);
    }

    #[test]
    fn replay_psi_removed_branch_does_not_inherit_the_previous_fit() {
        let bus = SynchroBus::new();
        let rx = bus.subscribe();
        let mut identifier = KappaIdentifier::spawn(bus.clone(), 3, 3);
        let params = half_turn_branch();
        let send = |sample_index, phi| {
            bus.dispatch(
                SynchroEvent::PhaseSample {
                    branch_id: params.branch_id.clone(),
                    sample_index,
                    t: sample_index as f64,
                    phi,
                    params: params.clone(),
                },
                Some(PhaseObservation::from_turns(phi)),
            );
        };
        // The sampler can finish dispatching old ticks after the State change.
        bus.update_state(|s| s.branches.clear());
        send(0, 0.);
        send(1, 0.25);
        bus.insert_branch(params.clone());
        send(0, 0.5);
        send(1, 0.75);
        send(2, 0.);
        bus.publish(SynchroEvent::Shutdown);
        identifier.join();
        assert_eq!(
            rx.try_iter()
                .filter(|e| matches!(e, SynchroEvent::KappaUpdate { .. }))
                .count(),
            1
        );
    }

    #[test]
    fn replay_psi_order_fit_stays_with_one_section_clock() {
        for mode in ["drive", "state drive", "rewind", "external"] {
            let bus = SynchroBus::new();
            let rx = bus.subscribe();
            let mut identifier = KappaIdentifier::spawn(bus.clone(), 3, 3);
            let mut params = half_turn_branch();
            params.phase0 = 0.;
            params.omega0 = 2.5 * PI;
            let sample = |params: &PsiBranchState, phi| {
                bus.publish(SynchroEvent::PhaseSample {
                    branch_id: params.branch_id.clone(),
                    sample_index: 7,
                    t: 0.,
                    phi,
                    params: params.clone(),
                });
            };
            if mode != "external" {
                bus.insert_branch(params.clone());
            }
            sample(&params, 0.);
            sample(&params, 0.25);
            if mode == "rewind" {
                bus.update_state(|s| s.tau -= 1.);
            } else {
                params.wd = PI;
                params.omega0 = PI;
                if mode == "drive" {
                    bus.insert_branch(params.clone());
                } else if mode == "state drive" {
                    bus.update_state(|s| {
                        s.branches.insert(params.branch_id.clone(), params.clone());
                    });
                }
            }
            sample(&params, 0.);
            // Unrelated registrations do not end this branch's section.
            bus.insert_branch(PsiBranchState::new("other"));
            sample(&params, 0.25);
            sample(&params, 0.5);
            bus.publish(SynchroEvent::Shutdown);
            identifier.join();
            let fits: Vec<_> = rx
                .try_iter()
                .filter_map(|ev| match ev {
                    SynchroEvent::KappaUpdate { omega_hat, .. } => Some(omega_hat),
                    _ => None,
                })
                .collect();
            assert_eq!(fits, [0.25], "{mode}");
        }
    }

    #[cfg(feature = "psi")]
    #[test]
    fn replay_psi_order_terminal_telemetry_never_wraps() {
        let mut cfg = three_sections(1.);
        cfg.telemetry = Some(PsiTelemetryConfig {
            psi_step_base: u64::MAX,
            emit_atlas: false,
            emit_psi: false,
            #[cfg(feature = "golden")]
            emit_golden: false,
            ..PsiTelemetryConfig::default()
        });
        let mut b = half_turn_branch();
        b.branch_id = "second".into();
        let result = run_zspace_learning_pass(cfg, vec![half_turn_branch(), b]);
        assert_eq!(result.heatmaps.len(), 2);
        assert_eq!(result.psi_readings.len(), 1);
        assert_eq!(
            result.psi_readings[0].branch_id,
            result.heatmaps[0].branch_id
        );
        assert_eq!(result.psi_readings[0].reading.step, u64::MAX);
    }

    #[test]
    fn replay_psi_order_public_observations_start_fresh_after_registration() {
        let bus = SynchroBus::new();
        let rx = bus.subscribe();
        let mut identifier = KappaIdentifier::spawn(bus.clone(), 3, 3);
        let params = half_turn_branch();
        let send = |phi| {
            // External producers do not have to reset their sequence numbers.
            bus.publish(SynchroEvent::PhaseSample {
                branch_id: params.branch_id.clone(),
                sample_index: 7,
                t: 0.,
                phi,
                params: params.clone(),
            });
        };
        bus.insert_branch(params.clone());
        bus.update_state(|s| s.branches.clear());
        send(0.);
        send(0.25);
        bus.insert_branch(params.clone());
        send(0.25);
        bus.insert_branch(params.clone());
        send(0.5);
        bus.update_state(|s| s.epoch += 1);
        send(0.75);
        bus.publish(SynchroEvent::Shutdown);
        identifier.join();
        let fits: Vec<_> = rx
            .try_iter()
            .filter_map(|e| match e {
                SynchroEvent::KappaUpdate { omega_hat, .. } => Some(omega_hat),
                _ => None,
            })
            .collect();
        assert_eq!(fits, [0.25]);
    }

    #[test]
    fn replay_psi_order_subscribe_during_edit_sees_only_committed_branches() {
        let bus = SynchroBus::new();
        let rx = bus.subscribe();
        let mut sampler = None;
        bus.update_state(|state| {
            sampler = Some(MetaMembSampler::spawn(
                bus.clone(),
                MetaMembConfig::default(),
            ));
            bus.publish(SynchroEvent::Tick {
                index: 0,
                tau: 0.,
                step: 1.,
            });
            let mut branch = half_turn_branch();
            branch.wd = PI / 2.;
            state.branches.insert(branch.branch_id.clone(), branch);
        });
        bus.publish(SynchroEvent::Tick {
            index: 1,
            tau: 1.,
            step: 1.,
        });
        bus.publish(SynchroEvent::Shutdown);
        sampler.unwrap().join();
        let times: Vec<_> = rx
            .try_iter()
            .filter_map(|e| match e {
                SynchroEvent::PhaseSample { t, .. } => Some(t),
                _ => None,
            })
            .collect();
        assert_eq!(times, [1.]);
    }

    #[test]
    fn replay_psi_order_queued_ticks_do_not_cross_registration_boundaries() {
        let bus = SynchroBus::new();
        let rx = bus.subscribe();
        let mut identifier = KappaIdentifier::spawn(bus.clone(), 3, 3);
        let params = half_turn_branch();
        bus.insert_branch(params.clone());
        let (old, _) = bus.worker();
        bus.update_state(|s| s.branches.clear());
        bus.insert_branch(params.clone());
        let (current, _) = bus.worker();
        let sample = |phi| SynchroEvent::PhaseSample {
            branch_id: params.branch_id.clone(),
            sample_index: 0,
            t: 0.,
            phi,
            params: params.clone(),
        };
        bus.publish(sample(0.));
        bus.insert_branch(PsiBranchState::new("other"));
        for (tick, phi) in [(&old, 0.125), (&current, 0.25), (&old, 0.), (&current, 0.5)] {
            bus.deliver(
                sample(phi),
                Some(PhaseObservation::from_turns(phi)),
                Origin::Tick(tick.revision),
            );
        }
        bus.publish(SynchroEvent::Shutdown);
        identifier.join();
        let mut raw = 0;
        let mut fits = Vec::new();
        for event in rx.try_iter() {
            match event {
                SynchroEvent::PhaseSample { .. } => raw += 1,
                SynchroEvent::KappaUpdate { omega_hat, .. } => fits.push(omega_hat),
                _ => {}
            }
        }
        assert_eq!(raw, 5);
        assert_eq!(fits, [0.25]);
    }

    #[test]
    fn replay_psi_order_unregistered_estimate_cannot_outlive_a_snapshot() {
        let bus = SynchroBus::new();
        let (_, work) = bus.worker();
        let params = PsiBranchState::new("x");
        let fit = |kappa_hat| SynchroEvent::KappaUpdate {
            branch_id: params.branch_id.clone(),
            params: params.clone(),
            omega_hat: 0.,
            k_hat: kappa_hat,
            kappa_hat,
            rmse: 0.,
        };
        bus.publish(fit(1.));
        let old = work.try_recv().unwrap().birth;
        bus.insert_branch(params.clone());
        bus.update_state(|state| state.branches.clear());
        let (_, current) = bus.worker();
        bus.publish(fit(2.));
        let new = current.try_recv().unwrap().birth;
        // Hold both deliveries until the new stream has been established.
        let rx = bus.subscribe();
        bus.insert_branch(PsiBranchState::new("unrelated"));
        for (birth, value) in [(old, 1.), (new, 2.)] {
            bus.deliver(fit(value), None, Origin::Estimate(birth));
            let result = HeatmapResult {
                branch_id: params.branch_id.clone(),
                gamma: params.gamma,
                kappa_hat: value,
                lam_grid: vec![1.],
                wd_grid: vec![1.],
                matrix: vec![vec![0.]],
                tongues: vec![],
            };
            bus.deliver(
                SynchroEvent::HeatmapUpdate(result),
                None,
                Origin::Estimate(birth),
            );
        }
        let seen: Vec<_> = rx
            .try_iter()
            .filter_map(|event| match event {
                SynchroEvent::KappaUpdate { kappa_hat, .. } => Some(("fit", kappa_hat)),
                SynchroEvent::HeatmapUpdate(map) => Some(("map", map.kappa_hat)),
                _ => None,
            })
            .collect();
        assert_eq!(seen, [("fit", 2.), ("map", 2.)]);
    }

    #[test]
    fn replay_psi_grace_endpoint_live_ticks_match_the_finite_path() {
        let mut params = PsiBranchState::new("grace endpoint");
        params.wd = (2. * PI) / (1. + 1e-12);
        let mut state = BranchSamplerState::new(params, 0.);
        for (t, due) in [(0., true), (1., true), (2., false), (3., true)] {
            assert_eq!(state.reached(t, 1.), due, "tau={t}");
            if due {
                state.advance();
            }
        }
        assert_eq!(state.sample_index, 3);
    }

    #[test]
    fn replay_psi_rounded_span_live_ticks_keep_the_first_crossing() {
        let a = 2f64.powi(30);
        let step = (a * 0.5).next_down();
        let mut params = PsiBranchState::new("negative origin");
        params.wd = (2. * PI) / a;
        let mut state = BranchSamplerState::new(params, -a);
        let mut t = -a;
        for due in [true, false, false, true, false, true] {
            assert_eq!(state.reached(t, step), due, "tau={t}");
            if due {
                state.advance();
            }
            t += step;
        }
        assert_eq!(state.sample_index, 3);
    }

    #[test]
    fn replay_psi_late_clock_live_deadline_can_exceed_f64() {
        let a = 2f64.powi(1023);
        let mut params = PsiBranchState::new("large period");
        params.wd = (2. * PI) / a;
        let mut state = BranchSamplerState::new(params, -a);
        for tau in [-a, 0., a] {
            assert!(state.reached(tau, a), "tau={tau}");
            state.advance();
            assert!(!state.reached(tau, a));
        }
        assert_eq!(state.sample_index, 3);
        assert!(!state.reached(f64::MAX, a));
    }

    #[test]
    fn replay_psi_shared_clock_live_deadlines_straddle_the_elapsed_limit() {
        let a = 2f64.powi(1023);
        let mut params = PsiBranchState::new("crossing");
        params.wd = 10. / a;
        let mut b = BranchSamplerState::new(params, -1.5 * a);
        for (t, count) in [(-1.5 * a, 1), (-0.5 * a, 1), (0.5 * a, 2)] {
            for _ in 0..count {
                assert!(b.reached(t, a));
                b.advance();
            }
            assert!(!b.reached(t, a));
        }
        assert_eq!(b.sample_index, 4);
        assert_eq!(b.deadline.elapsed_from_zero(), f64::INFINITY);
    }

    #[cfg(feature = "psi")]
    #[test]
    fn replay_psi_shared_clock_preserves_small_drives_and_periods() {
        use st_core::theory::psi_sync as core_psi;
        for step in [5e-7, 2f64.powi(34)] {
            let state = core_psi::SyncState {
                step,
                wd: 2. * PI / step,
                omega0: 1.125 * (2. * PI / step),
                drift_coupled: 0.,
                ..Default::default()
            };
            let b = core_psi::PsiBranchConfig::with_state("match", &state, 3);
            let mut other = PsiBranchState::new("match");
            other.wd = b.wd;
            other.omega0 = b.omega0;
            other.drift_coupled = b.drift_coupled;
            let mut cfg = three_sections(step);
            cfg.circle_map.wd_min = b.wd;
            cfg.circle_map.wd_max = b.wd;
            let expected = run_multibranch_demo(cfg, vec![other]);
            assert_eq!(expected.len(), 1);
            assert!(expected[0].kappa_hat.abs() < 1e-13);
            let cfg = core_psi::PsiSynchroConfig {
                lam_range: (1., 1., 1),
                wd_range: (b.wd, b.wd, 1),
                burn: 1,
                sample: 1,
                ..Default::default()
            };
            let model = core_psi::PsiSynchroMonolith::new(state, cfg);
            let actual = model.synchronise_branches_detailed(&[b]).unwrap();
            assert_eq!(
                actual[0].kappa_hat, expected[0].kappa_hat,
                "step={step}, samples={:?}",
                actual[0].phi_samples
            );
            assert_eq!(actual[0].branch.step, step);
            assert_eq!(actual[0].branch.wd, 2. * PI / step);
            for (p, q) in actual[0].phi_samples.iter().zip([0., 0.125, 0.25]) {
                assert!((*p - q).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn replay_psi_shared_clock_idempotent_insert_preserves_section() {
        let bus = SynchroBus::new();
        bus.update_state(|s| s.step = 1.);
        let mut branch = half_turn_branch();
        branch.wd = PI / 2.;
        bus.insert_branch(branch.clone());
        let rx = bus.subscribe();
        let mut sampler = MetaMembSampler::spawn(bus.clone(), MetaMembConfig::default());
        Ticker::spawn(bus.clone(), 2, None).join();
        bus.insert_branch(branch.clone());
        Ticker::spawn(bus.clone(), 3, None).join();
        branch.wd = PI;
        bus.insert_branch(branch);
        Ticker::spawn(bus.clone(), 3, None).join();
        bus.publish(SynchroEvent::Shutdown);
        sampler.join();
        let times: Vec<_> = rx
            .try_iter()
            .filter_map(|e| match e {
                SynchroEvent::PhaseSample { t, .. } => Some(t),
                _ => None,
            })
            .collect();
        assert_eq!(times, [0., 4., 5., 7.]);
    }

    #[test]
    fn replay_psi_tick_reposition_splits_the_fit() {
        for registered in [true, false] {
            for next in [0., 4.] {
                for count in [3, 5] {
                    let bus = SynchroBus::new();
                    let params = half_turn_branch();
                    if registered {
                        bus.insert_branch(params.clone());
                    }
                    let rx = bus.subscribe();
                    let mut worker = KappaIdentifier::spawn(bus.clone(), 3, 3);
                    for (i, tau) in [0., 1., next, next + 1., next + 2.]
                        .into_iter()
                        .take(count)
                        .enumerate()
                    {
                        let index = i as u64;
                        bus.publish(SynchroEvent::Tick {
                            index,
                            tau,
                            step: 1.,
                        });
                        bus.publish(SynchroEvent::PhaseSample {
                            branch_id: params.branch_id.clone(),
                            sample_index: index,
                            t: tau,
                            phi: [0., 0.25, 0., 0.25, 0.5][i],
                            params: params.clone(),
                        });
                    }
                    bus.publish(SynchroEvent::Shutdown);
                    worker.join();
                    let fits: Vec<_> = rx
                        .try_iter()
                        .filter_map(|e| match e {
                            SynchroEvent::KappaUpdate { omega_hat, .. } => Some(omega_hat),
                            _ => None,
                        })
                        .collect();
                    if count == 3 {
                        assert!(fits.is_empty(), "{fits:?}");
                    } else {
                        assert_eq!(fits, [0.25]);
                    }
                }
            }
        }
    }

    #[test]
    fn replay_psi_tick_reposition_resets_sampling_deadlines() {
        let bus = SynchroBus::new();
        bus.insert_branch(half_turn_branch());
        let rx = bus.subscribe();
        let mut sampler = MetaMembSampler::spawn(bus.clone(), MetaMembConfig::default());
        let times = [0., 1., 0., 1., 2., 6., 7.];
        for (index, tau) in times.into_iter().enumerate() {
            bus.publish(SynchroEvent::Tick {
                index: index as u64,
                tau,
                step: 1.,
            });
        }
        bus.publish(SynchroEvent::Shutdown);
        sampler.join();
        let observations: Vec<_> = rx
            .try_iter()
            .filter_map(|e| match e {
                SynchroEvent::PhaseSample {
                    t, sample_index, ..
                } => Some((sample_index, t)),
                _ => None,
            })
            .collect();
        let expected: Vec<_> = times
            .into_iter()
            .enumerate()
            .map(|(i, t)| (i as u64, t))
            .collect();
        assert_eq!(observations, expected);
    }

    #[test]
    fn replay_psi_tick_reposition_does_not_split_decimal_ticks() {
        let bus = SynchroBus::new();
        let (_, work) = bus.worker();
        let params = half_turn_branch();
        bus.insert_branch(params.clone());
        for index in 0..100 {
            let t = index as f64 / 10.;
            bus.publish(SynchroEvent::Tick {
                index,
                tau: t,
                step: 0.1,
            });
            bus.publish(SynchroEvent::PhaseSample {
                branch_id: params.branch_id.clone(),
                sample_index: index,
                t,
                phi: 0.,
                params: params.clone(),
            });
        }
        let stamps: Vec<_> = work
            .try_iter()
            .filter_map(|d| matches!(d.event, SynchroEvent::PhaseSample { .. }).then_some(d.birth))
            .collect();
        assert_eq!(stamps.len(), 100);
        assert!(stamps.iter().all(|&b| b == stamps[0]));
    }

    #[test]
    fn replay_psi_tick_reposition_invalid_input_cannot_poison_the_ticker() {
        for (tau, step) in [
            (0., f64::NAN),
            (0., f64::INFINITY),
            (0., f64::NEG_INFINITY),
            (f64::NAN, 1.),
            (f64::INFINITY, 1.),
            (f64::NEG_INFINITY, 1.),
            (9., 0.),
            (9., -1.),
        ] {
            let bus = SynchroBus::new();
            bus.insert_branch(half_turn_branch());
            let rx = bus.subscribe();
            let mut sampler = MetaMembSampler::spawn(bus.clone(), MetaMembConfig::default());
            bus.publish(SynchroEvent::Tick {
                index: 0,
                tau,
                step,
            });
            Ticker::spawn(bus.clone(), 2, None).join();
            bus.publish(SynchroEvent::Shutdown);
            sampler.join();
            assert_eq!(bus.snapshot().tau, 0.02);
            let mut ticks = Vec::new();
            let mut samples = Vec::new();
            for message in rx.try_iter() {
                match message {
                    SynchroEvent::Tick { tau, .. } => ticks.push(tau),
                    SynchroEvent::PhaseSample { t, .. } => samples.push(t),
                    _ => {}
                }
            }
            assert_eq!(ticks, [0., 0.01]);
            assert_eq!(samples, [0.]);
        }
    }

    #[test]
    fn replay_psi_tick_reposition_clock_rejects_malformed_snapshots_atomically() {
        let bus = SynchroBus::new();
        let (_, events) = bus.worker();
        bus.publish(SynchroEvent::State(SyncState {
            tau: f64::NAN,
            epoch: 1,
            ..SyncState::default()
        }));
        bus.update_state(|draft| {
            draft.step = -1.;
            draft.epoch = 2;
        });
        let state = bus.snapshot();
        assert_eq!((state.epoch, state.tau, state.step), (0, 0., 0.01));
        assert!(events.try_recv().is_err());
    }

    #[test]
    fn replay_psi_tick_reposition_finite_tick_cannot_commit_infinity() {
        let bus = SynchroBus::new();
        let rx = bus.subscribe();
        bus.publish(SynchroEvent::Tick {
            index: 0,
            tau: f64::MAX,
            step: f64::MAX,
        });
        Ticker::spawn(bus.clone(), 1, None).join();
        let ticks: Vec<_> = rx
            .try_iter()
            .filter_map(|e| match e {
                SynchroEvent::Tick { tau, .. } => Some(tau),
                _ => None,
            })
            .collect();
        assert_eq!(ticks, [f64::MAX, f64::MAX]);
        assert_eq!(bus.snapshot().tau, f64::MAX);
    }

    #[test]
    fn replay_psi_tick_reposition_finite_grid_outlasts_addition() {
        let ulp = 2f64.powi(971);
        let start = f64::MAX - 3. * ulp;
        let step = 1.625 * ulp;
        let times = [0., 1., 2.].map(|i| start + i * step);
        assert!(times.windows(2).all(|t| t[0] < t[1]));
        assert_eq!(times[2], f64::MAX);
        assert!((times[1] + step).is_infinite());
        let bus = SynchroBus::new();
        let params = half_turn_branch();
        bus.insert_branch(params.clone());
        let rx = bus.subscribe();
        let mut identifier = KappaIdentifier::spawn(bus.clone(), 3, 3);
        for (index, tau) in times.into_iter().enumerate() {
            bus.publish(SynchroEvent::Tick {
                index: index as u64,
                tau,
                step,
            });
            bus.publish(SynchroEvent::PhaseSample {
                branch_id: params.branch_id.clone(),
                sample_index: index as u64,
                t: tau,
                phi: index as f64 / 4.,
                params: params.clone(),
            });
        }
        bus.publish(SynchroEvent::Shutdown);
        identifier.join();
        let omega: Vec<_> = rx
            .try_iter()
            .filter_map(|e| match e {
                SynchroEvent::KappaUpdate { omega_hat, .. } => Some(omega_hat),
                _ => None,
            })
            .collect();
        assert_eq!(omega, [0.25]);
    }

    #[test]
    fn replay_psi_tick_reposition_indexed_coarse_clock_is_continuous() {
        let bus = SynchroBus::new();
        let start = 2f64.powi(52);
        bus.update_state(|s| s.tau = start);
        bus.insert_branch(PsiBranchState {
            wd: PI / 2.,
            ..half_turn_branch()
        });
        let rx = bus.subscribe();
        let mut sampler = MetaMembSampler::spawn(bus.clone(), MetaMembConfig::default());
        for index in 0..4 {
            bus.publish(SynchroEvent::Tick {
                index,
                tau: start + index as f64 * 1.5,
                step: 1.5,
            });
        }
        bus.publish(SynchroEvent::Shutdown);
        sampler.join();
        let times: Vec<_> = rx
            .try_iter()
            .filter_map(|e| match e {
                SynchroEvent::PhaseSample { t, .. } => Some(t - start),
                _ => None,
            })
            .collect();
        assert_eq!(times, [0., 4.]);
    }

    #[test]
    fn replay_psi_tick_reposition_step_change_does_not_conceal_rewind() {
        let start = 2f64.powi(52);
        let bus = SynchroBus::new();
        let params = half_turn_branch();
        bus.insert_branch(params.clone());
        let (_, work) = bus.worker();
        for (index, (tau, step)) in [(start, 1.), (start + 1., 1.), (start, 8.)]
            .into_iter()
            .enumerate()
        {
            bus.publish(SynchroEvent::Tick {
                index: index as u64,
                tau,
                step,
            });
            bus.publish(SynchroEvent::PhaseSample {
                branch_id: params.branch_id.clone(),
                sample_index: index as u64,
                t: tau,
                phi: index as f64 / 4.,
                params: params.clone(),
            });
        }
        let stamps: Vec<_> = work
            .try_iter()
            .filter_map(|d| matches!(d.event, SynchroEvent::PhaseSample { .. }).then_some(d.birth))
            .collect();
        assert_eq!(stamps.len(), 3);
        assert_eq!(stamps[0], stamps[1]);
        assert_ne!(stamps[1], stamps[2]);
    }

    #[test]
    fn replay_psi_tick_reposition_late_sample_does_not_retire_new_map() {
        for return_to_original in [false, true] {
            let bus = SynchroBus::new();
            let params = half_turn_branch();
            bus.insert_branch(params.clone());
            let (_, work) = bus.worker();
            let tick = |index| {
                bus.publish(SynchroEvent::Tick {
                    index,
                    tau: index as f64,
                    step: 1.,
                });
                work.try_recv().unwrap().revision
            };
            let old = tick(0);
            let update = |wd| {
                bus.publish(SynchroEvent::KappaUpdate {
                    branch_id: params.branch_id.clone(),
                    omega_hat: 0.,
                    k_hat: 1.,
                    kappa_hat: 1.,
                    rmse: 0.,
                    params: PsiBranchState {
                        wd,
                        ..params.clone()
                    },
                });
                work.try_recv().unwrap().birth
            };
            let mut active = update(params.wd / 2.);
            if return_to_original {
                active = update(params.wd);
            }
            let sample = |at, index| {
                bus.deliver(
                    SynchroEvent::PhaseSample {
                        branch_id: params.branch_id.clone(),
                        sample_index: index,
                        t: index as f64,
                        phi: 0.,
                        params: params.clone(),
                    },
                    None,
                    Origin::Tick(at),
                );
            };
            let rx = bus.subscribe();
            sample(old, 0);
            bus.deliver(
                SynchroEvent::HeatmapUpdate(HeatmapResult {
                    branch_id: params.branch_id.clone(),
                    gamma: params.gamma,
                    kappa_hat: 1.,
                    lam_grid: vec![1.],
                    wd_grid: vec![1.],
                    matrix: vec![vec![0.]],
                    tongues: vec![],
                }),
                None,
                Origin::Estimate(active),
            );
            assert!(matches!(
                rx.try_recv(),
                Ok(SynchroEvent::PhaseSample { .. })
            ));
            assert!(matches!(rx.try_recv(), Ok(SynchroEvent::HeatmapUpdate(_))));
            assert!(matches!(
                work.try_recv().unwrap().event,
                SynchroEvent::HeatmapUpdate(_)
            ));
            // Several already queued ticks can resume the registered
            // drive. The first must not invalidate those behind it.
            let (a, b) = (tick(1), tick(2));
            sample(a, 1);
            sample(b, 2);
            let first = work.try_recv().unwrap();
            let second = work.try_recv().unwrap();
            assert_eq!(first.birth, second.birth);
            assert_eq!(first.birth == active, return_to_original);
        }
    }

    #[test]
    fn replay_psi_tick_reposition_late_decimal_registration_starts_on_first_tick() {
        let bus = SynchroBus::new();
        let rx = bus.subscribe();
        let mut sampler = MetaMembSampler::spawn(bus.clone(), MetaMembConfig::default());
        for index in 0..5 {
            if index == 3 {
                bus.insert_branch(half_turn_branch());
            }
            bus.publish(SynchroEvent::Tick {
                index,
                tau: index as f64 / 10.,
                step: 0.1,
            });
        }
        bus.publish(SynchroEvent::Shutdown);
        sampler.join();
        let times: Vec<_> = rx
            .try_iter()
            .filter_map(|e| match e {
                SynchroEvent::PhaseSample { t, .. } => Some(t),
                _ => None,
            })
            .collect();
        assert_eq!(times, [0.3]);
    }

    #[test]
    fn replay_psi_tick_reposition_zero_crossing_keeps_the_section() {
        for (origin, count) in [(-0.3, 3), (-123.4, 1234)] {
            let bus = SynchroBus::new();
            bus.insert_branch(half_turn_branch());
            let rx = bus.subscribe();
            let mut sampler = MetaMembSampler::spawn(bus.clone(), MetaMembConfig::default());
            for index in 0..=count {
                bus.publish(SynchroEvent::Tick {
                    index,
                    tau: origin + index as f64 * 0.1,
                    step: 0.1,
                });
            }
            bus.publish(SynchroEvent::Shutdown);
            sampler.join();
            let times: Vec<_> = rx
                .try_iter()
                .filter_map(|e| match e {
                    SynchroEvent::PhaseSample { t, .. } => Some(t),
                    _ => None,
                })
                .collect();
            assert_eq!(times.len(), 1 + count as usize / 10, "{origin}");
        }
    }

    #[test]
    fn replay_psi_tick_reposition_retires_pending_maps_on_drive_change() {
        for registered in [false, true] {
            let bus = SynchroBus::new();
            let mut params = half_turn_branch();
            if registered {
                bus.insert_branch(params.clone());
            }
            let (_, work) = bus.worker();
            let sample = |p: &PsiBranchState| {
                bus.publish(SynchroEvent::PhaseSample {
                    branch_id: p.branch_id.clone(),
                    sample_index: 0,
                    t: 0.,
                    phi: 0.,
                    params: p.clone(),
                });
                work.try_recv().unwrap().birth
            };
            let old = sample(&params);
            params.wd *= 0.5;
            let current = sample(&params);
            let rx = bus.subscribe();
            for (birth, value) in [(old, 1.), (current, 2.)] {
                let result = HeatmapResult {
                    branch_id: params.branch_id.clone(),
                    gamma: params.gamma,
                    kappa_hat: value,
                    lam_grid: vec![1.],
                    wd_grid: vec![1.],
                    matrix: vec![vec![0.]],
                    tongues: vec![],
                };
                bus.deliver(
                    SynchroEvent::HeatmapUpdate(result),
                    None,
                    Origin::Estimate(birth),
                );
            }
            let seen: Vec<_> = rx
                .try_iter()
                .filter_map(|event| match event {
                    SynchroEvent::HeatmapUpdate(map) => Some(map.kappa_hat),
                    _ => None,
                })
                .collect();
            assert_eq!(seen, [2.]);
        }
    }

    #[test]
    fn replay_psi_integer_rate_tick_preserves_fit_on_late_start() {
        check_integer_rate_fit(3, 3, 3., |index| index as f64 / 3.);
    }

    #[test]
    fn replay_psi_integer_rate_tick_preserves_fit_on_inexact_reciprocal() {
        check_integer_rate_fit(0, 3, 49., |index| index as f64 / 49.);
    }

    #[test]
    fn replay_psi_integer_rate_tick_preserves_fit_on_epoch_nanos() {
        let start = 1_000_000_000_000_000_059;
        let rate = 1_000_000_000;
        check_integer_rate_fit(start, start, rate as f64, |index| {
            (index / rate) as f64 + (index % rate) as f64 / rate as f64
        });
    }

    #[test]
    fn replay_psi_integer_rate_tick_preserves_fit_at_rounded_divisor() {
        let rate = (1_u64 << 55) - 2;
        let first = (1_u64 << 55) + 1;
        check_integer_rate_fit(first, first, rate as f64, |index| {
            (index / rate) as f64 + (index % rate) as f64 / rate as f64
        });
    }

    #[test]
    fn replay_psi_split_origin_before_remainder() {
        check_integer_rate_fit(0, 2, 3., |i| ((i / 3) as f64 - 1.) + (i % 3) as f64 / 3.);
    }

    #[test]
    fn replay_psi_split_origin_before_whole_seconds() {
        check_integer_rate_fit(0, 3, 3., |i| ((i % 3) as f64 / 3. - 1.) + (i / 3) as f64);
    }

    #[test]
    fn replay_psi_split_origin_requires_one_order_throughout() {
        for origin in [-1., -0.4, 0.1, 1.1] {
            for rate in [3_u64, 7, 49, 1000] {
                for order in 0..3 {
                    let mut clock = StreamClock::default();
                    for i in 0..=4 * rate {
                        let seconds = (i / rate) as f64;
                        let rest = (i % rate) as f64 / rate as f64;
                        let tau = match order {
                            0 => origin + (seconds + rest),
                            1 => (origin + seconds) + rest,
                            _ => (origin + rest) + seconds,
                        };
                        assert_eq!(
                            clock.tick(i, tau, 1. / rate as f64),
                            i == 0,
                            "origin={origin} rate={rate} order={order} index={i}"
                        );
                    }
                }
            }
        }
        let mut clock = StreamClock::default();
        for i in 0..7 {
            let time = ((i / 3) as f64 - 1.) + (i % 3) as f64 / 3.;
            assert_eq!(clock.tick(i, time, 1. / 3.), i == 0);
        }
        let changed = (2. + 1. / 3.) - 1.;
        assert_ne!(changed, 1. + 1. / 3.);
        assert!(clock.tick(7, changed, 1. / 3.));
    }

    #[test]
    fn replay_psi_decimal_grid_neighbors_across_decades() {
        // Exhaust the short decimals at the bottom of the subnormal range.
        for sign in [-1., 1.] {
            for bits in 1..=16 {
                let x = sign * f64::from_bits(bits);
                let mut expected = Vec::new();
                for power in -324..=-323 {
                    for digit in 1..=9 {
                        if format!("{digit}e{power}").parse::<f64>() == Ok(x.abs()) {
                            expected.push(((sign as i64) * digit, power));
                        }
                    }
                }
                if !expected.is_empty() {
                    let mut actual = DecimalTerm::spellings(x)
                        .into_iter()
                        .map(|d| (d.coefficient, d.power))
                        .collect::<Vec<_>>();
                    actual.sort_unstable();
                    expected.sort_unstable();
                    assert_eq!(actual, expected);
                }
            }
        }
        for x in [
            0.,
            -0.,
            f64::MIN_POSITIVE,
            -f64::MAX,
            f64::MAX,
            0.3,
            1e28,
            1e-28,
        ] {
            let terms = DecimalTerm::spellings(x);
            assert!(!terms.is_empty());
            for t in terms {
                assert_eq!(t.endpoint(t, 0), Some(x));
            }
        }
    }

    fn check_shortest_tick_fit(last: f64) {
        let step = 1. + 2f64.powi(-17);
        // Both nearest decimals end exactly halfway from the binary
        // step. Adding either spelling twice to -2*step exposes the tie.
        for spelling in ["1.0000076293945312", "1.0000076293945313"] {
            assert_eq!(spelling.parse::<f64>().unwrap(), step);
        }
        check_tick_fit(0, 0, step, |i| [-2. * step, -step, last][i as usize]);
    }

    #[test]
    fn replay_psi_decimal_grid_lower_neighbor() {
        check_shortest_tick_fit(-1e-16);
    }

    #[test]
    fn replay_psi_decimal_grid_upper_neighbor() {
        check_shortest_tick_fit(1e-16);
    }

    #[test]
    fn replay_psi_decimal_grid_one_spelling_per_section() {
        let step = 1. + 2f64.powi(-17);
        for (residue, follow, other) in [
            (-1e-16, step.next_down(), step.next_up()),
            (1e-16, step.next_up(), step.next_down()),
        ] {
            let mut clock = StreamClock::default();
            for (i, tau) in [-2. * step, -step, residue].into_iter().enumerate() {
                assert_eq!(clock.tick(i as u64, tau, step), i == 0);
            }
            assert!(clock.clone().tick(3, other, step));
            assert!(!clock.tick(3, follow, step));
        }
    }

    #[test]
    fn replay_psi_decimal_grid_cannot_patch_a_jump() {
        let step = 1. + 2f64.powi(-17);
        let mut clock = StreamClock::default();
        assert!(clock.tick(0, -2. * step, step));
        assert!(!clock.tick(1, -step, step));
        assert!(clock.tick(2, 1e-16_f64.next_up(), step));
    }

    fn check_integer_rate_fit(first: u64, sample_start: u64, rate: f64, time: impl Fn(u64) -> f64) {
        check_tick_fit(first, sample_start, 1. / rate, time);
    }

    fn check_tick_fit(first: u64, sample_start: u64, step: f64, time: impl Fn(u64) -> f64) {
        let bus = SynchroBus::new();
        let params = half_turn_branch();
        bus.insert_branch(params.clone());
        let rx = bus.subscribe();
        let mut worker = KappaIdentifier::spawn(bus.clone(), 3, 3);
        for index in first..=sample_start + 2 {
            let tau = time(index);
            bus.publish(SynchroEvent::Tick { index, tau, step });
            if index >= sample_start {
                bus.publish(SynchroEvent::PhaseSample {
                    branch_id: params.branch_id.clone(),
                    sample_index: index,
                    t: tau,
                    phi: (index - sample_start) as f64 / 4.,
                    params: params.clone(),
                });
            }
        }
        bus.publish(SynchroEvent::Shutdown);
        worker.join();
        let fits: Vec<_> = rx
            .try_iter()
            .filter_map(|e| match e {
                SynchroEvent::KappaUpdate { omega_hat, .. } => Some(omega_hat),
                _ => None,
            })
            .collect();
        assert_eq!(fits, [0.25]);
    }

    #[test]
    fn replay_psi_split_clock_keeps_its_anchor_and_rejects_jumps() {
        for rate in [
            3_u64,
            49,
            1000,
            1_000_000,
            1_000_000_000,
            (1 << 53) + 1,
            (1 << 55) - 2,
            (1 << 55) + 4,
            (1 << 63) - 512,
            (1 << 63) + 1024,
            u64::MAX - 1023,
        ] {
            let time = |k: u64| (k / rate) as f64 + (k % rate) as f64 / rate as f64;
            for first_index in [
                rate - 1,
                rate + 3,
                1_u64 << 53,
                1_000_000_000_000_000_059,
                u64::MAX - 127,
            ] {
                for count in 1..=127 {
                    let grid = Cadence {
                        first_index,
                        origin: time(first_index),
                        last: time(first_index + count - 1),
                        step: 1. / rate as f64,
                        count,
                    };
                    let expected = grid.last + grid.step;
                    let actual = time(first_index + count);
                    assert!(grid.follows(expected, actual));
                    assert!(!grid.follows(expected, grid.last.next_down()));
                    assert!(!grid.follows(
                        expected,
                        actual + 32. * grid.step.max(actual.next_up() - actual)
                    ));
                }
            }
        }
    }

    #[test]
    fn replay_psi_integer_rate_tick_round_trip() {
        for rate in (1..=512).map(f64::from).chain([
            2_f64.powi(52) - 13.,
            2_f64.powi(53) - 7.,
            2_f64.powi(54) + 32.,
            f64::MAX,
        ]) {
            for count in 1..=15 {
                for first_index in [0_u64, 3, 49, 2501] {
                    for divide in [false, true] {
                        let time = |k: u64| {
                            if divide {
                                k as f64 / rate
                            } else {
                                k as f64 * rate.recip()
                            }
                        };
                        let grid = Cadence {
                            first_index,
                            origin: time(first_index),
                            last: time(first_index + count - 1),
                            step: rate.recip(),
                            count,
                        };
                        assert!(
                            grid.follows(grid.last + grid.step, time(first_index + count)),
                            "rate={rate}, first={first_index}, count={count}, divide={divide}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn replay_psi_exact_clock_decimal_origin_is_not_a_blanket_tolerance() {
        let grid = Cadence {
            first_index: 0,
            origin: -0.3,
            last: -0.1,
            step: 0.1,
            count: 3,
        };
        assert!(grid.follows(-0.1 + 0.1, 0.));
        let grid = Cadence {
            first_index: 0,
            origin: 1.1,
            last: 1.3,
            step: 0.1,
            count: 3,
        };
        assert!(grid.follows(1.3 + 0.1, 1.4));
        assert!(!grid.follows(1.3 + 0.1, f64::from_bits(1.4f64.to_bits() - 1)));
        let grid = Cadence {
            first_index: 0,
            origin: 0.,
            last: 4. / 3.,
            step: 1. / 3.,
            count: 5,
        };
        assert!(grid.follows(4. / 3. + 1. / 3., 5. / 3.));
    }

    #[test]
    fn replay_psi_exact_clock_manual_drive_stamps_include_nan_payload() {
        let bus = SynchroBus::new();
        let (_, work) = bus.worker();
        let nan = f64::NAN;
        let other = f64::from_bits(nan.to_bits() + 1);
        for (index, wd) in [nan, nan, other, other, -0., 0.].into_iter().enumerate() {
            let params = PsiBranchState {
                wd,
                ..half_turn_branch()
            };
            bus.publish(SynchroEvent::PhaseSample {
                branch_id: params.branch_id.clone(),
                sample_index: index as u64,
                t: index as f64,
                phi: 0.,
                params,
            });
        }
        let stamps: Vec<_> = work
            .try_iter()
            .filter_map(|d| matches!(d.event, SynchroEvent::PhaseSample { .. }).then_some(d.birth))
            .collect();
        assert_eq!(stamps.len(), 6);
        for i in [0, 2, 4] {
            assert_eq!(stamps[i], stamps[i + 1]);
        }
        assert_ne!(stamps[1], stamps[2]);
        assert_ne!(stamps[3], stamps[4]);
    }

    #[test]
    fn replay_psi_exact_clock_unchanged_manual_nan_is_one_drive() {
        let bus = SynchroBus::new();
        let rx = bus.subscribe();
        let mut identifier = KappaIdentifier::spawn(bus.clone(), 3, 3);
        let params = PsiBranchState {
            wd: f64::NAN,
            lambda: 1.,
            ..half_turn_branch()
        };
        for index in 0..3 {
            bus.publish(SynchroEvent::PhaseSample {
                branch_id: params.branch_id.clone(),
                sample_index: index,
                t: index as f64,
                phi: index as f64 * 0.25,
                params: params.clone(),
            });
        }
        bus.publish(SynchroEvent::Shutdown);
        identifier.join();
        let fits: Vec<_> = rx
            .try_iter()
            .filter_map(|msg| match msg {
                SynchroEvent::KappaUpdate { omega_hat, .. } => Some(omega_hat),
                _ => None,
            })
            .collect();
        assert_eq!(fits, [0.25]);
    }

    #[test]
    fn replay_psi_exact_clock_counts_representable_jumps_from_a_large_origin() {
        let bus = SynchroBus::new();
        let params = half_turn_branch();
        bus.insert_branch(params.clone());
        let (_, work) = bus.worker();
        let origin = 2f64.powi(50);
        for (index, delta) in [0., 8., 17., 25., 32.75, 40.75].into_iter().enumerate() {
            let tau = origin + delta;
            bus.publish(SynchroEvent::Tick {
                index: index as u64,
                tau,
                step: 8.,
            });
            bus.publish(SynchroEvent::PhaseSample {
                branch_id: params.branch_id.clone(),
                sample_index: index as u64,
                t: tau,
                phi: index as f64 / 4.,
                params: params.clone(),
            });
        }
        let stamps: Vec<_> = work
            .try_iter()
            .filter_map(|d| matches!(d.event, SynchroEvent::PhaseSample { .. }).then_some(d.birth))
            .collect();
        assert_eq!(stamps.len(), 6);
        for i in [0, 2, 4] {
            assert_eq!(stamps[i], stamps[i + 1]);
        }
        assert_ne!(stamps[1], stamps[2]);
        assert_ne!(stamps[3], stamps[4]);
    }

    #[test]
    fn replay_psi_tick_reposition_idle_drive_keeps_manual_samples_on_metadata_edit() {
        for wd in [0., f64::NAN] {
            let bus = SynchroBus::new();
            let params = PsiBranchState {
                wd: 1.,
                ..half_turn_branch()
            };
            bus.insert_branch(PsiBranchState {
                wd,
                ..params.clone()
            });
            let rx = bus.subscribe();
            let mut identifier = KappaIdentifier::spawn(bus.clone(), 3, 3);
            for index in 0..3 {
                if index == 2 {
                    bus.update_state(|s| s.epoch += 1);
                }
                bus.publish(SynchroEvent::PhaseSample {
                    branch_id: params.branch_id.clone(),
                    sample_index: index,
                    t: index as f64,
                    phi: index as f64 * 0.25,
                    params: params.clone(),
                });
            }
            bus.publish(SynchroEvent::Shutdown);
            identifier.join();
            let values: Vec<_> = rx
                .try_iter()
                .filter_map(|msg| match msg {
                    SynchroEvent::KappaUpdate { omega_hat, .. } => Some(omega_hat),
                    _ => None,
                })
                .collect();
            assert_eq!(values, [0.25], "registered drive: {wd}");
        }
    }

    #[test]
    fn replay_psi_manual_ticks_do_not_lose_the_window_on_metadata_edits() {
        for rewind in [false, true] {
            let bus = SynchroBus::new();
            bus.update_state(|s| s.step = 1.);
            let params = half_turn_branch();
            bus.insert_branch(params.clone());
            let rx = bus.subscribe();
            let mut identifier = KappaIdentifier::spawn(bus.clone(), 3, 3);
            for index in 0..3 {
                let t = index as f64;
                bus.publish(SynchroEvent::Tick {
                    index,
                    tau: t,
                    step: 1.,
                });
                bus.publish(SynchroEvent::PhaseSample {
                    branch_id: params.branch_id.clone(),
                    sample_index: index,
                    t,
                    phi: t * 0.25,
                    params: params.clone(),
                });
                if index == 1 {
                    bus.update_state(|s| {
                        s.epoch += 1;
                        if rewind {
                            s.tau = 0.;
                        }
                    });
                }
            }
            bus.publish(SynchroEvent::Shutdown);
            identifier.join();
            let estimates: Vec<_> = rx
                .try_iter()
                .filter_map(|e| match e {
                    SynchroEvent::KappaUpdate { omega_hat, .. } => Some(omega_hat),
                    _ => None,
                })
                .collect();
            if rewind {
                assert!(estimates.is_empty());
            } else {
                assert_eq!(estimates, [0.25]);
            }
        }
    }

    #[test]
    fn replay_psi_manual_ticks_commit_during_an_edit_and_feed_the_ticker() {
        let bus = SynchroBus::new();
        let rx = bus.subscribe();
        bus.update_state(|s| {
            s.step = 0.5;
            bus.publish(SynchroEvent::Tick {
                index: 0,
                tau: 2.,
                step: 1.,
            });
            s.epoch += 1;
        });
        assert_eq!(bus.snapshot().tau, 3.);
        Ticker::spawn(bus.clone(), 1, None).join();
        let times: Vec<_> = rx
            .try_iter()
            .filter_map(|e| match e {
                SynchroEvent::Tick { tau, .. } => Some(tau),
                _ => None,
            })
            .collect();
        assert_eq!(times, [2., 3.]);
        assert_eq!(bus.snapshot().tau, 3.5);
    }

    #[test]
    fn replay_psi_overlay_keeps_concurrent_registrations() {
        let bus = SynchroBus::new();
        let rx = bus.subscribe();
        bus.update_state(|draft| {
            draft.epoch += 1;
            bus.publish(SynchroEvent::BranchState(PsiBranchState::new("x")));
        });
        let state = bus.snapshot();
        assert_eq!(state.epoch, 1);
        assert!(state.branches.contains_key("x"));
        assert!(matches!(rx.try_recv(), Ok(SynchroEvent::BranchState(_))));
        let SynchroEvent::State(committed) = rx.try_recv().unwrap() else {
            panic!("missing committed state");
        };
        assert!(committed.branches.contains_key("x"));
    }

    #[test]
    fn replay_psi_overlay_keeps_complete_state_removals_and_new_metadata() {
        let bus = SynchroBus::new();
        bus.insert_branch(PsiBranchState::new("gone"));
        bus.update_state(|draft| {
            draft.epoch = 8;
            bus.publish(SynchroEvent::State(SyncState {
                tau: 1.5,
                step: 0.125,
                seed: 11,
                epoch: 7,
                ..SyncState::default()
            }));
        });
        let state = bus.snapshot();
        assert!(state.branches.is_empty());
        assert_eq!(
            (state.tau, state.step, state.seed, state.epoch),
            (1.5, 0.125, 11, 8)
        );
    }

    #[test]
    fn replay_psi_overlay_keeps_unedited_fields_and_explicit_deletions() {
        let bus = SynchroBus::new();
        let mut branch = PsiBranchState::new("a");
        branch.omega0 = f64::NAN;
        bus.insert_branch(branch.clone());
        bus.insert_branch(PsiBranchState::new("b"));
        bus.update_state(|draft| {
            let a = draft.branches.get_mut("a").unwrap();
            a.gamma = 2.;
            a.phase0 = -0.;
            draft.branches.remove("b");
            branch.lambda = 3.;
            branch.omega0 = 5.;
            branch.gamma = 7.;
            bus.publish(SynchroEvent::BranchState(branch.clone()));
        });
        let state = bus.snapshot();
        let a = &state.branches["a"];
        assert_eq!((a.gamma, a.lambda, a.omega0), (2., 3., 5.));
        assert_eq!(a.phase0.to_bits(), (-0.0_f64).to_bits());
        assert!(!state.branches.contains_key("b"));
    }

    #[test]
    fn replay_psi_overlay_cannot_edit_or_delete_a_reused_id() {
        for delete in [false, true] {
            for wd in [1., 3.] {
                let bus = SynchroBus::new();
                let mut x = PsiBranchState::new("x");
                x.wd = 1.;
                bus.insert_branch(x.clone());
                bus.update_state(|draft| {
                    draft.epoch = 8;
                    if delete {
                        draft.branches.remove("x");
                    } else {
                        draft.branches.get_mut("x").unwrap().wd = 2.;
                    }
                    bus.publish(SynchroEvent::State(SyncState::default()));
                    x.wd = wd;
                    bus.insert_branch(x.clone());
                });
                let current = bus.snapshot();
                assert_eq!(current.branches["x"].wd, wd);
                assert_eq!(current.epoch, 8);
            }
        }
    }

    #[test]
    fn replay_psi_overlay_does_not_confuse_a_new_section_with_a_new_registration() {
        let bus = SynchroBus::new();
        let mut x = PsiBranchState::new("x");
        bus.insert_branch(x.clone());
        bus.update_state(|draft| {
            draft.branches.get_mut("x").unwrap().lambda = 3.;
            x.wd += 1.;
            bus.insert_branch(x.clone());
        });
        let state = bus.snapshot();
        assert_eq!(state.branches["x"].wd, x.wd);
        assert_eq!(state.branches["x"].lambda, 3.);
    }

    #[test]
    fn replay_psi_overlay_publications_survive_callback_rollback() {
        let bus = SynchroBus::new();
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            bus.update_state(|draft| {
                draft.epoch = 7;
                bus.insert_branch(PsiBranchState::new("x"));
                Ticker::spawn(bus.clone(), 1, None).join();
                panic!("abort only the edit");
            });
        }));
        assert!(panicked.is_err());
        let state = bus.snapshot();
        assert_eq!(state.epoch, 0);
        assert!(state.branches.contains_key("x"));
        assert_eq!(state.tau, state.step);
    }

    #[test]
    fn replay_psi_metadata_does_not_restart_the_section_clock() {
        let bus = SynchroBus::new();
        bus.update_state(|s| s.step = 1.);
        let mut branch = half_turn_branch();
        branch.wd = PI / 2.;
        bus.insert_branch(branch);
        let rx = bus.subscribe();
        let mut sampler = MetaMembSampler::spawn(bus.clone(), MetaMembConfig::default());
        Ticker::spawn(bus.clone(), 2, None).join();
        bus.update_state(|s| s.epoch += 1);
        Ticker::spawn(bus.clone(), 3, None).join();
        bus.publish(SynchroEvent::Shutdown);
        sampler.join();
        let ticks: Vec<_> = rx
            .try_iter()
            .filter_map(|e| match e {
                SynchroEvent::PhaseSample {
                    sample_index, t, ..
                } => Some((sample_index, t)),
                _ => None,
            })
            .collect();
        assert_eq!(ticks, [(0, 0.), (1, 4.)]);
    }

    #[test]
    fn replay_psi_fast_window_uses_only_the_retained_count() {
        let mut config = three_sections(1.);
        config.max_ident_points = usize::MAX;
        assert_eq!(config.identification_range(), Some(0..3));
        config.samples = isize::MAX as usize;
        assert_eq!(config.identification_range(), None);
    }

    #[test]
    fn replay_psi_invalid_grid_sizes_do_not_reach_allocation() {
        let mut config = three_sections(1.);
        for (lam, wd) in [
            (0, usize::MAX),
            (usize::MAX, 0),
            (1 << (usize::BITS / 2), 1 << (usize::BITS / 2)),
        ] {
            config.circle_map.lam_bins = lam;
            config.circle_map.wd_bins = wd;
            assert_eq!(config.circle_map.checked_cell_count(), None);
            assert!(execute_multibranch(&config, &[half_turn_branch()]).is_empty());
        }
        assert_eq!(
            grid_axis(-f64::MAX, f64::MAX, 3).unwrap(),
            [-f64::MAX, 0., f64::MAX]
        );
    }

    #[test]
    fn replay_psi_single_retreat_keeps_two_drives_distinct() {
        let d = 2f64.powi(-26) + 2f64.powi(-53);
        let config = CircleLockMapConfig {
            lam_min: 1.,
            lam_bins: 1,
            wd_min: 1. - d,
            wd_max: 1.,
            wd_bins: 2,
            burn_in: 1,
            samples: 1,
            ..CircleLockMapConfig::default()
        };
        let mut branch = PsiBranchState::new("one");
        branch.omega0 = 1. - d;
        let map = config
            .heatmap("one".into(), &branch, 1. - 2f64.powi(-28))
            .unwrap();
        let mut groups = map
            .tongues
            .iter()
            .map(|t| (t.ratio_p, t.ratio_q, t.wd))
            .collect::<Vec<_>>();
        groups.sort_unstable_by_key(|r| r.0);
        assert_eq!(groups, [(0, 1, 1. - d), (1, 1, 1.)]);
    }

    #[test]
    fn replay_psi_integer_crossing_does_not_merge_two_drives() {
        let config = CircleLockMapConfig {
            lam_min: 1.,
            lam_bins: 1,
            wd_min: 5.,
            wd_max: 7.,
            wd_bins: 2,
            burn_in: 1,
            samples: 2,
            ..CircleLockMapConfig::default()
        };
        let mut branch = PsiBranchState::new("seam");
        branch.omega0 = 8.75;
        let k = std::f64::consts::TAU * (0.5 + 2f64.powi(-53));
        let map = config.heatmap("seam".into(), &branch, k).unwrap();
        let mut ratios = map
            .tongues
            .iter()
            .map(|t| (t.ratio_p, t.ratio_q, t.wd))
            .collect::<Vec<_>>();
        ratios.sort_unstable_by_key(|r| r.0);
        assert_eq!(ratios, [(0, 1, 7.), (1, 1, 5.)]);
    }

    #[test]
    fn replay_orbit_half_turn_has_no_coupling_in_finite_pass() {
        let rows = execute_multibranch(&three_sections(1.0), &[half_turn_branch()]);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].kappa_hat, 0.0);
    }

    #[test]
    fn replay_psi_history_cap_is_not_an_initial_allocation() {
        let bus = SynchroBus::new();
        let rx = bus.subscribe();
        let mut identifier = KappaIdentifier::spawn(bus.clone(), 3, usize::MAX);
        for (sample_index, phi) in [0., 0.25, 0.5].into_iter().enumerate() {
            bus.publish(SynchroEvent::PhaseSample {
                branch_id: "stream".into(),
                sample_index: sample_index as u64,
                t: sample_index as f64,
                phi,
                params: PsiBranchState::new("stream"),
            });
        }
        bus.publish(SynchroEvent::Shutdown);
        identifier.join();
        assert!(rx.try_iter().any(|e| matches!(
            e,
            SynchroEvent::KappaUpdate {
                omega_hat: 0.25,
                ..
            }
        )));
    }

    #[test]
    fn replay_psi_fast_branch_starts_at_its_own_clock() {
        let bus = SynchroBus::new();
        bus.update_state(|s| s.step = 1.);
        let rx = bus.subscribe();
        let mut sampler = MetaMembSampler::spawn(bus.clone(), MetaMembConfig::default());
        Ticker::spawn(bus.clone(), 4, None).join();
        // Install at t=4. Its first sample must not replay ticks 0..4.
        bus.insert_branch(half_turn_branch());
        Ticker::spawn(bus.clone(), 1, None).join();
        bus.publish(SynchroEvent::Shutdown);
        sampler.join();
        let seen: Vec<_> = rx
            .try_iter()
            .filter_map(|event| {
                if let SynchroEvent::PhaseSample {
                    sample_index, t, ..
                } = event
                {
                    Some((sample_index, t))
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(seen, [(0, 4.)]);
    }

    #[test]
    fn replay_psi_fast_live_first_tick_has_only_one_observation() {
        let bus = SynchroBus::new();
        bus.update_state(|s| {
            s.tau = 1.;
            s.step = 1.;
        });
        let mut branch = half_turn_branch();
        branch.wd = 2. * PI * 2f64.powi(41);
        bus.insert_branch(branch);
        let rx = bus.subscribe();
        let mut sampler = MetaMembSampler::spawn(bus.clone(), MetaMembConfig::default());
        Ticker::spawn(bus.clone(), 1, None).join();
        bus.publish(SynchroEvent::Shutdown);
        sampler.join();
        assert_eq!(
            rx.try_iter()
                .filter(|v| matches!(v, SynchroEvent::PhaseSample { .. }))
                .count(),
            1
        );
    }

    #[test]
    fn replay_psi_no_seam_coupling_in_both_samplers() {
        let mut branch = PsiBranchState::new("seam");
        branch.wd = 2. * PI;
        branch.omega0 = 2. * PI * 2f64.powi(-28);
        branch.phase0 = 2. * PI * 2f64.powi(-55);
        branch.drift_coupled = 0.;
        branch.lambda = 1e-9;
        let rows = execute_multibranch(&three_sections(1.), std::slice::from_ref(&branch));
        assert_eq!(rows.len(), 1);
        let bus = SynchroBus::new();
        bus.insert_branch(branch);
        let rx = bus.subscribe();
        let mut sampler = MetaMembSampler::spawn(bus.clone(), MetaMembConfig::default());
        let mut identifier = KappaIdentifier::spawn(bus.clone(), 3, 3);
        for index in 0..3 {
            bus.publish(SynchroEvent::Tick {
                index,
                tau: index as f64,
                step: 1.0,
            });
        }
        let result = loop {
            if let SynchroEvent::KappaUpdate {
                kappa_hat,
                omega_hat,
                ..
            } = rx.recv_timeout(Duration::from_secs(5)).unwrap()
            {
                break (kappa_hat, omega_hat);
            }
        };
        bus.publish(SynchroEvent::Shutdown);
        sampler.join();
        identifier.join();
        let expected = 2f64.powi(-28);
        assert_eq!((rows[0].kappa_hat, result), (0., (0., expected)));
    }

    #[test]
    fn replay_orbit_half_turn_has_no_coupling_in_live_pass() {
        let bus = SynchroBus::new();
        bus.insert_branch(half_turn_branch());
        let rx = bus.subscribe();
        let mut sampler = MetaMembSampler::spawn(bus.clone(), MetaMembConfig::default());
        let mut identifier = KappaIdentifier::spawn(bus.clone(), 3, 3);
        for index in 0..3 {
            bus.publish(SynchroEvent::Tick {
                index,
                tau: index as f64,
                step: 1.0,
            });
        }
        let result = loop {
            if let SynchroEvent::KappaUpdate {
                kappa_hat,
                omega_hat,
                ..
            } = rx.recv_timeout(Duration::from_secs(5)).unwrap()
            {
                break (kappa_hat, omega_hat);
            }
        };
        bus.publish(SynchroEvent::Shutdown);
        sampler.join();
        identifier.join();
        assert_eq!(result, (0.0, -0.5));
    }

    #[test]
    fn replay_psi_future_sections_are_not_samples_at_zero() {
        let step = 2.0_f64.powi(-42);
        let mut branch = PsiBranchState::new("fast");
        branch.wd = 2.0 * PI / step;
        branch.omega0 = 1.25 * branch.wd;
        branch.drift_coupled = 0.0;
        let rows = execute_multibranch(&three_sections(step), &[branch]);
        assert_eq!(rows.len(), 1);
        // Phases 0, 1/4 and 1/2 have constant signed increments.
        assert!(rows[0].kappa_hat.abs() < 1e-13);
    }

    #[test]
    fn replay_psi_zero_gain_skips_overflowing_envelope() {
        let t = PI * 2.0_f64.powi(1022);
        let mut branch = PsiBranchState::new("weak");
        branch.wd = 1.0;
        branch.omega0 = f64::MIN_POSITIVE / 2.0;
        branch.phase0 = -t;
        branch.drift_coupled = 0.0;
        let rows = execute_multibranch(&three_sections(t), &[branch]);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].kappa_hat, PI / 2.0);
    }

    #[test]
    fn replay_psi_infinite_sweep_is_not_a_perfect_lock() {
        let mut grid = three_sections(1.0).circle_map;
        grid.wd_min = f64::INFINITY;
        let map = grid
            .heatmap("bad".to_string(), &PsiBranchState::new("bad"), 1.0)
            .unwrap();
        assert!(map.dominant_tongue().is_none());
        assert_eq!(map.matrix, vec![vec![0.0]]);
    }

    #[test]
    fn sampler_can_start_while_the_caller_is_updating_state() {
        let (done, ready) = mpsc::channel();
        let worker = thread::spawn(move || {
            let bus = SynchroBus::new();
            let mut handle = None;
            bus.update_state(|state| {
                state.tau = 2.0;
                handle = Some(MetaMembSampler::spawn(
                    bus.clone(),
                    MetaMembConfig::default(),
                ));
            });
            bus.publish(SynchroEvent::Shutdown);
            handle.unwrap().join();
            done.send(()).unwrap();
        });
        ready
            .recv_timeout(Duration::from_secs(3))
            .expect("sampler startup blocked the update callback");
        worker.join().unwrap();
    }

    #[test]
    fn fast_clock_matches_every_reference_crossing() {
        // Include non-binary steps, the two tie-to-even parities and transitions
        // through exponent boundaries. A direct ceil(deadline/step) differs.
        for step in [0.01, 0.1, 0.125, 1.0 / 7.0, 0.125 + f64::EPSILON, 4.5] {
            let mut observed = 0.0;
            let mut reference: f64 = 0.0;
            for k in 0..=512 {
                let deadline = k as f64 * 2.0 * PI / 0.7;
                while reference + CROSSING_TOLERANCE < deadline {
                    reference += step;
                }
                observed = tick_at_or_after(observed, deadline, step, None).unwrap();
                assert_eq!(
                    observed.to_bits(),
                    reference.to_bits(),
                    "step={step}, k={k}"
                );
            }
        }
        // No valid crossing if the additive clock stalls before a full tick.
        assert_eq!(tick_at_or_after(0.0, 1.0, 1e-30, None), None);
    }

    #[test]
    fn finite_window_is_per_branch_even_when_a_tick_contains_many_sections() {
        let config = PsiSynchroConfig {
            step: 13.0,
            samples: 19,
            min_ident_points: 3,
            max_ident_points: 8,
            circle_map: CircleLockMapConfig {
                lam_bins: 1,
                wd_bins: 1,
                burn_in: 1,
                samples: 2,
                ..CircleLockMapConfig::default()
            },
            ..PsiSynchroConfig::default()
        };
        let a = PsiBranchState::new("a");
        let model = MetaMembModel::new(config.metamemb.clone());
        // Keep the 11..19 sampling schedule independent of the runner.
        // Generated samples and literal imports have different precision:
        // check both against the matching source rather than widening a tolerance.
        let observations: Vec<_> = (11..19)
            .map(|k| {
                let t = (k as f64 * a.poincare_period() / config.step).ceil() * config.step;
                let sample = model.observation(t, &a);
                assert_eq!(sample.turns(), model.phi_sample(t, &a));
                sample
            })
            .collect();
        let phases: Vec<_> = observations.iter().map(|p| p.turns()).collect();
        let literals: Vec<_> = phases
            .iter()
            .copied()
            .map(PhaseObservation::from_turns)
            .collect();
        assert_eq!(
            fit_observations(&literals, a.lambda).unwrap(),
            fit_phase_increments(&phases, a.lambda).unwrap()
        );
        let kappa = fit_observations(&observations, a.lambda).unwrap().kappa_hat;
        assert_eq!(config.identification_range(), Some(11..19));
        let result = run_multibranch_demo(config.clone(), vec![a.clone()]);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].kappa_hat, kappa);
        let mut b = PsiBranchState::new("b");
        b.wd = 0.25;
        let paired = run_multibranch_demo(config.clone(), vec![b, a.clone()]);
        assert_eq!(paired.len(), 2);
        assert_eq!(paired[0].kappa_hat, kappa);
        for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            let invalid = PsiSynchroConfig {
                step: bad,
                ..config.clone()
            };
            assert!(invalid.identification_range().is_none());
            assert!(run_multibranch_demo(invalid, vec![a.clone()]).is_empty());
        }
    }

    #[test]
    fn signed_lift_distinguishes_a_fixed_point_from_a_half_turn() {
        let omega = 0.72 / 0.70 - 1.0;
        let config = CircleLockMapConfig::default();
        let cell = config.measure(omega, 1.1180715553605467).unwrap();
        let (rho, p, q, error) = (cell.rotation, cell.ratio_p, cell.ratio_q, cell.error);
        assert_eq!((p, q), (0, 1), "rotation={rho}, error={error}");
        assert!(rho.abs() < 1e-14);
        assert!(cell.strength > 1e5);
        for (rate, expected) in [(0.5, 0.5), (-0.25, 0.75), (0.75, 0.75), (1.25, 0.25)] {
            let point = config.measure(rate, 0.0).unwrap();
            assert_eq!(point.mean_turns, rate);
            assert_eq!(point.rotation, expected);
        }
    }

    #[test]
    fn replay_psi_opposite_sides_of_an_integer_have_distinct_tongues() {
        let config = CircleLockMapConfig {
            lam_min: 0.75 + 2f64.powi(-53),
            lam_bins: 1,
            wd_min: 8.,
            wd_max: 56.,
            wd_bins: 2,
            burn_in: 1,
            samples: 1,
            ..CircleLockMapConfig::default()
        };
        let mut branch = PsiBranchState::new("boundary");
        branch.omega0 = 14.;
        let map = config
            .heatmap("boundary".into(), &branch, -std::f64::consts::TAU)
            .unwrap();
        assert_eq!(map.tongues.len(), 2, "{:?}", map.tongues);
        let mut ratios = map
            .tongues
            .iter()
            .map(|t| (t.ratio_p, t.ratio_q))
            .collect::<Vec<_>>();
        ratios.sort_unstable();
        assert_eq!(ratios, [(0, 1), (1, 1)]);
    }

    #[test]
    fn replay_psi_translated_drives_share_one_tongue() {
        let config = CircleLockMapConfig {
            lam_min: 1.,
            lam_bins: 1,
            wd_min: 1.,
            wd_max: 5.,
            wd_bins: 2,
            burn_in: 1,
            samples: 1,
            ..CircleLockMapConfig::default()
        };
        let mut branch = PsiBranchState::new("translated");
        branch.omega0 = 1.25;
        let k = std::f64::consts::TAU * (0.25 + 2f64.powi(-53));
        let map = config.heatmap("translated".into(), &branch, k).unwrap();
        assert_eq!(map.wd_grid, vec![1., 5.]);
        assert_eq!(map.tongues.len(), 1, "{:?}", map.tongues);
        let dominant = map.dominant_tongue().unwrap();
        assert_eq!((dominant.ratio_p, dominant.ratio_q), (1, 1));
        assert_eq!(dominant.wd, 1.);
        assert_eq!(dominant.strength, 2. * dominant.peak_strength);
    }

    #[test]
    fn live_map_uses_the_same_rotation_as_the_single_cell() {
        let bus = SynchroBus::new();
        let config = CircleLockMapConfig {
            lam_min: 1.0,
            lam_bins: 1,
            wd_min: 0.7,
            wd_bins: 1,
            ..CircleLockMapConfig::default()
        };
        let kappa_hat = 1.1180715553605467;
        let expected = config.measure(0.72 / 0.70 - 1.0, kappa_hat).unwrap();
        let rx = bus.subscribe();
        let mut map = CircleLockMap::spawn(bus.clone(), config);
        bus.publish(SynchroEvent::KappaUpdate {
            branch_id: "a".into(),
            params: PsiBranchState::new("a"),
            omega_hat: 0.0,
            k_hat: kappa_hat,
            kappa_hat,
            rmse: 0.0,
        });
        bus.publish(SynchroEvent::Shutdown);
        map.join();
        let heatmap = rx
            .try_iter()
            .find_map(|event| match event {
                SynchroEvent::HeatmapUpdate(value) => Some(value),
                _ => None,
            })
            .unwrap();
        let tongue = heatmap.dominant_tongue().unwrap();
        assert_eq!((tongue.ratio_p, tongue.ratio_q), (0, 1));
        assert_eq!(tongue.rotation, expected.rotation);
        assert_eq!(tongue.peak_strength, expected.strength);
    }

    fn observer_lock() -> std::sync::MutexGuard<'static, ()> {
        crate::test_global_state_lock()
    }

    #[test]
    fn publish_recovers_after_subscriber_registry_poison() {
        let bus = SynchroBus::new();
        let receiver = bus.subscribe();
        let poisoned = catch_unwind(AssertUnwindSafe(|| {
            let _guard = bus.subscribers.lock().unwrap();
            panic!("poison subscriber registry");
        }));
        assert!(poisoned.is_err());
        assert!(bus.subscribers.is_poisoned());

        bus.publish(SynchroEvent::Shutdown);

        assert!(matches!(
            receiver.recv_timeout(Duration::from_secs(1)),
            Ok(SynchroEvent::Shutdown)
        ));
        assert!(!bus.subscribers.is_poisoned());
    }

    #[test]
    fn update_state_rolls_back_after_callback_panic() {
        let bus = SynchroBus::new();
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            bus.update_state(|state| {
                state.epoch = 99;
                panic!("abort synchronization state update");
            });
        }));
        assert!(panicked.is_err());
        assert!(!bus.edits.is_poisoned());
        assert_eq!(bus.snapshot().epoch, 0);

        bus.update_state(|state| state.epoch = 7);

        assert_eq!(bus.snapshot().epoch, 7);
    }

    #[test]
    fn state_recovers_after_external_lock_poison() {
        let bus = SynchroBus::new();
        let poisoned = catch_unwind(AssertUnwindSafe(|| {
            let _guard = bus.edits.lock().unwrap();
            panic!("poison synchronization state");
        }));
        assert!(poisoned.is_err());
        assert!(bus.edits.is_poisoned());

        bus.update_state(|state| state.epoch = 7);

        assert_eq!(bus.snapshot().epoch, 7);
        assert!(!bus.edits.is_poisoned());
    }

    #[test]
    fn publish_delivers_outside_subscriber_registry_lock() {
        let bus = SynchroBus::new();
        let _receiver = bus.subscribe();
        let mut delivered = false;

        bus.publish_with(SynchroEvent::Shutdown, |_, _| {
            assert!(
                bus.subscribers.try_lock().is_ok(),
                "subscriber delivery ran while the registry was locked"
            );
            delivered = true;
            true
        });

        assert!(delivered);
    }

    #[test]
    fn publish_delivery_panic_does_not_poison_registry() {
        let bus = SynchroBus::new();
        let receiver = bus.subscribe();
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            bus.publish_with(SynchroEvent::Shutdown, |_, _| {
                panic!("subscriber delivery panicked")
            });
        }));
        assert!(panicked.is_err());
        assert!(!bus.subscribers.is_poisoned());

        bus.publish(SynchroEvent::Shutdown);

        assert!(matches!(
            receiver.recv_timeout(Duration::from_secs(1)),
            Ok(SynchroEvent::Shutdown)
        ));
    }

    #[test]
    fn publish_prunes_disconnected_subscribers_by_identity() {
        let bus = SynchroBus::new();
        let disconnected = bus.subscribe();
        let receiver = bus.subscribe();
        drop(disconnected);

        bus.publish(SynchroEvent::Shutdown);

        assert!(matches!(
            receiver.recv_timeout(Duration::from_secs(1)),
            Ok(SynchroEvent::Shutdown)
        ));
        assert_eq!(lock_recover(&bus.subscribers).len(), 1);
    }

    #[test]
    fn heatmap_analysis_emits_backend_meta() {
        let _lock = observer_lock();
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let previous = st_tensor::set_thread_meta_observer(Some(Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push((event.op_name, event.data.clone()));
        })));

        let heatmap = HeatmapResult {
            branch_id: "psi-test".to_string(),
            gamma: 1.3,
            kappa_hat: 0.2,
            lam_grid: vec![0.0, 1.0, 2.0],
            wd_grid: vec![0.5, 1.0],
            matrix: vec![vec![1.0, 0.5], vec![0.2, 0.3], vec![0.7, 0.1]],
            tongues: Vec::new(),
        };
        let analytics = heatmap.analyse().expect("heatmap analytics");
        st_tensor::set_thread_meta_observer(previous);

        assert!(analytics.total_energy > 0.0);
        assert!(analytics.leading_norm > 0.0);
        assert!(analytics.trailing_norm > 0.0);
        let events = events.lock().unwrap();
        let meta = events
            .iter()
            .find(|(op_name, data)| {
                *op_name == "psi_heatmap_distribution" && data["branch_id"] == "psi-test"
            })
            .expect("psi_heatmap_distribution metadata event");
        assert_eq!(meta.1["backend"], "summary_cpu");
        assert_eq!(meta.1["requested_backend"], "host");
        assert_eq!(meta.1["kind"], "psi_synchro_heatmap_distribution");
        assert_eq!(meta.1["lam_bins"], 3);
        assert_eq!(meta.1["wd_bins"], 2);
        assert!(meta.1["total_energy"].as_f64().unwrap_or(0.0) > 0.0);
        assert!((meta.1["distribution_sum"].as_f64().unwrap_or(0.0) - 1.0).abs() < 1e-6);
        assert!(meta.1["peak_ratio"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(meta.1["entropy"].as_f64().unwrap_or(0.0) >= 0.0);
    }
}

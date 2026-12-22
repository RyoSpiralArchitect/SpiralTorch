//! Guard one proposed external role displacement on multiple frozen prefix pairs.
use super::paired_step::margin_change;
use super::*;

pub const MAX_PAIRED_ROLE_BANK_PAIRS: usize = 64;

/// Oppositely oriented token contrast on two prepared prefixes.
#[derive(Clone, Copy)]
pub struct CausalLmRoleBankPair<'a> {
    pub first: &'a NativeCausalLmKeyedReadout,
    pub second: &'a NativeCausalLmKeyedReadout,
    /// Preferred token for each prefix, used as the rival on the other prefix.
    pub tokens: [usize; 2],
}

/// One call, one shared cue and operating point. Do not equate independently
/// prepared prefixes or different token orderings, even on the same model.
pub(super) struct BankLayout<'a> {
    pub(super) distinct: Vec<CausalLmRoleBankPair<'a>>,
    pub(super) slots: Vec<usize>,
}

impl<'a> BankLayout<'a> {
    pub(super) fn new(pairs: &[CausalLmRoleBankPair<'a>]) -> Self {
        // At most 64 entries. First occurrence order keeps pack warm-up unchanged.
        let mut distinct: Vec<CausalLmRoleBankPair<'a>> = Vec::with_capacity(pairs.len());
        let mut slots = Vec::with_capacity(pairs.len());
        for &pair in pairs {
            let old = distinct.iter().position(|p| {
                p.tokens == pair.tokens
                    && std::ptr::eq(p.first, pair.first)
                    && std::ptr::eq(p.second, pair.second)
            });
            slots.push(old.unwrap_or_else(|| {
                distinct.push(pair);
                distinct.len() - 1
            }));
        }
        Self { distinct, slots }
    }

    pub(super) fn restore_checks(&self, checks: &mut Vec<CausalLmPairedRoleBankCheck>) {
        debug_assert_eq!(checks.len(), self.distinct.len());
        if self.slots.len() != checks.len() {
            *checks = self
                .slots
                .iter()
                .enumerate()
                .map(|(pair_index, &slot)| CausalLmPairedRoleBankCheck {
                    pair_index,
                    ..checks[slot]
                })
                .collect();
        }
    }
}

impl<'a> CausalLmRoleBankPair<'a> {
    /// Check size, primary index, runtime, selectors and token contrasts without
    /// evaluating logits. Builders can validate a bank before retaining readouts.
    pub fn validate_bank(pairs: &[Self], primary_index: usize) -> CausalLmResult<()> {
        Self::validate_bank_with_route_policy(
            pairs,
            primary_index,
            CausalLmBoundRoleRoutePolicy::BankWide,
        )
    }

    /// Pair-local selectors may differ between pairs, never within one pair.
    pub fn validate_bank_with_route_policy(
        pairs: &[Self],
        primary_index: usize,
        policy: CausalLmBoundRoleRoutePolicy,
    ) -> CausalLmResult<()> {
        super::route_bank::validate_role_routes(pairs, primary_index, policy)
    }

    pub(super) fn lanes(self) -> [(&'a NativeCausalLmKeyedReadout, [usize; 2]); 2] {
        [
            (self.first, self.tokens),
            (self.second, [self.tokens[1], self.tokens[0]]),
        ]
    }

    pub(super) fn logits(
        self,
        shared: &[f32],
        role: &[f32],
        gain: f32,
        site: CausalLmRoleSite,
    ) -> CausalLmResult<[[f64; 2]; 2]> {
        let [(a, first), (b, second)] = self.lanes();
        Ok([
            a.role_margin_logits(shared, role, first, gain, site)?,
            b.role_margin_logits(shared, role, second, gain, site)?,
        ])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmPairedRoleBankStatus {
    Accepted,
    PrimaryRefused,
    BankWouldRegress,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct CausalLmPairedRoleBankCheck {
    pub pair_index: usize,
    pub tokens: [usize; 2],
    /// Each row is [preferred, rival], widened losslessly from f32.
    pub before_logits: [[f64; 2]; 2],
    pub trial_logits: Option<[[f64; 2]; 2]>,
    pub margin_gains: Option<[f64; 2]>,
}

impl CausalLmPairedRoleBankCheck {
    pub(super) fn observe_trial(&mut self, logits: [[f64; 2]; 2]) -> [f64; 2] {
        let gains = std::array::from_fn(|i| margin_change(self.before_logits[i], logits[i]));
        self.trial_logits = Some(logits);
        self.margin_gains = Some(gains);
        gains
    }
}

#[derive(Debug, Serialize)]
pub struct CausalLmPairedRoleBankStep {
    pub schema: &'static str,
    pub site: CausalLmRoleSite,
    pub direction: CausalLmPairedRoleDirection,
    pub gain: f64,
    pub pair_count: usize,
    pub primary_index: usize,
    pub primary_status: CausalLmPairedRoleStepStatus,
    pub status: CausalLmPairedRoleBankStatus,
    pub max_distance: f64,
    /// Actual stored-vector distance of the primary trial, including on veto.
    pub trial_distance: f64,
    /// Input order if the primary accepted; otherwise only the primary check.
    pub checks: Vec<CausalLmPairedRoleBankCheck>,
    /// Candidate only when accepted by the entire bank, otherwise the origin.
    #[serde(serialize_with = "super::paired_step::serialize_role")]
    pub next_role: Vec<f32>,
}

/// Check the bank size and primary index before importing any caller-owned handles.
pub fn admit_paired_role_bank(pair_count: usize, primary_index: usize) -> CausalLmResult<()> {
    if !(1..=MAX_PAIRED_ROLE_BANK_PAIRS).contains(&pair_count) {
        return Err(
            format!("paired role bank requires 1 to {MAX_PAIRED_ROLE_BANK_PAIRS} pairs").into(),
        );
    }
    if primary_index >= pair_count {
        return Err("primary pair index is outside the paired role bank".into());
    }
    Ok(())
}

/// Let the primary pair propose one step; apply it only if neither margin
/// falls on any supplied pair. No decoder replay, weight mutation, or search.
/// The guarantee applies only to these prefixes, tokens, gain and placement.
pub fn propose_paired_role_bank_step(
    pairs: &[CausalLmRoleBankPair<'_>],
    primary_index: usize,
    shared: &[f32],
    role: &[f32],
    options: CausalLmPairedRoleStepOptions,
) -> CausalLmResult<CausalLmPairedRoleBankStep> {
    propose_paired_role_bank_step_with_route_policy(
        pairs,
        primary_index,
        shared,
        role,
        options,
        CausalLmBoundRoleRoutePolicy::BankWide,
    )
}

/// As in [`propose_paired_role_bank_step`], with explicit selector scope.
/// Every guard scores the same trial through its own frozen route.
pub fn propose_paired_role_bank_step_with_route_policy(
    pairs: &[CausalLmRoleBankPair<'_>],
    primary_index: usize,
    shared: &[f32],
    role: &[f32],
    options: CausalLmPairedRoleStepOptions,
    policy: CausalLmBoundRoleRoutePolicy,
) -> CausalLmResult<CausalLmPairedRoleBankStep> {
    CausalLmRoleBankPair::validate_bank_with_route_policy(pairs, primary_index, policy)?;
    let primary = pairs[primary_index];
    let step = primary.first.propose_paired_role_step(
        primary.second,
        shared,
        role,
        primary.tokens,
        options,
    )?;
    let primary_check = CausalLmPairedRoleBankCheck {
        pair_index: primary_index,
        tokens: step.tokens,
        before_logits: step.before_logits,
        trial_logits: step.trial_logits,
        margin_gains: step.margin_gains,
    };
    let mut report = CausalLmPairedRoleBankStep {
        schema: "spiraltorch.paired_role_bank_step.v1",
        site: options.site,
        direction: options.direction,
        gain: f64::from(options.gain),
        pair_count: pairs.len(),
        primary_index,
        primary_status: step.status,
        status: CausalLmPairedRoleBankStatus::PrimaryRefused,
        max_distance: step.max_distance,
        trial_distance: step.trial_distance,
        checks: Vec::new(),
        next_role: step.next_role,
    };
    if step.status != CausalLmPairedRoleStepStatus::Accepted {
        report.checks.push(primary_check);
        return Ok(report);
    }
    report.status = CausalLmPairedRoleBankStatus::Accepted;
    let layout = BankLayout::new(pairs);
    report.checks.reserve_exact(layout.distinct.len());
    for (pair_index, pair) in layout.distinct.iter().enumerate() {
        if pair_index == layout.slots[primary_index] {
            report.checks.push(primary_check);
            continue;
        }
        let before_logits = pair.logits(shared, role, options.gain, options.site)?;
        let mut check = CausalLmPairedRoleBankCheck {
            pair_index,
            tokens: pair.tokens,
            before_logits,
            trial_logits: None,
            margin_gains: None,
        };
        let trial = pair.logits(shared, &report.next_role, options.gain, options.site)?;
        let gains = check.observe_trial(trial);
        if gains.iter().any(|&g| g < 0.) {
            report.status = CausalLmPairedRoleBankStatus::BankWouldRegress;
        }
        report.checks.push(check);
    }
    layout.restore_checks(&mut report.checks);
    if report.status == CausalLmPairedRoleBankStatus::BankWouldRegress {
        report.next_role.copy_from_slice(role);
    }
    Ok(report)
}

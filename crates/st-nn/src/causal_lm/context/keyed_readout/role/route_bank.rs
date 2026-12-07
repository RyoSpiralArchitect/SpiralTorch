//! Control which immutable cue routes may share one guarded role matrix.
use super::{
    admit_paired_role_bank, paired_token_gap, CausalLmPairedGapObjective, CausalLmRoleBankPair,
};
use crate::causal_lm::CausalLmResult;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmBoundRoleRoutePolicy {
    /// All lanes use the same marker selector, as in ordinary paired banks.
    #[default]
    BankWide,
    /// The lanes in each pair agree on their selector, but pairs may differ.
    /// Every lane still uses the same model, intervention slot and arithmetic.
    PairLocal,
}

impl CausalLmBoundRoleRoutePolicy {
    pub fn from_name(name: &str) -> CausalLmResult<Self> {
        match name {
            "bank_wide" => Ok(Self::BankWide),
            "pair_local" => Ok(Self::PairLocal),
            _ => Err("bound role route policy must be bank_wide or pair_local".into()),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BankWide => "bank_wide",
            Self::PairLocal => "pair_local",
        }
    }
}

pub(super) fn validate_role_routes(
    pairs: &[CausalLmRoleBankPair<'_>],
    primary_index: usize,
    policy: CausalLmBoundRoleRoutePolicy,
) -> CausalLmResult<()> {
    admit_paired_role_bank(pairs.len(), primary_index)?;
    let primary = pairs[primary_index].first;
    for pair in pairs {
        match policy {
            CausalLmBoundRoleRoutePolicy::BankWide => {
                primary.matched_role_scales(pair.first)?;
                primary.matched_role_scales(pair.second)?;
            }
            CausalLmBoundRoleRoutePolicy::PairLocal => {
                if !primary.has_same_role_runtime(pair.first) {
                    return Err("pair-local role cues require the same model, site and readout arithmetic across pairs".into());
                }
                pair.first.matched_role_scales(pair.second)?;
            }
        }
        paired_token_gap::validate(
            primary.model.config.vocabulary,
            pair.tokens,
            CausalLmPairedGapObjective::Rank,
        )?;
    }
    Ok(())
}

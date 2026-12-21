//! Probe scheduling only: each side must be measured on the actual stored candidate.
use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CausalLmSuffixMassSearch {
    /// Original three-point guard and v7 receipt.
    Fixed,
    /// Bisect a measured change of mass-feasibility, in either orientation.
    Bracket,
    /// Equal-cap control, independent of interior measurements.
    Grid,
}
impl CausalLmSuffixMassSearch {
    pub fn from_name(s: &str) -> CausalLmResult<Self> {
        match s {
            "fixed" => Ok(Self::Fixed),
            "bracket" => Ok(Self::Bracket),
            "grid" => Ok(Self::Grid),
            _ => Err("unknown value-set mass search (fixed, bracket, grid)".into()),
        }
    }
}
#[derive(Clone, Copy, Debug, Serialize)]
pub struct CausalLmSuffixMassVisit {
    pub tick: u8,
    /// Index into the parent guard's unique, measured f32 probes. May repeat.
    pub probe: usize,
    pub mass_safe: bool,
}
#[derive(Debug, Serialize)]
pub struct CausalLmSuffixMassSearchReport {
    pub policy: CausalLmSuffixMassSearch,
    pub tick_denominator: u8,
    pub extra_limit: u8,
    pub stop: &'static str,
    pub visits: Vec<CausalLmSuffixMassVisit>,
}
impl CausalLmSuffixMassSearchReport {
    pub(super) const DEN: u8 = 16;
    const LIMIT: u8 = 4;
    pub(super) fn new(policy: CausalLmSuffixMassSearch) -> Self {
        Self {
            policy,
            tick_denominator: Self::DEN,
            extra_limit: Self::LIMIT,
            stop: "no_direction",
            visits: Vec::new(),
        }
    }
    pub(super) fn measure(
        &mut self,
        left: (usize, bool),
        right: (usize, bool),
        mut evaluate: impl FnMut(u8) -> CausalLmResult<(usize, bool)>,
    ) -> CausalLmResult<()> {
        let visit = |tick, (probe, mass_safe)| CausalLmSuffixMassVisit {
            tick,
            probe,
            mass_safe,
        };
        self.visits
            .extend([visit(0, left), visit(Self::DEN, right)]);
        if left.1 == right.1 {
            self.stop = "same_mass_side";
            return Ok(());
        }
        let (mut lo, mut hi) = (0, Self::DEN);
        for i in 0..Self::LIMIT {
            let tick = match self.policy {
                CausalLmSuffixMassSearch::Bracket => lo + (hi - lo) / 2,
                CausalLmSuffixMassSearch::Grid => 2 + 4 * i,
                CausalLmSuffixMassSearch::Fixed => return Err("fixed guard cannot refine".into()),
            };
            let observation = evaluate(tick)?;
            self.visits.push(visit(tick, observation));
            if self.policy == CausalLmSuffixMassSearch::Bracket {
                if observation.1 == left.1 {
                    lo = tick
                } else {
                    hi = tick
                }
            }
        }
        self.stop = "probe_limit";
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn brackets_the_observed_sides_in_both_orientations_without_seeing_hidden_points() {
        for flip in [false, true] {
            let mut r = CausalLmSuffixMassSearchReport::new(CausalLmSuffixMassSearch::Bracket);
            r.measure((0, flip), (1, !flip), |t| {
                Ok((usize::from(t), (t >= 3) ^ flip))
            })
            .unwrap();
            assert_eq!(
                r.visits.iter().map(|v| v.tick).collect::<Vec<_>>(),
                [0, 16, 8, 4, 2, 3]
            );
            assert_eq!(r.stop, "probe_limit");
        }
        let mut r = CausalLmSuffixMassSearchReport::new(CausalLmSuffixMassSearch::Bracket);
        r.measure((0, true), (0, true), |_| {
            panic!("must not search for a hidden pocket")
        })
        .unwrap();
        assert_eq!(r.stop, "same_mass_side");
        assert_eq!(r.visits.len(), 2);
    }
    #[test]
    fn grid_is_measured_once_per_tick_and_reuse_keeps_the_reference_to_the_actual_probe() {
        let mut r = CausalLmSuffixMassSearchReport::new(CausalLmSuffixMassSearch::Grid);
        r.measure((0, false), (1, true), |t| Ok((usize::from(t >= 6), t >= 6)))
            .unwrap();
        assert_eq!(
            r.visits.iter().map(|v| v.tick).collect::<Vec<_>>(),
            [0, 16, 2, 6, 10, 14]
        );
        assert_eq!(
            r.visits.iter().map(|v| v.probe).collect::<Vec<_>>(),
            [0, 1, 0, 1, 1, 1]
        );
        assert!(CausalLmSuffixMassSearch::from_name("automatic").is_err());
    }
    #[test]
    fn an_observation_error_is_never_retried_or_promoted_to_a_side() {
        let mut r = CausalLmSuffixMassSearchReport::new(CausalLmSuffixMassSearch::Bracket);
        let mut calls = 0;
        assert!(r
            .measure((0, false), (1, true), |_| {
                calls += 1;
                Err("measurement failed".into())
            })
            .is_err());
        assert_eq!(calls, 1);
        assert_eq!(r.visits.len(), 2);
    }
}

//! Train omission as a set before asking whether it has exactly one member.
use super::*;
use residual::Observed;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Supervision {
    pub(super) eligible_ids: Vec<Vec<usize>>,
    pub(super) equivalences: Vec<[usize; 2]>,
}
pub(super) struct Targets {
    pub(super) eligible: Vec<[bool; 3]>,
    pub(super) anchors: Vec<[usize; 3]>, // modified case, candidate, field
    zero: usize,
    multiple: usize,
}
impl Supervision {
    pub(super) fn admit(&self, n: usize) -> CausalLmResult<()> {
        if self.eligible_ids.len() != n
            || self.eligible_ids.iter().any(|ids| ids.len() > 3)
            || self.equivalences.len() > n / 2
        {
            return Err("invalid scope set supervision size".into());
        }
        let mut seen = vec![false; n];
        for pair in &self.equivalences {
            for &i in pair {
                if i >= n || std::mem::replace(&mut seen[i], true) {
                    return Err("invalid or reused equivalence row".into());
                }
            }
        }
        Ok(())
    }
    pub(super) fn resolve(&self, cases: &[Observed<'_>]) -> CausalLmResult<Targets> {
        let mut eligible = Vec::with_capacity(cases.len());
        let (mut zero, mut multiple) = (0, 0);
        for (r, ids) in cases.iter().zip(&self.eligible_ids) {
            let mut row = [false; 3];
            for &id in ids {
                let ix = r
                    .keys
                    .iter()
                    .position(|v| v.id == id)
                    .ok_or("eligibility label is not a shared key")?;
                if std::mem::replace(&mut row[ix], true) {
                    return Err("duplicate eligibility label".into());
                }
            }
            if (ids.len() == 1 && r.y != row.iter().position(|v| *v).unwrap())
                || (ids.len() != 1 && r.y != 3)
            {
                return Err("eligibility set contradicts the unique-omission target".into());
            }
            zero += usize::from(ids.is_empty());
            multiple += usize::from(ids.len() > 1);
            eligible.push(row);
        }
        if zero == 0 || multiple == 0 {
            return Err("scope set fitting needs both empty and ambiguous examples".into());
        }
        let mut anchors = Vec::new();
        for &[i, j] in &self.equivalences {
            let (c, side) = bare_counterpart(&cases[i], &cases[j]).ok_or(
                "equivalence must remove exactly one local modifier and preserve all other fields",
            )?;
            if eligible[i] != eligible[j] {
                return Err("equivalence changes the eligible key set".into());
            }
            anchors.push([i, c, side]);
        }
        Ok(Targets {
            eligible,
            anchors,
            zero,
            multiple,
        })
    }
}

fn bare_counterpart(a: &Observed<'_>, b: &Observed<'_>) -> Option<(usize, usize)> {
    let names = a.keys.map(|v| v.id);
    let preamble = |r: &Observed<'_>| r.complete_prefix.len() - r.prefix.len() - 1;
    if names != b.keys.map(|v| v.id)
        || a.complete_prefix[..preamble(a)] != b.complete_prefix[..preamble(b)]
    {
        return None;
    }
    let aa = a.fields();
    let bb = b.fields();
    for side in 0..2 {
        let (x, y) = (aa[side], bb[side]);
        if aa[1 - side] != bb[1 - side] || x.len() != y.len() + 1 {
            continue;
        }
        for c in 0..3 {
            let (at, bt) = (a.keys[c].offsets[side], b.keys[c].offsets[side]);
            let start = context_features::local_start(x, at, names);
            if at == start + 2
                && bt == context_features::local_start(y, bt, names) + 1
                && at == bt + 1
                && x[..start] == y[..start]
                && x[start + 1..] == y[start..]
            {
                return Some((c, side));
            }
        }
    }
    None
}

#[derive(Serialize, Deserialize, Clone, Copy, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Admission {
    Singleton,
    GapOnly,
}
impl Admission {
    fn name(self) -> &'static str {
        match self {
            Self::Singleton => "singleton",
            Self::GapOnly => "gap_only",
        }
    }
}
#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct Stored {
    admission: Admission,
    zero: usize,
    multiple: usize,
    equivalences: usize,
    // Each metric has initial/final values, each f64 in two JSON-safe u32 limbs.
    bce_bits: [[u32; 2]; 2],
    anchor_mse_bits: [[u32; 2]; 2],
}
fn pack(x: f64) -> [u32; 2] {
    let bits = x.to_bits();
    [bits as u32, (bits >> 32) as u32]
}
fn unpack([a, b]: [u32; 2]) -> f64 {
    f64::from_bits(u64::from(a) | (u64::from(b) << 32))
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CausalLmSpanEligibilityReport {
    pub admission: &'static str,
    pub empty_sets: usize,
    pub multiple_sets: usize,
    pub equivalences: usize,
    pub initial_mean_bce: f64,
    pub final_mean_bce: f64,
    /// Absent when the fit contained no equivalence pairs; a measured zero is distinct.
    pub initial_anchor_mse: Option<f64>,
    pub final_anchor_mse: Option<f64>,
}
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CausalLmSpanEligibilityDecision {
    pub admission: &'static str,
    pub scoped: bool,
    pub nonnegative: [bool; 3],
    pub vetoed: bool,
}
impl Stored {
    pub(super) fn gap_only(&self) -> bool {
        self.admission == Admission::GapOnly
    }
    pub(super) fn new(targets: &Targets, initial: [f64; 2], last: [f64; 2]) -> Self {
        Self {
            admission: Admission::Singleton,
            zero: targets.zero,
            multiple: targets.multiple,
            equivalences: targets.anchors.len(),
            bce_bits: [initial[0], last[0]].map(pack),
            anchor_mse_bits: [initial[1], last[1]].map(pack),
        }
    }
    pub(super) fn valid(&self, r: &CausalLmSpanKeyFitReport) -> bool {
        self.zero > 0
            && self.multiple > 0
            && self.zero.checked_add(self.multiple) == Some(r.null_cases)
            && self.equivalences <= r.cases / 2
            && self.bce_bits.iter().chain(&self.anchor_mse_bits).all(|v| {
                let x = unpack(*v);
                x.is_finite() && x >= 0.
            })
            && (self.equivalences > 0 || self.anchor_mse_bits.iter().all(|v| unpack(*v) == 0.))
    }
    fn report(&self) -> CausalLmSpanEligibilityReport {
        let [initial_mean_bce, final_mean_bce] = self.bce_bits.map(unpack);
        let [initial_anchor_mse, final_anchor_mse] = self.anchor_mse_bits.map(unpack);
        CausalLmSpanEligibilityReport {
            admission: self.admission.name(),
            empty_sets: self.zero,
            multiple_sets: self.multiple,
            equivalences: self.equivalences,
            initial_mean_bce,
            final_mean_bce,
            initial_anchor_mse: (self.equivalences != 0).then_some(initial_anchor_mse),
            final_anchor_mse: (self.equivalences != 0).then_some(final_anchor_mse),
        }
    }
    pub(super) fn decision(
        &self,
        scores: [f64; 3],
        scoped: bool,
        passed_gap: bool,
    ) -> CausalLmSpanEligibilityDecision {
        let nonnegative = scores.map(|z| z >= 0.);
        let vetoed = self.admission == Admission::Singleton
            && scoped
            && passed_gap
            && nonnegative.iter().filter(|v| **v).count() != 1;
        CausalLmSpanEligibilityDecision {
            admission: self.admission.name(),
            scoped,
            nonnegative,
            vetoed,
        }
    }
}
impl NativeCausalLmSpanKeySelector {
    pub fn eligibility_report(&self) -> Option<CausalLmSpanEligibilityReport> {
        self.wire.set.as_ref().map(Stored::report)
    }
    /// Return a separately pinned serving policy without refitting or changing any weight.
    pub fn with_scope_admission(&self, policy: &str) -> CausalLmResult<Self> {
        if self.wire.transfer.is_some() || self.wire.admission.is_some() {
            return Err("set scope admission on the source before composing".into());
        }
        let mut w = self.wire.clone();
        let s = w
            .set
            .as_mut()
            .ok_or("scope admission requires a set-supervised selector")?;
        s.admission = match policy {
            "singleton" => Admission::Singleton,
            "gap_only" => Admission::GapOnly,
            _ => return Err("unknown scope set admission".into()),
        };
        Self::new(w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn binary_set_and_affirmative_penalty_match_central_differences() {
        let mut t = Table::new(2, Feature::LocalScopeEffect);
        t.rows = vec![vec![0., 0.], vec![1., -0.35], vec![-0.5, 0.75]];
        let c = [
            fit::Example {
                lexical: [0.25, 1., -0.2],
                m: [[1, 0], [2, 2], [0, 0]],
                y: 0,
            },
            fit::Example {
                lexical: [0.25, 1., -0.2],
                m: [[2, 0], [1, 2], [0, 0]],
                y: 1,
            },
            fit::Example {
                lexical: [0.25, 1., -0.2],
                m: [[1, 0], [2, 0], [0, 2]],
                y: 3,
            },
            fit::Example {
                lexical: [0.25, 1., -0.2],
                m: [[2, 0], [0, 2], [0, 1]],
                y: 3,
            },
        ];
        let y = Targets {
            eligible: vec![
                [true, false, false],
                [false, true, false],
                [true, true, false],
                [false; 3],
            ],
            anchors: vec![[0, 0, 0], [3, 2, 1]],
            zero: 1,
            multiple: 1,
        };
        let w = [0.3, -0.4, 0.8, 0.2];
        let pass = |v: &[f64]| {
            fit::full_gradient(
                &t,
                &c,
                Mode::Both,
                v,
                0.,
                &[[0, 1]],
                residual::Objective::Aligned,
                Some(&y),
            )
        };
        let g = pass(&w).grad;
        for i in 0..4 {
            let at = |z| {
                let mut w = w;
                w[i] += z;
                let p = pass(&w);
                p.bce + p.pair + 0.5 * p.anchor_mse
            };
            assert!(((at(1e-5) - at(-1e-5)) / 2e-5 - g[i]).abs() < 1e-8);
        }
        let s = Stored::new(&y, [0.4, 0.], [0.3, 0.2]);
        // A continuation regularizes the whole modified-minus-bare lane, not just its new delta.
        let offsets = [[0., 0.], [0.7, 0.3], [-0.4, 0.1]];
        let anchored = |v: &[f64]| {
            fit::grouped_gradient(
                &t,
                &c,
                Mode::Both,
                v,
                0.,
                &[],
                residual::Objective::None,
                Some(&y),
                &[],
                &fit::Auxiliary {
                    anchor_lanes: Some(&offsets),
                    ..Default::default()
                },
            )
        };
        let g = anchored(&w).grad;
        for i in 0..4 {
            let loss = |dx| {
                let mut v = w;
                v[i] += dx;
                let p = anchored(&v);
                p.bce + p.anchor_mse * 0.5
            };
            assert!(((loss(1e-5) - loss(-1e-5)) / 2e-5 - g[i]).abs() < 1e-8);
        }
        assert_eq!(s.report().initial_anchor_mse, Some(0.));
        assert_eq!(s.report().final_anchor_mse, Some(0.2));
        let mut no_pairs = y;
        no_pairs.anchors.clear();
        let missing = Stored::new(&no_pairs, [0.4, 0.], [0.3, 0.]).report();
        assert!(missing.initial_anchor_mse.is_none() && missing.final_anchor_mse.is_none());
        assert!(s.decision([2., 0., -2.], true, true).vetoed);
        assert!(!s.decision([2., 0., -2.], false, true).vetoed);
        assert!(!s.decision([2., -0.1, -2.], true, true).vetoed);
        assert!(!s.decision([2., 0., -2.], true, false).vetoed);
    }
}

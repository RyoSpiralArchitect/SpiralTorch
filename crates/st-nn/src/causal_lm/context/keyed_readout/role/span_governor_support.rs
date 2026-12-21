//! Scoped support fitted on the exact frozen coordinates used for serving.
use super::*;
#[path = "span_polarity_control.rs"]
mod control;
#[path = "span_support_segment.rs"]
mod segment;
#[path = "span_signed_carrier.rs"]
mod signed;

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum Combine {
    PairedMargin,
    FieldSignedCarrier,
}

const MAX_UNITS: usize = 16;
const MAX_COORDS: usize = 32_768;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Field {
    Prefix,
    Header,
}
impl Field {
    fn index(self) -> usize {
        self as usize
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Example {
    field: Field,
    governor: usize,
    rival: usize,
    case: fit::Case,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    gap: f64,
    max_shift: f64,
    #[serde(default)]
    combine: Option<Combine>,
    examples: Vec<Example>,
}

// Two exact JSON integers survive clients that parse every number as an IEEE double.
#[derive(Clone, Copy, Serialize, Deserialize)]
struct Scalar([u32; 2]);
impl Scalar {
    fn new(v: f64) -> Self {
        let b = v.to_bits();
        Self([(b >> 32) as u32, b as u32])
    }
    fn get(self) -> f64 {
        f64::from_bits((u64::from(self.0[0]) << 32) | u64::from(self.0[1]))
    }
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Axis {
    q: Vec<i8>,
    lo: Scalar,
    hi: Scalar,
    amplitude: Scalar,
}
fn dot(q: &[i8], x: &[f32]) -> f64 {
    q.iter()
        .zip(x)
        .map(|(&w, &v)| f64::from(w) * f64::from(v))
        .sum()
}
impl Axis {
    fn for_unit(
        field: Field,
        governor: usize,
        rows: &[(Vec<f32>, Vec<f32>, f64)],
    ) -> CausalLmResult<Self> {
        let result = match rows {
            [(g, b, a)] => Self::fit(g, b, *a),
            [a, b] => segment::fit(a, b),
            _ => Err("invalid local support arity".into()),
        };
        result.map_err(|e| {
            format!(
                "{} governor {governor}, {} support contrast(s): {e}",
                ["prefix", "header"][field.index()],
                rows.len()
            )
            .into()
        })
    }
    fn fit(good: &[f32], rival: &[f32], amplitude: f64) -> CausalLmResult<Self> {
        if good.len() != rival.len() || !good.iter().chain(rival).all(|v| v.is_finite()) {
            return Err("invalid governor support coordinates".into());
        }
        let diff = || {
            good.iter()
                .zip(rival)
                .map(|(&a, &b)| f64::from(a) - f64::from(b))
        };
        let scale = diff().map(f64::abs).fold(0., f64::max);
        if scale == 0. {
            return Err("indistinguishable governor support rows".into());
        }
        let q: Vec<_> = diff().map(|v| (127. * v / scale).round() as i8).collect();
        let lo = Scalar::new(dot(&q, rival));
        let hi = Scalar::new(dot(&q, good));
        if hi.get() <= lo.get() {
            return Err("degenerate quantized governor direction".into());
        }
        Ok(Self {
            q,
            lo,
            hi,
            amplitude: Scalar::new(amplitude),
        })
    }
    fn valid(&self, width: usize, cap: f64) -> bool {
        self.q.len() == width
            && self.q.iter().all(|&x| x != i8::MIN)
            && self.q.iter().any(|x| x.unsigned_abs() == 127)
            && self.lo.get().abs() <= 1e45
            && self.hi.get().abs() <= 1e45
            && self.hi.get() > self.lo.get()
            && (0.0..=cap).contains(&self.amplitude.get())
    }
    fn delta(&self, x: &[f32]) -> f64 {
        let (p, lo, hi) = (dot(&self.q, x), self.lo.get(), self.hi.get());
        self.amplitude.get()
            * if p <= lo {
                -1.
            } else if p >= hi {
                1.
            } else {
                2. * ((p - lo) / (hi - lo)) - 1.
            }
    }
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Unit {
    field: Field,
    governor: usize,
    axis: Axis,
}
impl Unit {
    fn key(&self) -> (Field, usize) {
        (self.field, self.governor)
    }
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Stored {
    base_id: String,
    plan_id: String,
    max_shift: Scalar,
    gap: Scalar,
    units: Vec<Unit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    combine: Option<Combine>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    factored: Option<signed::Stored>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    polarity_control: Option<control::Polarity>,
}
fn supported(w: &Wire) -> bool {
    w.mode == Mode::Both
        && w.features == Feature::LocalPolarizedGoverned
        && w.admission.as_ref().is_some_and(|g| g.scope_null.is_none())
        && w.set.as_ref().is_some_and(eligibility::Stored::gap_only)
}
fn bounds(w: &Wire, n: usize, cap: f64, gap: f64) -> bool {
    (1..=MAX_UNITS).contains(&n)
        && w.features.parameter_width(w.width) * n <= MAX_COORDS
        && cap > 0.
        && cap <= 8.
        && (f64::from(f32::from_bits(w.min_margin_bits))..=16.).contains(&gap)
}
fn governor(field: &[usize], offset: usize, marker: usize) -> Option<usize> {
    if marker == 0 {
        return None;
    }
    field.get(offset.checked_sub(1)?).copied()
}
impl Stored {
    pub(super) fn uses_carrier(&self) -> bool {
        self.combine == Some(Combine::FieldSignedCarrier)
    }
    pub(super) fn schema(&self) -> &'static str {
        if self.polarity_control.is_some() {
            return "spiraltorch.span_key_selector.field_polarity_control.v1";
        }
        match self.combine {
            Some(Combine::FieldSignedCarrier) => {
                "spiraltorch.span_key_selector.field_signed_carrier.v1"
            }
            Some(Combine::PairedMargin) => {
                "spiraltorch.span_key_selector.paired_governor_support.v1"
            }
            None => SUPPORT_SCHEMA,
        }
    }
    pub(super) fn validate(&self, w: &Wire) -> CausalLmResult<()> {
        if !supported(w)
            || !bounds(
                w,
                self.factored
                    .as_ref()
                    .map_or(self.units.len(), signed::Stored::len),
                self.max_shift.get(),
                self.gap.get(),
            )
            || self.uses_carrier() != self.factored.is_some()
            || self
                .factored
                .as_ref()
                .is_some_and(|s| !self.units.is_empty() || !s.valid(w.width, self.max_shift.get()))
            || !valid_id(&self.plan_id)
            || !self.units.windows(2).all(|p| p[0].key() < p[1].key())
            || !self.units.iter().all(|u| {
                u.axis
                    .valid(w.features.parameter_width(w.width), self.max_shift.get())
            })
        {
            return Err("invalid local governor support contract".into());
        }
        if let Some(control) = &self.polarity_control {
            control.validate(self, w)?;
        }
        let mut base = w.clone();
        base.support = None;
        base.schema = base.admission_schema().into();
        if format!("sha256:{:x}", Sha256::digest(serde_json::to_vec(&base)?)) != self.base_id {
            return Err("local governor support base selector mismatch".into());
        }
        Ok(())
    }
    pub(super) fn governors(
        c: &[Shared; 3],
        fields: [&[usize]; 2],
        m: [[usize; 2]; 3],
    ) -> [[Option<usize>; 2]; 3] {
        std::array::from_fn(|i| {
            std::array::from_fn(|j| governor(fields[j], c[i].offsets[j], m[i][j]))
        })
    }
    fn apply_control(&self, side: Field, g: usize, delta: f64) -> f64 {
        self.polarity_control
            .as_ref()
            .map_or(delta, |v| v.apply(side, g, delta))
    }
    pub(super) fn control_prepared(
        &self,
        governors: [[Option<usize>; 2]; 3],
        mut delta: [[f64; 2]; 3],
    ) -> [[f64; 2]; 3] {
        for (row, gs) in delta.iter_mut().zip(governors) {
            for side in [Field::Prefix, Field::Header] {
                let j = side.index();
                if let Some(g) = gs[j] {
                    row[j] = self.apply_control(side, g, row[j]);
                }
            }
        }
        delta
    }
    pub(super) fn corrections(
        &self,
        c: &[Shared; 3],
        fields: [&[usize]; 2],
        table: &Table,
        m: [[usize; 2]; 3],
    ) -> [[f64; 2]; 3] {
        std::array::from_fn(|i| {
            [Field::Prefix, Field::Header].map(|side| {
                let j = side.index();
                let Some(g) = governor(fields[j], c[i].offsets[j], m[i][j]) else {
                    return 0.;
                };
                let row = &table.rows[m[i][j]];
                if let Some(s) = &self.factored {
                    let delta = s.delta(side, g, row);
                    self.apply_control(side, g, delta)
                } else {
                    self.units
                        .binary_search_by_key(&(side, g), Unit::key)
                        .map_or(0., |k| self.units[k].axis.delta(row))
                }
            })
        })
    }
}

impl NativeCausalLmSpanKeySelector {
    pub const MAX_SUPPORT_PLAN_BYTES: usize = 48 * 1024;
    /// Learn bounded contrasts around this exact rank gate. Token IDs label training competitors;
    /// inference routes only by field and preceding governor, and projects the local frozen row.
    /// By default supply one contrast per unit. With `combine: "paired_margin"`, supply
    /// exactly two: their positive and rival segments must separate after i8 quantization.
    /// `field_signed_carrier` also takes two per unit: shared modifier observations must
    /// connect at least two governors per field and certify one quantized separating axis.
    pub fn fit_governor_support(
        &self,
        head: &NativeCausalLmBoundRoleArtifact,
        model: &NativeCausalLm,
        site: &str,
        plan_json: &[u8],
    ) -> CausalLmResult<Self> {
        if plan_json.len() > Self::MAX_SUPPORT_PLAN_BYTES
            || self.wire.support.is_some()
            || !supported(&self.wire)
        {
            return Err(
                "local support needs a bounded plan and unmodified polarized rank gate".into(),
            );
        }
        let plan: Plan = serde_json::from_slice(plan_json)?;
        let arity = if plan.combine.is_some() { 2 } else { 1 };
        if plan.examples.len() > MAX_UNITS * arity {
            return Err("support example count exceeds budget".into());
        }
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        for e in plan.examples {
            groups.entry((e.field, e.governor)).or_default().push(e);
        }
        if !bounds(&self.wire, groups.len(), plan.max_shift, plan.gap)
            || !groups.values().all(|v| v.len() == arity)
        {
            return Err("invalid local support controls or coordinate budget".into());
        }
        let signed = plan.combine == Some(Combine::FieldSignedCarrier);
        if signed {
            // Group keys are unique (field, governor) pairs, not individual examples.
            for field in [Field::Prefix, Field::Header] {
                if groups.keys().filter(|(f, _)| *f == field).count() == 1 {
                    return Err(format!(
                        "{} field: a shared field needs at least two governors",
                        ["prefix", "header"][field.index()]
                    )
                    .into());
                }
            }
        }
        let policy = self.wire.policy;
        self.admit(head, policy)?;
        let (_, span) = head.inventory_admission(
            model,
            site,
            1,
            NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
            policy,
        )?;
        let mut total = CausalLmSpanMarkerWork::default();
        let mut prepared = Vec::with_capacity(groups.len());
        for (key, examples) in groups {
            let mut batch = Vec::with_capacity(arity);
            for e in examples {
                let (prefix, c, y) = e.case.observe(policy, span, model.config.vocabulary)?;
                let r = c
                    .iter()
                    .position(|a| a.id == e.rival)
                    .ok_or("support rival is not a candidate")?;
                if y >= 3 || y == r {
                    return Err("support needs distinct target and rival".into());
                }
                let fields: [&[usize]; 2] = [&prefix, &e.case.header_ids];
                let j = e.field.index();
                let markers =
                    self.preflight_projection(model, &c, fields, span.start, &mut total)?;
                if ![y, r].iter().all(|&i| {
                    governor(fields[j], c[i].offsets[j], markers[i][j]) == Some(e.governor)
                }) {
                    return Err(
                        "support requires two scoped occurrences of the specified governor".into(),
                    );
                }
                batch.push((prefix, e.case.header_ids, c, y, r));
            }
            prepared.push((key, batch));
        }
        let mut units = Vec::with_capacity(prepared.len());
        let mut carrier_rows = BTreeMap::new();
        for ((field, governor_id), batch) in prepared {
            let mut observations = Vec::with_capacity(arity);
            for (prefix, header, c, y, r) in batch {
                let fields: [&[usize]; 2] = [&prefix, &header];
                let j = field.index();
                let mut rows = None;
                let phase = if signed {
                    Coordinates::Carrier
                } else {
                    Coordinates::Served
                };
                let (d, _) = self.decide_inner(
                    model,
                    &c,
                    fields,
                    span.start,
                    None,
                    (phase, |t, m| {
                        if [y, r].iter().all(|&i| {
                            governor(fields[j], c[i].offsets[j], m[i][j]) == Some(governor_id)
                        }) {
                            let width = if signed {
                                self.wire.width
                            } else {
                                t.rows[0].len()
                            };
                            rows = Some((
                                t.rows[m[y][j]][..width].to_vec(),
                                t.rows[m[r][j]][..width].to_vec(),
                            ));
                        }
                    }),
                    None,
                )?;
                let (good, bad) = rows
                    .ok_or("support requires two scoped occurrences of the specified governor")?;
                let amp =
                    ((plan.gap - (d.scores[y] - d.scores[r])) * 0.5).clamp(0., plan.max_shift);
                observations.push((good, bad, amp));
            }
            if signed {
                carrier_rows
                    .entry(field)
                    .or_insert_with(Vec::new)
                    .push((governor_id, observations));
            } else {
                let axis = Axis::for_unit(field, governor_id, &observations)?;
                units.push(Unit {
                    field,
                    governor: governor_id,
                    axis,
                });
            }
        }
        let mut w = self.wire.clone();
        w.support = Some(Stored {
            base_id: self.id.clone(),
            plan_id: format!("sha256:{:x}", Sha256::digest(plan_json)),
            gap: Scalar::new(plan.gap),
            max_shift: Scalar::new(plan.max_shift),
            units,
            combine: plan.combine,
            polarity_control: None,
            factored: if signed {
                Some(signed::Stored::fit(carrier_rows, self.wire.width)?)
            } else {
                None
            },
        });
        w.schema = w.admission_schema().into();
        Self::new(w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn failed_fit_names_the_actual_unit_without_dumping_its_inputs() {
        let error = Axis::for_unit(Field::Header, 42, &[(vec![3.], vec![3.], 1.)])
            .err()
            .unwrap();
        assert_eq!(
            error.to_string(),
            "header governor 42, 1 support contrast(s): indistinguishable governor support rows"
        );
    }
    #[test]
    fn matched_contrast_interpolates_clips_and_survives_wire_roundtrip() {
        let axis = Axis::fit(&[3., 2.], &[1., 2.], 0.75).unwrap();
        let axis: Axis = serde_json::from_slice(&serde_json::to_vec(&axis).unwrap()).unwrap();
        assert!(axis.valid(2, 0.75));
        assert_eq!(axis.delta(&[2.5, 99.]), 0.375);
        assert_eq!(axis.delta(&[-100., 2.]), -0.75);
        assert_eq!(axis.delta(&[3., -10.]), 0.75);
        assert!(Axis::fit(&[3.], &[3.], 1.).is_err());
        assert!(Axis::fit(&[f32::NAN], &[0.], 1.).is_err());
        assert_eq!(governor(&[42, 1], 1, 0), None);
        assert_eq!(governor(&[42, 1], 0, 1), None);
    }
}

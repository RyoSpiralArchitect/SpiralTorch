//! Two globally normalized geometry gradients, evaluated at the same immutable origin.
use super::*;
use crate::geometry_artifact::{ParameterRay, RayMotion};

#[derive(Debug, Serialize)]
pub struct CausalLmUnitPairBlock {
    pub elements: usize,
    /// Norm occupied by this block within each globally unit-length gradient.
    pub unit_l2: [f64; 2],
    pub cosine: Option<f64>,
    /// Norm of the block in (u_left + u_right)/2; block squares add to the total square.
    pub mean_unit_l2: f64,
    /// Fraction of this block's available length left after averaging, None if both blocks are zero.
    pub retained_fraction: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct CausalLmGeometryUnitPair {
    pub base_model_identity: String,
    pub geometry_artifact_id: String,
    pub lora_artifact_id: Option<String>,
    pub readout_accumulator: CausalLmReadoutAccumulator,
    pub gradient_l2: [f64; 2],
    pub total: CausalLmUnitPairBlock,
    pub parameters: BTreeMap<String, BTreeMap<String, CausalLmUnitPairBlock>>,
}

#[derive(Debug, Serialize)]
pub struct CausalLmGeometryUnitPairStep {
    pub alignment: CausalLmGeometryUnitPair,
    pub result_id: String,
    pub member_l2: f64,
    pub ideal_l2: f64,
    pub realized_l2: f64,
    /// Relative to the surviving ideal displacement, not the (usually larger) member length.
    pub relative_vector_error: f64,
}

#[derive(Default)]
struct Moments {
    n: usize,
    side: [Sum; 2],
    dot: Sum,
    mean2: Sum,
}

fn unit_coordinates(a: f32, b: f32, norms: [f64; 2]) -> [f64; 2] {
    [f64::from(a) / norms[0], f64::from(b) / norms[1]]
}

fn exactly_opposed(pair: &Pair<'_>) -> bool {
    let mut pivot = None;
    for block in &pair.blocks {
        for (&a, &b) in block.gradients[0].iter().zip(block.gradients[1]) {
            let (a, b) = (f64::from(a), f64::from(b));
            if a == 0. && b == 0. {
                continue;
            }
            if a * b >= 0. {
                return false;
            }
            let (x, y) = *pivot.get_or_insert((a, b));
            // Products of two finite f32 coordinates are exact in f64. A rounded
            // cosine of -1, unlike this equality, can hide a genuinely nonzero direction.
            if a * y != b * x {
                return false;
            }
        }
    }
    pivot.is_some()
}

impl Moments {
    fn push(&mut self, [a, b]: [f64; 2]) {
        self.n += 1;
        self.side[0].add(a * a);
        self.side[1].add(b * b);
        self.dot.add(a * b);
        // Do not reconstruct from the cosine: it can round to -1 while a real residual remains.
        self.mean2.add(((a + b) * 0.5).powi(2));
    }

    fn merge(&mut self, m: &Self) {
        self.n += m.n;
        for (dst, src) in self.side.iter_mut().zip(&m.side) {
            dst.merge(src);
        }
        self.dot.merge(&m.dot);
        self.mean2.merge(&m.mean2);
    }

    fn finish(self) -> CausalLmUnitPairBlock {
        let [a, b] = self.side.map(|s| s.value().sqrt());
        let mean = self.mean2.value().sqrt();
        CausalLmUnitPairBlock {
            elements: self.n,
            unit_l2: [a, b],
            cosine: (a > 0. && b > 0.).then(|| (self.dot.value() / (a * b)).clamp(-1., 1.)),
            mean_unit_l2: mean,
            retained_fraction: (a + b > 0.).then(|| (2. * mean / (a + b)).min(1.)),
        }
    }
}

impl NativeCausalLm {
    fn geometry_unit_pair<'g>(
        &'g self,
        left: &'g NativeCausalLmAdaptationGradients,
        right: &'g NativeCausalLmAdaptationGradients,
    ) -> CausalLmResult<Pair<'g>> {
        self.validate_adaptation_mode(CausalLmAdaptationMode::Geometry)?;
        for g in [left, right] {
            self.validate_adaptation_gradient_owner(g)?;
        }
        let runtime = self
            .geometry
            .as_ref()
            .ok_or("unit directions require attached geometry")?;
        let pair = Pair::new(runtime, [left.parameters(), right.parameters()])?;
        if pair.norms.iter().any(|n| !n.is_finite() || *n == 0.) {
            return Err(
                "each geometry unit direction requires a nonzero finite trainable gradient".into(),
            );
        }
        Ok(pair)
    }

    fn unit_pair_report(&self, pair: &Pair<'_>) -> CausalLmGeometryUnitPair {
        let artifact = pair.runtime.artifact();
        let opposed = exactly_opposed(pair);
        let mut total = Moments::default();
        let mut parameters = BTreeMap::<_, BTreeMap<_, _>>::new();
        for block in &pair.blocks {
            let (i, j) = block.index;
            let p = &artifact.record().placements[i];
            let mut m = Moments::default();
            for (&a, &b) in block.gradients[0].iter().zip(block.gradients[1]) {
                let [u, v] = unit_coordinates(a, b, pair.norms);
                m.push([u, if opposed { -u } else { v }]);
            }
            total.merge(&m);
            parameters
                .entry(p.path.clone())
                .or_default()
                .insert(p.tensors[j].name.clone(), m.finish());
        }
        CausalLmGeometryUnitPair {
            base_model_identity: self.base_id.clone(),
            geometry_artifact_id: artifact.artifact_id().to_owned(),
            lora_artifact_id: self.lora_artifact_id().map(str::to_owned),
            readout_accumulator: self.readout_accumulator,
            gradient_l2: pair.norms,
            total: total.finish(),
            parameters,
        }
    }

    /// Compare equal-length trainable directions, not all factual tensor gradients.
    /// No forward, backward, parameter proposal, or client-side gradient export.
    pub fn geometry_unit_pair_alignment(
        &self,
        left: &NativeCausalLmAdaptationGradients,
        right: &NativeCausalLmAdaptationGradients,
    ) -> CausalLmResult<CausalLmGeometryUnitPair> {
        Ok(self.unit_pair_report(&self.geometry_unit_pair(left, right)?))
    }

    /// Move by -member_l2 * (u_left + u_right)/2, without restoring length lost to cancellation.
    /// Exact cancellation is a no-op; a nonzero but unrepresentable request is refused.
    pub fn step_geometry_unit_pair(
        &self,
        left: &NativeCausalLmAdaptationGradients,
        right: &NativeCausalLmAdaptationGradients,
        member_l2: f64,
    ) -> CausalLmResult<(Self, CausalLmGeometryUnitPairStep)> {
        self.admit_adaptation_distance(CausalLmAdaptationMode::Geometry, member_l2)?;
        let pair = self.geometry_unit_pair(left, right)?;
        let alignment = self.unit_pair_report(&pair);
        let mean = alignment.total.mean_unit_l2;
        let ideal_l2 = member_l2 * mean;
        if member_l2 > 0. && mean > 0. && ideal_l2 == 0. {
            return Err("surviving unit-pair distance underflowed".into());
        }
        let ray = ParameterRay::new(ideal_l2, mean, pair.count)?;
        let mut motion = RayMotion::default();
        let mut next = self.clone();
        if ideal_l2 > 0. {
            let mut record = pair.runtime.artifact().record().clone();
            for block in &pair.blocks {
                let (i, j) = block.index;
                let values = &mut record.placements[i].tensors[j].values;
                for ((at, &a), &b) in values
                    .iter_mut()
                    .zip(block.gradients[0])
                    .zip(block.gradients[1])
                {
                    let [x, y] = unit_coordinates(a, b, pair.norms);
                    ray.apply(at, (x + y) * 0.5, &mut motion)?;
                }
            }
            ray.admit_motion(motion.norm(), motion.relative_error())?;
            next = self.with_geometry(GeometryAdapterArtifact::create(record)?)?;
        }
        let result_id = next
            .geometry_artifact_id()
            .expect("validated geometry")
            .to_owned();
        Ok((
            next,
            CausalLmGeometryUnitPairStep {
                alignment,
                result_id,
                member_l2,
                ideal_l2,
                realized_l2: motion.norm(),
                relative_vector_error: motion.relative_error(),
            },
        ))
    }
}

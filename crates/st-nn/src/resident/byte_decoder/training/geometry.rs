use super::super::geometry::query_graph;
use super::*;
use crate::resident::diagnostic::GraphDiagnosticSource;
use st_backend_wgpu::resident_tensor::{
    causal_wave::ResidentCausalWaveForward,
    euclidean::{ResidentEuclideanBiasForward, ResidentPairBiasVjp},
    fisher_rao::ResidentFisherRaoBiasForward,
    mixture::{ResidentHeadwiseMixture, ResidentQuerywiseMixture},
    poincare::ResidentPoincareBiasForward,
    projective::ResidentProjectiveBiasForward,
};

enum MetricTape {
    Poincare(ResidentPoincareBiasForward),
    Euclidean(ResidentEuclideanBiasForward),
    FisherRao(ResidentFisherRaoBiasForward),
    Projective(ResidentProjectiveBiasForward),
}
impl MetricTape {
    fn forward(
        coordinates: &ResidentTensor,
        gain: &ResidentTensor,
        metric: ByteDecoderPairMetric,
        curvature: f32,
    ) -> Result<Self, GpuTensorError> {
        match metric {
            ByteDecoderPairMetric::PoincareSquared => coordinates
                .causal_poincare_bias(gain, curvature)
                .map(Self::Poincare),
            ByteDecoderPairMetric::EuclideanChordSquared => coordinates
                .causal_euclidean_bias(gain, 4.)
                .map(Self::Euclidean),
            ByteDecoderPairMetric::CategoricalFisherRaoSquared => coordinates
                .causal_fisher_rao_bias(gain)
                .map(Self::FisherRao),
            ByteDecoderPairMetric::ComplexProjectiveChordSquared => coordinates
                .causal_projective_bias(gain)
                .map(Self::Projective),
        }
    }
    fn scores(&self) -> &ResidentTensor {
        match self {
            Self::Poincare(f) => f.scores(),
            Self::Euclidean(f) => f.scores(),
            Self::FisherRao(f) => f.scores(),
            Self::Projective(f) => f.scores(),
        }
    }
    fn backward(&self, seed: &ResidentTensor) -> Result<ResidentPairBiasVjp, GpuTensorError> {
        match self {
            Self::Poincare(f) => f.backward(seed),
            Self::Euclidean(f) => f.backward(seed),
            Self::FisherRao(f) => f.backward(seed),
            Self::Projective(f) => f.backward(seed),
        }
    }
}

// Consecutive equal heads share one kernel. A uniform block keeps the exact
// existing path; heterogeneous heads never require host activation readback.
fn head_groups(metrics: &[ByteDecoderPairMetric]) -> Vec<(Range<usize>, ByteDecoderPairMetric)> {
    let mut groups: Vec<(Range<usize>, ByteDecoderPairMetric)> = Vec::new();
    for (head, &metric) in metrics.iter().enumerate() {
        match groups.last_mut() {
            Some((range, previous)) if *previous == metric => range.end += 1,
            _ => groups.push((head..head + 1, metric)),
        }
    }
    groups
}

struct BlockMetricTape {
    groups: Vec<MetricTape>,
    scores: ResidentTensor,
    mixture: Option<(MixtureTape, Vec<ResidentTensor>)>,
}

enum MixtureTape {
    Shared(ResidentHeadwiseMixture),
    Query(Box<ResidentQuerywiseMixture>, GraphForward),
}
impl MixtureTape {
    fn weights(&self) -> &ResidentTensor {
        match self {
            Self::Shared(t) => t.weights(),
            Self::Query(t, _) => t.weights(),
        }
    }
}

struct MetricVjp {
    coordinates: ResidentTensor,
    gains: ResidentTensor,
    logits: Option<ResidentTensor>,
    query_logits: Option<ResidentTensor>,
    projection: Vec<ResidentTensor>,
}

impl BlockMetricTape {
    fn backward(
        &self,
        seed: &ResidentTensor,
        query: Option<&mut ResidentGraphAutograd>,
        query_pullback: ByteDecoderQueryPullback,
        retain_router: bool,
    ) -> Result<MetricVjp, InferenceError> {
        if let Some((mixture, scales)) = &self.mixture {
            let shape = seed.layout().shape();
            let mut query_logits = None;
            let (components, logits, mut coordinates, projection) = match mixture {
                MixtureTape::Shared(t) => {
                    let g = t.backward(&seed.contiguous()?.reshape(&[
                        shape[0],
                        shape[1],
                        shape[2] * shape[3],
                    ])?)?;
                    (g.components().clone(), g.logits().clone(), None, Vec::new())
                }
                MixtureTape::Query(t, forward) => {
                    let g = t.backward(seed)?;
                    // Keep the logical [B,H,Q,K] view, not the packed [B,Q,H*K]
                    // cotangent consumed by the query projection.
                    query_logits = retain_router.then(|| g.logits().clone());
                    let k = g.logits().layout().shape()[3];
                    let cotangent = g.projection_gradient()?;
                    let gq = query
                        .ok_or(TrainingError::ParameterLayout)?
                        .backward(forward, &cotangent)?;
                    let (bias, projection) = gq
                        .parameter_gradients()
                        .split_last()
                        .ok_or(TrainingError::ParameterLayout)?;
                    (
                        g.components()
                            .reshape(&[shape[0], shape[1], shape[2] * shape[3], k])?,
                        bias.reshape(&[shape[1], k])?,
                        (query_pullback == ByteDecoderQueryPullback::Full)
                            .then(|| gq.input_gradient().clone()),
                        projection.to_vec(),
                    )
                }
            };
            let mut gains: Option<ResidentTensor> = None;
            for (k, (group, scale)) in self.groups.iter().zip(scales).enumerate() {
                let cotangent = components
                    .select(3, k)?
                    .contiguous()?
                    .reshape(shape)?
                    .mul(scale)?;
                let g = group.backward(&cotangent)?;
                coordinates = Some(match coordinates {
                    Some(sum) => sum.add(g.coordinates())?,
                    None => g.coordinates().clone(),
                });
                gains = Some(match gains {
                    Some(sum) => sum.add(g.raw_gain())?,
                    None => g.raw_gain().clone(),
                });
            }
            return Ok(MetricVjp {
                coordinates: coordinates.expect("validated mixture components"),
                gains: gains.expect("validated mixture components"),
                logits: Some(logits),
                query_logits,
                projection,
            });
        }
        if self.groups.len() == 1 {
            let vjp = self.groups[0].backward(seed)?;
            return Ok(MetricVjp {
                coordinates: vjp.coordinates().clone(),
                gains: vjp.raw_gain().clone(),
                logits: None,
                query_logits: None,
                projection: Vec::new(),
            });
        }
        let mut offset = 0;
        let mut coordinates: Option<ResidentTensor> = None;
        let mut gains = Vec::new();
        for group in &self.groups {
            let heads = group.scores().layout().shape()[1];
            let vjp = group.backward(&seed.narrow(1, offset, heads)?)?;
            coordinates = Some(match coordinates {
                Some(sum) => sum.add(vjp.coordinates())?,
                None => vjp.coordinates().clone(),
            });
            gains.push(vjp.raw_gain().clone());
            offset += heads;
        }
        Ok(MetricVjp {
            coordinates: coordinates.expect("a checked block has at least one head"),
            gains: ResidentTensor::concatenate(&gains.iter().collect::<Vec<_>>(), 0)?,
            logits: None,
            query_logits: None,
            projection: Vec::new(),
        })
    }
}

pub(super) struct GeometryTape {
    projection: GraphForward,
    wave: ResidentCausalWaveForward,
    metrics: Vec<BlockMetricTape>,
}

impl GeometryTape {
    pub(super) fn bias(&self, block: usize) -> &ResidentTensor {
        &self.metrics[block].scores
    }
    pub(super) fn get_bias(&self, block: usize) -> Option<&ResidentTensor> {
        self.metrics.get(block).map(|m| &m.scores)
    }
    pub(super) fn mixture_weights(&self, block: usize) -> Option<&ResidentTensor> {
        Some(self.metrics.get(block)?.mixture.as_ref()?.0.weights())
    }
}

pub(super) enum RouterVjp {
    Shared {
        block: usize,
        slot: usize,
    },
    Query {
        block: usize,
        logits: ResidentTensor,
    },
}

pub(super) struct GeometryVjp {
    pub input: ResidentTensor,
    pub drive: Option<ResidentTensor>,
    pub router: Option<RouterVjp>,
    pub parameters: Vec<ResidentTensor>,
}

pub(super) struct GeometryAutograd {
    projection: ResidentGraphAutograd,
    layout: ByteDecoderGeometryParameterLayout,
    zero_state: ResidentTensor,
    curvature: f32,
    head_groups: Vec<Vec<(Range<usize>, ByteDecoderPairMetric)>>,
    mixture: Option<MixtureAutograd>,
}

struct MixtureAutograd {
    metrics: Vec<ByteDecoderPairMetric>,
    scales: Vec<Vec<ResidentTensor>>,
    queries: Vec<ResidentGraphAutograd>,
}

impl GeometryAutograd {
    pub(super) fn new(
        plan: &ByteDecoderGeometryPlan,
        layout: ByteDecoderGeometryParameterLayout,
        device: &TensorDevice,
        tile: MatmulTile,
        kernel: MatmulKernel,
        accumulation: MatmulAccumulation,
    ) -> Result<Self, InferenceError> {
        let [batch, _, cols] = plan.wave.shape();
        Ok(Self {
            projection: ResidentGraphAutograd::new(
                device.runtime().clone(),
                plan.projection.graph_definition()?,
                tile,
                kernel,
                accumulation,
            )?,
            layout,
            zero_state: device.upload(&[batch, cols], &vec![0.; plan.wave.state_len()])?,
            curvature: plan.curvature(),
            head_groups: plan
                .head_pair_metrics()
                .unwrap_or(&[])
                .iter()
                .map(|m| head_groups(m))
                .collect(),
            mixture: plan
                .mixture()
                .map(|m| {
                    let count = m.metrics().len();
                    let scales = m
                        .scales()
                        .iter()
                        .zip(plan.raw_gains())
                        .map(|(scales, gains)| {
                            (0..count)
                                .map(|k| {
                                    let values: Vec<_> =
                                        (0..gains.len()).map(|h| scales[h * count + k]).collect();
                                    device.upload(&[1, gains.len(), 1, 1], &values)
                                })
                                .collect::<Result<Vec<_>, _>>()
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let queries = m
                        .query_projections()
                        .iter()
                        .zip(m.raw_logits())
                        .map(|(projection, logits)| {
                            Ok(ResidentGraphAutograd::new(
                                device.runtime().clone(),
                                query_graph(projection, logits)?,
                                tile,
                                kernel,
                                accumulation,
                            )?)
                        })
                        .collect::<Result<Vec<_>, InferenceError>>()?;
                    Ok::<_, InferenceError>(MixtureAutograd {
                        metrics: m.metrics().to_vec(),
                        scales,
                        queries,
                    })
                })
                .transpose()?,
        })
    }

    pub(super) fn set_parameters(
        &mut self,
        values: &[ResidentTensor],
    ) -> Result<(), InferenceError> {
        self.projection
            .set_parameter_tensors(&values[self.layout.projection()])?;
        if let Some(mixture) = &mut self.mixture {
            for (block, (query, range)) in mixture
                .queries
                .iter_mut()
                .zip(self.layout.query_projections())
                .enumerate()
            {
                let mut parameters = values[range.clone()].to_vec();
                let logits = &values[self
                    .layout
                    .mixture_logits()
                    .expect("mixture owns logits")
                    .start
                    + block];
                parameters.push(logits.reshape(&[logits.layout().len()])?);
                query.set_parameter_tensors(&parameters)?;
            }
        }
        Ok(())
    }

    pub(super) fn diagnostic_graphs<'a>(
        &'a self,
        tape: &'a GeometryTape,
        layout: &ByteDecoderGeometryParameterLayout,
        blocks: usize,
    ) -> Result<Vec<GraphDiagnosticSource<'a>>, InferenceError> {
        if &self.layout != layout
            || layout.raw_gains().len() != blocks
            || tape.metrics.len() != blocks
        {
            return Err(TrainingError::ParameterLayout.into());
        }
        let mut graphs = vec![GraphDiagnosticSource::new(
            "geometry.projection".into(),
            layout.projection(),
            None,
            &self.projection,
            &tape.projection,
        )?];
        match &self.mixture {
            None => {
                if layout.mixture_logits().is_some()
                    || !layout.query_projections().is_empty()
                    || self.head_groups.len() != blocks
                    || tape.metrics.iter().any(|m| m.mixture.is_some())
                {
                    return Err(TrainingError::ParameterLayout.into());
                }
            }
            Some(mixture) => {
                let routers = layout
                    .mixture_logits()
                    .ok_or(TrainingError::ParameterLayout)?;
                if routers.len() != blocks
                    || mixture.scales.len() != blocks
                    || mixture.queries.len() != layout.query_projections().len()
                    || (!mixture.queries.is_empty() && mixture.queries.len() != blocks)
                {
                    return Err(TrainingError::ParameterLayout.into());
                }
                for (block, metric) in tape.metrics.iter().enumerate() {
                    let (kind, scales) = metric
                        .mixture
                        .as_ref()
                        .ok_or(TrainingError::ParameterLayout)?;
                    if metric.groups.len() != mixture.metrics.len()
                        || scales.len() != mixture.metrics.len()
                    {
                        return Err(TrainingError::ParameterLayout.into());
                    }
                    match (mixture.queries.get(block), kind) {
                        (None, MixtureTape::Shared(_)) => {}
                        (Some(query), MixtureTape::Query(_, forward)) => {
                            let router = routers
                                .start
                                .checked_add(block)
                                .ok_or(TrainingError::Overflow)?;
                            graphs.push(GraphDiagnosticSource::new(
                                format!("geometry.query.{block}"),
                                layout.query_projections()[block].clone(),
                                Some(router),
                                query,
                                forward,
                            )?);
                        }
                        _ => return Err(TrainingError::ParameterLayout.into()),
                    }
                }
            }
        }
        Ok(graphs)
    }

    pub(super) fn forward(
        &mut self,
        input: &ResidentTensor,
        values: &[ResidentTensor],
        schedule: &mut impl GraphSubmission,
    ) -> Result<GeometryTape, InferenceError> {
        let projection = schedule.bind(&mut self.projection, input)?;
        let wave = projection.prediction().causal_zspace_wave(
            &values[self.layout.raw_decay()],
            &values[self.layout.raw_phase()],
            &self.zero_state,
            self.curvature,
        )?;
        let metrics = values[self.layout.raw_gains()]
            .iter()
            .enumerate()
            .map(|(block, gain)| {
                if let Some(mixture) = &mut self.mixture {
                    let groups = mixture
                        .metrics
                        .iter()
                        .map(|metric| {
                            MetricTape::forward(wave.features(), gain, *metric, self.curvature)
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let shape = groups[0].scores().layout().shape();
                    let parts = groups
                        .iter()
                        .zip(&mixture.scales[block])
                        .map(|(group, scale)| {
                            group.scores().mul(scale)?.reshape(&[
                                shape[0],
                                shape[1],
                                shape[2] * shape[3],
                                1,
                            ])
                        })
                        .collect::<Result<Vec<_>, GpuTensorError>>()?;
                    let components =
                        ResidentTensor::concatenate(&parts.iter().collect::<Vec<_>>(), 3)?;
                    let router = &values[self
                        .layout
                        .mixture_logits()
                        .expect("mixture owns logits")
                        .start
                        + block];
                    let (forward, scores) = if let Some(query) = mixture.queries.get_mut(block) {
                        let projection = schedule.bind(query, wave.features())?;
                        let k = mixture.metrics.len();
                        let forward = components
                            .reshape(&[shape[0], shape[1], shape[2], shape[3], k])?
                            .querywise_mixture_from_projection(projection.prediction())?;
                        let scores = forward.output().clone();
                        (MixtureTape::Query(Box::new(forward), projection), scores)
                    } else {
                        let forward = components.headwise_mixture(router)?;
                        let scores = forward.output().reshape(shape)?;
                        (MixtureTape::Shared(forward), scores)
                    };
                    return Ok(BlockMetricTape {
                        groups,
                        scores,
                        mixture: Some((forward, mixture.scales[block].clone())),
                    });
                }
                let routing = &self.head_groups[block];
                let groups = routing
                    .iter()
                    .map(|(heads, metric)| {
                        let selected = if routing.len() == 1 {
                            gain.clone()
                        } else {
                            gain.narrow(0, heads.start, heads.len())?
                        };
                        MetricTape::forward(wave.features(), &selected, *metric, self.curvature)
                    })
                    .collect::<Result<Vec<_>, GpuTensorError>>()?;
                let scores = if groups.len() == 1 {
                    groups[0].scores().clone()
                } else {
                    ResidentTensor::concatenate(
                        &groups.iter().map(MetricTape::scores).collect::<Vec<_>>(),
                        1,
                    )?
                };
                Ok(BlockMetricTape {
                    groups,
                    scores,
                    mixture: None,
                })
            })
            .collect::<Result<Vec<_>, InferenceError>>()?;
        Ok(GeometryTape {
            projection,
            wave,
            metrics,
        })
    }

    pub(super) fn backward(
        &mut self,
        tape: &GeometryTape,
        biases: &[ByteDecoderBiasGradient],
        options: ByteDecoderBackwardOptions,
    ) -> Result<GeometryVjp, InferenceError> {
        if biases.len() != tape.metrics.len() {
            return Err(TrainingError::ParameterLayout.into());
        }
        let mut coordinates: Option<ResidentTensor> = None;
        let mut gains = Vec::new();
        let mut routers = Vec::new();
        let mut retained = None;
        let mut projections = Vec::new();
        for (block, (metric, bias)) in tape.metrics.iter().zip(biases).enumerate() {
            // This is the internal seed, even when no external pair was supplied.
            let seed = bias
                .pair_bias
                .as_ref()
                .ok_or(TrainingError::ParameterLayout)?;
            let query = self.mixture.as_mut().and_then(|m| m.queries.get_mut(block));
            let selected = options.retain_geometry_router_block == Some(block);
            let gradient = metric.backward(seed, query, options.query_pullback, selected)?;
            if selected {
                retained = Some(if self.layout.query_projections().is_empty() {
                    let slot = self
                        .layout
                        .mixture_logits()
                        .and_then(|mut slots| slots.nth(block))
                        .ok_or(TrainingError::ParameterLayout)?;
                    RouterVjp::Shared { block, slot }
                } else {
                    let logits = gradient
                        .query_logits
                        .ok_or(TrainingError::ParameterLayout)?;
                    RouterVjp::Query { block, logits }
                });
            }
            let coordinate = gradient.coordinates;
            coordinates = Some(match coordinates {
                Some(sum) => sum.add(&coordinate)?,
                None => coordinate,
            });
            gains.push(gradient.gains);
            if let Some(router) = gradient.logits {
                routers.push(router);
            }
            projections.extend(gradient.projection);
        }
        // All consuming blocks contribute before recurrence BPTT. This model
        // resets at the window boundary, so its terminal-state cotangent is zero.
        let wave = tape.wave.backward(
            &coordinates.ok_or(TrainingError::ParameterLayout)?,
            &self.zero_state,
        )?;
        let projection = self.projection.backward(&tape.projection, wave.drive())?;
        let mut parameters = projection.parameter_gradients().to_vec();
        parameters.extend([wave.raw_decay().clone(), wave.raw_phase().clone()]);
        parameters.extend(gains);
        parameters.extend(routers);
        parameters.extend(projections);
        Ok(GeometryVjp {
            input: projection.input_gradient().clone(),
            drive: options.retain_geometry_split.then(|| wave.drive().clone()),
            router: retained,
            parameters,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_preserve_order_and_only_coalesce_adjacent_equal_heads() {
        use ByteDecoderPairMetric::*;
        assert_eq!(
            head_groups(&[PoincareSquared; 4]),
            vec![(0..4, PoincareSquared)]
        );
        assert_eq!(
            head_groups(&[
                PoincareSquared,
                PoincareSquared,
                CategoricalFisherRaoSquared,
                EuclideanChordSquared,
                PoincareSquared
            ]),
            vec![
                (0..2, PoincareSquared),
                (2..3, CategoricalFisherRaoSquared),
                (3..4, EuclideanChordSquared),
                (4..5, PoincareSquared)
            ]
        );
    }
}

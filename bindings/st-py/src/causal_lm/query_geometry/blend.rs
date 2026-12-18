// SPDX-License-Identifier: AGPL-3.0-or-later
use super::*;
use st_nn::causal_lm::{
    QueryBindingCalibration, QueryBindingReadout, QueryBindingTransport, QueryBlendMode,
    QueryFrameAlignment, QueryGeometryBlend, QueryGeometryBlendContext, QueryGeometryBlendLoss,
    QueryGeometryCalibration, QueryGeometryStability,
};

#[pyclass(name = "QueryGeometryBlend", module = "spiraltorch.nn", frozen)]
pub(in crate::causal_lm) struct PyBlend(pub(in crate::causal_lm) QueryGeometryBlend);
#[pyclass(name = "QueryGeometryBlendLoss", module = "spiraltorch.nn", frozen)]
struct BlendLoss(QueryGeometryBlendLoss);
#[pyclass(name = "QueryGeometryBlendContext", module = "spiraltorch.nn", frozen)]
struct BlendContext(QueryGeometryBlendContext);
#[pyclass(name = "QueryBindingReadout", module = "spiraltorch.nn", frozen)]
struct BindingReadout(QueryBindingReadout);
#[pyclass(name = "QueryGeometryCalibration", module = "spiraltorch.nn", frozen)]
struct Calibration(QueryGeometryCalibration);
#[pyclass(name = "QueryGeometryStability", module = "spiraltorch.nn", frozen)]
struct Stability(QueryGeometryStability);
#[pyclass(name = "QueryFrameAlignment", module = "spiraltorch.nn", frozen)]
struct Alignment(QueryFrameAlignment);
#[pyclass(name = "QueryBindingCalibration", module = "spiraltorch.nn", frozen)]
struct BindingCalibration(QueryBindingCalibration);

#[pyclass(name = "QueryBindingTransport", module = "spiraltorch.nn", frozen)]
struct BindingTransport(QueryBindingTransport);

impl BindingTransport {
    fn inputs(
        &self,
        batch: &Bound<'_, PyAny>,
        slot_ids: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
    ) -> PyResult<(usize, Vec<usize>, Vec<f32>)> {
        let rows = dimension(batch)?;
        let size = self.0.feature_count(rows).map_err(error)?;
        Ok((
            rows,
            tokens(slot_ids, 2 * rows)?,
            sequence(features, size, size)?,
        ))
    }
}

#[pymethods]
impl BindingTransport {
    #[getter]
    fn rank(&self) -> usize {
        self.0.rank()
    }
    #[getter]
    fn pairs(&self) -> Vec<usize> {
        self.0.pairs().to_vec()
    }

    fn alignments(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        slot_ids: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let (rows, ids, f) = self.inputs(batch, slot_ids, features)?;
        py.detach(|| self.0.alignments(rows, &ids, &f))
            .map_err(error)
    }

    fn orient_features(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        slot_ids: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        threshold: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let t = control(threshold)?;
        let (rows, ids, f) = self.inputs(batch, slot_ids, features)?;
        py.detach(|| self.0.orient_features(rows, &ids, &f, t))
            .map_err(error)
    }
}

#[pymethods]
impl BindingCalibration {
    #[getter]
    fn gain(&self) -> f64 {
        self.0.gain
    }
    #[getter]
    fn informative_rows(&self) -> usize {
        self.0.informative_rows
    }
    #[getter]
    fn weights(&self) -> Vec<f32> {
        self.0.weights.clone()
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyBlend>()?;
    module.add_class::<BlendLoss>()?;
    module.add_class::<Calibration>()?;
    module.add_class::<Stability>()?;
    module.add_class::<Alignment>()?;
    module.add_class::<BindingCalibration>()?;
    module.add_class::<BindingTransport>()?;
    module.add_class::<BindingReadout>()?;
    module.add_class::<BlendContext>()
}

fn binding_positions(value: &Bound<'_, PyAny>) -> PyResult<[usize; 3]> {
    tokens(value, 3)?
        .try_into()
        .map_err(|_| error("expected cue and two candidate positions"))
}

fn binding_gains<const N: usize>(gains: &Bound<'_, PyAny>) -> PyResult<[f64; N]> {
    if crate::channel_affine::sequence_len(gains)? != N {
        return Err(error(format!("expected {N} binding gains")));
    }
    let mut values = [0.; N];
    for (i, dst) in values.iter_mut().enumerate() {
        *dst = control(&gains.get_item(i)?)?;
    }
    Ok(values)
}

fn row_controls(t: &Bound<'_, PyAny>, rows: usize) -> PyResult<Vec<f64>> {
    if crate::channel_affine::sequence_len(t)? != rows {
        return Err(error("expected one control per row"));
    }
    (0..rows).map(|i| control(&t.get_item(i)?)).collect()
}

fn curve_coordinates(values: Option<&Bound<'_, PyAny>>, rows: usize) -> PyResult<Option<Vec<f64>>> {
    values.map(|t| row_controls(t, rows)).transpose()
}

struct BindingInputs {
    rows: usize,
    logits: Vec<f32>,
    pairs: Vec<usize>,
    features: Vec<f32>,
}

enum MassMethod {
    Original,
    Guarded(bool),
    Adaptive,
    Excess,
    Record,
    CueResponse(st_nn::causal_lm::QueryCueResponse),
    Alias(st_nn::causal_lm::QueryRecordAlias),
    Boundary(usize, st_nn::causal_lm::QueryRecordBoundary),
    AdditiveDirection(Vec<usize>),
    FusedDirection(Vec<usize>),
    ConsensusDirection(Vec<usize>),
    GuardedDirection(Vec<usize>, Vec<usize>, f64),
    NearbyDirection(Vec<usize>, Vec<usize>, f64),
    TransportedDirection(Vec<usize>, Vec<usize>, f64),
    QueryField(
        Vec<usize>,
        Vec<usize>,
        f64,
        st_nn::causal_lm::QueryFieldRule,
    ),
}

fn direction_ids(pairs: &Bound<'_, PyAny>, width: usize) -> PyResult<Vec<usize>> {
    let count = crate::channel_affine::sequence_len(pairs)?;
    if count > width * QueryBindingReadout::MAX_RECORD_DIRECTIONS {
        return Err(error(match width {
            5 => "too many record direction sources",
            3 => "too many record direction triples",
            1 => "too many query field anchors",
            _ => "too many record direction pairs",
        }));
    }
    tokens(pairs, count)
}

impl BindingReadout {
    fn contrast_input(
        &self,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<usize>, [usize; 2], usize)> {
        let shape = super::super::shape(shape)?;
        let cue = dimension(cue)?;
        let n = self.0.cue_contrast_input_count(shape, cue).map_err(error)?;
        Ok((tokens(ids, n)?, shape, cue))
    }

    fn cue_inputs(
        &self,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<usize>, [usize; 2], usize)> {
        let shape = super::super::shape(shape)?;
        let ids = tokens(ids, self.0.input_count(shape).map_err(error)?)?;
        let cue = dimension(cue)?;
        Ok((ids, shape, cue))
    }

    fn fit_mass(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        method: MassMethod,
    ) -> PyResult<Self> {
        let shape = super::super::shape(shape)?;
        let ids = tokens(ids, self.0.input_count(shape).map_err(error)?)?;
        let targets = tokens(targets, shape[0])?;
        let cue = dimension(cue)?;
        py.detach(|| match method {
            MassMethod::Guarded(match_cue) => self
                .0
                .calibrate_guarded_item_mass(&ids, shape, &targets, cue, match_cue),
            MassMethod::Original => self.0.calibrate_item_mass(&ids, shape, &targets, cue),
            MassMethod::Adaptive => self
                .0
                .calibrate_adaptive_item_mass(&ids, shape, &targets, cue),
            MassMethod::Record => self.0.calibrate_record_mass(&ids, shape, &targets, cue),
            MassMethod::CueResponse(kind) => self
                .0
                .calibrate_cue_response(&ids, shape, &targets, cue, kind),
            MassMethod::Alias(rule) => self
                .0
                .calibrate_record_aliases(&ids, shape, &targets, cue, rule),
            MassMethod::Boundary(reject, rule) => self
                .0
                .calibrate_record_boundary(&ids, shape, &targets, cue, reject, rule),
            MassMethod::AdditiveDirection(pairs) => self
                .0
                .calibrate_record_direction(&ids, shape, &targets, cue, &pairs),
            MassMethod::FusedDirection(pairs) => self
                .0
                .calibrate_fused_record_direction(&ids, shape, &targets, cue, &pairs),
            MassMethod::ConsensusDirection(triples) => self
                .0
                .calibrate_consensus_record_direction(&ids, shape, &targets, cue, &triples),
            MassMethod::QueryField(anchors, contrasts, turn, rule) => {
                self.0.calibrate_record_query_field(
                    &ids, shape, &targets, cue, &anchors, &contrasts, turn, rule,
                )
            }
            MassMethod::TransportedDirection(sources, contrasts, turn) => {
                self.0.calibrate_transported_record_direction(
                    &ids, shape, &targets, cue, &sources, &contrasts, turn,
                )
            }
            MassMethod::NearbyDirection(sources, contrasts, turn) => {
                self.0.calibrate_nearby_record_direction(
                    &ids, shape, &targets, cue, &sources, &contrasts, turn,
                )
            }
            MassMethod::GuardedDirection(sources, contrasts, turn) => {
                self.0.calibrate_guarded_record_direction(
                    &ids, shape, &targets, cue, &sources, &contrasts, turn,
                )
            }
            MassMethod::Excess => self
                .0
                .calibrate_excess_item_mass(&ids, shape, &targets, cue),
        })
        .map(Self)
        .map_err(error)
    }
}

#[pymethods]
impl BindingReadout {
    fn with_cue_swap(&self, start: &Bound<'_, PyAny>, span: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.0
            .with_cue_swap(dimension(start)?, dimension(span)?)
            .map(Self)
            .map_err(error)
    }

    fn with_cue_swap_site(
        &self,
        start: &Bound<'_, PyAny>,
        span: &Bound<'_, PyAny>,
        offset: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        self.0
            .with_cue_swap_site(dimension(start)?, dimension(span)?, dimension(offset)?)
            .map(Self)
            .map_err(error)
    }

    #[getter]
    fn cue_sites(&self) -> Vec<usize> {
        self.0.cue_sites().into_iter().flatten().collect()
    }

    #[getter]
    fn cue_swap(&self) -> Vec<usize> {
        self.0.cue_swap().into_iter().flatten().collect()
    }

    fn mine_cue_negatives(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<usize>> {
        let (ids, shape, cue) = self.contrast_input(ids, shape, cue)?;
        py.detach(|| self.0.mine_cue_negatives(&ids, shape, cue))
            .map_err(error)
    }

    fn calibrate_cue_contrast(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (ids, shape, cue) = self.contrast_input(ids, shape, cue)?;
        py.detach(|| self.0.calibrate_cue_contrast(&ids, shape, cue))
            .map(Self)
            .map_err(error)
    }

    #[getter]
    fn has_cue_calibration(&self) -> bool {
        self.0.has_cue_calibration()
    }

    #[getter]
    fn calibrated_cue_lags(&self) -> Vec<usize> {
        self.0.calibrated_cue_lags()
    }

    fn cue_match_lags(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<usize>> {
        let (ids, shape, cue) = self.cue_inputs(ids, shape, cue)?;
        py.detach(|| self.0.cue_match_lags(&ids, shape, cue))
            .map_err(error)
    }

    fn cue_contrast_support(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (ids, shape, cue) = self.contrast_input(ids, shape, cue)?;
        let report = py
            .detach(|| self.0.cue_contrast_support(&ids, shape, cue))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }

    fn cue_match_support(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        labels: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let (ids, shape, cue) = self.cue_inputs(ids, shape, cue)?;
        let labels = tokens(labels, shape[0])?;
        let report = py
            .detach(|| self.0.cue_match_support(&ids, shape, &labels, cue))
            .map_err(error)?;
        crate::json::json_to_py(py, &serde_json::to_value(report).map_err(error)?)
    }

    fn calibrate_shared_cue_contrast(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (ids, shape, cue) = self.contrast_input(ids, shape, cue)?;
        py.detach(|| self.0.calibrate_shared_cue_contrast(&ids, shape, cue))
            .map(Self)
            .map_err(error)
    }

    fn calibrate_shared_cue_match(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        labels: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (ids, shape, cue) = self.cue_inputs(ids, shape, cue)?;
        let labels = tokens(labels, shape[0])?;
        py.detach(|| self.0.calibrate_shared_cue_match(&ids, shape, &labels, cue))
            .map(Self)
            .map_err(error)
    }

    fn calibrate_lagged_cue_contrast(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (ids, shape, cue) = self.contrast_input(ids, shape, cue)?;
        py.detach(|| self.0.calibrate_lagged_cue_contrast(&ids, shape, cue))
            .map(Self)
            .map_err(error)
    }

    fn calibrate_lagged_cue_match(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        labels: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (ids, shape, cue) = self.cue_inputs(ids, shape, cue)?;
        let labels = tokens(labels, shape[0])?;
        py.detach(|| self.0.calibrate_lagged_cue_match(&ids, shape, &labels, cue))
            .map(Self)
            .map_err(error)
    }

    fn calibrate_cue_match(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        labels: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (ids, shape, cue) = self.cue_inputs(ids, shape, cue)?;
        let labels = tokens(labels, shape[0])?;
        py.detach(|| self.0.calibrate_cue_match(&ids, shape, &labels, cue))
            .map(Self)
            .map_err(error)
    }

    #[getter]
    fn cue_route_weight(&self) -> Option<f32> {
        self.0.cue_route_weight()
    }

    #[getter]
    fn cue_route_fields(&self) -> Vec<usize> {
        self.0.cue_route_fields().to_vec()
    }

    /// Fit a route over strictly increasing zero-based offsets within each record.
    fn calibrate_cue_route_fields(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        labels: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        fields: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let count = crate::channel_affine::sequence_len(fields)?;
        if count > QueryBindingReadout::MAX_CUE_ROUTE_FIELDS {
            return Err(error("too many cue route fields"));
        }
        let fields = tokens(fields, count)?;
        let (ids, shape, cue) = self.cue_inputs(ids, shape, cue)?;
        let labels = tokens(labels, shape[0])?;
        py.detach(|| {
            self.0
                .calibrate_cue_route_fields(&ids, shape, &labels, cue, &fields)
        })
        .map(Self)
        .map_err(error)
    }

    fn calibrate_cue_route(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        labels: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (ids, shape, cue) = self.cue_inputs(ids, shape, cue)?;
        let labels = tokens(labels, shape[0])?;
        py.detach(|| self.0.calibrate_cue_route(&ids, shape, &labels, cue))
            .map(Self)
            .map_err(error)
    }

    #[getter]
    fn record_contrast_gain(&self) -> f32 {
        self.0.record_contrast_gain()
    }

    #[getter]
    fn record_item_offset(&self) -> Option<usize> {
        self.0.record_item_offset()
    }

    fn calibrate_record_contrast(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        item_offset: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let item_offset = dimension(item_offset)?;
        let (ids, shape, cue) = self.cue_inputs(ids, shape, cue)?;
        let targets = tokens(targets, shape[0])?;
        py.detach(|| {
            self.0
                .calibrate_record_contrast(&ids, shape, &targets, cue, item_offset)
        })
        .map(Self)
        .map_err(error)
    }

    fn cue_match_scores(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let (ids, shape, cue) = self.cue_inputs(ids, shape, cue)?;
        py.detach(|| self.0.cue_match_scores(&ids, shape, cue))
            .map_err(error)
    }

    fn cue_lift_weights(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let (ids, shape, cue) = self.cue_inputs(ids, shape, cue)?;
        py.detach(|| self.0.cue_lift_weights(&ids, shape, cue))
            .map_err(error)
    }

    #[getter]
    fn uses_cue_excess(&self) -> bool {
        self.0.uses_cue_excess()
    }

    #[getter]
    fn uses_cue_match(&self) -> bool {
        self.0.uses_cue_match()
    }

    #[pyo3(signature=(ids,shape,targets,cue,*,match_cue))]
    fn calibrate_guarded_item_mass(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        match_cue: bool,
    ) -> PyResult<Self> {
        self.fit_mass(py, ids, shape, targets, cue, MassMethod::Guarded(match_cue))
    }

    #[getter]
    fn item_mass_gain(&self) -> f32 {
        self.0.item_mass_gain()
    }

    #[getter]
    fn item_mass_mix(&self) -> f32 {
        self.0.item_mass_mix()
    }

    fn calibrate_excess_item_mass(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        self.fit_mass(py, ids, shape, targets, cue, MassMethod::Excess)
    }

    #[getter]
    fn record_mass_mix(&self) -> f32 {
        self.0.record_mass_mix()
    }

    #[getter]
    fn record_alias_rule(&self) -> Option<&'static str> {
        self.0.record_alias_rule().map(|rule| rule.name())
    }

    #[getter]
    fn record_alias_gain(&self) -> f32 {
        self.0.record_alias_gain()
    }

    fn calibrate_record_aliases(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        rule: &str,
    ) -> PyResult<Self> {
        let rule = st_nn::causal_lm::QueryRecordAlias::from_name(rule).map_err(error)?;
        self.fit_mass(py, ids, shape, targets, cue, MassMethod::Alias(rule))
    }

    #[getter]
    fn record_boundary_rule(&self) -> Option<&'static str> {
        self.0.record_boundary_rule().map(|rule| rule.name())
    }

    #[getter]
    fn record_boundary_gain(&self) -> f32 {
        self.0.record_boundary_gain()
    }

    #[getter]
    fn record_boundary_reject(&self) -> Option<usize> {
        self.0.record_boundary_reject()
    }

    #[getter]
    fn record_boundary_pivot(&self) -> Option<f32> {
        self.0.record_boundary_pivot()
    }

    #[getter]
    fn record_direction_gain(&self) -> f32 {
        self.0.record_direction_gain()
    }

    #[getter]
    fn uses_fused_record_direction(&self) -> bool {
        self.0.uses_fused_record_direction()
    }

    #[getter]
    fn record_direction_pairs(&self) -> Vec<usize> {
        self.0.record_direction_pairs().to_vec()
    }

    #[getter]
    fn record_direction_triples(&self) -> Vec<usize> {
        self.0.record_direction_triples().to_vec()
    }

    #[getter]
    fn record_query_field_anchors(&self) -> Vec<usize> {
        self.0.record_query_field_anchors().to_vec()
    }

    #[getter]
    fn record_query_field_contrasts(&self) -> Vec<usize> {
        self.0.record_query_field_contrasts().to_vec()
    }

    #[getter]
    fn record_query_field_rule(&self) -> Option<&'static str> {
        self.0.record_query_field_rule().map(|r| r.name())
    }

    #[getter]
    fn record_query_field_max_turn(&self) -> Option<f64> {
        self.0.record_query_field_max_turn()
    }

    #[getter]
    fn record_query_fallback_gain(&self) -> Option<f32> {
        self.0.record_query_fallback_gain()
    }

    /// Only fill missing reference keys, never override a disagreement.
    fn with_record_query_fallback(&self, field: &BindingReadout) -> PyResult<Self> {
        self.0
            .with_record_query_fallback(&field.0)
            .map(Self)
            .map_err(error)
    }

    /// Return supported (anchor, reference) pairs, excluding contrast anchors.
    fn resolve_record_directions(
        &self,
        py: Python<'_>,
        sources: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<usize>> {
        self.resolve_record_directions_with_rule(
            py,
            sources,
            contrasts,
            st_nn::causal_lm::QuerySourceRule::StrongTangent.name(),
        )
    }

    /// Change the support vote only, leaving the deployed readout untouched.
    fn resolve_record_directions_with_rule(
        &self,
        py: Python<'_>,
        sources: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
        rule: &str,
    ) -> PyResult<Vec<usize>> {
        let rule = st_nn::causal_lm::QuerySourceRule::from_name(rule).map_err(error)?;
        let sources = direction_ids(sources, 5)?;
        let contrasts = direction_ids(contrasts, 3)?;
        py.detach(|| {
            self.0
                .resolve_record_directions_with_rule(&sources, &contrasts, rule)
        })
        .map_err(error)
    }

    /// Require both tangent preferences to survive max_turn radians of relative drift.
    fn resolve_record_directions_with_drift(
        &self,
        py: Python<'_>,
        sources: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
        max_turn: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<usize>> {
        reject_bool(max_turn)?;
        let angle = max_turn.extract::<f64>()?;
        let sources = direction_ids(sources, 5)?;
        let contrasts = direction_ids(contrasts, 3)?;
        py.detach(|| {
            self.0
                .resolve_record_directions_with_drift(&sources, &contrasts, angle)
        })
        .map_err(error)
    }

    /// Fit a directional correction. The checkpoint includes the reference IDs.
    fn calibrate_record_direction(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        self.fit_mass(
            py,
            ids,
            shape,
            targets,
            cue,
            MassMethod::AdditiveDirection(direction_ids(pairs, 2)?),
        )
    }

    /// Share the rejection budget with the boundary. Checkpoints include the reference IDs.
    fn calibrate_fused_record_direction(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        self.fit_mass(
            py,
            ids,
            shape,
            targets,
            cue,
            MassMethod::FusedDirection(direction_ids(pairs, 2)?),
        )
    }

    /// Fit a shared gain for selected references and unanimous local fallback.
    #[allow(clippy::too_many_arguments)]
    fn calibrate_guarded_record_direction(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        sources: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
        max_turn: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        reject_bool(max_turn)?;
        let turn = max_turn.extract::<f64>()?;
        self.fit_mass(
            py,
            ids,
            shape,
            targets,
            cue,
            MassMethod::GuardedDirection(
                direction_ids(sources, 5)?,
                direction_ids(contrasts, 3)?,
                turn,
            ),
        )
    }

    /// Limit fallback to the typical distance of known aliases per source pair.
    #[allow(clippy::too_many_arguments)]
    fn calibrate_nearby_record_direction(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        sources: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
        max_turn: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        reject_bool(max_turn)?;
        let turn = max_turn.extract::<f64>()?;
        self.fit_mass(
            py,
            ids,
            shape,
            targets,
            cue,
            MassMethod::NearbyDirection(
                direction_ids(sources, 5)?,
                direction_ids(contrasts, 3)?,
                turn,
            ),
        )
    }

    /// Require local references to agree with nearby transported alias directions.
    #[allow(clippy::too_many_arguments)]
    fn calibrate_transported_record_direction(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        sources: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
        max_turn: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        reject_bool(max_turn)?;
        let turn = max_turn.extract::<f64>()?;
        self.fit_mass(
            py,
            ids,
            shape,
            targets,
            cue,
            MassMethod::TransportedDirection(
                direction_ids(sources, 5)?,
                direction_ids(contrasts, 3)?,
                turn,
            ),
        )
    }

    /// Compare the cue itself against a separate bank of labeled neighbors.
    #[allow(clippy::too_many_arguments)]
    fn calibrate_record_query_field(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        anchors: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
        max_turn: &Bound<'_, PyAny>,
        rule: &str,
    ) -> PyResult<Self> {
        reject_bool(max_turn)?;
        let turn = max_turn.extract::<f64>()?;
        let rule = st_nn::causal_lm::QueryFieldRule::from_name(rule).map_err(error)?;
        self.fit_mass(
            py,
            ids,
            shape,
            targets,
            cue,
            MassMethod::QueryField(
                direction_ids(anchors, 1)?,
                direction_ids(contrasts, 3)?,
                turn,
                rule,
            ),
        )
    }

    /// Require two agreeing references per anchor. Checkpoints include the reference IDs.
    fn calibrate_consensus_record_direction(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        triples: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        self.fit_mass(
            py,
            ids,
            shape,
            targets,
            cue,
            MassMethod::ConsensusDirection(direction_ids(triples, 3)?),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn calibrate_record_boundary(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        reject: &Bound<'_, PyAny>,
        rule: &str,
    ) -> PyResult<Self> {
        let rule = st_nn::causal_lm::QueryRecordBoundary::from_name(rule).map_err(error)?;
        self.fit_mass(
            py,
            ids,
            shape,
            targets,
            cue,
            MassMethod::Boundary(dimension(reject)?, rule),
        )
    }

    fn read_batch_size(
        &self,
        rows: &Bound<'_, PyAny>,
        steps: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        self.0
            .read_batch_size(dimension(rows)?, dimension(steps)?, dimension(cue)?)
            .map_err(error)
    }

    #[getter]
    fn cue_response(&self) -> Option<&'static str> {
        self.0.cue_response().map(|kind| kind.name())
    }

    #[getter]
    fn cue_response_mix(&self) -> f32 {
        self.0.cue_response_mix()
    }

    fn calibrate_cue_response(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        kind: &str,
    ) -> PyResult<Self> {
        let kind = st_nn::causal_lm::QueryCueResponse::from_name(kind).map_err(error)?;
        self.fit_mass(py, ids, shape, targets, cue, MassMethod::CueResponse(kind))
    }

    fn calibrate_record_mass(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        self.fit_mass(py, ids, shape, targets, cue, MassMethod::Record)
    }

    fn calibrate_adaptive_item_mass(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        self.fit_mass(py, ids, shape, targets, cue, MassMethod::Adaptive)
    }

    fn calibrate_item_mass(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        self.fit_mass(py, ids, shape, targets, cue, MassMethod::Original)
    }

    #[getter]
    fn pairs(&self) -> Vec<usize> {
        self.0.pairs().to_vec()
    }
    #[getter]
    fn parameters(&self) -> Vec<f32> {
        self.0.parameters().to_vec()
    }
    #[getter]
    fn offsets(&self) -> Vec<f32> {
        self.0.offsets().to_vec()
    }

    fn checkpoint_with_id<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, String)> {
        let (raw, pin) = py.detach(|| self.0.checkpoint()).map_err(error)?;
        Ok((PyBytes::new(py, &raw), pin))
    }

    fn forward(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let shape = super::super::shape(shape)?;
        let ids = tokens(ids, self.0.input_count(shape).map_err(error)?)?;
        let cue = dimension(cue)?;
        py.detach(|| self.0.forward(&ids, shape, cue))
            .map(|r| (r.logits.data().to_vec(), r.weights))
            .map_err(error)
    }

    /// One read: logits, expert weights, effective cue weights and lags.
    #[allow(clippy::type_complexity)]
    fn forward_with_cue(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<usize>)> {
        let shape = super::super::shape(shape)?;
        let ids = tokens(ids, self.0.input_count(shape).map_err(error)?)?;
        let cue = dimension(cue)?;
        py.detach(|| self.0.forward_with_cue(&ids, shape, cue))
            .map(|(r, lift, lags)| (r.logits.data().to_vec(), r.weights, lift, lags))
            .map_err(error)
    }

    fn cached(
        &self,
        py: Python<'_>,
        context: &BlendContext,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let cue = dimension(cue)?;
        py.detach(|| self.0.cached(&context.0, cue))
            .map(|r| (r.logits.data().to_vec(), r.weights))
            .map_err(error)
    }
}

struct MatchedCalibration {
    ids: Vec<usize>,
    shape: [usize; 2],
    targets: Vec<usize>,
    pairs: Vec<usize>,
    cue: usize,
    params: Vec<f32>,
}

impl PyBlend {
    fn calibration_rows(
        &self,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        parameters: &Bound<'_, PyAny>,
    ) -> PyResult<MatchedCalibration> {
        let shape = super::super::shape(shape)?;
        let ids = tokens(ids, self.0.input_count(shape, true).map_err(error)?)?;
        let targets = tokens(targets, shape[0])?;
        let pairs = self.mass_pairs(pairs)?;
        let cue = dimension(cue)?;
        let n = self.binding_attention_parameter_count()?;
        let params = sequence(parameters, n, n)?;
        Ok(MatchedCalibration {
            ids,
            shape,
            targets,
            pairs,
            cue,
            params,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_attention_impl(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        matched: bool,
    ) -> PyResult<Vec<f32>> {
        let shape = super::super::shape(shape)?;
        let ids = tokens(ids, self.0.input_count(shape, true).map_err(error)?)?;
        let targets = tokens(targets, shape[0])?;
        let pairs = self.mass_pairs(pairs)?;
        let cue = dimension(cue)?;
        let fit = if matched {
            QueryGeometryBlend::fit_matched_binding_attention
        } else {
            QueryGeometryBlend::fit_binding_attention
        };
        py.detach(|| fit(&self.0, &ids, shape, &targets, &pairs, cue))
            .map_err(error)
    }

    fn binding_inputs(
        &self,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
    ) -> PyResult<BindingInputs> {
        let rows = dimension(batch)?;
        let pairs = self.mass_pairs(pairs)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let size = self
            .0
            .binding_feature_count(rows, pairs.len())
            .map_err(error)?;
        Ok(BindingInputs {
            rows,
            pairs,
            features: sequence(features, size, size)?,
            logits: sequence(logits, n, n)?,
        })
    }

    fn binding_map(&self, weights: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
        let k = self.0.binding_weight_count().map_err(error)?;
        sequence(weights, k, k)
    }

    fn discovery_inputs(
        &self,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        min_contexts: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<usize>, [usize; 2], usize)> {
        let shape = super::super::shape(shape)?;
        let min = dimension(min_contexts)?;
        let n = self
            .0
            .mass_discovery_input_count(shape, min)
            .map_err(error)?;
        Ok((tokens(windows, n)?, shape, min))
    }

    fn mass_pairs(&self, pairs: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let n = crate::channel_affine::sequence_len(pairs)?;
        if n > self.0.pair_mass_logit_count(1).map_err(error)? {
            return Err(error("too many vocabulary pair IDs"));
        }
        tokens(pairs, n)
    }

    fn teaching_ids(
        &self,
        windows: &Bound<'_, PyAny>,
        shape: [usize; 2],
        pair: f64,
        contrast: f64,
    ) -> PyResult<Vec<usize>> {
        let n = self
            .0
            .expert_contrast_input_count(shape, pair, contrast)
            .map_err(error)?;
        tokens(windows, n)
    }
}

#[pymethods]
impl PyBlend {
    #[getter]
    fn feature_kind(&self) -> &'static str {
        self.0.feature_kind()
    }
    #[getter]
    fn query_axis(&self) -> Option<usize> {
        self.0.query_axis()
    }
    #[getter]
    fn query_directions(&self) -> Option<Vec<f32>> {
        self.0.query_directions().map(<[f32]>::to_vec)
    }
    /// Append zero-initialized slopes for current versus strict-prefix V agreement.
    fn with_value_alignment(&self, mode: &str) -> PyResult<Self> {
        let mode = st_nn::causal_lm::QueryValueAlignment::parse(mode).map_err(error)?;
        self.0.with_value_alignment(mode).map(Self).map_err(error)
    }
    fn without_value_alignment(&self) -> PyResult<Self> {
        self.0.without_value_alignment().map(Self).map_err(error)
    }
    #[pyo3(signature=(*,magnitude_only=false))]
    fn with_amplitude_interaction(&self, magnitude_only: bool) -> PyResult<Self> {
        self.0
            .with_amplitude_interaction(magnitude_only)
            .map(Self)
            .map_err(error)
    }
    fn without_amplitude_interaction(&self) -> PyResult<Self> {
        self.0
            .without_amplitude_interaction()
            .map(Self)
            .map_err(error)
    }
    /// Replace the amplitude column by offset + slope * projected_query**2.
    fn with_amplitude_proxy(&self, offset: f32, slope: f32) -> PyResult<Self> {
        self.0
            .with_amplitude_proxy(offset, slope)
            .map(Self)
            .map_err(error)
    }
    /// Learn the supported query directions from two matched binding probes.
    fn fit_pair_alignment(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        source: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
    ) -> PyResult<Alignment> {
        let rows = dimension(batch)?;
        let pairs = self.mass_pairs(pairs)?;
        let n = self
            .0
            .binding_feature_count(rows, pairs.len())
            .map_err(error)?;
        let source = sequence(source, n, n)?;
        let target = sequence(target, n, n)?;
        py.detach(|| self.0.fit_pair_alignment(rows, &pairs, &source, &target))
            .map(Alignment)
            .map_err(error)
    }

    /// Rotate Q, K, gates and selector in one immutable, checkpointable copy.
    fn with_query_frame(&self, py: Python<'_>, frame: &Bound<'_, PyAny>) -> PyResult<Self> {
        let n = self.0.binding_weight_count().map_err(error)?;
        let values = sequence(frame, n, n)?;
        py.detach(|| self.0.with_query_frame(&values))
            .map(Self)
            .map_err(error)
    }

    /// Move an existing bilinear readout into the same head-local frame.
    fn transport_pair_binding(
        &self,
        py: Python<'_>,
        weights: &Bound<'_, PyAny>,
        frame: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let n = self.0.binding_weight_count().map_err(error)?;
        let weights = sequence(weights, n, n)?;
        let frame = sequence(frame, n, n)?;
        py.detach(|| self.0.transport_pair_binding(&weights, &frame))
            .map_err(error)
    }

    fn with_query_directions(&self, directions: &Bound<'_, PyAny>) -> PyResult<Self> {
        let n = self.0.query_direction_count().map_err(error)?;
        let values = sequence(directions, n, n)?;
        self.0
            .with_query_directions(&values)
            .map(Self)
            .map_err(error)
    }
    /// Learn bounded query directions from training pairs and reset the selector coefficients.
    #[pyo3(signature=(windows,shape,*,pair_mix))]
    fn fit_query_directions(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        pair_mix: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let shape = super::super::shape(shape)?;
        let mix = control(pair_mix)?;
        self.0.query_direction_count().map_err(error)?;
        let count = self.0.calibration_input_count(shape, mix).map_err(error)?;
        let ids = tokens(windows, count)?;
        py.detach(|| self.0.fit_query_directions(&ids, shape, mix))
            .map(Self)
            .map_err(error)
    }
    /// Use a signed bounded component of each head's current query.
    fn with_query_axis(&self, axis: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.0
            .with_query_axis(dimension(axis)?)
            .map(Self)
            .map_err(error)
    }
    #[pyo3(signature=(slopes,*,magnitude_only=false))]
    fn with_key_residual(&self, slopes: &Bound<'_, PyAny>, magnitude_only: bool) -> PyResult<Self> {
        let n = self.0.key_residual_count().map_err(error)?;
        let slopes = sequence(slopes, n, n)?;
        self.0
            .with_key_residual(&slopes, magnitude_only)
            .map(Self)
            .map_err(error)
    }
    fn without_key_residual(&self) -> PyResult<Self> {
        self.0.without_key_residual().map(Self).map_err(error)
    }
    #[pyo3(signature=(slopes,*,radius_squared=false))]
    fn with_quadratic_residual(
        &self,
        slopes: &Bound<'_, PyAny>,
        radius_squared: bool,
    ) -> PyResult<Self> {
        let n = self.0.quadratic_residual_count().map_err(error)?;
        let slopes = sequence(slopes, n, n)?;
        self.0
            .with_quadratic_residual(&slopes, radius_squared)
            .map(Self)
            .map_err(error)
    }
    fn without_quadratic_residual(&self) -> PyResult<Self> {
        self.0.without_quadratic_residual().map(Self).map_err(error)
    }
    fn without_query_bias(&self) -> Self {
        Self(self.0.without_query_bias())
    }
    fn with_key_tilt(&self) -> Self {
        Self(self.0.with_key_tilt())
    }
    #[getter]
    fn uses_key_tilt(&self) -> bool {
        self.0.uses_key_tilt()
    }
    #[getter]
    fn parameters(&self) -> Vec<f32> {
        self.0.parameters().to_vec()
    }
    fn checkpoint_with_id<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyBytes>, String)> {
        let (raw, pin) = py.detach(|| self.0.checkpoint()).map_err(error)?;
        Ok((PyBytes::new(py, &raw), pin))
    }
    #[pyo3(signature=(ids,shape,*,last_only=false))]
    fn forward(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        last_only: bool,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        self.read(py, ids, shape, last_only, QueryBlendMode::Soft)
    }
    #[pyo3(signature=(ids,shape,*,last_only=false))]
    fn forward_top1(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        last_only: bool,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        self.read(py, ids, shape, last_only, QueryBlendMode::Top1)
    }
    #[pyo3(signature=(ids,shape,*,retain,last_only=false))]
    fn forward_key_margin(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        retain: &Bound<'_, PyAny>,
        last_only: bool,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let mode = QueryBlendMode::key_margin(control(retain)?).map_err(error)?;
        self.read(py, ids, shape, last_only, mode)
    }
    #[pyo3(signature=(windows,shape,*,labels=None))]
    fn loss_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        labels: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<BlendLoss> {
        let shape = super::super::shape(shape)?;
        let n = self
            .0
            .loss_input_count(shape, labels.is_some())
            .map_err(error)?;
        let ids = tokens(windows, n)?;
        let labels = loss_labels(labels, n)?;
        py.detach(|| self.0.loss_gradients(&ids, shape, labels.as_deref()))
            .map(BlendLoss)
            .map_err(error)
    }
    /// Infer flat answer pairs from training windows. Empty means abstention.
    fn discover_mass_pairs(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        min_contexts: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<usize>> {
        let (ids, shape, min) = self.discovery_inputs(windows, shape, min_contexts)?;
        py.detach(|| self.0.discover_mass_pairs(&ids, shape, min))
            .map_err(error)
    }
    /// Require supervised [off-A, on-A, off-B, on-B] quartets; empty means abstention.
    fn discover_controlled_mass_pairs(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        min_contexts: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<usize>> {
        let (ids, shape, min) = self.discovery_inputs(windows, shape, min_contexts)?;
        py.detach(|| self.0.discover_controlled_mass_pairs(&ids, shape, min))
            .map_err(error)
    }
    /// Use candidate odds inside the pairs while retaining reference masses.
    fn pair_mass_logits(
        &self,
        py: Python<'_>,
        reference: &Bound<'_, PyAny>,
        candidate: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let n = self.0.pair_mass_logit_count(1).map_err(error)?;
        let pairs = self.mass_pairs(pairs)?;
        let reference = sequence(reference, n, n)?;
        let candidate = sequence(candidate, n, n)?;
        py.detach(|| self.0.pair_mass_logits(&reference, &candidate, &pairs))
            .map_err(error)
    }

    /// Two ordered projections of [batch, vocabulary] logits in one Rust call.
    #[allow(clippy::too_many_arguments)]
    fn compose_pair_mass_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        reference: &Bound<'_, PyAny>,
        first: &Bound<'_, PyAny>,
        first_pairs: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        second_pairs: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let left = self.mass_pairs(first_pairs)?;
        let right = self.mass_pairs(second_pairs)?;
        let reference = sequence(reference, n, n)?;
        let first = sequence(first, n, n)?;
        let second = sequence(second, n, n)?;
        py.detach(|| {
            self.0
                .compose_pair_mass_logits(rows, &reference, &first, &left, &second, &right)
        })
        .map_err(error)
    }

    /// Return (threshold, mean CE saved) on separate calibration rows.
    #[allow(clippy::too_many_arguments)]
    fn fit_soft_switch_gate(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        baseline: &Bound<'_, PyAny>,
        candidate: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        alternatives: &Bound<'_, PyAny>,
        probabilities: &Bound<'_, PyAny>,
    ) -> PyResult<(f64, f64)> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let targets = tokens(targets, rows)?;
        let alternatives = tokens(alternatives, rows)?;
        let probabilities = row_controls(probabilities, rows)?;
        let baseline = sequence(baseline, n, n)?;
        let candidate = sequence(candidate, n, n)?;
        py.detach(|| {
            self.0.fit_soft_switch_gate(
                rows,
                &baseline,
                &candidate,
                &targets,
                &alternatives,
                &probabilities,
            )
        })
        .map(Into::into)
        .map_err(error)
    }

    /// Take changed unique winners only above the fitted margin-share threshold.
    fn switch_gate_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        baseline: &Bound<'_, PyAny>,
        candidate: &Bound<'_, PyAny>,
        threshold: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let threshold = control(threshold)?;
        let baseline = sequence(baseline, n, n)?;
        let candidate = sequence(candidate, n, n)?;
        py.detach(|| {
            self.0
                .switch_gate_logits(rows, &baseline, &candidate, threshold)
        })
        .map_err(error)
    }

    /// Fit item offsets from aligned pre/post-head matched calibration reads.
    fn fit_matched_binding_prior(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        reference: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let pairs = self.mass_pairs(pairs)?;
        let targets = tokens(targets, rows)?;
        let reference = sequence(reference, n, n)?;
        let logits = sequence(logits, n, n)?;
        py.detach(|| {
            self.0
                .fit_matched_binding_prior(rows, &reference, &logits, &targets, &pairs)
        })
        .map_err(error)
    }

    /// Apply frozen offsets to post-head reads in the original item order.
    fn binding_prior_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        offsets: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let pairs = self.mass_pairs(pairs)?;
        let k = pairs.len() / 2;
        let offsets = sequence(offsets, k, k)?;
        let logits = sequence(logits, n, n)?;
        py.detach(|| self.0.binding_prior_logits(rows, &logits, &pairs, &offsets))
            .map_err(error)
    }

    /// Scale between-pair masses and within-pair odds from a single read.
    fn pair_scale_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        between: &Bound<'_, PyAny>,
        within: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let scales = [control(between)?, control(within)?];
        let pairs = self.mass_pairs(pairs)?;
        let logits = sequence(logits, n, n)?;
        py.detach(|| self.0.pair_scale_logits(rows, &logits, &pairs, scales))
            .map_err(error)
    }

    /// Full-batch detached KL fit. Return (between, within) in [0,4].
    #[pyo3(signature=(batch, logits, teacher_logits, pairs, *, tied=false))]
    fn fit_pair_scales(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        teacher_logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        tied: bool,
    ) -> PyResult<(f64, f64)> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let pairs = self.mass_pairs(pairs)?;
        let logits = sequence(logits, n, n)?;
        let teacher = sequence(teacher_logits, n, n)?;
        py.detach(|| {
            self.0
                .fit_pair_scales(rows, &logits, &teacher, &pairs, tied)
        })
        .map(|[a, b]| (a, b))
        .map_err(error)
    }

    /// Final soft logits and the primary selector signal from the same pass.
    fn forward_pair_rows(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let shape = super::super::shape(shape)?;
        let ids = tokens(ids, self.0.input_count(shape, true).map_err(error)?)?;
        py.detach(|| self.0.forward_pair_rows(&ids, shape))
            .map(|(z, s)| (z.data().to_vec(), s))
            .map_err(error)
    }

    /// One final read: logits, selector signals and ordered V contrasts.
    fn forward_pair_evidence(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let shape = super::super::shape(shape)?;
        let pairs = self.mass_pairs(pairs)?;
        let ids = tokens(ids, self.0.input_count(shape, true).map_err(error)?)?;
        py.detach(|| self.0.forward_pair_evidence(&ids, shape, &pairs))
            .map(|(z, s, v)| (z.data().to_vec(), s, v))
            .map_err(error)
    }

    /// Also read the cue and two candidate slots at three zero-based positions.
    #[allow(clippy::type_complexity)]
    fn forward_pair_binding(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        positions: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let shape = super::super::shape(shape)?;
        let pairs = self.mass_pairs(pairs)?;
        let positions = binding_positions(positions)?;
        let ids = tokens(ids, self.0.input_count(shape, true).map_err(error)?)?;
        py.detach(|| self.0.forward_pair_binding(&ids, shape, &pairs, positions))
            .map(|(z, s, v, f)| (z.data().to_vec(), s, v, f))
            .map_err(error)
    }

    fn fit_pair_binding(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let targets = tokens(targets, d.rows)?;
        py.detach(|| {
            self.0
                .fit_pair_binding(d.rows, &d.logits, &targets, &d.pairs, &d.features)
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn calibrate_pair_binding(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
    ) -> PyResult<BindingCalibration> {
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let targets = tokens(targets, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.calibrate_pair_binding(
                d.rows,
                &d.logits,
                &targets,
                &d.pairs,
                &d.features,
                &weights,
            )
        })
        .map(BindingCalibration)
        .map_err(error)
    }

    fn binding_pair_commitments(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        py.detach(|| {
            self.0
                .binding_pair_commitments(d.rows, &d.logits, &d.pairs, &d.features)
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_pair_binding_profile(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
    ) -> PyResult<(f64, f64)> {
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let targets = tokens(targets, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.fit_pair_binding_profile(
                d.rows,
                &d.logits,
                &targets,
                &d.pairs,
                &d.features,
                &weights,
            )
        })
        .map(Into::into)
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn profiled_binding_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        gains: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let gains = binding_gains(gains)?;
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.profiled_binding_logits(
                d.rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights,
                gains,
            )
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn guarded_binding_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        gains: &Bound<'_, PyAny>,
        reference_gain: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let reference_gain = control(reference_gain)?;
        let gains = binding_gains(gains)?;
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.guarded_binding_logits(
                d.rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights,
                gains,
                reference_gain,
            )
        })
        .map_err(error)
    }

    fn binding_source_affinity_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        affinities: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let targets = row_controls(affinities, rows)?;
        let pairs = self.mass_pairs(pairs)?;
        let logits = sequence(logits, n, n)?;
        py.detach(|| {
            self.0
                .binding_source_affinity_logits(rows, &logits, &pairs, &targets)
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn supported_binding_mix_weights(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        route: &Bound<'_, PyAny>,
        pooled: &Bound<'_, PyAny>,
        conditional: &Bound<'_, PyAny>,
        coordinates: &Bound<'_, PyAny>,
        anchors: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let rows = dimension(batch)?;
        self.0.pair_mass_logit_count(rows).map_err(error)?;
        let route = row_controls(route, rows)?;
        let pooled = binding_gains(pooled)?;
        let conditional = binding_gains(conditional)?;
        let coordinates = row_controls(coordinates, rows)?;
        let anchors = binding_gains(anchors)?;
        py.detach(|| {
            self.0.supported_binding_mix_weights(
                rows,
                &route,
                pooled,
                conditional,
                &coordinates,
                anchors,
            )
        })
        .map_err(error)
    }

    /// Learn a partial item correspondence from trusted slot pairs and binding features.
    fn fit_binding_input_transport(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        slot_ids: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
    ) -> PyResult<BindingTransport> {
        let rows = dimension(batch)?;
        let pairs = self.mass_pairs(pairs)?;
        let size = self
            .0
            .binding_feature_count(rows, pairs.len())
            .map_err(error)?;
        let ids = tokens(slot_ids, 2 * rows)?;
        let features = sequence(features, size, size)?;
        py.detach(|| {
            self.0
                .fit_binding_input_transport(rows, &pairs, &ids, &features)
        })
        .map(BindingTransport)
        .map_err(error)
    }

    fn binding_attention_parameter_count(&self) -> PyResult<usize> {
        self.0.binding_attention_parameter_count().map_err(error)
    }

    fn fit_binding_attention(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        self.fit_attention_impl(py, ids, shape, targets, pairs, cue, false)
    }

    fn fit_matched_binding_attention(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        self.fit_attention_impl(py, ids, shape, targets, pairs, cue, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn calibrate_matched_binding_attention(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        parameters: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let x = self.calibration_rows(ids, shape, targets, pairs, cue, parameters)?;
        py.detach(|| {
            self.0.calibrate_matched_binding_attention(
                &x.ids, x.shape, &x.targets, &x.pairs, x.cue, &x.params,
            )
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn calibrate_binding_readout(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        parameters: &Bound<'_, PyAny>,
    ) -> PyResult<BindingReadout> {
        let x = self.calibration_rows(ids, shape, targets, pairs, cue, parameters)?;
        py.detach(|| {
            self.0
                .calibrate_binding_readout(&x.ids, x.shape, &x.targets, &x.pairs, x.cue, &x.params)
        })
        .map(BindingReadout)
        .map_err(error)
    }

    fn restore_binding_readout(
        &self,
        py: Python<'_>,
        payload: &Bound<'_, PyBytes>,
        expected_id: &Bound<'_, PyAny>,
    ) -> PyResult<BindingReadout> {
        let pin = session_input::pin(expected_id)?;
        let bytes = payload.as_bytes();
        py.detach(|| self.0.restore_binding_readout(bytes, &pin))
            .map(BindingReadout)
            .map_err(error)
    }

    fn forward_binding_attention(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        parameters: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let shape = super::super::shape(shape)?;
        let ids = tokens(ids, self.0.input_count(shape, true).map_err(error)?)?;
        let pairs = self.mass_pairs(pairs)?;
        let cue = dimension(cue)?;
        let n = self.binding_attention_parameter_count()?;
        let params = sequence(parameters, n, n)?;
        py.detach(|| {
            self.0
                .forward_binding_attention(&ids, shape, &pairs, cue, &params)
        })
        .map(|r| (r.logits.data().to_vec(), r.weights))
        .map_err(error)
    }

    /// Centered agreement with the input embeddings of [left, right] token IDs per row.
    fn binding_input_alignments(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        slot_ids: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let rows = dimension(batch)?;
        let pairs = self.mass_pairs(pairs)?;
        let size = self
            .0
            .binding_feature_count(rows, pairs.len())
            .map_err(error)?;
        let ids = tokens(slot_ids, 2 * rows)?;
        let features = sequence(features, size, size)?;
        py.detach(|| {
            self.0
                .binding_input_alignments(rows, &pairs, &ids, &features)
        })
        .map_err(error)
    }

    /// Half the projected item-support range per row, before binding.
    fn binding_item_spreads(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let rows = dimension(batch)?;
        let pairs = self.mass_pairs(pairs)?;
        let size = self
            .0
            .binding_feature_count(rows, pairs.len())
            .map_err(error)?;
        let features = sequence(features, size, size)?;
        py.detach(|| self.0.binding_item_spreads(rows, &pairs, &features))
            .map_err(error)
    }

    fn binding_source_affinities(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let pairs = self.mass_pairs(pairs)?;
        let logits = sequence(logits, n, n)?;
        py.detach(|| self.0.binding_source_affinities(rows, &logits, &pairs))
            .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,pairs,features,weights,reference_gain,*,coordinates=None))]
    fn binding_curve_factors(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        reference_gain: &Bound<'_, PyAny>,
        coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<f64>> {
        let r = control(reference_gain)?;
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let coordinates = curve_coordinates(coordinates, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.binding_curve_factors_on(
                d.rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights,
                r,
                coordinates.as_deref(),
            )
        })
        .map_err(error)
    }

    #[staticmethod]
    fn select_binding_curve_groups(
        py: Python<'_>,
        factors: &Bound<'_, PyAny>,
        known_rows: &Bound<'_, PyAny>,
        group_rows: &Bound<'_, PyAny>,
        budget: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<usize>> {
        let known = dimension(known_rows)?;
        let group = dimension(group_rows)?;
        let budget = dimension(budget)?;
        let n = crate::channel_affine::sequence_len(factors)?;
        if n > 2 * QueryGeometryBlend::MAX_BINDING_DESIGN_ROWS || !n.is_multiple_of(2) {
            return Err(error("expected bounded pairs of curve factors"));
        }
        let values = (0..n)
            .map(|i| control(&factors.get_item(i)?))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| QueryGeometryBlend::select_binding_curve_groups(&values, known, group, budget))
            .map_err(error)
    }

    fn binding_pair_concordances(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0
                .binding_pair_concordances(d.rows, &d.logits, &d.pairs, &d.features, &weights)
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_pair_binding_concordance(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
    ) -> PyResult<(f64, f64)> {
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let targets = tokens(targets, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.fit_pair_binding_concordance(
                d.rows,
                &d.logits,
                &targets,
                &d.pairs,
                &d.features,
                &weights,
            )
        })
        .map(Into::into)
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,pairs,features,weights,gains,*,reference_gain=None))]
    fn concordant_binding_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        gains: &Bound<'_, PyAny>,
        reference_gain: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<f32>> {
        let reference_gain = reference_gain.map(control).transpose()?;
        let gains = binding_gains(gains)?;
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.concordant_binding_logits(
                d.rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights,
                gains,
                reference_gain,
            )
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,targets,pairs,features,weights,*,reference_gain=None))]
    fn fit_pair_binding_opposition(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        reference_gain: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(f64, f64)> {
        let reference_gain = reference_gain.map(control).transpose()?;
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let targets = tokens(targets, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| match reference_gain {
            Some(r) => self.0.fit_pair_binding_opposition_at(
                d.rows,
                &d.logits,
                &targets,
                &d.pairs,
                &d.features,
                &weights,
                r,
            ),
            None => self.0.fit_pair_binding_opposition(
                d.rows,
                &d.logits,
                &targets,
                &d.pairs,
                &d.features,
                &weights,
            ),
        })
        .map(Into::into)
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn opposition_binding_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        gains: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let gains = binding_gains(gains)?;
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.opposition_binding_logits(
                d.rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights,
                gains,
            )
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,targets,pairs,features,weights,*,reference_gain=None,coordinates=None))]
    fn fit_pair_binding_curve(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        reference_gain: Option<&Bound<'_, PyAny>>,
        coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(f64, f64, f64)> {
        let reference_gain = reference_gain.map(control).transpose()?;
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let coordinates = curve_coordinates(coordinates, d.rows)?;
        let targets = tokens(targets, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.fit_pair_binding_curve_on(
                d.rows,
                &d.logits,
                &targets,
                &d.pairs,
                &d.features,
                &weights,
                reference_gain,
                coordinates.as_deref(),
            )
        })
        .map(Into::into)
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,pairs,features,weights,gains,*,coordinates=None))]
    fn curved_binding_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        gains: &Bound<'_, PyAny>,
        coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<f32>> {
        let gains = binding_gains(gains)?;
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let coordinates = curve_coordinates(coordinates, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.curved_binding_logits_on(
                d.rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights,
                gains,
                coordinates.as_deref(),
            )
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,targets,pairs,features,weights,first,second,*,first_coordinates=None,second_coordinates=None))]
    fn fit_pair_binding_mix(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        first_coordinates: Option<&Bound<'_, PyAny>>,
        second_coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let curves = [binding_gains(first)?, binding_gains(second)?];
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let x = curve_coordinates(first_coordinates, d.rows)?;
        let y = curve_coordinates(second_coordinates, d.rows)?;
        let targets = tokens(targets, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.fit_pair_binding_mix(
                d.rows,
                &d.logits,
                &targets,
                &d.pairs,
                &d.features,
                &weights,
                curves,
                [x.as_deref(), y.as_deref()],
            )
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,pairs,features,weights,first,second,second_weight,*,first_coordinates=None,second_coordinates=None))]
    fn mixed_binding_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        second_weight: &Bound<'_, PyAny>,
        first_coordinates: Option<&Bound<'_, PyAny>>,
        second_coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<f32>> {
        let curves = [binding_gains(first)?, binding_gains(second)?];
        let weight = control(second_weight)?;
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let x = curve_coordinates(first_coordinates, d.rows)?;
        let y = curve_coordinates(second_coordinates, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.mixed_binding_logits(
                d.rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights,
                curves,
                [x.as_deref(), y.as_deref()],
                weight,
            )
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,targets,pairs,features,weights,first,second,route,*,first_coordinates=None,second_coordinates=None))]
    fn fit_pair_binding_router(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        route: &Bound<'_, PyAny>,
        first_coordinates: Option<&Bound<'_, PyAny>>,
        second_coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(f64, f64)> {
        let curves = [binding_gains(first)?, binding_gains(second)?];
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let route = row_controls(route, d.rows)?;
        let x = curve_coordinates(first_coordinates, d.rows)?;
        let y = curve_coordinates(second_coordinates, d.rows)?;
        let targets = tokens(targets, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.fit_pair_binding_router(
                d.rows,
                &d.logits,
                &targets,
                &d.pairs,
                &d.features,
                &weights,
                curves,
                [x.as_deref(), y.as_deref()],
                &route,
            )
        })
        .map(Into::into)
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,targets,alternatives,probabilities,pairs,features,weights,first,second,route,*,first_coordinates=None,second_coordinates=None))]
    fn fit_soft_pair_binding_router(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        alternatives: &Bound<'_, PyAny>,
        probabilities: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        route: &Bound<'_, PyAny>,
        first_coordinates: Option<&Bound<'_, PyAny>>,
        second_coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(f64, f64)> {
        let curves = [binding_gains(first)?, binding_gains(second)?];
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let route = row_controls(route, d.rows)?;
        let x = curve_coordinates(first_coordinates, d.rows)?;
        let y = curve_coordinates(second_coordinates, d.rows)?;
        let targets = tokens(targets, d.rows)?;
        let alternatives = tokens(alternatives, d.rows)?;
        let probabilities = row_controls(probabilities, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.fit_soft_pair_binding_router(
                d.rows,
                &d.logits,
                &targets,
                &alternatives,
                &probabilities,
                &d.pairs,
                &d.features,
                &weights,
                curves,
                [x.as_deref(), y.as_deref()],
                &route,
            )
        })
        .map(Into::into)
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,targets,alternatives,probabilities,pairs,features,weights,first,second,route,pooled,conditional,levels,*,first_coordinates=None,second_coordinates=None))]
    fn fit_soft_pair_binding_retention(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        alternatives: &Bound<'_, PyAny>,
        probabilities: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        route: &Bound<'_, PyAny>,
        pooled: &Bound<'_, PyAny>,
        conditional: &Bound<'_, PyAny>,
        levels: &Bound<'_, PyAny>,
        first_coordinates: Option<&Bound<'_, PyAny>>,
        second_coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(f64, f64)> {
        let curves = [binding_gains(first)?, binding_gains(second)?];
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let route = row_controls(route, d.rows)?;
        let routers = [binding_gains(pooled)?, binding_gains(conditional)?];
        let levels = row_controls(levels, d.rows)?;
        let x = curve_coordinates(first_coordinates, d.rows)?;
        let y = curve_coordinates(second_coordinates, d.rows)?;
        let targets = tokens(targets, d.rows)?;
        let alternatives = tokens(alternatives, d.rows)?;
        let probabilities = row_controls(probabilities, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.fit_soft_pair_binding_retention(
                d.rows,
                &d.logits,
                &targets,
                &alternatives,
                &probabilities,
                &d.pairs,
                &d.features,
                &weights,
                curves,
                [x.as_deref(), y.as_deref()],
                &route,
                routers,
                &levels,
            )
        })
        .map(Into::into)
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,targets,alternatives,probabilities,pairs,features,weights,first,second,start,end,positions,span,*,first_coordinates=None,second_coordinates=None))]
    fn fit_soft_pair_binding_signed_path(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        alternatives: &Bound<'_, PyAny>,
        probabilities: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        positions: &Bound<'_, PyAny>,
        span: &Bound<'_, PyAny>,
        first_coordinates: Option<&Bound<'_, PyAny>>,
        second_coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(f64, f64, f64)> {
        let curves = [binding_gains(first)?, binding_gains(second)?];
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let start = row_controls(start, d.rows)?;
        let end = row_controls(end, d.rows)?;
        let positions = row_controls(positions, d.rows)?;
        let span = binding_gains(span)?;
        let x = curve_coordinates(first_coordinates, d.rows)?;
        let y = curve_coordinates(second_coordinates, d.rows)?;
        let targets = tokens(targets, d.rows)?;
        let alternatives = tokens(alternatives, d.rows)?;
        let probabilities = row_controls(probabilities, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.fit_soft_pair_binding_signed_path(
                d.rows,
                &d.logits,
                &targets,
                &alternatives,
                &probabilities,
                &d.pairs,
                &d.features,
                &weights,
                curves,
                [x.as_deref(), y.as_deref()],
                &start,
                &end,
                &positions,
                span,
            )
        })
        .map(Into::into)
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn signed_binding_path_mix_weights(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        positions: &Bound<'_, PyAny>,
        span: &Bound<'_, PyAny>,
        fractions: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let rows = dimension(batch)?;
        self.0.pair_mass_logit_count(rows).map_err(error)?;
        let start = row_controls(start, rows)?;
        let end = row_controls(end, rows)?;
        let positions = row_controls(positions, rows)?;
        let span = binding_gains(span)?;
        let fractions = binding_gains(fractions)?;
        py.detach(|| {
            self.0
                .signed_binding_path_mix_weights(rows, &start, &end, &positions, span, fractions)
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,targets,alternatives,probabilities,pairs,features,weights,first,second,start,end,positions,span,*,first_coordinates=None,second_coordinates=None))]
    fn fit_soft_pair_binding_radial_path(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        alternatives: &Bound<'_, PyAny>,
        probabilities: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        positions: &Bound<'_, PyAny>,
        span: &Bound<'_, PyAny>,
        first_coordinates: Option<&Bound<'_, PyAny>>,
        second_coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(f64, f64, f64)> {
        let curves = [binding_gains(first)?, binding_gains(second)?];
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let start = row_controls(start, d.rows)?;
        let end = row_controls(end, d.rows)?;
        let positions = row_controls(positions, d.rows)?;
        let span = binding_gains(span)?;
        let x = curve_coordinates(first_coordinates, d.rows)?;
        let y = curve_coordinates(second_coordinates, d.rows)?;
        let targets = tokens(targets, d.rows)?;
        let alternatives = tokens(alternatives, d.rows)?;
        let probabilities = row_controls(probabilities, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.fit_soft_pair_binding_radial_path(
                d.rows,
                &d.logits,
                &targets,
                &alternatives,
                &probabilities,
                &d.pairs,
                &d.features,
                &weights,
                curves,
                [x.as_deref(), y.as_deref()],
                &start,
                &end,
                &positions,
                span,
            )
        })
        .map(Into::into)
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn radial_binding_path_mix_weights(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        positions: &Bound<'_, PyAny>,
        span: &Bound<'_, PyAny>,
        fractions: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let rows = dimension(batch)?;
        self.0.pair_mass_logit_count(rows).map_err(error)?;
        let start = row_controls(start, rows)?;
        let end = row_controls(end, rows)?;
        let positions = row_controls(positions, rows)?;
        let span = binding_gains(span)?;
        let fractions = binding_gains(fractions)?;
        py.detach(|| {
            self.0
                .radial_binding_path_mix_weights(rows, &start, &end, &positions, span, fractions)
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,targets,alternatives,probabilities,pairs,features,weights,first,second,route,exposure,*,first_coordinates=None,second_coordinates=None))]
    fn fit_soft_pair_binding_lift(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        alternatives: &Bound<'_, PyAny>,
        probabilities: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        route: &Bound<'_, PyAny>,
        exposure: &Bound<'_, PyAny>,
        first_coordinates: Option<&Bound<'_, PyAny>>,
        second_coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(f64, f64)> {
        let curves = [binding_gains(first)?, binding_gains(second)?];
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let route = row_controls(route, d.rows)?;
        let exposure = row_controls(exposure, d.rows)?;
        let x = curve_coordinates(first_coordinates, d.rows)?;
        let y = curve_coordinates(second_coordinates, d.rows)?;
        let targets = tokens(targets, d.rows)?;
        let alternatives = tokens(alternatives, d.rows)?;
        let probabilities = row_controls(probabilities, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.fit_soft_pair_binding_lift(
                d.rows,
                &d.logits,
                &targets,
                &alternatives,
                &probabilities,
                &d.pairs,
                &d.features,
                &weights,
                curves,
                [x.as_deref(), y.as_deref()],
                &route,
                &exposure,
            )
        })
        .map(Into::into)
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,targets,alternatives,probabilities,pairs,features,weights,first,second,start,end,*,first_coordinates=None,second_coordinates=None))]
    fn fit_soft_pair_binding_path(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        alternatives: &Bound<'_, PyAny>,
        probabilities: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        first_coordinates: Option<&Bound<'_, PyAny>>,
        second_coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(f64, f64)> {
        let curves = [binding_gains(first)?, binding_gains(second)?];
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let start = row_controls(start, d.rows)?;
        let end = row_controls(end, d.rows)?;
        let x = curve_coordinates(first_coordinates, d.rows)?;
        let y = curve_coordinates(second_coordinates, d.rows)?;
        let targets = tokens(targets, d.rows)?;
        let alternatives = tokens(alternatives, d.rows)?;
        let probabilities = row_controls(probabilities, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.fit_soft_pair_binding_path(
                d.rows,
                &d.logits,
                &targets,
                &alternatives,
                &probabilities,
                &d.pairs,
                &d.features,
                &weights,
                curves,
                [x.as_deref(), y.as_deref()],
                &start,
                &end,
            )
        })
        .map(Into::into)
        .map_err(error)
    }

    fn binding_focus_coordinates(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        positions: &Bound<'_, PyAny>,
        span: &Bound<'_, PyAny>,
        slope: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let rows = dimension(batch)?;
        self.0.pair_mass_logit_count(rows).map_err(error)?;
        let positions = row_controls(positions, rows)?;
        let bounds = binding_gains(span)?;
        let slope = control(slope)?;
        py.detach(|| {
            self.0
                .binding_focus_coordinates(rows, &positions, bounds, slope)
        })
        .map_err(error)
    }

    fn binding_path_mix_weights(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        start: &Bound<'_, PyAny>,
        end: &Bound<'_, PyAny>,
        fraction: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let rows = dimension(batch)?;
        self.0.pair_mass_logit_count(rows).map_err(error)?;
        let start = row_controls(start, rows)?;
        let end = row_controls(end, rows)?;
        let fraction = control(fraction)?;
        py.detach(|| {
            self.0
                .binding_path_mix_weights(rows, &start, &end, fraction)
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,targets,alternatives,probabilities,pairs,features,weights,first,second,route,pooled,conditional,coordinates,knots,retention,*,first_coordinates=None,second_coordinates=None))]
    fn fit_soft_pair_binding_width(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        alternatives: &Bound<'_, PyAny>,
        probabilities: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        route: &Bound<'_, PyAny>,
        pooled: &Bound<'_, PyAny>,
        conditional: &Bound<'_, PyAny>,
        coordinates: &Bound<'_, PyAny>,
        knots: &Bound<'_, PyAny>,
        retention: &Bound<'_, PyAny>,
        first_coordinates: Option<&Bound<'_, PyAny>>,
        second_coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(f64, f64)> {
        let curves = [binding_gains(first)?, binding_gains(second)?];
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let route = row_controls(route, d.rows)?;
        let routers = [binding_gains(pooled)?, binding_gains(conditional)?];
        let knots = binding_gains(knots)?;
        let retention = binding_gains(retention)?;
        let coordinates = row_controls(coordinates, d.rows)?;
        let x = curve_coordinates(first_coordinates, d.rows)?;
        let y = curve_coordinates(second_coordinates, d.rows)?;
        let targets = tokens(targets, d.rows)?;
        let alternatives = tokens(alternatives, d.rows)?;
        let probabilities = row_controls(probabilities, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.fit_soft_pair_binding_width(
                d.rows,
                &d.logits,
                &targets,
                &alternatives,
                &probabilities,
                &d.pairs,
                &d.features,
                &weights,
                curves,
                [x.as_deref(), y.as_deref()],
                &route,
                routers,
                &coordinates,
                knots,
                retention,
            )
        })
        .map(Into::into)
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,route,pooled,conditional,coordinates,knots,retention,*,center_width=None))]
    fn anchored_binding_mix_weights(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        route: &Bound<'_, PyAny>,
        pooled: &Bound<'_, PyAny>,
        conditional: &Bound<'_, PyAny>,
        coordinates: &Bound<'_, PyAny>,
        knots: &Bound<'_, PyAny>,
        retention: &Bound<'_, PyAny>,
        center_width: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<f64>> {
        let rows = dimension(batch)?;
        self.0.pair_mass_logit_count(rows).map_err(error)?;
        let route = row_controls(route, rows)?;
        let pooled = binding_gains(pooled)?;
        let conditional = binding_gains(conditional)?;
        let coordinates = row_controls(coordinates, rows)?;
        let knots = binding_gains(knots)?;
        let retention = binding_gains(retention)?;
        let width = center_width.map(control).transpose()?.unwrap_or(1.);
        py.detach(|| {
            self.0.anchored_binding_mix_weights_with_width(
                rows,
                &route,
                [pooled, conditional],
                &coordinates,
                knots,
                retention,
                width,
            )
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn retained_binding_mix_weights(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        route: &Bound<'_, PyAny>,
        pooled: &Bound<'_, PyAny>,
        conditional: &Bound<'_, PyAny>,
        levels: &Bound<'_, PyAny>,
        retention: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f64>> {
        let rows = dimension(batch)?;
        self.0.pair_mass_logit_count(rows).map_err(error)?;
        let route = row_controls(route, rows)?;
        let pooled = binding_gains(pooled)?;
        let conditional = binding_gains(conditional)?;
        let levels = row_controls(levels, rows)?;
        let retention = binding_gains(retention)?;
        py.detach(|| {
            self.0.retained_binding_mix_weights(
                rows,
                &route,
                [pooled, conditional],
                &levels,
                retention,
            )
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,pairs,features,weights,first,second,route,exposure,fraction,*,first_coordinates=None,second_coordinates=None))]
    fn lifted_binding_mix_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        route: &Bound<'_, PyAny>,
        exposure: &Bound<'_, PyAny>,
        fraction: &Bound<'_, PyAny>,
        first_coordinates: Option<&Bound<'_, PyAny>>,
        second_coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<f32>> {
        let curves = [binding_gains(first)?, binding_gains(second)?];
        let fraction = control(fraction)?;
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let route = row_controls(route, d.rows)?;
        let exposure = row_controls(exposure, d.rows)?;
        let x = curve_coordinates(first_coordinates, d.rows)?;
        let y = curve_coordinates(second_coordinates, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.lifted_binding_mix_logits(
                d.rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights,
                curves,
                [x.as_deref(), y.as_deref()],
                &route,
                &exposure,
                fraction,
            )
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(batch,logits,pairs,features,weights,first,second,route,endpoints,*,first_coordinates=None,second_coordinates=None))]
    fn routed_binding_mix_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        route: &Bound<'_, PyAny>,
        endpoints: &Bound<'_, PyAny>,
        first_coordinates: Option<&Bound<'_, PyAny>>,
        second_coordinates: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<f32>> {
        let curves = [binding_gains(first)?, binding_gains(second)?];
        let weight = binding_gains(endpoints)?;
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let route = row_controls(route, d.rows)?;
        let x = curve_coordinates(first_coordinates, d.rows)?;
        let y = curve_coordinates(second_coordinates, d.rows)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0.routed_binding_mix_logits(
                d.rows,
                &d.logits,
                &d.pairs,
                &d.features,
                &weights,
                curves,
                [x.as_deref(), y.as_deref()],
                &route,
                weight,
            )
        })
        .map_err(error)
    }

    fn binding_pair_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        features: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let d = self.binding_inputs(batch, logits, pairs, features)?;
        let weights = self.binding_map(weights)?;
        py.detach(|| {
            self.0
                .binding_pair_logits(d.rows, &d.logits, &d.pairs, &d.features, &weights)
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_pair_residual(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        teacher_logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        signals: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
    ) -> PyResult<f64> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let pairs = self.mass_pairs(pairs)?;
        let size = self.0.pair_contrast_count(rows, &pairs).map_err(error)?;
        let signals = sequence(signals, rows, rows)?;
        let contrasts = sequence(contrasts, size, size)?;
        let logits = sequence(logits, n, n)?;
        let teacher = sequence(teacher_logits, n, n)?;
        py.detach(|| {
            self.0
                .fit_pair_residual(rows, &logits, &teacher, &pairs, &signals, &contrasts)
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn pair_residual_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        signals: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
        gain: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let gain = control(gain)?;
        let pairs = self.mass_pairs(pairs)?;
        let size = self.0.pair_contrast_count(rows, &pairs).map_err(error)?;
        let signals = sequence(signals, rows, rows)?;
        let contrasts = sequence(contrasts, size, size)?;
        let logits = sequence(logits, n, n)?;
        py.detach(|| {
            self.0
                .pair_residual_logits(rows, &logits, &pairs, &signals, &contrasts, gain)
        })
        .map_err(error)
    }

    fn fit_pair_tempering(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
    ) -> PyResult<f64> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let pairs = self.mass_pairs(pairs)?;
        let size = self.0.pair_contrast_count(rows, &pairs).map_err(error)?;
        let targets = tokens(targets, rows)?;
        let contrasts = sequence(contrasts, size, size)?;
        let logits = sequence(logits, n, n)?;
        py.detach(|| {
            self.0
                .fit_pair_tempering(rows, &logits, &targets, &pairs, &contrasts)
        })
        .map_err(error)
    }

    fn tempered_pair_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
        strength: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let strength = control(strength)?;
        let pairs = self.mass_pairs(pairs)?;
        let size = self.0.pair_contrast_count(rows, &pairs).map_err(error)?;
        let contrasts = sequence(contrasts, size, size)?;
        let logits = sequence(logits, n, n)?;
        py.detach(|| {
            self.0
                .tempered_pair_logits(rows, &logits, &pairs, &contrasts, strength)
        })
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_pair_coupling(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        signals: &Bound<'_, PyAny>,
        anchors: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
        interaction: bool,
    ) -> PyResult<(f64, f64, f64, f64)> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let pairs = self.mass_pairs(pairs)?;
        let size = self.0.pair_contrast_count(rows, &pairs).map_err(error)?;
        let targets = tokens(targets, rows)?;
        let signals = sequence(signals, rows, rows)?;
        let anchors = sequence(anchors, rows, rows)?;
        let contrasts = sequence(contrasts, size, size)?;
        let logits = sequence(logits, n, n)?;
        py.detach(|| {
            self.0.fit_pair_coupling(
                rows,
                &logits,
                &targets,
                &pairs,
                &signals,
                &anchors,
                &contrasts,
                interaction,
            )
        })
        .map(Into::into)
        .map_err(error)
    }

    #[allow(clippy::too_many_arguments)]
    fn coupled_pair_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        signals: &Bound<'_, PyAny>,
        anchors: &Bound<'_, PyAny>,
        contrasts: &Bound<'_, PyAny>,
        weights: &Bound<'_, PyAny>,
        interaction: bool,
    ) -> PyResult<Vec<f32>> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        if crate::channel_affine::sequence_len(weights)? != 4 {
            return Err(error("expected four coupling coefficients"));
        }
        let mut fitted = [0.; 4];
        for (i, s) in fitted.iter_mut().enumerate() {
            *s = control(&weights.get_item(i)?)?;
        }
        let pairs = self.mass_pairs(pairs)?;
        let size = self.0.pair_contrast_count(rows, &pairs).map_err(error)?;
        let signals = sequence(signals, rows, rows)?;
        let anchors = sequence(anchors, rows, rows)?;
        let contrasts = sequence(contrasts, size, size)?;
        let logits = sequence(logits, n, n)?;
        py.detach(|| {
            self.0.coupled_pair_logits(
                rows,
                &logits,
                &pairs,
                &signals,
                &anchors,
                &contrasts,
                fitted,
                interaction,
            )
        })
        .map_err(error)
    }

    fn fit_routed_pair_scales(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        teacher_logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        signals: &Bound<'_, PyAny>,
    ) -> PyResult<(f64, f64, f64, f64)> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let pairs = self.mass_pairs(pairs)?;
        let signals = sequence(signals, rows, rows)?;
        let logits = sequence(logits, n, n)?;
        let teacher = sequence(teacher_logits, n, n)?;
        py.detach(|| {
            self.0
                .fit_routed_pair_scales(rows, &logits, &teacher, &pairs, &signals)
        })
        .map(|s| s.into())
        .map_err(error)
    }

    fn routed_pair_logits(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        signals: &Bound<'_, PyAny>,
        scales: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        if crate::channel_affine::sequence_len(scales)? != 4 {
            return Err(error("expected four fitted pair scales"));
        }
        let mut fitted = [0.; 4];
        for (i, s) in fitted.iter_mut().enumerate() {
            *s = control(&scales.get_item(i)?)?;
        }
        let pairs = self.mass_pairs(pairs)?;
        let signals = sequence(signals, rows, rows)?;
        let logits = sequence(logits, n, n)?;
        py.detach(|| {
            self.0
                .routed_pair_logits(rows, &logits, &pairs, &signals, fitted)
        })
        .map_err(error)
    }

    /// Return mean teacher KL and the between/within scale gradients.
    #[allow(clippy::too_many_arguments)]
    fn pair_scale_gradients(
        &self,
        py: Python<'_>,
        batch: &Bound<'_, PyAny>,
        logits: &Bound<'_, PyAny>,
        teacher_logits: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
        between: &Bound<'_, PyAny>,
        within: &Bound<'_, PyAny>,
    ) -> PyResult<(f64, f64, f64)> {
        let rows = dimension(batch)?;
        let n = self.0.pair_mass_logit_count(rows).map_err(error)?;
        let scales = [control(between)?, control(within)?];
        let pairs = self.mass_pairs(pairs)?;
        let logits = sequence(logits, n, n)?;
        let teacher = sequence(teacher_logits, n, n)?;
        py.detach(|| {
            self.0
                .pair_scale_gradients(rows, &logits, &teacher, &pairs, scales)
        })
        .map(|[loss, a, b]| (loss, a, b))
        .map_err(error)
    }

    /// KL from detached teacher logits at the end of each prompt. No answer IDs.
    fn distill_loss_gradients(
        &self,
        py: Python<'_>,
        prompts: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        teacher_logits: &Bound<'_, PyAny>,
    ) -> PyResult<BlendLoss> {
        let shape = super::super::shape(shape)?;
        let (count, n) = self.0.distill_input_counts(shape).map_err(error)?;
        let ids = tokens(prompts, count)?;
        let teacher = sequence(teacher_logits, n, n)?;
        py.detach(|| self.0.distill_loss_gradients(&ids, shape, &teacher))
            .map(BlendLoss)
            .map_err(error)
    }

    #[pyo3(signature=(windows,shape,*,pair_mix,reference,pairs))]
    fn paired_mass_loss_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        pair_mix: &Bound<'_, PyAny>,
        reference: &Bound<'_, PyAny>,
        pairs: &Bound<'_, PyAny>,
    ) -> PyResult<BlendLoss> {
        let shape = super::super::shape(shape)?;
        let mix = control(pair_mix)?;
        let n = self.0.paired_loss_input_count(shape, mix).map_err(error)?;
        let count = self.0.pair_mass_logit_count(shape[0]).map_err(error)?;
        let pairs = self.mass_pairs(pairs)?;
        let ids = tokens(windows, n)?;
        let reference = sequence(reference, count, count)?;
        py.detach(|| {
            self.0
                .paired_mass_loss_gradients(&ids, shape, mix, &reference, &pairs)
        })
        .map(BlendLoss)
        .map_err(error)
    }

    #[pyo3(signature=(windows,shape,*,pair_mix))]
    fn paired_loss_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        pair_mix: &Bound<'_, PyAny>,
    ) -> PyResult<BlendLoss> {
        let shape = super::super::shape(shape)?;
        let mix = control(pair_mix)?;
        let n = self.0.paired_loss_input_count(shape, mix).map_err(error)?;
        let ids = tokens(windows, n)?;
        py.detach(|| self.0.paired_loss_gradients(&ids, shape, mix))
            .map(BlendLoss)
            .map_err(error)
    }
    #[pyo3(signature=(windows,shape,*,pair_mix,contrast_mix))]
    fn expert_contrast_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        pair_mix: &Bound<'_, PyAny>,
        contrast_mix: &Bound<'_, PyAny>,
    ) -> PyResult<BlendLoss> {
        let shape = super::super::shape(shape)?;
        let pair = control(pair_mix)?;
        let contrast = control(contrast_mix)?;
        let ids = self.teaching_ids(windows, shape, pair, contrast)?;
        py.detach(|| {
            self.0
                .expert_contrast_gradients(&ids, shape, pair, contrast)
        })
        .map(BlendLoss)
        .map_err(error)
    }
    #[pyo3(signature=(windows,shape,*,pair_mix,contrast_mix,offset))]
    fn expert_log_risk_gradients(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        pair_mix: &Bound<'_, PyAny>,
        contrast_mix: &Bound<'_, PyAny>,
        offset: &Bound<'_, PyAny>,
    ) -> PyResult<BlendLoss> {
        let shape = super::super::shape(shape)?;
        let pair = control(pair_mix)?;
        let contrast = control(contrast_mix)?;
        let offset = control(offset)?;
        let ids = self.teaching_ids(windows, shape, pair, contrast)?;
        py.detach(|| {
            self.0
                .expert_log_risk_gradients(&ids, shape, pair, contrast, offset)
        })
        .map(BlendLoss)
        .map_err(error)
    }
    #[pyo3(signature=(windows,shape,*,pair_mix))]
    fn calibrate_pairs(
        &self,
        py: Python<'_>,
        windows: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        pair_mix: &Bound<'_, PyAny>,
    ) -> PyResult<Calibration> {
        let shape = super::super::shape(shape)?;
        let mix = control(pair_mix)?;
        let count = self.0.calibration_input_count(shape, mix).map_err(error)?;
        let ids = tokens(windows, count)?;
        py.detach(|| self.0.calibrate_pairs(&ids, shape, mix))
            .map(Calibration)
            .map_err(error)
    }
    #[pyo3(signature=(prompt_ids,*,max_cache_values=None))]
    fn prefill(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<BlendContext> {
        self.context(py, prompt_ids, max_cache_values, QueryBlendMode::Soft)
    }
    #[pyo3(signature=(prompt_ids,*,max_cache_values=None))]
    fn prefill_pair(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<BlendContext> {
        let budget = limit(
            max_cache_values,
            NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
        )?;
        let n = self
            .0
            .prefill_pair_count(crate::channel_affine::sequence_len(prompt_ids)?, budget)
            .map_err(error)?;
        let ids = tokens(prompt_ids, n)?;
        py.detach(|| self.0.prefill_pair(ids, budget))
            .map(BlendContext)
            .map_err(error)
    }
    #[pyo3(signature=(prompt_ids,*,max_cache_values=None))]
    fn prefill_top1(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<BlendContext> {
        self.context(py, prompt_ids, max_cache_values, QueryBlendMode::Top1)
    }
    #[pyo3(signature=(prompt_ids,*,retain,max_cache_values=None))]
    fn prefill_key_margin(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        retain: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<BlendContext> {
        let mode = QueryBlendMode::key_margin(control(retain)?).map_err(error)?;
        self.context(py, prompt_ids, max_cache_values, mode)
    }
}

impl PyBlend {
    fn read(
        &self,
        py: Python<'_>,
        ids: &Bound<'_, PyAny>,
        shape: &Bound<'_, PyAny>,
        last_only: bool,
        mode: QueryBlendMode,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let shape = super::super::shape(shape)?;
        let ids = tokens(ids, self.0.input_count(shape, last_only).map_err(error)?)?;
        py.detach(|| {
            self.0
                .forward_with_mode(&ids, shape, last_only, mode)
                .map(|r| (r.logits.data().to_vec(), r.weights))
        })
        .map_err(error)
    }
    fn context(
        &self,
        py: Python<'_>,
        prompt_ids: &Bound<'_, PyAny>,
        max_cache_values: Option<&Bound<'_, PyAny>>,
        mode: QueryBlendMode,
    ) -> PyResult<BlendContext> {
        let budget = limit(
            max_cache_values,
            NativeCausalLmContext::DEFAULT_MAX_CACHE_VALUES,
        )?;
        let ids = tokens(
            prompt_ids,
            self.0
                .prefill_count(crate::channel_affine::sequence_len(prompt_ids)?, budget)
                .map_err(error)?,
        )?;
        py.detach(|| self.0.prefill_with_mode(ids, budget, mode))
            .map(BlendContext)
            .map_err(error)
    }
}

#[pymethods]
impl Calibration {
    #[getter]
    fn features(&self) -> Vec<f32> {
        self.0.features().to_vec()
    }
    #[getter]
    fn risks(&self) -> Vec<f64> {
        self.0.risks().to_vec()
    }
    #[getter]
    fn choices(&self) -> Vec<usize> {
        self.0.choices().to_vec()
    }
    #[getter]
    fn best_expert(&self) -> usize {
        self.0.best_expert()
    }
    /// Leave each consecutive block of pairs out, without running the model again.
    fn block_stability(
        &self,
        py: Python<'_>,
        pairs_per_block: &Bound<'_, PyAny>,
    ) -> PyResult<Stability> {
        let size = dimension(pairs_per_block)?;
        py.detach(|| self.0.block_stability(size))
            .map(Stability)
            .map_err(error)
    }
    #[pyo3(signature=(*,swapped=false))]
    fn selector(&self, swapped: bool) -> PyBlend {
        PyBlend(self.0.selector(swapped))
    }
}

#[pymethods]
impl Alignment {
    #[getter]
    fn ranks(&self) -> Vec<usize> {
        self.0.ranks().to_vec()
    }
    #[getter]
    fn max_relative_errors(&self) -> Vec<f64> {
        self.0.max_relative_errors().to_vec()
    }
    #[getter]
    fn frame(&self) -> Option<Vec<f32>> {
        self.0.frame().map(<[f32]>::to_vec)
    }
    fn transport_pair_binding(
        &self,
        py: Python<'_>,
        weights: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let n = self.0.binding_weight_count();
        let values = sequence(weights, n, n)?;
        py.detach(|| self.0.transport_pair_binding(&values))
            .map_err(error)
    }
}

#[pymethods]
impl Stability {
    #[getter]
    fn blocks(&self) -> usize {
        self.0.blocks()
    }
    #[getter]
    fn agreements(&self) -> Vec<usize> {
        self.0.agreements().to_vec()
    }
    #[getter]
    fn choices(&self) -> Vec<usize> {
        self.0.choices().to_vec()
    }
    #[pyo3(signature=(*,swapped=false))]
    fn selector(&self, swapped: bool) -> PyBlend {
        PyBlend(self.0.selector(swapped))
    }
}

#[pymethods]
impl BlendLoss {
    #[getter]
    fn loss(&self) -> f32 {
        self.0.loss
    }
    #[getter]
    fn target_tokens(&self) -> usize {
        self.0.target_tokens
    }
    #[getter]
    fn gradients(&self) -> Vec<f32> {
        self.0.gradients().to_vec()
    }
    #[getter]
    fn feature_mean_squares(&self) -> Vec<f64> {
        self.0.feature_mean_squares().to_vec()
    }
    #[getter]
    fn feature_gram(&self) -> Vec<f64> {
        self.0.feature_gram().to_vec()
    }
    #[getter]
    fn expert_pair_risks(&self) -> Option<Vec<f64>> {
        self.0.expert_pair_risks().map(<[f64]>::to_vec)
    }
    fn step_gram_at_distance(
        &self,
        distance: &Bound<'_, PyAny>,
        damping: &Bound<'_, PyAny>,
    ) -> PyResult<PyBlend> {
        self.0
            .step_gram_at_distance(control(distance)?, control(damping)?)
            .map(PyBlend)
            .map_err(error)
    }
    fn step_rms_at_distance(
        &self,
        distance: &Bound<'_, PyAny>,
        damping: &Bound<'_, PyAny>,
    ) -> PyResult<PyBlend> {
        self.0
            .step_rms_at_distance(control(distance)?, control(damping)?)
            .map(PyBlend)
            .map_err(error)
    }
    fn step_slope_rms_at_distance(
        &self,
        distance: &Bound<'_, PyAny>,
        damping: &Bound<'_, PyAny>,
    ) -> PyResult<PyBlend> {
        self.0
            .step_slope_rms_at_distance(control(distance)?, control(damping)?)
            .map(PyBlend)
            .map_err(error)
    }
    fn step_key_residual_at_distance(&self, distance: &Bound<'_, PyAny>) -> PyResult<PyBlend> {
        self.0
            .step_key_residual_at_distance(control(distance)?)
            .map(PyBlend)
            .map_err(error)
    }
    fn step_amplitude_interaction_at_distance(
        &self,
        distance: &Bound<'_, PyAny>,
    ) -> PyResult<PyBlend> {
        self.0
            .step_amplitude_interaction_at_distance(control(distance)?)
            .map(PyBlend)
            .map_err(error)
    }
    fn step_quadratic_residual_at_distance(
        &self,
        distance: &Bound<'_, PyAny>,
    ) -> PyResult<PyBlend> {
        self.0
            .step_quadratic_residual_at_distance(control(distance)?)
            .map(PyBlend)
            .map_err(error)
    }
    #[pyo3(signature=(distance,*,intercepts_only=false))]
    fn step_at_distance(
        &self,
        distance: &Bound<'_, PyAny>,
        intercepts_only: bool,
    ) -> PyResult<PyBlend> {
        self.0
            .step_at_distance(control(distance)?, intercepts_only)
            .map(PyBlend)
            .map_err(error)
    }
}

#[pymethods]
impl BlendContext {
    fn binding_attention(
        &self,
        py: Python<'_>,
        pairs: &Bound<'_, PyAny>,
        cue: &Bound<'_, PyAny>,
        parameters: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let n = crate::channel_affine::sequence_len(pairs)?;
        if n > self.0.logit_values().len() {
            return Err(error("too many vocabulary pair IDs"));
        }
        let pairs = tokens(pairs, n)?;
        let cue = dimension(cue)?;
        let size = self.0.binding_attention_parameter_count().map_err(error)?;
        let params = sequence(parameters, size, size)?;
        py.detach(|| self.0.binding_attention(&pairs, cue, &params))
            .map(|r| (r.logits.data().to_vec(), r.weights))
            .map_err(error)
    }

    fn pair_binding_features(
        &self,
        py: Python<'_>,
        pairs: &Bound<'_, PyAny>,
        positions: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        let n = crate::channel_affine::sequence_len(pairs)?;
        if n > self.0.logit_values().len() {
            return Err(error("too many vocabulary pair IDs"));
        }
        let pairs = tokens(pairs, n)?;
        let positions = binding_positions(positions)?;
        py.detach(|| self.0.pair_binding_features(&pairs, positions))
            .map_err(error)
    }

    fn pair_value_contrasts(&self, py: Python<'_>, pairs: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
        let n = crate::channel_affine::sequence_len(pairs)?;
        if n > self.0.logit_values().len() {
            return Err(error("too many vocabulary pair IDs"));
        }
        let pairs = tokens(pairs, n)?;
        py.detach(|| self.0.pair_value_contrasts(&pairs))
            .map_err(error)
    }

    #[getter]
    fn pair_signal(&self) -> Option<f32> {
        self.0.pair_signal()
    }

    #[getter]
    fn token_count(&self) -> usize {
        self.0.token_ids().len()
    }
    #[getter]
    fn cache_values(&self) -> usize {
        self.0.cache_values()
    }
    #[getter]
    fn last_weights(&self) -> Vec<f32> {
        self.0.last_weights().to_vec()
    }
    fn next_logits(&self) -> Vec<f32> {
        self.0.logit_values().to_vec()
    }
    fn with_suffix(&self, py: Python<'_>, suffix_ids: &Bound<'_, PyAny>) -> PyResult<Self> {
        let n = self
            .0
            .suffix_input_count(crate::channel_affine::sequence_len(suffix_ids)?)
            .map_err(error)?;
        let ids = tokens(suffix_ids, n)?;
        py.detach(|| self.0.with_suffix(&ids))
            .map(Self)
            .map_err(error)
    }
}

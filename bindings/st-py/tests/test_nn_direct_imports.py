"""Keep direct imports and st.nn on the same native classes and signatures."""

import ast
from pathlib import Path
from typing import TYPE_CHECKING
import unittest

import spiraltorch as st
from spiraltorch.nn import (
    MetricEncoder,
    MetricEncoderContext,
    MetricEncoderLoss,
    MetricProduct,
    MetricProductContext,
    ProductMetricChoice,
    ProductMetricFit,
    ProductMetricRace,
    ProductMetricBudget,
    ProductMetricTracker,
    ProductMetricBank,
    ProductMetricRecall,
    ProductMetricAlignment,
    ProductMetricRefinement,
    RankedChartSession,
    ProjectivePlaneChoice,
    ProjectiveTangentStep,
    ProjectivePlaneProbe,
    MetricPairGradients,
    MetricPairParameters,
    ProjectedQueryMixture,
    QueryGeometryAdamW,
    QueryGeometryBlend,
    QueryGeometryBlendContext,
    QueryGeometryBlendLoss,
    QueryGeometryCalibration,
    QueryGeometryStability,
    QueryFrameAlignment,
    QueryBindingCalibration,
    QueryBindingReadout,
    QueryBindingTransport,
    QueryGeometryContext,
    QueryGeometryLoss,
    QueryGeometryRouter,
)

if TYPE_CHECKING:
    from typing import assert_type

    def _query_consumer(base: st.NativeCausalLm) -> None:
        enc = base.metric_encoder(0, 1, [0.0, 0.1], [1.0], curvature=-1, radius=0.8)
        assert_type(enc, MetricEncoder)
        assert_type(enc.prefill([1]), MetricEncoderContext)
        assert_type(enc.loss_gradients([1, 2], [1, 2]), MetricEncoderLoss)
        mix = ProjectedQueryMixture.from_metric_pair([1, 1, 1, 1], [0], [0], -1, [0, 0])
        metric = mix.backward([1]).metric_gradients()
        assert_type(metric, MetricPairGradients)
        assert_type(metric.sgd(0.1, 0.1, 0.0), MetricPairParameters)
        gate = base.query_geometry(
            0, [0.0, 0.1], curvature=-1.0, radius=0.8, raw_gain=0.0, decay=0.5
        )
        assert_type(gate, QueryGeometryRouter)
        blend = gate.blend(gate, gate, [0.0] * 6)
        assert_type(blend, QueryGeometryBlend)
        aligned = blend.fit_pair_alignment(1, [0, 1], [1., 0., 0.], [-1., 0., 0.])
        assert_type(aligned, QueryFrameAlignment)
        assert_type(aligned.frame, list[float] | None)
        assert_type(aligned.transport_pair_binding([1.]), list[float])
        adjusted = blend.calibrate_pair_binding(1, [0., 0.], [0], [0, 1], [1., 0., 0.], [1.])
        assert_type(adjusted, QueryBindingCalibration)
        readout = blend.calibrate_binding_readout([0,1,2,0,3,2], [2,3], [0,2], [0,1,2,3], 1, [0.]*5)
        assert_type(readout, QueryBindingReadout)
        assert_type(blend.restore_binding_readout(*readout.checkpoint_with_id()), QueryBindingReadout)
        transport = blend.fit_binding_input_transport(1, [0, 1, 2, 3], [0, 1], [1., 0., 1., -1.])
        assert_type(transport, QueryBindingTransport)
        assert_type(transport.orient_features(1, [0, 1], [1., 0., 1., -1.], .75), list[float])
        assert_type(adjusted.gain, float)
        assert_type(adjusted.informative_rows, int)
        assert_type(adjusted.weights, list[float])
        assert_type(blend.binding_pair_commitments(1, [0., 0.], [0, 1], [1., 0., 0.]), list[float])
        gains = blend.fit_pair_binding_profile(1, [0., 0.], [0], [0, 1], [1., 0., 0.], [1.])
        assert_type(gains, tuple[float, float])
        assert_type(blend.profiled_binding_logits(1, [0., 0.], [0, 1], [1., 0., 0.], [1.], gains), list[float])
        assert_type(blend.guarded_binding_logits(1, [0., 0.], [0, 1], [1., 0., 0.], [1.], gains, 0.), list[float])
        fitted = blend.calibrate_pairs([1, 2, 1, 3] * 8, [16, 2], pair_mix=0.5)
        assert_type(fitted, QueryGeometryCalibration)
        assert_type(fitted.selector(), QueryGeometryBlend)
        stable = fitted.block_stability(2)
        assert_type(stable, QueryGeometryStability)
        assert_type(stable.agreements, list[int])
        assert_type(stable.selector(swapped=True), QueryGeometryBlend)
        assert_type(blend.prefill([1]), QueryGeometryBlendContext)
        assert_type(blend.loss_gradients([1, 2], [1, 2]), QueryGeometryBlendLoss)
        gated = enc.with_query_policy(gate)
        assert_type(gated.without_query_policy(), MetricEncoder)
        pair = gated.product(enc)
        assert_type(pair, MetricProduct)
        assert_type(pair.prefill([1]), MetricProductContext)
        _, _, distance = pair.select_metric_gradients([1, 2], [1, 2], 1)
        assert_type(distance, ProductMetricChoice)
        assert_type(distance.encoder, MetricEncoder)
        assert_type(distance.losses, list[float])
        assert_type(distance.forward_passes, int)
        fitted = pair.fit_metric_policy([1, 2], [1, 2], 1, 2, intercept_rate=0, slope_rate=1)
        assert_type(fitted, ProductMetricFit)
        assert_type(fitted.left.product(fitted.right), MetricProduct)
        assert_type(fitted.trace, list[float])
        assert_type(fitted.backward_passes, int)
        race = pair.race_metric_policy([1, 2], [1, 2], 1, 2, intercept_rate=0, slope_rate=1)
        assert_type(race, ProductMetricRace)
        run = pair.budget_metric_policy([1, 2], [1, 2], 1, 16, intercept_rate=0, slope_rate=1)
        assert_type(run, ProductMetricBudget)
        assert_type(run.search, ProductMetricRace)
        tracker = pair.track_metric_policy(1, switch_cost=0.25)
        assert_type(tracker, ProductMetricTracker)
        bank = pair.policy_bank(1, suffix_len=1, separate_gates=True)
        assert_type(bank, ProductMetricBank)
        assert_type(bank.recall([1]), tuple[MetricEncoder, MetricEncoder])
        recalled = bank.recall_nearby([1], enc, max_squared=0.1, min_gap=0.05)
        assert_type(recalled, ProductMetricRecall)
        alignment = bank.align_chart(enc, [2], [1], ridge=0.1)
        assert_type(alignment, ProductMetricAlignment)
        refinement = bank.refine_chart([1, 2], [1, 2], radius=0.0625)
        assert_type(refinement, ProductMetricRefinement)
        session = bank.ranked_chart_session([1], [1, 1], radius=0.125, retain=0.995)
        assert_type(session, RankedChartSession)
        assert_type(session.last, ProductMetricRefinement | None)
        assert_type(session.advance([1, 2], [1, 2]), RankedChartSession)
        assert_type(refinement.bank, ProductMetricBank)
        assert_type(refinement.gradient_norm, float)
        assert_type(alignment.chart, MetricEncoder)
        assert_type(alignment.applied, bool)
        assert_type(recalled.left, MetricEncoder)
        assert_type(recalled.nearest_squared, float | None)
        assert_type(bank.step([1, 2], [1, 2], intercept_rate=0, slope_rate=1), ProductMetricBank)
        assert_type(tracker.credit, list[float])
        assert_type(tracker.step([1, 2], [1, 2], intercept_rate=0, slope_rate=1), ProductMetricTracker)
        assert_type(race.left.product(race.right), MetricProduct)
        assert_type(race.updates, list[int])
        assert_type(race.trace, list[float])
        probe = pair.probe_projective_plane([1, 2], [1, 2], 1, 1, 3, 0.25)
        assert_type(probe, ProjectivePlaneProbe)
        assert_type(probe.encoder, MetricEncoder)
        _, _, choice = pair.select_projective_gradients([1, 2], [1, 2], 1, 0.25, 2)
        assert_type(choice, ProjectivePlaneChoice)
        _, _, step = pair.search_projective_tangent([1, 2], [1, 2], 1, 0.25)
        assert_type(step, ProjectiveTangentStep)
        assert_type(step.encoder, MetricEncoder)
        assert_type(step.lengths, list[float])
        assert_type(step.forward_passes, int)
        assert_type(step.backward_passes, int)
        assert_type(choice.probe, ProjectivePlaneProbe | None)
        left, right = pair.loss_gradients([1, 2], [1, 2])
        assert_type(left, MetricEncoderLoss)
        assert_type(right, MetricEncoderLoss)
        assert_type(right.projective_tangent_gradients(), list[float])
        assert_type(right.sgd_projective_tangent(2.0, 0.25), MetricEncoder)
        pair_loss = gated.loss_gradients([1, 2], [1, 2])
        assert_type(pair_loss.sgd_joint(1, 1, 1, 1), MetricEncoder)
        assert_type(gate.prefill([1]), QueryGeometryContext)
        loss = gate.qkv_loss_gradients([1, 2], [1, 2])
        assert_type(loss, QueryGeometryLoss)
        opt = gate.adamw(0.9, 0.999, 1e-5)
        assert_type(opt, QueryGeometryAdamW)
        advanced = opt.step(loss, 0.1, 0.1, 0.0, 0.0)
        assert_type(advanced.router(), QueryGeometryRouter)
        # Catch a missing stub silently turning the imported type into Any.
        opt.step(gate, 0.1, 0.1, 0.0, 0.0)  # type: ignore[arg-type]


class TestNnDirectImports(unittest.TestCase):
    def test_query_types_are_native_aliases(self):
        for cls in (
            MetricEncoder,
            MetricEncoderContext,
            MetricEncoderLoss,
            MetricProduct,
            MetricProductContext,
            ProductMetricChoice,
            ProductMetricFit,
            ProductMetricRace,
            ProductMetricBudget,
            ProductMetricTracker,
            ProductMetricBank,
            ProductMetricRecall,
            ProductMetricAlignment,
            ProductMetricRefinement,
            RankedChartSession,
            ProjectivePlaneChoice,
            ProjectiveTangentStep,
            ProjectivePlaneProbe,
            MetricPairGradients,
            MetricPairParameters,
            ProjectedQueryMixture,
            QueryGeometryRouter,
            QueryGeometryBlend,
            QueryGeometryBlendContext,
            QueryGeometryBlendLoss,
            QueryGeometryCalibration,
            QueryGeometryStability,
            QueryFrameAlignment,
            QueryBindingCalibration,
            QueryBindingReadout,
            QueryBindingTransport,
            QueryGeometryContext,
            QueryGeometryLoss,
            QueryGeometryAdamW,
        ):
            self.assertIs(cls, getattr(st.nn, cls.__name__))

    def test_direct_stub_reuses_facade_types(self):
        package = Path(__file__).resolve().parents[1] / "spiraltorch"
        root = ast.parse((package / "__init__.pyi").read_text(encoding="utf-8"))
        facade = next(
            n
            for n in root.body
            if isinstance(n, ast.ClassDef) and n.name == "_NnModule"
        )
        direct = ast.parse((package / "nn.pyi").read_text(encoding="utf-8"))
        names = {
            node.targets[0].id: node.value
            for node in direct.body
            if isinstance(node, ast.Assign)
        }
        for item in facade.body:
            if isinstance(item, ast.FunctionDef):
                name = item.name
            elif isinstance(item, ast.AnnAssign):
                name = item.target.id
                if isinstance(item.annotation, ast.Subscript):
                    ref = item.annotation.slice
                    if not isinstance(ref, ast.Name):  # Python 3.8 wraps the index
                        ref = ref.value
                    self.assertEqual(names[name].value.id, "_st")
                    self.assertEqual(names[name].attr, ref.id)
                    continue
            else:
                continue
            self.assertEqual(names[name].value.value.id, "_st")
            self.assertEqual(names[name].value.attr, "_NnModule")
            self.assertEqual(names[name].attr, name)


if __name__ == "__main__":
    unittest.main()

"""Opt-in forward evidence, not ordinary replay or release qualification."""
import ast
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import struct
import sys
from threading import Barrier
import unittest

import spiraltorch as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_nn_byte_study as source
from test_nn_byte_study_boundary import portable_reference


class ForwardDiagnosticPortable(unittest.TestCase):
    def test_exports_are_opaque_and_stubbed(self):
        name = "ByteCorpusForwardDiagnosticObservation"
        namespace = {}
        exec("from spiraltorch.nn import *", namespace)
        self.assertIs(namespace[name], getattr(st._rs.nn, name))
        self.assertIn(name, st.nn.__all__)
        with self.assertRaises(TypeError):
            getattr(st.nn, name)()
        constants = {
            "BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_BYTES": 64 * 1024 * 1024,
            "BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_GRAPHS": 256,
            "BYTE_DECODER_GRAPH_DIAGNOSTIC_MAX_JSON_BYTES": 256 * 1024 * 1024,
            "BYTE_DECODER_RESIDUAL_EDGE_MAX_BYTES": 1024 * 1024,
            "BYTE_CORPUS_FEED_VJP_MAX_BYTES": 1024 * 1024,
            "BYTE_CORPUS_GEOMETRY_VJP_MAX_BYTES": 1024 * 1024,
        }
        stub = ast.parse((source.ROOT / "bindings/st-py/spiraltorch/__init__.pyi").read_text())
        classes = {n.name: n for n in stub.body if isinstance(n, ast.ClassDef)}
        exports = {n.target.id for n in classes["_NnModule"].body if isinstance(n, ast.AnnAssign)}
        for key, value in constants.items():
            self.assertEqual(namespace[key], value)
            self.assertIn(key, st.nn.__all__)
            self.assertIn(key, exports)
        self.assertIn(name, exports)
        methods = {n.name for n in classes["_NnByteCorpusStudy"].body if isinstance(n, ast.FunctionDef)}
        self.assertTrue({"validate_forward_diagnostic", "run_wgpu_with_forward_diagnostic",
                         "run_wgpu_with_accepted_residual_diagnostic",
                         "advance_wgpu_with_accepted_residual_diagnostic",
                         "validate_geometry_vjp_diagnostic", "run_wgpu_with_geometry_vjp_diagnostic",
                         "validate_feed_vjp_diagnostic", "run_wgpu_with_feed_vjp_diagnostic"} <= methods)
        methods = {n.name for n in classes["_NnByteCorpusForwardDiagnosticObservation"].body
                   if isinstance(n, ast.FunctionDef)}
        self.assertTrue({"run_outcome_json", "report_json", "checkpoint", "read_diagnostic_json"} <= methods)

    def test_cpu_preflight_accepts_fresh_and_remaining_update_selection(self):
        study, first = portable_reference()
        study.validate_forward_diagnostic("plain", 1)
        study.validate_forward_diagnostic("plain", 2)
        study.validate_forward_diagnostic("plain", 2, resume=first)
        study.validate_forward_diagnostic("plain", 2, max_bytes=1)

    def test_invalid_selection_rejects_before_execution(self):
        study, first = portable_reference()
        _, foreign = portable_reference(suffix=b" ")
        for call in (study.validate_forward_diagnostic, study.run_wgpu_with_forward_diagnostic):
            for name, update, kwargs in [
                ("missing", 2, {}),
                ("plain", 0, {}),
                ("plain", 3, {}),
                ("plain", 1, {"resume": first}),
                ("plain", 2, {"resume": foreign}),
                ("plain", 2, {"max_bytes": 0}),
                ("plain", 2, {"max_bytes": 64 * 1024 * 1024 + 1}),
            ]:
                with self.subTest(method=call.__name__, case=name, update=update, kwargs=kwargs):
                    with self.assertRaises(ValueError):
                        call(name, update, **kwargs)

    def test_indices_do_not_coerce_bool_float_string_or_index_objects(self):
        class Coerced:
            def __index__(self):
                return 2

        study, _ = portable_reference()
        for call in (study.validate_forward_diagnostic, study.run_wgpu_with_forward_diagnostic):
            for value in (True, False, 2.0, "2", Coerced()):
                with self.subTest(method=call.__name__, value=type(value).__name__):
                    with self.assertRaises(TypeError):
                        call("plain", value)
                    with self.assertRaises(TypeError):
                        call("plain", 2, max_bytes=value)
                    with self.assertRaises(TypeError):
                        call("plain", 2, residual_block=value)
            for value in (-1, 1 << 256):
                with self.assertRaises(OverflowError):
                    call("plain", value)
                with self.assertRaises(OverflowError):
                    call("plain", 2, max_bytes=value)
                with self.assertRaises(OverflowError):
                    call("plain", 2, residual_block=value)
            with self.assertRaises(TypeError):
                call(True, 2)

    def test_residual_preflight_is_shape_bound_before_runtime_selection(self):
        study, first = portable_reference()
        # Fixture shape [1,2,2], seven raw value/guard pairs.
        study.validate_forward_diagnostic("plain", 1, residual_block=0)
        study.validate_forward_diagnostic("plain", 2, resume=first, residual_block=0, max_bytes=140)
        for call in (study.validate_forward_diagnostic, study.run_wgpu_with_forward_diagnostic):
            for block, budget in [(1, 140), (0, 139), (0, 0), (0, 1024 * 1024 + 1)]:
                with self.subTest(method=call.__name__, block=block, budget=budget):
                    with self.assertRaises(ValueError):
                        call("plain", 2, residual_block=block, max_bytes=budget)

    def test_accepted_residual_rejects_invalid_selection_before_runtime(self):
        study, first = portable_reference()
        call = study.run_wgpu_with_accepted_residual_diagnostic
        for update, block, budget, kind in [
            (1, 0, 140, ValueError),
            (2, 1, 140, ValueError),
            (2, 0, 139, ValueError),
            (2, False, 140, TypeError),
            (2.0, 0, 140, TypeError),
            (2, 0, True, TypeError),
        ]:
            with self.subTest(update=update, block=block, budget=budget):
                with self.assertRaises(kind):
                    call("plain", update, block=block, resume=first, max_bytes=budget)

    def test_accepted_segment_checks_absolute_cursor_before_runtime(self):
        study, first = portable_reference()
        call = study.advance_wgpu_with_accepted_residual_diagnostic
        for update, stop, resume, kind in [
            (2, 1, None, ValueError),
            (2, 3, None, ValueError),
            (1, 2, first, ValueError),
            (2, True, None, TypeError),
            (2, 2.0, None, TypeError),
            (2, -1, None, OverflowError),
        ]:
            with self.subTest(update=update, stop=stop):
                with self.assertRaises(kind):
                    call("plain", update, block=0, stop_after=stop, resume=resume)

    def test_cpu_artifact_refuses_execution_without_a_fallback(self):
        if st.wgpu_kernel_reports_available():
            self.skipTest("CPU-only artifact required")
        study, _ = portable_reference()
        with self.assertRaisesRegex(NotImplementedError, "wgpu"):
            study.run_wgpu_with_forward_diagnostic("plain", 2)
        with self.assertRaisesRegex(NotImplementedError, "wgpu"):
            study.run_wgpu_with_forward_diagnostic("plain", 2, residual_block=0)
        with self.assertRaisesRegex(NotImplementedError, "wgpu"):
            study.run_wgpu_with_accepted_residual_diagnostic("plain", 2, block=0)
        with self.assertRaisesRegex(NotImplementedError, "wgpu"):
            study.advance_wgpu_with_accepted_residual_diagnostic("plain", 2, block=0)
        with self.assertRaisesRegex(NotImplementedError, "wgpu"):
            study.run_wgpu_with_feed_vjp_diagnostic("plain", 2, block=0)
        with self.assertRaisesRegex(NotImplementedError, "wgpu"):
            study.run_wgpu_with_geometry_vjp_diagnostic("geometry", 2)

    def test_geometry_vjp_preflight_and_resume_before_runtime(self):
        study, cp = portable_reference()
        _, foreign = portable_reference(suffix=b" ")
        exact = (3 * 4 + 4 + 4 + 256 * 2 + 4 + 7) * 4
        self.assertEqual(study.validate_geometry_vjp_diagnostic("geometry", 1), exact)
        self.assertEqual(study.validate_geometry_vjp_diagnostic(
            "geometry", 2, resume=cp, max_bytes=exact), exact)
        for method in (study.validate_geometry_vjp_diagnostic, study.run_wgpu_with_geometry_vjp_diagnostic):
            for name, update, budget, error in [
                ("plain", 2, exact, ValueError), ("missing", 2, exact, ValueError),
                ("geometry", 1, exact, ValueError), ("geometry", 3, exact, ValueError),
                ("geometry", 2, exact - 1, ValueError), ("geometry", 2, 2**20 + 1, ValueError),
                ("geometry", True, exact, TypeError), ("geometry", 2.0, exact, TypeError),
                ("geometry", 2, False, TypeError), ("geometry", -1, exact, OverflowError),
            ]:
                with self.subTest(method=method.__name__, name=name, update=update, budget=budget):
                    with self.assertRaises(error):
                        method(name, update, resume=cp, max_bytes=budget)
            with self.assertRaises(ValueError):
                method("geometry", 2, resume=foreign)

    def test_feed_vjp_preflight_checks_both_phases_before_any_runtime(self):
        study, cp = portable_reference()
        config = source.protocol.decode_json(source.fixture()[0])["config"]
        rows, w, h = config["batch"] * config["steps"], config["width"], config["hidden"]
        flags = 7 + int(config["blocks"][0])
        exact = 4 * (2*rows*w + 2*w + 2*w*h + 2*h + 3*rows*h + 2*flags + 1)
        study.validate_feed_vjp_diagnostic("plain", 2, block=0, resume=cp, max_bytes=exact)
        for method in (study.validate_feed_vjp_diagnostic, study.run_wgpu_with_feed_vjp_diagnostic):
            for name, update, block, budget, error in [
                ("plain", 2, 0, exact-1, ValueError), ("missing", 2, 0, exact, ValueError),
                ("plain", 1, 0, exact, ValueError), ("plain", 2, len(config["blocks"]), exact, ValueError),
                ("plain", 2, True, exact, TypeError), ("plain", "2", 0, exact, TypeError),
                ("plain", 2, 0, True, TypeError),
            ]:
                with self.subTest(method=method.__name__, name=name, update=update, block=block, budget=budget):
                    with self.assertRaises(error):
                        method(name, update, block=block, resume=cp, max_bytes=budget)


@unittest.skipUnless(
    os.environ.get("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS") == "1"
    and os.environ.get("SPIRALTORCH_RUN_FORWARD_GRAPH_DIAGNOSTIC_TESTS") == "1",
    "separately authorized real-GPU forward diagnostic opt-in",
)
class ForwardDiagnosticGpu(unittest.TestCase):
    def test_one_shot_read_is_thread_safe_and_keeps_original_outcome(self):
        study, _ = portable_reference()
        observation = study.run_wgpu_with_forward_diagnostic("plain", 2)
        self.assertIsNone(observation.checkpoint)
        original = observation.run_outcome_json
        report = observation.report_json
        outcome = json.loads(original)
        self.assertEqual(outcome["status"], "completed")
        self.assertEqual(outcome["capture_status"], "copies_submitted")
        self.assertIsNone(outcome["resume_checkpoint_json_sha256"])
        self.assertFalse(outcome["release_ready"])
        self.assertEqual(json.loads(report), outcome["report"])
        del study
        ready = Barrier(2, timeout=10)

        def consume():
            ready.wait()
            try:
                return "read", observation.read_diagnostic_json()
            except RuntimeError as error:
                return "error", str(error)

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: consume(), range(2)))
        reads = [value for kind, value in results if kind == "read"]
        errors = [value for kind, value in results if kind == "error"]
        self.assertEqual(len(reads), 1)
        self.assertEqual(len(errors), 1)
        self.assertIn("already consumed", errors[0])
        diagnostic = json.loads(reads[0])
        self.assertEqual(diagnostic["value_encoding"], "f32_raw_u32_bits")
        self.assertEqual(diagnostic["counter_encoding"], "u64_decimal_strings")
        self.assertEqual(diagnostic["parameter_revision"], "1")
        self.assertFalse(diagnostic["release_ready"])
        self.assertEqual(len(diagnostic["graphs"]), 5)
        with self.assertRaisesRegex(RuntimeError, "already consumed"):
            observation.read_diagnostic_json()
        self.assertEqual(observation.run_outcome_json, original)
        self.assertEqual(observation.report_json, report)
        with self.assertRaises(AttributeError):
            observation.run_outcome_json = "{}"

    def test_small_capture_budget_does_not_replace_learning_outcome(self):
        study, _ = portable_reference()
        observation = study.run_wgpu_with_forward_diagnostic("plain", 2, max_bytes=1)
        original = observation.run_outcome_json
        outcome = json.loads(original)
        self.assertEqual(outcome["status"], "completed")
        self.assertEqual(outcome["capture_status"], "error")
        self.assertTrue(outcome["diagnostic_error"])
        self.assertFalse(outcome["release_ready"])
        with self.assertRaisesRegex(RuntimeError, "diagnostic unavailable"):
            observation.read_diagnostic_json()
        self.assertEqual(observation.run_outcome_json, original)


@unittest.skipUnless(
    os.environ.get("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS") == "1"
    and os.environ.get("SPIRALTORCH_RUN_RESIDUAL_EDGE_DIAGNOSTIC_TESTS") == "1",
    "separately authorized real-GPU residual diagnostic opt-in",
)
class ResidualDiagnosticGpu(unittest.TestCase):
    def test_producers_and_successors_in_two_block_fixture(self):
        request = source.protocol.decode_json(source.fixture()[0])
        request["config"]["blocks"] = [False, False]
        for case in request["cases"]:
            plain, geometry = source.protocol.parameters(request["config"], case["seed"])
            case["parameters"] = geometry if case["geometry"] else plain
        study = st.nn.ByteCorpusStudy.from_json(source.protocol.encoded(request))

        def add_bits(left, right):
            def read(bits):
                return struct.unpack("<f", struct.pack("<I", bits))[0]
            return [struct.unpack("<I", struct.pack("<f", read(x) + read(y)))[0]
                    for x, y in zip(left, right)]

        for block, successor in enumerate(["next_block_pre", "head"]):
            obs = study.run_wgpu_with_forward_diagnostic("plain", 2, residual_block=block)
            outcome = json.loads(obs.run_outcome_json)
            self.assertEqual(outcome["schema"], "spiraltorch.byte_residual_edge_observation.v1")
            self.assertEqual((outcome["status"], outcome["capture_status"]), ("completed", "copies_submitted"))
            data = json.loads(obs.read_diagnostic_json())
            self.assertEqual(data["schema"], "spiraltorch.byte_residual_edges.v1")
            self.assertEqual(data["shared_value_spans"], {
                "first_add_to_feed": True, "second_add_to_successor": True,
            })
            self.assertEqual((data["block"], data["successor"], data["captured_bytes"]), (block, successor, 140))
            self.assertEqual([site["name"] for site in data["sites"]], [
                "block_input", "projected_attention", "first_add_output", "feed_bound_input",
                "feed_output", "second_add_output", "successor_bound_input",
            ])
            for site in data["sites"]:
                self.assertEqual(site["guard_bits"], 0)
                self.assertEqual(len(site["value_bits"]), 4)
            x, a, r, feed_input, f, y, next_input = (s["value_bits"] for s in data["sites"])
            self.assertEqual(add_bits(x, a), r)
            self.assertEqual(r, feed_input)
            self.assertEqual(add_bits(r, f), y)
            self.assertEqual(y, next_input)
            with self.assertRaisesRegex(RuntimeError, "already consumed"):
                obs.read_diagnostic_json()


@unittest.skipUnless(
    os.environ.get("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS") == "1"
    and os.environ.get("SPIRALTORCH_RUN_ACCEPTED_RESIDUAL_DIAGNOSTIC_TESTS") == "1",
    "separately authorized post-receipt diagnostic only",
)
class AcceptedResidualDiagnosticGpu(unittest.TestCase):
    def test_accepted_loss_and_training_edges_survive_evaluation_and_model_drop(self):
        import tempfile
        from byte_forward_observation import inspect_observation, save_observation

        study = st.nn.ByteCorpusStudy.from_json(source.fixture()[0])
        observed = study.run_wgpu_with_accepted_residual_diagnostic("plain", 2, block=0)
        del study
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "observed"
            pin = save_observation(observed, directory)
            result = inspect_observation(directory, pin, check_residual_adds=True)
            self.assertEqual(result["observation"]["status"], "completed")
            self.assertEqual(result["observation"]["selected_update"], 2)
            self.assertEqual(result["parameter_revision"], "1")
            self.assertEqual(result["observation"]["boundary"], "after_accepted_update_before_evaluation")
            self.assertEqual(result["source_schema"], "spiraltorch.byte_accepted_residual_edges.v1")
            self.assertEqual(result["shared_value_spans"], {
                "first_add_to_feed": True, "second_add_to_successor": True,
            })
            checks = result["residual_checks"]
            self.assertEqual(checks["words_per_site"], 4)
            self.assertFalse(any(checks["guards"].values()))
            self.assertFalse(any(checks["nonfinite_words"].values()))
            self.assertEqual(checks["copy_word_differences"], {
                "first_add_to_feed": 0, "second_add_to_successor": 0,
            })
            for site in ("first_add_output", "second_add_output"):
                self.assertEqual(checks[site]["counts"]["exact_word_matches"], 4)
            with self.assertRaisesRegex(RuntimeError, "already consumed"):
                observed.read_diagnostic_json()


@unittest.skipUnless(
    os.environ.get("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS") == "1"
    and os.environ.get("SPIRALTORCH_RUN_RESIDUAL_SEGMENT_TESTS") == "1",
    "separate opt-in for a checkpoint-producing observation",
)
class ResidualSegmentGpu(unittest.TestCase):
    def test_advance_retains_checkpoint_through_one_shot_read(self):
        import tempfile
        from byte_forward_observation import inspect_observation, save_observation

        study = st.nn.ByteCorpusStudy.from_json(source.fixture()[0])
        obs = study.advance_wgpu_with_accepted_residual_diagnostic("plain", 1, block=0, stop_after=1)
        self.assertEqual(obs.checkpoint.completed_updates, 1)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "segment"
            pin = save_observation(obs, directory)
            meta = inspect_observation(directory, pin)["observation"]
            self.assertEqual((meta["selected_update"], meta["stop_after"], meta["total_updates"]), (1, 1, 2))
            loaded = study.checkpoint_from_json((directory / "checkpoint.json").read_bytes())
            self.assertEqual(loaded.to_json(), obs.checkpoint.to_json())
            study.validate_forward_diagnostic("plain", 2, resume=loaded, residual_block=0)
            with self.assertRaisesRegex(RuntimeError, "already consumed"):
                obs.read_diagnostic_json()


@unittest.skipUnless(
    os.environ.get("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS") == "1"
    and os.environ.get("SPIRALTORCH_RUN_FEED_VJP_DIAGNOSTIC_TESTS") == "1",
    "separately authorized feed VJP device contract, not ordinary CI",
)
class FeedVjpDiagnosticGpu(unittest.TestCase):
    def test_snapshot_and_update_identity_survive_model_drop(self):
        import inspect_byte_feed_vjp as reader
        study = st.nn.ByteCorpusStudy.from_json(source.fixture()[0])
        identity = study.request_sha256
        obs = study.run_wgpu_with_feed_vjp_diagnostic("plain", 2, block=0)
        del study
        outcome = json.loads(obs.run_outcome_json)
        self.assertEqual(outcome["schema"], "spiraltorch.byte_feed_vjp_observation.v1")
        self.assertEqual((outcome["status"], outcome["capture_status"], outcome["after_capture_status"]),
                         ("completed", "copies_submitted", "copies_submitted"))
        self.assertEqual(json.loads(obs.report_json), outcome["report"])
        raw = json.loads(obs.read_diagnostic_json())
        self.assertEqual((raw["request_sha256"], raw["update"], raw["block"], raw["parameter_revision"]),
                         (identity, 2, 0, "1"))
        result = reader.summarize(raw)
        self.assertEqual(result["status"], "observed")
        self.assertEqual((result["input_shape"], result["hidden"], result["arithmetic"]["cells"]),
                         ([1, 2, 2], 2, 4))
        def floats(parts, key):
            return [struct.unpack(">f", n.to_bytes(4, "big"))[0] for n in parts[key]]
        before, after = (raw["graph"][p]["words"] for p in ("before", "after"))
        x, delta = floats(before, "normalized_input"), floats(after, "affine_delta")
        self.assertGreater(max(map(abs, delta)), 0.)
        # This small fixture has two terms per reduction. The bounds cover
        # f32 addition/product rounding, not agreement between training runs.
        for j, observed in enumerate(floats(after, "bias_gradient")):
            terms = delta[j::2]
            self.assertAlmostEqual(observed, sum(terms), delta=2**-20*sum(map(abs,terms))+2**-124)
        for cell, observed in enumerate(floats(after, "weight_gradient")):
            i, j = divmod(cell, 2)
            terms = [x[r*2+i]*delta[r*2+j] for r in range(2)]
            self.assertAlmostEqual(observed, sum(terms), delta=2**-20*sum(map(abs,terms))+2**-124)
        self.assertFalse(result["release_ready"])
        with self.assertRaisesRegex(RuntimeError, "already consumed"):
            obs.read_diagnostic_json()


@unittest.skipUnless(
    os.environ.get("SPIRALTORCH_RUN_WGPU_RUNTIME_TESTS") == "1"
    and os.environ.get("SPIRALTORCH_RUN_GEOMETRY_VJP_DIAGNOSTIC_TESTS") == "1",
    "separately authorized geometry VJP device contract, not ordinary CI",
)
class GeometryVjpDiagnosticGpu(unittest.TestCase):
    def test_gradient_sites_belong_to_the_accepted_step(self):
        study = st.nn.ByteCorpusStudy.from_json(source.fixture()[0])
        identity = study.request_sha256
        obs = study.run_wgpu_with_geometry_vjp_diagnostic("geometry", 2, max_bytes=2172)
        del study
        outcome = json.loads(obs.run_outcome_json)
        self.assertEqual(outcome["schema"], "spiraltorch.byte_geometry_vjp_observation.v1")
        self.assertEqual((outcome["status"], outcome["capture_status"]), ("completed", "copies_submitted"))
        self.assertEqual(json.loads(obs.report_json), outcome["report"])
        point = outcome["report"]["cases"][1]["training"][1]
        bits = int.from_bytes(struct.pack(">f", point["ce"]), "big")
        self.assertEqual((outcome["selected_update"], outcome["accepted_ce_f32_bits"]), (2, bits))
        raw = json.loads(obs.read_diagnostic_json())
        self.assertEqual(raw["schema"], "spiraltorch.byte_geometry_vjp.v1")
        self.assertEqual((raw["request_sha256"], raw["case"], raw["update"], raw["parameter_revision"]),
                         (identity, "geometry", 2, "1"))
        self.assertEqual((raw["accepted_ce_f32_bits"], raw["captured_bytes"]), (bits, 2172))
        shapes = {key: [1, 2, 2] for key in ("geometry_drive", "geometry_input", "block_stack_input",
                                             "embedding_output")}
        shapes.update(token_gradient=[256, 2], position_gradient=[2, 2], forward_projection_weight=[2, 2])
        self.assertEqual({k: s["shape"] for k, s in raw["sites"].items()}, shapes)
        for key in ("sum", "requested_token_scatter", "position_scatter"):
            self.assertEqual(raw["host_comparison"][key + "_f32_different_words"], 0)
        self.assertFalse(raw["release_ready"])
        with self.assertRaisesRegex(RuntimeError, "already consumed"):
            obs.read_diagnostic_json()


if __name__ == "__main__":
    unittest.main()

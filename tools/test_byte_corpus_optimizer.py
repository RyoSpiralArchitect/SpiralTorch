"""Synthetic receipts test fail-closed verification, not learning efficacy."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STUDY = load("byte_corpus_study")
OPT = load("byte_corpus_optimizer")
FIXTURE = load("test_byte_corpus_study")
RESUME_FIXTURE = load("test_verify_byte_corpus_resume")
RESUME = load("verify_byte_corpus_resume")


def recipe():
    return dict(kind=OPT.ADAMW, beta1=.9, beta2=.999, epsilon=1e-5,
                weight_decay=.01, geometry_weight_decay=0.)


def wrap(request, optimizer=None):
    result = copy.deepcopy(request)
    result.update(schema=STUDY.REQUEST_V9, design_schema=request["schema"],
                  optimizer=recipe() if optimizer is None else optimizer)
    return result


def state(case, controls, cursor):
    if controls["kind"] == OPT.SGD:
        return None
    slots = []
    for p in case["parameters"]:
        clock = 0 if STUDY.parameter_frozen(case, p["name"]) else cursor
        slots.append(dict(shape=p["shape"], steps=clock,
                          first=[STUDY.f32(.01) if clock else 0.] * len(p["values"]),
                          second=[STUDY.f32(.001) if clock else 0.] * len(p["values"])))
    return {**{key: controls[key] for key in ("beta1", "beta2", "epsilon")}, "slots": slots}


def comparison_fixture(optimizer=None):
    raw, reference, actual = FIXTURE.frozen_fixture()
    request = wrap(STUDY.decode_json(raw), optimizer)
    raw = STUDY.encoded(request)
    controls = OPT.recipe(request)
    for report in (reference, actual):
        report.update(schema="spiraltorch.byte_corpus.result.v9",
                      request_sha256=STUDY.digest(raw), design_schema=request["design_schema"],
                      optimizer=controls)
        for case, row in zip(request["cases"], report["cases"]):
            row["optimizer_state"] = state(case, controls, 2)
    return raw, reference, actual


def resume_fixture(optimizer=None):
    args = RESUME_FIXTURE.frozen_fixture()
    args[0]["rate"] = .001
    args[0] = wrap(args[0], optimizer)
    controls = OPT.recipe(args[0])
    for report in args[2:5]:
        report["schema"] = report["schema"][:-1] + "9"
        report.update(design_schema=args[0]["design_schema"], optimizer=controls)
        for case, row in zip(args[0]["cases"], report["cases"]):
            row["optimizer_state"] = state(case, controls, 1 if report is args[3] else 2)
    args[5]["schema"] = "spiraltorch.byte_corpus.checkpoint.v9"
    if controls["kind"] == OPT.ADAMW:
        for case, saved in zip(args[0]["cases"], args[5]["cases"]):
            model = json.loads(saved["model_json"])
            model.update(model_schema=model["schema"], schema="spiraltorch.nn.byte_decoder_checkpoint.v6",
                         update_rule=OPT.ADAMW, optimizer=state(case, controls, 1))
            saved["model_json"] = json.dumps(model)
    return args


class OptimizerStudyTests(unittest.TestCase):
    def test_eight_geometry_designs_keep_validation_after_wrapping(self):
        sources = [FIXTURE.fixture()[0], FIXTURE.frozen_fixture()[0], FIXTURE.metric_fixture()[0]]
        sources += [load("test_byte_corpus_" + name).fixture()[0]
                    for name in ("calibration", "fisher", "headwise", "mixture")]
        sources.append(load("test_byte_corpus_query").fixture()[1])
        for index, raw in enumerate(sources, 1):
            request = STUDY.decode_json(raw)
            for optimizer in (recipe(), {"kind": OPT.SGD}):
                wrapped = wrap(request, optimizer)
                self.assertEqual(STUDY.request_version(wrapped), 9)
                self.assertEqual(STUDY.request_version(OPT.design(wrapped)), index)
                self.assertEqual(OPT.design(wrapped), request)

    def test_null_unknown_and_lossy_controls_reject(self):
        request = wrap(STUDY.decode_json(FIXTURE.fixture()[0]))
        for key in ("optimizer", "design_schema"):
            for null in (False, True):
                invalid = copy.deepcopy(request)
                if null:
                    invalid[key] = None
                else:
                    del invalid[key]
                with self.assertRaises(ValueError):
                    STUDY.request_version(invalid)
        for key in OPT.FIELDS:
            for bad in (None, True, -1., 1e100, 1e-100, 1e-40, float("nan")):
                invalid = copy.deepcopy(request)
                invalid["optimizer"][key] = bad
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    STUDY.request_version(invalid)
        for controls in ({}, {"kind": OPT.SGD, "weight_decay": 0.}, {"kind": "adam"}):
            with self.assertRaises(ValueError):
                STUDY.request_version(wrap(OPT.design(request), controls))
        for key in ("optimizer", "design_schema"):
            legacy = OPT.design(request)
            legacy[key] = request[key]
            with self.assertRaises(ValueError):
                STUDY.request_version(legacy)

    def test_comparison_checks_optimizer_history_and_existing_contrasts(self):
        for controls in (recipe(), {"kind": OPT.SGD}):
            args = comparison_fixture(controls)
            result = STUDY.compare(*args)
            self.assertEqual(result["schema"], "spiraltorch.byte_corpus.comparison.v9")
            self.assertIn("learned_geometry_minus_frozen_bpb", result["paired_deltas"][0])
            for key in ("optimizer", "design_schema"):
                invalid = copy.deepcopy(args)
                del invalid[2][key]
                with self.assertRaises(ValueError):
                    STUDY.compare(*invalid)
            invalid = copy.deepcopy(args)
            del invalid[2]["cases"][0]["optimizer_state"]
            with self.assertRaises(ValueError):
                STUDY.compare(*invalid)
        for field, value in (("steps", 1), ("steps", True), ("shape", [1]),
                             ("first", [float("nan")]), ("second", [-1.])):
            args = comparison_fixture()
            args[2]["cases"][0]["optimizer_state"]["slots"][0][field] = value
            with self.assertRaises(ValueError):
                STUDY.compare(*args)
        args = comparison_fixture()
        args[2]["cases"][0]["optimizer_state"]["slots"][0]["first"][0] += .1
        with self.assertRaises(ValueError):
            STUDY.compare(*args)
        args = comparison_fixture()
        args[2]["cases"][2]["optimizer_state"]["slots"][2]["first"][0] = -0.
        with self.assertRaises(ValueError):
            STUDY.compare(*args)

    def test_saved_beta_must_not_underflow_during_json_decode(self):
        for zero, literal in ((0.0, "1e-400"), (-0.0, "-1E-400")):
            args = resume_fixture({**recipe(), "beta1": zero})
            saved = args[5]["cases"][0]
            model = json.loads(saved["model_json"])
            model["optimizer"]["beta1"] = "transport_value"
            template = json.dumps(model)
            saved["model_json"] = template.replace('"transport_value"', str(zero) + "e-400")
            self.assertTrue(RESUME.verify(*args)["passed"])
            saved["model_json"] = template.replace('"transport_value"', literal)
            with self.subTest(literal=literal), self.assertRaisesRegex(ValueError, "underflows float64"):
                RESUME.verify(*args)

    def test_recipe_midpoint_is_unambiguous_or_rejected_before_narrowing(self):
        halfway = "1.000000059604644775390625"
        for key in (*sorted(OPT.FIELDS), "max_norm"):
            def read(number):
                return STUDY.decode_json('{"other":1.0000000596046448,"' + key + '":' + number + '}')

            with self.subTest(field=key):
                self.assertEqual(read(halfway)[key], float(halfway))
                self.assertEqual(read("1.0000000596046447753906249")[key], float(halfway))
                self.assertEqual(STUDY.f32(read("1.0000000596046449")[key]), 1. + 2**-23)
                with self.assertRaisesRegex(ValueError, "ambiguous training recipe"):
                    read("1.0000000596046448")
                with self.assertRaisesRegex(ValueError, "ambiguous training recipe"):
                    read(str(2**80 + 2**56 + 1))

    def test_bound_recipes_roundtrip_midpoints_without_rewriting_other_controls(self):
        halfway = "1.000000059604644775390625"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            design = FIXTURE.fixture()[0]
            (root / "design").write_bytes(design)
            raw = json.dumps({**recipe(), "weight_decay": "value"}).replace('"value"', halfway)
            (root / "adam").write_text(raw, encoding="utf-8")
            (root / "clip").write_text('{"kind":"active_global_l2.v1","max_norm":' + halfway + '}',
                                       encoding="utf-8")
            cli = [sys.executable, "-ISB", STUDY.__file__]
            subprocess.run([*cli, "bind-optimizer", "design", "adam", "v9"], cwd=root, check=True)
            v9 = STUDY.decode_json((root / "v9").read_bytes())
            self.assertEqual(v9["optimizer"], {**recipe(), "weight_decay": 1.})
            v9["optimizer"]["weight_decay"] = "value"
            (root / "legacy").write_text(json.dumps(v9).replace('"value"', halfway), encoding="utf-8")
            subprocess.run([*cli, "bind-gradient-clip", "legacy", "clip", "v10"], cwd=root, check=True)
            v10 = STUDY.decode_json((root / "v10").read_bytes())
            self.assertEqual(v10["optimizer"], {**recipe(), "weight_decay": 1.})
            self.assertEqual(v10["gradient_clip"]["max_norm"], 1.)
            self.assertEqual(STUDY.request_version(v10), 10)

    def test_resume_difference_names_only_known_optimizer_fields(self):
        for name in sorted(OPT.FIELDS):
            args = resume_fixture()
            args[4]["optimizer"] = {**args[4]["optimizer"], name: .125}
            with self.subTest(field=name), self.assertRaises(ValueError) as error:
                RESUME.verify(*args)
            self.assertEqual(str(error.exception), "resumed report differs from uninterrupted report: "
                             "report.optimizer." + name)
        args = resume_fixture()
        args[4]["cases"][0]["optimizer_state"]["beta1"] = .125
        with self.assertRaises(ValueError) as error:
            RESUME.verify(*args)
        self.assertEqual(str(error.exception), "resumed report differs from uninterrupted report: "
                         "report.cases[0].optimizer_state.beta1")

    def test_resume_preserves_signed_zero_in_adamw_controls(self):
        for name in ("beta1", "beta2", "weight_decay", "geometry_weight_decay"):
            for zero in (0.0, -0.0):
                args = resume_fixture({**recipe(), name: zero})
                self.assertTrue(RESUME.verify(*args)["passed"])
                changed = copy.deepcopy(args)
                changed[3]["optimizer"] = {**changed[3]["optimizer"], name: -zero}
                with self.subTest(name=name, zero=zero, source="recipe"), self.assertRaisesRegex(
                        ValueError, "optimizer/design report identity"):
                    RESUME.verify(*changed)
                if name in ("beta1", "beta2"):
                    changed = copy.deepcopy(args)
                    changed[3]["cases"][0]["optimizer_state"][name] = -zero
                    with self.subTest(name=name, zero=zero, source="paused"), self.assertRaisesRegex(
                            ValueError, "optimizer configuration"):
                        RESUME.verify(*changed)
                    saved = args[5]["cases"][0]
                    model = json.loads(saved["model_json"])
                    model["optimizer"][name] = -zero
                    saved["model_json"] = json.dumps(model)
                    with self.subTest(name=name, zero=zero, source="saved"), self.assertRaisesRegex(
                            ValueError, "optimizer configuration"):
                        RESUME.verify(*args)

    def test_resume_binds_model_history_to_paused_readback(self):
        for controls in (recipe(), {"kind": OPT.SGD}):
            args = resume_fixture(controls)
            result = RESUME.verify(*args)
            self.assertTrue(result["saved_optimizer_bits_and_clocks_match"])
            self.assertEqual(result["schema"], "spiraltorch.byte_corpus.resume_verification.v9")
        for mutation in ("moment", "clock", "beta", "topology", "dropped", "frozen"):
            args = resume_fixture()
            index = 2 if mutation == "frozen" else 0
            model = json.loads(args[5]["cases"][index]["model_json"])
            if mutation == "moment":
                model["optimizer"]["slots"][0]["first"][0] += .01
            elif mutation == "clock":
                model["optimizer"]["slots"][0]["steps"] = 2
            elif mutation == "beta":
                model["optimizer"]["beta1"] = .8
            elif mutation == "topology":
                model["model_schema"] = "spiraltorch.nn.byte_decoder_checkpoint.v5"
            elif mutation == "frozen":
                model["optimizer"]["slots"][2]["steps"] = 1
            else:
                del model["optimizer"]
            args[5]["cases"][index]["model_json"] = json.dumps(model)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                RESUME.verify(*args)

    def test_resume_cannot_erase_nonzero_moments_when_narrowing(self):
        for case, slot in ((0, 0), (2, 2)):
            for name, value in (("first", 1e-60), ("first", -1e-60), ("second", 2.**-150)):
                for source in ("model", "paused"):
                    with self.subTest(case=case, name=name, value=value, source=source):
                        args = resume_fixture()
                        paused = args[3]["cases"][case]["optimizer_state"]["slots"][slot]
                        saved = args[5]["cases"][case]
                        model = STUDY.decode_json(saved["model_json"])
                        stored = model["optimizer"]["slots"][slot]
                        self.assertEqual(paused["steps"], 0 if case == 2 else 1)
                        zero = -0. if value < 0 and case == 0 else 0.
                        stored[name][0] = value if source == "model" else zero
                        paused[name][0] = value if source == "paused" else zero
                        saved["model_json"] = json.dumps(model)
                        with self.assertRaisesRegex(ValueError, "moment underflows"):
                            RESUME.verify(*args)

    def test_resume_rejects_moment_double_rounding_instead_of_claiming_bit_identity(self):
        for field, literal in (("first", "-1.0000000596046448"), ("second", "1.0000000596046448"),
                               ("first", str(2**80 + 2**56 + 1))):
            with self.subTest(field=field, literal=literal):
                args = resume_fixture()
                saved = args[5]["cases"][0]
                model = STUDY.decode_json(saved["model_json"])
                paused = args[3]["cases"][0]["optimizer_state"]["slots"][0]
                paused[field][0] = STUDY.f32(float(literal))
                model["optimizer"]["slots"][0][field][0] = "ambiguous"
                raw = json.dumps(model).replace('"ambiguous"', literal)
                saved["model_json"] = raw
                with self.assertRaisesRegex(ValueError, "ambiguous optimizer moment: " + field):
                    RESUME.verify(*args)
                paused[field][0] = "ambiguous"
                with self.assertRaisesRegex(ValueError, "ambiguous optimizer moment: " + field):
                    STUDY.decode_json(json.dumps(args[3]).replace('"ambiguous"', literal))

    def test_finite_integer_moment_near_overflow_rejects_ambiguous_transport(self):
        args = resume_fixture()
        saved = args[5]["cases"][0]
        model = STUDY.decode_json(saved["model_json"])
        maximum = 2**128 - 2**103 - 1
        self.assertEqual(STUDY.scalar_bits(maximum).hex(), "7f7fffff")
        model["optimizer"]["slots"][0]["first"][0] = maximum
        saved["model_json"] = json.dumps(model)
        args[3]["cases"][0]["optimizer_state"]["slots"][0]["first"][0] = STUDY.parameter_word(maximum)
        with self.assertRaisesRegex(ValueError, "ambiguous optimizer moment: first"):
            RESUME.verify(*args)

    def test_verify_rejects_ambiguous_moments_in_an_already_decoded_report(self):
        for field in ("first", "second"):
            for value in (2**80 + 2**56 + 1, 2**128 - 2**103 - 1):
                with self.subTest(field=field, value=value):
                    args = resume_fixture()
                    saved = args[5]["cases"][0]
                    model = STUDY.decode_json(saved["model_json"])
                    word = STUDY.parameter_word(value)
                    model["optimizer"]["slots"][0][field][0] = word
                    saved["model_json"] = json.dumps(model)
                    paused = args[3]["cases"][0]["optimizer_state"]["slots"][0]
                    paused[field][0] = value
                    with self.assertRaisesRegex(ValueError, "ambiguous optimizer moment: " + field):
                        RESUME.verify(*args)
                    paused[field][0] = word
                    self.assertTrue(RESUME.verify(*args)["passed"])

    def test_exact_moment_tie_and_other_keys_remain_readable(self):
        tie = "1.000000059604644775390625"
        slot = '{"shape":[1],"steps":1,"first":[' + tie + '],"second":[1.0000000596046449]}'
        record = STUDY.decode_json('{"first":[1.0000000596046448],"slot":' + slot + '}')
        self.assertEqual(record["slot"]["first"][0], float(tie))
        self.assertEqual(STUDY.f32(record["slot"]["second"][0]), 1. + 2**-23)

    def test_active_moments_retain_subnormals_and_signed_zero(self):
        args = resume_fixture()
        paused = args[3]["cases"][0]["optimizer_state"]["slots"][0]
        saved = args[5]["cases"][0]
        model = STUDY.decode_json(saved["model_json"])
        stored = model["optimizer"]["slots"][0]
        for name, value in (("first", -0.), ("first", -2.**-149), ("second", 2.**-149)):
            paused[name][0] = stored[name][0] = value
            saved["model_json"] = json.dumps(model)
            self.assertTrue(RESUME.verify(*args)["passed"])
        stored["first"][0] = -0.
        paused["first"][0] = 0.
        saved["model_json"] = json.dumps(model)
        with self.assertRaisesRegex(ValueError, "moment bits differ"):
            RESUME.verify(*args)

    def test_erased_tiny_moments_cannot_hide_below_weight_tolerance(self):
        for moment in ("first", "second"):
            args = comparison_fixture()
            for report in args[1:]:
                for row in report["cases"]:
                    for slot in row["optimizer_state"]["slots"]:
                        if slot["steps"]:
                            slot[moment] = [1e-20] * len(slot[moment])
            self.assertTrue(STUDY.compare(*args)["numerical_checks_passed"])
            for row in args[2]["cases"]:
                for slot in row["optimizer_state"]["slots"]:
                    slot[moment] = [0.] * len(slot[moment])
            with self.assertRaisesRegex(ValueError, "unqualified optimizer moment"):
                STUDY.compare(*args)

    def test_completed_checkpoint_must_equal_no_op_resume_including_moments(self):
        args = resume_fixture()
        args[3] = copy.deepcopy(args[2])
        args[5]["completed_updates"] = 2
        for row, saved in zip(args[3]["cases"], args[5]["cases"]):
            saved["training"] = copy.deepcopy(row["training"])
            saved["validation"] = [{key: point[key] for key in ("revision", "batch_losses")}
                                   for point in row["validation"]]
            model = json.loads(saved["model_json"])
            model["attempted_revision"] = "2"
            model["optimizer"] = copy.deepcopy(row["optimizer_state"])
            saved["model_json"] = json.dumps(model)
        self.assertTrue(RESUME.verify(*args)["passed"])
        model = json.loads(args[5]["cases"][0]["model_json"])
        model["optimizer"]["slots"][0]["first"][0] = 123.
        args[5]["cases"][0]["model_json"] = json.dumps(model)
        args[3]["cases"][0]["optimizer_state"]["slots"][0]["first"][0] = 123.
        with self.assertRaisesRegex(ValueError, "no-op resume"):
            RESUME.verify(*args)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "independent PyTorch optional")
    def test_real_torch_optimizer_respects_none_gradient_freeze(self):
        request = wrap(STUDY.decode_json(FIXTURE.frozen_fixture()[0]))
        request["rate"] = .001
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            STUDY.write_new(path / "request.json", request)
            STUDY.reference(SimpleNamespace(request=path / "request.json", output=path / "reference.json"))
            report = STUDY.decode_json((path / "reference.json").read_bytes())
        OPT.metadata(request, report)
        for case, row in zip(request["cases"], report["cases"]):
            OPT.validate_state(case, row["optimizer_state"], OPT.recipe(request), 2, STUDY.parameter_frozen)
        self.assertNotEqual(report["cases"][0]["final_parameters"][0], request["cases"][0]["parameters"][0]["values"])


if __name__ == "__main__":
    unittest.main()

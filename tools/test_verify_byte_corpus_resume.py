import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import unittest

SPEC = importlib.util.spec_from_file_location("resume", Path(__file__).with_name("verify_byte_corpus_resume.py"))
RESUME = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RESUME)


def model_fixture(geometry):
    parameters = []

    def parameter(shape, role=None):
        value = {"shape": shape, "values": [0.1] * math.prod(shape)}
        parameters.append(copy.deepcopy(value))
        if role:
            value["role"] = role
        return value

    def graph(specs, stages, version=2):
        return {"schema": f"spiraltorch.nn.inference_plan.v{version}",
                "input_shape": [1, 2, 2], "parameters": [parameter(shape, role) for role, shape in specs],
                "stages": stages}

    norm = {"kind": "layer_norm", "gain": 0, "bias": 1, "epsilon": 1e-5}
    linear = {"kind": "linear", "weight": 0, "bias": 1, "gelu": False}
    model = {"token": parameter([256, 2]), "position": parameter([2, 2]), "geometry": None}
    if geometry:
        projection = graph([("weight", [2, 2]), ("bias", [2])], [linear])
        model["geometry"] = {"projection": projection, "curvature": -0.75,
                              "raw_decay": parameter([1])["values"],
                              "raw_phase": parameter([1])["values"],
                              "raw_gains": [parameter([1])["values"]]}
    block = {"heads": 1,
             "pre": graph([("gain", [2]), ("bias", [2])], [norm], 3),
             "qkv": graph([("weight", [2, 6]), ("bias", [6])], [linear]),
             "output": graph([("weight", [2, 2]), ("bias", [2])], [linear]),
             "feed_forward": graph([("gain", [2]), ("bias", [2]), ("weight", [2, 2]),
                                    ("bias", [2]), ("weight", [2, 2]), ("bias", [2])],
                                   [norm, {"kind": "linear", "weight": 2, "bias": 3, "gelu": True},
                                    {"kind": "linear", "weight": 4, "bias": 5, "gelu": False}], 3)}
    model["blocks"] = [block]
    model["head"] = graph([("gain", [2]), ("bias", [2]), ("weight", [2, 256]), ("bias", [256])],
                          [norm, {"kind": "linear", "weight": 2, "bias": 3, "gelu": False}], 3)
    return {"schema": "spiraltorch.nn.byte_decoder_checkpoint.v1", "attempted_revision": "1",
            "update_rule": "stateless_sgd.v1", "window_state": "reset_positions_and_geometry.v1",
            "model": model}, parameters


def fixture():
    request = {"schema": "spiraltorch.byte_corpus.request.v1", "config": {"batch": 1, "steps": 2}, "train_batches": [0, 1],
               "checkpoint_every": 2, "validation_batches": [0], "cases": []}
    full = {"schema": "spiraltorch.byte_corpus.result.v1", "engine": "spiraltorch",
            "request_sha256": "hash", "adapter": "same", "cases": []}
    checkpoint = {"schema": "spiraltorch.byte_corpus.checkpoint.v1", "request_sha256": "hash",
                  "completed_updates": 1, "cases": []}
    for name, geometry in (("plain", False), ("geometry", True)):
        model, parameters = model_fixture(geometry)
        request["cases"].append({"name": name, "seed": 7, "geometry": geometry,
                                 "parameters": parameters})
        training = [{"revision": n, "ce": 2.0} for n in (1, 2)]
        validation = [{"revision": n, "batch_losses": [2.0], "mean_ce": 2.0,
                       "bits_per_byte": 2.0 / math.log(2), "target_bytes": 2} for n in (0, 2)]
        full["cases"].append({"name": name, "seed": 7, "geometry": geometry,
                              "parameter_tensors": len(parameters),
                              "parameter_scalars": sum(len(p["values"]) for p in parameters),
                              "training": training, "validation": validation,
                              "final_parameters": [p["values"] for p in parameters]})
        checkpoint["cases"].append({"name": name, "training": copy.deepcopy(training[:1]),
                                    "validation": [{"revision": 0, "batch_losses": [2.0]}],
                                    "model_json": json.dumps(model)})
    partial = copy.deepcopy(full)
    partial["schema"] = "spiraltorch.byte_corpus.partial.v1"
    for case in partial["cases"]:
        case["training"] = case["training"][:1]
        case["validation"] = case["validation"][:1]
    return [request, "hash", full, partial, copy.deepcopy(full), checkpoint]


def observation_fixture(cursor):
    """Synthetic v1 owner for the pre-update 1 or 2 reader controls."""
    if cursor not in (0, 1):
        raise ValueError("expected a fixture cursor")
    saved = fixture()[5]
    saved["completed_updates"] = cursor
    for case in saved["cases"]:
        model = json.loads(case["model_json"])
        model["attempted_revision"] = str(cursor)
        case["model_json"] = json.dumps(model)
        case["training"] = case["training"][:cursor]
    return saved


def parameter_observation(checkpoint, *, swap_qkv_axes=False, completed=False,
                          positional_training=False):
    """Artificial plain-model capture shared by both client tests. No device."""
    cursor = checkpoint["completed_updates"]
    # Fresh two-update fixture: one initial validation, none between updates.
    if cursor not in (0, 1):
        raise ValueError("expected the cursor before update 1 or 2")
    forwards = str(cursor + 2)
    case = checkpoint["cases"][0]
    parameters = RESUME.stored_parameters(json.loads(case["model_json"]), cursor)
    shapes = [p["shape"] for p in parameters]
    bits = [[struct.unpack("!I", RESUME.f32(x))[0] for x in p["values"]] for p in parameters]
    bits[4][3] ^= 1  # one bit in the fused QKV weight, not its same-width bias
    graphs = []
    words = 0
    for name, slots, widths in (
        ("block.0.pre", [2, 3], [2, 2]),
        ("block.0.attention.qkv", [4, 5], [2, 6]),
        ("block.0.attention.output", [6, 7], [2, 2]),
        ("block.0.feed_forward", list(range(8, 14)), [2, 2, 2, 2]),
        ("head", list(range(14, 18)), [2, 2, 256]),
    ):
        values = [[0] * (2 * width) for width in widths]
        flags = [0] * (len(widths) + 3)
        words += sum(len(bits[i]) for i in slots) + sum(map(len, values)) + len(flags) + 1
        graphs.append(dict(name=name, model_slots=slots, diagnostic=dict(
            parameter_shapes=[shapes[i] for i in slots], parameter_bits=[bits[i] for i in slots],
            input_generation=forwards, submitted_forward=forwards, parameter_revision=str(cursor + 1),
            submitted_backwards_at_capture=str(cursor), forward_flags=flags, prediction_flags=0,
            activation_shapes=[[1, 2, width] for width in widths], activation_bits=values)))
    if swap_qkv_axes:
        # Preserve every bit and the byte count; pin the malformed shape too.
        graphs[1]["diagnostic"]["activation_shapes"][1] = [2, 1, 6]
    capture = dict(schema="spiraltorch.byte_decoder_graph_diagnostic.v1", diagnostic_only=True,
                   release_ready=False, value_encoding="f32_raw_u32_bits",
                   counter_encoding="u64_decimal_strings", parameter_revision=str(cursor),
                   submitted_forward=forwards, captured_bytes=4 * words, model_parameter_shapes=shapes,
                   direct_model_slots=[0, 1], graphs=graphs)
    outcome = dict(schema="spiraltorch.byte_forward_graph_diagnostic.v1",
                   boundary="after_forward_and_loss_submission_before_backward",
                   case=case["name"], request_sha256=checkpoint["request_sha256"],
                   start_after_update=0, requested_before_update=cursor + 1,
                   resume_checkpoint_json_sha256=None,
                   resume_checkpoint_hash_encoding="ByteCorpusStudyCheckpoint::to_json",
                   capture_status="copies_submitted", max_capture_bytes=4 * words,
                   status="error", error="synthetic later failure", all_cases_completed=False,
                   release_ready=False)
    files = {}
    if completed:
        # Minimal history only. Both head rows have uniform logits; the
        # deliberately different CE values distinguish the two cursors.
        report = dict(schema="spiraltorch.byte_corpus.result.v1", engine="spiraltorch",
                      request_sha256=checkpoint["request_sha256"],
                      cases=[dict(name=c["name"],
                                  training=[dict(revision=1, ce=1.25), dict(revision=2, ce=2.5)],
                                  validation=[dict(revision=n, batch_losses=[2.0], mean_ce=2.0,
                                                   bits_per_byte=2.0 / math.log(2), target_bytes=2)
                                              for n in (0, 2)])
                             for c in checkpoint["cases"]])
        if positional_training:
            training = report["cases"][0]["training"]
            training[cursor] = [cursor + 1, training[cursor]["ce"]]
        del outcome["error"]
        outcome.update(status="completed", all_cases_completed=True, report=report)
        files["report.json"] = hashlib.sha256(json.dumps(report, separators=(",", ":")).encode()).hexdigest()
    payload = json.dumps(capture, separators=(",", ":"))
    raw = json.dumps(outcome, separators=(",", ":"))
    files["run-outcome.json"] = hashlib.sha256(raw.encode()).hexdigest()
    files["capture.json"] = hashlib.sha256(payload.encode()).hexdigest()
    receipt = json.dumps({"schema": "spiraltorch.byte_forward_files.v1", "files": files}, sort_keys=True)
    return dict(observation_json=receipt, expected_sha256=hashlib.sha256(receipt.encode()).hexdigest(),
                outcome_json=raw, capture_json=payload)


def frozen_fixture():
    args = fixture()
    request = args[0]
    request["schema"] = "spiraltorch.byte_corpus.request.v2"
    for value in [request, *args[2:]]:
        value["cases"].append(copy.deepcopy(value["cases"][1]))
        value["cases"][2]["name"] = "frozen"
    for index, case in enumerate(request["cases"]):
        case["geometry_update"] = "frozen" if index == 2 else "train"
        for i, parameter in enumerate(case["parameters"]):
            if case["geometry"] and 2 <= i < 7:
                parameter["name"] = "geometry." + str(i)
            else:
                parameter["name"] = "other." + str(i - 5 if case["geometry"] and i >= 7 else i)
    for report in args[2:5]:
        report["schema"] = report["schema"].removesuffix("v1") + "v2"
        for spec, case in zip(request["cases"], report["cases"]):
            case["geometry_update"] = spec["geometry_update"]
            case["trainable_parameter_scalars"] = sum(len(p["values"]) for p in spec["parameters"]
                if spec["geometry_update"] != "frozen" or not p["name"].startswith("geometry."))
    args[5]["schema"] = "spiraltorch.byte_corpus.checkpoint.v2"
    return args


def metric_fixture():
    args = frozen_fixture()
    request = args[0]
    request["schema"] = RESUME.STUDY.REQUEST_V3
    for value in [request, *args[2:]]:
        value["cases"] += copy.deepcopy(value["cases"][1:3])
        value["cases"][3]["name"], value["cases"][4]["name"] = "flat", "flat_frozen"
    for i in range(1, 5):
        request["cases"][i]["pair_metric"] = RESUME.STUDY.POINCARE if i < 3 else RESUME.STUDY.FLAT
    for report in args[2:5]:
        report["schema"] = report["schema"].removesuffix("v2") + "v3"
        for case, spec in zip(report["cases"], request["cases"]):
            case["pair_metric"] = spec.get("pair_metric")
    args[5]["schema"] = "spiraltorch.byte_corpus.checkpoint.v3"
    for case in args[5]["cases"][3:]:
        model = json.loads(case["model_json"])
        model["schema"] = "spiraltorch.nn.byte_decoder_checkpoint.v2"
        model["model"]["geometry"]["pair_metric"] = RESUME.STUDY.FLAT
        case["model_json"] = json.dumps(model)
    return args


def calibrated_fixture():
    args = metric_fixture()
    request = args[0]
    request["schema"] = RESUME.STUDY.REQUEST_V4
    request["bias_calibration"] = dict(source_request_sha256="a" * 64, train_batch_indices=[0, 1], relative_tolerance=1e-5)
    for value in [request, *args[2:]]:
        value["cases"] += copy.deepcopy(value["cases"][3:5])
        value["cases"][5]["name"], value["cases"][6]["name"] = "matched", "matched_frozen"
    for i, case in enumerate(request["cases"]):
        case["bias_initialization"] = RESUME.STUDY.MATCHED if i >= 5 else RESUME.STUDY.ORIGINAL
        if case["geometry"]:
            case["parameters"][6]["name"] = "geometry.raw_gain.0"
        if i >= 5:
            case["parameters"][6]["values"] = [.25]
    for report in args[2:5]:
        report["schema"] = report["schema"].removesuffix("v3") + "v4"
        report["bias_calibration"] = copy.deepcopy(request["bias_calibration"])
        for i, (case, spec) in enumerate(zip(report["cases"], request["cases"])):
            case["bias_initialization"] = spec["bias_initialization"]
            if i >= 5:
                case["final_parameters"][6] = [.25]
    args[5]["schema"] = "spiraltorch.byte_corpus.checkpoint.v4"
    for case in args[5]["cases"][5:]:
        model = json.loads(case["model_json"])
        model["model"]["geometry"]["raw_gains"][0] = [.25]
        case["model_json"] = json.dumps(model)
    return args


class ResumeVerifierTests(unittest.TestCase):
    def test_strict_reports_keep_original_binary64_even_after_transport(self):
        decode = RESUME.STUDY.decode_json
        left = decode('{"ce":1.0000000596046448}')
        right = decode('{"ce":1.000000059604645}')
        self.assertEqual(RESUME.f32(left["ce"]), RESUME.f32(right["ce"]))
        self.assertFalse(RESUME.exact(left, right))
        self.assertTrue(RESUME.exact(left, decode('{"ce":1.0000000596046448}')))
        self.assertFalse(RESUME.exact(left, decode('{"ce":1.000000059604644775390625}')))

    def test_completed_forward_fixture_pins_exact_embedded_report(self):
        for cursor in (0, 1):
            data = parameter_observation(observation_fixture(cursor), completed=True)
            raw = data["outcome_json"]
            start = raw.index('"report":') + len('"report":')
            report, end = json.JSONDecoder().raw_decode(raw, start)
            history = report["cases"][0]["training"][cursor]
            self.assertEqual(history, dict(revision=cursor + 1, ce=1.25 * (cursor + 1)))
            for case in report["cases"]:
                self.assertEqual([(v["revision"], v["batch_losses"]) for v in case["validation"]],
                                 [(0, [2.0]), (2, [2.0])])
            files = json.loads(data["observation_json"])["files"]
            self.assertEqual(files["report.json"], hashlib.sha256(raw[start:end].encode()).hexdigest())
            self.assertEqual(files["run-outcome.json"], hashlib.sha256(raw.encode()).hexdigest())
            self.assertEqual(json.loads(data["capture_json"])["graphs"][-1]["diagnostic"]["activation_bits"][-1],
                             [0] * 512)

    def test_swapped_qkv_fixture_changes_only_axes_and_pins(self):
        saved = fixture()[5]
        original = parameter_observation(saved)
        changed = parameter_observation(saved, swap_qkv_axes=True)
        self.assertEqual(original["outcome_json"], changed["outcome_json"])
        self.assertNotEqual(original["expected_sha256"], changed["expected_sha256"])
        receipt = json.loads(changed["observation_json"])
        self.assertEqual(hashlib.sha256(changed["observation_json"].encode()).hexdigest(),
                         changed["expected_sha256"])
        self.assertEqual(hashlib.sha256(changed["capture_json"].encode()).hexdigest(),
                         receipt["files"]["capture.json"])
        capture = json.loads(original["capture_json"])
        graph = capture["graphs"][1]
        self.assertEqual(graph["name"], "block.0.attention.qkv")
        self.assertEqual(graph["diagnostic"]["activation_shapes"][1], [1, 2, 6])
        graph["diagnostic"]["activation_shapes"][1] = [2, 1, 6]
        self.assertEqual(capture, json.loads(changed["capture_json"]))

    def test_matching_negative_training_ce_cannot_pass_resume(self):
        for revision in (1, 2):
            args = fixture()
            for record in args[2:]:
                for point in record["cases"][1]["training"]:
                    if point["revision"] == revision:
                        point["ce"] = -(2.0**-149)
            with self.subTest(revision=revision), self.assertRaisesRegex(ValueError, "negative loss"):
                RESUME.verify(*args)

    def test_positive_mean_cannot_hide_negative_batch_loss(self):
        args = fixture()
        args[0]["validation_batches"] = [0, 1]
        for report in args[2:5]:
            for case in report["cases"]:
                for point in case["validation"]:
                    point.update(batch_losses=[-1.0, 5.0], target_bytes=4)
        for case in args[5]["cases"]:
            case["validation"][0]["batch_losses"] = [-1.0, 5.0]
        with self.assertRaisesRegex(ValueError, "negative loss"):
            RESUME.verify(*args)

    def test_signed_zero_and_smallest_positive_f32_are_valid_losses(self):
        args = fixture()
        for record in args[2:]:
            case = record["cases"][1]
            case["training"][0]["ce"] = -0.0
            case["validation"][0]["batch_losses"] = [2.0**-149]
        for report in args[2:5]:
            report["cases"][1]["validation"][0].update(
                mean_ce=2.0**-149, bits_per_byte=2.0**-149 / math.log(2))
        self.assertTrue(RESUME.verify(*args)["passed"])

    def test_evaluation_summary_checks_f64_zero_signs(self):
        for loss in (0.0, -0.0):
            point = dict(revision=0, batch_losses=[loss], target_bytes=2,
                         mean_ce=loss, bits_per_byte=loss)
            RESUME.check_evaluation(point, 0, 1, 2)
            for field in ("mean_ce", "bits_per_byte"):
                with self.subTest(field=field, loss=loss), self.assertRaisesRegex(ValueError, field):
                    RESUME.check_evaluation({**point, field: -loss}, 0, 1, 2)

    def test_identical_wrong_summaries_do_not_pass_exact_resume(self):
        for revision in (0, 2):
            for field in ("mean_ce", "bits_per_byte"):
                args = fixture()
                for report in args[2:5]:
                    for point in report["cases"][1]["validation"]:
                        if point["revision"] == revision:
                            point[field] = math.nextafter(point[field], math.inf)
                with self.subTest(revision=revision, field=field), self.assertRaisesRegex(
                    ValueError, rf"{field} differs at case 1, revision {revision}$"
                ):
                    RESUME.verify(*args)

    def test_summary_uses_ordered_f64_addition_of_f32_losses(self):
        for losses, mean in (
            ([0.1, 1.0, 3.75], (0.10000000149011612 + 1.0 + 3.75) / 3),
            ([1.0, 2.0**-53, 2.0**-53], 1.0 / 3),
        ):
            args = fixture()
            args[0]["validation_batches"] = [0, 1, 2]
            for report in args[2:5]:
                for case in report["cases"]:
                    for point in case["validation"]:
                        point.update(batch_losses=losses, mean_ce=mean,
                                     bits_per_byte=mean / math.log(2), target_bytes=6)
            for saved in args[5]["cases"]:
                saved["validation"][0]["batch_losses"] = losses
            with self.subTest(losses=losses):
                result = RESUME.verify(*args)
                self.assertEqual(result["cases"][1]["final_mean_ce"], mean)

    def test_matching_reports_cannot_supply_invalid_batch_readbacks(self):
        for losses in ([], [False], [1e100], [10**400], {"0": 2.0}):
            args = fixture()
            if not losses:
                args[0]["validation_batches"] = []
            for report in args[2:5]:
                for case in report["cases"]:
                    for point in case["validation"]:
                        point.update(batch_losses=losses, target_bytes=2 * len(losses))
            with self.subTest(losses=losses), self.assertRaisesRegex(
                ValueError, "evaluation coverage|non-numeric scalar|scalar overflows float32"
            ):
                RESUME.verify(*args)

    def test_calibrated_resume_binds_fitted_initial_gain_and_metadata(self):
        self.assertTrue(RESUME.verify(*calibrated_fixture())["passed"])
        for mutation in ("init", "metadata", "initial_gain", "checkpoint_gain", "schema"):
            args = calibrated_fixture()
            if mutation == "schema":
                args[5]["schema"] = "spiraltorch.byte_corpus.checkpoint.v3"
            elif mutation == "checkpoint_gain":
                model = json.loads(args[5]["cases"][6]["model_json"])
                model["model"]["geometry"]["raw_gains"][0] = [.1]
                args[5]["cases"][6]["model_json"] = json.dumps(model)
            else:
                for report in args[2:5]:
                    if mutation == "init":
                        report["cases"][6]["bias_initialization"] = RESUME.STUDY.ORIGINAL
                    elif mutation == "metadata":
                        report["bias_calibration"]["train_batch_indices"] = [1, 0]
                    else:
                        report["cases"][6]["final_parameters"][6] = [.1]
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                RESUME.verify(*args)

    def test_metric_resume_selects_model_schema_per_arm(self):
        result = RESUME.verify(*metric_fixture())
        self.assertEqual(result["schema"], "spiraltorch.byte_corpus.resume_verification.v3")
        self.assertEqual([c["pair_metric"] for c in result["cases"]],
                         [None, RESUME.STUDY.POINCARE, RESUME.STUDY.POINCARE, RESUME.STUDY.FLAT, RESUME.STUDY.FLAT])

    def test_metric_resume_rejects_changed_or_missing_identity(self):
        for variant in ("schema", "flat_to_poincare", "poincare_to_flat", "report", "missing", "frozen_drift"):
            args = metric_fixture()
            if variant == "schema":
                args[5]["schema"] = "spiraltorch.byte_corpus.checkpoint.v2"
            elif variant in ("flat_to_poincare", "poincare_to_flat"):
                slot = 3 if variant == "flat_to_poincare" else 1
                model = json.loads(args[5]["cases"][slot]["model_json"])
                if slot == 3:
                    model["schema"] = "spiraltorch.nn.byte_decoder_checkpoint.v1"
                    model["model"]["geometry"].pop("pair_metric")
                else:
                    model["schema"] = "spiraltorch.nn.byte_decoder_checkpoint.v2"
                    model["model"]["geometry"]["pair_metric"] = RESUME.STUDY.FLAT
                args[5]["cases"][slot]["model_json"] = json.dumps(model)
            else:
                for report in args[2:5]:
                    if variant == "report":
                        report["cases"][3]["pair_metric"] = RESUME.STUDY.POINCARE
                    elif variant == "missing":
                        report["cases"][0].pop("pair_metric")
                    else:
                        report["cases"][4]["final_parameters"][2][0] += 1e-7
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                RESUME.verify(*args)

    def test_invalid_request_policy_cannot_pass_even_with_matching_artifacts(self):
        for variant in ("missing_arm", "duplicate_mode", "ordinary_frozen", "geometry_init", "core_init", "v1_policy"):
            args = frozen_fixture()
            cases = args[0]["cases"]
            if variant == "missing_arm":
                for value in [args[0], *args[2:]]:
                    value["cases"].pop()
            elif variant == "duplicate_mode":
                cases[2]["geometry_update"] = "train"
            elif variant == "ordinary_frozen":
                cases[0]["geometry_update"] = "frozen"
            elif variant in ("geometry_init", "core_init"):
                cases[2]["parameters"][2 if variant == "geometry_init" else 0]["values"][0] += .01
            else:
                args[0]["schema"] = "spiraltorch.byte_corpus.request.v1"
                for value in args[2:]:
                    value["schema"] = value["schema"].removesuffix("v2") + "v1"
            for report in args[2:5]:
                for spec, case in zip(cases, report["cases"]):
                    case["geometry_update"] = spec["geometry_update"]
                    case["trainable_parameter_scalars"] = RESUME.STUDY.trainable_scalars(spec)
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                RESUME.verify(*args)

    def test_negative_zero_literal_survives_request_and_nested_checkpoint(self):
        args = frozen_fixture()
        for case in args[0]["cases"][1:]:
            case["parameters"][2]["values"][0] = -0.0
        for report in args[2:5]:
            for case in report["cases"][1:]:
                case["final_parameters"][2][0] = -0.0
        for case in args[5]["cases"][1:]:
            model = json.loads(case["model_json"])
            model["model"]["geometry"]["projection"]["parameters"][0]["values"][0] = -0.0
            case["model_json"] = json.dumps(model).replace("-0.0", "-0")
        args[0] = RESUME.STUDY.decode_json(json.dumps(args[0]).replace("-0.0", "-0"))
        self.assertTrue(RESUME.verify(*args)["passed"])

    def test_duplicate_nested_checkpoint_keys_are_rejected(self):
        args = frozen_fixture()
        case = args[5]["cases"][0]
        case["model_json"] = case["model_json"].replace('"schema":', '"schema":"ignored", "schema":', 1)
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            RESUME.verify(*args)

    def test_frozen_resume_has_explicit_v2_policy(self):
        self.assertEqual(RESUME.verify(*frozen_fixture())["schema"], "spiraltorch.byte_corpus.resume_verification.v2")

    def test_frozen_resume_rejects_policy_schema_and_even_matched_weight_drift(self):
        for variant in ("policy", "schema", "weight"):
            args = frozen_fixture()
            if variant == "schema":
                args[5]["schema"] = "spiraltorch.byte_corpus.checkpoint.v1"
            elif variant == "policy":
                for report in args[2:5]:
                    report["cases"][2]["geometry_update"] = "train"
            else:
                for report in args[2:5]:
                    report["cases"][2]["final_parameters"][2][0] += .01
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                RESUME.verify(*args)

    def test_exact_resume_and_prefix(self):
        self.assertTrue(RESUME.verify(*fixture())["passed"])

    def test_saved_nonzero_weight_cannot_disappear_into_paused_zero(self):
        for slot in (0, 1, 5, -4):
            for tiny in (1e-50, -1e-50, 2.0**-150, -(2.0**-150)):
                args = fixture()
                saved = args[5]["cases"][1]
                record = json.loads(saved["model_json"])
                model = record["model"]
                values = {0: model["token"]["values"], 1: model["position"]["values"],
                          5: model["geometry"]["raw_phase"], -4: model["head"]["parameters"][0]["values"]}
                values[slot][0] = tiny
                saved["model_json"] = json.dumps(record)
                args[3]["cases"][1]["final_parameters"][slot][0] = math.copysign(0., tiny)
                with self.subTest(slot=slot, tiny=tiny), self.assertRaisesRegex(ValueError, "underflows float32"):
                    RESUME.verify(*args)

    def test_parameter_words_keep_both_zero_signs_and_subnormals(self):
        for value, word in [(0., 0), (-0., 0x80000000), (2.0**-149, 1), (-(2.0**-149), 0x80000001)]:
            self.assertEqual(RESUME.f32(value), struct.pack("!I", word))

    def test_nonzero_cursor_distinguishes_new_and_unmarked_rounding(self):
        for raw in ("18446745173221179393", "18446745173221179393.0", "1.0000000596046448",
                    str(2**128 - 2**103 - 1), str(2**128 - 2**103 - 1) + ".0"):
            args = fixture()
            args[0] = copy.deepcopy(args[0])
            value = RESUME.STUDY.decode_json('{"values":[' + raw + ']}')["values"][0]
            for case in args[0]["cases"]:
                case["parameters"][0]["values"][0] = value
            with self.assertRaisesRegex(ValueError, "checkpoint schema"):
                RESUME.verify(*args)
            args[5]["schema"] += ".direct_f32.v1"
            self.assertTrue(RESUME.verify(*args)["passed"])
            for bad in (None, {"direct_f32.v1": None}):
                args[5]["initial_parameter_rounding"] = bad
                with self.assertRaisesRegex(ValueError, "checkpoint schema"):
                    RESUME.verify(*args)

    def test_nonzero_cursor_still_checks_trainable_input_range(self):
        args = fixture()
        args[0] = copy.deepcopy(args[0])  # Do not also change the baseline report.
        args[0]["cases"][0]["parameters"][0]["values"][0] = 1e-50
        with self.assertRaisesRegex(ValueError, "underflows float32"):
            RESUME.verify(*args)

    def test_zero_update_requires_request_bits_even_if_report_and_checkpoint_agree(self):
        for slot, initial, paused in ((0, 0.1, 0.25), (5, 0.0, -0.0)):
            with self.subTest(slot=slot):
                args = fixture()
                args[0] = copy.deepcopy(args[0])
                args[0]["cases"][1]["parameters"][slot]["values"][0] = initial
                args[5]["completed_updates"] = 0
                for prefix, saved in zip(args[3]["cases"], args[5]["cases"]):
                    prefix["training"] = []
                    saved["training"] = []
                    model = json.loads(saved["model_json"])
                    model["attempted_revision"] = "0"
                    saved["model_json"] = json.dumps(model)
                saved = args[5]["cases"][1]
                model = json.loads(saved["model_json"])
                value = (model["model"]["token"]["values"] if slot == 0
                         else model["model"]["geometry"]["raw_phase"])
                def set_paused(x):
                    value[0] = x
                    saved["model_json"] = json.dumps(model)
                    args[3]["cases"][1]["final_parameters"][slot][0] = x

                set_paused(initial)
                self.assertTrue(RESUME.verify(*args)["passed"])
                set_paused(paused)
                with self.assertRaisesRegex(ValueError, "initial parameter bits"):
                    RESUME.verify(*args)

    def test_updated_trainable_tensor_need_not_match_initialization(self):
        args = fixture()
        saved = args[5]["cases"][0]
        model = json.loads(saved["model_json"])
        model["model"]["token"]["values"][0] = 0.25
        saved["model_json"] = json.dumps(model)
        args[3]["cases"][0]["final_parameters"][0][0] = 0.25
        self.assertTrue(RESUME.verify(*args)["passed"])

    def test_changed_resumed_parameter_or_loss_is_rejected(self):
        for key in ("final_parameters", "training"):
            args = fixture()
            if key == "training":
                args[4]["cases"][0][key][1]["ce"] += 1e-8
            else:
                args[4]["cases"][0][key][0][0] += 1e-8
            with self.assertRaises(ValueError):
                RESUME.verify(*args)

    def test_resume_difference_prefers_history_to_terminal_weights(self):
        args = fixture()
        row = args[4]["cases"][1]
        row["final_parameters"][0][0] = 0.0
        row["training"][1]["ce"] += 0.125
        # JSON object field order must not choose between these mismatches.
        args[4]["cases"][1] = dict(reversed(row.items()))
        with self.assertRaises(ValueError) as error:
            RESUME.verify(*args)
        self.assertEqual(str(error.exception), "resumed report differs from uninterrupted report: "
                         "report.cases[1].training[1].ce (revision 2)")

    def test_noop_resume_difference_reports_terminal_index(self):
        args = fixture()
        args[5]["completed_updates"] = 2
        args[3] = copy.deepcopy(args[2])
        args[3]["cases"][0]["final_parameters"][2][1] = -0.0
        with self.assertRaises(ValueError) as error:
            RESUME.verify(*args)
        self.assertEqual(str(error.exception), "completed checkpoint report differs from no-op resume: "
                         "report.cases[0].final_parameters[2][1]")

    def test_report_difference_is_bounded_and_preserves_strict_equality(self):
        for a, b, where in (
            ({"cases": []}, {"cases": [0]}, "report.cases (length)"),
            ({"cases": [{}]}, {"cases": [{"untrusted": "contents"}]}, "report.cases[0] (fields)"),
            ({"cases": [False]}, {"cases": [0]}, "report.cases[0] (type)"),
            ({"first": [0.0]}, {"first": [-0.0]}, "report.first[0]"),
            ({"ce": float("nan")}, {"ce": float("nan")}, "report.ce"),
            ({"private-key": "first secret"}, {"private-key": "second secret"}, "report.<field>"),
            ({"ce": 1, "revision": "secret"}, {"ce": 2, "revision": "secret"}, "report.ce"),
            ({"ce": 1, "revision": 3}, {"ce": 2, "revision": 4}, "report.revision"),
        ):
            with self.subTest(where=where), self.assertRaises(ValueError) as error:
                RESUME.require_matching_reports(a, b, "mismatch")
            self.assertEqual(str(error.exception), "mismatch: " + where)
        a, b = 0, 1
        for _ in range(20):
            a, b = [a], [b]
        with self.assertRaises(ValueError) as error:
            RESUME.require_matching_reports(a, b, "mismatch")
        self.assertEqual(str(error.exception), "mismatch: report" + "[0]" * 10 + " (nested)")
        self.assertIsNone(RESUME.require_matching_reports(a, a, "mismatch"))

    def test_deep_cases_do_not_mask_or_overflow_the_bounded_diagnostic(self):
        a, b = 0.0, -0.0
        for _ in range(600):
            a, b = [a], [b]
        self.assertTrue(RESUME.exact(a, a))
        self.assertFalse(RESUME.exact(a, b))
        left = {"adapter": "a", "cases": a}
        right = {"adapter": "b", "cases": a}
        with self.assertRaises(ValueError) as error:
            RESUME.require_matching_reports(left, right, "mismatch")
        self.assertEqual(str(error.exception), "mismatch: report.adapter")
        right["cases"] = b
        with self.assertRaises(ValueError) as error:
            RESUME.require_matching_reports(left, right, "mismatch")
        self.assertEqual(str(error.exception), "mismatch: report.cases" + "[0]" * 9 + " (nested)")

    def test_wrong_pause_evaluation_or_saved_history_is_rejected(self):
        for variant in range(4):
            args = fixture()
            if variant == 0:
                args[3]["cases"][0]["validation"].append({"revision": 1})
            elif variant == 1:
                args[5]["cases"][0]["training"][0]["ce"] = 3.0
            elif variant == 2:
                args[5]["cases"][0]["validation"][0]["batch_losses"] = []
            else:
                args[5]["cases"].reverse()
            with self.assertRaises(ValueError):
                RESUME.verify(*args)

    def test_incomplete_or_nonfinite_baseline_is_rejected(self):
        for variant in range(3):
            args = fixture()
            if variant == 0:
                args[2]["cases"].pop()
            elif variant == 1:
                args[2]["cases"][0]["validation"][0]["mean_ce"] = float("inf")
            else:
                args[2]["cases"][0]["final_parameters"][0][0] = float("inf")
            args[4] = copy.deepcopy(args[2])
            with self.assertRaises(ValueError):
                RESUME.verify(*args)

    def test_checkpoint_model_envelope_shape_and_weights_are_checked(self):
        for variant in range(4):
            args = fixture()
            model = json.loads(args[5]["cases"][0]["model_json"])
            if variant == 0:
                del model["model"]
            elif variant == 1:
                model["update_rule"] = "adam"
            elif variant == 2:
                model["model"]["token"]["values"][0] += 0.01
            else:
                model["model"]["token"]["shape"] = [512, 1]
            args[5]["cases"][0]["model_json"] = json.dumps(model)
            with self.assertRaises(ValueError):
                RESUME.verify(*args)

    def test_boolean_integer_and_signed_zero_mutations_are_not_exact(self):
        for baseline, changed in ((1.0, True), (1.0, 1), (0.0, -0.0)):
            args = fixture()
            args[2]["cases"][0]["final_parameters"][0][0] = baseline
            args[4] = copy.deepcopy(args[2])
            args[4]["cases"][0]["final_parameters"][0][0] = changed
            with self.assertRaises(ValueError):
                RESUME.verify(*args)
        args = fixture()
        args[2]["cases"][0]["training"][0]["ce"] = 0.0
        args[4] = copy.deepcopy(args[2])
        args[3]["cases"][0]["training"][0]["ce"] = -0.0
        with self.assertRaises(ValueError):
            RESUME.verify(*args)


if __name__ == "__main__":
    unittest.main()

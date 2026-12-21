"""Prepare a frozen byte-corpus pilot, run independent Torch, and compare results.

No SpiralTorch import is used by the reference. Rust/native and browser clients
consume the request only, never the expected outputs or reference gradients.
"""
import argparse
from decimal import Decimal
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import statistics
import struct
import subprocess
import sys

REQUEST = "spiraltorch.byte_corpus.request.v1"
RESULT = "spiraltorch.byte_corpus.result.v1"
REQUEST_V2 = "spiraltorch.byte_corpus.request.v2"
REQUEST_V3 = "spiraltorch.byte_corpus.request.v3"
REQUEST_V4 = "spiraltorch.byte_corpus.request.v4"
REQUEST_V5 = "spiraltorch.byte_corpus.request.v5"
REQUEST_V6 = "spiraltorch.byte_corpus.request.v6"
REQUEST_V7 = "spiraltorch.byte_corpus.request.v7"
REQUEST_V8 = "spiraltorch.byte_corpus.request.v8"
REQUEST_V9 = "spiraltorch.byte_corpus.request.v9"
REQUEST_V10 = "spiraltorch.byte_corpus.request.v10"
POINCARE, FLAT = "poincare_squared.v1", "euclidean_chord_squared.v1"
FISHER = "categorical_fisher_rao_squared.v1"
ORIGINAL, MATCHED = "original", "matched_poincare_rms"
ATOL, RTOL, DELTA_RTOL = 3e-6, 5e-5, .002


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode()


def write_new(path, value):
    with Path(path).open("xb") as output:
        output.write(encoded(value))


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _halfway_f32(number):
    """Only an exact f32 midpoint can double-round via a binary64 value."""
    fraction, exponent = math.frexp(abs(number))
    if exponent < -125:
        return math.ldexp(abs(number), 150) % 2 == 1
    return exponent <= 128 and (fraction * (1 << 25)) % 2 == 1


def _choose_side(number, exact):
    if exact == number:
        return number
    return math.nextafter(number, math.inf if exact > number else -math.inf)


class _TransportFloat(float):
    """Direct f32 rounding input with its original report f64 kept separately."""

    def __new__(cls, narrowed, original=None):
        result = super().__new__(cls, narrowed)
        result.report_value = narrowed if original is None else original
        return result


def _numeric(value):
    return type(value) is int or isinstance(value, float)


def scalar_bits(value):
    if not _numeric(value):
        raise ValueError("non-numeric scalar")
    try:
        if not math.isfinite(value):
            raise ValueError("non-finite scalar")
        if type(value) is int and _halfway_f32(value):
            value = _choose_side(float(value), value)
        return struct.pack("!f", value)
    except (OverflowError, struct.error) as error:
        raise ValueError("scalar overflows float32") from error


def parameter_bits(value):
    """Checked float32 transport, not an arithmetic rounding operation."""
    bits = scalar_bits(value)
    if value != 0 and bits in (b"\0\0\0\0", b"\x80\0\0\0"):
        raise ValueError("model parameter underflows float32")
    return bits


def parameter_word(value):
    return struct.unpack("!f", parameter_bits(value))[0]


def _requires_direct_word(value, direct):
    """Does f64 transport change a finite direct f32 word?"""
    if type(value) is not int and not hasattr(value, "report_value"):
        return False
    try:
        old = struct.pack("!f", float(getattr(value, "report_value", value)))
    except (OverflowError, struct.error):
        # The exact word may be finite even if the f64 path overflows.
        return True
    return direct != old


def moment_bits(value, field):
    """Unversioned slots must decode identically via either conversion."""
    try:
        direct = scalar_bits(value)
    except ValueError as exc:
        raise ValueError("optimizer moment overflows float32") from exc
    if _requires_direct_word(value, direct):
        raise ValueError("ambiguous optimizer moment: " + field)
    return direct


def checkpoint_schema(request):
    schema = request["schema"].replace(".request.", ".checkpoint.")
    for case in request["cases"]:
        if type(case) is not dict:
            raise ValueError("invalid study case")
        for parameter in case.get("parameters", ()):
            if type(parameter) is list and len(parameter) == 3:
                values = parameter[2]
            elif type(parameter) is dict:
                values = parameter["values"]
            else:
                raise ValueError("invalid study parameter")
            if type(values) is not list:
                raise ValueError("invalid study parameter values")
            for value in values:
                if type(value) is not int and not hasattr(value, "report_value"):
                    continue
                if _requires_direct_word(value, parameter_bits(value)):
                    return schema + ".direct_f32.v1"
    return schema


def decode_json(raw):
    """Preserve Rust's signed zero and reject ambiguous JSON before comparison."""
    # Keep the original f64 for aggregate scores and metadata. Two different
    # literals can map to the same midpoint, so match by identity, not value.
    midpoints = {}

    def transport(value):
        if isinstance(value, list):
            return [transport(item) for item in value]
        if id(value) in midpoints:
            return _TransportFloat(midpoints[id(value)][1], value)
        return value

    def object_value(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            if key in {"max_norm", "weight_decay", "geometry_weight_decay", "epsilon", "beta1", "beta2"}:
                if id(value) in midpoints and scalar_bits(transport(value)) != scalar_bits(value):
                    raise ValueError("ambiguous training recipe scalar: " + key)
                if type(value) is int and scalar_bits(value) != scalar_bits(float(value)):
                    raise ValueError("ambiguous training recipe scalar: " + key)
            if midpoints and key in {"ce", "batch_losses", "values", "final_parameters", "first", "second",
                                     "raw_decay", "raw_phase", "raw_gains", "raw_logits"}:
                value = transport(value)
            elif midpoints and key == "parameters" and type(value) is list:
                # Legacy positional study records carry no "values" key.
                for parameter in value:
                    if type(parameter) is list and len(parameter) == 3:
                        parameter[2] = transport(parameter[2])
            result[key] = value
        if result.keys() == {"shape", "first", "second", "steps"}:
            for key in ("first", "second"):
                if type(result[key]) is list:
                    for moment in result[key]:
                        if type(moment) is int or hasattr(moment, "report_value"):
                            moment_bits(moment, key)
        return result

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite JSON number")
        if number == 0 and any(c in "123456789" for c in value.lower().partition("e")[0]):
            raise ValueError("nonzero JSON number underflows float64")
        if _halfway_f32(number):
            corrected = _choose_side(number, Decimal(value))
            if corrected != number:
                midpoints[id(number)] = (number, corrected)
        return number

    return json.loads(raw, object_pairs_hook=object_value, parse_float=finite_float,
                      parse_int=lambda value: -0.0 if value == "-0" else int(value),
                      parse_constant=finite_float)


def _write_bound_request(path, request):
    request_version(request)
    # A shortest f64 spelling can move an exact midpoint to the other side
    # when Rust reads f32 directly. Leave other controls unchanged.
    for section in ("optimizer", "gradient_clip"):
        controls = request.get(section, {})
        for key, value in controls.items():
            if key != "kind" and _halfway_f32(value):
                controls[key] = f32(value)
    # Keep the initial model identical too. Non-ties already carry the side
    # selected by decode_json; integer literals round-trip as integers.
    for case in request["cases"]:
        for parameter in case["parameters"]:
            values = parameter["values"]
            for index, value in enumerate(values):
                if isinstance(value, float) and _halfway_f32(value):
                    # A v8 shared source can spell the same integer without
                    # a decimal point. Preserve both equality and its f32 word.
                    values[index] = (int(value) if value.is_integer()
                                     else struct.unpack("!f", parameter_bits(value))[0])
    write_new(path, request)


def frozen(case):
    return case.get("geometry_update") == "frozen"


def matched(case):
    return case.get("bias_initialization") == MATCHED


def trainable_scalars(case):
    return sum(len(p["values"]) for p in case["parameters"]
               if not parameter_frozen(case,p["name"]))


def parameter_frozen(case, name):
    query = case.get("mixture", {}).get("query_projection")
    return ((frozen(case) and name.startswith("geometry."))
            or (case.get("mixture",{}).get("router_update") == "frozen" and name.startswith("geometry.mixture_logits."))
            or (query is not None and name.startswith("geometry.query_projection.")
                and (name.endswith(".bias") or query["weight_update"] == "frozen")))


def request_version(request):
    load_reference("byte_corpus_gradient_clip").recipe(request)
    optimizer = load_reference("byte_corpus_optimizer")
    optimizer.recipe(request)
    if request["schema"] in (REQUEST_V9, REQUEST_V10):
        request_version(optimizer.design(request))
        return 10 if request["schema"] == REQUEST_V10 else 9
    if request["schema"] == REQUEST_V8:
        load_reference("byte_corpus_query").validate_request(request)
        return 8
    if "query_controls" in request:
        raise ValueError("contextual metadata belongs to v8 only")
    if request["schema"] == REQUEST_V7:
        load_reference("byte_corpus_mixture").validate_request(request)
        return 7
    if "mixture_controls" in request or any("mixture" in c for c in request["cases"]):
        raise ValueError("mixture metadata belongs to v7 only")
    if request["schema"] == REQUEST_V6:
        load_reference("byte_corpus_headwise").validate_request(request)
        return 6
    if "headwise_controls" in request or any("head_pair_metrics" in c for c in request["cases"]):
        raise ValueError("headwise metadata belongs to v6 only")
    fisher = request["schema"] == REQUEST_V5
    calibrated = request["schema"] in (REQUEST_V4, REQUEST_V5)
    if calibrated:
        spec = request.get("bias_calibration")
        if (not isinstance(spec, dict) or set(spec) != {"source_request_sha256", "train_batch_indices", "relative_tolerance"}
                or type(spec["source_request_sha256"]) is not str or len(spec["source_request_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in spec["source_request_sha256"])
                or type(spec["relative_tolerance"]) not in (float, int) or spec["relative_tolerance"] != 1e-5):
            raise ValueError("invalid frozen bias calibration metadata")
        indices = spec["train_batch_indices"]
        if (type(indices) is not list or not 1 <= len(indices) <= 16
                or any(type(i) is not int or not 0 <= i < len(request["train_batches"]) for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError("invalid training-only calibration selection")
        if any(c.get("bias_initialization") not in (ORIGINAL, MATCHED) for c in request["cases"]):
            raise ValueError("v4/v5 require explicit initialization treatments")
    elif "bias_calibration" in request or any("bias_initialization" in c for c in request["cases"]):
        raise ValueError("calibration metadata belongs to v4/v5 only")
    if request["schema"] not in (REQUEST_V3, REQUEST_V4, REQUEST_V5) and any("pair_metric" in c for c in request["cases"]):
        raise ValueError("v1/v2 have no explicit pair metric")
    if request["schema"] == REQUEST:
        if any("geometry_update" in c for c in request["cases"]):
            raise ValueError("v1 has no explicit geometry update policy")
        return 1
    if request["schema"] not in (REQUEST_V2, REQUEST_V3, REQUEST_V4, REQUEST_V5):
        raise ValueError("wrong request schema")
    version = 5 if fisher else 4 if calibrated else 3 if request["schema"] == REQUEST_V3 else 2
    modes = {(False, "train", None), (True, "train", POINCARE), (True, "frozen", POINCARE),
             (True, "train", FLAT), (True, "frozen", FLAT)} if version >= 3 else {
                 (False, "train", None), (True, "train", None), (True, "frozen", None)}
    modes = {(*mode, ORIGINAL if calibrated else None) for mode in modes}
    if calibrated:
        modes.update({(True, "train", FLAT, MATCHED), (True, "frozen", FLAT, MATCHED)})
    if fisher:
        modes.update({(True, "train", FISHER, MATCHED), (True, "frozen", FISHER, MATCHED)})
    def key(parameters):
        for p in parameters:
            if (not p["shape"] or any(type(d) is not int or d <= 0 for d in p["shape"])
                    or math.prod(p["shape"]) != len(p["values"])
                    or any(not _numeric(v) or not math.isfinite(v) for v in p["values"])):
                raise ValueError("invalid parameter shape or value")
        return [(p["name"], p["shape"], list(map(parameter_bits, p["values"]))) for p in parameters]
    if not 2 <= len(request["cases"]) <= (27 if fisher else 21 if calibrated else 16) or any(type(c["seed"]) is not int or not 0 <= c["seed"] <= (1 << 53) - 1 for c in request["cases"]):
        raise ValueError("invalid control study case count or seed")
    for seed in {c["seed"] for c in request["cases"]}:
        group = [c for c in request["cases"] if c["seed"] == seed]
        if (len(group) != len(modes) or any(type(c["geometry"]) is not bool for c in group)
                or {(c["geometry"], c.get("geometry_update"), c.get("pair_metric"), c.get("bias_initialization")) for c in group} != modes
                or (version >= 3 and any(not c["geometry"] and "pair_metric" in c for c in group))):
            raise ValueError("missing, duplicate or invalid metric/update arm per seed")
        core = [key([p for p in c["parameters"] if not p["name"].startswith("geometry.")]) for c in group]
        if any(c != core[0] for c in core[1:]):
            raise ValueError("control backbones differ")
        geometric = [key([p for p in c["parameters"] if not calibrated or not p["name"].startswith("geometry.raw_gain.")])
                     for c in group if c["geometry"]]
        if any(g != geometric[0] for g in geometric[1:]):
            raise ValueError("metric/update arms have different initial geometry bits")
        for treatment, metric in ((False, None), (True, FLAT), (True, FISHER)):
            initialized = [key(c["parameters"]) for c in group if c["geometry"] and matched(c) == treatment
                           and (not treatment or c.get("pair_metric") == metric)]
            if any(g != initialized[0] for g in initialized[1:]):
                raise ValueError("one initialization treatment must share all geometry bits")
    if not request["cases"]:
        raise ValueError("empty control study")
    return version


def validate_numbers(seeds, rate):
    if (not seeds or len(seeds) > 8 or len(set(seeds)) != len(seeds)
            or any(not 0 <= seed <= (1 << 53) - 1 for seed in seeds)):
        raise ValueError("seeds must be unique, nonnegative browser-safe integers (at most eight)")
    try:
        rate = f32(rate)
    except (OverflowError, struct.error) as error:
        raise ValueError("rate must be representable as positive finite float32") from error
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("rate must remain positive finite float32 after conversion")
    return rate


def parameters(config, seed):
    rng = random.Random(seed)
    w, h, t = config["width"], config["hidden"], config["steps"]
    result = []

    def add(name, shape, scale=0., offset=0.):
        result.append({"name": name, "shape": shape,
                       "values": [f32(offset + rng.uniform(-scale, scale)) for _ in range(math.prod(shape))]})

    def norm(name):
        add(name + ".gain", [w], offset=1.)
        add(name + ".bias", [w])

    def linear(name, a, b):
        add(name + ".weight", [a, b], math.sqrt(6. / (a + b)))
        add(name + ".bias", [b])

    add("token_embedding", [256, w], .4)
    add("position_embedding", [t, w], .08)
    for i, topos in enumerate(config["blocks"]):
        name = f"block.{i}"
        norm(name + ".pre")
        linear(name + ".qkv", w, 3 * w)
        linear(name + ".output", w, w)
        norm(name + ".feed")
        linear(name + ".up", w, h)
        if topos:
            add(name + ".topos_gate", [h], offset=.8)
        linear(name + ".down", h, w)
    norm("head")
    linear("head.output", w, 256)
    core = result
    result = []
    rng = random.Random(seed ^ 0x5A17)
    g = config["geometry_cols"]
    add("geometry.projection.weight", [w, g], .5)
    add("geometry.projection.bias", [g], .05)
    add("geometry.raw_decay", [g // 2], .4, -.5)
    add("geometry.raw_phase", [g // 2], .3)
    for i in range(len(config["blocks"])):
        add(f"geometry.raw_gain.{i}", [config["heads"]], .3, -.3)
    return core, core[:2] + result + core[2:]


def windows(documents, steps):
    # Adjacent windows share one context byte; their target spans do not overlap.
    return [(i, start) for i, doc in enumerate(documents)
            for start in range(0, len(doc) - steps, steps)]


def prepare(args):
    rate = validate_numbers(args.seed, args.rate)
    controls = getattr(args, "frozen_geometry_control", False)
    metrics = getattr(args, "metric_geometry_control", False)
    if metrics and controls:
        raise ValueError("select either the v2 frozen control or the v3 metric control")
    version = 3 if metrics else 2 if controls else 1
    if metrics and len(args.seed) > 3:
        raise ValueError("five-arm controls allow at most three seeds within the 16-case budget")
    if controls and len(args.seed) > 5:
        raise ValueError("three-arm controls allow at most five seeds within the 16-case budget")
    revision = subprocess.check_output(["git", "rev-parse", "--verify", args.revision + "^{commit}"], text=True).strip()
    config = dict(batch=args.batch, steps=args.steps, width=args.width, hidden=args.hidden,
                  heads=args.heads, blocks=[False] * args.blocks, geometry_cols=4, curvature=-.75)
    if not (1 <= args.batch <= 8 and 2 <= args.steps <= 128 and 2 <= args.width <= 128
            and 2 <= args.hidden <= 256 and 1 <= args.blocks <= 4 and args.heads > 0
            and args.width % args.heads == 0 and 1 <= args.updates <= 1024
            and 1 <= args.checkpoint_every <= 64 and 1 <= args.validation_batches <= 128
            and math.isfinite(args.rate) and args.rate > 0 and len(args.seed) <= 8):
        raise ValueError("invalid bounded study configuration")

    def documents(paths):
        values, records = [], []
        for name in paths:
            if Path(name).is_absolute() or ".." in Path(name).parts or ":" in name:
                raise ValueError("use repository-relative source paths")
            raw = subprocess.check_output(["git", "show", revision + ":" + name])
            if len(raw) <= args.steps:
                raise ValueError("source document has no complete window")
            values.append(list(raw))
            records.append(dict(path=name, bytes=len(raw), sha256=digest(raw)))
        if len({r["sha256"] for r in records}) != len(records):
            raise ValueError("duplicate source documents")
        return values, records

    train, train_info = documents(args.train_doc)
    valid, valid_info = documents(args.validation_doc)
    if {d["sha256"] for d in train_info} & {d["sha256"] for d in valid_info}:
        raise ValueError("training and validation documents overlap")
    candidates = windows(train, args.steps)
    rng = random.Random(20261009)
    chosen = []
    while len(chosen) < args.updates * args.batch:
        epoch = candidates.copy()
        rng.shuffle(epoch)
        chosen.extend(epoch)
    train_batches = [chosen[i * args.batch:(i + 1) * args.batch] for i in range(args.updates)]
    candidates_valid = windows(valid, args.steps)
    count = args.validation_batches * args.batch
    if len(candidates_valid) < count:
        raise ValueError("validation corpus is too small for distinct windows")
    # Evenly spaced selection, fixed before either model is evaluated.
    selected = [candidates_valid[i * len(candidates_valid) // count] for i in range(count)]
    valid_batches = [selected[i:i + args.batch] for i in range(0, count, args.batch)]
    cases = []
    pair_records = []
    for seed in args.seed:
        plain, geometry = parameters(config, seed)
        pair_records.append(dict(seed=seed, common_initial_sha256=digest(encoded(plain))))
        for enabled, values in [(False, plain), (True, geometry)]:
            cases.append(dict(name=f"seed{seed}_{'geometry' if enabled else 'ordinary'}", seed=seed,
                              geometry=enabled, parameters=values))
            if controls or metrics:
                cases[-1]["geometry_update"] = "train"
            if metrics and enabled:
                cases[-1]["pair_metric"] = POINCARE
        if controls or metrics:
            cases.append(dict(name=f"seed{seed}_geometry_frozen", seed=seed, geometry=True,
                              geometry_update="frozen", parameters=geometry))
        if metrics:
            cases[-1]["pair_metric"] = POINCARE
            for update in ("train", "frozen"):
                cases.append(dict(name=f"seed{seed}_flat" + ("_frozen" if update == "frozen" else ""),
                                  seed=seed, geometry=True, geometry_update=update, pair_metric=FLAT, parameters=geometry))
    request = dict(schema=f"spiraltorch.byte_corpus.request.v{version}", config=config, train_documents=train, validation_documents=valid,
                   train_batches=train_batches, validation_batches=valid_batches,
                   checkpoint_every=args.checkpoint_every, rate=rate, cases=cases)
    manifest = dict(schema=f"spiraltorch.byte_corpus.preparation.v{version}", source_revision=revision,
                    config=config, train_sources=train_info, validation_sources=valid_info,
                    training_window_selection="seed-20261009 shuffled complete windows, repeated only after an epoch",
                    validation_window_selection="evenly spaced, distinct complete windows, no score-based selection",
                    train_target_bytes=args.updates * args.batch * args.steps,
                    validation_target_bytes=count * args.steps, pairs=pair_records,
                    request_sha256=digest(encoded(request)),
                    criteria=dict(atol=ATOL, rtol=RTOL, geometry_delta_relative_l2=DELTA_RTOL,
                                  minimum_geometry_reference_delta_l2=1e-8),
                    scope="Small document-held-out repository-prose pilot, not broad language quality or equal-parameter/equal-compute comparison")
    request_version(request)
    if controls:
        manifest["geometry_control"] = "identical initial geometry weights; frozen tensors keep their full embedding pullback"
    if metrics:
        manifest["geometry_control"] = "Poincare/flat distance crossed with trained/frozen weights; all four geometric arms share initial bits and full embedding pullbacks"
        manifest["primary_contrasts"] = ["flat_minus_poincare_bpb", "flat_frozen_minus_poincare_frozen_bpb",
                                         "metric_by_training_interaction_bpb"]
        manifest["scope"] = "Fixed small corpus; geometric arms match parameters and SGD budget, not compute or initial function; ordinary has fewer parameters; no broad quality/speed claim"
    args.output.mkdir(parents=True, exist_ok=False)
    write_new(args.output / "request.json", request)
    write_new(args.output / "preparation.json", manifest)
    print(json.dumps({"request_sha256":manifest["request_sha256"], "cases":len(cases),
                      "train_target_bytes":manifest["train_target_bytes"],
                      "validation_target_bytes":manifest["validation_target_bytes"]}))


def load_reference(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference(args):
    import torch
    import torch.nn.functional as functional

    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    block_forward = load_reference("generate_resident_byte_decoder_torch_fixture").block_forward
    wave = load_reference("generate_causal_zspace_wave_torch_fixture").wave
    metric = load_reference("generate_poincare_bias_torch_fixture").metric
    raw = args.request.read_bytes()
    request = decode_json(raw)
    wire_version = request_version(request)
    optimizer_module = load_reference("byte_corpus_optimizer")
    controls = optimizer_module.recipe(request)
    clipping_module = load_reference("byte_corpus_gradient_clip")
    clipping = clipping_module.recipe(request)
    version = request_version(optimizer_module.design(request))
    config = request["config"]
    headwise_pair = load_reference("byte_corpus_headwise").pair_bias if version == 6 else None
    mixture_pair = load_reference("byte_corpus_mixture").pair_bias if version in (7, 8) else None
    b, t, w = config["batch"], config["steps"], config["width"]

    def batch(documents, selected):
        rows = [documents[d][s:s + t + 1] for d, s in selected]
        if len(rows) != b or any(len(row) != t + 1 for row in rows):
            raise ValueError("invalid document window")
        return (torch.tensor([row[:-1] for row in rows], device="cpu", dtype=torch.long),
                torch.tensor([row[1:] for row in rows], device="cpu", dtype=torch.long))

    train = [batch(request["train_documents"], s) for s in request["train_batches"]]
    calibration = None
    if version >= 4:
        fisher_metric = load_reference("fisher_rao_reference").metric if version >= 5 else None
        calibration = load_reference("byte_corpus_calibration").verify_initial_rms(
            optimizer_module.design(request), wave, metric, fisher_metric)
    valid = [batch(request["validation_documents"], s) for s in request["validation_batches"]]
    reports = []
    for case in request["cases"]:
        p = [torch.tensor(list(map(parameter_word, v["values"])), device="cpu",
                          dtype=torch.float32).reshape(v["shape"]).requires_grad_()
             for v in case["parameters"]]
        optimizer = optimizer_module.torch_optimizer(torch, controls, request["rate"], case["parameters"], p)

        def forward(ids):
            pos = torch.arange(t, device="cpu").expand(b, t)
            embedded = functional.embedding(ids, p[0]) + functional.embedding(pos, p[1])
            offset = 2
            if case["geometry"]:
                drive = embedded @ p[2] + p[3]
                coordinates, _ = wave(drive, p[4], p[5],
                                      torch.zeros((b, config["geometry_cols"]), device="cpu"), config["curvature"])
                offset = 6 + len(config["blocks"])
                if "mixture" in case:
                    offset += len(config["blocks"])
                    if "query_projection" in case["mixture"]:
                        offset += 2 * len(config["blocks"])
            x = embedded
            for i, topos in enumerate(config["blocks"]):
                count = 13 if topos else 12
                pair = None
                if case["geometry"]:
                    if "mixture" in case:
                        pair = mixture_pair(coordinates,p[6+i],p[6+len(config["blocks"])+i],
                            case["mixture"],i,config["curvature"],metric,fisher_metric,
                            p[6+2*len(config["blocks"])+2*i:8+2*len(config["blocks"])+2*i]
                            if "query_projection" in case["mixture"] else None)
                    elif "head_pair_metrics" in case:
                        pair = headwise_pair(
                            coordinates, p[6 + i], case["head_pair_metrics"][i], config["curvature"], metric, fisher_metric)
                    elif case.get("pair_metric") == FLAT:
                        square = (coordinates[:, :, None, :] - coordinates[:, None, :, :]).square().sum(-1)
                        pair = (-functional.softplus(p[6 + i])[None, :, None, None] * (4 * square[:, None])).tril()
                    elif case.get("pair_metric") == FISHER:
                        pair = fisher_metric(coordinates, p[6 + i])
                    else:
                        pair = metric(coordinates, p[6 + i], config["curvature"])
                x = block_forward(x, p[offset:offset + count], config["heads"], None, pair, topos)
                offset += count
            head = p[offset:]
            return functional.layer_norm(x, (w,), head[0], head[1], eps=1e-5) @ head[2] + head[3]

        def evaluate(revision):
            with torch.no_grad():
                losses = [functional.cross_entropy(forward(ids).reshape(-1, 256), targets.reshape(-1)).item()
                          for ids, targets in valid]
            mean = math.fsum(losses) / len(losses)
            return dict(revision=revision, batch_losses=losses, mean_ce=mean,
                        bits_per_byte=mean / math.log(2), target_bytes=b * t * len(losses))

        evaluation = [evaluate(0)]
        training = []
        for step, (ids, targets) in enumerate(train, 1):
            loss = functional.cross_entropy(forward(ids).reshape(-1, 256), targets.reshape(-1))
            gradients = torch.autograd.grad(loss, p)
            gradients = clipping_module.torch_gradients(torch, clipping, gradients,
                [not parameter_frozen(case, descriptor["name"]) for descriptor in case["parameters"]])
            if optimizer is None:
                with torch.no_grad():
                    for descriptor, value, gradient in zip(case["parameters"], p, gradients):
                        if not parameter_frozen(case,descriptor["name"]):
                            value -= request["rate"] * gradient
            else:
                for descriptor, value, gradient in zip(case["parameters"], p, gradients):
                    # None skips moments/clock/decay too; lr=0 would not.
                    value.grad = None if parameter_frozen(case, descriptor["name"]) else gradient
                optimizer.step()
            training.append(dict(revision=step, ce=loss.item()))
            if step % request["checkpoint_every"] == 0 or step == len(train):
                evaluation.append(evaluate(step))
        reports.append(dict(name=case["name"], seed=case["seed"], geometry=case["geometry"],
                            parameter_tensors=len(p), parameter_scalars=sum(v.numel() for v in p),
                            training=training, validation=evaluation,
                            final_parameters=[v.detach().reshape(-1).tolist() for v in p]))
        if version >= 2:
            reports[-1].update(geometry_update=case["geometry_update"], trainable_parameter_scalars=trainable_scalars(case))
        if "mixture" in case:
            reports[-1]["mixture"] = case["mixture"]
        elif "head_pair_metrics" in case:
            reports[-1]["head_pair_metrics"] = case["head_pair_metrics"]
        elif version >= 3:
            reports[-1]["pair_metric"] = case.get("pair_metric")
        if version >= 4:
            reports[-1]["bias_initialization"] = case["bias_initialization"]
        if wire_version >= 9:
            reports[-1]["optimizer_state"] = optimizer_module.torch_state(optimizer, controls, case["parameters"], p)
    report = dict(schema=f"spiraltorch.byte_corpus.result.v{wire_version}", engine="independent_pytorch", torch_version=torch.__version__,
                  dtype="float32", device="cpu", threads=1, request_sha256=digest(raw), cases=reports)
    if version >= 4:
        report.update(bias_calibration=request["bias_calibration"], calibration_verification=calibration)
    if wire_version >= 9:
        report.update(design_schema=request["design_schema"], optimizer=controls)
    if wire_version == 10:
        report["gradient_clip"] = clipping
    write_new(args.output, report)


def close(actual, expected, label):
    if len(actual) != len(expected):
        raise ValueError(label + ": length mismatch")
    maximum = 0.
    for a, e in zip(actual, expected):
        if not _numeric(a) or not _numeric(e):
            raise ValueError(label + ": nonnumeric scalar")
        error = abs(a - e)
        if not math.isfinite(a) or not math.isfinite(e) or error > ATOL + RTOL * abs(e):
            raise ValueError(f"{label}: {a} != {e}")
        maximum = max(maximum, error)
    return maximum


def check_loss(value, *, readback=False):
    """A tolerance allows rounding differences, not negative CE or bits per byte."""
    if not _numeric(value):
        raise ValueError("non-numeric scalar")
    if not 0 <= value < math.inf:
        raise ValueError("non-finite or negative loss")
    if not readback and value > sys.float_info.max:
        raise ValueError("derived score overflows float64")


def loss_bits(value):
    """Training CE and validation batch losses are f32, unlike derived scores."""
    check_loss(value, readback=True)
    bits = scalar_bits(value)
    if value != 0 and bits == bytes(4):
        raise ValueError("loss underflows float32")
    return bits


def check_case_losses(row):
    for point in row["training"]:
        loss_bits(point["ce"])
    for point in row["validation"]:
        for loss in point["batch_losses"]:
            loss_bits(loss)
        check_loss(point["mean_ce"])
        check_loss(point["bits_per_byte"])


def heldout_bpb(point):
    losses = point["batch_losses"]
    return math.fsum(losses) / len(losses) / math.log(2)


def compare(request_raw, reference_report, actual):
    request = decode_json(request_raw)
    wire_version = request_version(request)
    optimizer_module = load_reference("byte_corpus_optimizer")
    controls = optimizer_module.recipe(request)
    version = request_version(optimizer_module.design(request))
    if version >= 4:
        load_reference("byte_corpus_calibration").verify_qualification(
            optimizer_module.design(request), reference_report.get("calibration_verification"))
    if (reference_report.get("engine") != "independent_pytorch"
            or actual.get("engine") != "spiraltorch" or not actual.get("adapter")):
        raise ValueError("wrong request, reference, or measured engine identity")
    expected_cases = request["cases"]
    names = [case["name"] for case in expected_cases]
    if len(set(names)) != len(names):
        raise ValueError("duplicate request case")
    for report in [reference_report, actual]:
        optimizer_module.metadata(request, report)
        load_reference("byte_corpus_gradient_clip").metadata(request, report)
        if report["schema"] != f"spiraltorch.byte_corpus.result.v{wire_version}" or report["request_sha256"] != digest(request_raw):
            raise ValueError("result source mismatch")
        if [c["name"] for c in report["cases"]] != names:
            raise ValueError("case identity/order mismatch")
        if version >= 4 and json.dumps(report.get("bias_calibration"), sort_keys=True, allow_nan=False) != json.dumps(request["bias_calibration"], sort_keys=True, allow_nan=False):
            raise ValueError("calibration recipe identity mismatch")
    n = len(request["train_batches"])
    checkpoints = [0] + [i for i in range(1, n + 1) if i % request["checkpoint_every"] == 0 or i == n]
    summaries = []
    for spec, expected, got in zip(expected_cases, reference_report["cases"], actual["cases"]):
        name = spec["name"]
        for row in [expected, got]:
            if type(row["seed"]) is not int or row["seed"] != spec["seed"] or row["geometry"] is not spec["geometry"]:
                raise ValueError("case mode/seed mismatch")
            if version >= 2 and (row.get("geometry_update") != spec["geometry_update"]
                                or type(row.get("trainable_parameter_scalars")) is not int
                                or row["trainable_parameter_scalars"] != trainable_scalars(spec)):
                raise ValueError("case update policy or trainable count mismatch")
            if "mixture" in spec:
                if row.get("mixture") != spec["mixture"] or "pair_metric" in row or "head_pair_metrics" in row:
                    raise ValueError("case mixture identity mismatch")
            elif "mixture" in row:
                raise ValueError("foreign mixture report")
            elif "head_pair_metrics" in spec:
                if row.get("head_pair_metrics") != spec["head_pair_metrics"] or "pair_metric" in row:
                    raise ValueError("case headwise metric identity mismatch")
            elif version >= 3 and ("head_pair_metrics" in row or "pair_metric" not in row or row["pair_metric"] != spec.get("pair_metric")):
                raise ValueError("case metric identity mismatch")
            if version >= 4 and row.get("bias_initialization") != spec["bias_initialization"]:
                raise ValueError("case initialization identity mismatch")
            if row["parameter_tensors"] != len(spec["parameters"]) or row["parameter_scalars"] != sum(len(p["values"]) for p in spec["parameters"]):
                raise ValueError("parameter count mismatch")
            if [s["revision"] for s in row["training"]] != list(range(1, n + 1)):
                raise ValueError("incomplete training revisions")
            if [s["revision"] for s in row["validation"]] != checkpoints:
                raise ValueError("incomplete held-out checkpoints")
            check_case_losses(row)
            for point in row["validation"]:
                losses = point["batch_losses"]
                if len(losses) != len(request["validation_batches"]) or point["target_bytes"] != request["config"]["batch"] * request["config"]["steps"] * len(losses):
                    raise ValueError("validation coverage mismatch")
                mean = math.fsum(losses) / len(losses)
                close([point["mean_ce"], point["bits_per_byte"]], [mean, mean / math.log(2)], "validation aggregation")
            if len(row["final_parameters"]) != len(spec["parameters"]):
                raise ValueError("incomplete final parameter family")
        train_error = close([s["ce"] for s in got["training"]], [s["ce"] for s in expected["training"]], name + ".training")
        eval_error = max(close(a["batch_losses"], e["batch_losses"], name + ".heldout")
                         for a, e in zip(got["validation"], expected["validation"]))
        parameter_error, geometry_deltas = 0., []
        for desc, a, e in zip(spec["parameters"], got["final_parameters"], expected["final_parameters"]):
            if len(a) != len(desc["values"]) or len(e) != len(desc["values"]):
                raise ValueError("parameter shape mismatch")
            initial = list(map(parameter_word, desc["values"]))
            a, e = list(map(parameter_word, a)), list(map(parameter_word, e))
            parameter_error = max(parameter_error, close(a, e, name + "." + desc["name"]))
            if desc["name"].startswith("geometry."):
                # Rust uploads float32 values; decimal conversion is not learning.
                if parameter_frozen(spec,desc["name"]):
                    original = list(map(parameter_bits, desc["values"]))
                    if any(list(map(parameter_bits, values)) != original for values in (a, e)):
                        raise ValueError("frozen geometry parameter bits changed: " + desc["name"])
                    geometry_deltas.append(dict(name=desc["name"], frozen_bits_preserved=True))
                    continue
                expected_norm = math.sqrt(math.fsum((x - y)**2 for x, y in zip(e, initial)))
                actual_norm = math.sqrt(math.fsum((x - y)**2 for x, y in zip(a, initial)))
                error = math.sqrt(math.fsum((x - y)**2 for x, y in zip(a, e)))
                if expected_norm <= 1e-8 or actual_norm == 0 or error / expected_norm > DELTA_RTOL:
                    raise ValueError("unqualified geometry learning delta: " + desc["name"])
                geometry_deltas.append(dict(name=desc["name"], actual_delta_l2=actual_norm,
                                            reference_delta_l2=expected_norm, relative_l2_error=error / expected_norm))
                if "head_pair_metrics" in spec and desc["name"].startswith("geometry.raw_gain."):
                    geometry_deltas[-1]["per_head"] = load_reference("byte_corpus_headwise").gain_deltas(initial, a, e)
                if "mixture" in spec and desc["name"].startswith("geometry.mixture_logits."):
                    geometry_deltas[-1]["per_component"] = load_reference("byte_corpus_mixture").router_deltas(initial,a,e,desc["shape"])
        summaries.append(dict(name=name, seed=spec["seed"], geometry=spec["geometry"],
                              parameter_scalars=got["parameter_scalars"], train_ce_max_error=train_error,
                              heldout_ce_max_error=eval_error, final_parameter_max_error=parameter_error,
                              initial_heldout_bpb=heldout_bpb(got["validation"][0]),
                              final_heldout_bpb=heldout_bpb(got["validation"][-1]), geometry_deltas=geometry_deltas))
        if version >= 2:
            summaries[-1].update(geometry_update=spec["geometry_update"], trainable_parameter_scalars=trainable_scalars(spec))
        if version >= 3:
            if "mixture" in spec:
                summaries[-1]["mixture"] = spec["mixture"]
            elif "head_pair_metrics" in spec:
                summaries[-1]["head_pair_metrics"] = spec["head_pair_metrics"]
            else:
                summaries[-1]["pair_metric"] = spec.get("pair_metric")
            summaries[-1]["reference_final_heldout_bpb"] = heldout_bpb(expected["validation"][-1])
            summaries[-1]["final_heldout_bpb_abs_error"] = abs(summaries[-1]["final_heldout_bpb"] - summaries[-1]["reference_final_heldout_bpb"])
        if version >= 4:
            summaries[-1]["bias_initialization"] = spec["bias_initialization"]
        if wire_version >= 9:
            if any("optimizer_state" not in row for row in (expected, got)):
                raise ValueError("missing optimizer state")
            summaries[-1]["optimizer_state_errors"] = optimizer_module.compare_states(
                spec, expected["optimizer_state"], got["optimizer_state"], controls, n, parameter_frozen, close)
        elif any("optimizer_state" in row for row in (expected, got)):
            raise ValueError("foreign optimizer state")
    pairs = []
    for seed in sorted({c["seed"] for c in summaries}):
        paired = [c for c in summaries if c["seed"] == seed]
        if len(paired) != {1: 2, 2: 3, 3: 5, 4: 7, 5: 9, 6: 21, 7:17, 8:25}[version] or {c["geometry"] for c in paired} != {False, True}:
            raise ValueError("incomplete paired seed")
        plain = next(c for c in paired if not c["geometry"])
        geometry = next(c for c in paired if c["geometry"] and not frozen(c) and "head_pair_metrics" not in c and "mixture" not in c and c.get("pair_metric", POINCARE) == POINCARE)
        pairs.append(dict(seed=seed, geometry_minus_ordinary_bpb=geometry["final_heldout_bpb"] - plain["final_heldout_bpb"]))
        if version >= 2:
            fixed = next(c for c in paired if frozen(c) and "head_pair_metrics" not in c and c.get("pair_metric", POINCARE) == POINCARE)
            pairs[-1].update(frozen_geometry_minus_ordinary_bpb=fixed["final_heldout_bpb"] - plain["final_heldout_bpb"],
                             learned_geometry_minus_frozen_bpb=geometry["final_heldout_bpb"] - fixed["final_heldout_bpb"])
        if version >= 3:
            flat = next(c for c in paired if c.get("pair_metric") == FLAT and not frozen(c) and not matched(c))
            flat_frozen = next(c for c in paired if c.get("pair_metric") == FLAT and frozen(c) and not matched(c))
            flat_training = flat["final_heldout_bpb"] - flat_frozen["final_heldout_bpb"]
            pairs[-1].update(flat_minus_poincare_bpb=flat["final_heldout_bpb"] - geometry["final_heldout_bpb"],
                             flat_frozen_minus_poincare_frozen_bpb=flat_frozen["final_heldout_bpb"] - fixed["final_heldout_bpb"],
                             flat_learned_minus_frozen_bpb=flat_training,
                             metric_by_training_interaction_bpb=flat_training - pairs[-1]["learned_geometry_minus_frozen_bpb"])
            r = "reference_final_heldout_bpb"
            reference_contrasts = dict(geometry_minus_ordinary_bpb=geometry[r] - plain[r],
                frozen_geometry_minus_ordinary_bpb=fixed[r] - plain[r], learned_geometry_minus_frozen_bpb=geometry[r] - fixed[r],
                flat_minus_poincare_bpb=flat[r] - geometry[r], flat_frozen_minus_poincare_frozen_bpb=flat_frozen[r] - fixed[r],
                flat_learned_minus_frozen_bpb=flat[r] - flat_frozen[r],
                metric_by_training_interaction_bpb=(flat[r] - flat_frozen[r]) - (geometry[r] - fixed[r]))
            if version >= 4:
                calibrated = next(c for c in paired if c.get("pair_metric") == FLAT and matched(c) and not frozen(c))
                calibrated_frozen = next(c for c in paired if c.get("pair_metric") == FLAT and matched(c) and frozen(c))
                def contrasts(key):
                    training = calibrated[key] - calibrated_frozen[key]
                    return dict(calibrated_flat_minus_flat_bpb=calibrated[key] - flat[key],
                        calibrated_flat_frozen_minus_flat_frozen_bpb=calibrated_frozen[key] - flat_frozen[key],
                        calibrated_flat_minus_poincare_bpb=calibrated[key] - geometry[key],
                        calibrated_flat_frozen_minus_poincare_frozen_bpb=calibrated_frozen[key] - fixed[key],
                        calibrated_flat_learned_minus_frozen_bpb=training,
                        calibration_by_training_interaction_bpb=training - (flat[key] - flat_frozen[key]),
                        calibrated_metric_by_training_interaction_bpb=training - (geometry[key] - fixed[key]))
                pairs[-1].update(contrasts("final_heldout_bpb"))
                reference_contrasts.update(contrasts(r))
                if version >= 5:
                    fisher = next(c for c in paired if c.get("pair_metric") == FISHER and not frozen(c))
                    fisher_frozen = next(c for c in paired if c.get("pair_metric") == FISHER and frozen(c))
                    def fisher_contrasts(key):
                        training = fisher[key] - fisher_frozen[key]
                        return dict(fisher_minus_poincare_bpb=fisher[key] - geometry[key],
                            fisher_frozen_minus_poincare_frozen_bpb=fisher_frozen[key] - fixed[key],
                            fisher_minus_calibrated_flat_bpb=fisher[key] - calibrated[key],
                            fisher_frozen_minus_calibrated_flat_frozen_bpb=fisher_frozen[key] - calibrated_frozen[key],
                            fisher_learned_minus_frozen_bpb=training,
                            fisher_poincare_training_interaction_bpb=training - (geometry[key] - fixed[key]),
                            fisher_flat_training_interaction_bpb=training - (calibrated[key] - calibrated_frozen[key]))
                    pairs[-1].update(fisher_contrasts("final_heldout_bpb"))
                    reference_contrasts.update(fisher_contrasts(r))
            pairs[-1]["reference_contrasts"] = reference_contrasts
            pairs[-1]["absolute_torch_discrepancy"] = {k: abs(pairs[-1][k] - value) for k, value in reference_contrasts.items()}
            pairs[-1]["same_sign_as_torch"] = {k: ((pairs[-1][k] > 0) - (pairs[-1][k] < 0)) == ((v > 0) - (v < 0))
                                              for k, v in reference_contrasts.items()}
    result = dict(schema=f"spiraltorch.byte_corpus.comparison.v{wire_version}", request_sha256=digest(request_raw),
                numerical_checks_passed=True, criteria=dict(atol=ATOL, rtol=RTOL, geometry_delta_relative_l2=DELTA_RTOL),
                cases=summaries, paired_deltas=pairs,
                mean_geometry_minus_ordinary_bpb=statistics.mean(p["geometry_minus_ordinary_bpb"] for p in pairs),
                scope="Fixed small corpus/recipe/seeds; different parameter counts and compute, no general quality or speed claim")
    if version >= 3:
        for key in ("flat_minus_poincare_bpb", "flat_frozen_minus_poincare_frozen_bpb", "metric_by_training_interaction_bpb"):
            result["mean_" + key] = statistics.mean(p[key] for p in pairs)
        result["scope"] = "Poincare/flat geometric arms match parameters and update count, not compute or initial functions; ordinary is a lower-parameter context arm; no general quality/speed claim"
    if version >= 4:
        result["bias_calibration"] = request["bias_calibration"]
        result["scope"] = "One frozen initial-weight request across engines; flat RMS calibration uses declared training windows only, not matched patterns or dynamics; seven arms/seed, no general quality or speed claim"
    if version == 5:
        result["scope"] = "Nine arms/seed: v4 plus RMS-matched Fisher-Rao trained/frozen; same declared training windows and frozen request across engines, not matched patterns/dynamics/compute or general quality/speed."
    if version == 6:
        result["headwise_controls"] = request["headwise_controls"]
        result["headwise_contrasts"] = load_reference("byte_corpus_headwise").contrasts(summaries)
        result["scope"] = "21 arms/seed: all nine v5 arms plus six ordered heterogeneous two-head routes trained/frozen. Inherited per-head gains, no refitting. Same data/update budget, not matched patterns/dynamics/compute or a general quality/speed claim."
    if version == 7:
        result["mixture_controls"] = request["mixture_controls"]
        result["mixture_contrasts"] = load_reference("byte_corpus_mixture").contrasts(summaries)
        result["scope"] = "17 arms/seed: unchanged v5 plus four metric subsets with learned/fixed routers. Both coordinate encoders learn, initial train-only RMS is matched. No general quality/speed claim or equal compute across different metric subsets."
    if version == 8:
        result["query_controls"] = request["query_controls"]
        result["query_contrasts"] = load_reference("byte_corpus_query").contrasts(summaries)
        result["mixture_contrasts"] = load_reference("byte_corpus_mixture").contrasts(
            [c for c in summaries if "query_projection" not in c.get("mixture", {})])
        result["scope"] = "25 arms/seed: unchanged v7 plus contextual train/frozen projections. Bias stays zero; shared intercept and coordinates learn. Same data/update count, not equal parameter count or compute; no general quality/speed claim."
    if wire_version >= 9:
        result.update(design_schema=request["design_schema"], optimizer=controls)
        result["criteria"]["optimizer_moment_relative_l2"] = optimizer_module.MOMENT_RTOL
        result["scope"] += " Explicit optimizer recipe; raw-coordinate AdamW is not manifold momentum transport."
    if wire_version == 10:
        result["gradient_clip"] = load_reference("byte_corpus_gradient_clip").recipe(request)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("output", type=Path)
    p.add_argument("--revision", default="HEAD")
    p.add_argument("--train-doc", action="append", required=True)
    p.add_argument("--validation-doc", action="append", required=True)
    p.add_argument("--seed", type=int, action="append", required=True)
    for name, default in [("batch",2),("steps",32),("width",16),("hidden",32),("heads",2),
                          ("blocks",1),("updates",128),("checkpoint-every",64),("validation-batches",32)]:
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--rate", type=float, default=.05)
    control = p.add_mutually_exclusive_group()
    control.add_argument("--frozen-geometry-control", action="store_true", help="v2: add an identical-initialization geometry-frozen arm per seed")
    control.add_argument("--metric-geometry-control", action="store_true", help="v3: cross Poincare/flat metric with trained/frozen geometry, plus ordinary (five arms per seed)")
    p = commands.add_parser("reference")
    p.add_argument("request", type=Path)
    p.add_argument("output", type=Path)
    p = commands.add_parser("bind-optimizer", help="Wrap a fully prepared geometry design; Rust preflight remains authoritative")
    p.add_argument("request", type=Path)
    p.add_argument("optimizer", type=Path, help="Explicit optimizer recipe JSON")
    p.add_argument("output", type=Path)
    p = commands.add_parser("bind-gradient-clip", help="Bind explicit clipping to an optimizer-aware v9 request")
    p.add_argument("request", type=Path)
    p.add_argument("gradient_clip", type=Path, help="Explicit clipping recipe JSON")
    p.add_argument("output", type=Path)
    p = commands.add_parser("compare")
    p.add_argument("request", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("actual", type=Path)
    p.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    elif args.command == "reference":
        reference(args)
    elif args.command == "bind-optimizer":
        request = decode_json(args.request.read_bytes())
        if request_version(request) >= 9:
            raise ValueError("already bound to an optimizer")
        request["design_schema"] = request["schema"]
        request["schema"] = REQUEST_V9
        request["optimizer"] = decode_json(args.optimizer.read_bytes())
        _write_bound_request(args.output, request)
    elif args.command == "bind-gradient-clip":
        request = decode_json(args.request.read_bytes())
        if request_version(request) != 9:
            raise ValueError("bind-gradient-clip requires a v9 request")
        request["schema"] = REQUEST_V10
        request["gradient_clip"] = decode_json(args.gradient_clip.read_bytes())
        _write_bound_request(args.output, request)
    else:
        result = compare(args.request.read_bytes(), decode_json(args.reference.read_bytes()), decode_json(args.actual.read_bytes()))
        write_new(args.output, result)
        print(json.dumps({"numerical_checks_passed":True, "paired_deltas":result["paired_deltas"]}))


if __name__ == "__main__":
    main()

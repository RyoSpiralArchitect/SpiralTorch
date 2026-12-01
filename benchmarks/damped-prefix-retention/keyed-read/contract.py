"""Model-free checks for the pre-registered keyed read study."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prepare
from prepare import canonical, file_hash, require
from study import check_score

ARMS = ("uniform", "keyed")
METHODS = dict(zip(ARMS, ("with_damped_prefix_transport", "with_keyed_damped_prefix_transport")))
SCHEMAS = {k: "spiraltorch." + v[5:] + ".v1" for k, v in METHODS.items()}
COUNTS = {"direction": 48, "update": 144, "score": 128}


def registered():
    path = HERE / "plan.json"
    require(file_hash(path) == prepare.PLAN_PIN, "changed registered plan")
    p = json.loads(path.read_bytes())
    prepare.validate(p)
    return p


def schedule(p):
    for split, op in (("train", "direction"), ("eval", "score")):
        for r in p["rows"]:
            if r["split"] == split:
                for arm in ARMS:
                    yield op, "initial", arm, r["key"]
    for order, keys in p["orders"].items():
        for i, key in enumerate(keys):
            for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
                yield "update", order, arm, key
        for r in p["rows"]:
            if r["split"] == "eval":
                for arm in ARMS:
                    yield "score", order, arm, r["key"]


def check_artifact(raw, identity, base_id, arm, site, width, *, initial=False):
    require("sha256:" + sha256(raw).hexdigest() == identity, "wrong checkpoint bytes")
    a = json.loads(raw)
    placement, = a["placements"]
    require(a["schema"] == "spiraltorch.geometry_adapter_artifact.v1" and a["base_model_identity"] == base_id
            and a["policy"] == "full_prefix_f32_no_cache.v1" and a["training"] is True
            and placement["training"] is True and placement["path"] == site, "wrong geometry placement")
    require(placement["recipe"] == dict(schema=SCHEMAS[arm], features=width, strength=0.5,
            max_values=1_048_576, rotation="quarter_turn"), "wrong transport recipe")
    ts = placement["tensors"]
    require(sorted(t["name"] for t in ts) == ["bias", "gate", "retention_logit"], "wrong tensor set")
    for t in ts:
        frozen = t["name"] == "retention_logit"
        vs = t["values"]
        require(t["requires_grad"] is (not frozen) and t["role"] == "parameter"
                and t["shape"] == ([] if frozen else [width]) and len(vs) == (1 if frozen else width)
                and all(map(math.isfinite, vs)), "wrong geometry values or update mask")
        if frozen:
            require(struct.pack("<f", vs[0]) == struct.pack("<f", math.log(3)), "retention logit changed")
        elif initial:
            require(not any(vs), "gate/bias did not start at zero")


def objective(report):
    require(report["mix"] == 1 and report["target_tokens"] == report["contrasted_tokens"] == report["rival_ids"] == 1
            and math.isfinite(report["declared_ce"]) and math.isclose(report["loss"], report["declared_ce"],
            rel_tol=1e-7, abs_tol=1e-8), "not the registered two-color objective")


def check_ray(p, ray, before, after):
    g = ray["geometry"]
    require(ray["method"] == "selected_parameter_gradient_ray_f32.v1" and ray["mode"] == "geometry"
            and ray["lora"] is None and g["trainable_values"] == p["controls"]["trainable_values"]
            and g["origin_id"] == before and g["result_id"] == after and before != after
            and ray["requested_l2"] == p["member_step_l2"] and math.isclose(ray["realized_l2"],
            p["member_step_l2"], rel_tol=p["relative_step_tolerance"]) and g["realized_l2"] == ray["realized_l2"]
            and math.isfinite(ray["gradient_l2"]) and ray["gradient_l2"] > 0
            and math.isfinite(ray["gradient_dot_step"]) and ray["gradient_dot_step"] < 0, "unmatched step or owner")
    require(g["gradient_l2"] == ray["gradient_l2"] and g["gradient_dot_step"] == ray["gradient_dot_step"]
            and math.isclose(-g["gradient_dot_step"], g["gradient_l2"] * g["realized_l2"], rel_tol=1e-4)
            and 0 <= ray["relative_vector_error"] <= 1e-4, "step is not along the native negative-gradient ray")


def direction_bytes(gradient, site, width):
    blocks = gradient.parameter_gradients()
    require(set(blocks) == {site} and set(blocks[site]) == {"gate", "bias", "retention_logit"}, "wrong gradient layout")
    channels = [blocks[site][k] for k in ("gate", "bias")]
    require(all(len(c) == width for c in channels), "wrong gradient width")
    return struct.pack(f"<{2*width}f", *channels[0], *channels[1])


def unit(raw, width):
    values = struct.unpack(f"<{2*width}f", raw)
    norm = math.sqrt(math.fsum(x*x for x in values))
    require(math.isfinite(norm) and norm > 0., "non-finite or zero direction")
    return tuple(x / norm for x in values)


def mean_unit_length(vectors):
    require(vectors and len({len(v) for v in vectors}) == 1, "incomplete direction matrix")
    return math.sqrt(math.fsum((math.fsum(col) / len(vectors))**2 for col in zip(*vectors)))


def metrics(entries):
    pairs = defaultdict(dict)
    for row, report in entries:
        check_score(row, report)
        lanes = pairs[row["block"], row["swap"]]
        require(row["lane"] not in lanes, "duplicate query lane")
        lanes[row["lane"]] = report["gold_minus_best_rival"]
    require(pairs and all(set(v) == {0, 1} for v in pairs.values()), "incomplete query pair")
    return dict(both_correct=sum(min(v.values()) > 0 for v in pairs.values()),
                ties=sum(m == 0 for v in pairs.values() for m in v.values()),
                within_nll=math.fsum(r["within_nll"] for _, r in entries)/len(entries))


def decisions(p, endpoints, lengths):
    deltas = {}
    for order in p["orders"]:
        a, b = (endpoints[f"{order}/{arm}"] for arm in ARMS)
        deltas[order] = dict(extra_pairs=b["both_correct"] - a["both_correct"],
                             loss_reduction=a["within_nll"] - b["within_nll"])
    return dict(mean_unit_lengths=lengths, keyed_more_coherent=lengths["keyed"] > lengths["uniform"],
                endpoints=endpoints, keyed_vs_uniform=deltas, behavior_gate=all(
                    d["extra_pairs"] >= 1 and d["loss_reduction"] >= p["nll_floor"] for d in deltas.values()))

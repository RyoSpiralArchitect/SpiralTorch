"""Prepare, run once, or audit a paired, geometry-only GPT-2 retention pilot."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys
import time


MODEL_FILES = {
    "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    "model.safetensors": "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
}
SITE = "transformer.h.11.mlp"
ORDERS = (13, 29, 61)
ARMS = ("fixed", "learned")
OPTIONS = dict(retention=0.75, strength=0.5, rotation="quarter_turn", initial_gate=0.125)
ADAM = dict(beta1=0.9, beta2=0.999, epsilon=1e-8)
RATE = 1 / 256
NLL_FLOOR = 0.001
WALL_SECONDS = 600
PLAN_SHA256 = "cc58c0204459fdaa9b717ae2e1cba84c4e9a18af43789bc3696a07e2c9ba8b33"
TEMPLATES = {
    "panel": "The {a} panel is {x}. The {b} panel is {y}. The {q} panel is",
    "box": "We painted the {a} box {x} and the {b} box {y}. We painted the {q} box",
    "lamp": "The {a} lamp glows {x}; the {b} lamp glows {y}. The {q} lamp glows",
    "flag": "They chose {x} for the {a} flag and {y} for the {b} flag. The color of the {q} flag is",
}
BLOCKS = {
    "train": [
        ("panel", "east", "west", "red", "blue"), ("box", "north", "south", "green", "white"),
        ("panel", "left", "right", "black", "gold"), ("box", "upper", "lower", "red", "blue"),
        ("panel", "front", "back", "green", "white"), ("box", "inner", "outer", "black", "gold"),
    ],
    "eval": [
        ("lamp", "round", "square", "red", "blue"), ("flag", "large", "small", "green", "white"),
        ("lamp", "tall", "short", "black", "gold"), ("flag", "wide", "thin", "red", "blue"),
    ],
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def file_hash(path):
    with path.open("rb") as f:
        digest = sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def save(path, data):
    with path.open("xb") as f:
        f.write(data)


def texts():
    rows = []
    for split, blocks in BLOCKS.items():
        for i, (template, a, b, first, second) in enumerate(blocks):
            for swap, (x, y) in enumerate(((first, second), (second, first))):
                for lane, q, gold, foil in (("earlier", a, x, y), ("later", b, y, x)):
                    rows.append(dict(key=f"{split}/{i}/{swap}/{lane}", split=split, block=i, swap=swap,
                                     lane=lane, prompt=TEMPLATES[template].format(a=a, b=b, x=x, y=y, q=q),
                                     gold=" " + gold, foil=" " + foil))
    return rows


def order(rows, seed):
    return sorted((r["key"] for r in rows if r["split"] == "train"),
                  key=lambda k: sha256(f"retention-v1/{seed}/{k}".encode()).digest())


def protocol(rows):
    return dict(schema="spiraltorch.damped_retention_pilot.v1", input_hashes=MODEL_FILES,
                site=SITE, geometry=OPTIONS, arms=list(ARMS), orders={str(s): order(rows, s) for s in ORDERS},
                adamw={**ADAM, "learning_rate": RATE, "weight_decay": 0}, primary="gold_full_vocab_nll",
                order_consistency_floor_nats=NLL_FLOOR, max_updates=144, max_scores=128,
                wall_seconds=WALL_SECONDS, data=rows)


def validate(plan):
    rows = plan["data"]
    require(plan == protocol(rows), "experiment recipe or train order changed")
    expected = texts()
    require(len(rows) == len(expected) == 40, "incomplete matrix")
    require(len({r["prompt"] for r in rows}) == 40, "duplicate prompt")
    require(len({tuple(r["ids"]) for r in rows}) == 40, "duplicate tokenized prompt")
    require(set(TEMPLATES) == {b[0] for split in BLOCKS.values() for b in split}, "unowned template")
    train_templates, test_templates = ({b[0] for b in BLOCKS[k]} for k in ("train", "eval"))
    require(train_templates.isdisjoint(test_templates), "shared train/eval wording")
    colors = {}
    for r, e in zip(rows, expected):
        require(all(r[k] == v for k, v in e.items()), "unexpected cue/target assignment")
        ids = r["ids"]
        require(1 <= len(ids) <= 32 and all(type(i) is int and 0 <= i < 50256 for i in ids),
                "prompt outside token budget")
        for label in ("gold", "foil"):
            token = r[label + "_id"]
            require(type(token) is int and ids.count(token) == 1, "color not unique in context")
            require(colors.setdefault(r[label], token) == token, "inconsistent single-token color")
        require(r["gold_id"] != r["foil_id"], "identical candidates")
        require((ids.index(r["gold_id"]) < ids.index(r["foil_id"])) == (r["lane"] == "earlier"),
                "gold color at wrong cue position")
    for split, n in (("train", 24), ("eval", 16)):
        sample = [r for r in rows if r["split"] == split]
        require(len(sample) == n, "wrong split size")
        counts = [Counter(r["gold_id"] for r in sample if r["lane"] == lane) for lane in ("earlier", "later")]
        require(counts[0] == counts[1], "target frequency confounded with distance")


def prepare(snapshot, destination):
    from tokenizers import Tokenizer  # Only needed to prepare the cases, never for execution.
    raw = (snapshot / "tokenizer.json").read_bytes()
    require(sha256(raw).hexdigest() == MODEL_FILES["tokenizer.json"], "wrong tokenizer")
    tokenizer = Tokenizer.from_str(raw.decode())
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    rows = texts()
    for r in rows:
        r["ids"] = encode(r["prompt"])
        for label in ("gold", "foil"):
            ids = encode(r[label])
            require(len(ids) == 1 and encode(r["prompt"] + r[label]) == r["ids"] + ids, "answer boundary changed")
            r[label + "_id"] = ids[0]
    plan = protocol(rows)
    validate(plan)
    require(sha256(canonical(plan)).hexdigest() == PLAN_SHA256, "tokenized plan differs from the registered cases")
    save(destination, canonical(plan))
    return dict(plan_sha256=file_hash(destination), train=24, eval=16, model_calls=0)


def checked_origins(payloads):
    records = {a: json.loads(payloads[a]) for a in ARMS}
    for arm, record in records.items():
        p, = record["placements"]
        require(p["path"] == SITE and p["recipe"] == dict(schema="spiraltorch.damped_prefix_transport.v1",
                features=768, strength=OPTIONS["strength"], rotation=OPTIONS["rotation"], max_values=1_048_576),
                "wrong decoder placement or recurrence")
        tensors = {t["name"]: t for t in p["tensors"]}
        require(set(tensors) == {"gate", "bias", "retention_logit"}, "unexpected parameter set")
        for name, t in tensors.items():
            require(t["role"] == "parameter" and t["requires_grad"] is (name != "retention_logit" or arm == "learned"),
                    "wrong optimizer mask")
        require(tensors["gate"]["values"] == [OPTIONS["initial_gate"]] * 768 and
                tensors["bias"]["values"] == [0.] * 768, "wrong initial channels")
        tensors["retention_logit"]["requires_grad"] = True
    require(records["fixed"] == records["learned"], "origins differ outside the registered mask")


def score(st, model, row):
    ids = row["ids"]
    raw = bytes(model.forward(ids, [1, len(ids)], last_only=True).values_buffer())
    require(len(raw) == 50257 * 4, "unexpected vocabulary")
    gold = st.score_token_logits_f32le(raw, row["gold_id"])
    foil = struct.unpack_from("<f", raw, 4 * row["foil_id"])[0]
    return dict(nll=gold["nll"], margin=gold["target_logit"] - foil,
                gold_rank=gold["target_rank"], logits_sha256=sha256(raw).hexdigest())


def load_plan(path, pin):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin == PLAN_SHA256, "plan differs from pre-run pin")
    plan = json.loads(raw)
    validate(plan)
    return plan


def run(snapshot, plan, pin, destination, binary):
    import spiraltorch as st
    import spiraltorch.spiraltorch as native

    destination.mkdir(mode=0o700, parents=False, exist_ok=False)
    start = time.monotonic()
    used = Counter()
    with (destination / "events.jsonl").open("xb", buffering=0) as f:
        def event(kind, **data):
            f.write(canonical(dict(kind=kind, **data)) + b"\n")

        def begin(kind, limit, **data):
            require(time.monotonic() - start < WALL_SECONDS, "pilot deadline exceeded")
            used[kind] += 1
            require(used[kind] <= limit, f"{kind} budget exceeded")
            event("begin", operation=kind, index=used[kind], **data)

        def readouts(model, owner):
            for row in plan["data"]:
                if row["split"] == "eval":
                    begin("score", plan["max_scores"], owner=owner, key=row["key"])
                    event("score", owner=owner, key=row["key"], **score(st, model, row))

        try:
            require(native.NativeCausalLm is st.NativeCausalLm and file_hash(Path(native.__file__)) == binary,
                    "wrong installed extension")
            event("start", plan_sha256=pin, source_sha256=file_hash(Path(__file__)), extension_sha256=binary)
            for name, digest in MODEL_FILES.items():
                require(file_hash(snapshot / name) == digest, "wrong " + name)
            base = st.NativeCausalLm.from_gpt2((snapshot / "config.json").read_text(),
                                               st.SafeTensorArchive(snapshot / "model.safetensors"))
            base = base.with_readout_accumulator("f32").with_forward_readout_storage("original_packed")
            require(base.host_gelu_tanh == "portable_libm_tanh_f32.v1" and
                    base.host_attention_exp == "portable_libm_exp_f64.v1", "wrong host math")
            starts = {arm: base.with_damped_prefix_transport(
                SITE, json.dumps({**OPTIONS, "learnable_retention": arm == "learned"})) for arm in ARMS}
            initial = {a: m.geometry_artifact().to_json().encode() for a, m in starts.items()}
            checked_origins(initial)
            for arm, payload in initial.items():
                save(destination / f"initial-{arm}.json", payload)
            event("origins", base=base.base_model_identity, initial_retention=starts["fixed"].damped_prefix_transport_retention(SITE),
                  artifacts={k: m.geometry_artifact_id for k, m in starts.items()})
            by_key = {r["key"]: r for r in plan["data"]}
            readouts(base, "bare")
            readouts(starts["fixed"], "initial")
            for seed in ORDERS:
                models = starts.copy()
                opts = {a: st.NativeGeometryAdamW(m.geometry_artifact(), **ADAM) for a, m in models.items()}
                for step, key in enumerate(plan["orders"][str(seed)], 1):
                    row = by_key[key]
                    require(row["split"] == "train", "attempted to update on evaluation")
                    ids = row["ids"] + [row["gold_id"]]
                    labels = [-100] * (len(ids) - 1) + [row["gold_id"]]
                    first = None
                    for arm in (ARMS if step % 2 else ARMS[::-1]):
                        owner = f"{seed}/{arm}"
                        begin("update", plan["max_updates"], owner=owner, key=key)
                        m = models[arm]
                        gradient = m.geometry_loss_gradients(ids, [1, len(ids)], labels=labels)
                        require(gradient.target_tokens == 1 and gradient.geometry_artifact_id == m.geometry_artifact_id,
                                "unexpected supervision or gradient owner")
                        g = gradient.parameter_gradients()[SITE]
                        if step == 1:
                            if first is None:
                                first = (g, gradient.loss)
                            else:
                                require(first == (g, gradient.loss), "different first factual gradients")
                        new, opts[arm] = m.step_geometry_adamw(gradient, opts[arm], RATE, weight_decay=0.)
                        r = new.damped_prefix_transport_retention(SITE)
                        if arm == "fixed":
                            require(r == starts[arm].damped_prefix_transport_retention(SITE), "frozen retention changed")
                        require(opts[arm].revision == step and opts[arm].geometry_artifact_id == new.geometry_artifact_id,
                                "invalid update lineage")
                        event("update", owner=owner, step=step, key=key, loss=gradient.loss,
                              scalar_vjp=g["retention_logit"][0], retention=r, pre=m.geometry_artifact_id,
                              post=new.geometry_artifact_id)
                        models[arm] = new
                for arm, model in models.items():
                    art = model.geometry_artifact()
                    save(destination / f"{seed}-{arm}.json", art.to_json().encode())
                    event("checkpoint", owner=f"{seed}/{arm}", artifact_id=art.artifact_id,
                          retention=model.damped_prefix_transport_retention(SITE))
                    readouts(model, f"{seed}/{arm}")
            require(used == {"update": 144, "score": 128}, "incomplete pilot")
            foreign = sorted({"torch", "numpy", "transformers", "tokenizers"}.intersection(sys.modules))
            require(not foreign, "unexpected foreign ML runtime")
            seconds = time.monotonic() - start
            require(seconds <= WALL_SECONDS, "pilot deadline exceeded")
            event("complete", counts=dict(used), wall_seconds=seconds, foreign_ml=foreign)
        except BaseException as error:
            event("failure", counts=dict(used), error=repr(error))
            raise


def metrics(rows):
    return dict(nll=math.fsum(r["nll"] for r in rows) / len(rows),
                margin=math.fsum(r["margin"] for r in rows) / len(rows),
                correct=sum(r["margin"] > 0 for r in rows), ties=sum(r["margin"] == 0 for r in rows), n=len(rows))


def check_calls(events):
    counts, done = Counter(), Counter()
    pending = None
    for e in events:
        kind = e["kind"]
        if kind == "begin":
            require(pending is None and e["operation"] in ("score", "update"), "overlapping or unknown call")
            counts[e["operation"]] += 1
            require(e["index"] == counts[e["operation"]], "call index mismatch")
            pending = (e["operation"], e["owner"], e["key"])
        elif kind in ("score", "update"):
            require(pending == (kind, e["owner"], e["key"]), "unbound call result")
            done[kind] += 1
            pending = None
        else:
            require(pending is None and kind in ("start", "origins", "checkpoint", "complete"), "unexpected event")
    require(pending is None and done == counts == {"score": 128, "update": 144}, "wrong executed calls")


def audit(plan, pin, directory):
    log = directory / "events.jsonl"
    events = [json.loads(line) for line in log.read_bytes().splitlines()]
    require(events[0]["kind"] == "start" and events[0]["plan_sha256"] == pin, "wrong run")
    require(events[-1]["kind"] == "complete" and not any(e["kind"] == "failure" for e in events), "incomplete run")
    require(events[-1]["counts"] == {"update": 144, "score": 128}, "wrong completion counts")
    require(events[-1]["foreign_ml"] == [] and 0 <= events[-1]["wall_seconds"] <= WALL_SECONDS,
            "wrong execution scope")
    check_calls(events)
    evaluation = [r for r in plan["data"] if r["split"] == "eval"]
    owners = ["bare", "initial"] + [f"{s}/{a}" for s in ORDERS for a in ARMS]
    def group(kind, owner):
        return [e for e in events if e["kind"] == kind and e["owner"] == owner]
    scores, reports = {}, {}
    origins, = [e for e in events if e["kind"] == "origins"]
    initial = {a: (directory / f"initial-{a}.json").read_bytes() for a in ARMS}
    checked_origins(initial)
    require(all(origins["artifacts"][a] == "sha256:" + sha256(raw).hexdigest() for a, raw in initial.items()),
            "wrong initial artifacts")
    for owner in owners:
        data = group("score", owner)
        require([e["key"] for e in data] == [r["key"] for r in evaluation], "missing or reordered readouts")
        require(all(math.isfinite(e["nll"]) and e["nll"] >= 0 and math.isfinite(e["margin"]) and
                    1 <= e["gold_rank"] <= 50257 for e in data), "invalid measurement")
        scores[owner] = data
        reports[owner] = metrics(data)
    paired = []
    for seed in ORDERS:
        for arm in ARMS:
            owner = f"{seed}/{arm}"
            updates = group("update", owner)
            require([e["key"] for e in updates] == plan["orders"][str(seed)], "wrong training order")
            previous = origins["artifacts"][arm]
            for step, u in enumerate(updates, 1):
                require((u["step"], u["pre"]) == (step, previous), "broken update chain")
                require(arm != "fixed" or u["retention"] == origins["initial_retention"], "fixed retention drift")
                require(0 < u["retention"] < 1 and math.isfinite(u["loss"]) and math.isfinite(u["scalar_vjp"]),
                        "invalid training observation")
                previous = u["post"]
            check, = group("checkpoint", owner)
            require(check["artifact_id"] == previous == "sha256:" + file_hash(directory / f"{seed}-{arm}.json"),
                    "wrong endpoint bytes")
            require(check["retention"] == updates[-1]["retention"], "wrong endpoint retention")
            reports[owner]["retention"] = check["retention"]
        diff = [l["nll"] - f["nll"] for f, l in zip(scores[f"{seed}/fixed"], scores[f"{seed}/learned"])]
        pair = dict(order=seed, delta_nll=math.fsum(diff) / len(diff))
        for lane in ("earlier", "later"):
            values = [v for v, r in zip(diff, evaluation) if r["lane"] == lane]
            pair[lane + "_delta_nll"] = math.fsum(values) / len(values)
        paired.append(pair)
    deltas = [p["delta_nll"] for p in paired]
    decision = ("lower_in_all_orders" if max(deltas) < -NLL_FLOOR else
                "higher_in_all_orders" if min(deltas) > NLL_FLOOR else "mixed_or_subthreshold")
    return dict(schema="spiraltorch.damped_retention_pilot_result.v1", plan_sha256=pin, journal_sha256=file_hash(log),
                runner_sha256=events[0]["source_sha256"], extension_sha256=events[0]["extension_sha256"],
                base_model_identity=origins["base"], counts=events[-1]["counts"], endpoints=reports,
                learned_minus_fixed=paired, mean_delta_nll=math.fsum(deltas) / len(deltas), decision=decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    pre = sub.add_parser("prepare")
    pre.add_argument("snapshot", type=Path)
    pre.add_argument("plan", type=Path)
    go = sub.add_parser("run")
    verify = sub.add_parser("audit")
    for p in (go, verify):
        p.add_argument("plan", type=Path)
        p.add_argument("plan_sha256")
        p.add_argument("directory", type=Path)
    go.add_argument("snapshot", type=Path)
    go.add_argument("extension_sha256")
    args = parser.parse_args()
    if args.mode == "prepare":
        result = prepare(args.snapshot, args.plan)
    else:
        plan = load_plan(args.plan, args.plan_sha256)
        if args.mode == "run":
            run(args.snapshot, plan, args.plan_sha256, args.directory, args.extension_sha256)
        result = audit(plan, args.plan_sha256, args.directory)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""One matched next-token objective study. The audit path never imports the model."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cases import ARMS, BASE_ID, OPTIONS, RETENTION, canonical, file_hash, pilot, require, validate

PIN = "780de9ff7a60883aea5c454adba28691539317fb0583daec4f3e0c86dbc3ac37"
ORIGIN = "sha256:76ba1b93e25184d3db6f7fd8697b3a8adecd01db3df763172c9968ea8ff2d1e2"
THREADS = ("RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def plan():
    raw = (HERE / "plan.json").read_bytes()
    require(sha256(raw).hexdigest() == PIN, "wrong data or protocol")
    p = json.loads(raw)
    validate(p)
    return p


def schedule(p):
    held = [r["key"] for r in p["rows"] if r["split"] == "eval"]
    for owner in ("bare", "initial"):
        for key in held:
            yield "score", owner, key
    for seed, keys in p["orders"].items():
        for i, key in enumerate(keys):
            for arm in (list(ARMS) if i % 2 == 0 else list(ARMS)[::-1]):
                yield "update", f"{seed}/{arm}", key
        for arm in ARMS:
            for key in held:
                yield "score", f"{seed}/{arm}", key


def check_score(r, s):
    ids, gold = r["choices"], r["gold_index"]
    values = s["choice_logits"]
    require(len(values) == 2 and all(math.isfinite(v) for v in values), "invalid menu logits")
    margin = values[gold] - values[1-gold]
    within = max(-margin, 0.) + math.log1p(math.exp(-abs(margin)))
    require(s["gold_id"] == ids[gold] and s["gold_minus_best_rival"] == margin and
            s["menu_winner_id"] == ids[int(values[1] > values[0])] and
            s["target_tokens"] == s["contrasted_tokens"] == 1 and 0 <= s["greedy_id"] < 50257,
            "wrong target, winner or scored row")
    require(math.isclose(s["within_nll"], within, abs_tol=1e-12, rel_tol=0.) and
            math.isfinite(s["full_nll"]) and s["coverage_nll"] >= 0 and
            s["full_nll"] == s["within_nll"] + s["coverage_nll"], "invalid loss factorization")


def check_step(owner, u, prev, settings):
    arm = owner.split("/")[1]
    report, ray = u["objective"], u["ray"]
    require(report["mix"] == ARMS[arm] and report["target_tokens"] == report["contrasted_tokens"]
            == report["rival_ids"] == 1, "wrong optimization objective")
    expected = report["full_ce"] if arm == "full" else report["declared_ce"]
    require(math.isfinite(expected) and math.isclose(expected, report["loss"], rel_tol=1e-7, abs_tol=1e-8),
            "gradient loss differs from declared objective")
    g = ray["geometry"]
    require(ray["mode"] == "geometry" and ray["lora"] is None and ray["method"] == settings["method"] and
            g["trainable_values"] == 2*768 and g["origin_id"] == prev and g["result_id"] != prev and
            g["result_id"].startswith("sha256:") and u["retention"] == RETENTION, "geometry owner or mask changed")
    dist = settings["target_l2"]
    require(ray["requested_l2"] == dist and math.isclose(ray["realized_l2"], dist,
            rel_tol=settings["relative_distance_tolerance"]) and ray["gradient_l2"] > 0 and
            ray["gradient_dot_step"] < 0 and g["realized_l2"] == ray["realized_l2"],
            "unmatched or non-descent step")
    return g["result_id"]


def members(rows):
    return {r["key"]: r for r in rows}


def summarize(p, scores):
    held = [r for r in p["rows"] if r["split"] == "eval"]
    means = {}
    for owner, readings in scores.items():
        require(len(readings) == len(held), "incomplete endpoint")
        pairs = defaultdict(list)
        for r, s in zip(held, readings, strict=True):
            check_score(r, s)
            pairs[r["block"], r["swap"]].append(s["gold_minus_best_rival"])
        require(len(pairs) == 8 and all(len(ms) == 2 for ms in pairs.values()), "incomplete cue pairs")
        margins = [s["gold_minus_best_rival"] for s in readings]
        means[owner] = {k: math.fsum(s[k] for s in readings)/len(held)
                        for k in ("full_nll", "within_nll", "coverage_nll")}
        means[owner].update(strict_correct=sum(m > 0 for m in margins), ties=margins.count(0.),
                            both_correct=sum(min(ms) > 0 for ms in pairs.values()),
                            both_wrong=sum(max(ms) < 0 for ms in pairs.values()))
    paired = {}
    for seed in p["orders"]:
        full, within = (means[f"{seed}/{a}"] for a in ARMS)
        paired[seed] = {k: within[k] - full[k] for k in full}
    signal = all(v["within_nll"] < -p["floor_nats"] for v in paired.values())
    binding = all(v["both_correct"] >= 1 for v in paired.values())
    return dict(endpoints=means, within_minus_full=paired, mean_delta_within_nll=math.fsum(
                v["within_nll"] for v in paired.values())/len(paired),
                lower_conditional_loss_in_every_order=signal, better_query_binding_in_every_order=binding)


def checkpoint(directory, owner):
    return directory / (owner.replace("/", "-") + ".json")


def audit(p, journal, artifacts=None):
    events = iter(json.loads(line) for line in journal.read_bytes().splitlines())
    start, origin = next(events), next(events)
    require(start["kind"] == "start" and start["plan"] == PIN and all(start["threads"].get(t) == "1" for t in THREADS)
            and origin == dict(kind="origin", base=BASE_ID, geometry=ORIGIN, retention=RETENTION), "wrong origin")
    by_key, scores, pins, counts = members(p["rows"]), defaultdict(list), {}, Counter()
    for op, owner, key in schedule(p):
        counts[op] += 1
        call = dict(op=op, owner=owner, key=key, index=counts[op])
        require(next(events) == dict(kind="begin", **call), "missing or reordered call")
        result = next(events)
        require(all(result.get(k) == v for k, v in dict(kind="end", **call).items()), "unbound result")
        data = result["data"]
        if op == "update":
            pins[owner] = check_step(owner, data, pins.get(owner, ORIGIN), p["step"])
        else:
            expected = None if owner == "bare" else pins.get(owner, ORIGIN)
            require(data["artifact"] == expected, "scored a different model")
            check_score(by_key[key], data["report"])
            scores[owner].append(data["report"])
    end = next(events)
    require(end["kind"] == "complete" and end["counts"] == counts == {"score": 128, "update": 144} and
            0 <= end["seconds"] <= p["budgets"]["seconds"] and end["foreign_ml"] == [] and
            next(events, None) is None, "incomplete or additional calls")
    if artifacts is not None:
        for owner, digest in {"initial": ORIGIN, **pins}.items():
            require("sha256:" + file_hash(checkpoint(artifacts, owner)) == digest, "checkpoint mismatch")
    return dict(schema="spiraltorch.damped_menu_objective_result.v1", plan=PIN, journal=file_hash(journal),
                runner=start["runner"], extension=start["extension"], counts=dict(counts),
                checkpoints=pins, **summarize(p, scores))


def run(p, dest, snapshot, binary):
    import spiraltorch as st
    import spiraltorch.spiraltorch as native
    dest.mkdir(mode=0o700, exist_ok=False)
    tic, counts = time.monotonic(), Counter()
    with (dest / "events.jsonl").open("xb", buffering=0) as f:
        def event(kind, **kw):
            f.write(canonical(dict(kind=kind, **kw)) + b"\n")
        try:
            threads = {k: os.environ.get(k) for k in THREADS}
            require(set(threads.values()) == {"1"} and file_hash(Path(native.__file__)) == binary, "wrong runtime")
            event("start", plan=PIN, threads=threads, runner=file_hash(Path(__file__)), extension=binary)
            for name, digest in pilot.MODEL_FILES.items():
                require(file_hash(snapshot / name) == digest, "model asset mismatch")
            bare = st.NativeCausalLm.from_gpt2((snapshot / "config.json").read_text(),
                                               st.SafeTensorArchive(snapshot / "model.safetensors"))
            bare = bare.with_readout_accumulator("f32").with_forward_readout_storage("original_packed")
            require(bare.base_model_identity == BASE_ID and bare.host_gelu_tanh == "portable_libm_tanh_f32.v1"
                    and bare.host_attention_exp == "portable_libm_exp_f64.v1", "wrong decoder")
            init = bare.with_damped_prefix_transport(pilot.SITE, json.dumps(OPTIONS))
            retention = init.damped_prefix_transport_retention(pilot.SITE)
            require(init.geometry_artifact_id == ORIGIN and retention == RETENTION, "wrong fixed geometry")
            event("origin", base=BASE_ID, geometry=ORIGIN, retention=retention)
            pilot.save(checkpoint(dest, "initial"), init.geometry_artifact().to_json().encode())
            by_key, models, steps = members(p["rows"]), {"bare": bare, "initial": init}, Counter()
            for op, owner, key in schedule(p):
                require(time.monotonic()-tic < p["budgets"]["seconds"], "deadline before operation")
                counts[op] += 1
                require(counts[op] <= p["budgets"][op], "call limit")
                call = dict(op=op, owner=owner, key=key, index=counts[op])
                event("begin", **call)
                r, m = by_key[key], models.get(owner, init)
                if op == "update":
                    require(r["split"] == "train", "update on evaluation")
                    arm = owner.split("/")[1]
                    g = m.geometry_token_menu_gradients(r["ids"], r["choices"], gold_index=r["gold_index"], mix=ARMS[arm])
                    new, ray = m.step_adaptation_gradient_at_distance(g, mode="geometry", target_l2=p["step"]["target_l2"])
                    data = dict(objective=g.declared_rival_report(), ray=ray, retention=new.damped_prefix_transport_retention(pilot.SITE))
                    require(check_step(owner, data, m.geometry_artifact_id, p["step"]) == new.geometry_artifact_id, "wrong update")
                    models[owner] = new
                    steps[owner] += 1
                    if steps[owner] == 24:
                        pilot.save(checkpoint(dest, owner), new.geometry_artifact().to_json().encode())
                else:
                    require(r["split"] == "eval" and owner in models and ("/" not in owner or steps[owner] == 24),
                            "premature endpoint")
                    report = m.score_token_menu(r["ids"], r["choices"], gold_index=r["gold_index"])
                    check_score(r, report)
                    data = dict(artifact=m.geometry_artifact_id, report=report)
                event("end", **call, data=data)
            sec = time.monotonic()-tic
            foreign = sorted({"torch", "numpy", "transformers", "tokenizers", "mlx"}.intersection(sys.modules))
            require(not foreign and sec <= p["budgets"]["seconds"] and counts == {"score":128, "update":144}, "execution scope")
            event("complete", counts=dict(counts), seconds=sec, foreign_ml=foreign)
        except BaseException as error:
            event("failure", counts=dict(counts), error=repr(error))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="mode", required=True)
    live = cmds.add_parser("run")
    live.add_argument("destination", type=Path)
    live.add_argument("snapshot", type=Path)
    live.add_argument("extension_sha256")
    check = cmds.add_parser("audit")
    check.add_argument("journal", type=Path)
    check.add_argument("--artifacts", type=Path)
    check.add_argument("--expected", type=Path)
    args = parser.parse_args()
    p = plan()
    if args.mode == "run":
        run(p, args.destination, args.snapshot, args.extension_sha256)
        result = audit(p, args.destination / "events.jsonl", args.destination)
    else:
        result = audit(p, args.journal, args.artifacts)
        if args.expected:
            require(result == json.loads(args.expected.read_bytes()), "result differs from journal")
    print(json.dumps(result, indent=2, allow_nan=False))

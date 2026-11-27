"""Offline Python client for the registered study. Audit never imports SpiralTorch."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contract as c
from prepare import canonical, earlier, file_hash, pilot, PLAN_PIN, require
from study import THREADS

RESERVE = 4 * 1024**3
FOREIGN = {"torch", "numpy", "transformers", "tokenizers", "mlx"}


def sources():
    files = (HERE/"run.py", HERE/"contract.py", HERE/"prepare.py", HERE.parent/"objective/study.py",
             HERE.parent/"objective/cases.py", HERE.parent/"pilot.py")
    return {f.name: file_hash(f) for f in files}


def preflight(directory, pin):
    import spiraltorch as st
    import spiraltorch.spiraltorch as native

    model_type = getattr(st, "NativeCausalLm", None)
    missing = [m for m in c.METHODS.values() if not callable(getattr(model_type, m, None))]
    missing += [m for m in ("save_native_geometry", "restore_native_geometry") if not callable(getattr(st, m, None))]
    free = shutil.disk_usage(directory).free
    actual = file_hash(Path(native.__file__))
    return dict(ready=not missing and free >= RESERVE and actual == pin, missing=missing,
                free_bytes=free, required_bytes=RESERVE, extension=actual, extension_matches=actual == pin)


def filename(order, arm, step):
    return f"{order}-{arm}-{step:02}.json"


def roundtrip(st, base, model, path, arm, site, width, *, initial=False):
    identity = st.save_native_geometry(model, path)
    require(identity == model.geometry_artifact_id, "saved wrong model")
    restored = st.restore_native_geometry(base, path, expected_id=identity)
    raw = restored.geometry_artifact().to_json().encode()
    c.check_artifact(raw, identity, base.base_model_identity, arm, site, width, initial=initial)
    require(restored.geometry_artifact_id == identity and restored.damped_prefix_transport_retention(site)
            == earlier.RETENTION, "checkpoint changed after restore")
    return restored


def worker(dest, snapshot, pin, started):
    counts = Counter()
    with (dest / "events.jsonl").open("xb", buffering=0) as journal:
        def event(kind, **fields):
            journal.write(canonical(dict(kind=kind, **fields)) + b"\n")
        try:
            import spiraltorch as st
            from spiraltorch import native_session_io

            p = c.registered()
            threads = {k: os.environ.get(k) for k in THREADS}
            require(all(v == "1" for v in threads.values()), "not single-threaded")
            check = preflight(dest, pin)
            require(check["ready"] and not FOREIGN.intersection(sys.modules), "wrong execution environment: " + str(check))
            event("start", plan=PLAN_PIN, extension=pin, sources=sources(), threads=threads,
                  geometry_io=file_hash(Path(native_session_io.__file__)))
            for name, digest in p["model_files"].items():
                require(file_hash(snapshot/name) == digest, "unpinned model asset: " + name)
            base = st.NativeCausalLm.from_gpt2((snapshot/"config.json").read_text(encoding="utf-8"),
                                               st.SafeTensorArchive(snapshot/"model.safetensors"))
            base = base.with_readout_accumulator("f32").with_forward_readout_storage("original_packed")
            require(base.base_model_identity == p["base_model_identity"] and base.lora_artifact_id is None
                    and base.geometry_artifact_id is None and base.host_gelu_tanh == "portable_libm_tanh_f32.v1"
                    and base.host_attention_exp == "portable_libm_exp_f64.v1", "wrong decoder")
            exercise(st, base, p, dest, event, counts)
            elapsed = time.monotonic() - started
            require(counts == c.COUNTS and elapsed <= p["budgets"]["seconds"] and not FOREIGN.intersection(sys.modules),
                    "execution limits or runtime changed")
            event("complete", counts=dict(counts), seconds=elapsed, foreign_ml=[])
        except BaseException as err:
            event("failure", counts=dict(counts), error=repr(err))
            raise


def exercise(st, base, p, dest, event, counts):
    site, width = p["site"], p["controls"]["trainable_values"] // 2
    origins = {}
    for arm in c.ARMS:
        model = getattr(base, c.METHODS[arm])(site, json.dumps(p["options"]))
        origins[arm] = roundtrip(st, base, model, dest/filename("initial", arm, 0), arm, site, width, initial=True)
    ids = {arm: m.geometry_artifact_id for arm, m in origins.items()}
    require(len(set(ids.values())) == len(c.ARMS), "aliased transport origins")
    event("origins", ids=ids)
    rows = {r["key"]: r for r in p["rows"]}
    current, steps, reference = {}, Counter(), {}
    current_order = "initial"
    with (dest/"directions.f32le").open("xb", buffering=0) as raw:
        for op, order, arm, key in c.schedule(p):
            if order != current_order:
                current.clear()
                current_order = order
            row, who = rows[key], (order, arm)
            model = current.get(who, origins[arm])
            before = model.geometry_artifact_id
            require(row["split"] == ("eval" if op == "score" else "train"), "crossed data split")
            counts[op] += 1
            require(counts[op] <= c.COUNTS[op], "call budget exceeded")
            call = dict(op=op, order=order, arm=arm, key=key, number=counts[op], before=before)
            event("begin", **call)
            if op == "score":
                require(order == "initial" or steps[who] == len(p["orders"][order]), "premature endpoint")
                report = model.score_token_menu(row["ids"], row["choices"], gold_index=row["gold_index"])
                c.check_score(row, report)
                if order == "initial":
                    if arm == "uniform":
                        reference[key] = report
                    else:
                        require(report == reference.pop(key), "initial models are not functionally matched")
                result = dict(report=report)
            else:
                g = model.geometry_token_menu_gradients(row["ids"], row["choices"], gold_index=row["gold_index"],
                                                       mix=p["objective_mix"])
                require(g.geometry_artifact_id == before, "gradient belongs to another state")
                report = g.declared_rival_report()
                c.objective(report)
                if op == "direction":
                    blob = c.direction_bytes(g, site, width)
                    c.unit(blob, width)
                    raw.write(blob)
                    result = dict(objective=report, digest=sha256(blob).hexdigest())
                else:
                    new, ray = model.step_adaptation_gradient_at_distance(g, mode="geometry", target_l2=p["member_step_l2"])
                    after = new.geometry_artifact_id
                    c.check_ray(p, ray, before, after)
                    require(new.damped_prefix_transport_retention(site) == earlier.RETENTION, "retention moved")
                    steps[who] += 1
                    n = len(p["orders"][order])
                    if steps[who] in (n//2, n):
                        new = roundtrip(st, base, new, dest/filename(order, arm, steps[who]), arm, site, width)
                    current[who] = new
                    result = dict(objective=report, ray=ray, after=after, retention=earlier.RETENTION)
            event("end", **call, result=result)


def audit(dest, pin):
    return check_evidence(c.registered(), dest, pin, PLAN_PIN)


def check_evidence(p, dest, pin, plan_id):
    require(not (dest/"supervisor-stop.json").exists(), "supervisor stopped this attempt")
    rows = {r["key"]: r for r in p["rows"]}
    counts, steps, pins, vectors, scores = Counter(), Counter(), {}, defaultdict(list), defaultdict(list)
    width = p["controls"]["trainable_values"]//2

    def checkpoint(order, arm, step, pin):
        c.check_artifact((dest/filename(order, arm, step)).read_bytes(), pin, p["base_model_identity"],
                         arm, p["site"], width, initial=step == 0)

    attempt = json.loads((dest/"attempt.json").read_bytes())
    require(attempt["plan"] == plan_id and attempt["extension"] == pin, "wrong attempt claim")
    with (dest/"events.jsonl").open("rb") as stream, (dest/"directions.f32le").open("rb") as raw:
        events = (json.loads(line) for line in stream)
        start, origin = next(events), next(events)
        require(start["kind"] == "start" and start["plan"] == plan_id and start["extension"] == pin
                and start["sources"] == sources() and start["threads"] == dict.fromkeys(THREADS, "1"), "wrong study")
        ids = origin["ids"]
        require(origin["kind"] == "origins" and set(ids) == set(c.ARMS) and len(set(ids.values())) == 2,
                "origins missing or aliased")
        for arm in c.ARMS:
            checkpoint("initial", arm, 0, ids[arm])
        for op, order, arm, key in c.schedule(p):
            who = order, arm
            before = pins.get(who, ids[arm])
            counts[op] += 1
            call = dict(op=op, order=order, arm=arm, key=key, number=counts[op], before=before)
            require(next(events) == dict(kind="begin", **call), "missing, misbound or out-of-order call")
            end = next(events)
            data = end.pop("result")
            require(end == dict(kind="end", **call), "result does not match call")
            if op == "score":
                report = data["report"]
                c.check_score(rows[key], report)
                scores[who].append((rows[key], report))
                if order == "initial" and arm == "keyed":
                    require(report == scores[order, "uniform"][-1][1], "different initial reports")
            else:
                c.objective(data["objective"])
                if op == "direction":
                    blob = raw.read(2*width*4)
                    require(len(blob) == 2*width*4 and sha256(blob).hexdigest() == data["digest"], "wrong gradient bytes")
                    vectors[arm].append(c.unit(blob, width))
                else:
                    after = data["after"]
                    c.check_ray(p, data["ray"], before, after)
                    require(data["retention"] == earlier.RETENTION, "changed retention")
                    pins[who] = after
                    steps[who] += 1
                    n = len(p["orders"][order])
                    if steps[who] in (n//2, n):
                        checkpoint(order, arm, steps[who], after)
        end = next(events)
        require(end["kind"] == "complete" and end["counts"] == counts == c.COUNTS and end["foreign_ml"] == []
                and 0 <= end["seconds"] <= p["budgets"]["seconds"] and next(events, None) is None
                and not raw.read(1), "incomplete or additional work")
    return dict(plan=plan_id, extension=pin, journal=file_hash(dest/"events.jsonl"), counts=dict(counts),
                **c.decisions(p, {"/".join(k): c.metrics(v) for k, v in scores.items()},
                              {k: c.mean_unit_length(v) for k, v in vectors.items()}))


def claim_attempt(dest, plan_id, pin):
    require(not os.path.lexists(dest), "attempt directory already exists")
    raw = canonical(dict(plan=plan_id, extension=pin, name=dest.name)) + b"\n"
    claim = dest.parent/f".keyed-read-{plan_id}.attempt.json"
    # An exclusive claim spans different destination names under the same
    # study parent. Never remove it on failure, even if the worker never starts.
    with claim.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    dest.mkdir(mode=0o700, exist_ok=False)
    pilot.save(dest/"attempt.json", raw)


def run(dest, snapshot, pin):
    p = c.registered()
    os.environ.update(dict.fromkeys(THREADS, "1"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    check = preflight(dest.parent, pin)
    require(check["ready"], str(check))  # No attempt directory or model reads on failed preflight.
    claim_attempt(dest, PLAN_PIN, pin)
    started = time.monotonic()
    child = multiprocessing.get_context("spawn").Process(target=worker, args=(dest, snapshot, pin, started))
    child.start()
    try:
        while child.is_alive():
            require(time.monotonic() - started < p["budgets"]["seconds"], "wall-time limit")
            require(shutil.disk_usage(dest).free >= RESERVE, "free-space floor")
            child.join(0.25)
        require(child.exitcode == 0, "worker did not complete; keep first failure")
    except BaseException as err:
        if child.is_alive():
            child.kill()
        child.join()
        pilot.save(dest/"supervisor-stop.json", canonical(dict(error=repr(err), exitcode=child.exitcode)))
        raise
    return audit(dest, pin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    pre = modes.add_parser("preflight", help="read-only; never opens the model snapshot")
    pre.add_argument("directory", type=Path)
    live = modes.add_parser("run", help="one attempt in a new directory; never resume a failed study")
    live.add_argument("destination", type=Path)
    live.add_argument("snapshot", type=Path)
    check = modes.add_parser("audit", help="verify journal, checkpoint files and raw training gradients")
    check.add_argument("destination", type=Path)
    for cmd in (pre, live, check):
        cmd.add_argument("extension_sha256")
    args = parser.parse_args()
    if args.mode == "preflight":
        result = preflight(args.directory, args.extension_sha256)
    elif args.mode == "run":
        result = run(args.destination, args.snapshot, args.extension_sha256)
    else:
        result = audit(args.destination, args.extension_sha256)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.mode == "preflight" and not result["ready"]:
        sys.exit(1)

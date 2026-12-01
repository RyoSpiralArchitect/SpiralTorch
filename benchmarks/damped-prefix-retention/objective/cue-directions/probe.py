"""Fixed-source same-origin cue gradients. Only the run command imports SpiralTorch."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from controls import BASE_ID, BLOCKS, KINDS, MODES, ORIGIN, RETENTION, canonical, file_hash, pairs, pilot, require, study

PIN = "4709772c12ee66d4ada3164021e89552dab854a6f3cff67a76384e345614f415"
RAW = struct.Struct("<1537f")  # bias, gate (768 each), then the factual frozen-logit derivative.


def plan():
    path = HERE / "train.json"
    require(file_hash(path) == PIN, "unregistered training matrix")
    p = json.loads(path.read_bytes())
    require(len(p["rows"]) == len({r["key"] for r in p["rows"]}) == 24 and
            all(r["split"] == "train" and r["key"].startswith("train/") for r in p["rows"]) and
            p["comparisons"] == list(map(list, pairs())) and p["modes"] == list(MODES) and p["controls"] == KINDS,
            "wrong splits or controls")
    return p


def calls(p):
    for row in p["rows"]:
        for mode in MODES:
            yield row["key"] + "/" + mode, row, row["gold_index"] ^ (mode == "counter"), float(mode != "full")


def near(a, b):
    return math.isclose(a, b, abs_tol=3e-13, rel_tol=3e-13)


def checked_gradient(p, key, row, gold, mix, rec):
    r = rec["objective"]
    require((rec["gold"], rec["rival"]) == (row["choices"][gold], row["choices"][1-gold]) and
            r["mix"] == mix and r["target_tokens"] == r["contrasted_tokens"] == r["rival_ids"] == 1,
            "wrong menu arguments or native objective")
    margin = r["mean_target_minus_declared_rival"]
    within = max(-margin, 0.) + math.log1p(math.exp(-abs(margin)))
    require(near(r["declared_ce"], within) and math.isclose(r["loss"], r["declared_ce"] if mix else r["full_ce"],
            rel_tol=1e-7, abs_tol=1e-7) and 0 < rec["trainable_l2"] < math.inf and
            len(rec["raw_sha256"]) == 64, "wrong loss, norm or raw digest")
    if key in p["anchors"]:
        a = p["anchors"][key]
        require(r == a["objective"] and near(rec["trainable_l2"], a["norm"]), "previous first-step anchor mismatch")


def checked_pair(report, left, right):
    require(report["base_model_identity"] == BASE_ID and report["geometry_artifact_id"] == ORIGIN and
            report["lora_artifact_id"] is None and report["readout_accumulator"] == "f32" and
            tuple(report["parameters"]) == (pilot.SITE,) and set(report["parameters"][pilot.SITE]) == set(BLOCKS),
            "different geometry, readout or trainability mask")
    blocks = report["parameters"][pilot.SITE]
    t = report["total"]
    require(all(near(v, r["trainable_l2"]) for v,r in zip(report["gradient_l2"], (left,right), strict=True))
            and t["elements"] == 1536 and all(b["elements"] == 768 for b in blocks.values()) and
            all(near(u, 1.) for u in t["unit_l2"]), "different gradient owners or norms")
    for b in [t, *blocks.values()]:
        a, z = b["unit_l2"]
        value = b["mean_unit_l2"]
        require(all(math.isfinite(x) and 0 <= x <= 1+1e-12 for x in (a,z,value)), "unbounded direction")
        require(((a*z == 0 and b["cosine"] is None) or (a*z > 0 and -1 <= b["cosine"] <= 1)) and
                ((a+z == 0 and b["retained_fraction"] is None) or
                 (a+z > 0 and near(2*value/(a+z), b["retained_fraction"]))), "invalid block statistic")
        if b["cosine"] is not None:
            require(near(4*value*value, a*a+z*z+2*a*z*b["cosine"]), "inconsistent dot and surviving motion")
    require(near(t["mean_unit_l2"], math.hypot(*(b["mean_unit_l2"] for b in blocks.values()))) and
            all(near(1., math.hypot(*(b["unit_l2"][i] for b in blocks.values()))) for i in (0,1)),
            "placement contributions do not reconstruct the whole")


def raw_check_pair(r, x, y):
    # Independent coordinate-wise readback. No reconstruction of small residuals from a rounded cosine.
    left, right = x[:1536], y[:1536]
    norms = [math.sqrt(math.fsum(v*v for v in arr)) for arr in (left,right)]
    a, b = ([v/n for v in arr] for arr,n in zip((left,right), norms))
    for name, selected in [(None, slice(None)), ("bias", slice(768)), ("gate", slice(768,None))]:
        l, z = a[selected], b[selected]
        lu, ru = (math.sqrt(math.fsum(v*v for v in col)) for col in (l,z))
        mean = math.sqrt(math.fsum(((i+j)*.5)**2 for i,j in zip(l,z)))
        measured = r["total"] if name is None else r["parameters"][pilot.SITE][name]
        require(near(lu, measured["unit_l2"][0]) and near(ru, measured["unit_l2"][1]) and
                near(mean, measured["mean_unit_l2"]), "raw coordinates contradict reported movement")
        if lu and ru:
            require(near(math.fsum(i*j for i,j in zip(l,z))/(lu*ru), measured["cosine"]), "wrong cosine")


def summarize(p, groups):
    summaries = {}
    for kind, rs in groups.items():
        require(len(rs) == p["controls"][kind], "missing control")
        def stats(bs):
            residual = [b["mean_unit_l2"] for b in bs]
            nonzero = [b["cosine"] for b in bs if b["cosine"] is not None]
            kept = [b["retained_fraction"] for b in bs if b["retained_fraction"] is not None]
            return dict(min=min(residual), max=max(residual), median=median(residual),
                        median_cosine=median(nonzero) if nonzero else None,
                        median_retained_fraction=median(kept) if kept else None)
        total2 = math.fsum(r["total"]["mean_unit_l2"]**2 for r in rs)
        d = dict(pairs=len(rs), total=stats([r["total"] for r in rs]), parameters={})
        for name in BLOCKS:
            bs = [r["parameters"][pilot.SITE][name] for r in rs]
            d["parameters"][name] = dict(**stats(bs), pooled_surviving_square_share=(
                math.fsum(b["mean_unit_l2"]**2 for b in bs)/total2 if total2 else None))
        summaries[kind] = d
    target = summaries["opposing_query"]
    share = target["parameters"]["gate"]["pooled_surviving_square_share"]
    return dict(controls=summaries, same_prompt_calibration=summaries["same_prompt"]["total"]["max"] <= p["same_prompt_ceiling"],
                all_opposing_query_pairs_small=target["total"]["max"] < p["opposing_query_ceiling"],
                gate_majority_of_residual=share > p["gate_squared_share_floor"] if share is not None else None)


def audit(p, log, raw=None):
    es = iter(json.loads(line) for line in log.read_bytes().splitlines())
    start, origin = next(es), next(es)
    require(start["kind"] == "start" and start["plan"] == PIN and origin == dict(kind="origin", base=BASE_ID,
            geometry=ORIGIN, retention=RETENTION), "unbound start")
    measured, coords, groups = {}, {}, defaultdict(list)
    buf = raw.read_bytes() if raw is not None else None
    if buf is not None:
        require(len(buf) == RAW.size*p["max_gradients"], "wrong raw byte count")
    for i, (key, row, gold, mix) in enumerate(calls(p)):
        require(next(es) == dict(kind="begin", key=key, index=i+1), "wrong gradient call")
        e = next(es)
        require(e["kind"] == "gradient" and e["key"] == key and e["index"] == i+1, "wrong gradient result")
        checked_gradient(p, key, row, gold, mix, e)
        if buf is not None:
            chunk = buf[RAW.size*i:RAW.size*(i+1)]
            require(sha256(chunk).hexdigest() == e["raw_sha256"], "different saved gradient")
            coords[key] = RAW.unpack(chunk)
            require(near(e["trainable_l2"], math.sqrt(math.fsum(x*x for x in coords[key][:1536]))), "wrong stored norm")
        measured[key] = e
    for k, a, b in p["comparisons"]:
        e = next(es)
        require((e["kind"],e["control"],e["left"],e["right"]) == ("pair", k, a, b), "wrong pair")
        r = e["report"]
        checked_pair(r, measured[a], measured[b])
        if buf is not None:
            raw_check_pair(r, coords[a], coords[b])
        groups[k].append(r)
    end = next(es)
    require(end["kind"] == "complete" and end["gradients"] == len(measured) == 72 and end["pairs"] == 84 and
            end["updates"] == end["heldout_calls"] == 0 and 0 <= end["seconds"] <= p["max_seconds"] and
            end["foreign_ml"] == [] and next(es, None) is None, "incomplete or out-of-scope run")
    if buf is not None:
        require(sha256(buf).hexdigest() == end["raw_sha256"], "wrong full raw digest")
    return dict(schema="spiraltorch.same_origin_cue_result.v1", plan=PIN, runner=start["runner"], extension=start["extension"],
                journal=file_hash(log), raw_sha256=end["raw_sha256"], gradients=72, pairs=84, updates=0,
                heldout_calls=0, previous_first_steps_checked=len(p["anchors"]), **summarize(p, groups))


def run(p, dest, snapshot, adapter, binary):
    import spiraltorch as st
    import spiraltorch.spiraltorch as native
    dest.mkdir(mode=0o700, exist_ok=False)
    start, n, j = time.monotonic(), 0, 0
    with (dest/"events.jsonl").open("xb", buffering=0) as f, (dest/"gradients.f32le").open("xb", buffering=0) as data:
        def event(kind, **kw):
            f.write(canonical(dict(kind=kind, **kw)) + b"\n")
        def time_left():
            require(time.monotonic()-start < p["max_seconds"], "deadline before operation")
        try:
            require(all(os.environ.get(t) == "1" for t in study.THREADS) and file_hash(Path(native.__file__)) == binary,
                    "wrong execution environment")
            event("start", plan=PIN, runner=file_hash(Path(__file__)), extension=binary)
            require(all(file_hash(snapshot/k) == v for k,v in p["model_files"].items()), "wrong model files")
            payload = adapter.read_bytes()
            require("sha256:" + sha256(payload).hexdigest() == ORIGIN, "wrong adapter bytes")
            base = st.NativeCausalLm.from_gpt2((snapshot/"config.json").read_text(), st.SafeTensorArchive(snapshot/"model.safetensors"))
            base = base.with_readout_accumulator("f32").with_forward_readout_storage("original_packed")
            require(base.base_model_identity == BASE_ID and base.host_gelu_tanh == "portable_libm_tanh_f32.v1" and
                    base.host_attention_exp == "portable_libm_exp_f64.v1", "wrong base or math")
            m = base.with_geometry(st.GeometryAdapterArtifact.from_json(payload.decode(), ORIGIN, BASE_ID))
            require(m.geometry_artifact_id == ORIGIN and m.damped_prefix_transport_retention(pilot.SITE) == RETENTION,
                    "wrong restored geometry")
            event("origin", base=BASE_ID, geometry=ORIGIN, retention=RETENTION)
            handles, records = {}, {}
            for key, row, gold, mix in calls(p):
                time_left()
                n += 1
                require(n <= p["max_gradients"] and row["split"] == "train", "unregistered gradient")
                event("begin", key=key, index=n)
                h = m.geometry_token_menu_gradients(row["ids"], row["choices"], gold_index=gold, mix=mix)
                require(h.geometry_artifact_id == ORIGIN and h.target_tokens == 1, "wrong gradient owner")
                params = h.parameter_gradients()[pilot.SITE]
                require(set(params) == {"bias","gate","retention_logit"} and
                        [len(params[k]) for k in (*BLOCKS, "retention_logit")] == [768,768,1], "wrong parameter layout")
                chunk = RAW.pack(*params["bias"], *params["gate"], *params["retention_logit"])
                data.write(chunk)
                norm = math.sqrt(math.fsum(x*x for x in RAW.unpack(chunk)[:1536]))
                rec = dict(gold=row["choices"][gold], rival=row["choices"][1-gold], objective=h.declared_rival_report(),
                           trainable_l2=norm, raw_sha256=sha256(chunk).hexdigest())
                event("gradient", key=key, index=n, **rec)
                checked_gradient(p, key, row, gold, mix, rec)
                handles[key], records[key] = h, rec
            for kind, a, b in p["comparisons"]:
                time_left()
                report = m.geometry_unit_pair_alignment(handles[a], handles[b])
                event("pair", control=kind, left=a, right=b, report=report)
                checked_pair(report, records[a], records[b])
                j += 1
            foreign = sorted({"torch","numpy","transformers","tokenizers","mlx"}.intersection(sys.modules))
            time_left()
            require(n == 72 and j == 84 and m.geometry_artifact_id == ORIGIN and not foreign, "scope or model changed")
            event("complete", gradients=n, pairs=j, updates=0, heldout_calls=0, seconds=time.monotonic()-start,
                  foreign_ml=foreign, raw_sha256=file_hash(dest/"gradients.f32le"))
        except BaseException as err:
            event("failure", gradients_begun=n, pairs_checked=j, error=repr(err))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("run")
    for name in ("directory","snapshot","adapter"):
        r.add_argument(name, type=Path)
    r.add_argument("extension_sha256")
    a = sub.add_parser("audit")
    a.add_argument("journal", type=Path)
    a.add_argument("--raw", type=Path)
    a.add_argument("--expected", type=Path)
    args, p = parser.parse_args(), plan()
    if args.mode == "run":
        run(p, args.directory, args.snapshot, args.adapter, args.extension_sha256)
        report = audit(p, args.directory/"events.jsonl", args.directory/"gradients.f32le")
    else:
        report = audit(p, args.journal, args.raw)
        if args.expected:
            require(report == json.loads(args.expected.read_bytes()), "stored results differ")
    print(json.dumps(report, indent=2, allow_nan=False))

"""Locate role sensitivity on the same training prefixes, without fitting a new cue."""

import argparse
import base64
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy
import shutil
from statistics import median
import struct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "benchmarks/damped-prefix-retention/keyed-read"
FIXTURE = HERE.parent / "bindings/st-wasm/tests/native_causal_lm_cache_fixture.json"
SITES = ("history", "residual", "normalized")
REFERENCE_ARITHMETIC = ("portable_libm_exp_f64.v1", "portable_libm_tanh_f32.v1")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def checked(path, digest):
    raw = path.read_bytes()
    require(sha(raw) == digest, f"unexpected bytes: {path.name}")
    return json.loads(raw)


def sources():
    plan = json.loads((ROOT / "role-site-plan.json").read_bytes())
    fixture = checked(FIXTURE, plan["fixture_sha256"])
    inputs = checked(ROOT / "role-margin-train.json", plan["training_extract_sha256"])
    saved = checked(ROOT / "role-margin-results.json", plan["history_results_sha256"])
    require(
        len(inputs["folds"]) == len(saved["folds"]) == plan["budget"]["folds"],
        "fold count",
    )
    return plan, fixture, list(zip(inputs["folds"], saved["folds"]))


def tied_embedding(fixture):
    config = json.loads(
        next(c["config"] for c in fixture["cases"] if c["name"] == "ordinary/plain")
    )
    raw = base64.b64decode(fixture["weights"], validate=True)
    start = 8 + struct.unpack_from("<Q", raw)[0]
    tensors = json.loads(raw[8:start])
    require(
        config.get("tie_word_embeddings", True) and "lm_head.weight" not in tensors,
        "offline bound requires this tiny tied-head fixture",
    )
    w = tensors["wte.weight"]
    n, width = config["vocab_size"], config["n_embd"]
    lo, hi = w["data_offsets"]
    require(
        w["dtype"] == "F32" and w["shape"] == [n, width] and hi - lo == n * width * 4,
        "unexpected embedding layout",
    )
    return list(struct.iter_unpack("<" + "f" * width, raw[start + lo : start + hi]))


def is_rounded_radius(values, radius):
    # Compare squared midpoints exactly instead of trusting version-specific hypot rounding.
    if not math.isfinite(radius) or radius < 0:
        return False
    squared = sum(Fraction(x) ** 2 for x in values)
    if not radius:
        return squared == 0  # Physical endpoints are f32, never subnormal in f64.
    bits = struct.unpack("<Q", struct.pack("<d", radius))[0]
    if bits == 0x7FEFFFFFFFFFFFFF:
        return False  # Unreachable for a hidden-width vector of finite f32s.

    def midpoint_square(neighbor):
        adjacent = struct.unpack("<d", struct.pack("<Q", neighbor))[0]
        return ((Fraction(radius) + Fraction(adjacent)) / 2) ** 2

    low, high = midpoint_square(bits - 1), midpoint_square(bits + 1)
    return low < squared < high or (bits % 2 == 0 and squared in (low, high))


def rows(src, fold):
    require(len(src["train"]) == len(fold["trials"]) == 36, "training frame count")
    require(is_rounded_radius(src["learned"], fold["radius"]), "radius mismatch")
    for frame, trial in zip(src["train"], fold["trials"]):
        require(sha(canonical(frame)) == trial["frame_id"], "frame mismatch")
        margins = [Fraction(a) - Fraction(b) for a, b in trial["scores"]["shared"]]
        weak = int(margins[1] < margins[0])
        require(
            weak == trial["weak"] and margins[weak] < 0, "not the original failing lane"
        )
        tokens = frame[2:] if weak == 0 else frame[2:][::-1]
        require(tokens == trial["proposal"]["tokens"], "wrong ordered token pair")
        yield frame[weak], tokens, trial, weak, -margins[weak]


def no_strict_crossing(radius, delta_w, deficit):
    return Fraction(radius) ** 2 * sum(x * x for x in delta_w) <= deficit**2


def offline(plan, fixture, folds):
    w = tied_embedding(fixture)
    by_fold = []
    for src, fold in folds:
        ruled_out = 0
        for _, (i, j), _, _, deficit in rows(src, fold):
            diff = [Fraction(a) - Fraction(b) for a, b in zip(w[i], w[j])]
            ruled_out += no_strict_crossing(fold["radius"], diff, deficit)
        by_fold.append(
            {"strict_crossing_ruled_out": ruled_out, "not_ruled_out": 36 - ruled_out}
        )
    return dict(
        schema="spiraltorch.role_site_head_bound.v1",
        folds=by_fold,
        pooled={k: sum(f[k] for f in by_fold) for k in by_fold[0]},
        training_pairs=plan["budget"]["training_pairs"],
        model_calls=0,
        test_prefixes=0,
        plan_sha256=sha((ROOT / "role-site-plan.json").read_bytes()),
    )


def disk_check(where):
    if shutil.disk_usage(where).free < 4 * 1024**3:
        raise OSError("below 4 GiB free; no further model calls")


def require_reference_arithmetic(model):
    # The recorded gradients are an exact replay target from the portable host build.
    actual = (model.host_attention_exp, model.host_gelu_tanh)
    require(
        actual == REFERENCE_ARITHMETIC,
        f"saved history requires arithmetic {REFERENCE_ARITHMETIC}; got {actual}",
    )


def native(plan, folds, output_dir, record):
    disk_check(output_dir)
    import spiraltorch as st

    require(
        hasattr(st.NativeCausalLmKeyedReadout, "role_cue_margin_gradient_at"),
        "the installed extension does not contain role-site pullbacks",
    )
    api = runpy.run_path(str(HERE / "learn_keyed_next_token_cue.py"))
    summaries, all_rows = [], []
    counts = dict.fromkeys(plan["budget"], 0)

    def summarize(records):
        return {
            site: dict(
                median_fraction_of_deficit=median(
                    r[site]["local_fraction"] for r in records
                ),
                learned_positive=sum(r[site]["learned_margin"] > 0 for r in records),
            )
            for site in SITES
        }

    for fold_no, (src, fold) in enumerate(folds):
        disk_check(output_dir)
        m = api["public_model"]().with_forward_readout_storage("original_packed")
        require_reference_arithmetic(m)
        require(
            (m.base_model_identity, m.geometry_artifact_id)
            == (src["base_id"], src["geometry_id"]),
            "wrong frozen model",
        )
        b, d = src["shared"], src["learned"]
        zero = [0.0] * len(d)
        batch = []
        counts["folds"] += 1
        for ids, (i, j), previous, weak, deficit in rows(src, fold):
            disk_check(output_dir)
            p = m.prepare_token_routed_readout(
                api["SITE"], ids, max_cache_values=256, **src["route"]
            )
            counts["prepared_weak_prefixes"] += 1
            counts["training_pairs"] += 1
            result = {"frame_id": previous["frame_id"]}
            for site in SITES:
                disk_check(output_dir)
                g = p.role_cue_margin_gradient_at(b, zero, i, j, 16, site=site)
                counts["site_margin_gradients"] += 1
                record(
                    dict(
                        fold=fold_no,
                        frame_id=previous["frame_id"],
                        site=site,
                        gradient=g,
                    )
                )
                require(
                    g["site"] == site
                    and g["tokens"] == [i, j]
                    and g["logits"] == previous["scores"]["shared"][weak]
                    and g["margin"] == -float(deficit),
                    "neutral origin mismatch",
                )
                if site == "history":
                    require(
                        g["role_gradient"] == previous["proposal"]["role_gradient"],
                        "saved history derivative mismatch",
                    )
                disk_check(output_dir)
                z = p.role_cue_logits_at(b, d, 16, site=site)
                counts["site_learned_forwards"] += 1
                selected = [z[i], z[j]]
                record(
                    dict(
                        fold=fold_no,
                        frame_id=previous["frame_id"],
                        site=site,
                        learned_logits=selected,
                    )
                )
                if site == "history":
                    require(
                        selected == previous["scores"]["learned"][weak],
                        "saved learned logits mismatch",
                    )
                result[site] = dict(
                    gradient=g,
                    learned_logits=selected,
                    learned_margin=z[i] - z[j],
                    local_fraction=fold["radius"]
                    * math.hypot(*g["role_gradient"])
                    / float(deficit),
                )
            batch.append(result)
        summaries.append(summarize(batch))
        all_rows.extend(batch)
    require(counts == plan["budget"], "unexpected model work")
    return dict(
        schema="spiraltorch.role_site_native_probe.v1",
        counts=counts,
        trials=all_rows,
        folds=summaries,
        pooled=summarize(all_rows),
        plan_sha256=sha((ROOT / "role-site-plan.json").read_bytes()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native", action="store_true", help="use a newly built native extension"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.native and not args.output:
        parser.error("--native requires a fresh --output path")
    plan, fixture, folds = sources()
    if args.native:
        journal_path = args.output.with_suffix(args.output.suffix + ".journal.jsonl")
        with args.output.open("xb") as dest, journal_path.open("xb") as journal:

            def record(event):
                journal.write(canonical(event) + b"\n")
                journal.flush()

            record(
                dict(
                    status="starting",
                    plan_sha256=sha((ROOT / "role-site-plan.json").read_bytes()),
                )
            )
            try:
                result = native(plan, folds, args.output.parent, record)
                dest.write(canonical(result) + b"\n")
                dest.flush()
            except Exception as exc:
                record(dict(status="stopped", error=str(exc), kind=type(exc).__name__))
                raise
            record(dict(status="complete", counts=result["counts"]))
    elif args.output:
        with args.output.open("xb") as dest:
            dest.write(canonical(offline(plan, fixture, folds)) + b"\n")
    else:
        print(json.dumps(offline(plan, fixture, folds), indent=2))

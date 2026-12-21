# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fit two temperatures to synthetic training prompts, then score archived reads."""

import argparse
import json
import math

import spiraltorch as st

from query_mass_distill import BATCH, VOCAB, compact, measure, pinned, restore, target_rows


def padded(rows):
    assert all(len(r) == 8 and all(map(math.isfinite, r)) for r in rows)
    return [v for r in rows for v in r + [0.0] * (VOCAB - 8)]


def fit(parent, prompts, schedule, pairs, targets):
    """No answer token is passed to the calibration objective."""
    count = len(prompts)
    assert count == len(targets) == 8192
    raw = []
    for i in range(0, count, BATCH):
        ids = [t for j in schedule[i:i+BATCH] for t in prompts[j]]
        z, _ = parent.forward(ids, [BATCH, 4], last_only=True)
        raw.extend(z)
    teacher = padded(targets)
    result = {"training_logits": compact(raw)}
    for arm, tied in (("tied", True), ("split", False)):
        scales = parent.fit_pair_scales(count, raw, teacher, pairs, tied=tied)
        assert not tied or scales[0] == scales[1]
        assert all(0 <= v <= 4 for v in scales)
        result[arm] = scales
    return result


def compare(metrics):
    c, a = metrics["conflict"], metrics["agree"]
    pooled = {k: (v["kl"] + a[k]["kl"]) / 2 for k, v in c.items()}
    fidelity = all(pooled["split"] < pooled[k] for k in ("parent", "tied", "distilled"))
    quality = all(
        c["split"]["nll"] < c[k]["nll"]
        and a["split"]["nll"] <= a[k]["nll"] + 1e-6
        and all(m["split"]["complete"] >= m[k]["complete"] for m in (c, a))
        for k in ("parent", "tied", "ce", "distilled")
    )
    gap = c["parent"]["nll"] - c["teacher"]["nll"]
    gain = c["parent"]["nll"] - c["split"]["nll"]
    return dict(pooled_kl=pooled, fidelity=fidelity, quality=quality,
                conflict_fraction=gain / gap if gap > 0 else None)


def score(parent, plan, group, student, fit):
    """Never run a decoder on the evaluation panels."""
    pairs = plan["maps"]["controlled"]
    assert pairs == fit["pairs"] and fit["parent"] == group["fits"][0]["id"]
    between, within = fit["split"]
    assert fit["tied"][0] == fit["tied"][1]
    scales = dict(split=fit["split"], tied=fit["tied"],
                  between_only=[between, 1.0], within_only=[1.0, within])
    metrics, outputs = {}, {}
    for panel in ("conflict", "agree"):
        rows = plan[panel]
        source = group[panel]
        labels = target_rows(plan, source, parent)
        assert len(labels) == len(rows) == 3072
        raw = padded(source["parent"])
        outputs[panel] = {}
        for name, scale in scales.items():
            assert len(scale) == 2 and all(0 <= v <= 4 for v in scale)
            z = parent.pair_scale_logits(len(rows), raw, pairs, *scale)
            outputs[panel][name] = compact(z)
        baselines = student[panel]["logits"]
        assert set(baselines) == {"ce", "distilled"}
        all_rows = dict(parent=source["parent"], teacher=labels, **baselines, **outputs[panel])
        metrics[panel] = {k: measure(rows, z, labels) for k, z in all_rows.items()}
        for k in ("parent", "ce", "distilled"):
            for name, value in metrics[panel][k].items():
                assert abs(value - student[panel]["metrics"][k][name]) < 1e-7
    return dict(metrics=metrics, logits=outputs, **compare(metrics))


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cross")
    parser.add_argument("cross_sha256")
    parser.add_argument("teachers")
    parser.add_argument("teachers_sha256")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit", action="store_true")
    mode.add_argument("--score", nargs=4, metavar=("SCALES", "SHA256", "PREVIOUS", "SHA256"))
    args = parser.parse_args()
    cross = pinned(args.cross, args.cross_sha256)
    teachers = pinned(args.teachers, args.teachers_sha256)
    assert teachers["source_sha256"] == args.cross_sha256
    assert teachers["schema"] == "st.query_mass_distill.fit.v1"
    plan = cross["plan"]
    assert plan["schema"] == "st.query_compass_cross.v1"
    archive = st.SafeTensorArchive.from_bytes(bytes(plan["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(plan["config"]), archive)
    source = dict(cross=args.cross_sha256, teachers=args.teachers_sha256)
    result = dict(schema="st.query_pair_scale.fit.v1", source=source, orders=[])
    if args.score:
        scales = pinned(*args.score[:2])
        previous = pinned(*args.score[2:])
        assert scales["schema"] == result["schema"] and scales["source"] == source
        assert previous["schema"] == "st.query_mass_distill.score.v1"
        assert previous["source_sha256"] == args.cross_sha256
        assert previous["fits_sha256"] == args.teachers_sha256
        assert len(scales["orders"]) == len(previous["orders"]) == 3
        result.update(schema="st.query_pair_scale.score.v1",
                      fit_sha256=args.score[1], previous_sha256=args.score[3])
    jobs = zip((17, 41, 97), plan["orders"], cross["groups"]["orders"],
               teachers["orders"], plan["parent_ids"], strict=True)
    for i, (seed, order, group, saved, pin) in enumerate(jobs):
        assert seed == order["seed"] == group["seed"] == saved["seed"]
        assert sorted(order["indices"]) == list(range(8192))
        anchor = group["fits"][0]
        assert pin == anchor["id"] == saved["parent"]
        parent = restore(model, anchor)
        pairs = plan["maps"]["controlled"]
        record = dict(seed=seed, parent=pin, pairs=pairs)
        if args.fit:
            prompts = [r[:4] for r in plan["train"]]
            record.update(fit(parent, prompts, order["indices"], pairs, saved["targets"]))
        else:
            student, fitted = previous["orders"][i], scales["orders"][i]
            assert seed == student["seed"] == fitted["seed"]
            record.update(score(parent, plan, group, student, fitted))
        assert parent.checkpoint_with_id() == (bytes(anchor["checkpoint"]), pin)
        result["orders"].append(record)
    if args.score:
        for name in ("fidelity", "quality"):
            result[name] = all(t[name] for t in result["orders"])
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()

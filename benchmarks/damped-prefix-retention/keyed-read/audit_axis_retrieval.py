"""Reconstruct the registered gates and an explicitly post-hoc role/bias diagnostic; no model."""

from collections import defaultdict
from itertools import combinations
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def checked_scores(rows, advertised):
    pairs = defaultdict(dict)
    for (seed, ids), s in rows:
        marker, *tail = ids
        roles = pairs[seed, marker // 2, tuple(tail)]
        if (
            marker % 2 in roles
            or not math.isfinite(s["nll"])
            or s["nll"] < 0
            or not math.isfinite(s["margin"])
        ):
            raise ValueError("invalid or duplicate scored role")
        roles[marker % 2] = s["margin"]
    if any(set(slot) != {0, 1} for slot in pairs.values()):
        raise ValueError("incomplete frame")
    margins = [(roles[0], roles[1]) for roles in pairs.values()]
    n = len(rows)
    summary = dict(
        n=n,
        pairs=len(pairs),
        top1=sum(s["top1"] for _, s in rows),
        mean_nll=math.fsum(s["nll"] for _, s in rows) / n,
        both_correct=sum(a > 0 and b > 0 for a, b in margins),
    )
    if summary != advertised:
        raise ValueError(
            ("per-prefix outcomes do not match summary", summary, advertised)
        )
    # a and b are *gold-over-foil* margins on opposite instructions.
    # In left-minus-right coordinates the two margins are a and -b.
    return dict(
        same_payload=sum((a > 0 > b) or (a < 0 < b) for a, b in margins),
        reversed_both=sum(a < 0 and b < 0 for a, b in margins),
        any_tie=sum(a == 0 or b == 0 for a, b in margins),
        mean_abs_role=math.fsum(abs(a + b) * 0.5 for a, b in margins) / len(pairs),
        mean_abs_common=math.fsum(abs(a - b) * 0.5 for a, b in margins) / len(pairs),
    )


def audit():
    def raw(name):
        return (ROOT / ("axis-retrieval-" + name + ".json")).read_bytes()

    plan, inputs, result = (
        json.loads(raw(name)) for name in ("plan", "inputs", "results")
    )

    def sha(b):
        return hashlib.sha256(b).hexdigest()

    wire = json.dumps(
        inputs["folds"], sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    if (
        sha(wire) != plan["input_id"]
        or plan["input_id"] != result["input_id"]
        or inputs["input_id"] != sha(wire)
        or sha(raw("plan")) != result["plan_sha256"]
        or plan["budget"] != result["counts"]
        or len(result["folds"]) != len(inputs["folds"])
    ):
        raise ValueError("plan, inputs or budget mismatch")
    pooled = defaultdict(list)
    gates = []
    for f, r in zip(inputs["folds"], result["folds"]):
        if f["seed"] != r["seed"]:
            raise ValueError("different trial")
        ids = sorted({x["ids"][0] for x in f["train"]})
        for arm in ("sham", "fitted"):
            fit = r["fits"][arm]
            cands = fit["candidates"]
            keys = [
                (c["route"]["positive_id"], c["route"]["negative_id"]) for c in cands
            ]
            if (
                fit["examples"] != len(f["train"])
                or fit["observed_ids"] != ids
                or keys != list(combinations(ids, 2))
                or any(
                    c["route"]["position"] != plan["position"]
                    or not math.isfinite(c["mean_gradient_l2"])
                    for c in cands
                )
                or max(cands, key=lambda c: c["mean_gradient_l2"])["route"]
                != fit["route"]
                or r["routes"][arm] != fit["route"]
            ):
                raise ValueError("unexpected anchor bank or winning route")
        for arm in plan["arms"]:
            scores = r["arms"][arm]["per_prefix"]
            if len(scores) != len(f["test"]):
                raise ValueError("incomplete scored inputs")
            groups = defaultdict(list)
            for row, s in zip(f["test"], scores):
                part = "unseen" if row["ids"][0] in f["held"] else "seen"
                groups[part].append(((f["seed"], row["ids"]), s))
            for part, rows in groups.items():
                checked_scores(rows, r["arms"][arm][part])
                pooled[arm, part].extend(rows)
        u = {a: v["unseen"] for a, v in r["arms"].items()}
        benefit = (
            u["fitted"]["mean_nll"] < u["neutral"]["mean_nll"]
            and u["fitted"]["both_correct"] > u["neutral"]["both_correct"]
        )
        choice = u["fitted"]["mean_nll"] < min(
            u[a]["mean_nll"] for a in ("fixed", "shared", "sham")
        )
        if (benefit, choice) != (r["benefit"], r["axis_choice"]):
            raise ValueError("incorrect fold gate")
        gates.append((benefit, choice))
    if (all(b for b, _ in gates), all(c for _, c in gates)) != (
        result["benefit_gate"],
        result["axis_choice_gate"],
    ):
        raise ValueError("incorrect overall gate")
    diagnostic = {}
    for (arm, part), rows in pooled.items():
        info = checked_scores(rows, result["arms"][arm][part])
        if part == "unseen":
            diagnostic[arm] = info
    return dict(
        schema="spiraltorch.fitted_axis_retrieval_audit.v1",
        input_sha256=sha(raw("inputs")),
        results_sha256=sha(raw("results")),
        unseen={a: result["arms"][a]["unseen"] for a in plan["arms"]},
        benefit_gate=result["benefit_gate"],
        axis_choice_gate=result["axis_choice_gate"],
        post_hoc_unseen_role_diagnostic=diagnostic,
        scope="Post-hoc margin decomposition uses saved scores only; no fresh observations.",
    )


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False))

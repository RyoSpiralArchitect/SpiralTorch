"""Replay the actual two-instruction response of the four stored history arms.

Rows are [gold, foil] in BOTH instructions. The half-sum of their signed
margins is the Rust paired rank coordinate; a fixed vocabulary gap cancels.
Allow every before/after logit its entire closed f32 rounding cell. This
tests final-logit rounding, not error accumulated inside the decoder.
"""

from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
import json
import math
from pathlib import Path
import runpy
import struct

ROOT = Path(__file__).resolve().parent
ARMS = ("shared", "learned", "mirror", "local")
SIGNS = ("up", "down", "not_distinguished")


def unpack(bits):
    return F(struct.unpack(">f", struct.pack(">I", bits))[0])


@lru_cache(maxsize=8192, typed=True)
def cell(x):
    if (
        type(x) not in (float, int)
        or not math.isfinite(x)
        or abs(x) > unpack(0x7F7FFFFF)
    ):
        raise ValueError("expected a stored finite f32 logit")
    bits = struct.unpack(">I", struct.pack(">f", abs(x)))[0]
    mag = unpack(bits)
    if mag != abs(x):
        raise ValueError("logit is not stored f32")
    if bits == 0:  # Treat signed zeros identically; include both midpoints.
        return F(0), -F(1, 2**150), F(1, 2**150)
    left = (unpack(bits - 1) + mag) / 2
    neighbor = unpack(bits + 1) if bits < 0x7F7FFFFF else F(2**128)
    right = (mag + neighbor) / 2
    return (mag, left, right) if x > 0 else (-mag, -right, -left)


def margin(row):
    gold, foil = row
    (g, gl, gh), (f, fl, fh) = cell(gold), cell(foil)
    return g - f, gl - fh, gh - fl


def response(before, after, weak):
    a, b = before
    c, d = after
    dl, dr = c[0] - a[0], d[0] - b[0]
    # Closed endpoints make an unresolved midpoint conservative even at ties.
    low = c[1] + d[1] - a[2] - b[2]
    high = c[2] + d[2] - a[1] - b[1]
    sign = "up" if low > 0 else "down" if high < 0 else "not_distinguished"
    move = (
        "both_up"
        if min(dl, dr) > 0
        else "both_down"
        if max(dl, dr) < 0
        else "trade"
        if dl * dr < 0
        else "includes_tie"
    )
    return dict(
        rank=(dl + dr) / 2,
        center=(dl - dr) / 2,
        rank_sign=sign,
        movement=move,
        weak_improved=(dl, dr)[weak] > 0,
        before_open=a[0] + b[0] > 0,
        after_open=c[0] + d[0] > 0,
        both_correct=min(c[0], d[0]) > 0,
    )


def counts(rows, key, options):
    c = Counter(r[key] for r in rows)
    return {name: c[name] for name in options}


def summarize(items):
    def one(rows):
        return dict(
            rank_change_beyond_output_rounding=counts(rows, "rank_sign", SIGNS),
            weak_improvements_by_rank_change=counts(
                (r for r in rows if r["weak_improved"]), "rank_sign", SIGNS
            ),
            observed_movements=counts(
                rows, "movement", ("both_up", "both_down", "trade", "includes_tie")
            ),
            pair_interval_opened=sum(
                not r["before_open"] and r["after_open"] for r in rows
            ),
            pair_interval_closed=sum(
                r["before_open"] and not r["after_open"] for r in rows
            ),
            both_correct=sum(r["both_correct"] for r in rows),
            mean_rank_change=float(sum(r["rank"] for r in rows) / len(rows)),
            mean_abs_rank_change=float(sum(abs(r["rank"]) for r in rows) / len(rows)),
            mean_abs_center_change=float(
                sum(abs(r["center"]) for r in rows) / len(rows)
            ),
        )

    return dict(
        frames=len(items), arms={arm: one([r[arm] for r in items]) for arm in ARMS}
    )


def audit():
    source = runpy.run_path(str(ROOT / "audit_normalized_role_order.py"))
    api, _, folds = source["verified_inputs"]()
    all_items = []
    by_fold = []
    for src, saved in folds:
        items = []
        for frame, (_, _, trial, weak, _) in zip(src["train"], api["rows"](src, saved)):
            left, right, i, j = frame
            if not (
                len(left) == len(right) == 8
                and left[1:] == right[1:]
                and left[0] % 2 == 0
                and right[0] == left[0] + 1
                and [left[2], left[5]] == [i, j]
                and i != j
            ):
                raise ValueError("not a matched marker-only instruction swap")
            scores = trial["scores"]
            if set(scores) != set(ARMS):
                raise ValueError("wrong recorded history arms")
            margins = {arm: tuple(map(margin, scores[arm])) for arm in ARMS}
            base = margins["shared"]
            items.append({arm: response(base, margins[arm], weak) for arm in ARMS})
        if len(items) != 36:
            raise ValueError("incomplete training fold")
        by_fold.append(summarize(items))
        all_items.extend(items)
    plan = json.loads((ROOT / "role-site-plan.json").read_bytes())
    return dict(
        schema="spiraltorch.recorded_role_response.v1",
        parent_plan_sha256=source["PLAN_SHA"],
        source_scores_sha256=plan["history_results_sha256"],
        site="history",
        folds=by_fold,
        pooled=summarize(all_items),
        new_model_calls=0,
        new_updates=0,
        test_prefixes=0,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False))

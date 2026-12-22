"""Can one positive scale explain two bias channels after two recorded AdamW updates?"""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import byte_corpus_gradient_clip as clip
import byte_corpus_optimizer as optimizer
import byte_corpus_study as study
from inspect_byte_embedding_support import read, require

REL = Fraction(1, 2**17)
FLOOR = Fraction(1, 2**124)
CELLS = 256
EDGES = {"block-output": "down.bias", "after-feed-add": "output.bias"}


def scalar(x):
    require(type(x) in (int, float) and math.isfinite(x), "expected a finite scalar")
    return Fraction(study.f32(x))


def pad(x, d):
    return (x[0] - d, x[1] + d)


def rounded(x):
    return pad(x, REL * max(map(abs, x)) + FLOOR)


def unround(x):
    return pad(x, (REL * max(map(abs, x)) + FLOOR) / (1 - REL))


def plus(x, y):
    return (x[0] + y[0], x[1] + y[1])


def times(k, x):
    return (k * x[0], k * x[1])  # All multipliers here are nonnegative.


def square(x):
    return (0 if x[0] <= 0 <= x[1] else min(t * t for t in x), max(t * t for t in x))


def upper(y):
    return (y + FLOOR) / (1 - REL)


def sqrt_upper(y):
    unit = 2**128
    k = math.isqrt((y.numerator * unit**2) // y.denominator)
    return Fraction(k + (k * k * y.denominator < y.numerator * unit**2), unit)


def merge(xs):
    out = []
    for lo, hi in sorted(xs):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(hi, out[-1][1]))
        else:
            out.append((lo, hi))
    return out


def possible_sums(first, second, beta1, beta2):
    """Enclose the scaled, already reduced bias gradient; do not select a root."""
    m, v, a, b = map(scalar, (first, second, beta1, beta2))
    require(
        v >= 0 and Fraction(1, 2) <= a < 1 and Fraction(1, 2) <= b < 1,
        "requires nonnegative variance and f32 betas in [0.5, 1)",
    )
    A, B = 1 - a, 1 - b  # Exact f32 complements in this range.

    # v2 = round(round(b*v1) + round(B*round(g2*g2))). Both terms are nonnegative.
    # Undo a square's rounded sum, product, and square, in that order.
    def cap(vmax):
        return sqrt_upper(upper(upper(upper(vmax)) / B))

    first_cap, second_cap = cap(upper(upper(v)) / b), cap(v)
    moment = unround((m, m))
    out = []
    for i in range(CELLS):
        g1 = tuple(first_cap * (2 * k - CELLS) / CELLS for k in (i, i + 1))
        old = rounded(times(a, rounded(rounded(times(A, g1)))))
        new = unround((moment[0] - old[1], moment[1] - old[0]))
        g2 = (max(-second_cap, new[0] / A), min(second_cap, new[1] / A))
        if g2[0] > g2[1]:
            continue
        v1 = rounded(rounded(times(B, rounded(square(g1)))))
        predicted = rounded(
            plus(rounded(times(b, v1)), rounded(times(B, rounded(square(g2)))))
        )
        if predicted[0] <= v <= predicted[1]:
            # Bound rounding through up to 12 multipliers in [0, 1]. This does
            # not invert their (unknown, potentially different per run) scales.
            edge = pad(g2, 64 * FLOOR)
            ends = [x / d for x in edge for d in (1 - 64 * REL, 1 + 64 * REL)]
            out.append((min(ends), max(ends)))
    require(out, "terminal words inconsistent with the assumed two-update recurrence")
    return merge(out)


def ratio_ranges(left, right):
    # Intersection of x.lo <= s*y.hi and s*y.lo <= x.hi, with s strictly positive.
    # None as upper endpoint means unbounded; a lower endpoint of zero is open.
    out = []
    for x in left:
        for y in right:
            lo, hi = Fraction(0), None
            for k, c in ((-y[1], -x[0]), (y[0], x[1])):
                if k > 0:
                    hi = c / k if hi is None else min(hi, c / k)
                elif k < 0:
                    lo = max(lo, c / k)
                elif c < 0:
                    break
            else:
                if hi is None or (hi > 0 and lo <= hi):
                    out.append((lo, hi))
    merged = []
    for lo, hi in sorted(out, key=lambda pair: pair[0]):
        if merged and (merged[-1][1] is None or lo <= merged[-1][1]):
            prev = merged[-1][1]
            merged[-1] = (
                merged[-1][0],
                None if hi is None or prev is None else max(prev, hi),
            )
        else:
            merged.append((lo, hi))
    return merged


def permits_common_scale(ranges):
    left, right = ranges
    i = j = 0
    while i < len(left) and j < len(right):
        a, u = left[i]
        c, d = right[j]
        if u is not None and u < c:
            i += 1
        elif d is not None and d < a:
            j += 1
        else:
            return True
    return False


def display(ranges):
    def outward(x, lower):
        y = float(x)
        wrong = Fraction(y) > x if lower else Fraction(y) < x
        return math.nextafter(y, -math.inf if lower else math.inf) if wrong else y

    return [
        [outward(lo, True), None if hi is None else outward(hi, False)]
        for lo, hi in ranges
    ]


def inspect(request, digest, left, right, case_index, block, edge, channels):
    version = {study.REQUEST_V9: 9, study.REQUEST_V10: 10}.get(request["schema"])
    require(
        version is not None
        and type(request["train_batches"]) is list
        and len(request["train_batches"]) == 2,
        "expected two updates in a v9/v10 request",
    )
    controls = optimizer.recipe(request)
    require(controls["kind"] == optimizer.ADAMW, "requires AdamW")
    clip.recipe(request)
    cases, cfg = request["cases"], request["config"]
    require(
        type(cases) is list
        and type(case_index) is int
        and 0 <= case_index < len(cases)
        and type(cfg["blocks"]) is list
        and type(block) is int
        and 0 <= block < len(cfg["blocks"])
        and edge in EDGES,
        "invalid case, block, or edge",
    )
    width, case = cfg["width"], cases[case_index]
    require(
        type(width) is int
        and width > 0
        and len(channels) == 2
        and all(type(i) is int and 0 <= i < width for i in channels)
        and channels[0] != channels[1],
        "expected two distinct in-range channels",
    )
    name = f"block.{block}.{EDGES[edge]}"
    matches = [i for i, p in enumerate(case["parameters"]) if p["name"] == name]
    require(len(matches) == 1, "missing or ambiguous bias owner")
    idx = matches[0]
    param = case["parameters"][idx]
    weight = case["parameters"][idx - 1] if idx > 0 else {}
    fan_in = cfg["hidden"] if edge == "block-output" else width
    require(
        type(fan_in) is int
        and fan_in > 0
        and weight.get("name") == name.removesuffix("bias") + "weight"
        and weight.get("shape") == [fan_in, width]
        and all(type(i) is int for i in weight["shape"]),
        "missing corresponding affine weight",
    )
    require(
        param["shape"] == [width]
        and type(param["shape"][0]) is int
        and type(param["values"]) is list
        and len(param["values"]) == width
        and not study.parameter_frozen(case, name),
        "expected an active channel bias",
    )
    arms = []
    for report in (left, right):
        require(
            report["schema"] == f"spiraltorch.byte_corpus.result.v{version}"
            and report["engine"] == "spiraltorch"
            and report["request_sha256"] == digest
            and len(report["cases"]) == len(cases),
            "foreign or incomplete report",
        )
        optimizer.metadata(request, report)
        clip.metadata(request, report)
        row = report["cases"][case_index]
        require(
            row["name"] == case["name"]
            and type(row["seed"]) is int
            and type(case["seed"]) is int
            and row["seed"] == case["seed"]
            and len(row["training"]) == 2
            and all(
                type(p["revision"]) is int and p["revision"] == i
                for i, p in enumerate(row["training"], 1)
            ),
            "case or update clock mismatch",
        )
        optimizer.validate_state(
            case, row["optimizer_state"], controls, 2, study.parameter_frozen
        )
        slot = row["optimizer_state"]["slots"][idx]
        arms.append(
            [
                possible_sums(
                    slot["first"][i],
                    slot["second"][i],
                    controls["beta1"],
                    controls["beta2"],
                )
                for i in channels
            ]
        )
    ranges = [ratio_ranges(x, y) for x, y in zip(*arms, strict=True)]
    return {
        "schema": "spiraltorch.byte_bias_scale.v1",
        "case_index": case_index,
        "block_index": block,
        "edge": edge,
        "channels": list(channels),
        "request_sha256": digest,
        "positive_scale_left_over_right_by_channel": list(map(display, ranges)),
        "ratio_target": "post_clip_reduced_bias_gradient",
        "decision_target": "reduced_bias_gradient",
        "exact_row_sum_decision": "unidentified",
        "decision": "not_excluded" if permits_common_scale(ranges) else "excluded",
        "scope": "Two-update, zero-initial-moment bound on reduced bias gradients. "
                 "Ratios include clipping. Positive per-run scales shared across "
                 "channels preserve common-scale existence, not the pre-clip ratio. "
                 "Not an exact row sum, per-token trace or resume verdict.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "left", "right"):
        p.add_argument(name, type=Path)
    p.add_argument("--case-index", type=int, required=True)
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--edge", choices=EDGES, required=True)
    p.add_argument("--channels", nargs=2, type=int, required=True)
    args = p.parse_args()
    try:
        req, sha = read(args.request)
        left, ls = read(args.left)
        right, rs = read(args.right)
        result = inspect(
            req, sha, left, right, args.case_index, args.block, args.edge, args.channels
        )
    except (
        AttributeError,
        IndexError,
        KeyError,
        OSError,
        OverflowError,
        RecursionError,
        TypeError,
        ValueError,
        struct.error,
    ) as exc:
        p.exit(2, f"invalid bias-scale comparison: {exc}\n")
    result["report_sha256"] = {"left": ls, "right": rs}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

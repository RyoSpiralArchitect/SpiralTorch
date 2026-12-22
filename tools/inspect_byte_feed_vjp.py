"""Inspect one saved feed-layer VJP, without importing a model or running a GPU."""

import argparse
import json
import math
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspect_byte_residual_rows import (
    counter, possible_forward, read_payload, require, validate_shape, word,
)

BEFORE = (
    "feed_bound_input",
    "normalized_input",
    "norm_gain",
    "norm_bias",
    "up_weight",
    "up_bias",
    "preactivation",
    "forward_guards",
)
AFTER = (
    "incoming_cotangent",
    "affine_delta",
    "weight_gradient",
    "bias_gradient",
    "backward_guards",
    "graph_vjp_guard",
)
F32 = struct.Struct(">f")
U32 = struct.Struct(">I")
MAX_PRODUCTS = 1_000_000


def phase(obj, names, lengths, *, optional=False):
    require(type(obj) is dict, "missing phase")
    status = obj.get("status")
    if status == "not_reached" and optional:
        require(set(obj) == {"status"}, "unexpected unavailable phase data")
        return None
    if status == "error":
        require(
            set(obj) == {"status", "error"} and type(obj["error"]) is str, "invalid phase error"
        )
        return None
    require(status == "read" and set(obj) == {"status", "words"}, "invalid phase status")
    data = obj["words"]
    require(type(data) is dict and set(data) == set(names), "phase coverage differs")
    for k, length in zip(names, lengths, strict=True):
        v = data[k]
        require(
            type(v) is list and len(v) == length and all(map(word, v)), "invalid word span: " + k
        )
    return data


def summarize(p, cell=None):
    require(
        type(p) is dict and p.get("schema") == "spiraltorch.byte_feed_vjp.v1",
        "requires a two-phase feed VJP; a forward capture has no observed delta",
    )
    require(
        p.get("diagnostic_only") is True
        and p.get("release_ready") is False
        and p.get("value_encoding") == "f32_raw_u32_bits",
        "diagnostic identity",
    )

    def sha(s):
        return type(s) is str and re.fullmatch("[a-f0-9]{64}", s) is not None

    require(
        sha(p.get("request_sha256"))
        and type(p.get("case")) is str
        and p["case"]
        and word(p.get("block"))
        and word(p.get("update"))
        and word(p.get("start_after_update"))
        and p["start_after_update"] < p["update"] <= 1024
        and counter(p.get("parameter_revision"))
        and "resume_checkpoint_json_sha256" in p,
        "incomplete study identity",
    )
    cp = p["resume_checkpoint_json_sha256"]
    require(sha(cp) or (cp is None and p["start_after_update"] == 0), "invalid start identity")
    g = p.get("graph")
    require(
        type(g) is dict
        and g.get("schema") == "spiraltorch.graph.normalized_linear_vjp.v1"
        and g.get("diagnostic_only") is True
        and g.get("release_ready") is False
        and g.get("value_encoding") == "f32_raw_u32_bits",
        "graph capture contract",
    )
    require(
        all(
            counter(g.get(k))
            for k in (
                "graph_input_generation",
                "graph_forward",
                "graph_revision",
                "graph_backwards_before",
            )
        ),
        "invalid graph identity",
    )
    # A resumed study restores the model revision, not the local graph clocks.
    prior = p["update"] - p["start_after_update"] - 1
    require(
        p["parameter_revision"] == str(p["update"] - 1)
        and g["graph_backwards_before"] == str(prior)
        and g["graph_revision"] == str(prior + 1)
        and g["graph_input_generation"] == g["graph_forward"]
        and possible_forward(
            p["start_after_update"], p["update"], cp is not None, int(g["graph_forward"])
        ),
        "graph clocks disagree with the selected update",
    )
    validate_shape(g.get("input_shape"))
    batch, time, w = g["input_shape"]
    h, stages = g.get("hidden"), g.get("stages")
    require(word(h) and h > 0 and word(stages) and stages in (3, 4), "unsupported study feed plan")
    rows = batch * time
    x, y, matrix, flags = rows * w, rows * h, w * h, stages + 4
    pre = (x, x, w, w, matrix, h, y, flags)
    post = (y, y, matrix, h, flags, 1)
    size = (sum(pre) + sum(post)) * 4
    require(
        word(g.get("planned_bytes")) and g["planned_bytes"] == size <= 1024**2,
        "invalid byte budget",
    )
    b = phase(g.get("before"), BEFORE, pre)
    a = phase(g.get("after"), AFTER, post, optional=True)
    submission = g.get("after_submission")
    require(
        submission in ("not_reached", "error", "copies_submitted")
        and g["after"]["status"]
        in {
            "not_reached": ("not_reached",),
            "error": ("error",),
            "copies_submitted": ("read", "error"),
        }[submission],
        "backward copy and read status differ",
    )
    submitted = size if submission == "copies_submitted" else sum(pre) * 4
    require(
        word(g.get("submitted_bytes")) and g["submitted_bytes"] == submitted,
        "invalid submitted bytes",
    )
    require("graph_backward" in g, "missing backward identity")
    vjp = g["graph_backward"]
    if g["after"]["status"] == "not_reached":
        require(vjp is None, "unreached backward has a submission")
    else:
        require(counter(vjp) and int(vjp) == int(g["graph_backwards_before"]) + 1, "unpaired VJP")
    if cell is not None:
        require(
            isinstance(cell, (tuple, list))
            and len(cell) == 2
            and all(map(word, cell))
            and cell[0] < w
            and cell[1] < h,
            "invalid selected cell",
        )
    result = {
        "case": p["case"],
        "update": p["update"],
        "block": p["block"],
        "request_sha256": p["request_sha256"],
        "parameter_revision": p["parameter_revision"],
        "input_shape": g["input_shape"],
        "hidden": h,
        "before_status": g["before"]["status"],
        "after_status": g["after"]["status"],
        "graph_backward": vjp,
        "planned_bytes": size,
        "submitted_bytes": submitted,
        "after_submission": submission,
        "cell": cell,
        "arithmetic": None,
        "normalized_vs_bias": None,
        "incoming_vs_delta": None,
        "release_ready": False,
    }

    def finite(data, guards):
        return (
            data is not None
            and not any(v for k in guards for v in data[k])
            and all(
                n & 0x7F800000 != 0x7F800000
                for k, span in data.items()
                if k not in guards
                for n in span
            )
        )

    good_b, good_a = (
        finite(b, ("forward_guards",)),
        finite(a, ("backward_guards", "graph_vjp_guard")),
    )
    result["nonzero_guard_words"] = {
        k: sum(v != 0 for v in group[k]) if group is not None else None
        for group, k in ((b, "forward_guards"), (a, "backward_guards"), (a, "graph_vjp_guard"))
    }

    def floats(values):
        return [F32.unpack(U32.pack(n))[0] for n in values]

    def differences(left, right):
        return {
            "words": len(left),
            "unequal_bits": sum(a != b for a, b in zip(left, right, strict=True)),
            "unequal_values": sum(a != b for a, b in zip(floats(left), floats(right), strict=True)),
        }

    if good_b:
        result["normalized_vs_bias"] = differences(b["normalized_input"], b["norm_bias"] * rows)
    if good_a:
        result["incoming_vs_delta"] = differences(a["incoming_cotangent"], a["affine_delta"])
    if not good_a or not good_b:
        result["status"] = "partial" if a is None or b is None else "guard_or_nonfinite"
        return result
    require(
        cell is not None or rows * matrix <= MAX_PRODUCTS,
        "all-cell reduction exceeds the inspection budget; select --cell I J",
    )
    norm, beta, delta, dw, db = map(
        floats,
        (
            b["normalized_input"],
            b["norm_bias"],
            a["affine_delta"],
            a["weight_gradient"],
            a["bias_gradient"],
        ),
    )
    ii, jj = (range(w), range(h)) if cell is None else ([cell[0]], [cell[1]])
    bias_gap = weight_gap = constant_gap = 0.0
    for j in jj:
        bias_gap = max(bias_gap, abs(db[j] - math.fsum(delta[j::h])))
        for i in ii:
            ref = math.fsum(norm[r * w + i] * delta[r * h + j] for r in range(rows))
            weight_gap = max(weight_gap, abs(dw[i * h + j] - ref))
            constant_gap = max(constant_gap, abs(dw[i * h + j] - beta[i] * db[j]))
    result.update(
        status="observed",
        arithmetic={
            "cells": len(ii) * len(jj),
            "output_columns": len(jj),
            "rows": rows,
            "max_abs_dw_minus_xt_delta": weight_gap,
            "max_abs_db_minus_sum_delta": bias_gap,
            "max_abs_dw_minus_beta_times_db": constant_gap,
            "reference": "binary64 fsum of observed finite f32 operands, not GPU rounding or an acceptance gate",
        },
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--expect-sha256")
    parser.add_argument("--cell", type=int, nargs=2, metavar=("INPUT", "OUTPUT"))
    args = parser.parse_args()
    try:
        digest, raw = read_payload(args.capture, args.expect_sha256)
        out = summarize(raw, args.cell)
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(2, str(error) + "\n")
    print(json.dumps({"input_sha256": digest, **out}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Compare terminal token-embedding AdamW moment words by input support, without running a model."""

import argparse
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import byte_corpus_gradient_clip as clip
import byte_corpus_optimizer as optimizer
import byte_corpus_study as study

MAX_INPUT = 64 * 1024**2
MAX_TOKEN_VISITS = 1024**2
GROUPS = ("unvisited", "first_only", "second_only", "both")
F32 = struct.Struct(">f")
POSITIVE_ZEROS = (bytes(4), bytes(4))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def support(request):
    documents, updates = request["train_documents"], request["train_batches"]
    batch, steps = (request["config"][k] for k in ("batch", "steps"))
    require(
        type(documents) is list and type(updates) is list and len(updates) == 2,
        "exactly two declared training updates required",
    )
    require(
        all(type(i) is int and i > 0 for i in (batch, steps))
        and 2 * batch * steps <= MAX_TOKEN_VISITS,
        "invalid or oversized input windows",
    )
    membership = [0] * 256
    for index, windows in enumerate(updates):
        require(type(windows) is list and len(windows) == batch, "batch size differs")
        for pair in windows:
            require(
                type(pair) is list
                and len(pair) == 2
                and all(type(i) is int and i >= 0 for i in pair),
                "invalid window index",
            )
            doc, start = pair
            require(
                doc < len(documents)
                and type(documents[doc]) is list
                and start + steps < len(documents[doc]),
                "window or next-byte target is out of range",
            )
            block = documents[doc][start : start + steps + 1]
            require(
                all(type(b) is int and 0 <= b < 256 for b in block),
                "window is not bytes",
            )
            for token in block[:-1]:
                membership[token] |= 1 << index
    return membership


def compare(request, request_sha, left, right, case_index):
    version = {study.REQUEST_V9: 9, study.REQUEST_V10: 10}.get(request["schema"])
    require(version is not None, "AdamW study v9 or v10 required")
    recipe = optimizer.recipe(request)
    require(
        recipe["kind"] == optimizer.ADAMW and optimizer.scalar(request["rate"]) > 0,
        "must be an active AdamW study",
    )
    clip.recipe(request)
    membership = support(request)
    cases, width = request["cases"], request["config"]["width"]
    require(
        type(case_index) is int
        and type(cases) is list
        and 0 <= case_index < len(cases),
        "case index out of range",
    )
    case = cases[case_index]
    require(
        type(width) is int
        and width > 0
        and type(case["parameters"]) is list
        and case["parameters"],
        "missing embedding layout",
    )
    table = case["parameters"][0]
    require(
        table["name"] == "token_embedding"
        and table["shape"] == [256, width]
        and all(type(d) is int for d in table["shape"])
        and type(table["values"]) is list
        and len(table["values"]) == 256 * width,
        "expected the byte embedding table in slot zero",
    )
    selected = []
    for report in (left, right):
        require(
            report["schema"] == f"spiraltorch.byte_corpus.result.v{version}"
            and report["engine"] == "spiraltorch"
            and report["request_sha256"] == request_sha,
            "expected a completed Rust report from the same original request",
        )
        optimizer.metadata(request, report)
        clip.metadata(request, report)
        require(len(report["cases"]) == len(cases), "case count differs")
        row = report["cases"][case_index]
        require(
            type(row["seed"]) is int
            and type(case["seed"]) is int
            and row["name"] == case["name"]
            and row["seed"] == case["seed"],
            "selected case identity differs",
        )
        require(
            len(row["training"]) == 2
            and all(
                type(point["revision"]) is int and point["revision"] == i
                for i, point in enumerate(row["training"], 1)
            ),
            "incomplete training cursor",
        )
        state = row["optimizer_state"]
        optimizer.validate_state(case, state, recipe, 2, study.parameter_frozen)
        selected.append(state["slots"][0])

    counts = {
        group: dict(
            rows=0,
            coordinates=0,
            different_first=0,
            different_second=0,
            different_either=0,
            opposite_nonzero_first=0,
        )
        for group in GROUPS
    }
    unused = [0, 0]
    for token, mask in enumerate(membership):
        counter = counts[GROUPS[mask]]
        counter["rows"] += 1
        counter["coordinates"] += width
        for i in range(token * width, (token + 1) * width):
            a, b = [
                (F32.pack(slot["first"][i]), F32.pack(slot["second"][i]))
                for slot in selected
            ]
            counter["different_first"] += a[0] != b[0]
            counter["different_second"] += a[1] != b[1]
            counter["different_either"] += a != b
            if a[0] != b[0]:
                first_left, first_right = (F32.unpack(w)[0] for w in (a[0], b[0]))
                counter["opposite_nonzero_first"] += (
                    first_left < 0 < first_right or first_right < 0 < first_left
                )
            if not mask:
                for arm, pair in enumerate((a, b)):
                    unused[arm] += pair != POSITIVE_ZEROS
    return {
        "schema": "spiraltorch.byte_embedding_support_comparison.v1",
        "case_index": case_index,
        "request_sha256": request_sha,
        "token_rows": counts,
        "unvisited_not_positive_zero": {"left": unused[0], "right": unused[1]},
        "scope": "Terminal moment words by input membership, not reconstructed gradients or a resume verdict.",
    }


def read(path):
    with path.open("rb") as stream:
        raw = stream.read(MAX_INPUT + 1)
    require(0 < len(raw) <= MAX_INPUT, "input is empty or exceeds 64 MiB")
    return study.decode_json(raw), study.digest(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "left", "right"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--case-index", required=True, type=int)
    args = parser.parse_args()
    try:
        req, request_sha = read(args.request)
        left, left_sha = read(args.left)
        right, right_sha = read(args.right)
        result = compare(req, request_sha, left, right, args.case_index)
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        OverflowError,
        OSError,
        RecursionError,
    ) as exc:
        parser.exit(2, f"invalid byte study or report: {exc}\n")
    result["report_sha256"] = {"left": left_sha, "right": right_sha}
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

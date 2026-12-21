"""Keep a byte-study forward observation together; inspect saved bytes without a runtime."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inspect_byte_residual_rows import (
    ACCEPTED_EDGES,
    EDGES,
    GRAPH,
    MAX_EDGE_BYTES,
    counter,
    decode_payload,
    possible_forward,
    read_bytes,
    read_payload,
    require,
    summarize,
    word,
)


SCHEMA = "spiraltorch.byte_forward_files.v1"
SEGMENT = "spiraltorch.byte_accepted_residual_segment.v1"
KINDS = {
    "spiraltorch.byte_forward_graph_diagnostic.v1": GRAPH,
    "spiraltorch.byte_residual_edge_observation.v1": EDGES,
    "spiraltorch.byte_accepted_residual_edge_observation.v1": ACCEPTED_EDGES,
    SEGMENT: ACCEPTED_EDGES,
}
MAX_OUTCOME = 64 * 1024**2


def _sha(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _forward(outcome):
    return (
        type(outcome) is dict and type(outcome.get("schema")) is str and outcome["schema"] in KINDS
    )


def save_observation(observed, directory):
    """Use the same immutable observation for every file. Never run or retry a study."""
    root = Path(directory)
    root.mkdir(mode=0o700)

    def save(name, text):
        raw = text.encode("utf-8")
        with (root / name).open("xb") as stream:
            stream.write(raw)
        return hashlib.sha256(raw).hexdigest()

    files = {"run-outcome.json": save("run-outcome.json", observed.run_outcome_json)}
    report = observed.report_json
    if report is not None:
        files["report.json"] = save("report.json", report)
    # Older observations have no checkpoint getter. Keep all available host
    # outputs even if the diagnostic reader subsequently hits its size limit.
    checkpoint = getattr(observed, "checkpoint", None)
    if checkpoint is not None:
        files["checkpoint.json"] = save("checkpoint.json", checkpoint.to_json())
    outcome = decode_payload(
        read_bytes(root / "run-outcome.json", files["run-outcome.json"], MAX_OUTCOME)[1]
    )
    require(_forward(outcome), "not a forward observation")
    if outcome["schema"] == SEGMENT:
        digest = files.get("checkpoint.json")
        require(
            (digest is not None) == (outcome.get("status") == "completed")
            and "output_checkpoint_json_sha256" in outcome
            and outcome["output_checkpoint_json_sha256"] == digest,
            "output checkpoint differs from the segment",
        )
    else:
        require(checkpoint is None, "unexpected checkpoint on non-segment observation")
    require(
        outcome.get("capture_status") == "copies_submitted",
        "no diagnostic copy submitted",
    )
    try:
        raw = observed.read_diagnostic_json()
    except RuntimeError:
        save("read-error.txt", "diagnostic read failed; do not retry\n")
        raise
    files["capture.json"] = save("capture.json", raw)
    # The final file binds the original bytes, not parsed and re-encoded floats.
    return save(
        "observation.json",
        json.dumps({"schema": SCHEMA, "files": files}, sort_keys=True),
    )


def _loss_bits(ce, kind="accepted"):
    require(type(ce) in (int, float), f"missing {kind} loss")
    require(ce >= 0, f"invalid {kind} loss")
    try:
        return int.from_bytes(struct.pack(">f", ce), "big")
    except (OverflowError, struct.error) as exc:
        raise ValueError(f"invalid {kind} loss") from exc


def _selected_case(outcome, raw, report_bytes, step):
    if outcome.get("status") == "error":
        require(
            outcome.get("all_cases_completed") is False
            and "report" not in outcome
            and report_bytes is None
            and type(outcome.get("error")) is str,
            "inconsistent failed study",
        )
        return None
    report = outcome.get("report")
    require(
        outcome.get("status") == "completed"
        and outcome.get("all_cases_completed") is True
        and type(report) is dict
        and report_bytes is not None
        and report.get("request_sha256") == outcome["request_sha256"],
        "inconsistent completed study",
    )
    # Both getters use compact serde_json. Check the single report member as
    # emitted, not Python equality (which would equate -0.0, 0 and False).
    key = b'"report":'
    require(
        raw.count(key) == 1
        and key + report_bytes in raw
        and type(decode_payload(report_bytes)) is dict,
        "report bytes differ",
    )
    cases = report.get("cases")
    require(
        type(cases) is list and all(type(case) is dict for case in cases),
        "invalid cases",
    )
    matches = [i for i, case in enumerate(cases) if case.get("name") == outcome["case"]]
    require(len(matches) == 1, "missing or ambiguous case")
    training = cases[matches[0]].get("training")
    require(type(training) is list and len(training) >= step, "missing selected update")
    point = training[step - 1]
    require(
        type(point) is dict and word(point.get("revision")) and point["revision"] == step,
        "wrong training revision",
    )
    if "accepted_ce_f32_bits" in outcome:
        require(
            _loss_bits(point.get("ce")) == outcome["accepted_ce_f32_bits"],
            "report and accepted loss differ",
        )
    return matches[0]


def _match_validation(case_index, saved, reported, stop, total):
    require(
        type(saved) is list and type(reported) is list and len(saved) == len(reported) > 0,
        "checkpoint validation length differs or is empty",
    )
    revisions = []
    batches = None
    for left, right in zip(saved, reported):
        require(
            type(left) is dict and type(right) is dict,
            "invalid validation point",
        )
        rev = left.get("revision")
        require(
            word(rev)
            and word(right.get("revision"))
            and right["revision"] == rev
            and rev <= stop
            and (rev > revisions[-1] if revisions else rev == 0),
            "invalid or inconsistent validation revision",
        )
        revisions.append(rev)
        a, b = left.get("batch_losses"), right.get("batch_losses")
        require(
            type(a) is list
            and type(b) is list
            and 1 <= len(a) == len(b) <= 128
            and (batches is None or len(a) == batches),
            "invalid or inconsistent validation batch count",
        )
        batches = len(a)
        for index, (x, y) in enumerate(zip(a, b)):
            require(
                _loss_bits(x, "validation") == _loss_bits(y, "validation"),
                f"checkpoint validation loss differs at case {case_index}, "
                f"revision {rev}, batch {index}",
            )
    # A pause between evaluation boundaries does not run an extra evaluation.
    require(stop < total or revisions[-1] == total, "missing final validation")
    # The final evaluation is mandatory even off cadence. Match the rest to
    # one legal ByteCorpusStudy interval without allocating from the cursor.
    regular = revisions[:-1] if stop == total else revisions
    last = stop - int(stop == total)
    require(
        any(
            len(regular) == 1 + last // interval
            and all(rev == k * interval for k, rev in enumerate(regular))
            for interval in range(1, 65)
        ),
        "impossible validation schedule",
    )
    return revisions, batches


def _segment(outcome, files, load, step, submitted):
    fields = ("stop_after", "total_updates", "output_checkpoint_json_sha256")
    if outcome["schema"] != SEGMENT:
        require(
            "checkpoint.json" not in files and not any(k in outcome for k in fields),
            "unexpected segment checkpoint or cursor",
        )
        return {}
    require(all(k in outcome for k in fields), "missing segment metadata")
    meta = {k: outcome[k] for k in fields}
    stop, total = meta["stop_after"], meta["total_updates"]
    digest = meta["output_checkpoint_json_sha256"]
    require(word(stop) and word(total) and step <= stop <= total <= 1024, "invalid segment cursor")
    if outcome["status"] == "error":
        require(
            digest is None and "checkpoint.json" not in files,
            "checkpoint on failed segment",
        )
        return meta
    require(
        _sha(digest) and files.get("checkpoint.json") == digest,
        "wrong output checkpoint digest",
    )
    saved = decode_payload(load("checkpoint.json"))
    report = outcome["report"]
    require(
        type(saved) is dict
        and saved.get("request_sha256") == outcome["request_sha256"]
        and word(saved.get("completed_updates"))
        and saved["completed_updates"] == stop
        and type(saved.get("cases")) is list
        and len(saved["cases"]) == len(report["cases"]),
        "checkpoint does not match the segment",
    )
    kind = "result" if stop == total else "partial"
    version = re.fullmatch(
        r"spiraltorch\.byte_corpus\.checkpoint\.(v[1-9][0-9]*)(?:\.direct_f32\.v1)?",
        str(saved.get("schema")),
    )
    require(
        version and report.get("schema") == f"spiraltorch.byte_corpus.{kind}.{version[1]}",
        "wrong segment report or checkpoint schema",
    )
    # The checkpoint uses compact f32 decimals; the report can spell the same
    # values as f64. Compare the words, not the printed digits or Python floats.
    validation_layout = None
    for case_index, (case, row) in enumerate(zip(saved["cases"], report["cases"])):
        require(
            type(case) is dict
            and type(case.get("name")) is str
            and case["name"] == row.get("name"),
            "checkpoint case order differs",
        )
        a, b = case.get("training"), row.get("training")
        require(
            type(a) is list and type(b) is list and len(a) == len(b) == stop,
            "wrong training history length",
        )
        for rev, (x, y) in enumerate(zip(a, b), 1):
            require(
                all(
                    type(p) is dict and word(p.get("revision")) and p["revision"] == rev
                    for p in (x, y)
                )
                and _loss_bits(x.get("ce")) == _loss_bits(y.get("ce")),
                "checkpoint training history differs",
            )
        layout = _match_validation(
            case_index, case.get("validation"), row.get("validation"), stop, total
        )
        require(
            validation_layout is None or validation_layout == layout,
            "validation schedule or batch count differs across cases",
        )
        validation_layout = layout
    _check_validation_clock(outcome, step, submitted, validation_layout)
    return meta


def _check_validation_clock(outcome, step, submitted, validation_layout):
    revisions, batches = validation_layout
    start = outcome["start_after_update"]
    # A restored model skips the initial validation, including a zero-cursor
    # restore. The selected training forward precedes its own evaluation.
    initial = int(outcome["resume_checkpoint_json_sha256"] is None)
    evaluations = initial + sum(start < rev < step for rev in revisions)
    require(
        submitted == str(step - start + batches * evaluations),
        "capture forward clock differs from validation history",
    )


def _check_graph_clock(outcome, index, step, submitted):
    start = outcome["start_after_update"]
    restored = outcome["resume_checkpoint_json_sha256"] is not None
    require(
        counter(submitted)
        and step <= 1024
        and possible_forward(start, step, restored, int(submitted)),
        "graph clocks cannot match the selected study update",
    )
    if index is not None:
        # A completed report carries the actual schedule. There is no separate
        # checkpoint here; validate its structure before deriving the clock.
        cases = outcome["report"]["cases"]
        total = len(cases[index]["training"])
        require(total <= 1024, "invalid completed training length")
        layout = None
        for i, case in enumerate(cases):
            training = case.get("training")
            require(type(training) is list and len(training) == total, "training length differs")
            points = case.get("validation")
            actual = _match_validation(i, points, points, total, total)
            require(layout is None or layout == actual, "validation schedule differs across cases")
            layout = actual
        _check_validation_clock(outcome, step, submitted, layout)


def inspect_observation(directory, expected_sha256, **options):
    """Verify an external receipt pin before joining a capture to its selected update."""
    require(_sha(expected_sha256), "expected observation SHA-256")
    root = Path(directory)
    receipt = decode_payload(read_bytes(root / "observation.json", expected_sha256, 1024)[1])
    require(
        type(receipt) is dict and receipt.get("schema") == SCHEMA,
        "wrong receipt schema",
    )
    files = receipt.get("files")
    mandatory = {"run-outcome.json", "capture.json"}
    require(
        type(files) is dict
        and set(files)
        in (
            mandatory,
            mandatory | {"report.json"},
            mandatory | {"report.json", "checkpoint.json"},
        )
        and all(map(_sha, files.values())),
        "invalid observation file list",
    )

    def load(name):
        return read_bytes(root / name, files[name], MAX_OUTCOME)[1]

    raw = load("run-outcome.json")
    outcome = decode_payload(raw)
    require(
        _forward(outcome)
        and outcome.get("capture_status") == "copies_submitted"
        and outcome.get("release_ready") is False,
        "not a submitted forward diagnostic",
    )
    accepted = KINDS[outcome["schema"]] == ACCEPTED_EDGES
    if accepted:
        require(
            outcome.get("boundary") == "after_accepted_update_before_evaluation"
            and "requested_before_update" not in outcome
            and word(outcome.get("accepted_ce_f32_bits")),
            "invalid post-acceptance boundary",
        )
        step_key = "selected_update"
    else:
        require(
            outcome.get("boundary") == "after_forward_and_loss_submission_before_backward"
            and "selected_update" not in outcome
            and "accepted_ce_f32_bits" not in outcome,
            "invalid pre-backward boundary",
        )
        step_key = "requested_before_update"
    start = outcome.get("start_after_update")
    step = outcome.get(step_key)
    checkpoint = outcome.get("resume_checkpoint_json_sha256")
    require(
        _sha(outcome.get("request_sha256"))
        and type(outcome.get("case")) is str
        and outcome["case"]
        and word(start)
        and word(step)
        and start < step
        and "resume_checkpoint_json_sha256" in outcome
        and (_sha(checkpoint) or (checkpoint is None and start == 0))
        and outcome.get("resume_checkpoint_hash_encoding") == "ByteCorpusStudyCheckpoint::to_json",
        "invalid study origin or selection",
    )
    index = _selected_case(
        outcome, raw, load("report.json") if "report.json" in files else None, step
    )
    _, capture = read_payload(root / "capture.json", files["capture.json"])
    require(
        type(capture) is dict and capture.get("schema") == KINDS[outcome["schema"]],
        "wrong capture kind",
    )
    segment = _segment(outcome, files, load, step, capture.get("submitted_forward"))
    if accepted:
        require(
            capture.get("accepted_ce_f32_bits") == outcome["accepted_ce_f32_bits"],
            "capture and accepted loss differ",
        )
    if capture["schema"] in (EDGES, ACCEPTED_EDGES):
        require(
            word(outcome.get("selected_block"))
            and capture.get("block") == outcome["selected_block"],
            "wrong selected block",
        )
        # A study supports at most four blocks. A raw decoder capture alone
        # need not have this bound, so enforce it only at the study boundary.
        block = outcome["selected_block"]
        require(
            block < 4 and (block != 3 or capture.get("successor") == "head"),
            "impossible study block or successor",
        )
        # A segment has already been checked against its exact (possibly
        # partial) checkpoint, not a completed study schedule.
        if outcome["schema"] != SEGMENT or outcome["status"] == "error":
            _check_graph_clock(outcome, index, step, capture.get("submitted_forward"))
    budget = outcome.get("max_capture_bytes")
    limit = 64 * 1024**2 if capture["schema"] == GRAPH else MAX_EDGE_BYTES
    require(
        word(budget)
        and word(capture.get("captured_bytes"))
        and 0 < capture["captured_bytes"] <= budget <= limit,
        "invalid capture budget",
    )
    # Even a post-receipt copy describes the training forward's weights,
    # not the new optimizer revision or a graph-local counter.
    require(
        capture.get("parameter_revision") == str(step - 1),
        "wrong pre-update model revision",
    )
    cross_graph = ("check_graph_copies", "check_graph_residuals", "residual_contrasts", "skip_constraints")
    if capture["schema"] == GRAPH and (
        any(options.get(key) for key in cross_graph) or options.get("head_layer_norm_epsilon") is not None
    ):
        # A study rebinds each graph once per local update. Validation adds
        # forwards but neither backwards nor parameter bindings.
        local = step - start
        submitted = capture.get("submitted_forward")
        _check_graph_clock(outcome, index, step, submitted)
        require(type(capture.get("graphs")) is list, "missing graph diagnostics")
        for entry in capture["graphs"]:
            require(type(entry) is dict and type(entry.get("diagnostic")) is dict,
                    "invalid graph diagnostic")
            graph = entry["diagnostic"]
            require(
                graph.get("submitted_forward") == graph.get("input_generation") == submitted
                and graph.get("submitted_backwards_at_capture") == str(local - 1)
                and graph.get("parameter_revision") == str(local),
                "graph clocks differ from the selected study update",
            )
    result = summarize(capture, **options)
    result["input_sha256"] = files["capture.json"]
    result["observation"] = {
        "sha256": expected_sha256,
        "request_sha256": outcome["request_sha256"],
        "case": outcome["case"],
        "case_index": index,
        "status": outcome["status"],
        "start_after_update": start,
        "resume_checkpoint_json_sha256": checkpoint,
        step_key: step,
        "boundary": outcome["boundary"],
        **segment,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--expect-sha256", required=True, help="separately retained observation digest"
    )
    parser.add_argument("--block", type=int)
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--position", type=int, default=0)
    parser.add_argument(
        "--head-layer-norm",
        type=float,
        metavar="EPS",
        help="assume LayerNorm then Linear; compare --position to all normalized inputs "
        "in --batch using the pinned head (reference only, not kernel equivalence)",
    )
    parser.add_argument(
        "--check-residual-adds",
        action="store_true",
        help="check residual sums and bindings over --batch in a pinned edge capture",
    )
    parser.add_argument(
        "--check-graph-copies",
        action="store_true",
        help="check pre-to-QKV and shared geometry input copies across all blocks of --batch",
    )
    parser.add_argument(
        "--residual-contrasts",
        action="store_true",
        help="compare skips at the selected row, with and without a common channel shift",
    )
    parser.add_argument(
        "--skip-constraints",
        action="store_true",
        help="test whether the selected row requires, permits or excludes a zero bypass",
    )
    parser.add_argument(
        "--check-graph-residuals",
        action="store_true",
        help="compare hypothetical skips against the successor's input (full graph only)",
    )
    parser.add_argument(
        "--check-attention-values",
        action="store_true",
        help="compare the output projection input to the causal prefix of V (graph captures only)",
    )
    args = parser.parse_args()
    try:
        result = inspect_observation(
            args.directory,
            args.expect_sha256,
            block=args.block,
            batch=args.batch,
            position=args.position,
            head_layer_norm_epsilon=args.head_layer_norm,
            check_residual_adds=args.check_residual_adds,
            check_attention_values=args.check_attention_values,
            check_graph_copies=args.check_graph_copies,
            check_graph_residuals=args.check_graph_residuals,
            residual_contrasts=args.residual_contrasts,
            skip_constraints=args.skip_constraints,
        )
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(2, f"invalid observation: {error}\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

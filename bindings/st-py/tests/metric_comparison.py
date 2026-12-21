"""Run or rescore the synthetic query-policy comparisons without mixing attempts."""

import base64
from functools import partial
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess

TOL = 1e-5


def comparison_args(parser, source):
    parser.add_argument("--wasm", type=Path, action="append", default=[])
    io = parser.add_mutually_exclusive_group()
    io.add_argument("--record", type=Path, help="save raw outputs in a new directory")
    io.add_argument(
        "--replay", type=Path, help="only rescore saved outputs, no model or Node"
    )
    args = parser.parse_args()
    if args.plan and (args.record or args.replay or args.wasm):
        parser.error("--plan does not run or replay a comparison")
    if args.replay and args.wasm:
        parser.error("--replay uses only recorded peers, not --wasm")
    args.compare = partial(
        compare, study=Path(source).name, record=args.record, replay=args.replay
    )
    return args


def error(left, right):
    if len(left) != len(right):
        raise ValueError("different observation lengths")
    if not all(map(math.isfinite, left + right)):
        raise ValueError("nonfinite observation")
    return max(abs(a - b) for a, b in zip(left, right))


def _encode(value):
    # Plan order can affect training. Do not sort keys.
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def _decode(data):
    def unique(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError("duplicate observation or metadata key")
        return result

    value = json.loads(data, object_pairs_hook=unique)
    _encode(value)  # Reject NaN, infinity and overflowing JSON exponents.
    return value


def _write(path, data):
    with path.open("xb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def _load(directory, header):
    encoded = (directory / "manifest.json").read_bytes()
    if (
        sha256(encoded).hexdigest()
        != (directory / "manifest.sha256").read_text().strip()
    ):
        raise ValueError("damaged comparison manifest")
    manifest = _decode(encoded)
    run = (directory / "run.json").read_bytes()
    if sha256(run).hexdigest() != manifest["run_sha256"]:
        raise ValueError("damaged comparison plan")
    count = _decode(run)["wasm_count"]
    if (
        type(count) is not int
        or count < 0
        or run != _encode(dict(header, wasm_count=count))
    ):
        raise ValueError("study, plan or weights differ from recording")
    hashes = manifest["outputs"]
    complete = len(hashes) == count + 1
    status = manifest["status"]
    if (
        status not in ("passed", "failed", "error")
        or len(hashes) > count + 1
        or (not complete and status != "error")
    ):
        raise ValueError("inconsistent comparison manifest")
    outputs = []
    for index, digest in enumerate(hashes):
        role = "native" if not index else f"wasm-{index - 1}"
        data = (directory / f"{role}.json").read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"damaged {role} output")
        outputs.append(data)
    if not outputs:
        raise ValueError("no native observations to rescore")
    return outputs, dict(
        original_status=status,
        stage=manifest["stage"],
        complete=complete,
        expected_wasm=count,
    )


def _peer(p, archive, path, script):
    peer = Path(__file__).resolve().parents[2] / "st-wasm/tests" / script
    inputs = {k: v for k, v in p.items() if k != "answers"}
    inputs["weights"] = base64.b64encode(archive).decode()
    return subprocess.run(
        ["node", str(peer), str(path.resolve())],
        input=_encode(inputs),
        stdout=subprocess.PIPE,
        check=True,
        timeout=60,
    ).stdout


def _delta(results, other):
    if results.keys() != other.keys() or any(
        row.keys() != other[mode].keys() for mode, row in results.items()
    ):
        raise ValueError("different comparison arms or observation fields")
    return max(
        error(row[key], other[mode][key])
        for mode, row in results.items()
        for key in row
    )


def compare(
    p, archive, paths, train, summarize, script, *, study=None, record=None, replay=None
):
    if replay and (record or paths):
        raise ValueError("replay cannot run peers or write a recording")
    header = dict(
        version=1,
        study=study,
        script=script,
        plan=p,
        weights_sha256=sha256(archive).hexdigest(),
    )
    hashes = []

    def save(role, data):
        if record:
            _write(record / f"{role}.json", data)
            hashes.append(sha256(data).hexdigest())

    if record:
        run = _encode(dict(header, wasm_count=len(paths)))
        record.mkdir(mode=0o700)
        _write(record / "run.json", run)
    if replay:
        outputs, receipt = _load(replay, header)

    stage = "native"
    status = "error"
    try:
        if replay:
            results = _decode(outputs[0])
        else:
            results = train(p, archive)
            if record:
                # Preserve even non-finite observations before rejecting them.
                raw = json.dumps(results).encode()
                save("native", raw)
                _decode(raw)
        stage = "native-score"
        report = dict(plan=p, native=summarize(p, results), wasm=[])
        passed = report["native"]["passed"]
        peers = outputs[1:] if replay else paths
        for i, peer in enumerate(peers):
            role = stage = f"wasm-{i}"
            if replay:
                raw = peer
            else:
                try:
                    raw = _peer(p, archive, peer, script)
                except (
                    subprocess.CalledProcessError,
                    subprocess.TimeoutExpired,
                ) as exc:
                    if record and exc.stdout is not None:
                        _write(record / f"{role}.partial", exc.stdout)
                    raise
                save(role, raw)
            stage = f"{role}-score"
            other = _decode(raw)
            delta = _delta(results, other)
            observed = summarize(p, other)
            report["wasm"].append(dict(max_error=delta, **observed))
            passed &= observed["passed"] and delta <= TOL
        if replay:
            report["replay"] = dict(receipt, rescored_passed=passed)
            passed = passed and receipt["original_status"] == "passed"
        stage = "report"
        print(json.dumps(dict(passed=passed, **report), allow_nan=False))
        status = "passed" if passed else "failed"
    finally:
        if record:
            manifest = dict(
                status=status,
                stage=stage,
                run_sha256=sha256(run).hexdigest(),
                outputs=hashes,
            )
            encoded = _encode(manifest)
            _write(record / "manifest.json", encoded)
            _write(
                record / "manifest.sha256", sha256(encoded).hexdigest().encode() + b"\n"
            )
    if not passed:
        raise SystemExit(1)

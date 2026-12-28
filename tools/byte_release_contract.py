"""Fixed release matrix and an append-only, two-candidate attempt ledger."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import byte_release_artifacts as artifacts
import byte_release_long_resume as long_resume
import byte_release_schedule as schedule

INITIAL_VERSION = "0.4.34"
DECISION = f"spiraltorch.byte_release.{INITIAL_VERSION}.v1"
# Only a reviewed implementation repair can pin (unused version, PR, prior digest).
# Never set this from a CLI argument or the candidate's own manifest.
REVIEWED_REPAIR = None
SCHEMA = "spiraltorch.byte_release.admission.v2"
STUDY = "bindings/st-py/tests/test_nn_byte_study.py"
DECODER = "bindings/st-py/tests/test_nn_byte_decoder.py"
LONG = "bindings/st-py/tests/test_nn_byte_release_qualification.py"
TESTS = (
    (STUDY, "StudyGpu", "test_adamw_optimizer_history_survives_study_resume"),
    (STUDY, "StudyGpu", "test_clipped_contextual_mixtures_preserve_all_frozen_clocks"),
    (STUDY, "StudyGpu", "test_clipped_learning_freeze_and_resume_are_one_rust_contract"),
    (STUDY, "StudyGpu", "test_detached_calls_share_a_recipe_not_mutable_models"),
    (STUDY, "StudyGpu", "test_full_run_and_split_resume_are_identical"),
    (STUDY, "StudyGpu", "test_preparation_chain_uses_one_shared_runner"),
    (DECODER, "ByteGpu", "test_clipped_query_learning_resumes_from_one_identical_boundary"),
    (DECODER, "ByteGpu", "test_clipped_sgd_uses_only_active_norm_and_retains_raw_gradients"),
    (DECODER, "ByteGpu", "test_clipped_adamw_moments_use_one_norm_across_active_tensors"),
    (LONG, "LongResumeGpu", "test_128_updates_and_two_saved_cursors"),
)
CAPTURES = (
    {"adamw_input": 1, "adamw_full": 1, "adamw_partial": 1, "adamw_resumed": 1, "adamw_ordinary": 1},
    {"contextual_source": 1, "contextual_input": 1, "contextual_full": 1, "contextual_partial": 1, "contextual_resumed": 1},
    {label: 2 for label in ("learning_legacy_input", "learning_legacy", "learning_disabled_input",
                           "learning_disabled", "learning_input", "learning_full", "learning_partial", "learning_resumed")},
    {"detached_input": 1, "detached_expected": 1, "detached_round": 4},
    {label: 1 for label in ("full_input", "full_ordinary", "full_partial", "full_resumed", "full_complete_noop", "full_repeated")},
    {"prepared_source": 1, "prepared_input": 6, "prepared_partial": 6, "prepared_resumed": 6, "prepared_full": 6},
    {"decoder_input": 2, "query_saved": 2, "query_losses": 2, "query_checkpoint": 2,
     "query_parameters": 2, "query_continued_loss": 4, "query_continued_checkpoint": 4,
     "query_restored": 2, "query_clock": 6, "query_continued_clock": 4},
    {"decoder_input": 1, "sgd_before": 1, "sgd_after": 1, "sgd_clock": 1},
    {"decoder_input": 1, "moments_before": 1, "moments_after": 1, "moments_clock": 1},
    {},
)
CAPTURE_FILES = {
    **dict.fromkeys(("adamw_input", "contextual_source", "contextual_input", "learning_legacy_input",
                    "learning_disabled_input", "learning_input", "detached_input", "full_input",
                    "prepared_source", "prepared_input"), ("request.json",)),
    **dict.fromkeys(("adamw_full", "adamw_partial", "adamw_resumed", "contextual_full", "contextual_partial",
                    "contextual_resumed", "learning_full", "learning_partial", "learning_resumed",
                    "full_partial", "full_resumed", "full_complete_noop", "prepared_partial", "prepared_resumed"),
                   ("report.json", "checkpoint.json")),
    **dict.fromkeys(("adamw_ordinary", "learning_legacy", "learning_disabled", "detached_expected",
                    "full_ordinary", "full_repeated", "prepared_full"), ("report.json",)),
    **dict.fromkeys(("query_losses", "query_continued_loss", "sgd_retained_gradient"), ("expected.bin", "observed.bin")),
    **dict.fromkeys(("query_checkpoint", "query_continued_checkpoint", "query_restored", "query_continued_clock"),
                   ("expected.json", "observed.json")),
    **dict.fromkeys(("query_clock", "sgd_clock", "moments_clock"), ("revision.json",)),
    "detached_round": ("report-0.json", "report-1.json"),
    "decoder_input": ("initial-checkpoint.json", "windows.json"),
    "query_saved": ("checkpoint.json", "controls.json"),
    "query_parameters": ("initial.json", "final.json"),
    "sgd_before": ("gradients.json", "parameters.json", "controls.json"),
    "sgd_after": ("parameters.json",),
    "moments_before": ("gradients.json", "parameters.bin", "controls.json"),
    "moments_after": ("checkpoint.json",),
}


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def read(path, limit=16 * 1024 * 1024):
    path = Path(path)
    if path.is_symlink() or path.stat().st_size > limit:
        raise ValueError("unsafe or oversized contract file")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate contract key")
            result[key] = value
        return result
    return json.loads(path.read_bytes(), object_pairs_hook=unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def save(path, value):
    with Path(path).open("xb") as stream:
        stream.write(encoded(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def is_hash(value, length=64):
    return type(value) is str and re.fullmatch("[0-9a-f]{" + str(length) + "}", value) is not None


def relative_file(value):
    return (type(value) is str and bool(value) and "\\" not in value
            and not value.startswith("/") and all(part not in ("", ".", "..") for part in value.split("/")))


def source_identity(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)
    if git("status", "--porcelain", "--untracked-files=all").strip():
        raise ValueError("qualification requires a clean committed source tree")
    commit, tree = git("rev-parse", "HEAD", "HEAD^{tree}").decode().splitlines()
    names = [name for name in git("ls-files", "-z").decode().split("\0") if name]
    selected = [name for name in names if (
        name.endswith(".py") and name.startswith(("tools/", "bindings/st-py/tests/", "bindings/st-py/examples/")))
        or name in ("Cargo.lock", "bindings/st-py/Cargo.toml", "bindings/st-py/pyproject.toml",
                    ".github/workflows/release_wheels.yml", ".github/workflows/byte_release_qualification.yml",
                    "docs/ops/byte-release-qualification.md")]
    for directory in ("tools", "bindings/st-py/tests", "bindings/st-py/examples"):
        if any((Path(root) / directory).rglob("*.pyc")):
            raise ValueError("source tooling must not load stale cached bytecode")
    return {"commit": commit, "tree": tree,
            "files": {name: artifacts.sha256(Path(root) / name) for name in sorted(selected)}}


def expected_installed_identity(wheel):
    """Derive the expected receipt without trusting a worker or loading native code.

    The historical GPT-2 receipts pin byte_release_artifacts.py byte-for-byte.
    Keep this independent check here and compare it with the installed-file check.
    """
    files, native = wheel.get("files"), wheel.get("native")
    if (type(files) is not dict or any(not relative_file(name) for name in files)
            or type(native) is not dict or not relative_file(native.get("path"))):
        raise ValueError("admitted wheel lacks the native package inventory")
    path = native["path"]
    entry = files.get(path)
    extensions = [name for name in files if name.rsplit("/", 1)[-1].startswith("spiraltorch.")
                  and name.endswith((".so", ".pyd"))]
    suffix = ".pyd" if wheel.get("platform") == "windows" else ".so"
    if (extensions != [path] or path.rsplit("/", 1)[0] != "spiraltorch" or not path.endswith(suffix)
            or type(entry) is not dict or not is_hash(native.get("sha256"))
            or entry.get("sha256") != native["sha256"]
            or type(native.get("bytes")) is not int or type(entry.get("bytes")) is not int
            or not 0 < native["bytes"] == entry["bytes"] <= artifacts.MAX_MEMBER):
        raise ValueError("native extension differs from the admitted file inventory")
    roots = tuple(p + "/" for p in artifacts.PACKAGE_ROOTS)
    return {"version": wheel["version"], "wheel_sha256": wheel["sha256"],
            "package_files": sum(name.startswith(roots) for name in files),
            "native_sha256": native["sha256"], "all_original_files_match": True,
            "python_bytecode_absent": True}


def validate_admission(value):
    if (type(value) is not dict or value.get("schema") != SCHEMA or value.get("decision") != DECISION
            or type(value.get("candidate")) is not int or value["candidate"] not in (1, 2)
            or value.get("tests") != [list(row) for row in TESTS]
            or type(value.get("rounds")) is not int or value["rounds"] != schedule.ROUNDS or "budget_seconds" in value
            or type(value.get("environment_budget_seconds")) is not dict
            or value["environment_budget_seconds"] != schedule.ENVIRONMENT_BUDGET_SECONDS
            or any(type(seconds) is not int for seconds in value["environment_budget_seconds"].values())
            or value.get("long_request_sha256") != long_resume.REQUEST_SHA256
            or value.get("release_ready") is not False):
        raise ValueError("admission does not match the frozen release policy")
    source = value.get("source", {})
    if (type(source) is not dict or not is_hash(source.get("commit"), 40) or not is_hash(source.get("tree"), 40)
            or type(source.get("files")) is not dict or "Cargo.lock" not in source["files"]
            or any(not relative_file(k) or not is_hash(v) for k, v in source["files"].items())):
        raise ValueError("admission source identity is incomplete")
    wheels = value.get("wheels")
    if type(wheels) is not dict or set(wheels) != {"linux", "macos", "windows"}:
        raise ValueError("all three final platform wheels must be frozen")
    version = value.get("version")
    if value["candidate"] == 1:
        if version != INITIAL_VERSION:
            raise ValueError("initial version differs from this release decision")
    elif (type(version) is not str or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version)
          or tuple(map(int, version.split("."))) <= tuple(map(int, INITIAL_VERSION.split(".")))):
        raise ValueError("a repair requires a newer, unused version")
    for platform, wheel in wheels.items():
        if (type(wheel) is not dict or wheel.get("platform") != platform or wheel.get("version") != version
                or not is_hash(wheel.get("sha256"))):
            raise ValueError("candidate wheel identities differ")
        expected_installed_identity(wheel)
    builds = value.get("builds", {})
    if type(builds) is not dict or set(builds) != set(wheels):
        raise ValueError("platform build receipts are required")
    for platform, build in builds.items():
        if (type(build) is not dict or build.get("source_commit") != source["commit"]
                or build.get("wheel_sha256") != wheels[platform]["sha256"]
                or not is_hash(build.get("receipt_sha256")) or type(build.get("toolchain")) is not str
                or not build["toolchain"].strip() or type(build.get("features")) is not list
                or not build["features"] or any(type(item) is not str or not item.strip() for item in build["features"])):
            raise ValueError("build receipt identity is incomplete")
    if value["candidate"] == 1:
        if value.get("prior_admission_sha256") is not None or value.get("repair_review") is not None:
            raise ValueError("initial candidate cannot claim a prior repair")
    elif (not is_hash(value.get("prior_admission_sha256")) or type(value.get("repair_review")) is not str
          or not re.fullmatch(r"https://github.com/RyoSpiralArchitect/SpiralTorch/pull/\d+(?:#.*)?", value["repair_review"])):
        raise ValueError("repair candidate requires prior evidence and a reviewed change")
    elif REVIEWED_REPAIR != (version, value["repair_review"], value["prior_admission_sha256"]):
        raise ValueError("no reviewed repair for this version and predecessor")
    return value


def validate_predecessor(ledger, admission):
    """Read-only check shared by admission, export and hosted import."""
    if admission["candidate"] == 1:
        return
    prior = Path(ledger) / "candidate-1"
    if prior.is_symlink():
        raise ValueError("previous candidate cannot be a symbolic link")
    previous = validate_admission(read(prior / "admission.json"))
    if previous["candidate"] != 1 or digest(previous) != admission["prior_admission_sha256"]:
        raise ValueError("repair candidate has the wrong predecessor")
    last = None
    for environment in schedule.ENVIRONMENTS:
        start_path = prior / (environment + ".start.json")
        receipt_path = prior / (environment + ".result.json")
        body = prior / environment / "result.json"
        if any(path.is_symlink() for path in (start_path, receipt_path, body.parent, body)):
            raise ValueError("previous result must not follow symbolic links")
        if not start_path.exists():
            if receipt_path.exists() or body.parent.exists():
                raise ValueError("previous result has a missing start")
            continue
        if not receipt_path.is_file():
            raise ValueError("previous candidate still has an unfinished environment")
        if environment == "hosted-metal" and last != "verified_rounds":
            raise ValueError("previous result lacks local acceptance")
        if not body.is_file():
            raise ValueError("previous result body is missing")
        start, row, result = read(start_path), read(receipt_path), read(body)
        if (type(row) is not dict or row.get("start_sha256") != digest(start)
                or row.get("evidence_sha256") != digest(result)
                or row.get("admission_sha256") != digest(previous)
                or row.get("release_ready") is not False
                or type(result) is not dict or row.get("status") != result.get("status")):
            raise ValueError("previous result identity differs")
        validate_result(previous, environment, start, result)
        last = result["status"]
    if last not in ("failed", "timeout", "cancelled"):
        raise ValueError("previous candidate is not a retained terminal failure")
    if (any(admission["source"][field] == previous["source"][field] for field in ("commit", "tree"))
            or any(wheel["sha256"] == previous["wheels"][platform]["sha256"]
                   for platform, wheel in admission["wheels"].items())):
        raise ValueError("an unchanged retry is not an implementation repair")


def validate_decision(ledger):
    ledger = Path(ledger)
    if ledger.is_symlink():
        raise ValueError("ledger cannot be a symbolic link")
    decision = ledger / "decision.json"
    if read(decision) != {"decision": DECISION, "candidate_limit": 2}:
        raise ValueError("ledger belongs to another decision")


def admit(ledger, admission):
    """Append only; an existing candidate slot cannot be replaced or renamed."""
    validate_admission(admission)
    ledger = Path(ledger)
    validate_decision(ledger)
    candidate = admission["candidate"]
    directory = ledger / f"candidate-{candidate}"
    if directory.is_symlink():
        raise ValueError("candidate cannot be a symbolic link")
    validate_predecessor(ledger, admission)
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / "admission.json"
    if path.exists():
        if read(path) != admission:
            raise ValueError("candidate slot already contains different artifacts")
    else:
        save(path, admission)
    return directory


def initialize_ledger(ledger):
    """Explicit one-time preparation; execution never creates a new decision."""
    ledger = Path(ledger)
    ledger.mkdir(mode=0o700, parents=True, exist_ok=False)
    save(ledger / "decision.json", {"decision": DECISION, "candidate_limit": 2})


def claim_environment(directory, environment):
    output, _ = reserve_environment(directory, environment)
    return output


def require_no_dispatch(directory):
    for suffix in ("dispatch", "dispatch-response", "run", "import"):
        try:
            (directory / f"hosted-metal.{suffix}.json").lstat()
        except FileNotFoundError:
            continue
        raise FileExistsError("hosted execution is reserved for transport")


def reserve_hosted_owner(directory, operation, record):
    # One permanent exclusive marker arbitrates between the two writers.
    # A transport never shares the origin's directory with its remote runner.
    require_no_dispatch(directory)
    try:
        (directory / "hosted-metal.start.json").lstat()
    except FileNotFoundError:
        save(directory / "hosted-metal.owner.json",
             dict(operation=operation, record_sha256=digest(record), release_ready=False))
        return
    raise FileExistsError("hosted execution already claimed on this ledger")


def reserve_dispatch(directory, claim):
    reserve_hosted_owner(directory, "dispatch", claim)
    save(directory / "hosted-metal.dispatch.json", claim)


def reserved_dispatch(directory):
    """Only the exact record that won the dispatch/execute reservation can bind a run."""
    directory = Path(directory)
    claim = read(directory / "hosted-metal.dispatch.json")
    owner = directory / "hosted-metal.owner.json"
    expected = dict(operation="dispatch", record_sha256=digest(claim), release_ready=False)
    if not isinstance(claim, dict) or not owner.is_file() or digest(read(owner)) != digest(expected):
        raise ValueError("dispatch does not match its exclusive reservation")
    return claim


def reserve_environment(directory, environment):
    """Return both the owned destination and the digest minted by this claim."""
    directory = Path(directory)
    admission = validate_admission(read(directory / "admission.json"))
    if admission["candidate"] == 1 and (directory.parent / "candidate-2").exists():
        raise ValueError("candidate 1 has already been superseded")
    if environment not in schedule.ENVIRONMENTS:
        raise ValueError("unknown qualification environment")
    output = directory / environment
    for path in (output, directory / (environment + ".result.json")):
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        raise FileExistsError("environment output already exists")
    if environment == "hosted-metal":
        local = read(directory / "local-metal.result.json")
        if (local.get("status") != "verified_rounds" or local.get("admission_sha256") != digest(admission)
                or not is_hash(local.get("evidence_sha256"))):
            raise ValueError("hosted execution requires completed matching local evidence")
        # The receipt is an index, not a substitute for the three sealed rounds.
        import byte_release_handoff as handoff
        if digest(handoff.verify_environment(directory, "local-metal")) != digest(admission):
            raise ValueError("local execution evidence changed before hosted reservation")
    start = {
        "admission_sha256": digest(admission), "environment": environment,
        "pid": os.getpid(), "started_unix": time.time(), "release_ready": False,
    }
    if environment == "hosted-metal":
        reserve_hosted_owner(directory, "execute", start)
    save(directory / (environment + ".start.json"), start)
    return output, digest(start)


def bound_worker(location, identity, number, *, partial=False):
    """Interrupted workers may lack records, but any that survive must be ours."""
    start = read(location / "start.json")
    invocation = digest(start)
    if (start.get("admission_sha256") != identity or start.get("status") != "started"
            or type(start.get("round")) is not int or start["round"] != number):
        raise ValueError("sealed worker belongs to a different round or admission")
    claim = location / "worker-start.json"
    if not partial or claim.exists():
        worker_start = read(claim)
        if (worker_start.get("admission_sha256") != identity
                or worker_start.get("invocation_sha256") != invocation):
            raise ValueError("sealed worker belongs to a different round or admission")
    numeric = location / "numeric-result.json"
    if partial and numeric.exists():
        report = read(numeric)
        if (not isinstance(report, dict) or report.get("schema") != "spiraltorch.byte_release.worker.v1"
                or report.get("admission_sha256") != identity or report.get("invocation_sha256") != invocation
                or report.get("release_ready") is not False
                or type(report.get("round")) is not int or report["round"] != number):
            raise ValueError("numerical result belongs to a different invocation")
    path = location / "worker-result.json"
    if partial and not path.exists():
        return None
    worker = read(path)
    if (worker.get("invocation_sha256") != invocation
            or worker.get("schema") != "spiraltorch.byte_release.worker.v1"
            or worker.get("admission_sha256") != identity or worker.get("release_ready") is not False
            or type(worker.get("round")) is not int or worker["round"] != number):
        raise ValueError("sealed worker belongs to a different round or admission")
    return worker


def verified_worker(location, identity, number):
    worker = bound_worker(location, identity, number)
    if (worker.get("outcome") != "completed" or type(worker.get("returncode")) is not int
            or worker["returncode"] != 0):
        raise ValueError("sealed worker belongs to a different round or admission")
    return worker


def validate_result(admission, environment, start, result):
    if (environment not in schedule.ENVIRONMENTS or type(start) is not dict or type(result) is not dict
            or start.get("admission_sha256") != digest(admission)
            or start.get("release_ready") is not False
            or start.get("environment") != environment
            or result.get("schema") != "spiraltorch.byte_release.environment_schedule.v1"
            or result.get("admission_sha256") != digest(admission) or result.get("environment") != environment
            or result.get("release_ready") is not False
            or result.get("status") not in ("verified_rounds", "failed", "timeout", "cancelled")):
        raise ValueError("environment result belongs to another admission")
    # Only failures synthesized outside the worker have no schedule.
    if "origin" in result or "origin" in start:
        supervisor = result.get("origin") == "supervisor_missing_schedule" and "origin" not in start
        coordinator = (result.get("origin") == "coordinator_observed_terminal_run"
                       and environment == "hosted-metal" and start.get("origin") == result["origin"]
                       and type(result.get("run_id")) is int and type(start.get("run_id")) is int
                       and start["run_id"] == result["run_id"])
        if (not (supervisor or coordinator) or result["status"] != "failed"
                or result.get("gpu_execution") != "not_inferred"
                or any(name in result for name in ("budget_seconds", "planned_rounds", "rounds"))):
            raise ValueError("invalid derived failure")
        return
    valid_schedule = (type(result.get("planned_rounds")) is int and result["planned_rounds"] == schedule.ROUNDS
                      and type(result.get("budget_seconds")) is int
                      and result["budget_seconds"] == admission["environment_budget_seconds"][environment])
    rounds = result.get("rounds")
    if result["status"] != "verified_rounds":
        if not valid_schedule or type(rounds) is not list or len(rounds) > schedule.ROUNDS:
            raise ValueError("environment result has a different schedule")
        for index, row in enumerate(rounds, 1):
            if type(row) is not dict or type(row.get("round")) is not int or row["round"] != index:
                raise ValueError("failed schedule has unordered rounds")
            if row.get("status") == "verified":
                if (type(row.get("returncode")) is not int or row["returncode"] != 0
                        or not is_hash(row.get("evidence_sha256"))):
                    raise ValueError("failed schedule has an unverified prefix")
            else:
                code = row.get("returncode", 0)
                interrupted = row.get("status") == result["status"] and code == 0
                exited = result["status"] == "failed" and row.get("status") == "process_failed" and code != 0
                if (index != len(rounds) or "evidence_sha256" in row
                        or type(code) is not int or not (interrupted or exited)):
                    raise ValueError("failed schedule has inconsistent terminal round")
        return
    if (not valid_schedule or type(rounds) is not list or len(rounds) != schedule.ROUNDS
            or any(type(row) is not dict or type(row.get("round")) is not int or row["round"] != index + 1
                   or row.get("status") != "verified" or type(row.get("returncode")) is not int
                   or row["returncode"] != 0 or not is_hash(row.get("evidence_sha256"))
                   for index, row in enumerate(rounds))):
        raise ValueError("environment success lacks three verified rounds")


def finish_environment(directory, environment, result, *, expected_claim=None):
    admission = validate_admission(read(Path(directory) / "admission.json"))
    start = read(Path(directory) / (environment + ".start.json"))
    if expected_claim is not None and digest(start) != expected_claim:
        raise ValueError("environment claim changed after reservation")
    validate_result(admission, environment, start, result)
    save(Path(directory) / (environment + ".result.json"), {
        "admission_sha256": digest(admission), "status": result["status"],
        "start_sha256": digest(start), "evidence_sha256": digest(result), "release_ready": False,
    })

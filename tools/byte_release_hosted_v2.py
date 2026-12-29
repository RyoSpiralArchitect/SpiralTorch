#!/usr/bin/env python3
"""Transport-only controller. Live operations require a separately pinned amendment."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
import byte_release_hosted as old
import byte_release_transport_v2 as t
import owned_process

c, handoff = t.c, t.v1
ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "spiraltorch.byte_release.hosted.v2"
FETCH_SECONDS = 300


def api(path, payload=None):
    if path == "@dispatcher" and payload is None:
        # Use the same CLI and credential context as the subsequent single POST.
        return subprocess.check_output(["gh", "api", "user", "--jq", ".id"],
                                       stderr=subprocess.PIPE, timeout=60).strip().decode("ascii")
    if payload is not None:
        if not re.fullmatch(r"actions/workflows/[1-9][0-9]*/dispatches", path):
            raise ValueError("unexpected dispatch request")
        response = subprocess.check_output(
            ["gh", "api", "--method", "POST", "-H", "X-GitHub-Api-Version: 2026-03-10",
             f"repos/{t.REPO}/{path}", "--input", "-"],
            input=c.encoded(payload), stderr=subprocess.PIPE, timeout=120)
        return t.parse_record(response)
    return old.api(path)


def dispatched_id(response):
    number = response.get("workflow_run_id") if type(response) is dict else None
    if (type(number) is not int or number <= 0
            or response.get("html_url") != f"https://github.com/{t.REPO}/actions/runs/{number}"
            or response.get("run_url") != f"https://api.github.com/repos/{t.REPO}/actions/runs/{number}"):
        raise ValueError("incomplete dispatch response; never resubmit")
    return number


def assigned_run(directory, claim):
    saved = c.read(Path(directory) / "hosted-metal.dispatch-response.json")
    if (type(saved) is not dict or saved.get("outcome") != "submitted" or saved.get("release_ready") is not False
            or saved.get("reservation_sha256") != c.digest(claim)):
        raise ValueError("unconfirmed dispatch response; never infer from a run list")
    return dispatched_id(saved.get("response"))


def workflow_id():
    row = api(f"actions/workflows/{t.WORKFLOW}")
    if (type(row) is not dict or type(row.get("id")) is not int or row["id"] <= 0
            or row.get("path") != ".github/workflows/" + t.WORKFLOW):
        raise ValueError("remote workflow namespace differs")
    return row["id"]


def runs(candidate):
    identifier = workflow_id()
    result = api(f"actions/workflows/{identifier}/runs?event=workflow_dispatch&branch={t.branch(candidate)}&per_page=2")
    if (type(result) is not dict or type(result.get("total_count")) is not int
            or result["total_count"] < 0 or type(result.get("workflow_runs")) is not list):
        raise ValueError("remote run listing is malformed")
    return identifier, result


def unique_run(candidate, controller, expected_id=None):
    identifier, result = runs(candidate)
    rows = result.get("workflow_runs", [])
    if result.get("total_count") != 1 or len(rows) != 1:
        raise ValueError("a unique first dispatch is not observable; never retry")
    row = rows[0]
    if (type(row) is not dict or type(row.get("id")) is not int or row["id"] <= 0
            or type(row.get("workflow_id")) is not int or row["workflow_id"] != identifier
            or type(row.get("run_attempt")) is not int or row["run_attempt"] != 1
            or row.get("event") != "workflow_dispatch" or row.get("head_sha") != controller
            or row.get("head_branch") != t.branch(candidate)
            or (expected_id is not None and row["id"] != expected_id)):
        raise ValueError("remote run identity differs")
    t.require_actor(row)
    return row


def no_hosted_claim(directory):
    handoff.require_vacant_hosted_output(directory)


def _active_admission(directory):
    ledger = directory.parent
    c.validate_decision(ledger)
    admission = handoff.verify_environment(directory, "local-metal")
    c.validate_predecessor(ledger, admission)
    candidate = 2 if (ledger / "candidate-2").exists() else 1
    if directory.name != f"candidate-{candidate}" or admission["candidate"] != candidate:
        raise ValueError("local slot differs")
    return admission


def require_actions(descriptor):
    if descriptor.get("schema") != t.ACTIONS_DESCRIPTOR_SCHEMA:
        raise ValueError("this decision requires the read-only Actions bridge")


def dispatch_inputs(amendment, descriptor, expected):
    return dict(candidate=str(descriptor["candidate"]), source_commit=amendment["source_commit"],
                admission_sha256=amendment["admission_sha256"],
                input_plaintext_sha256=descriptor["plaintext"]["sha256"],
                input_ciphertext_sha256=descriptor["ciphertext"]["sha256"],
                result_recipient=amendment["result_recipient"], transport_amendment=c.encoded(amendment).decode(),
                transport_amendment_sha256=expected)


def project_return(mirrored_bytes, mirrored_files, archive_bytes, ciphertext_bytes):
    """Conservative admission estimate, not a guarantee of runner output size."""
    transport = archive_bytes + ciphertext_bytes
    manifest = t.LIMITS["manifest_bytes"]
    # Allow for runner-specific logs, metadata and path differences.
    margin = max(128 * 1024 ** 2, (mirrored_bytes + 3) // 4)
    estimated = mirrored_bytes + transport + manifest + margin
    members = mirrored_files + 2 + 128
    if estimated > handoff.MAX_TOTAL or members > handoff.MAX_FILES:
        raise ValueError("insufficient encrypted return capacity; do not dispatch")
    return dict(local_reference_bytes=mirrored_bytes, transport_bytes=transport, manifest_reserve=manifest,
                variation_reserve=margin, estimated_bytes=estimated, estimated_members=members,
                headroom_bytes=handoff.MAX_TOTAL - estimated, release_ready=False)


def return_capacity(directory, pin):
    files = list(handoff.inventory(directory / "local-metal").values())
    files.extend(directory / name for name in ("admission.json", "local-metal.start.json", "local-metal.result.json"))
    return project_return(sum(path.stat().st_size for path in files), len(files),
                          pin["artifact"]["bytes"], pin["ciphertext"]["bytes"])


def dispatch(ledger, controller, source, amendment, expected, recipient, execute=False):
    descriptor = t.read_record(Path(controller) / t.DESCRIPTOR)
    head = t.validate_controller(controller, source, amendment, descriptor, expected)
    require_actions(descriptor)
    candidate = descriptor["candidate"]
    directory = Path(ledger) / f"candidate-{candidate}"
    admission = _active_admission(directory)
    if (admission["candidate"] != candidate or c.digest(admission) != amendment["admission_sha256"]
            or admission["source"] != c.source_identity(source)
            or c.read(directory / "local-metal.result.json")["evidence_sha256"]
            != amendment["local_evidence_sha256"]
            or (candidate == 1 and (Path(ledger) / "candidate-2").exists())):
        raise ValueError("local candidate or execution source differs")
    no_hosted_claim(directory)
    if recipient != amendment["result_recipient"]:
        raise ValueError("public result recipient differs from the amendment")
    if api("@dispatcher") != str(t.DISPATCH_ACTOR_ID):
        raise ValueError("unapproved dispatch account; no reservation made")
    if api("git/ref/heads/" + t.branch(candidate)).get("object", {}).get("sha") != head:
        raise ValueError("remote controller differs")
    identifier, prior = runs(candidate)
    if prior.get("total_count") != 0 or prior.get("workflow_runs") != []:
        raise ValueError("candidate workflow already has a dispatch")
    from byte_release_actions_input import verify_metadata
    pin = descriptor["object"]
    verify_metadata(pin, api(f"actions/runs/{pin['bridge']['run_id']}"),
                    api(f"actions/artifacts/{pin['artifact']['id']}"))
    name = f"ST_BYTE_RELEASE_CANDIDATE_{candidate}_INPUT_IDENTITY"
    if api("actions/secrets/" + name).get("name") != name:
        raise ValueError("temporary transport secret is unavailable")
    inputs = dispatch_inputs(amendment, descriptor, expected)
    claim = dict(schema=SCHEMA, candidate=candidate, admission_sha256=c.digest(admission),
                 controller_commit=head, workflow_id=identifier, branch=t.branch(candidate),
                 amendment=amendment, amendment_sha256=expected, descriptor=descriptor,
                 inputs=inputs, release_ready=False)
    if (c.digest(_active_admission(directory)) != claim["admission_sha256"]
            or c.read(directory / "local-metal.result.json")["evidence_sha256"] != amendment["local_evidence_sha256"]
            or t.validate_controller(controller, source, amendment, descriptor, expected) != head):
        raise ValueError("candidate changed during transport preflight")
    no_hosted_claim(directory)
    capacity = return_capacity(directory, pin)
    if api("@dispatcher") != str(t.DISPATCH_ACTOR_ID):
        raise ValueError("unapproved dispatch account; no reservation made")
    if not execute:
        return dict(claim, preflight="passed", dispatched=False, return_capacity=capacity)
    reservation = dict(claim, claimed_unix=time.time())
    c.reserve_dispatch(directory, reservation)
    try:
        response = api(f"actions/workflows/{identifier}/dispatches", {"ref": t.branch(candidate), "inputs": inputs})
        number = dispatched_id(response)
    except BaseException as error:
        c.save(directory / "hosted-metal.dispatch-response.json",
               dict(outcome="ambiguous_do_not_retry", error_type=type(error).__name__, release_ready=False))
        raise
    c.save(directory / "hosted-metal.dispatch-response.json",
           dict(outcome="submitted", response=response, reservation_sha256=c.digest(reservation), release_ready=False))
    return dict(claim, dispatched=True, run_id=number)


def load_claim(directory):
    directory = Path(directory)
    admission = _active_admission(directory)
    claim = c.reserved_dispatch(directory)
    amendment, descriptor = claim.get("amendment"), claim.get("descriptor")
    t.validate_amendment(amendment, claim.get("amendment_sha256"), descriptor)
    require_actions(descriptor)
    if (claim.get("schema") != SCHEMA or claim.get("release_ready") is not False
            or type(claim.get("candidate")) is not int
            or c.digest(claim.get("inputs")) != c.digest(dispatch_inputs(amendment, descriptor, claim["amendment_sha256"]))
            or claim.get("candidate") != admission["candidate"]
            or claim.get("admission_sha256") != c.digest(admission)
            or amendment["admission_sha256"] != c.digest(admission)
            or amendment["source_commit"] != admission["source"]["commit"]
            or amendment["source_tree"] != admission["source"]["tree"]
            or claim.get("controller_commit") != amendment["controller_commit"]
            or claim.get("branch") != t.branch(admission["candidate"])
            or type(claim.get("workflow_id")) is not int or claim["workflow_id"] <= 0
            or c.read(directory / "local-metal.result.json")["evidence_sha256"]
            != amendment["local_evidence_sha256"]):
        raise ValueError("dispatch is not bound to this admission")
    return admission, claim


def bind_run(directory):
    admission, claim = load_claim(directory)
    number = assigned_run(directory, claim)
    run = unique_run(admission["candidate"], claim["controller_commit"])
    if number != run["id"]:
        raise ValueError("a different first run was returned by dispatch")
    if run["workflow_id"] != claim["workflow_id"]:
        raise ValueError("resolved workflow identity changed")
    binding = dict(schema=SCHEMA, run_id=run["id"], run_attempt=1,
                   workflow_id=run["workflow_id"], controller_commit=run["head_sha"],
                   admission_sha256=c.digest(admission), amendment_sha256=claim["amendment_sha256"],
                   release_ready=False)
    path = Path(directory) / "hosted-metal.run.json"
    if path.exists():
        if c.digest(c.read(path)) != c.digest(binding):
            raise ValueError("a different first run is already bound")
    else:
        c.save(path, binding)
    return binding


def environment_records(env):
    descriptor = t.read_record(ROOT / t.DESCRIPTOR)
    amendment = t.parse_record(env["TRANSPORT_AMENDMENT"])
    expected = env["TRANSPORT_AMENDMENT_SHA256"]
    t.validate_amendment(amendment, expected, descriptor)
    require_actions(descriptor)
    selectors = dict(CANDIDATE=str(descriptor["candidate"]),
                     SOURCE_COMMIT=amendment["source_commit"],
                     ADMISSION_SHA256=amendment["admission_sha256"],
                     RESULT_RECIPIENT=amendment["result_recipient"],
                     INPUT_PLAINTEXT_SHA256=descriptor["plaintext"]["sha256"],
                     INPUT_CIPHERTEXT_SHA256=descriptor["ciphertext"]["sha256"])
    if any(env.get(key) != value for key, value in selectors.items()):
        raise ValueError("invocation selectors differ from the pinned input")
    return amendment, descriptor, expected


def admit_run(source, output, env=None):
    env = os.environ if env is None else env
    record = dict(schema=SCHEMA, admitted=False, release_ready=False)
    try:
        amendment, descriptor, expected = environment_records(env)
        candidate = descriptor["candidate"]
        if (env.get("GITHUB_REPOSITORY") != t.REPO or env.get("GITHUB_RUN_ATTEMPT") != "1"
                or env.get("GITHUB_ACTOR_ID") != str(t.DISPATCH_ACTOR_ID)
                or env.get("GITHUB_REF") != "refs/heads/" + t.branch(candidate)
                or env.get("GITHUB_SHA") != amendment["controller_commit"]
                or not re.fullmatch(r"[1-9][0-9]*", env.get("GITHUB_RUN_ID", ""))):
            raise ValueError("invocation is outside the fixed first-attempt policy")
        head = t.validate_controller(ROOT, source, amendment, descriptor, expected)
        run = unique_run(candidate, head, int(env["GITHUB_RUN_ID"]))
        record.update(candidate=candidate, run_id=run["id"], run_attempt=1,
                      workflow_id=run["workflow_id"], controller_commit=head,
                      source_commit=amendment["source_commit"],
                      admission_sha256=amendment["admission_sha256"],
                      amendment_sha256=expected, descriptor_sha256=c.digest(descriptor),
                      image_os=env.get("ImageOS"), image_version=env.get("ImageVersion"))
        c.save(Path(output).parent / "transport-amendment.json", amendment)
        c.save(Path(output).parent / "input-descriptor.json", descriptor)
        record["admitted"] = True
        return record
    except BaseException as error:
        record["error_type"] = type(error).__name__
        raise
    finally:
        c.save(output, record)


def admitted_context(env):
    amendment, descriptor, expected = environment_records(env)
    context = c.read(Path(env["EVIDENCE_ROOT"]) / "hosted-context.json")
    if not re.fullmatch(r"[1-9][0-9]*", env.get("GITHUB_RUN_ID", "")):
        raise ValueError("input preparation run identity is invalid")
    required = dict(schema=SCHEMA, admitted=True, release_ready=False, candidate=descriptor["candidate"],
                    run_id=int(env["GITHUB_RUN_ID"]), run_attempt=1,
                    controller_commit=amendment["controller_commit"], source_commit=amendment["source_commit"],
                    admission_sha256=amendment["admission_sha256"], amendment_sha256=expected,
                    descriptor_sha256=c.digest(descriptor))
    if (any(context.get(key) != value or type(context.get(key)) is not type(value)
            for key, value in required.items())
            or type(context.get("workflow_id")) is not int or context["workflow_id"] <= 0
            or env.get("GITHUB_ACTOR_ID") != str(t.DISPATCH_ACTOR_ID)
            or env.get("GITHUB_RUN_ATTEMPT") != "1" or env.get("GITHUB_REPOSITORY") != t.REPO
            or env.get("GITHUB_SHA") != amendment["controller_commit"]
            or env.get("GITHUB_REF") != "refs/heads/" + t.branch(descriptor["candidate"])):
        raise ValueError("input preparation lacks an admitted first-run context")
    return amendment, descriptor, expected


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("object redirects are forbidden")


def download_ciphertext(url, descriptor, output, opener=None):
    t.validate_url(url, descriptor)
    opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(url, timeout=30) as response:
            if response.status != 200 or response.geturl() != url:
                raise ValueError("object response is not the pinned direct download")
            length = response.headers.get("Content-Length")
            if length is not None and length != str(descriptor["ciphertext"]["bytes"]):
                raise ValueError("object response length differs")
            return t.copy_verified(response, output, descriptor["ciphertext"])
    except Exception:
        # urllib errors can contain a credential-bearing URL.
        raise ValueError("object transfer failed; keep the first partial file; never retry") from None


def fetch_input(output, env=None):
    env = os.environ if env is None else env
    _amendment, descriptor, _expected = admitted_context(env)
    if descriptor["schema"] in (t.GITHUB_DESCRIPTOR_SCHEMA, t.ACTIONS_DESCRIPTOR_SCHEMA):
        if env.get("INPUT_OBJECT_URL") or not env.get("GH_TOKEN"):
            raise ValueError("GitHub input requires its read-only token and no direct URL")
    else:
        t.validate_url(env["INPUT_OBJECT_URL"], descriptor)
    if descriptor["schema"] == t.ACTIONS_DESCRIPTOR_SCHEMA:
        actions_archive_path(output, env)
    log = Path(output).with_name(Path(output).name + ".fetch.log")
    with log.open("xb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        outcome = owned_process.run(
            [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()),
             "fetch-worker", "--output", str(output)], timeout=FETCH_SECONDS, stdout=stream)
    if outcome.returncode != 0:
        raise ValueError("bounded object transfer failed; no retry")
    if descriptor["schema"] == t.ACTIONS_DESCRIPTOR_SCHEMA:
        verify_transfer(Path(output).parent, descriptor)
    elif handoff.regular(output, t.MAX_CIPHER) != descriptor["ciphertext"]:
        raise ValueError("fetched ciphertext differs")
    return dict(status="verified_ciphertext", release_ready=False)


def verify_transfer(evidence, descriptor):
    """Bind the first archive, its single ciphertext and the worker's own receipt."""
    require_actions(descriptor)
    pin = descriptor["object"]
    outer, bridge = pin["artifact"], pin["bridge"]
    expected = dict(pin_sha256=c.digest(pin), bridge_run_id=bridge["run_id"], bridge_run_attempt=1,
                    artifact_id=outer["id"], release_ready=False, status="verified_pinned_ciphertext",
                    archive_sha256=outer["sha256"], ciphertext=descriptor["ciphertext"])
    if (handoff.regular(evidence / "actions-input.zip", t.MAX_CIPHER) !=
            {key: outer[key] for key in ("bytes", "sha256")}
            or handoff.regular(evidence / "input.zip.age", t.MAX_CIPHER) != descriptor["ciphertext"]
            or c.digest(t.read_record(evidence / "input.zip.age.fetch.log")) != c.digest(expected)):
        raise ValueError("Actions transfer evidence differs from the admitted input")


def actions_archive_path(output, env):
    output = Path(output).absolute()
    evidence = Path(env["EVIDENCE_ROOT"]).absolute()
    if (output.parent != evidence or output.name != "input.zip.age"
            or output.is_symlink() or any(parent.is_symlink() for parent in output.parents)):
        raise ValueError("Actions first bytes must stay in the private evidence root")
    return evidence / "actions-input.zip"


def fetch_worker(output, env=None):
    env = os.environ if env is None else env
    _amendment, descriptor, _expected = admitted_context(env)
    if descriptor["schema"] in (t.GITHUB_DESCRIPTOR_SCHEMA, t.ACTIONS_DESCRIPTOR_SCHEMA):
        if env.get("INPUT_OBJECT_URL"):
            raise ValueError("GitHub input cannot fall back to a direct URL")
        if descriptor["schema"] == t.ACTIONS_DESCRIPTOR_SCHEMA:
            from byte_release_actions_download import download
            return download(descriptor["object"], env.get("GH_TOKEN"),
                            actions_archive_path(output, env), output)
        from byte_release_github_asset import download
        return download(descriptor, env.get("GH_TOKEN"), output)
    return download_ciphertext(env["INPUT_OBJECT_URL"], descriptor, output)


def prepare_input(source, archive, output, env=None):
    env = os.environ if env is None else env
    if any(env.get(key) for key in ("INPUT_OBJECT_URL", "INPUT_IDENTITY", "GH_TOKEN", "GITHUB_TOKEN")):
        raise ValueError("transport credentials must be removed before frozen verification")
    amendment, descriptor, expected = admitted_context(env)
    t.validate_controller(ROOT, source, amendment, descriptor, expected)
    t.unpack_input(archive, output, descriptor)
    admission = t.verify_input_tree(output, amendment, descriptor)
    if c.source_identity(source) != admission["source"]:
        raise ValueError("frozen execution source differs from admission")
    evidence = Path(env["EVIDENCE_ROOT"])
    stdout, stderr = evidence / "frozen-input-verifier.stdout", evidence / "frozen-input-verifier.stderr"
    wheel = str(Path(output).resolve() / "wheel" / admission["wheels"]["macos"]["filename"])
    record = dict(status="started", admission_sha256=c.digest(admission), wheel=wheel,
                  source_commit=amendment["source_commit"], release_ready=False)
    try:
        with stdout.open("xb") as out, stderr.open("xb") as err:
            os.fchmod(out.fileno(), 0o600)
            os.fchmod(err.fileno(), 0o600)
            result = owned_process.run(
                [sys.executable, "-I", "-S", "-B", "tools/byte_release_hosted.py", "verify-input",
                 "--input", str(Path(output).resolve()), "--candidate", str(admission["candidate"]),
                 "--admission-sha256", c.digest(admission)],
                cwd=source, stdout=out, stderr=err, timeout=300)
        record.update(status="exited", returncode=result.returncode)
    except BaseException as error:
        record.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        c.save(evidence / "frozen-input-verifier-process.json", record)
    if result.returncode != 0 or stderr.stat().st_size:
        raise ValueError("original frozen input verifier failed")
    return verify_frozen_input(evidence, admission, live_wheel=wheel)


def verify_frozen_input(evidence, admission, *, live_wheel=None):
    """Recheck the original verifier's first exit and both streams, never rerun it."""
    process = t.read_record(evidence / "frozen-input-verifier-process.json")
    receipt = t.read_record(evidence / "frozen-input-verifier.stdout")
    handoff.regular(evidence / "frozen-input-verifier.stderr", 0)
    wheel = process.get("wheel") if isinstance(process, dict) else None
    expected = dict(wheel=wheel, admission_sha256=c.digest(admission), release_ready=False)
    outcome = dict(expected, status="exited", returncode=0, source_commit=admission["source"]["commit"])
    # Remote paths are identifiers, not files to open on the coordinator.
    suffix = f"/byte-release-candidate-{admission['candidate']}/input/wheel/{admission['wheels']['macos']['filename']}"
    if (type(wheel) is not str or not wheel.startswith("/") or wheel.startswith("//")
            or "\x00" in wheel or os.path.normpath(wheel) != wheel
            or (live_wheel is not None and wheel != live_wheel)
            or (live_wheel is None and not wheel.endswith(suffix))
            or c.encoded(process) != c.encoded(outcome) or c.encoded(receipt) != c.encoded(expected)):
        raise ValueError("frozen input verification receipt differs")
    return receipt


def pack_result(evidence, bundle, candidate, output, expected):
    """Include the runner's original reservation even if no start was written."""
    t.branch(candidate)
    paths = handoff.inventory(evidence)
    if any(key.split("/", 1)[0].casefold() == "ledger" for key in paths):
        raise ValueError("the transport log cannot supply candidate records")
    prefix = f"ledger/candidate-{candidate}/"
    base = Path(bundle) / prefix
    for name in ("admission.json", "hosted-metal.owner.json",
                 "hosted-metal.start.json", "hosted-metal.result.json"):
        path = base / name
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        paths[prefix + name] = path
    result = base / "hosted-metal"
    try:
        result.lstat()
    except FileNotFoundError:
        pass
    else:
        if not result.is_dir() or any(p.is_symlink() for p in (result, *result.parents)):
            raise ValueError("the schedule output must be a plain directory")
        # A crash can land between creating this directory and the first write.
        if any(result.iterdir()):
            paths.update({prefix + "hosted-metal/" + name: path
                          for name, path in handoff.inventory(result).items()})
    return handoff.pack(paths, output, "result", expected)


def recover_result(directory, archive, expected_sha256):
    directory = Path(directory)
    admission, claim = load_claim(directory)
    binding = c.read(directory / "hosted-metal.run.json")
    if (binding.get("schema") != SCHEMA or binding.get("release_ready") is not False
            or binding.get("admission_sha256") != c.digest(admission)
            or binding.get("amendment_sha256") != claim["amendment_sha256"]
            or binding.get("controller_commit") != claim["controller_commit"]
            or type(binding.get("workflow_id")) is not int or binding["workflow_id"] != claim["workflow_id"]
            or type(binding.get("run_attempt")) is not int or binding["run_attempt"] != 1
            or type(binding.get("run_id")) is not int or binding["run_id"] <= 0):
        raise ValueError("return binding differs")
    if assigned_run(directory, claim) != binding["run_id"]:
        raise ValueError("binding differs from original dispatch response")
    run = unique_run(admission["candidate"], claim["controller_commit"], binding["run_id"])
    if run["workflow_id"] != claim["workflow_id"] or run.get("status") != "completed":
        raise ValueError("bound workflow is changed or still live; only observe")

    bound = dict(run_id=run["id"], attempt=1, controller=claim["controller_commit"],
                 actor_id=t.DISPATCH_ACTOR_ID, release_ready=False)

    def check_origin(raw):
        if (c.digest(c.read(raw / "transport-run.json")) != c.digest(bound)
                or c.digest(c.read(raw / "transport-start.json")) != c.digest(dict(stage="transport_start", release_ready=False))):
            raise ValueError("first dispatch marker is unbound")
        ctx = raw / "hosted-context.json"
        if ctx.is_file():
            fields = c.read(ctx)
            for key, value in (("run_id", run["id"]), ("run_attempt", 1), ("controller_commit", claim["controller_commit"])):
                if key in fields and (type(fields[key]) is not type(value) or fields[key] != value):
                    raise ValueError("returned context belongs to a different invocation")

    # Keep the original ZIP outside the ledger. An unrelated first response
    # is not evidence that the reserved invocation itself failed.
    handoff.require_vacant_hosted_output(directory, recovering=True)
    old._verify_recovery_sources(admission)
    with tempfile.TemporaryDirectory() as scratch:
        isolated = Path(scratch).resolve() / "returned"
        handoff.unpack(archive, isolated, expected_sha256, "result", c.digest(admission))
        check_origin(isolated)

    def verify_context(raw, remote):
        check_origin(raw)
        if c.read(remote / "hosted-metal.result.json").get("status") == "verified_rounds":
            code = raw / "qualification-exit.txt"
            if code.stat().st_size != 2 or code.read_bytes() != b"0\n":
                raise ValueError("verified rounds require the exact successful worker exit")
        # This is the worker's execute claim, never the local dispatch claim.
        owner = t.read_record(remote / "hosted-metal.owner.json")
        start = c.read(remote / "hosted-metal.start.json")
        expected = dict(operation="execute", record_sha256=c.digest(start), release_ready=False)
        if c.encoded(owner) != c.encoded(expected):
            raise ValueError("execution owner differs from the returned start")
        context = c.read(raw / "hosted-context.json")
        returned_amendment = t.read_record(raw / "transport-amendment.json")
        returned_descriptor = t.read_record(raw / "input-descriptor.json")
        t.validate_amendment(returned_amendment, claim["amendment_sha256"], returned_descriptor)
        returned_admission = c.validate_admission(c.read(remote / "admission.json"))
        required = dict(schema=SCHEMA, admitted=True, release_ready=False, candidate=admission["candidate"],
                        run_id=run["id"], run_attempt=1, workflow_id=claim["workflow_id"],
                        controller_commit=claim["controller_commit"],
                        source_commit=admission["source"]["commit"], admission_sha256=c.digest(admission),
                        amendment_sha256=claim["amendment_sha256"], descriptor_sha256=c.digest(claim["descriptor"]))
        if (any(context.get(key) != value or type(context.get(key)) is not type(value)
                for key, value in required.items())
                or c.digest(returned_descriptor) != c.digest(claim["descriptor"])
                or c.digest(returned_admission) != c.digest(admission)):
            raise ValueError("return context is not bound to the approved transport")
        verify_transfer(raw, returned_descriptor)
        verify_frozen_input(raw, admission)

    status = old._recover_bound_result(directory, admission, run, archive, expected_sha256, verify_context)
    result = dict(schema=SCHEMA, run_id=run["id"], admission_sha256=c.digest(admission),
                  amendment_sha256=claim["amendment_sha256"], archive_sha256=expected_sha256,
                  status=status, release_ready=False)
    c.save(directory / "hosted-metal.import.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    submit = commands.add_parser("dispatch", allow_abbrev=False)
    for key in ("ledger", "controller", "source", "amendment"):
        submit.add_argument("--" + key, type=Path, required=True)
    submit.add_argument("--amendment-sha256", required=True)
    submit.add_argument("--recipient", required=True)
    submit.add_argument("--execute", action="store_true")
    bind = commands.add_parser("bind-run")
    bind.add_argument("--candidate-directory", type=Path, required=True)
    admit = commands.add_parser("admit-run")
    admit.add_argument("--source", type=Path, required=True)
    admit.add_argument("--output", type=Path, required=True)
    for operation in ("fetch-input", "fetch-worker"):
        commands.add_parser(operation).add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser("prepare-input")
    for key in ("source", "input", "output"):
        prepare.add_argument("--" + key, type=Path, required=True)
    outbound = commands.add_parser("pack-input")
    for key in ("ledger", "wheel", "output"):
        outbound.add_argument("--" + key, type=Path, required=True)
    pack = commands.add_parser("pack-result")
    for key in ("evidence", "input", "output"):
        pack.add_argument("--" + key, type=Path, required=True)
    pack.add_argument("--candidate", type=int, choices=(1, 2), required=True)
    pack.add_argument("--admission-sha256", required=True)
    recover = commands.add_parser("recover-result")
    for key in ("candidate-directory", "archive"):
        recover.add_argument("--" + key, type=Path, required=True)
    recover.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    if args.operation == "dispatch":
        value = dispatch(args.ledger, args.controller, args.source, t.read_record(args.amendment),
                         args.amendment_sha256, args.recipient, args.execute)
    elif args.operation == "bind-run":
        value = bind_run(args.candidate_directory)
    elif args.operation == "admit-run":
        value = admit_run(args.source, args.output)
    elif args.operation == "fetch-input":
        value = fetch_input(args.output)
    elif args.operation == "fetch-worker":
        value = fetch_worker(args.output)
    elif args.operation == "prepare-input":
        value = prepare_input(args.source, args.input, args.output)
    elif args.operation == "pack-input":
        value = t.pack_input(args.ledger, args.wheel, args.output)
    elif args.operation == "pack-result":
        value = pack_result(args.evidence, args.input, args.candidate, args.output, args.admission_sha256)
    else:
        value = recover_result(args.candidate_directory, args.archive, args.sha256)
    print(c.encoded(value).decode())
    return 1 if args.operation == "recover-result" and value["status"] != "verified_rounds" else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        # Never include exception text that may echo a signed URL or credential.
        print(c.encoded(dict(error_type=type(error).__name__, release_ready=False)).decode(), file=sys.stderr)
        raise SystemExit(1)

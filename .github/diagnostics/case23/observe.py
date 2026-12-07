"""One disposable, instrumented read of one public synthetic CI failure."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import sysconfig
import zipfile

CASE = "mixture-11-3-train-query-train"
REQ = "5fbcf5e1f4737932a2a84111103635cf333c95fa7529975cd77acb56788d3dd1"
WHEEL = "spiraltorch-0.4.33-cp38-abi3-macosx_11_0_arm64.whl"
NATIVE = "d8dec6a29548c5a7df285de8f65617ddf2f6b4f5074e8fb3c8cafa17c2674135"
WHEEL_SHA = "1e680afc419b2fa8acd16d55855eccfa0ed14af76cbe863d522e2c68a33dd1b8"
BOUND = 2 * 1024 * 1024
EXPECTED = dict(image_os="macos26", image_version="20261130.0538.1", os="26.7.2", build="25G332",
                machine="arm64", release="25.6.0", runner_os="macOS", runner_arch="ARM64", hosted="github-hosted",
                kernel="Darwin Kernel Version 25.6.0: Mon Oct 12 00:39:04 PDT 2026; root:xnu-12377.161.15.701.48~2/RELEASE_ARM64_VMAPPLE",
                python_location="/Users/runner/hostedtoolcache/Python/3.12.10/arm64",
                python="3.12.10 (v3.12.10:0cc81280367, Apr  8 2025, 08:46:59) [Clang 13.0.0 (clang-1300.0.29.30)]")
PACKETS = {
    "wheel.zip": (14682870, "4c4474e7240ae7b81197d7481f2fb231d966080c8324b58cc2c4355761bd0ba8"),
    "failure.zip": (6723452, "2c6437e09a8642a507571839be10c3423178045d9195e4241d54811b3fae324b")}
ROOT = Path(os.environ.get("CASE_ROOT", "."))
E = ROOT / "evidence"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def put(path, raw):
    with path.open("xb") as target:
        target.write(raw)


def save(name, value):
    put(E / name, json.dumps(value, sort_keys=True, allow_nan=False).encode())


def current():
    return dict(image_os=os.environ.get("ImageOS"), image_version=os.environ.get("ImageVersion"),
                os=subprocess.check_output(["/usr/bin/sw_vers","-productVersion"],text=True).strip(),
                build=subprocess.check_output(["/usr/bin/sw_vers","-buildVersion"],text=True).strip(),
                release=platform.release(), machine=platform.machine(), runner_os=os.environ.get("RUNNER_OS"),
                runner_arch=os.environ.get("RUNNER_ARCH"), hosted=os.environ.get("HOSTED_KIND"), python=sys.version,
                kernel=platform.version(), python_location=os.environ.get("pythonLocation"))


def admit():
    actual = current()
    save("environment.json", dict(expected=EXPECTED, actual=actual, match=actual==EXPECTED,
         observed_interpreter_sha256=sha(Path(sys.executable).resolve().read_bytes()),
         historical_interpreter_sha256=None))
    require(actual == EXPECTED, "original runner image, OS build or Python does not match; no model execution")


def roster(data, run):
    require(data == {"count": 1, "ids": [int(run)]}, "not the sole dispatch for this branch")


def case_names(raw):
    require(sha(raw)==REQ,"request byte identity differs")
    req=json.loads(raw)
    names=[case["name"] for case in req["cases"]]
    require(len(names)==len(set(names))==25 and names[23]==CASE and len(req["train_batches"])==2, "case order or update count differs")
    return names


def prepare():
    for name,(size,digest) in PACKETS.items():
        packet=ROOT/name
        require(packet.stat().st_size==size and sha(packet.read_bytes())==digest,"wrong artifact: "+name)
    for name,member,digest in (("wheel.zip",WHEEL,WHEEL_SHA),("failure.zip","request.json",REQ)):
        with zipfile.ZipFile(ROOT/name) as z:
            require(z.namelist().count(member)==1,"missing or duplicate member")
            b=z.read(member)
        require(sha(b)==digest,"wrong artifact member")
        if member=="request.json":
            case_names(b)
        put(ROOT/member,b)


def check_package():
    base=Path(sysconfig.get_path("platlib"))
    with zipfile.ZipFile(ROOT/WHEEL) as z:
        files=[n for n in z.namelist() if n.partition("/")[0] in {"spiraltorch","spiral","examples"} and not n.endswith("/")]
        require(len(files)==212 and len(set(files))==len(files),"wheel package membership differs")
        for name in files:
            require((base/name).read_bytes()==z.read(name),"installed package content differs")
    native=base/"spiraltorch"/"spiraltorch.abi3.so"
    require(sha(native.read_bytes())==NATIVE,"wrong native library")
    return native.resolve()


def execute():
    require(current()==EXPECTED, "worker environment changed before adapter admission")
    raw=(ROOT/"request.json").read_bytes()
    names=case_names(raw)
    native=check_package()
    import spiraltorch as st
    require(Path(importlib.import_module("spiraltorch.spiraltorch").__file__).resolve()==native,
            "another native module was imported")
    study=st.nn.ByteCorpusStudy.from_json(raw)
    require(study.request_sha256==REQ,"runtime request identity differs")
    study.validate_forward_diagnostic(CASE, 2, max_bytes=BOUND)
    adapter=st.wgpu.WgpuTensorDevice.create().adapter_info()
    save("adapter.json",adapter)
    require(all(adapter.get(k)==v for k,v in {"backend":"Metal","device_type":"IntegratedGpu",
                "name":"Apple Paravirtual device"}.items()),"adapter differs; no training")
    save("attempt.json",dict(started=True, case=CASE, before_update=2, cases=names, limit_seconds=900, max_bytes=BOUND))
    observation=study.run_wgpu_with_forward_diagnostic(CASE,2,max_bytes=BOUND)
    text=observation.run_outcome_json
    put(E/"outcome.json",text.encode())
    out=json.loads(text)
    require(out.get("release_ready") is False and out.get("request_sha256")==REQ and out.get("case")==CASE
            and out.get("requested_before_update")==2 and out.get("start_after_update")==0 and out.get("resume_checkpoint_json_sha256") is None,
            "nonmatching first attempt")
    require(out.get("capture_status")=="copies_submitted","first attempt has no selected capture")
    graph=observation.read_diagnostic_json()
    put(E/"graph.json",graph.encode())
    data=json.loads(graph)
    require(data.get("parameter_revision")=="1" and data.get("release_ready") is False and data.get("graphs"),"wrong graph boundary")
    require(out.get("status")=="completed" and out.get("all_cases_completed") is True, "incomplete first attempt")
    require([c["name"] for c in out["report"]["cases"]]==names and all([pt["revision"] for pt in c["training"]]==[1,2]
            for c in out["report"]["cases"]),"wrong report identity or update count")


def supervise():
    with (E/"worker.log").open("xb") as stream:
        proc=subprocess.Popen([sys.executable,"-I","-B",__file__,"execute"],stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        timed_out=False
        try:
            rc=proc.wait(timeout=900)
        except subprocess.TimeoutExpired:
            timed_out=True
            os.killpg(proc.pid,signal.SIGKILL)
            rc=proc.wait()
    save("supervision.json",dict(returncode=rc,timed_out=timed_out,limit_seconds=900,attempt_limit=1))
    require(not timed_out and rc==0,"first diagnostic did not complete; preserve evidence without retry")


def run_mode(mode):
    try:
        if mode=="roster":
            roster(json.loads((E/"roster.json").read_bytes()),os.environ["GITHUB_RUN_ID"])
        else:
            {"admit":admit,"prepare":prepare,"execute":execute,"supervise":supervise}[mode]()
    except Exception as error:
        save(mode+"-failure.json", dict(stage=mode, error=type(error).__name__, reason=str(error)))
        raise


if __name__=="__main__":
    run_mode(sys.argv[1])

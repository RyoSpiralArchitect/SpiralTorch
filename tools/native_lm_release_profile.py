"""Build and verify the Linux CPU runtime for timed native-LM benchmarks.

Cargo's machine records, rather than the output directory or binary size, prove
which profile built the extension and its numerical crates. This is a local
build receipt, not a signature from a trusted third party.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

FORMAT = "spiraltorch.native_lm_release_profile.v2"
FEATURES = {"cpu","python-default","portable-host-attention-exp","portable-host-gelu"}
CRATES = {"spiraltorch":"bindings/st-py", "st_nn":"crates/st-nn", "st_tensor":"crates/st-tensor", "st_core":"crates/st-core"}
EXT = Path("py/spiraltorch/spiraltorch.abi3.so")


def require(ok,why):
    if not ok:raise ValueError(why)


def digest(p):
    h=sha256()
    with p.open("rb") as fp:
        for block in iter(lambda:fp.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def client_digest(client):
    """Pin all importable bytes, including names and any additional Python modules."""
    require(client.is_dir() and not client.is_symlink(), "invalid Python client root")
    h = sha256(b"spiraltorch.python_client.v1\0")
    # Do not silently skip inaccessible directories. -B prevents cache writes
    # but does not stop Python from reading existing bytecode.
    def files(directory):
        for path in sorted(directory.iterdir()):
            require(not path.is_symlink(), "symlink in Python client")
            require(path.name != "__pycache__" and not path.name.endswith((".pyc", ".pyo")),
                    "bytecode cache in Python client")
            if path.is_dir():
                yield from files(path)
            else:
                require(path.is_file(), "not a regular Python client file")
                yield path

    for path in files(client):
        name = path.relative_to(client).as_posix().encode("utf-8")
        h.update(len(name).to_bytes(8, "little"))
        h.update(name)
        h.update(bytes.fromhex(digest(path)))
    return h.hexdigest()


def audit_messages(log, source):
    seen={};finished=[];artifact=None
    with log.open("rb") as f:
        for line in f:
            o=json.loads(line)
            if o.get("reason")=="build-finished":finished.append(o.get("success"))
            if o.get("reason")!="compiler-artifact":continue
            t=o["target"];k=t["name"]
            if k not in CRATES or "custom-build" in t["kind"]:continue
            if Path(o["manifest_path"])!=source/CRATES[k]/"Cargo.toml":continue
            p=o["profile"];fs=sorted(o["features"])
            require(k not in seen,"ambiguous Cargo artifact: "+k)
            require(p["opt_level"]=="3" and p["debug_assertions"] is False and p["test"] is False,
                    "non-release numerical artifact: "+k)
            require(not ({"wgpu", "wgpu-rt", "cuda", "mps", "hip", "hip-real"} & set(fs)),
                    "non-CPU backend in numerical artifact: " + k)
            if k=="spiraltorch":
                require("cdylib" in t["crate_types"] and FEATURES.issubset(fs),
                        "wrong CPU extension features or crate type")
                libs=[Path(x) for x in o["filenames"] if Path(x).name=="libspiraltorch.so"]
                require(len(libs)==1,"expected one Linux shared library");artifact=libs[0]
            else:require(bool({"lib","rlib"}&set(t["crate_types"])),"not a numerical library: "+k)
            seen[k]=dict(opt_level=p["opt_level"],debug_assertions=p["debug_assertions"],test=p["test"],features=fs)
    require(set(seen)==set(CRATES),"missing numerical crate profile")
    require(finished==[True],"missing or unsuccessful Cargo completion")
    return seen,artifact


def git(src,*args):
    return subprocess.check_output(["git","--no-optional-locks","-C",str(src),*args],text=True).strip()


def verify(rt,source_commit):
    require((rt/"build-profile.json").is_file(),"missing release profile receipt; do not start timed inference")
    manifest=json.loads((rt/"build-profile.json").read_bytes())
    require(manifest["schema"]==FORMAT and manifest["source_commit"]==source_commit,"release runtime/source mismatch")
    command=manifest["args"]
    require(all(k in command for k in ("build","--locked","--offline","--release","--no-default-features"))
            and "--profile" not in command,"unexpected benchmark build command")
    log=rt/"cargo-messages.jsonl"
    require(log.is_file() and (rt/EXT).is_file(),"release runtime or Cargo evidence missing")
    require(digest(log)==manifest["cargo_messages_sha256"],"changed Cargo profile evidence")
    checks,_=audit_messages(log,Path(manifest["source_directory"]))
    require(checks==manifest["profiles"],"recorded profiles do not match Cargo")
    require(digest(rt/EXT)==manifest["extension_sha256"],"installed extension differs from build receipt")
    require(client_digest(rt / "py") == manifest["client_sha256"], "Python client differs from build receipt")
    return dict(schema=FORMAT,source_commit=source_commit,extension_sha256=manifest["extension_sha256"],
                client_sha256=manifest["client_sha256"],
                cargo_messages_sha256=manifest["cargo_messages_sha256"],verified_crates=sorted(checks))


def build(src,rt,toolchain,jobs):
    require(platform.system()=="Linux","reference runtime requires Linux")
    require(1<=jobs<=4,"jobs must be between 1 and 4")
    require(not git(src,"status","--porcelain"),"source is not clean")
    commit=git(src,"rev-parse","HEAD")
    rt.mkdir(mode=0o700)  # never replace an existing runtime or overwrite first failures
    env={k:os.environ[k] for k in ("HOME","PATH","CARGO_HOME","RUSTUP_HOME","CARGO_TARGET_DIR","TMPDIR") if k in os.environ}
    env.update(CARGO_INCREMENTAL="0",CARGO_PROFILE_RELEASE_DEBUG="0",CARGO_NET_OFFLINE="true",CUDA_VISIBLE_DEVICES="",
               GIT_NO_LAZY_FETCH="1",PYO3_PYTHON=sys.executable,LANG="C")
    cargo=["cargo","+"+toolchain]
    version=lambda cmd:subprocess.check_output(cmd,cwd=src,env=env,text=True).strip()
    log=rt/"cargo-messages.jsonl"
    args=[*cargo,"build","--locked","--offline","--release","-j",str(jobs),"--lib","--manifest-path",
          "bindings/st-py/Cargo.toml","--no-default-features","--features",",".join(sorted(FEATURES)),
          "--message-format=json-render-diagnostics"]
    with log.open("xb") as out,(rt/"cargo.stderr").open("xb") as err:
        subprocess.run(args,cwd=src,env=env,stdout=out,stderr=err,check=True)
    profiles,lib=audit_messages(log,src)
    checksum=digest(lib)
    shutil.copytree(src/"bindings/st-py/spiraltorch",(rt/EXT).parent,ignore=shutil.ignore_patterns("__pycache__","*.pyc","*.so"))
    shutil.copyfile(lib,rt/EXT)
    require(digest(rt/EXT)==checksum,"built and installed extension differ")
    require(git(src,"rev-parse","HEAD")==commit and not git(src,"status","--porcelain"),"source changed during build")
    receipt=dict(schema=FORMAT,source_directory=str(src),source_commit=commit,cargo_messages_sha256=digest(log),
                 extension_sha256=checksum,client_sha256=client_digest(rt / "py"),profiles=profiles,args=args,cargo=version([*cargo,"-V"]),
                 rustc=version(["rustc","+"+toolchain,"-vV"]))
    with (rt/"build-profile.json").open("x") as f:json.dump(receipt,f,sort_keys=True);f.write("\n")
    return verify(rt,commit)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    b=sub.add_parser("build");b.add_argument("source",type=Path);b.add_argument("runtime",type=Path)
    b.add_argument("--toolchain",default="1.100.0");b.add_argument("--jobs",type=int,default=2)
    v=sub.add_parser("verify");v.add_argument("runtime",type=Path);v.add_argument("source_commit")
    a=p.parse_args()
    print(json.dumps(build(a.source.resolve(),a.runtime.resolve(),a.toolchain,a.jobs) if a.action=="build"
                     else verify(a.runtime.resolve(),a.source_commit),sort_keys=True))

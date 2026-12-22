"""Run a native GPT-2 role artifact from pinned, label-free query input.

Use python -ISB and pass --client-sha256 from a trusted v2 build receipt.
The driver and tools/native_lm_release_profile.py belong to the trusted checkout.
"""

import argparse
from array import array
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import runpy
from time import monotonic


SCHEMA = "spiraltorch.bound_role_deployment_queries.v1"
VOCAB = 50_257
MAX_INPUT = 64 * 1024
MAX_ARTIFACT = 1024 * 1024
MAX_CACHE_VALUES = 1_000_000
MAX_QUERIES, MAX_TOKENS, MAX_SECONDS = 64, 256, 300
THREADS = ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS")
FOREIGN = {"numpy", "torch", "transformers"}
MODEL_FILES = {"config.json", "model.safetensors", "tokenizer.json"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def file_hash(path):
    with path.open("rb") as fp:
        h = sha256()
        for data in iter(lambda: fp.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def digest(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def model_id(s):
    return isinstance(s, str) and s.startswith("sha256:") and digest(s[7:])


def read_limited(path, cap):
    with path.open("rb") as f:
        data = f.read(cap + 1)
    require(len(data) <= cap, "deployment input exceeds byte limit")
    return data


def object_pairs(pairs):
    out = {}
    for k, v in pairs:
        require(k not in out, "duplicate JSON field: " + k)
        out[k] = v
    return out


def fields(obj, keys):
    require(isinstance(obj, dict) and set(obj) == set(keys.split()),
            "unexpected deployment fields")


def check_inputs(obj):
    fields(obj, "schema files base_identity geometry_identity geometry_options path binding axes queries")
    require(obj["schema"] == SCHEMA and model_id(obj["base_identity"])
            and model_id(obj["geometry_identity"]), "wrong deployment identity")
    require(isinstance(obj["files"], dict) and set(obj["files"]) == MODEL_FILES
            and all(digest(d) for d in obj["files"].values()), "unpinned model files")
    require(isinstance(obj["path"], str) and 0 < len(obj["path"]) <= 128
            and isinstance(obj["geometry_options"], dict), "wrong geometry parameters")
    fields(obj["geometry_options"], "initial_gate learnable_retention retention rotation strength")
    axes, binding = obj["axes"], obj["binding"]
    require(isinstance(axes, list) and 1 <= len(axes) <= 8 and
            all(type(i) is int and 0 <= i <= 32_767 for i in axes) and len(set(axes)) == len(axes),
            "invalid ordered axes")
    require(isinstance(binding, list) and len(binding) == 2 and
            all(type(i) is int and 0 <= i < MAX_TOKENS for i in binding) and binding[0] != binding[1],
            "invalid bound positions")
    queries = obj["queries"]
    require(isinstance(queries, list) and 1 <= len(queries) <= MAX_QUERIES, "wrong query count")
    for q in queries:
        fields(q, "prefix suffixes route")
        prefix, suffixes, route = q["prefix"], q["suffixes"], q["route"]
        require(isinstance(prefix, list) and len(prefix) > max(binding)
                and isinstance(suffixes, list) and len(suffixes) == 2, "wrong shared prefix or suffixes")
        fields(route, "position positive_id negative_id")
        require(all(type(v) is int and 0 <= v < VOCAB for v in route.values())
                and route["positive_id"] != route["negative_id"], "invalid route")
        for suffix in suffixes:
            require(isinstance(suffix, list) and suffix and len(prefix) + len(suffix) <= MAX_TOKENS
                    and len(prefix) <= route["position"] < len(prefix) + len(suffix)
                    and all(type(i) is int and 0 <= i < VOCAB for i in prefix + suffix),
                    "invalid label-free query")
    return obj


def read_inputs(path, pin):
    data = read_limited(path, MAX_INPUT)
    require(digest(pin) and sha256(data).hexdigest() == pin, "query input SHA-256 mismatch")
    return check_inputs(json.loads(data, object_pairs_hook=object_pairs))


def check_client(client, client_sha):
    profile = Path(__file__).resolve().parents[1] / "tools/native_lm_release_profile.py"
    fingerprint = runpy.run_path(str(profile))["client_digest"]
    require(digest(client_sha) and fingerprint(client) == client_sha,
            "Python client SHA-256 mismatch")


def load_native(client, extension_sha, client_sha):
    require(sys.flags.isolated and sys.flags.no_site and
            os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
            all(os.environ.get(k) == "1" for k in THREADS), "use isolated single-threaded CPU Python")
    require(sys.dont_write_bytecode and "spiraltorch" not in sys.modules, "use a fresh python -ISB")
    check_client(client, client_sha)
    ext = client.resolve() / "spiraltorch" / "spiraltorch.abi3.so"
    require(digest(extension_sha) and file_hash(ext) == extension_sha, "CPU extension SHA-256 mismatch")
    sys.path.insert(0, str(client.resolve()))
    import spiraltorch as st
    require(Path(sys.modules["spiraltorch.spiraltorch"].__file__).resolve() == ext and
            not FOREIGN & sys.modules.keys(), "unexpected inference runtime")
    return st


def load_model(st, snapshot, request):
    for name, want in sorted(request["files"].items()):
        require(file_hash(snapshot / name) == want, "wrong model asset: " + name)
    base = st.NativeCausalLm.from_gpt2(
        (snapshot / "config.json").read_text(encoding="utf-8"),
        st.SafeTensorArchive(snapshot / "model.safetensors"),
    ).with_readout_accumulator("f32").with_forward_readout_storage("original_packed")
    require(base.base_model_identity == request["base_identity"] and
            base.geometry_artifact_id is None and base.lora_artifact_id is None and
            base.host_gelu_tanh == "portable_libm_tanh_f32.v1" and
            base.host_attention_exp == "portable_libm_exp_f64.v1", "wrong frozen decoder")
    model = base.with_keyed_damped_prefix_transport(
        request["path"], json.dumps(request["geometry_options"], allow_nan=False),
    )
    require(model.geometry_artifact_id == request["geometry_identity"], "wrong frozen geometry")
    return model


def prepare_pair(model, request, q):
    prefix = model.prepare_bound_role_prefix(
        request["path"], q["prefix"], bind_positions=request["binding"],
        axes=request["axes"], max_cache_values=MAX_CACHE_VALUES,
    )
    return [prefix.bind_suffix(s, **q["route"]) for s in q["suffixes"]]


def encode_row(logits):
    require(len(logits) == VOCAB and all(math.isfinite(v) for v in logits),
            "invalid vocabulary row")
    buf = array("f", logits)
    require(buf.itemsize == 4, "expected binary32")
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tobytes()


def deploy(request_path, query_sha, artifact_path, expected_id, extension_sha, snapshot, client, dest, *, client_sha):
    started = monotonic()
    dest.mkdir(exist_ok=False)
    with (dest / "journal.jsonl").open("x", encoding="utf-8", buffering=1) as journal:
        def event(kind, **data):
            journal.write(json.dumps(dict(kind=kind, **data), allow_nan=False) + "\n")

        try:
            event("start", pid=os.getpid(), artifact_id=expected_id, query_sha256=query_sha,
                  client_sha256=client_sha, extension_sha256=extension_sha, driver_sha256=file_hash(Path(__file__)))
            request = read_inputs(request_path, query_sha)
            payload = read_limited(artifact_path, MAX_ARTIFACT)
            st = load_native(client, extension_sha, client_sha)
            artifact = st.NativeCausalLmBoundRoleArtifact.from_json(payload, expected_id=expected_id)
            require(artifact.artifact_id == expected_id, "wrong restored role identity")
            model = load_model(st, snapshot, request)
            event("restored", artifact_id=artifact.artifact_id, roles=len(artifact.role_parameters),
                  payload_sha256=sha256(payload).hexdigest(), queries=len(request["queries"]))
            with (dest / "logits.f32le").open("xb", buffering=0) as fp:
                for i, q in enumerate(request["queries"]):
                    event("query_start", pair=i)
                    for j, readout in enumerate(prepare_pair(model, request, q)):
                        raw = encode_row(artifact.role_logits(readout))
                        require(fp.write(raw) == len(raw), "incomplete vocabulary write")
                        event("row", pair=i, lane=j, sha256=sha256(raw).hexdigest())
            elapsed = monotonic() - started
            require(elapsed <= MAX_SECONDS and not FOREIGN & sys.modules.keys(),
                    "deployment budget or runtime changed")
            event("complete", seconds=elapsed, foreign_ml=[])
        except BaseException as err:
            event("failure", error=repr(err))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("query_sha256")
    parser.add_argument("artifact", type=Path)
    parser.add_argument("expected_id")
    parser.add_argument("extension_sha256")
    parser.add_argument("--client-sha256", required=True)
    for name in ("snapshot", "client", "destination"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    deploy(a.request, a.query_sha256, a.artifact, a.expected_id, a.extension_sha256,
           a.snapshot, a.client, a.destination, client_sha=a.client_sha256)


if __name__ == "__main__":
    main()

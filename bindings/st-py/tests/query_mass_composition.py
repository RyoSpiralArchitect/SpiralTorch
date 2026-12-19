# SPDX-License-Identifier: AGPL-3.0-or-later
"""Replay a trusted --compass-cross-run report without any decoder forwards."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess

import spiraltorch as st


def project(blend, maps, parent, x, y):
    """Compare individual and sequential constraints, sharing the raw candidates."""
    a, c = maps["coverage"], maps["controlled"]
    left = blend.pair_mass_logits(parent, x, a)
    right = blend.pair_mass_logits(parent, y, c)
    return {
        "coverage": left,
        "controlled": right,
        "coverage_then_controlled": blend.compose_pair_mass_logits(1, parent, x, a, y, c),
        "controlled_then_coverage": blend.compose_pair_mass_logits(1, parent, y, c, x, a),
    }


def logsum(logits):
    peak = max(logits)
    return peak + math.log(math.fsum(math.exp(x - peak) for x in logits))


def check_rows(blend, plan, raw, split, peer, errors):
    accum = {}
    intact = {}
    names = ("parent", "coverage/raw", "controlled/raw")
    assert len(plan[split]) == 3072
    for i, (prompt, *rows) in enumerate(
        zip(plan[split], *(raw[name] for name in names), strict=True)
    ):
        assert all(len(r) == 8 for r in rows)
        target = prompt[-1]
        out = project(blend, plan["maps"], *(r + [0.0] * 170 for r in rows))
        for name, logits in out.items():
            assert len(logits) == 178 and not any(logits[8:])
            expected = next(peer)
            assert all(math.isfinite(z) for z in (*expected, *logits[:8]))
            for x, y in zip(expected, logits[:8], strict=True):
                errors["clients"] = max(errors["clients"], abs(x - y))
            s = accum.setdefault(name, dict(nll=0.0, correct=0, complete_quartets=0))
            s["nll"] += (logsum(logits) - logits[target]) / len(plan[split])
            hit = logits[target] > max(logits[:target] + logits[target + 1:])
            s["correct"] += hit
            intact[name] = hit if i % 4 == 0 else intact[name] and hit
            if i % 4 == 3:
                s["complete_quartets"] += intact[name]

        # Scoring knows the eight-label schema, not used to choose the maps.
        a, c, combined = (out[k] for k in ("coverage", "controlled", "coverage_then_controlled"))
        norm_a, norm_new = logsum(a), logsum(combined)
        for j in range(4):
            mass_a, mass_c, mass_new = (
                logsum((v[j], v[j + 4])) for v in (a, c, combined)
            )
            errors["symbol"] = max(
                errors["symbol"], abs((mass_a - norm_a) - (mass_new - norm_new))
            )
            for k in (j, j + 4):
                errors["bit"] = max(
                    errors["bit"], abs((c[k] - mass_c) - (combined[k] - mass_new))
                )
    return accum


def replay(report, digest, wasm):
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    with report.open("rb") as source:
        data = source.read(32 * 1024 * 1024 + 1)
    if len(data) > 32 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("expected a pinned cross report of at most 32 MiB")
    payload = json.loads(data)
    plan = payload["plan"]
    assert plan["schema"] == "st.query_compass_cross.v1"
    groups = payload["groups"]["orders"]
    assert [g["seed"] for g in groups] == [17, 41, 97]
    peer_script = Path(__file__).resolve().parents[2] / "st-wasm/tests/query_mass_composition.cjs"
    peer_bytes = subprocess.run(
        ["node", str(peer_script), str(wasm.resolve())],
        input=data, stdout=subprocess.PIPE, check=True, timeout=180,
    ).stdout
    assert len(peer_bytes) == 3 * 2 * 3072 * 4 * 8 * 4
    peer = struct.iter_unpack("<8f", peer_bytes)
    archive = st.SafeTensorArchive.from_bytes(bytes(plan["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(plan["config"]), archive)
    anchor = plan["anchor"]
    blend = model.restore_query_blend(bytes(anchor["checkpoint"]), anchor["id"])
    errors = dict(clients=0.0, symbol=0.0, bit=0.0)
    results = []
    for g in groups:
        scores = {}
        for split in ("conflict", "agree"):
            scores[split] = check_rows(blend, plan, g[split], split, peer, errors)
            for arm in ("coverage", "controlled"):
                old = g["scores"][arm + "/" + arm][split]
                new = scores[split][arm]
                assert abs(new["nll"] - old["nll"]) <= 1e-6
                assert all(new[k] == old[k] for k in ("correct", "complete_quartets"))
        results.append(dict(seed=g["seed"], **scores))
    assert next(peer, None) is None and max(errors.values()) <= 1e-5, errors
    return dict(source_sha256=digest, max_error=errors, orders=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("wasm", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.report, args.sha256, args.wasm), allow_nan=False))

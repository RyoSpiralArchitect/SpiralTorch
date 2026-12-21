# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check row guards on stored conditional-binding outputs without another decoder read."""

import argparse
import base64
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path

import spiraltorch as st

from query_mass_calibration import padded
from query_mass_distill import VOCAB, compact, pinned
from query_pair_binding import PAIRS, SEEDS, STRIDE, WIDTH
from query_pair_commitment import CHANNELS


def winners(row):
    # A ninth sentinel represents all remaining 170 zero logits.
    values = [*row, 0.]
    peak = max(values)
    return tuple(i for i, v in enumerate(values) if v == peak)


def packed(values):
    return struct.pack(f"<{len(values)}f", *values)


def check(policy, panel, record, w, counts, digest):
    n = len(panel["base"])
    assert n == 2048
    raw = padded(panel["base"])
    f = struct.unpack(f"<{n*STRIDE}f", base64.b64decode(panel["features"], validate=True))
    assert policy.binding_pair_commitments(n, raw, PAIRS, f) == panel["commitments"]
    for channel in CHANNELS:
        settings = record["fits"][channel]
        ref, gains = settings["global_gain"], settings["profile"]
        scores = panel["channels"][channel]["logits"]
        for arm, pair in (("scalar", (ref, ref)), ("profile", gains)):
            z = policy.profiled_binding_logits(n, raw, PAIRS, f, w, pair)
            assert packed(z) == packed(padded(scores[arm]))
        guarded = policy.guarded_binding_logits(n, raw, PAIRS, f, w, gains, ref)
        assert len(guarded) == n*VOCAB
        digest.update(packed(guarded))
        for a, b, output in zip(scores["scalar"], scores["profile"], compact(guarded), strict=True):
            different = winners(a) != winners(b)
            assert packed(output) == packed(a if different else b)
            counts[channel] += int(different)
            counts["checked"] += 1


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cross", "binding", "fit", "scores"):
        parser.add_argument(key)
        parser.add_argument(key + "_sha256")
    args = parser.parse_args()
    cross = pinned(args.cross, args.cross_sha256)
    parent = pinned(args.binding, args.binding_sha256)
    fit = pinned(args.fit, args.fit_sha256)
    with Path(args.scores).open("rb") as stream:
        raw = stream.read(64 * 1024 * 1024 + 1)
    if len(raw) > 64 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != args.scores_sha256:
        raise ValueError("expected the pinned score file, up to 64 MiB uncompressed")
    score = json.loads(raw)
    assert score["schema"] == "st.query_pair_commitment.score.v1"
    assert score["fit_sha256"] == args.fit_sha256 and score["source"] == fit["source"]
    assert fit["source"]["cross"] == args.cross_sha256 and fit["source"]["binding"] == args.binding_sha256
    plan = cross["plan"]
    archive = st.SafeTensorArchive.from_bytes(bytes(plan["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(plan["config"]), archive)
    gate = model.query_geometry(0, [0.] * (WIDTH+1), curvature=-1., radius=0.8, raw_gain=2., decay=0.5)
    policy = gate.blend(gate, gate, [0.] * 6)
    counts, digest = Counter(), hashlib.sha256()
    for seed, src, record, obs in zip(SEEDS, parent["orders"], fit["orders"], score["orders"], strict=True):
        assert seed == src["seed"] == record["seed"] == obs["seed"]
        assert src["parent"] == record["parent"] == obs["parent"]
        assert len(obs["panels"]) == 4
        for panel in obs["panels"].values():
            check(policy, panel, record, src["weights"], counts, digest)
    print(json.dumps(dict(fallbacks=counts, output_sha256=digest.hexdigest()), sort_keys=True))


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Strip targets, oracle frames, logits and V support from synthetic training observations."""

import argparse
import base64
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path


def load(path, pin):
    with Path(path).open("rb") as stream:
        raw = stream.read(32 * 1024 * 1024 + 1)
    if len(raw) > 32 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("unrecognized synthetic input")
    return json.loads(raw)


def strip(features):
    assert len(features) == 4096 * 52
    return [v for i in range(128) for v in [*features[i*52:i*52+48], 0., 0., 0., 0.]]


def prepare(cross, binding, frame, pins):
    assert binding["schema"] == "st.query_pair_binding.fit.v1"
    assert frame["schema"] == "st.query_pair_frame.fit.v1"
    assert frame["source"]["binding"] == pins["binding"]
    plan = cross["plan"]
    assert plan["config"]["n_embd"] == 24 and plan["config"]["n_head"] == 1
    rows = binding["train"][:128]
    # The opposite cue has identical non-cue fields (excluding the label).
    for i, row in enumerate(rows):
        a, cue, x, y, b = row[:5]
        assert rows[i ^ 2][:5] == [a, cue ^ 1, x, y, b]
    assert set(Counter((r[1], (r[2]-8)//8 % 2) for r in rows).values()) == {32}
    orders = []
    for pin, old, rotated in zip(plan["parent_ids"], binding["orders"], frame["orders"], strict=True):
        assert old["parent"] == pin == rotated["parent"] and old["seed"] == rotated["seed"]
        targets = []
        for name in ("quarter", "dense"):
            data = base64.b64decode(rotated[name]["features"], validate=True)
            targets.append(strip(struct.unpack("<212992f", data)))
        orders.append(dict(parent=pin, seed=old["seed"], weights=old["weights"],
                           source=strip(old["features"]), targets=targets))
    return dict(schema="st.query_pair_anchors.v1", pins=pins, config=plan["config"],
                archive=plan["archive"], orders=orders)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    keys = ("cross", "binding", "frame")
    for key in keys:
        parser.add_argument(key)
        parser.add_argument(key + "_sha256")
    args = vars(parser.parse_args())
    pins = {k: args[k + "_sha256"] for k in keys}
    inputs = {k: load(args[k], pins[k]) for k in keys}
    print(json.dumps(prepare(**inputs, pins=pins), allow_nan=False, separators=(",", ":")))

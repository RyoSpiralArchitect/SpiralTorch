# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fit and separately score single-blend students on a pinned synthetic cross report."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import spiraltorch as st

BATCH = 128
VOCAB = 178
ARMS = ("ce", "distilled")


def pinned(path, sha256):
    with Path(path).open("rb") as stream:
        raw = stream.read(32 * 1024 * 1024 + 1)
    if len(raw) > 32 * 1024 * 1024 or hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("expected a trusted artifact of at most 32 MiB")
    return json.loads(raw)


def restore(model, saved):
    pin = (bytes(saved["checkpoint"]), saved["id"])
    blend = model.restore_query_blend(*pin)
    assert blend.checkpoint_with_id() == pin
    return blend


def compose(blend, maps, parent, x, y):
    return blend.compose_pair_mass_logits(
        BATCH, parent, x, maps["coverage"], y, maps["controlled"]
    )


def compact(logits):
    """The constructed decoder has exactly eight nonzero vocabulary rows."""
    assert len(logits) % VOCAB == 0
    packed = []
    for i in range(0, len(logits), VOCAB):
        assert not any(logits[i + 8:i + VOCAB])
        packed.append(logits[i:i + 8])
    return packed


def fit(model, plan, order, teachers):
    parent, x, y = (restore(model, t) for t in teachers)
    assert [t["arm"] for t in teachers[1:]] == ["coverage", "controlled"]
    parent_pin = parent.checkpoint_with_id()
    assert all(b.without_amplitude_interaction().checkpoint_with_id() == parent_pin for b in (x, y))
    students = {arm: parent.with_amplitude_interaction() for arm in ARMS}
    traces = {arm: [] for arm in ARMS}
    targets = []
    for start in range(0, 8192, BATCH):
        rows = [plan["train"][i] for i in order["indices"][start:start + BATCH]]
        ids = [t for row in rows for t in row[:4]]
        shape = [BATCH, 4]
        teacher = compose(
            parent, plan["maps"],
            *(b.forward(ids, shape, last_only=True)[0] for b in (parent, x, y)),
        )
        targets.extend(compact(teacher))
        # The CE control scores only the final answer; no binary competition.
        windows = [t for row in rows for t in row]
        for arm, policy in students.items():
            if arm == "ce":
                loss = policy.paired_loss_gradients(windows, [BATCH, 5], pair_mix=0.0)
            else:
                loss = policy.distill_loss_gradients(ids, shape, teacher)
            assert loss.target_tokens == BATCH
            updated = loss.step_amplitude_interaction_at_distance(1 / 64)
            students[arm] = updated
            traces[arm].append(dict(loss=loss.loss, gradients=loss.gradients, parameters=updated.parameters))

    fits = {}
    for arm, policy in students.items():
        assert policy.without_amplitude_interaction().checkpoint_with_id() == parent_pin
        ck, pin = policy.checkpoint_with_id()
        fits[arm] = dict(id=pin, checkpoint=list(ck), trace=traces[arm])
        restore(model, fits[arm])
    return dict(seed=order["seed"], parent=parent_pin[1], targets=targets, fits=fits)


def target_rows(plan, raw, blend):
    # Evaluation targets use stored teacher outputs, never new teacher forwards.
    def padded(rows):
        return [v for r in rows for v in r + [0.0] * (VOCAB - 8)]

    targets = []
    for i in range(0, 3072, BATCH):
        inputs = [padded(raw[k][i:i+BATCH]) for k in ("parent", "coverage/raw", "controlled/raw")]
        targets.extend(compact(compose(blend, plan["maps"], *inputs)))
    return targets


def distribution(row):
    # The 170 omitted logits are zero, not excluded from the softmax.
    log_z = math.log(170 + math.fsum(math.exp(z) for z in row))
    return log_z, [math.exp(z - log_z) for z in row]


def measure(rows, predictions, targets):
    nll, kl, symbols, bits, hits = [], [], [], [], []
    for r, z, t in zip(rows, predictions, targets, strict=True):
        j = r[-1]
        log_z, _ = distribution(z)
        log_t, probs = distribution(t)
        nll.append(log_z - z[j])
        kl.append(log_z - log_t + math.fsum(p * (y - x) for p, x, y in zip(probs, z, t)))
        hits.append(z[j] > max([0.0] + z[:j] + z[j + 1:]))
        # High-radius current-source prompts of the switch fixture.
        if (r[3] - 138) // 20 == 1 and (r[3] - 138) % 5 == 4:
            bit = math.log1p(math.exp(z[j ^ 4] - z[j]))
            bits.append(bit)
            symbols.append(math.log(sum(math.exp(v) for v in z)) - z[j] - bit)
    assert len(bits) == 512 and len(hits) == 3072
    return dict(
        nll=math.fsum(nll) / len(nll), kl=math.fsum(kl) / len(kl),
        bit=math.fsum(bits) / len(bits), symbol=math.fsum(symbols) / len(symbols),
        hits=sum(hits), complete=sum(all(hits[i:i+4]) for i in range(0, len(hits), 4)),
    )


def score(model, plan, group, saved):
    assert group["seed"] == saved["seed"] and saved["parent"] == group["fits"][0]["id"]
    students = {arm: restore(model, saved["fits"][arm]) for arm in ARMS}
    for policy in students.values():
        assert policy.without_amplitude_interaction().checkpoint_with_id()[1] == saved["parent"]
    result = {}
    for split in ("conflict", "agree"):
        rows = plan[split]
        targets = target_rows(plan, group[split], students["distilled"])
        logits = {"parent": group[split]["parent"]}
        for arm, policy in students.items():
            logits[arm] = [
                compact(policy.forward(row[:4], [1, 4], last_only=True)[0])[0]
                for row in rows
            ]
        metrics = {arm: measure(rows, z, targets) for arm, z in logits.items()}
        result[split] = dict(metrics=metrics, logits={arm: logits[arm] for arm in ARMS})
    c, a = (result[k]["metrics"] for k in ("conflict", "agree"))
    d = "distilled"
    fidelity = all(c[d]["kl"] + a[d]["kl"] < c[b]["kl"] + a[b]["kl"] for b in ("ce", "parent"))
    quality = all(
        c[d]["nll"] < c[b]["nll"] and a[d]["nll"] <= a[b]["nll"] + 1e-6
        and all(s[d]["complete"] >= s[b]["complete"] for s in (c, a))
        for b in ("ce", "parent")
    )
    return dict(seed=saved["seed"], fidelity=fidelity, quality=quality, **result)


def main():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("sha256")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit", action="store_true")
    mode.add_argument("--score", nargs=2, metavar=("FITS", "FITS_SHA256"))
    args = parser.parse_args()
    cross = pinned(args.report, args.sha256)
    plan = cross["plan"]
    assert plan["schema"] == "st.query_compass_cross.v1"
    groups, orders = cross["groups"]["orders"], plan["orders"]
    assert len(plan["train"]) == 8192 and len(groups) == len(orders) == 3
    for seed, group, order, pin in zip((17, 41, 97), groups, orders, plan["parent_ids"], strict=True):
        assert group["seed"] == order["seed"] == seed and group["fits"][0]["id"] == pin
        assert sorted(order["indices"]) == list(range(8192))
    archive = st.SafeTensorArchive.from_bytes(bytes(plan["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(plan["config"]), archive)
    result = dict(source_sha256=args.sha256)
    if args.fit:
        result["schema"] = "st.query_mass_distill.fit.v1"
        result["orders"] = [fit(model, plan, o, g["fits"]) for o, g in zip(orders, groups)]
    else:
        fitted = pinned(*args.score)
        assert fitted["source_sha256"] == args.sha256 and fitted["schema"] == "st.query_mass_distill.fit.v1"
        result["schema"] = "st.query_mass_distill.score.v1"
        result["fits_sha256"] = args.score[1]
        result["orders"] = [
            score(model, plan, g, s) for g, s in zip(groups, fitted["orders"], strict=True)
        ]
        for name in ("fidelity", "quality"):
            result[name] = all(o[name] for o in result["orders"])
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()

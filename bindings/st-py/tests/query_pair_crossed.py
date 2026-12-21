# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross source affinity and item pressure using stored synthetic training reads only."""

import argparse
import json
import math

import spiraltorch as st

from query_mass_calibration import padded
from query_mass_distill import compact, pinned, restore
from query_pair_binding import PAIRS, SEEDS, STRIDE, digest, measure
from query_pair_commitment import other, subset
from query_pair_concordance import pack
from query_pair_design import decode
from query_pair_exposure import stronger

LAWS = ("source", "pressure", "uniform")
HEADS = ("endpoint", "opposition", "affinity", "reversed")


def cross_inputs(policy, rows, reads, features, weights, *, fit):
    # Split the two item combinations before crossing, not individual switches.
    ids = [i for i, row in enumerate(rows) if row[2] % 2 == int(not fit)]
    assert len(ids) == 512
    levels = (.2, .8) if fit else (.3, .7)
    return intervene(policy, rows, reads, features, weights, ids, levels)


def intervene(policy, rows, reads, features, weights, ids, levels):
    assert all(j == i + 1 and i % 2 == 0 for i, j in zip(ids[::2], ids[1::2], strict=True))
    assert len(levels) == 2 and 0 < levels[0] < levels[1] <= 1
    part = [rows[i] for i in ids]
    requested = [t for t in levels for _ in part]
    n = len(requested)
    source = padded([reads[i] for i in ids]) * 2
    f = [x for i in ids for x in features[i]] * 2
    z = policy.binding_source_affinity_logits(n, source, PAIRS, requested)
    t = policy.binding_source_affinities(n, z, PAIRS)
    assert max(map(abs, (a-b for a, b in zip(requested, t, strict=True)))) <= 1e-5
    def axis(values):
        return policy.binding_pair_concordances(n, values, PAIRS, f, weights)
    c = axis(z)
    assert max(abs(x-y) for x, y in zip(c, axis(source), strict=True)) <= 1e-5
    for new, old in zip(compact(z), compact(source), strict=True):
        for i in range(4):
            assert (new[i]-new[i+4])*(old[i]-old[i+4]) > 0
            def mass(row):
                return max(row[i], row[i+4]) + math.log1p(math.exp(-abs(row[i]-row[i+4])))
            assert abs(mass(new)-mass(old)) <= 1e-5
    info = dict(indices=ids, levels=levels, base=pack(compact(z)), affinity=t, concordance=c)
    return part * 2, z, f, info


def flips(rows, law):
    counts = {
        "source": [0]*(len(rows)//2) + [2]*(len(rows)//2),
        "pressure": [2*int(row[2] >= 72) for row in rows],
        "uniform": [1]*len(rows),
    }[law]
    assert sum(counts) == len(rows)
    return counts


def train_heads(policy, batch, w, r):
    rows, z, f, info = batch
    results = {}
    for law in LAWS:
        counts = flips(rows, law)
        y = [other(row) if j < count else row[-1]
             for j in range(8) for row, count in zip(rows, counts, strict=True)]
        args = (len(y), z*8, y, PAIRS, f*8, w)
        heads = dict(
            endpoint=policy.fit_pair_binding_opposition(*args, reference_gain=r),
            opposition=policy.fit_pair_binding_curve(*args, reference_gain=r),
            affinity=policy.fit_pair_binding_curve(*args, reference_gain=r,
                                                   coordinates=info["affinity"]*8),
        )
        assert all(g[0] == r and all(-1 <= v <= 1 for v in g) for g in heads.values())
        results[law] = heads
    return results


def compare(policy, batch, w, heads):
    rows, z, f, info = batch
    n = len(rows)
    args = (n, z, PAIRS, f, w)
    t = info["affinity"]
    opposite = t[n//2:] + t[:n//2]
    result = {}
    for law, g in heads.items():
        counts = flips(rows, law)
        out = {}
        values = (
            policy.opposition_binding_logits(*args, g["endpoint"]),
            policy.curved_binding_logits(*args, g["opposition"]),
            policy.curved_binding_logits(*args, g["affinity"], coordinates=t),
            policy.curved_binding_logits(*args, g["affinity"], coordinates=opposite),
        )
        for name, logits in zip(HEADS, values, strict=True):
            scores = compact(logits)
            metrics, _ = measure(rows, scores)
            extra = math.fsum(k/8*(s[row[-1]]-s[other(row)])
                              for row, k, s in zip(rows, counts, scores, strict=True))
            out[name] = dict(metrics, risk=metrics["nll"]+extra/n, logits=pack(scores))
        result[law] = out
    return result


def read_inputs(description, extra=(), *, argv=None):
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser(description=description)
    names = ("cross", "binding", "exposure", *extra)
    for name in names:
        parser.add_argument(name)
        parser.add_argument(name+"_sha256")
    args = vars(parser.parse_args(argv))
    pins = {k: args[k+"_sha256"] for k in names}
    return pins, [pinned(args[k], pins[k]) for k in names]


def frozen_parents(pins, cross, binding, exposure):
    assert cross["plan"]["schema"] == "st.query_compass_cross.v1"
    assert binding["schema"] == "st.query_pair_binding.fit.v1"
    assert exposure["schema"] == "st.query_pair_exposure.fit.v1"
    source = exposure["source"]
    assert source["binding"] == pins["binding"] and source["cross"] == pins["cross"]
    assert binding["source"]["temper"] == source["temper"]
    ids = subset(binding["train"])
    rows = stronger([binding["train"][i] for i in ids])
    assert ids == source["indices"] and digest(rows) == source["strong"]
    plan = cross["plan"]
    assert plan["maps"]["controlled"] == PAIRS
    archive = st.SafeTensorArchive.from_bytes(bytes(plan["archive"]))
    model = st.NativeCausalLm.from_gpt2(json.dumps(plan["config"]), archive)
    jobs = zip(SEEDS, plan["parent_ids"], cross["groups"]["orders"],
               binding["orders"], exposure["orders"], strict=True)
    for seed, parent, saved, trained, prior in jobs:
        assert seed == saved["seed"] == trained["seed"] == prior["seed"]
        assert parent == saved["fits"][0]["id"] == trained["parent"] == prior["parent"]
        policy = restore(model, saved["fits"][0])
        w = trained["weights"]
        r = prior["fits"]["original"]["uniform"]["curve"][0]
        assert r > 0 and all(g["curve"][0] == r for arm in prior["fits"].values()
                             for g in arm.values())
        f = decode(prior["features"], STRIDE, len(ids))
        assert all(row == trained["features"][i*STRIDE:i*STRIDE+STRIDE]
                   for i, row in zip(ids, f, strict=True))
        base = decode(prior["strong"], 8, len(ids))
        yield seed, parent, policy, rows, base, f, w, r
        assert policy.checkpoint_with_id() == (bytes(saved["fits"][0]["checkpoint"]), parent)


def main():
    pins, inputs = read_inputs(__doc__)
    report = dict(schema="st.query_pair_crossed.v1", source=pins, orders=[])
    for seed, parent, policy, rows, base, f, w, r in frozen_parents(pins, *inputs):
        train = cross_inputs(policy, rows, base, f, w, fit=True)
        heads = train_heads(policy, train, w, r)
        check = cross_inputs(policy, rows, base, f, w, fit=False)
        result = compare(policy, check, w, heads)
        report["orders"].append(dict(seed=seed, parent=parent, train=train[-1], check=check[-1],
                                     fits=heads, outputs=result))
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()

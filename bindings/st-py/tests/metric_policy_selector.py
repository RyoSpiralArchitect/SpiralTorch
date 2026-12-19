"""A constructed two-slot retrieval test. No pretrained weights or tokenizer."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy
import struct

comparison = runpy.run_path(str(Path(__file__).with_name("metric_comparison.py")))
comparison_args = comparison["comparison_args"]
compare = comparison["compare"]
error = comparison["error"]

D = 18
VOCAB = 8
TOL = comparison["TOL"]


def weights(*, cue_variants=(), distractors=None, value_views=(), value_links=None):
    """Minimal tied decoder. Each optional (overlap, roles) adds six value IDs."""
    width = D + 12 * len(value_views)
    header = {}
    data = bytearray()

    def tensor(name, shape, entries=()):
        start = len(data)
        data.extend(bytes(4 * math.prod(shape)))
        for i, x in entries:
            struct.pack_into("<f", data, start + 4 * i, x)
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])

    def pair(row, axis, x):
        i = row * width + axis
        return [(i, x), (i + 1, -x)]

    tokens = [e for i in range(6) for e in pair(i, 2 * i, 1)]
    cues = pair(6, 12, -1) + pair(7, 12, 1)
    if distractors is None:
        distractors = [v / 2 for v in cue_variants]
    for i, (amplitude, extra) in enumerate(zip(cue_variants, distractors, strict=True), VOCAB):
        cues.extend(pair(i, 12, amplitude) + pair(i, 16, extra))
    size = VOCAB + len(cue_variants)
    links = dict(value_links or {})
    for group, (rho, roles) in enumerate(value_views):
        if not -1 < rho < 1 or sorted(roles) != list(range(6)):
            raise ValueError("need a proper overlap and a permutation of six roles")
        # A linked view also shares one earlier group's role-matched axis.
        source, share = links.pop(group, (None, 0.0))
        if source is not None and (type(source) is not int or not 0 <= source < group):
            raise ValueError("value links must refer to an earlier group")
        if not rho**2 + share**2 < 1 or (source is None and share):
            raise ValueError("linked value needs a private residual")
        for offset, role in enumerate(roles):
            slot = group * 6 + offset
            tokens.extend(pair(size + slot, 2 * role, rho))
            if source is not None:
                match = source * 6 + value_views[source][1].index(role)
                tokens.extend(pair(size + slot, D + 2 * match, share))
            tokens.extend(pair(size + slot, D + 2 * slot, math.sqrt(1 - rho**2 - share**2)))
    if links:
        raise ValueError("unknown linked value group")
    tensor("wte.weight", [size + 6 * len(value_views), width], tokens + cues)
    tensor("wpe.weight", [4, width], pair(0, 14, 1) + pair(1, 14, -1) + pair(2, 16, 1))
    values = [*range(12), *range(D, width)]
    for ln in ("h.0.ln_1", "h.0.ln_2", "ln_f"):
        axes = values if ln == "ln_f" else range(width)
        tensor(ln + ".weight", [width], [(i, 1) for i in axes])
        tensor(ln + ".bias", [width])
    q = [(12 * 3 * width, 1)]
    v = [(i * 3 * width + 2 * width + i, 1) for i in values]
    tensor("h.0.attn.c_attn.weight", [width, 3 * width], q + v)
    tensor("h.0.attn.c_attn.bias", [3 * width])
    tensor("h.0.attn.c_proj.weight", [width, width], [(i * width + i, 2) for i in values])
    tensor("h.0.attn.c_proj.bias", [width])
    for name, a, b in [("c_fc", width, 4 * width), ("c_proj", 4 * width, width)]:
        tensor(f"h.0.mlp.{name}.weight", [a, b])
        tensor(f"h.0.mlp.{name}.bias", [b])
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + data


def plan(archive, learn_chart=False):
    train, test = [], []
    for a, b in itertools.permutations(range(6), 2):
        split = train if max(a, b) < 4 else test
        split.extend([[a, b, 6, a], [a, b, 7, b]])
    p = dict(
        config=dict(
            model_type="gpt2",
            vocab_size=VOCAB,
            n_positions=4,
            n_embd=D,
            n_head=1,
            n_layer=1,
        ),
        sha256=hashlib.sha256(archive).hexdigest(),
        chart=[1.125] + [0.0] * 14 + [0.875, 0.0, -0.25, 0.0],
        radius=0.98,
        raw_gain=1.0,
        decay=0.5,
        steps=16,
        min_margin=0.1,
        tolerance=TOL,
        rates={"offset": [1, 0], "energy": [1, 1], "slope": [0, 1], "both": [1, 1]},
        windows=[x for row in train for x in row],
        labels=[x for row in train for x in [-100, -100, -100, row[-1]]],
        prompts=[row[:3] for row in test],
        answers=[row[-1] for row in test],
    )
    if learn_chart:
        # The request starts at the affine midpoint. Both distance channels
        # prefer slot one here, for every possible query gate.
        p["chart"][17] = 0.0
        p["steps"] = 32
        p["sources"] = {
            name: "position" for name in ("gate", "chart", "energy", "joint")
        }
        p["sources"]["combined"] = "combined"
        p["rates"] = {  # chart, policy; gains and curvature are fixed
            "gate": [0, 1],
            "chart": [1 / 256, 0],
            "energy": [1 / 256, 1],
            "joint": [1 / 256, 1],
            "combined": [1 / 256, 0],
        }
    return p


def native(p, archive):
    import spiraltorch as st

    model = st.NativeCausalLm.from_gpt2(
        json.dumps(p["config"]), st.SafeTensorArchive.from_bytes(archive)
    )
    chart = model.metric_encoder(
        0, 1, p["chart"], [p["raw_gain"]], curvature=-1, radius=p["radius"]
    )
    batch = len(p["windows"]) // 4
    ids = list(itertools.chain.from_iterable(p["prompts"]))
    results = {}
    for mode, rates in p["rates"].items():
        energy = mode == "energy"
        factory = model.query_energy if energy else model.query_geometry
        controls = dict(
            curvature=-1, radius=p["radius"], raw_gain=p["raw_gain"], decay=p["decay"]
        )
        gate = factory(0, [0.0] * (2 if energy else D + 1), **controls)
        learn = "sources" in p
        start = chart.with_chart_source(p["sources"][mode]) if learn else chart
        encoder = start.with_query_policy(gate)
        trace = []
        for _ in range(p["steps"]):
            loss = encoder.loss_gradients(p["windows"], [batch, 4], labels=p["labels"])
            if loss.target_tokens != batch:
                raise ValueError("unexpected number of active labels")
            trace.append(loss.loss)
            if learn:
                encoder = loss.sgd_joint(rates[0], 0, 0, rates[1])
            else:
                encoder = loss.sgd_policy(*rates)
        z, mix = encoder.forward(ids, [len(p["prompts"]), 3])
        cached, branches = [], []
        for a, b in zip(p["prompts"][::2], p["prompts"][1::2], strict=True):
            prefix = encoder.prefill(a[:2])
            for prompt in [a, b]:
                suffix = prefix.with_suffix(prompt[2:])
                cached.extend(suffix.next_logits())
                branches.extend(suffix.last_weights)
        results[mode] = dict(
            trace=trace,
            params=encoder.policy_parameters,
            logits=z,
            mix=mix,
            cached=cached,
            branches=branches,
        )
        if learn:
            shape = [len(p["prompts"]), 3]
            if encoder.chart_source != p["sources"][mode]:
                raise ValueError("chart source changed during training")
            results[mode].update(
                chart=encoder.parameters, coords=encoder.coordinates(ids, shape)
            )
            if mode == "joint":
                learned = factory(0, encoder.policy_parameters, **controls)
                results[mode].update(
                    reset_chart=start.with_query_policy(learned).logits(ids, shape),
                    reset_gate=encoder.with_query_policy(gate).logits(ids, shape),
                )
    return results


def predictions(p, z):
    if len(z) != VOCAB * len(p["answers"]) or not all(map(math.isfinite, z)):
        raise ValueError("invalid last logits")
    rows = [z[i : i + VOCAB] for i in range(0, len(z), VOCAB)]
    margins = [
        row[y] - max(row[:y] + row[y + 1 :])
        for row, y in zip(rows, p["answers"], strict=True)
    ]
    hits = [v > 0 for v in margins]
    pairs = sum(a and b for a, b in zip(hits[::2], hits[1::2], strict=True))
    cue_delta = max(error(a, b) for a, b in zip(rows[::2], rows[1::2], strict=True))
    return dict(
        correct=sum(hits), pairs=pairs, min_margin=min(margins), cue_delta=cue_delta
    )


def chart_check(p, mode, r, stats):
    coords = r["coords"]
    if len(coords) != 3 * len(p["prompts"]):
        raise ValueError("invalid coordinate shape")
    spread = error(coords, coords[:3] * len(p["prompts"]))
    displacement = error(p["chart"], r["chart"])
    stats.update(coord_spread=spread, chart_change=displacement)
    chart_rate, policy_rate = p["rates"][mode]
    if bool(chart_rate) != bool(displacement) or bool(policy_rate) != any(r["params"]):
        return False
    if mode == "combined":
        # This diagnostic can route via the cue in the coordinate map itself.
        return True
    if spread > TOL:
        return False
    if mode == "joint":
        for key in ("reset_chart", "reset_gate"):
            stats[key] = predictions(p, r[key])
            if stats[key]["pairs"] or stats[key]["correct"] > len(p["answers"]) // 2:
                return False
        return stats["min_margin"] >= p["min_margin"] and r["trace"][-1] < r["trace"][0]
    if mode != "gate" and stats["cue_delta"] > TOL:
        return False
    return stats["pairs"] == 0 and stats["correct"] <= len(p["answers"]) // 2


def score(p, mode, r):
    z, mix = r["logits"], r["mix"]
    n = len(p["answers"])
    if len(mix) != 6 * n or len(r["trace"]) != p["steps"]:
        raise ValueError("unexpected head shape or step count")
    read = [x for i, x in enumerate(mix) if i % 6 >= 4]
    delta = max(error(z, r["cached"]), error(read, r["branches"]))
    stats = predictions(p, z)
    if "sources" in p:
        passed = chart_check(p, mode, r, stats)
    elif mode in ("offset", "energy"):
        passed = (
            stats["cue_delta"] <= TOL
            and stats["pairs"] == 0
            and stats["correct"] <= n // 2
        )
    else:
        passed = (
            stats["min_margin"] >= p["min_margin"] and r["trace"][-1] < r["trace"][0]
        )
    return dict(
        **stats,
        mean_mix=[math.fsum(read[i::4]) * 2 / n for i in (0, 2)],
        cache_error=delta,
        passed=passed and delta <= TOL,
    )


def evaluate(p, results):
    scores = {mode: score(p, mode, results[mode]) for mode in p["rates"]}
    return dict(
        scores=scores,
        passed=all(row["passed"] for row in scores.values()),
        observations=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    parser.add_argument(
        "--learn-chart", action="store_true", help="compare chart and gate learning"
    )
    args = comparison_args(parser, __file__)
    archive = weights()
    p = plan(archive, args.learn_chart)
    if args.plan:
        print(json.dumps(p))
        return
    args.compare(p, archive, args.wasm, native, evaluate, "metric_policy_selector.cjs")


if __name__ == "__main__":
    main()

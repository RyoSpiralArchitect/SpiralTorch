"""A constructed two-slot retrieval test. No pretrained weights or tokenizer."""

import argparse
import base64
import hashlib
import itertools
import json
import math
from pathlib import Path
import struct
import subprocess

D = 18
VOCAB = 8
TOL = 1e-5


def weights():
    """Minimal tied GPT-2 archive. Only V carries values; only Q sees the cue."""
    header = {}
    data = bytearray()

    def tensor(name, shape, entries=()):
        start = len(data)
        data.extend(bytes(4 * math.prod(shape)))
        for i, x in entries:
            struct.pack_into("<f", data, start + 4 * i, x)
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(data)])

    def pair(row, axis, x):
        i = row * D + axis
        return [(i, x), (i + 1, -x)]

    tokens = [e for i in range(6) for e in pair(i, 2 * i, 1)]
    tensor("wte.weight", [VOCAB, D], tokens + pair(6, 12, -1) + pair(7, 12, 1))
    tensor("wpe.weight", [4, D], pair(0, 14, 1) + pair(1, 14, -1) + pair(2, 16, 1))
    for ln, width in [("h.0.ln_1", D), ("h.0.ln_2", D), ("ln_f", 12)]:
        tensor(ln + ".weight", [D], [(i, 1) for i in range(width)])
        tensor(ln + ".bias", [D])
    q = [(12 * 3 * D, 1)]
    v = [(i * 3 * D + 2 * D + i, 1) for i in range(12)]
    tensor("h.0.attn.c_attn.weight", [D, 3 * D], q + v)
    tensor("h.0.attn.c_attn.bias", [3 * D])
    tensor("h.0.attn.c_proj.weight", [D, D], [(i * D + i, 2) for i in range(12)])
    tensor("h.0.attn.c_proj.bias", [D])
    for name, a, b in [("c_fc", D, 4 * D), ("c_proj", 4 * D, D)]:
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


def error(left, right):
    if not all(map(math.isfinite, left + right)):
        raise ValueError("nonfinite observation")
    return max(abs(a - b) for a, b in zip(left, right, strict=True))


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
    parser.add_argument("--wasm", type=Path, action="append", default=[])
    args = parser.parse_args()
    archive = weights()
    p = plan(archive, args.learn_chart)
    if args.plan:
        if args.wasm:
            parser.error("--wasm requires --run")
        print(json.dumps(p))
        return
    compare(p, archive, args.wasm, native, evaluate, "metric_policy_selector.cjs")


def compare(p, archive, paths, train, summarize, script):
    results = train(p, archive)
    report = dict(plan=p, native=summarize(p, results), wasm=[])
    passed = report["native"]["passed"]
    for path in paths:
        peer = Path(__file__).resolve().parents[2] / "st-wasm/tests" / script
        inputs = {k: v for k, v in p.items() if k != "answers"}
        inputs["weights"] = base64.b64encode(archive).decode()
        out = subprocess.run(
            ["node", str(peer), str(path.resolve())],
            input=json.dumps(inputs),
            text=True,
            stdout=subprocess.PIPE,
            check=True,
            timeout=60,
        )
        other = json.loads(out.stdout)
        delta = max(
            error(row[key], other[mode][key])
            for mode, row in results.items()
            for key in row
        )
        observed = summarize(p, other)
        report["wasm"].append(dict(max_error=delta, **observed))
        passed &= observed["passed"] and delta <= TOL
    print(json.dumps(dict(passed=passed, **report), allow_nan=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

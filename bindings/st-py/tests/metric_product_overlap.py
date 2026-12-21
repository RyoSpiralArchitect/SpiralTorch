"""Does a chart update reach new symbols through shared embedding directions?"""

import argparse
import json
import math
from pathlib import Path
import runpy
import struct

refine = runpy.run_path(str(Path(__file__).with_name("metric_product_refinement.py")))
views = refine["views"]
fixture = refine["fixture"]
GROUPS = {"aligned": 0.6, "orthogonal": 0.0, "opposed": -0.6}
ROLES = (3, 0, 5, 2, 1, 4)
AMPLITUDES = (0.23, 0.59, 0.245, 0.61, 0.26, 0.655)
FIRST = 8 + len(views["AMPLITUDES"])
D = fixture["D"]
TOL = fixture["TOL"]


def archive_bytes():
    return fixture["weights"](
        cue_variants=views["AMPLITUDES"],
        distractors=views["DISTRACTORS"],
        value_views=[(rho, ROLES) for rho in GROUPS.values()],
    )


def plan(archive):
    p = refine["plan"](archive)
    width = D + 12 * len(GROUPS)
    p["config"].update(n_embd=width, vocab_size=FIRST + 6 * len(GROUPS))

    def widen(chart):
        return [row + [0.0] * (width - D) for row in (chart[: D + 1], chart[D + 1 :])]

    p["maps"] = [a + b for a, b in map(widen, p["maps"])]
    x, y = widen(p["shared"])
    old = p["prompts"]
    p.update(prompts=[], answers=[], overlaps=GROUPS, roles=list(ROLES))
    for group, rho in enumerate(GROUPS.values()):
        start = FIRST + 6 * group
        for offset, role in enumerate(ROLES):
            # Cancel the initial shared contribution, not its future updates.
            i = D + 1 + 2 * (6 * group + offset)
            for row, sign in ((x, 1), (y, 1 if role % 2 else -1)):
                target = sign * AMPLITUDES[role]
                row[i] = (target - rho * row[1 + 2 * role]) / math.sqrt(1 - rho**2)
        for u, v, cue in old:
            a, b = start + ROLES.index(u), start + ROLES.index(v)
            odd = views["AMPLITUDES"][cue - 8] > 0
            p["prompts"].append([a, b, cue])
            p["answers"].append(a if u % 2 == odd else b)
    p["shared"] = x + y
    return p


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def coordinates(chart, token):
    """Independent affine read on a new value with two signed feature pairs."""
    group, offset = divmod(token - FIRST, 6)
    rho = list(GROUPS.values())[group]
    common = 1 + 2 * ROLES[offset]
    private = D + 1 + 2 * (token - FIRST)
    stride = len(chart) // 2

    def axis(row):
        return (
            row[0]
            + f32(rho) * (row[common] - row[common + 1])
            + f32(math.sqrt(1 - rho**2)) * (row[private] - row[private + 1])
        )

    return axis(chart[:stride]), axis(chart[stride:])


def square(chart, token, metric, encode=coordinates):
    x, y = encode(chart, token)
    scale = f32(0.9) / math.sqrt(1 + x * x + y * y)
    a, b = x * scale, y * scale
    n = a * a + b * b
    if metric == "poincare":
        return 4 * math.atanh(math.sqrt(n)) ** 2
    if metric == "complex_projective":
        return n / (1 + n)
    if metric == "fisher_rao":
        return 4 * (math.atan(math.exp((a - b) / 2)) - math.pi / 4) ** 2
    raise ValueError("unexpected distance")


def contrast(start, end, target, rival, metric, encode=coordinates):
    # With a zero policy, both factors have weight 1/2. The two
    # candidates have orthogonal values of equal norm in this decoder.
    left = square(start, rival, "poincare", encode) - square(start, target, "poincare", encode)
    right = square(end, rival, metric, encode) - square(end, target, metric, encode)
    return 0.5 * (math.log(2) * left + math.log1p(math.exp(24)) * right)


def check_private(p, update):
    stride = p["config"]["n_embd"] + 1
    for j, (a, b, g) in enumerate(
        zip(update["initial"], update["final"], update["gradients"], strict=True)
    ):
        if j % stride > D and (g != 0 or a != b):
            raise ValueError("training touched a private value direction")


def evaluate(p, results):
    report = refine["evaluate"](p, results)
    for arm in refine["ARMS"][1:]:
        check_private(p, results[arm + "/update"])
    return score_groups(p, report, GROUPS, refine["BRANCHES"], coordinates)


def score_groups(p, report, names, branches, encode):
    results = report["observations"]
    vocab = p["config"]["vocab_size"]
    start = list(map(f32, p["shared"]))
    initial = []
    baseline = []
    groups = {}
    worst = 0.0
    size, extra = divmod(len(p["prompts"]), len(names))
    if extra or not size:
        raise ValueError("unbalanced probe groups")
    for group, name in enumerate(names):
        scores = groups[name] = {}
        for arm, sources in branches.items():
            row = results[arm + "/poincare"]
            wins, odd, ce = [], [], []
            for i in range(size):
                j = size * group + i
                u, v, cue = p["prompts"][j]
                y = p["answers"][j]
                other = v if y == u else u
                requested_odd = views["AMPLITUDES"][cue - 8] > 0
                metric = p["metrics"][row["metric"][j]]
                source = sources[int(requested_odd)]
                end = results[source + "/update"]["final"] if source else start
                span = slice(j * vocab, (j + 1) * vocab)
                z = row["logits"][span]
                if min(z[y], z[other]) <= 0:
                    raise ValueError("need positive candidate logits")
                if (
                    name == "orthogonal"
                    and z != results["frozen/poincare"]["logits"][span]
                ):
                    raise ValueError("update reached orthogonal features")
                observed = math.log(z[y] / z[other])
                predicted = contrast(start, end, y, other, metric, encode)
                worst = max(worst, abs(predicted - observed))
                win = z[y] > max(z[:y] + z[y + 1 :])
                if arm == "frozen":
                    baseline.append(win)
                    initial.append(observed)
                    if abs(observed - initial[i]) > TOL:
                        raise ValueError("unmatched initial attention contrasts")
                if requested_odd:
                    odd.append(observed - initial[j])
                wins.append(win)
                ce.append(math.log(sum(math.exp(x - z[y]) for x in z)))
            previous = baseline[group * size : (group + 1) * size]
            scores[arm] = dict(
                correct=sum(wins),
                recovered=sum(b and not a for a, b in zip(previous, wins, strict=True)),
                lost=sum(a and not b for a, b in zip(previous, wins, strict=True)),
                ce=math.fsum(ce) / size,
                odd_requests=len(odd),
                odd_contrast_delta=math.fsum(odd) / len(odd),
            )
    if worst > TOL:
        raise ValueError("observed logits disagree with the signed distance contrast")
    report.update(groups=groups, contrast_error=worst)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true")
    action.add_argument("--run", action="store_true")
    args = fixture["comparison_args"](parser, __file__)
    archive = archive_bytes()
    p = plan(archive)
    if args.plan:
        print(json.dumps(p))
        return
    args.compare(
        p,
        archive,
        args.wasm,
        views["near"]["native"],
        evaluate,
        "metric_product_nearby.cjs",
    )


if __name__ == "__main__":
    main()

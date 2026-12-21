"""Offline finite-difference reference for metric_product_plane.py --run.

This deliberately uses the scalar closed form of the synthetic decoder,
not production distance, attention, automatic differentiation or SGD code.
"""

import argparse
import json
import math
from pathlib import Path
import runpy

study = runpy.run_path(str(Path(__file__).with_name("metric_product_plane.py")))
error = study["error"]
LAYER = 1 / math.sqrt(4 / 18 + 1e-5)
FEATURE = LAYER / math.hypot(1, LAYER)


def penalty(p, mode, token, angle):
    # All unbounded rows have unit norm. Only odd keys have a component
    # in the imaginary plane, which starts on axis 3 in the stationary arm.
    r2 = p["radius"] ** 2 / 2
    real = 1 + p["shared"][1 + 2 * token]
    exchanged = p["planes"][mode]["map"] == "regrouped"
    imag = math.sin(angle) if exchanged else math.cos(angle)
    imag2 = (1 - real**2) * imag**2 if token % 2 else 0
    ball = math.acosh(1 + 4 * r2 * (1 - real) / (1 - r2) ** 2) ** 2
    chord = 1 - ((1 + r2 * real) ** 2 + r2**2 * imag2) / (1 + r2) ** 2
    (_, g), (_, h) = p["distances"][mode]
    return ball * math.log1p(math.exp(g)), chord * math.log1p(math.exp(h))


def read(row, penalties, slope):
    a, b, cue = row[:3]
    x = FEATURE if cue == 7 else -FEATURE
    gate = 1 / (1 + math.exp(-x * slope))
    weights = [
        math.exp(-gate * left - (1 - gate) * right)
        for left, right in (penalties[a], penalties[b])
    ]
    # The request contributes one to the denominator but carries no value.
    u, v = (2 * LAYER * w / (1 + sum(weights)) for w in weights)
    norm = math.sqrt((4 + 2 * u**2 + 2 * v**2) / 18 + 1e-5)
    logits = [0.0] * 8
    logits[a], logits[b] = 2 * u / norm, 2 * v / norm
    return logits


def reference(p, mode, *, trial_step=None, expected_turn=0.0, table_at=None):
    windows = p["windows"]
    rows = [windows[i : i + 4] for i in range(0, len(windows), 4)]

    def values(theta):
        if table_at is not None:
            return table_at(theta)
        return [penalty(p, mode, t, theta) for t in range(6)]

    def loss(w, theta):
        table = values(theta)
        total = 0.0
        for row in rows:
            z = read(row, table, w)
            total += math.log(math.fsum(map(math.exp, z))) - z[row[3]]
        return total / len(rows)

    plane = p["planes"][mode]
    slope, angle = 0.0, plane["angle"]
    trace, angular, curvature = [], [], []
    h = 1e-4
    probes = {}
    radius = p.get("adaptive", {}).get(mode)
    spent = False
    if radius:
        probes["attempts"] = []
    for step in range(1, p["steps"] + 1):
        if radius:
            # Independent scalar finite differences, not the client's VJP.
            center = loss(slope, angle)
            floor = 8 * 2**-23 * max(1, abs(center))
            derivative = (loss(slope, angle + h) - loss(slope, angle - h)) / (2 * h)
            if spent or abs(derivative) * radius > floor:
                probes["attempts"].extend([0] * 5)
            else:
                spent = p.get("once", False)
                minus = loss(slope, angle - radius)
                plus = loss(slope, angle + radius)
                turn = 0.0
                if center - max(minus, plus) > floor:
                    turn = radius if plus <= minus else -radius
                probes["attempts"].extend([len(rows), minus, center, plus, turn])
                angle += turn
        if step == trial_step:
            trial = p["probes"][mode]
            direction = 1 if trial["axes"] == p["axes"] else -1
            probes["probe_losses"] = [
                loss(slope, angle + sign * direction * trial["radius"])
                for sign in (-1, 0, 1)
            ]
            # A fixed prediction, not a reconstruction from observed losses.
            angle += expected_turn
        y = loss(slope, angle)
        dw = (loss(slope + h, angle) - loss(slope - h, angle)) / (2 * h)
        dt = (loss(slope, angle + h) - loss(slope, angle - h)) / (2 * h)
        trace.append(y)
        angular.append(dt)
        if mode == "stationary":
            curvature.append([
                (loss(slope, angle + d) + loss(slope, angle - d) - 2 * y) / d**2
                for d in (0.01, 0.001)
            ])
        slope -= p["rates"][mode][2] * dw
        angle -= plane["rate"] * dt

    def predict(w, theta):
        table = values(theta)
        return [v for row in p["prompts"] for v in read(row, table, w)]

    mix = []
    for _, _, cue in p["prompts"]:
        w = 1 / (1 + math.exp(-slope * (FEATURE if cue == 7 else -FEATURE)))
        mix.extend([0.5, 0.5, 0.5, 0.5, w, 1 - w])
    return dict(
        **probes,
        trace=trace, angular=angular, params=[0, slope] + [0] * 17, mix=mix,
        logits=predict(slope, angle), reset=predict(0, angle),
        unrotated=predict(slope, plane["angle"]),
    ), curvature


def check(report):
    p = study["plan"](study["fixture"]["weights"]())
    if report["plan"] != p:
        raise ValueError("expected the fixed plane study")
    worst = {}
    history = []
    clients = [report["native"], *report["wasm"]]
    for client in clients:
        if not study["evaluate"](p, client["observations"])["passed"]:
            raise ValueError("failed routing or geometry control")
        for mode, row in report["native"]["observations"].items():
            peer = client["observations"][mode]
            if any(error(row[k], peer[k]) > p["tolerance"] for k in row):
                raise ValueError(f"{mode} cross-client mismatch")
    for mode in p["planes"]:
        fields, curvature = reference(p, mode)
        if mode == "stationary":
            history = curvature
        for client in clients:
            for field, expected in fields.items():
                actual = client["observations"][mode][field]
                delta = error(expected, actual)
                if delta > p["tolerance"]:
                    raise ValueError(f"{mode} {field} differs by {delta}")
                worst[field] = max(worst.get(field, 0.0), delta)
    return dict(clients=len(clients), worst=worst, stationary_curvature=history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    print(json.dumps(check(json.loads(parser.parse_args().report.read_text()))))

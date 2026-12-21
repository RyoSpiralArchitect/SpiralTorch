"""One-step geometry routing contrast. Specify --reference or --run-wgpu.

The reference is scalar arithmetic, not a decoder execution. The WGPU branch
uses SpiralTorch's native forward, loss, backward, parameter layout and SGD.
Neither branch requires Torch, NumPy, a tokenizer or downloaded weights.
"""
import argparse
import hashlib
import json
import math
import struct


WINDOWS = {"aligned": (b"c+A", b"c-A"), "opposed": (b"c+A", b"c-B")}
METRICS = ["poincare_squared.v1", "euclidean_chord_squared.v1"]
SCALES = [0.5, 3.0]
HEAD_GAIN = 4.0
# Initial state and first drive are zero. The second drive is (+/-1, 0).
STATE = 1.0 - 0.99 / 2
U = 0.95 * STATE / math.sqrt(1 + STATE**2)
RATES = {"shared": 0.5, "contextual": 0.5 / U**2}


def make_plan(st):
    def linear(rows, cols, entries=()):
        matrix = [0.] * (rows * cols)
        for i, j, value in entries:
            matrix[i * cols + j] = value
        return st.nn.InferencePlan.from_json(json.dumps({
            "schema": "spiraltorch.nn.inference_plan.v1",
            "input_shape": [2, 2, rows],
            "stages": [{"inner": rows, "cols": cols, "weight": matrix,
                        "bias": [0.] * cols, "gelu": False}],
        }))

    # Both heads read c through the same V channel. Only their difference
    # reaches the classifier, so the initial logits are exactly tied.
    attention = st.nn.AttentionInferencePlan.from_projection_plans(
        linear(4, 4), linear(4, 4),
        linear(4, 4, [(0, 0, 1.), (0, 2, 1.)]),
        linear(4, 4, [(0, 2, 1.), (2, 2, -1.)]),
        heads=2, causal_offset=0)
    identity = linear(4, 4, [(i, i, 1.) for i in range(4)])
    block = st.nn.ResidualAttentionPlan.from_plans(identity, attention, linear(4, 4))
    head = linear(4, 256, [(2, ord("A"), HEAD_GAIN), (2, ord("B"), -HEAD_GAIN)])
    table = [0.] * (256 * 4)
    table[4 * ord("c")] = 1.
    table[4 * ord("+") + 1] = 1.
    table[4 * ord("-") + 1] = -1.
    plan = st.nn.ByteDecoderPlan.from_plans(
        st.Tensor(256, 4, table), st.Tensor(2, 4, [0.] * 8), [block], head)
    geometry = st.nn.ByteDecoderGeometryPlan(
        linear(4, 2, [(1, 0, 1.)]), [0.], [0.], [[0., 0.]], -1.)
    geometry = geometry.with_mixture(METRICS, [[0.] * 4], [SCALES * 2])
    return plan.with_causal_geometry(geometry.with_query_projections([linear(2, 4)]))


def reference(task, arm):
    """Closed form for just this fixture: two heads, two keys, radius one."""
    # Bias on the first key; self-distance on the second key is zero.
    a = -4 * math.log(2) * SCALES[0] * math.atanh(U)**2
    b = -4 * math.log(2) * SCALES[1] * U**2

    def mass(p):
        return 1 / (1 + math.exp(-(p * a + (1 - p) * b)))

    p = mass(0.5)
    # Mean CE over four labels. The first query has no alternative key.
    d = HEAD_GAIN / 4 * p * (1 - p) * (a - b) / 4
    signs = [1 if row[-1] == ord("A") else -1 for row in WINDOWS[task]]
    local = [-s * d * orientation for s in signs for orientation in (1, -1, -1, 1)]
    shared = [local[i] + local[i + 4] for i in range(4)]
    weight = [U * (local[i] - local[i + 4]) for i in range(4)] + [0.] * 4
    margins, poincare = [], []
    ce = 2 * math.log(256)
    for sign, x in zip(signs, (U, -U)):
        delta = -2 * RATES[arm] * (shared[0] if arm == "shared" else x * weight[0])
        prob = 1 / (1 + math.exp(-delta))
        poincare.extend([prob, 1 - prob])
        score = HEAD_GAIN * (mass(prob) - mass(1 - prob))
        margins.append(2 * sign * score)
        ce += math.log(254 + 2 * math.cosh(score)) - sign * score
    return {"local": local, "shared": shared, "weight": weight,
            "before_ce": math.log(256), "after_ce": ce / 4, "margins": margins,
            "poincare": poincare}


def check_values(name, actual, expected, tolerance=2e-5):
    if len(actual) != len(expected):
        raise ValueError(f"{name}: length {len(actual)} != {len(expected)}")
    for i, (got, want) in enumerate(zip(actual, expected)):
        if not math.isclose(got, want, rel_tol=0., abs_tol=tolerance):
            raise ValueError(f"{name}[{i}]: {got} != {want}")


def values(tensor):
    return tensor.snapshot().read_values()


def bits(xs):
    return struct.pack(f"<{len(xs)}f", *xs)


def second_query(flat):
    # Two rows x two heads x two queries x two metrics.
    if len(flat) != 16:
        raise ValueError("unexpected router length")
    return [v for i, v in enumerate(flat) if i % 4 >= 2]


def check_step(before, after, selected, derivative, rate):
    if len(after) != len(before):
        raise ValueError("parameter count changed")
    for i, (old, new) in enumerate(zip(before, after)):
        if i == selected:
            if len(old) != len(derivative):
                raise ValueError("wrong derivative size")
            check_values("SGD", new, [x - rate * g for x, g in zip(old, derivative)], 1e-6)
        elif bits(old) != bits(new):
            raise ValueError(f"frozen parameter {i} changed")


def run_arm(st, checkpoint, task, arm):
    model = st.nn.ByteDecoderCheckpoint.from_json(checkpoint).restore_wgpu()
    batch = model.prepare_batch(st.nn.ByteLmBatch.from_windows(list(WINDOWS[task])))
    layout = model.parameter_layout()["geometry"]
    shared = layout["mixture_logits"][0]
    weight, end = layout["query_projections"][0]
    if end - weight != 2:
        raise ValueError("expected a linear query projection")
    selected = shared if arm == "shared" else weight
    control = "logit_rate" if arm == "shared" else "query_weight_rate"
    rates = model.router_only_rates(0, **{control: RATES[arm]})
    before = [values(t) for t in model.parameter_tensors()]
    if bits(rates) != bits([RATES[arm] if i == selected else 0. for i in range(len(before))]):
        raise ValueError("unexpected router-only rates")
    forward = model.forward(batch)
    loss = forward.next_byte_loss()
    grad = model.backward(forward, loss.prediction_gradient_tensor(), retain_geometry_router_block=0)
    local = grad.geometry_router_logits_gradient_tensor(0)
    if local.shape != (2, 2, 2, 2):
        raise ValueError(f"expected [batch, head, query, metric], got {local.shape}")
    raw = values(local)
    # Retain just the second query of each head for the report.
    signal = second_query(raw)
    check_values("first query", [v for i, v in enumerate(raw) if i % 4 < 2], [0.] * 8)
    params = grad.parameter_gradient_tensors()
    observed = {"local": signal, "shared": values(params[shared]), "weight": values(params[weight]),
                "before_ce": values(loss.loss_tensor())[0]}
    expected = reference(task, arm)
    check_values("initial logits", values(forward.prediction_tensor()), [0.] * 1024)
    check_values("initial routing", values(forward.geometry_mixture_weights_tensor(0)), [0.5] * 16)
    check_values("before_ce", [observed["before_ce"]], [expected["before_ce"]])
    for key in ("local", "shared", "weight"):
        check_values(key, observed[key], expected[key])
    check_values("projection bias", values(params[weight + 1]), expected["shared"])
    revision = model.sgd_with_rates(grad, rates).read()
    if revision != 1:
        raise ValueError(f"expected accepted revision one, got {revision}")
    after = [values(t) for t in model.parameter_tensors()]
    derivative = observed["shared" if arm == "shared" else "weight"]
    check_step(before, after, selected, derivative, rates[selected])
    current = model.forward(batch)
    routing = second_query(values(current.geometry_mixture_weights_tensor(0)))
    observed["poincare"] = routing[::2]
    check_values("Poincare", observed["poincare"], expected["poincare"])
    check_values("chord", routing[1::2], [1 - p for p in expected["poincare"]])
    logits = values(current.prediction_tensor())
    observed["after_ce"] = values(current.next_byte_loss().loss_tensor())[0]
    observed["margins"] = []
    for row, offset in zip(WINDOWS[task], (256, 768)):
        other = ord("B") if row[-1] == ord("A") else ord("A")
        observed["margins"].append(logits[offset + row[-1]] - logits[offset + other])
    check_values("after_ce", [observed["after_ce"]], [expected["after_ce"]])
    check_values("margins", observed["margins"], expected["margins"])
    observed.update(revision=revision, applied_rate=rates[selected])
    return observed


def require_router_api(st):
    required = (("ResidentByteDecoder", "router_only_rates"),
                ("ByteDecoderGradients", "geometry_router_logits_gradient_tensor"))
    for cls, method in required:
        if not callable(getattr(getattr(st.nn, cls, None), method, None)):
            raise RuntimeError(f"requires a native WGPU build with st.nn.{cls}.{method}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--reference", action="store_true", help="scalar expectation only, no model")
    mode.add_argument("--run-wgpu", action="store_true", help="four independent one-step native updates")
    args = parser.parse_args()
    if args.run_wgpu:
        import spiraltorch as st
        require_router_api(st)
        checkpoint = make_plan(st).initial_checkpoint().to_json()
        source = {"mode": "wgpu", "checkpoint_sha256": hashlib.sha256(checkpoint.encode()).hexdigest()}
    else:
        source = {"mode": "reference"}
    for task in WINDOWS:
        for arm, rate in RATES.items():
            result = run_arm(st, checkpoint, task, arm) if args.run_wgpu else reference(task, arm)
            print(json.dumps({**source, "task": task, "arm": arm, "rate": rate, **result},
                             allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

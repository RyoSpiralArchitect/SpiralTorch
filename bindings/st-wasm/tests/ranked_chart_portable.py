"""Emit the native half of the portable ranked-session check as JSON."""

import argparse
import base64
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parents[1] / "fixtures"
REFS = [8, 2, 3, 4, 1, 2, 3, 4]


def read(bank, ids):
    left, right = bank.recall(ids)
    return left.product(right).forward(ids, [1, 4], last_only=True)[0]


def describe(bank, session, steps):
    report = session.last
    state = session.bank
    assert session.applied_steps == steps
    assert report.applied and report.final_loss < report.initial_loss
    ratios, logits, tails = [], [], []
    for ids in (REFS[:4], REFS[4:]):
        before = read(bank, ids)
        after = read(state, ids)
        winner = before.index(max(before))

        def gap(row):
            return row[winner] - max(row[:winner] + row[winner + 1 :])

        assert gap(before) > 0
        ratios.append(gap(after) / gap(before))
        cache = state.prefill(ids)
        assert cache.next_logits() == after
        logits.extend(after)
        tails.extend(cache.with_suffix([7]).next_logits())
    assert min(ratios) == session.committed_margin >= 0.995
    return {
        "selected": report.applied_margin_scope,
        "steps": session.applied_steps,
        "radius": report.applied_radius,
        "trials": report.trials,
        "passes": state.forward_passes - bank.forward_passes,
        "initial": report.initial_loss,
        "final": report.final_loss,
        "margin": session.committed_margin,
        "ratios": ratios,
        "weights": state.recall(REFS[:4])[1].parameters,
        "logits": logits,
        "tail": tails,
    }


def main():
    if not __debug__:
        raise RuntimeError("run the portable check without -O or -OO")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package_root", nargs="?", type=Path, help="optional extracted wheel root")
    parser.add_argument("--verify-return", nargs=2, type=Path, metavar=("PYTHON", "WASM"))
    args = parser.parse_args()
    if args.package_root:
        sys.path.insert(0, str(args.package_root.resolve()))
    import spiraltorch as st

    data = json.loads((HERE / "native_causal_lm_cache_fixture.json").read_text())
    archive = st.SafeTensorArchive.from_bytes(base64.b64decode(data["weights"], validate=True))
    model = st.NativeCausalLm.from_gpt2(data["cases"][0]["config"], archive)
    profile = [model.host_attention_exp, model.host_gelu_tanh]
    if profile != ["portable_libm_exp_f64.v1", "portable_libm_tanh_f32.v1"]:
        raise RuntimeError("build the Python extension with portable-host-lm")

    q = json.loads((FIXTURES / "query_geometry.json").read_text())
    c = json.loads((FIXTURES / "lm_metric_encoder.json").read_text())
    controls = {k: q[k] for k in ("curvature", "radius", "raw_gain", "decay")}
    gate = model.query_geometry(0, q["parameters"], **controls)
    chart = model.metric_encoder(
        0, 2, c["parameters"], c["raw_gain"], curvature=c["curvature"], radius=c["radius"]
    )
    pair = chart.with_query_policy(gate).product(chart.with_chart_source("token"))
    template = pair.policy_bank(1, suffix_len=3, separate_gates=True)

    def step(state):
        return state.step(q["windows"], [2, 5], intercept_rate=0.25, slope_rate=2)

    if args.verify_return:
        original, returned = (json.loads(path.read_text()) for path in args.verify_return)
        expected = original["next_bank_id"]
        assert returned["id"] == expected
        raw = base64.b64decode(returned["payload"], validate=True)
        loaded = template.restore_checkpoint(raw, expected)
        assert loaded.checkpoint_with_id() == (raw, expected)
        assert loaded.recall(REFS[:4])[0].policy_parameters == original["next_gate"]
        assert loaded.prefill(REFS[:4]).next_logits() == original["next_logits"]
        print("WASM bank restored in Python:", expected)
        return

    bank = step(template)
    root = bank.ranked_chart_session(
        REFS, [2, 4], radius=0.125, retain=0.995, margin_steering=0.5, margin_scope="paired"
    )
    first = root.advance(q["windows"], [2, 5])
    fixed = first.advance(q["windows"], [2, 5])
    changed = first.advance([2, 1, 2, 3, 4, 5], [1, 6])
    source = fixed.bank
    payload, pin = source.checkpoint_with_id()
    # Zero rates still select a route and advance the counters. A new ID
    # alone cannot tell us whether the policy actually learned anything.
    control = source.step(q["windows"], [2, 5], intercept_rate=0, slope_rate=0)
    subsequent = step(source)
    assert source.checkpoint_with_id() == (payload, pin)
    assert control.steps == subsequent.steps == source.steps + 1
    assert control.refinements == subsequent.refinements == source.refinements
    assert control.metrics == subsequent.metrics
    assert control.selected == subsequent.selected
    assert control.losses == subsequent.losses
    frozen, chart_before = control.recall(REFS[:4])
    trained, chart_after = subsequent.recall(REFS[:4])
    assert chart_before.product_metric == chart_after.product_metric == control.metrics[control.selected]
    assert chart_before.parameters == chart_after.parameters
    # The bank scores only the last token of each five-token row.
    labels = [-100] * len(q["windows"])
    labels[4::5] = q["windows"][4::5]
    loss, _ = frozen.product(chart_before).loss_gradients(q["windows"], [2, 5], labels=labels)
    assert loss.loss == control.losses[control.selected]
    assert trained.policy_parameters == loss.sgd_policy(0.25, 2).policy_parameters
    assert trained.policy_parameters != frozen.policy_parameters
    next_logits = subsequent.prefill(REFS[:4]).next_logits()
    assert next_logits != control.prefill(REFS[:4]).next_logits()
    result = {
        "fixed_bank": {"payload": base64.b64encode(payload).decode("ascii"), "id": pin},
        "next_bank_id": subsequent.checkpoint_with_id()[1],
        "next_gate": trained.policy_parameters,
        "next_logits": next_logits,
        "profile": profile,
        "first": describe(bank, first, 1),
        "fixed": describe(bank, fixed, 2),
        "changed": describe(bank, changed, 2),
    }
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()

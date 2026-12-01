"""Exercise the installed Rust bindings on an artificial, shared GPT-2 fixture."""
import base64
import json
import math
from pathlib import Path
import struct
import sys
import unittest

import spiraltorch as st

SITE = "transformer.h.1.mlp"
PROMPT = [3, 1, 9, 5, 2, 10]
RATE = 1 / 32
ROTATIONS = ("identity", "quarter_turn", "inverse_quarter_turn")
MAX_ERROR = 3e-6


def load_base():
    path = Path(__file__).resolve().parents[2] / "st-wasm/tests/native_causal_lm_cache_fixture.json"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    case = next(case for case in fixture["cases"] if case["name"] == "ordinary/plain")
    archive = st.SafeTensorArchive.from_bytes(base64.b64decode(fixture["weights"]))
    return st.NativeCausalLm.from_gpt2(case["config"], archive)


def check_cue_steps(case, ctx, cues, reads):
    """Fit only a cue to two synthetic target reads, from the same neutral read."""
    results = []
    for target in reads[1:]:
        upstream = [x-y for x, y in zip(reads[0], target)]
        grad = ctx.read_keyed_prefix_cue_vjp(SITE, cues[0], upstream)
        case.assertEqual(len(grad), len(cues[0]))
        length = math.hypot(*grad)
        case.assertTrue(math.isfinite(length) and length > 0)
        distance = 1/16
        def loss(row):
            return math.fsum((x-y)**2 for x,y in zip(row, target))/2
        descent, ascent = (loss(ctx.read_keyed_prefix(SITE, [sign*distance*d/length for d in grad]))
                           for sign in (-1, 1))
        before = loss(reads[0])
        case.assertLess(descent, before)
        case.assertLess(before, ascent)
        results.append(dict(gradient=grad, before=before, descent=descent, ascent=ascent))
    return results


def check_unit_pair(case, model, left):
    right = model.geometry_token_menu_gradients([6, 3, 4], [1, 4], gold_index=1, mix=1)
    report = model.geometry_unit_pair_alignment(left, right)
    case.assertEqual(set(report["parameters"][SITE]), {"gate", "bias"})
    names = ("gate", "bias")
    raw = [g.parameter_gradients()[SITE] for g in (left, right)]
    norms = [math.sqrt(math.fsum(x*x for k in names for x in side[k])) for side in raw]
    dirs = {k: [(a/norms[0] + b/norms[1])/2 for a,b in zip(raw[0][k], raw[1][k])] for k in names}
    size = math.sqrt(math.fsum(x*x for d in dirs.values() for x in d))
    case.assertAlmostEqual(size, report["total"]["mean_unit_l2"], places=12)
    end, step = model.step_geometry_unit_pair(left, right, member_l2=RATE)
    case.assertEqual(step["alignment"], report)
    case.assertAlmostEqual(step["ideal_l2"], RATE*size, places=12)
    f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]
    def tensors(m):
        return {t["name"]: list(map(f32,t["values"])) for t in json.loads(m.geometry_artifact().to_json())["placements"][0]["tensors"]}
    before, after = tensors(model), tensors(end)
    for k in names:
        case.assertEqual(after[k], [f32(x-RATE*d) for x,d in zip(before[k], dirs[k])])
    case.assertEqual(before["retention_logit"], after["retention_logit"])
    case.assertEqual(step["result_id"], end.geometry_artifact_id)
    with case.assertRaises(ValueError):
        end.geometry_unit_pair_alignment(left, right)
    with case.assertRaises((TypeError, ValueError)):
        model.step_geometry_unit_pair(left, right, member_l2=True)
    return step


def check_nonneutral_vjps(case, ctx, cues):
    """Differentiate public forward reads independently of the bound reverse method."""
    upstream, h = [0.25, -0.5, 1.0], 1/32
    result = []
    for q in cues:
        grad = ctx.read_keyed_prefix_cue_vjp(SITE, q, upstream)
        case.assertEqual(len(grad), len(q))
        for i, actual in enumerate(grad):
            plus, minus = list(q), list(q)
            plus[i] += h
            minus[i] -= h
            hi, lo = (ctx.read_keyed_prefix(SITE, v) for v in (plus, minus))
            case.assertEqual((len(hi), len(lo)), (len(upstream), len(upstream)))
            expected = math.fsum(g*(a-b) for g,a,b in zip(upstream,hi,lo))/(2*h)
            case.assertTrue(math.isclose(actual, expected, rel_tol=.006, abs_tol=8e-7),
                            (q, i, actual, expected))
        result.append(grad)
    return result


def check(case, *, keyed=False):
    base = load_base()
    attach = base.with_keyed_damped_prefix_transport if keyed else base.with_damped_prefix_transport
    state_words = 34 if keyed else 8

    def logits(model, ids=PROMPT):
        return model.forward(ids, [1, len(ids)], last_only=True).values()

    reference = {}
    for turn in ROTATIONS:
        options = json.dumps(dict(rotation=turn, retention=0.75, initial_gate=0.75, strength=0.75))
        model = attach(SITE, options)
        assert model.base_model_identity == base.base_model_identity
        origin = model.geometry_artifact_id
        retention = model.damped_prefix_transport_retention(SITE)
        before = logits(model)
        assert abs(retention - 0.75) < 2e-8 and before != logits(base)
        grad = model.geometry_token_menu_gradients(PROMPT, [7, 8], gold_index=0, mix=1)
        parameters = grad.parameter_gradients()[SITE]
        fixed = attach(SITE, json.dumps({**json.loads(options), "learnable_retention": False}))
        fixed_gradient = fixed.geometry_token_menu_gradients(PROMPT, [7, 8], gold_index=0, mix=1)
        case.assertEqual(fixed_gradient.parameter_gradients(), grad.parameter_gradients())
        fixed_step = fixed.step_adaptation_sgd(fixed_gradient, mode="geometry", learning_rate=RATE)
        case.assertEqual(fixed_step.damped_prefix_transport_retention(SITE), retention)
        assert set(parameters) == {"gate", "bias", "retention_logit"}
        scalar, = parameters["retention_logit"]
        assert math.isfinite(grad.loss) and abs(scalar) > 1e-7
        trained = model.step_adaptation_sgd(grad, mode="geometry", learning_rate=RATE)
        updated = trained.damped_prefix_transport_retention(SITE)
        after = logits(trained)
        assert retention != updated and before != after
        assert model.geometry_artifact_id == origin and logits(model) == before
        with case.assertRaises(ValueError):
            trained.step_adaptation_sgd(grad, mode="geometry", learning_rate=RATE)

        artifact = trained.geometry_artifact()
        raw = artifact.to_json()
        restored = base.with_geometry(st.GeometryAdapterArtifact.from_json(
            raw, artifact.artifact_id, base.base_model_identity,
        ))
        assert restored.damped_prefix_transport_retention(SITE) == updated
        assert logits(restored) == after
        budget = 7 * 12 + state_words
        root = st.NativeCausalLmContext(restored, PROMPT, max_cache_values=budget)
        child = root.with_suffix([7])
        suffix = logits(restored, PROMPT + [7])
        assert root.cache_values == 6 * 12 + state_words and child.cache_values == budget
        assert root.token_ids == PROMPT and child.token_ids == PROMPT + [7]
        for expected, ctx in [(after, root), (suffix, child)]:
            actual = ctx.logits().values()
            assert len(actual) == len(expected) == 11
            assert max(abs(a - b) for a, b in zip(actual, expected)) <= MAX_ERROR
        with case.assertRaises(ValueError):
            child.with_suffix([7])
        probes = None
        if keyed:
            cues = [[0., 0., 0.], [1., -2., 3.], [-1., 2., -3.]]
            cached_logits = root.logits().values()
            case.assertEqual(root.keyed_prefix_width(SITE), 3)
            probes = [root.read_keyed_prefix(SITE, q) for q in cues]
            case.assertNotEqual(probes[1], probes[2])
            case.assertEqual(probes, [root.read_keyed_prefix(SITE, q) for q in cues])
            cue_steps = check_cue_steps(case, root, cues, probes)
            nonneutral = check_nonneutral_vjps(case, root, cues[1:])
            for bad in ([0.], [0., math.nan, 0.], [True, 0., 0.]):
                with case.assertRaises((ValueError, TypeError)):
                    root.read_keyed_prefix(SITE, bad)
                for q, dy in ((bad, cues[1]), (cues[1], bad)):
                    with case.assertRaises((ValueError, TypeError)):
                        root.read_keyed_prefix_cue_vjp(SITE, q, dy)
            case.assertEqual(root.geometry_artifact_id, trained.geometry_artifact_id)
            case.assertEqual(root.token_ids, PROMPT)
            case.assertEqual(root.cache_values, 6 * 12 + state_words)
            case.assertEqual(root.logits().values(), cached_logits)
        reference[turn] = dict(
            unit_pair=check_unit_pair(case, fixed, fixed_gradient),
            token_menu=model.score_token_menu(PROMPT, [1, 4, 7], gold_index=2),
            origin_id=origin, initial_retention=retention, before=before, loss=grad.loss,
            fixed=dict(origin_id=fixed.geometry_artifact_id, trained_id=fixed_step.geometry_artifact_id,
                       after=logits(fixed_step)),
            gradients=parameters, trained_id=artifact.artifact_id, trained_payload=raw,
            trained_retention=updated, after=after, suffix=suffix,
        )
        if probes is not None:
            reference[turn]["cached_cue_reads"] = probes
            reference[turn]["cached_cue_steps"] = cue_steps
            reference[turn]["cached_nonneutral_vjps"] = nonneutral
    assert len({tuple(r["before"]) for r in reference.values()}) == len(ROTATIONS)
    return reference


class DampedPrefixTransportTests(unittest.TestCase):
    def test_shared_cue_transfers_on_the_registered_synthetic_fixture(self):
        import runpy
        example = Path(__file__).resolve().parents[3] / "examples/learn_cached_geometry_cue.py"
        report = runpy.run_path(str(example))["main"]()
        self.assertEqual((report["train_prefixes"],report["test_prefixes"],report["model_updates"]), (8,8,0))
        self.assertTrue(report["decoder_contexts_unchanged"])
        arms = report["arms"]
        rows = [arms[k]["test_per_prefix"] for k in ("descent", "unchanged", "ascent")]
        self.assertEqual([len(row) for row in rows], [8,8,8])
        for downhill, neutral, uphill in zip(*rows):
            self.assertLess(downhill, neutral)
            self.assertLess(neutral, uphill)

    def test_cached_cues_do_not_use_bare_or_uniform_geometry(self):
        base = load_base()
        for model in (base, base.with_damped_prefix_transport(SITE)):
            ctx = st.NativeCausalLmContext(model, PROMPT)
            with self.assertRaises(ValueError):
                ctx.read_keyed_prefix(SITE, [0.] * 3)
            with self.assertRaises(ValueError):
                ctx.read_keyed_prefix_cue_vjp(SITE, [0.] * 3, [1.] * 3)

    def test_token_menu_scoring_needs_no_geometry_and_matches_training(self):
        base = load_base()
        model = base.with_damped_prefix_transport(SITE)
        choices = [1, 4, 7]
        for m in (base, model):
            r = m.score_token_menu(PROMPT, choices, gold_index=2)
            row = m.forward(PROMPT, [1, len(PROMPT)], last_only=True).values()
            self.assertEqual(r["choice_logits"], [row[i] for i in choices])
            self.assertEqual(r["menu_winner_id"], max(choices, key=row.__getitem__))
            self.assertEqual(r["greedy_id"], max(range(len(row)), key=row.__getitem__))
            self.assertAlmostEqual(r["full_nll"], m.next_token_score(PROMPT, 7)["nll"], places=12)
            self.assertAlmostEqual(r["full_nll"], r["within_nll"] + r["coverage_nll"], places=12)
        for mix, key in [(0., "full_nll"), (1., "within_nll")]:
            g = model.geometry_token_menu_gradients(PROMPT, choices, gold_index=2, mix=mix)
            self.assertAlmostEqual(g.loss, r[key], places=6)
        for ids, gold in [([7, 4], 0), ([1, 1], 1), ([1, 4], 2), ([1, 4], True)]:
            with self.assertRaises((TypeError, ValueError)):
                base.score_token_menu(PROMPT, ids, gold_index=gold)

    def test_fixed_retention_has_no_adamw_slot_and_resumes_frozen(self):
        base = load_base()
        fixed = base.with_damped_prefix_transport(SITE, '{"learnable_retention":false}')
        learned = base.with_damped_prefix_transport(SITE)
        init = fixed.damped_prefix_transport_retention(SITE)
        def step(model, opt):
            g = model.geometry_loss_gradients(PROMPT, [1, len(PROMPT)])
            return model.step_geometry_adamw(g, opt, 1 / 128, weight_decay=0.1)
        f, state = step(fixed, st.NativeGeometryAdamW(fixed.geometry_artifact()))
        l, _ = step(learned, st.NativeGeometryAdamW(learned.geometry_artifact()))
        self.assertEqual({s["parameter"] for s in json.loads(state.to_json())["slots"]}, {"gate", "bias"})
        self.assertEqual(f.damped_prefix_transport_retention(SITE), init)
        self.assertNotEqual(l.damped_prefix_transport_retention(SITE), init)
        def channels(m):
            p, = json.loads(m.geometry_artifact().to_json())["placements"]
            return {t["name"]: t["values"] for t in p["tensors"] if t["name"] != "retention_logit"}
        self.assertEqual(channels(l), channels(f))
        self.assertNotEqual(channels(f), channels(fixed))
        a = f.geometry_artifact()
        restored = base.with_geometry(st.GeometryAdapterArtifact.from_json(a.to_json(), a.artifact_id, base.base_model_identity))
        opt = st.NativeGeometryAdamW.from_json(state.to_json(), state.checkpoint_id, restored.geometry_artifact())
        resumed, _ = step(restored, opt)
        self.assertEqual(resumed.damped_prefix_transport_retention(SITE), init)
        self.assertEqual(resumed.geometry_artifact_id, step(f, state)[0].geometry_artifact_id)

    def test_training_checkpoint_and_cache(self):
        check(self)

    def test_keyed_training_checkpoint_and_cache(self):
        check(self, keyed=True)

    def test_shared_options_and_admission(self):
        base = load_base()
        model = base.with_damped_prefix_transport(SITE)
        self.assertEqual(model.geometry_artifact_id,
                         base.with_damped_prefix_transport(SITE, "{}").geometry_artifact_id)
        self.assertAlmostEqual(model.damped_prefix_transport_retention(SITE), 0.9)
        with self.assertRaises(ValueError):
            base.damped_prefix_transport_retention(SITE)
        with self.assertRaises(ValueError):
            model.with_damped_prefix_transport(SITE)
        for invalid in ('{"retention":1}', '{"rotation":"random"}', '{"unknown":1}', " " * 4097):
            with self.subTest(invalid=invalid[:32]), self.assertRaises(ValueError):
                base.with_damped_prefix_transport(SITE, invalid)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in ("--emit-bridge", "--emit-keyed-bridge") and __debug__:
        report = check(unittest.TestCase(), keyed=sys.argv[1] == "--emit-keyed-bridge")
        with Path(sys.argv[2]).open("x", encoding="utf-8") as out:
            json.dump(report, out, allow_nan=False, sort_keys=True)
    else:
        if not __debug__:
            sys.exit("damped transport checks require assertions")
        unittest.main()

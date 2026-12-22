"""Native preparation, matrix inference and guarded learning share one binding."""

import ast
import json
import math
from pathlib import Path
import runpy
from struct import pack
import tempfile
import unittest

import spiraltorch as st


ROOT = Path(__file__).resolve().parents[3]
SITE = "transformer.h.1.mlp"
ROUTE = dict(position=0, positive_id=2, negative_id=5)
SHARED = [0.25, -0.375, 0.125]
PLACEMENTS = ("history", "residual", "normalized")


class BoundRoleTest(unittest.TestCase):
    def test_projected_fit_surface(self):
        for phase in ("Onset", "Stop", "Continuation"):
            fit = getattr(st, f"NativeCausalLmProjected{phase}Fit")
            self.assertTrue(callable(fit.propose))
            self.assertTrue(callable(getattr(fit, "add_first" if phase == "Onset" else "add_answer")))
            for method in ("fit", "generator", "teacher"):
                name = f"projected_{phase.lower()}_{method}"
                self.assertTrue(callable(getattr(st.NativeCausalLmSpanResponseRoute, name)))
        self.assertTrue(callable(st.NativeCausalLmInstructionPairFit.optimal_candidate_scan))
        self.assertTrue(callable(st.NativeCausalLmInstructionCandidateScan.refresh))

    @classmethod
    def setUpClass(cls):
        example = runpy.run_path(str(ROOT / "examples/learn_keyed_next_token_cue.py"))
        cls.model = example["public_model"]().with_forward_readout_storage(
            "original_packed"
        )

    def readout(self, ids, *, route=ROUTE, **kwargs):
        config = dict(bind_positions=[2, 4], axes=[0, 1, 2], max_cache_values=256)
        return self.model.prepare_bound_role_readout(
            SITE, ids, **route, **{**config, **kwargs}
        )

    def test_native_causal_lm_exports_are_public_and_declared_in_the_shipped_stub(self):
        native = st._rs  # The facade also accepts a spiraltorch_native extension.
        self.assertIsNotNone(native)

        stub = ast.parse(Path(st.__file__).with_name("__init__.pyi").read_bytes())
        declared = {
            node.name: {
                member.name for member in node.body if isinstance(member, ast.FunctionDef)
            } | {
                member.target.id for member in node.body
                if isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name)
            }
            for node in stub.body if isinstance(node, ast.ClassDef)
        }
        classes = {
            name: cls for name, cls in vars(native).items()
            if name.startswith("NativeCausalLm") and isinstance(cls, type)
        }
        self.assertIn("NativeCausalLmBoundRoleArtifact", classes)
        for name, cls in classes.items():
            with self.subTest(name=name):
                self.assertIs(getattr(st, name, None), cls)
                self.assertIn(name, declared)
                members = {key for key in vars(cls) if not key.startswith("_")}
                self.assertEqual(members - declared[name], set())

    def test_scored_step_returns_an_owned_spiraltorch_tensor(self):
        ids = [2, 1, 7, 0, 4]
        view = self.readout(ids)
        art = st.NativeCausalLmBoundRoleArtifact.from_readouts(
            [view], SHARED, [0.25] * 9, 1.0, site="residual"
        )
        release = {"hold_steps": 1, "fade_steps": 2, "final_scale": 0}
        cfg = json.dumps(dict(max_new_tokens=3, seed=17, role_release=release, decoding=dict(
            selection="sample", top_k=2, distribution=dict(kind="softmax", temperature=0.7)
        )))
        reference, cursor = (art.generator(view, ids, cfg) for _ in range(2))
        expected = [reference.step() for _ in range(3)]
        teacher = view.prepare_continuation(json.dumps(dict(
            targets=[dict(token_id=r["token_id"]) for r in expected]
        )))
        seen = [cursor.step_with_logits() for _ in range(3)]
        self.assertIsNone(cursor.step_with_logits())
        self.assertEqual(cursor.checkpoint_with_id(), reference.checkpoint_with_id())
        del cursor
        for index, ((report, row), want) in enumerate(zip(seen, expected), 1):
            self.assertEqual(report, want)
            self.assertIsInstance(row, st.Tensor)
            values = row.tolist()[0]
            self.assertEqual(row.shape(), (1, len(values)))
            reference_row = teacher.decision_logits(art, index, role_release_json=json.dumps(release))
            self.assertEqual(pack(f"<{len(values)}f", *values), pack(f"<{len(reference_row)}f", *reference_row))
            self.assertEqual(row.to_f32le_bytes(), pack(f"<{len(reference_row)}f", *reference_row))
            self.assertEqual(report["logit"], values[report["token_id"]])
        values = [0., -0., 1.25, -2.5]
        self.assertEqual(st.Tensor(values, shape=(2, 2)).to_f32le_bytes(), pack("<4f", *values))

    def test_role_doublet_uses_one_anchor_and_returns_no_half_update(self):
        v = self.readout([2, 1, 7, 0, 4])
        a = st.NativeCausalLmBoundRoleArtifact.from_readouts(
            [v], SHARED, [0.25] * 9, 1.0, site="residual"
        )
        before = a.to_json()
        def prepare(ids):
            return v.prepare_continuation(json.dumps({"targets": [{"token_id": i} for i in ids]}))
        x, y = prepare([7, 4]), prepare([4, 7])
        rows = [case.decision_logits(a, 2) for case in (x, y)]
        rivals = [0, 6]
        gain = math.fsum([rows[0][6], -rows[0][0], rows[1][0], -rows[1][6]])
        policy = dict(kind="matched_outside", rivals=rivals, at_decision=2, assignment="max_total_margin")
        plan = dict(policy=policy, max_distance=1/64)
        report, candidate = x.propose_role_doublet(y, a, json.dumps(plan))
        self.assertEqual(report["assignment"]["swap_gain"], gain)
        self.assertEqual(report["assignment"]["assigned"], rivals[::-1] if gain > 0 else rivals)
        self.assertEqual(report["candidate_artifact_id"], candidate.artifact_id if candidate else None)
        self.assertNotIn("intermediate_json", report)
        held, none = x.propose_role_doublet(y, a, json.dumps(dict(plan, max_distance=0)))
        self.assertEqual((held["status"], held["second"], none), ("first_refused", None, None))
        for bad, payload in [(x, json.dumps(plan)), (prepare([4, 1]), json.dumps(plan)),
                             (y, json.dumps(dict(plan, policy=dict(policy, rivals=[0, 0])))),
                             (y, json.dumps(plan) + " " * 512)]:
            with self.assertRaises(ValueError):
                x.propose_role_doublet(bad, a, payload)
        self.assertEqual(a.to_json(), before)

    def test_successor_credit_falls_back_and_holds_without_mutating_origin(self):
        v = self.readout([2, 1, 7, 0, 4])
        a = st.NativeCausalLmBoundRoleArtifact.from_readouts([v], SHARED, [0.25]*9, 1., site="residual")
        x = v.prepare_continuation('{"targets":[{"token_id":7},{"token_id":1}]}')
        before = a.to_json()
        report,b = x.propose_successor_credit(a, '{"rivals":1,"mix":0}', max_distance=1/64)
        standard,ref = a.propose_continuation_nll_step([x], '{"cases":[{}],"max_distance":0.015625}')
        self.assertIn(report["choice"], ("baseline","hold"))
        self.assertEqual(report["policy"], "baseline_protected")
        self.assertEqual(b.artifact_id if b else None,ref.artifact_id if ref else None)
        hold,none = x.propose_successor_credit(a, '{"rivals":1,"mix":0.5}', max_distance=0)
        self.assertEqual((hold["choice"],none),("hold",None))
        with self.assertRaises(ValueError):
            x.propose_successor_credit(a, '{"rivals":1,"mix":0.5}', policy="ignore_baseline", max_distance=1/64)
        with self.assertRaises((ValueError, TypeError)):
            x.propose_successor_credit(a, '{"rivals":1,"mix":0.5}', max_distance=True)
        self.assertEqual(a.to_json(),before)

    def test_witnesses_are_validated_even_on_hold(self):
        v = self.readout([2, 1, 7, 0, 4])
        a = st.NativeCausalLmBoundRoleArtifact.from_readouts([v], SHARED, [0.25]*9, 1., site="residual")
        def make(ids):
            return v.prepare_continuation(json.dumps({"targets":[{"token_id":i} for i in ids]}))
        s,l,h = make([7,1]),make([2,3]),make([3,2])
        before = a.to_json()
        rep,no = s.propose_witnessed_successor_credit(a,l,h,'{"rivals":1,"mix":0.5}',max_distance=0.)
        self.assertEqual((rep["choice"],no),("hold",None))
        self.assertEqual(rep["witnesses"],[{"preparation_id":w.preparation_id,"comparison":None} for w in (l,h)])
        for x,y in ((s,h),(l,l),(l,make([3]))):
            with self.assertRaises(ValueError):
                s.propose_witnessed_successor_credit(a,x,y,'{"rivals":1,"mix":0.5}',max_distance=0.)
        self.assertEqual(a.to_json(),before)

    def test_finite_gradient_trials_are_independent_owned_artifacts(self):
        v = self.readout([2, 1, 7, 0, 4])
        a = st.NativeCausalLmBoundRoleArtifact.from_readouts([v], SHARED, [0.25] * 9, 1., site="residual")
        before = a.to_json()
        x = v.prepare_continuation('{"targets":[{"token_id":7},{"token_id":1}]}')
        r = '{"rivals":1,"mix":0.5}'
        t = x.decision_gradient_trials(a, 1, r, max_distance=1/64)
        self.assertEqual(set(t), {"baseline","norm_only","direction_only","both"})
        self.assertTrue(all(0.015 < a.role_distance_to(v) <= 1/64 for v in t.values()))
        self.assertIsNone(x.decision_gradient_trials(a, 2, r, max_distance=1/64,
                          role_release_json='{"hold_steps":1,"fade_steps":1,"final_scale":0}'))
        with self.assertRaises((TypeError, ValueError)):
            x.decision_gradient_trials(a, True, r, max_distance=1/64)
        with self.assertRaises((TypeError, ValueError)):
            x.decision_gradient_trials(a, 1, r, max_distance=True)
        self.assertEqual(a.to_json(), before)

    def test_raw_decision_components_keep_release_and_artifact_identity(self):
        v = self.readout([2, 1, 7, 0, 4])
        a = st.NativeCausalLmBoundRoleArtifact.from_readouts([v], SHARED, [0.25] * 9, 1., site="residual")
        x = v.prepare_continuation('{"targets":[{"token_id":7},{"token_id":1}]}')
        before = a.to_json()
        r = x.decision_gradient_components(a, b'{"rivals":1,"mix":0}', role_release_json='{"hold_steps":1,"fade_steps":1,"final_scale":0}')
        self.assertEqual((r["preparation_id"], r["artifact_id"], r["role_parameters"]), (x.preparation_id, a.artifact_id, 9))
        self.assertEqual(r["mean_full"], r["mean_mixed"])
        self.assertEqual([s["target_id"] for s in r["decisions"]], [7, 1])
        self.assertEqual(r["decisions"][1]["full"], [0.] * 9)
        self.assertTrue(any(r["mean_full"]))
        self.assertEqual(r["mean_full"], [v/2 for v in r["decisions"][0]["full"]])
        for bad in ('{}', ' ' * 5000, '{"rivals":0,"mix":0.5}'):
            with self.assertRaises(ValueError):
                x.decision_gradient_components(a, bad)
        self.assertEqual(a.to_json(), before)

    def test_rival_transition_against_two_full_rows(self):
        v = self.readout([2, 1, 7, 0, 4])
        make = st.NativeCausalLmBoundRoleArtifact.from_readouts
        a = make([v], SHARED, [0.25] * 9, 1., site="residual")
        b = make([v], SHARED, [-0.375] * 9, 1., site="normalized")
        x = v.prepare_continuation('{"targets":[{"token_id":7},{"token_id":1}]}')
        release = '{"hold_steps":0,"fade_steps":2,"final_scale":0.25}'
        z, w = [x.decision_logits(u, 2, role_release_json=release) for u in (a, b)]
        r = x.compare_decision_rivals(a, b, 2, role_release_json=release)
        rival = lambda row: max((i for i in range(len(row)) if i != 1), key=row.__getitem__)
        i, j = rival(z), rival(w)
        self.assertEqual((r["before"]["strongest_rival_id"], r["after"]["strongest_rival_id"]), (i, j))
        self.assertEqual((r["fixed_rival_gain"], r["takeover_cost"], r["realized_gain"]),
                         (math.fsum([w[1], -w[i], -z[1], z[i]]), w[j]-w[i],
                          math.fsum([w[1], -w[j], -z[1], z[i]])))
        self.assertEqual((r["bound_ids"], r["role_scale"], r["preparation_id"]), ([7, 4], 0.25, x.preparation_id))
        self.assertEqual(x.compare_decision_rivals(a, a, 1)["realized_gain"], 0)
        for bad in (True, 0, 3):
            with self.assertRaises((TypeError, ValueError)):
                x.compare_decision_rivals(a, b, bad)

    def test_decision_scoped_rivals_are_training_only(self):
        view = self.readout([2, 1, 7, 0, 4])
        role = st.NativeCausalLmBoundRoleArtifact.from_readouts(
            [view], SHARED, [0.125] * 9, 1., site="residual"
        )
        sample = view.prepare_continuation('{"targets":[{"token_id":7},{"token_id":4}]}')
        obj = '{"at_decision":2,"competition":{"rivals":1,"mix":0.5}}'
        plan = '{"cases":[{}],"max_distance":0.015625}'
        before = role.to_json()
        score = sample.score(role, objective_json=obj)
        self.assertEqual(score["competition_decision"], 2)
        self.assertEqual(["competition" in step for step in score["steps"]], [False, True])
        self.assertEqual(score["mean_nll"], sample.score(role)["mean_nll"])
        report, candidate = role.propose_continuation_nll_step([sample], plan, objective_json=obj)
        self.assertEqual(report["checks"][0]["before"], score)
        self.assertEqual(candidate is not None, report["status"] == "accepted")
        self.assertEqual(role.to_json(), before)
        short = view.prepare_continuation('{"targets":[{"token_id":4}]}')
        with self.assertRaises((ValueError, RuntimeError)):
            short.score(role, objective_json=obj)

    def test_third_competitor_uses_unmasked_row_and_never_mutates_inference(self):
        v = self.readout([2, 1, 7, 0, 4])
        a = st.NativeCausalLmBoundRoleArtifact.from_readouts([v], SHARED, [0.25] * 9, 1., site="residual")
        pool = [6, 7, 4, 2, 0]
        case = v.prepare_continuation('{"targets":[{"token_id":7},{"token_id":4}]}')
        z = case.decision_logits(a, 2)
        allowed = [i for i in pool if i not in (7, 4)]
        hard = min(allowed, key=lambda i: (-z[i], i))
        plain = case.score(a)
        for mode, third in [("hardest", hard), ("first_eligible", allowed[0])]:
            recipe = json.dumps(dict(at_decision=2, outside_rival=dict(pool=pool, selection=mode)))
            score = case.score(a, objective_json=recipe)
            self.assertEqual(score["mean_nll"], plain["mean_nll"])
            self.assertNotIn("outside_rival", score["steps"][0])
            exp = score["steps"][1]["outside_rival"]
            self.assertEqual((exp["rival_id"], exp["hardest_id"], exp["pool_logits"]), (third, hard, [z[i] for i in pool]))
            peak = max(z[i] for i in (4, 7, third))
            self.assertAlmostEqual(exp["nll"], peak-z[4]+math.log(sum(math.exp(z[i]-peak) for i in (4, 7, third))), places=13)
        self.assertEqual(case.decision_logits(a, 2), z)

    def test_first_source_plane_forms_are_training_only_and_bounded(self):
        view = self.readout([2, 1, 7, 0, 4])
        prior = st.NativeCausalLmBoundRoleArtifact.from_readouts(
            [view], SHARED, [0.] * 9, 0., site="normalized",
        )
        role = prior.with_source_plane()
        self.assertEqual(role.with_source_plane_turn(0.25).to_json(), role.to_json())
        for bad in (False, "0.25", None):
            with self.subTest(turn=bad), self.assertRaises((TypeError, ValueError)):
                role.with_source_plane_turn(bad)
        sample = view.prepare_continuation('{"targets":[{"token_id":5}]}')
        score = sample.score_source_plane(role, [7, 4, 5, 1])
        self.assertEqual(score["form_ids"], [1, 4, 5, 7])
        self.assertEqual(score["source_ids"], [7, 4])
        self.assertAlmostEqual(score["membership_nll"] + score["conditional_nll"], score["full_nll"])
        self.assertEqual(role.role_logits(view), prior.role_logits(view))
        self.assertEqual(role.without_source_plane().to_json(), prior.to_json())
        class Unreadable:
            def __len__(self): return 17
            def __getitem__(self, i): raise AssertionError("read before admission")
        for forms in (Unreadable(), [4, 7], [7, 7, 5], [True, 4, 5, 7]):
            with self.subTest(forms=type(forms).__name__), self.assertRaises((TypeError, ValueError, RuntimeError)):
                sample.score_source_plane(role, forms)
        with self.assertRaises((TypeError, ValueError, RuntimeError)):
            sample.propose_source_plane_step(role, [7, 4, 5], max_distance=True)
        with self.assertRaises((TypeError, ValueError, RuntimeError)):
            role.with_source_plane_policy("unknown")

    def test_source_plane_alternatives_are_independent_and_do_not_select_an_artifact(self):
        view = self.readout([2, 1, 7, 0, 4])
        prior = st.NativeCausalLmBoundRoleArtifact.from_readouts(
            [view], SHARED, [0.] * 9, 0., site="normalized",
        )
        role = prior.with_source_plane()
        original = role.to_json()
        case = view.prepare_continuation('{"targets":[{"token_id":5}]}')
        forms = [7, 4, 5, 1]
        for distance, release in [(0., None), (1/64, None),
                                  (1/64, '{"hold_steps":0,"fade_steps":1,"final_scale":0}')]:
            options = dict(max_distance=distance, role_release_json=release)
            candidates = case.propose_source_plane_alternatives(role, forms, **options)
            self.assertEqual(set(candidates), {"full", "membership", "conditional"})
            for name, (report, artifact) in candidates.items():
                old, expected = case.propose_source_plane_step(role, forms, objective=name, **options)
                self.assertEqual(report, old)
                self.assertEqual(artifact is not None, report["status"] == "accepted")
                self.assertEqual(artifact.to_json() if artifact else None, expected.to_json() if expected else None)
        self.assertEqual(role.to_json(), original)
        for bad, distance in [(forms, True), (forms, float("nan")), ([7, 4], 0.1), ([7, 4, 5, 5], 0.1)]:
            with self.assertRaises((TypeError, ValueError, RuntimeError)):
                case.propose_source_plane_alternatives(role, bad, max_distance=distance)

    def test_continuation_nll_alternatives_are_independent_guarded_candidates(self):
        v = self.readout([2, 1, 7, 0, 4])
        role = st.NativeCausalLmBoundRoleArtifact.from_readouts([v], SHARED, [0.25] * 9, 1., site="normalized")
        def sample(t):
            return v.prepare_continuation(json.dumps({"targets": [{"token_id": i, "foil_id": 1} for i in t]}))
        bank = [sample([7, 5]), sample([4, 7])]
        plan = json.dumps({"cases": [{}, {"guard_only": True, "protect_foils": True}], "max_distance": 1/64}).encode()
        original = role.to_json()
        alternatives = role.propose_continuation_nll_alternatives(bank, plan)
        self.assertEqual(set(alternatives), {"full", "membership", "conditional"})
        for name, (r, a) in alternatives.items():
            objective = None if name == "full" else json.dumps({"bound_pair": name})
            separate, expected = role.propose_continuation_nll_step(bank, plan, objective_json=objective)
            self.assertEqual(json.dumps(r, sort_keys=True), json.dumps(separate, sort_keys=True))
            self.assertEqual(a.to_json() if a else None, expected.to_json() if expected else None)
        self.assertEqual(role.to_json(), original)
        with self.assertRaises((TypeError, ValueError, RuntimeError)):
            role.propose_continuation_nll_alternatives([object(), bank[1]], plan)
        class Oversized:
            def __len__(self): return 9
            def __getitem__(self, i): raise AssertionError("read a rejected collection")
        with self.assertRaises((TypeError, ValueError, RuntimeError)):
            role.propose_continuation_nll_alternatives(Oversized(), plan)

    def test_history_aware_sampler_refuses_a_different_sequence_and_replays_chunks(self):
        prefix = [0, 9, 7, 1, 4]
        route = dict(position=5, positive_id=2, negative_id=5)
        seed = self.model.prepare_bound_role_prefix(
            SITE, prefix, bind_positions=[2, 4], axes=[0, 1, 2],
        )
        view = seed.bind_suffix([2], **route)
        ids = prefix + [2]
        artifact = st.NativeCausalLmBoundRoleArtifact.from_readouts(
            [view], SHARED, [0.25] * 9, 1., site="residual",
        )
        cfg = json.dumps(dict(
            max_new_tokens=3, seed=73, decoding=dict(
                selection="sample", top_k=8, top_p=0.95,
                distribution=dict(kind="zspace", config=dict(ngram_size=2,
                                  ngram_window=8, ngram_repression_strength=2.0)),
            ),
        ))

        class TooShort:
            def __len__(self):
                return 5

            def __getitem__(self, _):
                raise AssertionError("IDs read before length validation")

        with self.assertRaisesRegex(ValueError, "prompt length"):
            artifact.generator(view, TooShort(), cfg)
        with self.assertRaisesRegex(ValueError, "prompt IDs"):
            artifact.generator(view, ids[:-1] + [5], cfg)
        with self.assertRaisesRegex(ValueError, "prompt IDs"):
            artifact.generator(view, [9, 0, *ids[2:]], cfg)
        cur = artifact.generator(view, ids, cfg)
        rows = [cur.step() for _ in range(3)]
        for i, row in enumerate(rows):
            self.assertEqual(row["step"], i + 1)
            self.assertEqual(row["evaluated_tokens"], len(ids) + i)
            self.assertEqual(row["token_id"], row["decoding"]["token_id"])
            self.assertIsNotNone(row["decoding"]["zspace_contract"])
            self.assertTrue(0. <= row["sampling_uniform"] < 1.)
        chunked = artifact.generator(view, ids, cfg)
        self.assertEqual(chunked.advance_ids(2), cur.generated_ids[:2])
        self.assertEqual(chunked.step(), rows[2])
        self.assertEqual(chunked.generated_ids, cur.generated_ids)
        self.assertIsNone(chunked.step())
        timed = artifact.generator(view, ids, cfg)
        with self.assertRaises((ValueError,TypeError)):
            timed.advance_ids_profiled(True)
        report = timed.advance_ids_profiled(3)
        self.assertEqual(report["schema"], "spiraltorch.bound_role_decode_phases.v1")
        self.assertEqual(report["token_ids"], cur.generated_ids)
        self.assertTrue(all(math.isfinite(report[k]) and report[k]>=0
                            for k in ("kv_suffix_ms","role_and_vocab_ms","selection_ms")))
        self.assertEqual(timed.checkpoint_with_id(), cur.checkpoint_with_id())
        self.assertEqual(timed.advance_ids_profiled(1)["token_ids"], [])

    def test_bound_cursor_windows_are_portable_before_ids_are_read(self):
        ids = [2, 9, 7, 1, 4]
        view = self.readout(ids)
        artifact = st.NativeCausalLmBoundRoleArtifact.from_readouts(
            [view], SHARED, [0.] * 9, 1., site="residual",
        )
        def config(field, value):
            return json.dumps(dict(max_new_tokens=1, decoding=dict(
                distribution=dict(kind="zspace", config={field: value}))))
        class Unreadable:
            def __len__(self):
                return len(ids)
            def __getitem__(self, index):
                raise AssertionError("IDs read before portable checkpoint validation")
        for field in ("repression_window", "ngram_size", "ngram_window"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                artifact.generator(view, Unreadable(), config(field, 2**32))
        cursor = artifact.generator(view, ids, config("repression_window", 2**32 - 1))
        payload, pin = cursor.checkpoint_with_id()
        self.assertEqual(json.loads(payload)["decoding"]["config"]["distribution"]["config"]["repression_window"], 2**32 - 1)
        restored = artifact.restore_generator(view, payload, expected_id=pin, prompt_ids=ids)
        self.assertEqual(restored.step(), cursor.step())

    def test_invalid_selectors_radius_and_gradient_budget_do_not_read_parameters(self):
        class Unreadable:
            def __len__(self):
                raise AssertionError("inspected a parameter or bank before admission")
            def __getitem__(self, index):
                raise AssertionError("read a parameter or bank before admission")
        v = Unreadable()
        a = self.readout([2, 9, 7, 1, 4])
        b = self.readout([5, 9, 7, 1, 4])
        with self.assertRaises(ValueError):
            a.role_logits(v, v, 1, site="x" * 33)
        with self.assertRaisesRegex(ValueError, "gradient values"):
            st.prepare_paired_bound_role_origin([(a, b, 7, 4)], v, v, 1, site="residual", max_gradient_values=0)
        for call in (st.propose_paired_bound_role_common_step, st.propose_paired_role_common_step):
            with self.assertRaises(ValueError):
                call(v, v, v, 1, site="residual", max_distance=-1)
        with self.assertRaisesRegex(ValueError, "text exceeds"):
            st.prepare_paired_bound_role_origin(v, v, v, 1, site="residual", route_policy="\u03bb" * 33)
        with self.assertRaisesRegex(ValueError, "text exceeds"):
            st.propose_paired_role_bank_step(v, 0, v, v, 1, site="residual", direction="\u03bb" * 33, max_distance=0)

    def test_checkpointed_sampling_restores_byte_pin_and_same_policy_report(self):
        prefix = [0, 9, 7, 1, 4]
        ids = prefix + [2]
        route = dict(position=5, positive_id=2, negative_id=5)
        readout = self.model.prepare_bound_role_prefix(
            SITE, prefix, bind_positions=[2, 4], axes=[0, 1, 2],
        ).bind_suffix([2], **route)
        artifact = st.NativeCausalLmBoundRoleArtifact.from_readouts(
            [readout], SHARED, [0.25] * 9, 1., site="residual",
        )
        config = json.dumps(dict(max_new_tokens=3, seed=(1 << 64) - 5, decoding=dict(
            selection="sample", top_k=8, top_p=0.95,
            distribution=dict(kind="zspace", config=dict(ngram_size=2, ngram_window=8,
                                                             ngram_repression_strength=2.0)),
        )))
        live = artifact.generator(readout, ids, config)
        reference = artifact.generator(readout, ids, config)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "two.json"
            steps, pin = live.advance_to_checkpoint_new(2, path)
            self.assertEqual(steps, [reference.step(), reference.step()])
            raw = path.read_bytes()
            self.assertEqual((raw.decode(), pin), live.checkpoint_with_id())
            self.assertNotIn("prompt_ids", json.loads(raw))
            with self.assertRaises(OSError):
                live.advance_to_checkpoint_new(3, path)
            self.assertEqual(raw, path.read_bytes())
            self.assertEqual((raw.decode(), pin), live.checkpoint_with_id())
            saved = Path(tmp) / "save-only.json"
            self.assertEqual(live.save_checkpoint_new(saved), pin)
            self.assertEqual(saved.read_bytes(), raw)

        class Unreadable:
            def __len__(self):
                return len(ids)

            def __getitem__(self, _):
                raise AssertionError("read prompt before checkpoint admission")

        with self.assertRaisesRegex(ValueError, "pinned identity"):
            artifact.restore_generator(readout, raw + b" ", expected_id=pin, prompt_ids=Unreadable())
        with self.assertRaisesRegex(ValueError, "prompt length"):
            artifact.restore_generator(readout, raw, expected_id=pin)
        with self.assertRaisesRegex(ValueError, "prompt IDs"):
            artifact.restore_generator(readout, raw, expected_id=pin, prompt_ids=ids[::-1])
        with self.assertRaisesRegex(ValueError, "origin differs"):
            artifact.restore_generator(self.readout(ids, route=route), raw, expected_id=pin,
                                       prompt_ids=Unreadable())
        recovered = artifact.restore_generator(readout, raw, expected_id=pin, prompt_ids=ids)
        self.assertEqual(recovered.checkpoint_with_id(), (raw.decode(), pin))
        self.assertEqual(recovered.evaluated_token_count, len(ids) + 1)
        self.assertEqual(recovered.step(), reference.step())
        self.assertEqual(recovered.finish_reason, "length")
        self.assertEqual(recovered.generated_ids, reference.generated_ids)

    def test_role_release_scores_scaled_roles_at_the_same_prefix(self):
        ids = [2, 9, 7, 1, 4]
        readout = self.readout(ids)
        config = dict(max_new_tokens=4, role_release=dict(
            hold_steps=1, fade_steps=2, final_scale=0.,
        ))
        role = [0.125, -0.25, 0.375] * 3
        for site in PLACEMENTS:
            with self.subTest(site=site):
                artifact = st.NativeCausalLmBoundRoleArtifact.from_readouts(
                    [readout], SHARED, role, 16., site=site,
                )
                live = artifact.generator(readout, ids, json.dumps(config))
                view = readout
                replay = None
                for i, scale in enumerate((1., 0.5, 0., 0.)):
                    row = live.step()
                    self.assertEqual(row["role_scale"], scale)
                    z = view.role_logits(SHARED, [v * scale for v in role], 16., site=site)
                    token = max(range(len(z)), key=z.__getitem__)
                    self.assertEqual((row["token_id"], row["logit"]), (token, z[token]))
                    if replay is not None:
                        self.assertEqual(replay.step(), row)
                    if i == 1:
                        raw, pin = live.checkpoint_with_id()
                        self.assertEqual(json.loads(raw)["schema"], "spiraltorch.bound_role_generation.v2")
                        replay = artifact.restore_generator(
                            readout, raw, expected_id=pin, prompt_ids=ids,
                        )
                        self.assertEqual(replay.checkpoint_with_id(), (raw, pin))
                    if i < 3:
                        view = view.with_suffix([token])

        class Unreadable:
            def __len__(self):
                return len(ids)

            def __getitem__(self, _):
                raise AssertionError("IDs read before release admission")

        config["role_release"]["fade_steps"] = 0
        with self.assertRaisesRegex(ValueError, "nonempty fade"):
            artifact.generator(readout, Unreadable(), json.dumps(config))

    def test_release_step_returns_a_new_usable_artifact_and_keeps_the_origin(self):
        ids = [2, 0, 9, 1, 4]
        first = self.readout(ids)
        second = self.readout([5, *ids[1:]])
        role = [0.125, -0.25, 0.375] * 3
        kind = st.NativeCausalLmBoundRoleArtifact
        artifact = kind.from_readouts([first, second], SHARED, role, 16., site="normalized")
        saved = artifact.to_json()
        release = dict(hold_steps=1, fade_steps=2, final_scale=0.)
        plan = dict(target_pairs=[[7, 3], [7, 3], [4, 4], [7, 3]],
                    role_release=release, max_distance=0.125)
        result, candidate = artifact.propose_release_step(first, second, json.dumps(plan))
        self.assertEqual(result["schema"], "spiraltorch.bound_role_release_training.v1")
        self.assertEqual(result["origin_artifact_id"], artifact.artifact_id)
        self.assertEqual(result["step"]["status"], "accepted")
        self.assertEqual(result["step"]["active_lanes"], 4)
        self.assertEqual(result["candidate_artifact_id"], candidate.artifact_id)
        self.assertEqual(candidate.role_parameters, result["step"]["next_role"])
        self.assertEqual(artifact.to_json(), saved)
        self.assertEqual([o["decision"] for o in result["observations"]], [1, 2, 4])
        self.assertEqual([o["role_scale"] for o in result["observations"]], [1., 0.5, 0.])
        self.assertEqual(result["observations"][-1]["evaluated_tokens"], [8, 8])
        self.assertEqual(result["step"]["checks"][-1]["margin_gains"], [0., 0.])
        restored = kind.from_json(candidate.to_json(), expected_id=candidate.artifact_id)
        cursor = restored.generator(first, ids, json.dumps(dict(max_new_tokens=4, role_release=release)))
        self.assertEqual([cursor.step()["role_scale"] for _ in range(4)], [1., 0.5, 0., 0.])
        muted, blocked = artifact.propose_release_step(first, second, json.dumps(
            plan | dict(role_release=dict(hold_steps=0, fade_steps=1, final_scale=0.)),
        ))
        self.assertIsNone(blocked)
        self.assertIsNone(muted["candidate_artifact_id"])
        self.assertEqual(muted["step"]["status"], "no_active_gradient")
        with self.assertRaisesRegex(ValueError, "outside the vocabulary"):
            artifact.propose_release_step(first, second, json.dumps(
                plan | dict(target_pairs=[[7, 3], [4, 4], [1 << 30, 1]]),
            ))

    def test_release_bank_guard_can_veto_without_steering(self):
        ids = [2, 0, 9, 1, 4]
        first = self.readout(ids)
        second = self.readout([5, *ids[1:]])
        role = [0.125, -0.25, 0.375] * 3
        artifact = st.NativeCausalLmBoundRoleArtifact.from_readouts(
            [first, second], SHARED, role, 16., site="normalized",
        )
        release = dict(hold_steps=1, fade_steps=2, final_scale=0.)
        case = dict(target_pairs=[[7, 3], [7, 3], [4, 4], [7, 3]], role_release=release)
        guard = dict(target_pairs=[[3, 7], [3, 7]], guard_only=True,
                     role_release=dict(hold_steps=1, fade_steps=1, final_scale=0.5))
        guarded = json.dumps(dict(cases=[case, guard]))
        view_pairs = [(first, second), (first, second)]
        saved = artifact.to_json()
        bank = artifact.prepare_release_bank(view_pairs, guarded)
        self.assertIsInstance(bank, st.NativeCausalLmPreparedBoundRoleReleaseBank)
        self.assertEqual(bank.case_count, 2)
        for distance in (0.125, 0.0625):
            report, candidate = bank.propose(artifact, max_distance=distance)
            self.assertIsNone(candidate)
            self.assertEqual(report["schema"], "spiraltorch.bound_role_release_bank.v1")
            self.assertEqual(report["step"]["status"], "would_regress")
            self.assertEqual(report["step"]["active_lanes"], 4)
            self.assertEqual(report["observations"][-1]["case_index"], 1)
            self.assertLess(max(report["step"]["checks"][-1]["margin_gains"]), 0.)
        allowed = json.dumps(dict(cases=[case, guard | dict(target_pairs=[[7, 3], [7, 3]])]))
        bank = artifact.prepare_release_bank(view_pairs, allowed.encode())
        report, candidate = bank.propose(artifact, max_distance=0.125)
        self.assertEqual(report["step"]["status"], "accepted")
        self.assertEqual(report["candidate_artifact_id"], candidate.artifact_id)
        self.assertNotEqual(candidate.to_json(), saved)
        self.assertEqual(artifact.to_json(), saved)
        self.assertIn("NativeCausalLmPreparedBoundRoleReleaseBank", st.__all__)

        class Unreadable:
            def __len__(self):
                return 9

            def __getitem__(self, _):
                raise AssertionError("foreign handles read before bank admission")

        with self.assertRaisesRegex(ValueError, "readout pairs"):
            artifact.prepare_release_bank(Unreadable(), guarded)
        with self.assertRaises((ValueError, TypeError)):
            bank.propose(artifact, max_distance=True)

        calibration = dict(guard, guard_only=False, calibrate=True, target_pairs=[[7, 3], [7, 3]])
        with self.assertRaisesRegex(ValueError, "needs a cosine floor"):
            artifact.prepare_release_bank(view_pairs, json.dumps(dict(cases=[case, calibration])))
        calibrated = artifact.prepare_release_bank(
            view_pairs, json.dumps(dict(cases=[case, calibration], calibration_min_cosine=0.125)),
        )
        direct, unchanged = calibrated.propose(artifact, max_distance=0.125)
        self.assertEqual(direct["schema"], "spiraltorch.bound_role_release_bank.v2")
        self.assertEqual(direct["calibration"]["status"], "direct")
        self.assertEqual(unchanged.to_json(), candidate.to_json())
        protected = artifact.prepare_release_bank(
            [*view_pairs, (first, second)],
            json.dumps(dict(cases=[case, calibration, guard], calibration_min_cosine=0.125)),
        )
        veto, refused = protected.propose(artifact, max_distance=0.125)
        self.assertEqual(veto["calibration"], direct["calibration"])
        self.assertEqual(veto["step"]["checks"][:5], direct["step"]["checks"])
        self.assertEqual(veto["step"]["status"], "would_regress")
        self.assertIsNone(refused)

    def test_prepared_continuation_scores_raw_logits_at_fixed_targets(self):
        readout = self.readout([2, 0, 9, 1, 4])
        role = [0.125, -0.25, 0.375] * 3
        artifact = st.NativeCausalLmBoundRoleArtifact.from_readouts(
            [readout], SHARED, role, 16., site="residual",
        )
        targets = [{"token_id": 7, "foil_id": 3}, {"token_id": 4}, {"token_id": 1}]
        prepared = readout.prepare_continuation(json.dumps({"targets": targets}))
        plain = readout.prepare_continuation(json.dumps({"targets": [{"token_id": t["token_id"]} for t in targets]}))
        self.assertEqual(plain.training_example_id, prepared.training_example_id)
        self.assertNotEqual(plain.preparation_id, prepared.preparation_id)
        self.assertIsInstance(prepared, st.NativeCausalLmPreparedBoundRoleContinuation)
        self.assertEqual(prepared.target_count, 3)
        self.assertIn("NativeCausalLmPreparedBoundRoleContinuation", st.__all__)
        raw = prepared.score(artifact)
        release = dict(hold_steps=1, fade_steps=2, final_scale=0.)
        report = prepared.score(artifact, role_release_json=json.dumps(release).encode())
        self.assertEqual(raw["steps"][0], report["steps"][0])
        self.assertEqual(report["preparation_id"], prepared.preparation_id)
        self.assertEqual(report["foil_count"], 1)
        view = readout
        for i, (step, scale) in enumerate(zip(report["steps"], [1., 0.5, 0.])):
            target = targets[i]["token_id"]
            z = view.role_logits(SHARED, [v * scale for v in role], 16., site="residual")
            nll = math.log(math.fsum(math.exp(v - z[target]) for v in z))
            self.assertAlmostEqual(step["nll"], nll, places=13)
            self.assertEqual(step["role_scale"], scale)
            self.assertEqual(step["target_logit"], z[target])
            self.assertEqual(step["target_rank"], sorted(range(len(z)), key=lambda j: (-z[j], j)).index(target) + 1)
            if i < 2:
                view = view.with_suffix([target])
        self.assertNotIn("foil", report["steps"][1])
        with self.assertRaisesRegex(ValueError, "invalid target or foil"):
            readout.prepare_continuation('{"targets":[{"token_id":1,"foil_id":1}]}')
        with self.assertRaises(ValueError):
            prepared.score(artifact, role_release_json=json.dumps(dict(release, fade_steps=3)))

    def test_continuation_nll_proposal_matches_read_only_scores(self):
        readout = self.readout([2, 0, 9, 1, 4])
        def artifact(site):
            return st.NativeCausalLmBoundRoleArtifact.from_readouts(
                [readout], SHARED, [0.125, -0.25, 0.375] * 3, 16., site=site,
            )
        prepared = readout.prepare_continuation('{"targets":[{"token_id":7,"foil_id":3},{"token_id":4},{"token_id":1}]}')
        schedule = dict(hold_steps=1, fade_steps=2, final_scale=0.)
        plan = dict(cases=[dict(role_release=schedule)], max_distance=0.0625)
        residual = artifact("residual")
        refused, rejected = residual.propose_continuation_nll_step([prepared], json.dumps(plan))
        self.assertIsNone(rejected)
        self.assertEqual(refused["status"], "would_regress")
        check = refused["checks"][0]
        self.assertLess(check["trial"]["steps"][0]["nll"], check["before"]["steps"][0]["nll"])
        self.assertLess(check["nll_gain"], 0.)
        origin = artifact("normalized")
        frozen = origin.to_json()
        report, candidate = origin.propose_continuation_nll_step([prepared], json.dumps(plan))
        self.assertEqual(origin.to_json(), frozen)
        self.assertEqual(report["schema"], "spiraltorch.bound_role_continuation_nll_step.v1")
        self.assertEqual(report["status"], "accepted")
        self.assertEqual(report["active_training_cases"], 1)
        self.assertEqual(report["candidate_artifact_id"], candidate.artifact_id)
        comparison = report["checks"][0]
        self.assertEqual(comparison["before"], prepared.score(origin, role_release_json=json.dumps(schedule)))
        self.assertEqual(comparison["trial"], prepared.score(candidate, role_release_json=json.dumps(schedule)))
        self.assertGreater(comparison["nll_gain"], 0)
        self.assertEqual(comparison["before"]["steps"][2], comparison["trial"]["steps"][2])
        plan["cases"][0]["guard_only"] = True
        with self.assertRaisesRegex(ValueError, "training case"):
            origin.propose_continuation_nll_step([prepared], json.dumps(plan))

    def test_restored_artifact_carries_greedy_generation_through_cache_queries(self):
        ids = [2, 9, 7, 1, 4]
        readout = self.readout(ids)
        role = [0.125, -0.25, 0.375] * 3
        site = "residual"
        cls = st.NativeCausalLmBoundRoleArtifact
        artifact = cls.from_readouts([readout], SHARED, role, 16, site=site)
        artifact = cls.from_json(artifact.to_json(), expected_id=artifact.artifact_id)
        self.assertIn("NativeCausalLmBoundRoleGenerator", st.__all__)
        cur = artifact.greedy_generator(readout, 3)
        self.assertIsInstance(cur, st.NativeCausalLmBoundRoleGenerator)
        self.assertEqual(cur.artifact_id, artifact.artifact_id)
        manual = readout
        want = []
        for i in range(3):
            if want:
                manual = manual.with_suffix([want[-1]])
            z = artifact.role_logits(manual)
            token = max(range(len(z)), key=z.__getitem__)
            want.append(token)
            self.assertEqual(cur.step(), dict(
                step=i + 1, token_id=token, logit=z[token], evaluated_tokens=len(ids) + i,
                finish_reason="length" if i == 2 else None,
            ))
        self.assertEqual(cur.generated_ids, want)
        self.assertEqual(cur.evaluated_token_count, 7)
        self.assertIsNone(cur.step_token_id())
        self.assertEqual(cur.advance_ids(1), [])
        self.assertTrue(cur.finished)
        bulk = artifact.greedy_generator(readout, 3)
        self.assertEqual(bulk.advance_ids(2), want[:2])
        self.assertEqual(bulk.step_token_id(), want[2])
        first_eos = artifact.greedy_generator(readout, 1, eos_token_ids=[want[0]])
        self.assertEqual(first_eos.advance_ids(3), want[:1])
        self.assertEqual(first_eos.finish_reason, "eos")
        self.assertEqual(first_eos.cache_values, readout.cache_values)
        self.assertEqual(first_eos.evaluated_token_count, len(ids))
        with self.assertRaises((ValueError, TypeError)):
            artifact.greedy_generator(readout, True)
        with self.assertRaisesRegex(ValueError, "EOS IDs"):
            artifact.greedy_generator(readout, 3, eos_token_ids=[0, 0])
        tight = self.readout(ids, max_cache_values=readout.cache_values)
        with self.assertRaises(ValueError):
            artifact.greedy_generator(tight, 2)

    def test_frozen_role_loads_without_bank_and_matches_late_route_inference(self):
        prefix = [0, 9, 7, 1, 4]
        route = dict(position=6, positive_id=2, negative_id=5)
        seed = self.model.prepare_bound_role_prefix(
            SITE, prefix, bind_positions=[2, 4], axes=[0, 1, 2],
        )
        a = seed.bind_suffix([9, 2], **route)
        b = seed.bind_suffix([9, 5], **route)
        zero = [0.] * 9
        origin = st.prepare_paired_bound_role_origin([(a, b, 7, 4)], SHARED, zero,
                                                     16, site="normalized")
        recovery = origin.prepare_recovery(fallback="none", fallback_budget=0)
        proposal = recovery.select_radius([1 / 16])
        self.assertEqual(proposal["status"], "accepted")
        role = proposal["next_role"]
        artifact = recovery.freeze_role(role)
        self.assertIn("NativeCausalLmBoundRoleArtifact", st.__all__)
        self.assertEqual(origin.freeze_role(role).artifact_id, artifact.artifact_id)
        cls = st.NativeCausalLmBoundRoleArtifact
        self.assertEqual(cls.from_readouts([b, a, a], SHARED, role, 16,
                                          site="normalized").artifact_id, artifact.artifact_id)

        class TooManyReadouts:
            def __len__(self):
                return 129

            def __getitem__(self, _):
                raise AssertionError("readouts accessed before counting")

        with self.assertRaisesRegex(ValueError, "prepared readouts"):
            cls.from_readouts(TooManyReadouts(), SHARED, role, 16, site="normalized")
        encoded, identity = artifact.to_json(), artifact.artifact_id
        del artifact, origin, recovery
        decoded = cls.from_json(json.dumps(json.loads(encoded), indent=2).encode(),
                                expected_id=identity)
        self.assertEqual(decoded.role_parameters, role)
        self.assertEqual(decoded.to_json(), encoded)
        for readout in (a, b, seed.bind_suffix([9, 1], **route)):
            self.assertIsNone(decoded.validate_origin(readout))
            self.assertEqual(decoded.role_logits(readout),
                             readout.role_logits(SHARED, role, 16, site="normalized"))
        wrong = self.readout(prefix + [9, 2], route=dict(route, position=5))
        with self.assertRaisesRegex(ValueError, "binding or route mismatch"):
            decoded.validate_origin(wrong)
        with self.assertRaisesRegex(ValueError, "binding or route mismatch"):
            decoded.role_logits(wrong)
        with self.assertRaisesRegex(ValueError, "ID mismatch"):
            cls.from_json(encoded, expected_id="sha256:" + "0" * 64)
        bad = json.loads(encoded)
        bad["role_bits"][0] = 0x7F800000
        with self.assertRaisesRegex(ValueError, "invalid bound role artifact values"):
            cls.from_json(json.dumps(bad), expected_id=identity)

    def test_content_contrast_is_bound_to_observed_input_and_round_trips(self):
        prefix = [0, 9, 7, 1, 4]
        route = dict(position=5, positive_id=2, negative_id=5)

        def view(left, right, marker, *, positions=(2, 4)):
            ids = [*prefix[:2], left, prefix[3], right]
            root = self.model.prepare_bound_role_prefix(
                SITE, ids, bind_positions=positions, axes=[0],
            )
            result = root.bind_suffix([marker], **route)
            direct = self.readout([*ids, marker], route=route,
                                  bind_positions=positions, axes=[0])
            return result, direct

        def artifact(readout):
            return st.NativeCausalLmBoundRoleArtifact.from_readouts(
                [readout], [0.] * 3, [0.] * 3, 0, site="normalized",
            )

        plus, direct = view(7, 4, 2)
        minus, _ = view(7, 4, 5)
        other, _ = view(7, 4, 0)
        equal, _ = view(7, 7, 2)
        reverse, _ = view(7, 4, 2, positions=(4, 2))
        base = artifact(plus)
        spec = '{"space":"full_width","radius":0.5}'
        full = base.with_content_contrast(spec)
        axes = base.with_content_contrast('{"space":"binding_axes","radius":0.5}')
        reversed_full = artifact(reverse).with_content_contrast(spec)

        def margin(frozen, row):
            z = frozen.role_logits(row)
            return z[7] - z[4]

        forward = margin(full, plus) - margin(base, plus)
        self.assertGreater(forward, 0.)
        self.assertGreater(forward, margin(axes, plus) - margin(base, plus))
        self.assertAlmostEqual(margin(full, minus) - margin(base, minus),
                               -forward, places=5)
        self.assertAlmostEqual(margin(reversed_full, reverse) - margin(base, plus),
                               -forward, places=5)
        plain = self.model.prepare_token_routed_readout(SITE, [*prefix, 0], **route)
        self.assertAlmostEqual(margin(full, other) - margin(base, other),
                               plain.cue_route["scale"] * forward, places=5)
        self.assertEqual(full.role_logits(equal), base.role_logits(equal))
        self.assertEqual(full.role_logits(plus), full.role_logits(direct))

        self.assertNotEqual(full.artifact_id, base.artifact_id)
        self.assertNotEqual(axes.artifact_id, full.artifact_id)
        cls = st.NativeCausalLmBoundRoleArtifact
        restored = cls.from_json(full.to_json(), expected_id=full.artifact_id)
        self.assertEqual(full.role_logits(plus), restored.role_logits(plus))
        downgraded = restored.with_content_contrast()
        self.assertEqual((downgraded.artifact_id, downgraded.to_json()),
                         (base.artifact_id, base.to_json()))
        for radius in (0, -0.5, 9, True):
            with self.subTest(radius=radius), self.assertRaises(ValueError):
                base.with_content_contrast(json.dumps(dict(space="full_width", radius=radius)))
        broken = json.loads(full.to_json())
        del broken["content_contrast"]
        with self.assertRaises(ValueError):
            cls.from_json(json.dumps(broken), expected_id=full.artifact_id)

    def test_shared_prefix_binds_two_late_routes_and_reserves_child_state(self):
        self.assertIn("NativeCausalLmBoundRolePrefix", st.__all__)
        prefix = [0, 9, 7, 1, 4]
        route = dict(position=6, positive_id=2, negative_id=5)
        plus, minus = [9, 2], [9, 5]
        full = self.readout(prefix + plus, route=route)
        cap = full.cache_values
        args = dict(bind_positions=[2, 4], axes=[0, 1, 2], max_cache_values=cap)
        prepare = self.model.prepare_bound_role_prefix
        root = prepare(SITE, prefix, **args)
        self.assertIsInstance(root, st.NativeCausalLmBoundRolePrefix)
        self.assertEqual(root.token_count, len(prefix))
        seed_values = root.cache_values
        self.assertLess(seed_values, cap)

        class NoRead:
            def __init__(self, length):
                self.length = length

            def __len__(self):
                return self.length

            def __getitem__(self, _):
                raise AssertionError("IDs read before rejection")

        with self.assertRaises(ValueError):
            prepare(SITE, NoRead(len(prefix)), **dict(args, bind_positions=[3, 5]))
        with self.assertRaises(ValueError):
            root.bind_suffix(NoRead(len(plus)), **dict(route, position=4))
        with self.assertRaises(ValueError):
            root.bind_suffix(NoRead(len(plus) + 1), **route)
        with self.assertRaises((TypeError, ValueError)):
            root.bind_suffix(NoRead(len(plus)), **dict(route, position=True))
        first = root.bind_suffix(plus, **route)
        second = root.bind_suffix(minus, **route)
        self.assertEqual((first.cache_values, second.cache_values), (cap, cap))
        self.assertEqual(root.cache_values, seed_values)
        for suffix, child in ((plus, first), (minus, second)):
            direct = self.readout(prefix + suffix, route=route)
            self.assertEqual(child.features, root.features)
            self.assertEqual(child.features, direct.features)
            for site in PLACEMENTS:
                role = [0.125, -0.25, 0.375] * 3
                actual = child.role_logits(SHARED, role, 16., site=site)
                want = direct.role_logits(SHARED, role, 16., site=site)
                self.assertEqual(len(actual), len(want))
                self.assertTrue(all(math.isclose(a, b, abs_tol=2e-5, rel_tol=1e-5)
                                    for a, b in zip(actual, want)))

    def test_reversed_binding_matches_an_independently_prepared_readout(self):
        prefix = [0, 9, 7, 1, 4]
        suffix = [9, 2]
        route = dict(position=6, positive_id=2, negative_id=5)

        def prepare(positions):
            return self.model.prepare_bound_role_prefix(
                SITE, prefix, bind_positions=positions, axes=[0, 1, 2],
                max_cache_values=256,
            ).bind_suffix(suffix, **route)

        def freeze(view):
            return st.NativeCausalLmBoundRoleArtifact.from_readouts(
                [view], SHARED, [0.25] * 9, 1., site="normalized",
            ).with_content_contrast('{"space":"full_width","radius":0.5}')

        def bits(values):
            return pack(f"<{len(values)}f", *values)

        original, independent = prepare([2, 4]), prepare([4, 2])
        reverse = original.reversed_binding()
        self.assertEqual(reverse.cache_values, original.cache_values)
        self.assertEqual(bits(reverse.features), bits(independent.features))
        self.assertEqual(bits(reverse.reversed_binding().features), bits(original.features))
        forward_role, reverse_role = freeze(original), freeze(reverse)
        self.assertEqual(reverse_role.to_json(), freeze(independent).to_json())
        self.assertEqual(forward_role.to_json(), freeze(reverse.reversed_binding()).to_json())
        self.assertNotEqual(forward_role.artifact_id, reverse_role.artifact_id)
        with self.assertRaises(ValueError):
            forward_role.role_logits(reverse)
        self.assertEqual(bits(reverse_role.role_logits(reverse)),
                         bits(reverse_role.role_logits(independent)))
        self.assertEqual(reverse_role.normalized_content_precision_json(reverse),
                         reverse_role.normalized_content_precision_json(independent))

    def test_mixing_matches_plain_readout_and_the_binding_survives_a_suffix(self):
        ids = [2, 9, 7, 1, 4]
        bound = self.readout(ids)
        swapped = self.readout([2, 9, 4, 1, 7])
        plain = self.model.prepare_token_routed_readout(SITE, ids, **ROUTE)
        self.assertIn("NativeCausalLmBoundRoleReadout", st.__all__)
        self.assertIsInstance(bound, st.NativeCausalLmBoundRoleReadout)
        self.assertEqual(bound.role_values, 9)
        self.assertEqual(bound.cache_values, plain.cache_values + 3)
        self.assertEqual(bound.features, [-x for x in swapped.features])
        self.assertGreater(math.hypot(*bound.features), 0)
        self.assertLessEqual(math.hypot(*bound.features), 1)
        self.assertEqual(bound.with_suffix([1]).features, bound.features)
        rows = [0.125, 0.25, 0.375, -0.25, 0.125, 0.375, 0.25, 0.125, -0.25]
        mixed = [
            math.fsum(f * x for f, x in zip(bound.features, rows[j::3]))
            for j in range(3)
        ]
        for site in PLACEMENTS:
            with self.subTest(site=site):
                self.assertEqual(
                    bound.role_logits(SHARED, rows, 16, site=site),
                    plain.role_cue_logits_at(SHARED, mixed, 16, site=site),
                )

    def test_common_role_applies_in_correct_orientations(self):
        pairs = [
            (self.readout([2, 9, i, 1, j]), self.readout([5, 9, i, 1, j]), i, j)
            for i, j in ((7, 4), (4, 7))
        ]
        propose = st.propose_paired_bound_role_common_step
        self.assertIn("propose_paired_bound_role_common_step", st.__all__)
        role = [0.0] * 9
        step = propose(pairs, SHARED, role, 16, site="normalized", max_distance=1 / 16)
        self.assertEqual(step["schema"], "spiraltorch.paired_bound_role_common_step.v1")
        self.assertEqual(step["status"], "accepted")
        self.assertEqual(step["active_lanes"], 4)
        self.assertLessEqual(step["trial_distance"], 1 / 16)
        for (a, b, i, j), check in zip(pairs, step["checks"]):
            x, y = [
                p.role_logits(SHARED, step["next_role"], 16, site="normalized")
                for p in (a, b)
            ]
            self.assertEqual(check["trial_logits"], [[x[i], x[j]], [y[j], y[i]]])
            self.assertTrue(all(g > 0 for g in check["margin_gains"]))

    def test_binding_and_matrix_reject_wrong_domains(self):
        class Prompt:
            def __len__(self):
                return 5

            def __getitem__(self, _):
                raise AssertionError("prompt read before invalid binding rejected")

        for options in (
            dict(axes=[1, 1]),
            dict(axes=[3]),
            dict(axes=[True]),
            dict(bind_positions=[1, 1]),
            dict(bind_positions=[2, 5]),
            dict(max_cache_values=2),
        ):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                self.readout(Prompt(), **options)
        ids = [2, 9, 7, 1, 4]
        a = self.readout(ids)
        with self.assertRaises(ValueError):
            a.role_logits(SHARED, [0] * 3, 16, site="normalized")
        with self.assertRaises(ValueError):
            a.role_logits(SHARED, [math.nan] * 9, 16, site="normalized")
        mismatch = self.readout(ids, axes=[2, 1, 0])
        with self.assertRaises(ValueError):
            st.propose_paired_bound_role_common_step(
                [(a, mismatch, 7, 4)],
                SHARED,
                [0] * 9,
                16,
                site="normalized",
                max_distance=1 / 16,
            )

    def test_one_radius_matches_single_trial_across_placements(self):
        self.assertIn("propose_paired_bound_role_backtracked_step", st.__all__)
        pairs = [
            (self.readout([2, 9, i, 1, j]), self.readout([5, 9, i, 1, j]), i, j)
            for i, j in ((7, 4), (4, 7))
        ]
        origin = [0.0] * 9
        for site in PLACEMENTS:
            with self.subTest(site=site):
                single = st.propose_paired_bound_role_common_step(
                    pairs,
                    SHARED,
                    origin,
                    16,
                    site=site,
                    max_distance=1 / 16,
                )
                seq = st.propose_paired_bound_role_backtracked_step(
                    pairs,
                    SHARED,
                    origin,
                    16,
                    site=site,
                    max_distance=1 / 16,
                    max_trials=1,
                )
                for field in (
                    "status",
                    "next_role",
                    "active_lanes",
                    "search_steps",
                    "min_direction_cosine",
                ):
                    self.assertEqual(seq[field], single[field])
                self.assertEqual(len(seq["origin_checks"]), len(pairs))
                self.assertEqual(
                    [c["before_logits"] for c in seq["origin_checks"]],
                    [c["before_logits"] for c in single["checks"]],
                )
                self.assertEqual(
                    len(seq["trials"]), int(single["min_direction_cosine"] is not None)
                )
                if seq["trials"] and seq["trials"][0]["checks"]:
                    self.assertEqual(seq["trials"][0]["checks"], single["checks"])
                    self.assertEqual(
                        seq["trials"][0]["trial_distance"], single["trial_distance"]
                    )
                self.assertEqual(
                    seq["accepted_trial"], 0 if single["status"] == "accepted" else None
                )
        rounded = st.propose_paired_bound_role_backtracked_step(
            pairs,
            SHARED,
            origin,
            16,
            site="normalized",
            max_distance=0,
            max_trials=4,
        )
        self.assertEqual(rounded["status"], "rounded_to_origin")
        self.assertEqual(len(rounded["trials"]), 1)
        self.assertEqual(rounded["trials"][0]["checks"], [])

    def test_refinement_preserves_the_existing_ray_and_reports_a_conflict(self):
        a, b = (
            self.readout([2, 9, 7, 1, 4]),
            self.readout([5, 9, 7, 1, 4]),
        )
        role = [0.0] * 9
        kw = dict(site="normalized", max_distance=1 / 16, max_trials=4)
        pairs = [(a, b, 7, 4)]
        normal = st.propose_paired_bound_role_backtracked_step(
            pairs,
            SHARED,
            role,
            16,
            **kw,
        )
        self.assertEqual(normal["status"], "accepted")
        exact = st.propose_paired_bound_role_refined_step(
            pairs,
            SHARED,
            role,
            16,
            capture_vectors=True,
            **kw,
        )
        self.assertIn("propose_paired_bound_role_refined_step", st.__all__)
        self.assertIsNone(exact["first_search"]["refusal"])
        self.assertIsNone(exact["refinement"])
        self.assertEqual(exact["step"], normal)

        conflict = st.propose_paired_bound_role_refined_step(
            [(a, b, 7, 4), (a, b, 4, 7)],
            SHARED,
            role,
            16,
            capture_vectors=True,
            **kw,
        )
        evidence = conflict["refinement"]
        self.assertEqual(evidence["status"], "below_cosine_floor")
        self.assertLessEqual(evidence["hull_dot_upper"], evidence["cosine_floor"])
        self.assertEqual(len(evidence["normalized_gradients"]), 4)
        self.assertIsNone(evidence["ray"])
        self.assertEqual(conflict["step"]["trials"], [])
        self.assertEqual(conflict["step"]["next_role"], role)

    def test_bad_budget_is_rejected_before_reading_the_bank(self):
        class UnreadableBank:
            def __len__(self):
                raise AssertionError("invalid trial budget reached the bank")

        for cap, steps in ((1, 0), (1, 9), (1, True), (-1, 3), (math.nan, 3)):
            with self.subTest(cap=cap, steps=steps), self.assertRaises((ValueError, TypeError)):
                st.propose_paired_bound_role_backtracked_step(
                    UnreadableBank(),
                    SHARED,
                    [0] * 9,
                    16,
                    site="residual",
                    max_distance=cap,
                    max_trials=steps,
                )

    def test_controlled_fallbacks_keep_the_common_guard_and_report_work(self):
        a = self.readout([2, 9, 7, 1, 4])
        b = self.readout([5, 9, 7, 1, 4])
        origin = [0.0] * 9
        kw = dict(site="normalized", max_distance=1 / 16, max_trials=4)
        self.assertIn("propose_paired_bound_role_controlled_step", st.__all__)
        controlled = st.propose_paired_bound_role_controlled_step
        pairs = [(a, b, 7, 4)]
        normal = st.propose_paired_bound_role_backtracked_step(
            pairs, SHARED, origin, 16, **kw
        )
        self.assertEqual(normal["status"], "accepted")
        for kind, budget, detail in (
            ("none", 0, {}),
            ("extend_search", 384, {"max_extra_steps": 384}),
            ("refine_face", 1, {"max_corrections": 1, "capture_vectors": False}),
        ):
            with self.subTest(kind=kind):
                report = controlled(
                    pairs,
                    SHARED,
                    origin,
                    16,
                    **kw,
                    fallback=kind,
                    fallback_budget=budget,
                )
                self.assertEqual(
                    report["schema"], "spiraltorch.paired_bound_role_controlled_step.v1"
                )
                self.assertEqual(report["fallback"], {"kind": kind, **detail})
                self.assertEqual(report["step"], normal)
                self.assertEqual(report["extension_steps"], 0)
                self.assertIsNone(report["refinement"])
                self.assertIsNone(report["first_search"]["refusal"])
        conflict = [(a, b, 7, 4), (a, b, 4, 7)]
        extended = controlled(
            conflict,
            SHARED,
            origin,
            16,
            **kw,
            fallback="extend_search",
            fallback_budget=384,
        )
        self.assertEqual(extended["first_search"]["refusal"], "hull_near_origin")
        self.assertEqual(extended["extension_steps"], 0)
        self.assertEqual(extended["step"]["trials"], [])
        self.assertEqual(extended["step"]["next_role"], origin)
        refined = controlled(
            conflict,
            SHARED,
            origin,
            16,
            **kw,
            fallback="refine_face",
            fallback_budget=64,
            capture_vectors=True,
        )
        legacy = st.propose_paired_bound_role_refined_step(
            conflict, SHARED, origin, 16, **kw, capture_vectors=True
        )
        for key in ("first_search", "refinement", "step"):
            self.assertEqual(refined[key], legacy[key])
        self.assertEqual(refined["extension_steps"], 0)

    def test_controlled_admission_rejects_unused_and_out_of_range_options(self):
        class UnreadableBank:
            def __len__(self):
                raise AssertionError("invalid controls reached the bank")

        for kind, budget, capture in (
            ("invalid", 1, False),
            ("none", 1, False),
            ("none", 0, True),
            ("extend_search", 0, False),
            ("extend_search", 385, False),
            ("extend_search", 1, True),
            ("refine_face", False, False),
            ("refine_face", -1, False),
            ("refine_face", 65, False),
        ):
            with self.subTest(kind=kind, budget=budget, capture=capture):
                with self.assertRaises((ValueError, TypeError, OverflowError)):
                    st.propose_paired_bound_role_controlled_step(
                        UnreadableBank(),
                        SHARED,
                        [0.0] * 9,
                        16,
                        site="residual",
                        max_distance=1 / 16,
                        max_trials=4,
                        fallback=kind,
                        fallback_budget=budget,
                        capture_vectors=capture,
                    )

    def test_prepared_origin_preserves_the_guard_after_caller_data_changes(self):
        a = self.readout([2, 9, 7, 1, 4])
        b = self.readout([5, 9, 7, 1, 4])
        pairs, shared, role = [(a, b, 7, 4)], SHARED.copy(), [0.0] * 9
        site = "normalized"
        prepare = st.prepare_paired_bound_role_origin
        self.assertIn("prepare_paired_bound_role_origin", st.__all__)
        self.assertIn("NativeCausalLmBoundRoleOrigin", st.__all__)
        prepared = prepare(pairs, shared, role, 16, site=site, max_gradient_values=18)
        self.assertIsInstance(prepared, st.NativeCausalLmBoundRoleOrigin)
        self.assertEqual((prepared.pair_count, prepared.gradient_values), (1, 18))
        options = [
            dict(max_distance=d, max_trials=4, fallback=f, fallback_budget=n)
            for d, f, n in (
                (1 / 16, "none", 0),
                (1 / 32, "extend_search", 384),
                (0, "refine_face", 64),
            )
        ]
        expected = [
            st.propose_paired_bound_role_controlled_step(
                pairs, shared, role, 16, site=site, **kw
            )
            for kw in options
        ]
        self.assertEqual(expected[0]["step"]["status"], "accepted")
        self.assertEqual(expected[2]["step"]["status"], "rounded_to_origin")
        pairs.clear()
        shared[0] = role[0] = 99.0
        del a, b
        for kw, want in zip(options, expected):
            self.assertEqual(prepared.first_search, want["first_search"])
            self.assertEqual(prepared.propose(**kw), want)
        self.assertEqual(prepared.propose(**options[0]), expected[0])

    def test_prepared_origin_can_opt_in_to_pair_local_selectors(self):
        route = dict(ROUTE, position=1)
        a = self.readout([2, 2, 7, 1, 4])
        b = self.readout([5, 5, 7, 1, 4])
        c = self.readout([2, 2, 4, 1, 7], route=route)
        d = self.readout([5, 5, 4, 1, 7], route=route)
        bank = [(a, b, 7, 4), (c, d, 4, 7)]
        start = [0.] * 9
        site = "normalized"
        prepare = st.prepare_paired_bound_role_origin
        with self.assertRaisesRegex(ValueError, "same model, site, route"):
            prepare(bank, SHARED, start, 16, site=site)
        with self.assertRaisesRegex(ValueError, "same model, site, route"):
            prepare([(a, d, 7, 4)], SHARED, start, 16, site=site,
                    route_policy="pair_local")
        with self.assertRaisesRegex(ValueError, "route policy"):
            prepare(None, SHARED, start, 16, site=site, route_policy="auto")
        self.assertEqual(prepare(bank[:1], SHARED, start, 16, site=site).route_policy,
                         "bank_wide")

        origin = prepare(bank, SHARED, start, 16, site=site, max_gradient_values=36,
                         route_policy="pair_local")
        self.assertEqual(origin.route_policy, "pair_local")
        recovery = origin.prepare_recovery(fallback="none", fallback_budget=0)
        del origin
        self.assertEqual(recovery.route_policy, "pair_local")
        report = recovery.select_radius([1 / 16, 1 / 32])
        self.assertEqual(report["status"], "accepted")
        trial = report["trials"][report["selected_trial"]]
        for (first, second, i, j), check in zip(bank, trial["checks"]):
            x, y = [r.role_logits(SHARED, report["next_role"], 16, site=site)
                    for r in (first, second)]
            self.assertEqual(check["trial_logits"], [[x[i], x[j]], [y[j], y[i]]])
            self.assertTrue(all(g > 0 for g in check["margin_gains"]))

    def test_prepared_origin_rejects_budget_and_keeps_conflict_certificates(self):
        a = self.readout([2, 9, 7, 1, 4])
        b = self.readout([5, 9, 7, 1, 4])
        pairs = [(a, b, 7, 4), (a, b, 4, 7)]
        origin = [0.0] * 9
        prepare = st.prepare_paired_bound_role_origin
        for cap in (0, 35):
            with self.assertRaisesRegex(ValueError, "gradient values"):
                prepare(
                    pairs,
                    SHARED,
                    origin,
                    16,
                    site="normalized",
                    max_gradient_values=cap,
                )
        with self.assertRaises((ValueError, TypeError)):
            prepare(
                pairs, SHARED, origin, 16, site="normalized", max_gradient_values=True
            )
        handle = prepare(
            pairs, SHARED, origin, 16, site="normalized", max_gradient_values=36
        )
        self.assertEqual(handle.first_search["refusal"], "hull_near_origin")
        refused = handle.propose(
            max_distance=1 / 16,
            max_trials=2,
            fallback="extend_search",
            fallback_budget=384,
        )
        self.assertEqual(refused["extension_steps"], 0)
        self.assertEqual(refused["step"]["trials"], [])
        refined = handle.propose(
            max_distance=1 / 16,
            max_trials=2,
            fallback="refine_face",
            fallback_budget=64,
            capture_vectors=True,
        )
        self.assertEqual(refined["refinement"]["status"], "below_cosine_floor")
        self.assertEqual(len(refined["refinement"]["normalized_gradients"]), 4)
        self.assertEqual(refined["step"]["next_role"], origin)
        self.assertEqual(handle.first_search, refused["first_search"])

    def test_prepared_recovery_preserves_policy_and_outlives_origin(self):
        a = self.readout([2, 9, 7, 1, 4])
        b = self.readout([5, 9, 7, 1, 4])
        origin = st.prepare_paired_bound_role_origin(
            [(a, b, 7, 4)], SHARED, [0.0] * 9, 16, site="normalized"
        )
        policy = dict(fallback="extend_search", fallback_budget=384)
        recovery = origin.prepare_recovery(**policy)
        self.assertIn("NativeCausalLmBoundRoleRecovery", st.__all__)
        self.assertIsInstance(recovery, st.NativeCausalLmBoundRoleRecovery)
        sizes = [dict(max_distance=d, max_trials=4) for d in (1 / 16, 1 / 32, 0)]
        expected = [origin.propose(**policy, **s) for s in sizes]
        self.assertEqual(expected[0]["step"]["status"], "accepted")
        self.assertEqual(expected[2]["step"]["status"], "rounded_to_origin")
        del origin, a, b
        for s, want in zip(sizes, expected):
            self.assertEqual(recovery.propose(**s), want)
        self.assertEqual(recovery.propose(**sizes[0]), expected[0])
        for cap, slots in ((-1, 1), (1, 0), (1, True)):
            with self.assertRaises((ValueError, TypeError)):
                recovery.propose(max_distance=cap, max_trials=slots)

    def test_prepared_recovery_keeps_a_refusal_and_copies_the_witness(self):
        a = self.readout([2, 9, 7, 1, 4])
        b = self.readout([5, 9, 7, 1, 4])
        origin = st.prepare_paired_bound_role_origin(
            [(a, b, 7, 4), (a, b, 4, 7)], SHARED, [0.0] * 9, 16, site="normalized"
        )
        policy = dict(fallback="refine_face", fallback_budget=64, capture_vectors=True)
        with self.assertRaises((ValueError, TypeError)):
            origin.prepare_recovery(fallback="extend_search", fallback_budget=True)
        recovery = origin.prepare_recovery(**policy)
        ref = origin.propose(max_distance=1 / 16, max_trials=4, **policy)
        actual = recovery.propose(max_distance=1 / 16, max_trials=4)
        self.assertEqual(actual, ref)
        self.assertEqual(actual["refinement"]["status"], "below_cosine_floor")
        self.assertEqual(actual["step"]["trials"], [])
        actual["refinement"]["normalized_gradients"][0][0] = 999.0
        self.assertEqual(recovery.propose(max_distance=1 / 16, max_trials=4), ref)
        half = recovery.propose(max_distance=1 / 32, max_trials=1)
        self.assertEqual(half["step"]["trials"], [])
        self.assertEqual(half["step"]["next_role"], [0.0] * 9)
        selection = recovery.select_radius([1 / 16, 1 / 64])
        self.assertEqual(selection["status"], "hull_near_origin")
        self.assertEqual(selection["trials"], [])
        self.assertIsNone(selection["selected_trial"])
        self.assertIsNone(selection["objective"])
        self.assertEqual(selection["next_role"], [0.0] * 9)

    def test_native_radius_selection_matches_individually_guarded_proposals(self):
        a = self.readout([2, 9, 7, 1, 4])
        b = self.readout([5, 9, 7, 1, 4])
        pairs = [(a, b, 7, 4)]
        role = [0.0] * 9
        origin = st.prepare_paired_bound_role_origin(
            pairs, SHARED, role, 16, site="normalized"
        )
        resolved = origin.prepare_recovery(fallback="none", fallback_budget=0)
        radii = (1 / 16, 3 / 64, 1 / 32, 0.0)
        measured = [
            resolved.propose(max_distance=r, max_trials=1)["step"] for r in radii
        ]
        selected = resolved.select_radius(radii)
        self.assertEqual(
            selected["schema"], "spiraltorch.bound_role_radius_selection.v1"
        )
        self.assertEqual(selected["requested_radii"], list(radii))
        self.assertEqual(selected["first_search"], origin.first_search)
        self.assertEqual(selected["trials"], [r["trials"][0] for r in measured])
        self.assertEqual(selected["status"], "accepted")

        def rank(index):
            t = measured[index]["trials"][0]
            gains = [x for c in t["checks"] for x in c["margin_gains"]]
            return min(gains), math.fsum(gains), -t["trial_distance"]

        admitted = [i for i, row in enumerate(measured) if row["status"] == "accepted"]
        best = max(admitted, key=rank)
        self.assertEqual(selected["selected_trial"], best)
        self.assertEqual(selected["next_role"], measured[best]["next_role"])
        self.assertEqual(selected["objective"]["minimum_margin_gain"], rank(best)[0])
        self.assertEqual(selected["objective"]["total_margin_gain"], rank(best)[1])
        for invalid in ([], [1.0] * 9, [0.1, 0.2], [0.1, 0.1], [True], [math.inf]):
            with self.subTest(invalid=invalid), self.assertRaises((ValueError, TypeError)):
                resolved.select_radius(invalid)


if __name__ == "__main__":
    unittest.main()

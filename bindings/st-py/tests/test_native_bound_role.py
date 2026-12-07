"""Native preparation, matrix inference and guarded learning share one binding."""

import json
import math
from pathlib import Path
import runpy
import tempfile
import unittest

import spiraltorch as st


ROOT = Path(__file__).resolve().parents[3]
SITE = "transformer.h.1.mlp"
ROUTE = dict(position=0, positive_id=2, negative_id=5)
SHARED = [0.25, -0.375, 0.125]
PLACEMENTS = ("history", "residual", "normalized")


class BoundRoleTest(unittest.TestCase):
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
            self.assertEqual(decoded.role_logits(readout),
                             readout.role_logits(SHARED, role, 16, site="normalized"))
        wrong = self.readout(prefix + [9, 2], route=dict(route, position=5))
        with self.assertRaisesRegex(ValueError, "binding or route mismatch"):
            decoded.role_logits(wrong)
        with self.assertRaisesRegex(ValueError, "ID mismatch"):
            cls.from_json(encoded, expected_id="sha256:" + "0" * 64)
        bad = json.loads(encoded)
        bad["role_bits"][0] = 0x7F800000
        with self.assertRaisesRegex(ValueError, "invalid bound role artifact values"):
            cls.from_json(json.dumps(bad), expected_id=identity)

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

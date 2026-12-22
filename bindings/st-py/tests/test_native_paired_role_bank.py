"""The Python entry point uses the Rust guard on actual frozen readout logits."""

import json
import math
from pathlib import Path
import runpy
import struct
import unittest

import spiraltorch
from spiraltorch import propose_paired_role_bank_step, propose_paired_role_common_step


ROOT = Path(__file__).resolve().parents[3]
CASE = json.loads(
    (ROOT / "bindings/st-wasm/tests/native_paired_role_step_case.json").read_bytes()
)


class PairedRoleBankTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        api = runpy.run_path(str(ROOT / "examples/learn_keyed_next_token_cue.py"))
        readout = CASE["readout"]
        cls.model = api["public_model"]().with_forward_readout_storage(
            readout["storage"]
        )
        a, b = [
            cls.model.prepare_token_routed_readout(
                CASE["site"],
                ids,
                max_cache_values=readout["max_cache_values"],
                **CASE["selector"],
            )
            for ids in CASE["prompts"]
        ]
        cls.primary = (a, b, *CASE["tokens"])
        guard = ROOT / "bindings/st-wasm/tests/native_paired_role_guard_case.json"
        cls.role = json.loads(guard.read_bytes())["origin_role"]

    def propose(self, pairs, primary=0, **options):
        return propose_paired_role_bank_step(
            pairs,
            primary,
            CASE["shared"],
            self.role,
            CASE["gain"],
            **{"site": "normalized", "max_distance": CASE["max_distance"], **options},
        )

    def test_one_pair_matches_the_existing_operator(self):
        self.assertIn("propose_paired_role_bank_step", spiraltorch.__all__)
        a, b, i, j = self.primary
        for site in ("history", "residual", "normalized"):
            for direction in ("common", "weakest", "raw_maximin"):
                with self.subTest(site=site, direction=direction):
                    local = a.propose_paired_role_step(
                        b,
                        CASE["shared"],
                        self.role,
                        i,
                        j,
                        CASE["gain"],
                        site=site,
                        max_distance=CASE["max_distance"],
                        direction=direction,
                    )
                    bank = self.propose([self.primary], site=site, direction=direction)
                    self.assertEqual(
                        bank["schema"], "spiraltorch.paired_role_bank_step.v1"
                    )
                    self.assertEqual(bank["primary_status"], local["status"])
                    self.assertEqual(
                        bank["status"],
                        "accepted"
                        if local["status"] == "accepted"
                        else "primary_refused",
                    )
                    for key in (
                        "site",
                        "direction",
                        "max_distance",
                        "trial_distance",
                        "next_role",
                    ):
                        self.assertEqual(bank[key], local[key])
                    for key in (
                        "tokens",
                        "before_logits",
                        "trial_logits",
                        "margin_gains",
                    ):
                        self.assertEqual(bank["checks"][0][key], local[key])

    def test_veto_preserves_origin_and_checks_all_pairs(self):
        a, b, i, j = self.primary
        conflict = (a, b, j, i)
        accepted = self.propose([self.primary, self.primary], 1)
        self.assertEqual(accepted["status"], "accepted")
        refused = self.propose([conflict, self.primary, self.primary], 1)
        self.assertEqual(refused["status"], "bank_would_regress")
        self.assertEqual(refused["primary_status"], "accepted")
        self.assertEqual(refused["pair_count"], 3)
        self.assertEqual(refused["primary_index"], 1)
        self.assertEqual(refused["trial_distance"], accepted["trial_distance"])
        self.assertEqual(
            struct.pack("<3f", *refused["next_role"]), struct.pack("<3f", *self.role)
        )
        self.assertEqual(
            [check["pair_index"] for check in refused["checks"]], [0, 1, 2]
        )
        x, y = [
            r.role_cue_logits_at(
                CASE["shared"], accepted["next_role"], CASE["gain"], site="normalized"
            )
            for r in (a, b)
        ]
        self.assertEqual(
            refused["checks"][0]["trial_logits"], [[x[j], x[i]], [y[i], y[j]]]
        )
        for check in refused["checks"]:
            gains = [
                math.fsum((c, -d, -p, q))
                for (p, q), (c, d) in zip(check["before_logits"], check["trial_logits"])
            ]
            self.assertEqual(gains, check["margin_gains"])
        self.assertTrue(all(v < 0 for v in refused["checks"][0]["margin_gains"]))

    def test_early_admission(self):
        class Oversize:
            def __len__(self):
                return 65

            def __getitem__(self, _index):
                raise AssertionError("oversized bank was indexed")

        for pairs, primary in ((Oversize(), 0), ([], 0), ([self.primary], 1)):
            with self.assertRaises(ValueError):
                self.propose(pairs, primary)
        a, b, i, j = self.primary
        for pairs, primary in (
            ([(a, b, True, j)], 0),
            ([(a, b, i)], 0),
            ([self.primary], True),
        ):
            with self.assertRaises((ValueError, TypeError)):
                self.propose(pairs, primary)
        with self.assertRaises((ValueError, TypeError)):
            self.propose([self.primary], max_distance=True)
        with self.assertRaises(ValueError):
            self.propose([(a, a, i, j), (a, b, j, j)], max_distance=0.0)
        for bank in (Oversize(), [], [(a, b, i, i)]):
            with self.assertRaises(ValueError):
                propose_paired_role_common_step(
                    bank,
                    CASE["shared"],
                    self.role,
                    CASE["gain"],
                    site="normalized",
                    max_distance=CASE["max_distance"],
                )

    def test_common_bank_iterates_with_the_actual_stored_logits(self):
        self.assertIn("propose_paired_role_common_step", spiraltorch.__all__)
        a, b, i, j = self.primary
        cap, shared, gain = (CASE[k] for k in ("max_distance", "shared", "gain"))
        bank = [self.primary] * 64
        origin = self.role[:]
        identity = self.model.geometry_artifact_id

        def observed(role):
            x, y = [
                p.role_cue_logits_at(shared, role, gain, site="normalized")
                for p in (a, b)
            ]
            return [[x[i], x[j]], [y[j], y[i]]]

        for _ in range(2):
            step = propose_paired_role_common_step(
                bank,
                shared,
                origin,
                gain,
                site="normalized",
                max_distance=cap,
            )
            self.assertEqual(step["schema"], "spiraltorch.paired_role_common_step.v1")
            self.assertEqual(step["status"], "accepted")
            self.assertEqual(step["active_lanes"], 128)
            self.assertGreater(step["min_direction_cosine"], 0.99)
            self.assertGreater(step["trial_distance"], 0)
            self.assertLessEqual(step["trial_distance"], cap)
            before, after = observed(origin), observed(step["next_role"])
            gains = [math.fsum((c, -d, -p, q)) for (p, q), (c, d) in zip(before, after)]
            self.assertGreater(max(gains), 0)
            self.assertGreaterEqual(min(gains), 0)
            self.assertEqual(len(step["checks"]), 64)
            for k, check in enumerate(step["checks"]):
                self.assertEqual(check["pair_index"], k)
                self.assertEqual(check["before_logits"], before)
                self.assertEqual(check["trial_logits"], after)
                self.assertEqual(check["margin_gains"], gains)
            origin = step["next_role"]
        self.assertEqual(self.model.geometry_artifact_id, identity)

    def test_common_bank_returns_the_origin_without_an_unscored_update(self):
        a, b, i, j = self.primary
        opposites = [self.primary, (a, b, j, i)]
        for bank, cap, expected in (
            (opposites, CASE["max_distance"], "hull_near_origin"),
            ([self.primary], 0, "rounded_to_origin"),
        ):
            step = propose_paired_role_common_step(
                bank,
                CASE["shared"],
                self.role,
                CASE["gain"],
                site="normalized",
                max_distance=cap,
            )
            self.assertEqual(step["status"], expected)
            self.assertEqual(step["trial_distance"], 0)
            self.assertEqual(
                struct.pack("<3f", *step["next_role"]), struct.pack("<3f", *self.role)
            )
            self.assertTrue(all(c["trial_logits"] is None for c in step["checks"]))


if __name__ == "__main__":
    unittest.main()

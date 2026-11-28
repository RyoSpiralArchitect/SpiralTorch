"""The head bound uses only recorded training origins and the actual tied rows."""

from fractions import Fraction as F
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
api = runpy.run_path(str(ROOT.parents[2] / "examples/probe_role_sites.py"))


class TestHeadBound(unittest.TestCase):
    def test_norm_tie_belongs_only_to_the_even_binary64(self):
        matches = api["is_rounded_radius"]
        value = F(1) + F(1, 2**53)
        self.assertTrue(matches([value], 1.0))
        self.assertFalse(matches([value], float.fromhex("0x1.0000000000001p+0")))
        self.assertTrue(matches([0.0, 0.0], 0.0))
        self.assertFalse(matches([2.0**-149], 0.0))

    def test_disk_guard_rejects_before_loading_native_runtime(self):
        with patch.object(
            api["shutil"],
            "disk_usage",
            return_value=SimpleNamespace(free=(4 << 30) - 1),
        ):
            with self.assertRaisesRegex(OSError, "below 4 GiB"):
                api["native"]({}, [], ROOT, self.fail)

    def test_boundary_is_strict_and_preserves_sub_ulp_displacements(self):
        ruled = api["no_strict_crossing"]
        self.assertTrue(ruled(1, [F(1)], F(1)))
        self.assertFalse(ruled(1, [F(1), F(1, 2**80)], F(1)))
        self.assertTrue(ruled(0, [F(100)], F(1)))

    def test_original_bytes_reproduce_receipt_without_model(self):
        plan, fixture, folds = api["sources"]()
        self.assertEqual(
            api["offline"](plan, fixture, folds),
            json.loads((ROOT / "role-site-head-bound.json").read_bytes()),
        )

    def test_swapped_direction_and_wrong_radius_refused(self):
        _, _, folds = api["sources"]()
        src, fold = folds[0]
        invalid = dict(fold, radius=fold["radius"] / 2)
        with self.assertRaisesRegex(ValueError, "radius mismatch"):
            list(api["rows"](src, invalid))
        fold["trials"][0]["proposal"]["tokens"].reverse()
        with self.assertRaisesRegex(ValueError, "wrong ordered token pair"):
            list(api["rows"](src, fold))


if __name__ == "__main__":
    unittest.main()

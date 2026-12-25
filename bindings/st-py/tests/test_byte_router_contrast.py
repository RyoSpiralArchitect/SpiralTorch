"""Offline arithmetic and checks only; no native import, device or model."""
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

PATH = Path(__file__).resolve().parents[1] / "examples" / "byte_router_contrast.py"
SPEC = importlib.util.spec_from_file_location("byte_router_contrast", PATH)
example = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(example)


def mean_ce(task, local):
    """Perturb the second query's four logits in each row independently."""
    u = 0.95 * 0.505 / math.hypot(1., 0.505)
    # Use acosh distance rather than the reference's atanh form.
    poincare = 0.5 * math.acosh(1 + 2 * u**2 / (1 - u**2))**2
    chord = 3 * 4 * u**2
    total = 2 * math.log(256)
    for i, row in enumerate(example.WINDOWS[task]):
        heads = []
        for offset in (4 * i, 4 * i + 2):
            p, q = map(math.exp, local[offset:offset + 2])
            key = math.exp(-math.log(2) * (p * poincare + q * chord) / (p + q))
            heads.append(key / (1 + key))
        logits = [0.] * 256
        logits[65] = 4 * (heads[0] - heads[1])
        logits[66] = -logits[65]
        total += math.log(math.fsum(map(math.exp, logits))) - logits[row[-1]]
    return total / 4


class RouterContrast(unittest.TestCase):
    def test_missing_native_entry_points_fail_before_plan_construction(self):
        st = SimpleNamespace(nn=SimpleNamespace())
        with self.assertRaisesRegex(RuntimeError, "router_only_rates"):
            example.require_router_api(st)
        st.nn.ResidentByteDecoder = SimpleNamespace(router_only_rates=lambda: None)
        with self.assertRaisesRegex(RuntimeError, "geometry_router_logits_gradient_tensor"):
            example.require_router_api(st)

    def test_gradients_and_matched_logit_steps(self):
        self.assertEqual(example.WINDOWS["aligned"], (b"c+A", b"c-A"))
        self.assertEqual(example.WINDOWS["opposed"], (b"c+A", b"c-B"))
        for task in example.WINDOWS:
            h = 1e-5
            local = []
            for i in range(8):
                plus, minus = [0.] * 8, [0.] * 8
                plus[i], minus[i] = h, -h
                local.append((mean_ce(task, plus) - mean_ce(task, minus)) / (2 * h))
            shared = [a + b for a, b in zip(local[:4], local[4:])]
            weights = [example.U * (a - b) for a, b in zip(local[:4], local[4:])]
            for arm, rate in example.RATES.items():
                ref = example.reference(task, arm)
                example.check_values("local", ref["local"], local, 1e-9)
                example.check_values("shared", ref["shared"], shared, 1e-9)
                example.check_values("weight", ref["weight"], weights + [0.] * 4, 1e-9)
                if arm == "shared":
                    update = [-rate * d for d in shared] * 2
                else:
                    update = [-rate * x * d for x in (example.U, -example.U) for d in weights]
                probabilities = [math.exp(a) / (math.exp(a) + math.exp(b))
                                 for a, b in zip(update[::2], update[1::2])]
                example.check_values("poincare", ref["poincare"], probabilities, 1e-9)
                self.assertAlmostEqual(mean_ce(task, update), ref["after_ce"], delta=1e-9)
                if (task == "aligned") == (arm == "shared"):
                    self.assertLess(ref["after_ce"], ref["before_ce"] - 0.03)
                    self.assertTrue(all(m > 0.12 for m in ref["margins"]))
                else:
                    self.assertEqual(ref["before_ce"], ref["after_ce"])
                    self.assertEqual(ref["margins"], [0., 0.])
        self.assertAlmostEqual(example.RATES["shared"], example.RATES["contextual"] * example.U**2)

    def test_bad_observations_cannot_pass(self):
        self.assertEqual(example.second_query(range(16)), [2, 3, 6, 7, 10, 11, 14, 15])
        with self.assertRaises(ValueError):
            example.second_query(range(15))
        expected = example.reference("opposed", "contextual")["local"]
        swapped = expected[4:] + expected[:4]
        for wrong in (swapped, expected[:-1], [math.nan] + expected[1:], [0.] * 8):
            with self.assertRaises(ValueError):
                example.check_values("local", wrong, expected)
        before = [[-0.], [0., 0.]]
        example.check_step(before, [[-0.], [-0.5, 0.5]], 1, [1., -1.], 0.5)
        for after in ([[0.], [-0.5, 0.5]], before, before[:1]):
            with self.assertRaises(ValueError):
                example.check_step(before, after, 1, [1., -1.], 0.5)


if __name__ == "__main__":
    unittest.main()

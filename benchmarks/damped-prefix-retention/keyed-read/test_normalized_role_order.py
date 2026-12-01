from collections import Counter
from itertools import permutations, product
import json
from pathlib import Path
import runpy
import unittest

api = runpy.run_path(str(Path(__file__).with_name("audit_normalized_role_order.py")))


class TestNormalizedOrder(unittest.TestCase):
    def test_all_three_token_graphs_against_exhaustive_orders(self):
        pairs = list(permutations(range(3), 2))
        for counts in product(range(3), repeat=len(pairs)):
            edges = {pair: n for pair, n in zip(pairs, counts) if n}
            brute = max(sum(n for (a, b), n in edges.items() if p.index(a) < p.index(b))
                        for p in permutations(range(3)))
            self.assertEqual(api["max_ordered"](edges), brute)

    def test_sign_swap_direct_conflict_and_unknown_lanes(self):
        samples = [(2, [7, 4], "a"), (2, [7, 4], "b"), (5, [7, 4], "c"), (9, [7, 4], "d")]
        r = api["fold_bound"](samples, (2, 5))
        self.assertEqual(r["required_orders"], [[4, 7, 1], [7, 4, 2]])
        self.assertEqual((r["weak_lanes"], r["relaxed_max_possible"], r["minimum_misses"]), (4, 3, 1))
        self.assertEqual(r["unclassified_granted_success"], 1)
        self.assertEqual([e["frame_sha256"] for e in r["opposite_order_witness"]], ["c", "a"])

    def test_cycle_even_without_opposing_pairs(self):
        r = api["fold_bound"]([(0, [1, 2], "a"), (0, [2, 3], "b"), (0, [3, 1], "c")], (0, 4))
        self.assertEqual((r["direct_conflicts_minimum_misses"], r["minimum_misses"]), (0, 1))
        self.assertIsNone(r["opposite_order_witness"])

    def test_independent_marker_orders_never_mix_incompatible_groups(self):
        samples = [(8, [1, 2], "a"), (9, [2, 1], "b"), (9, [1, 2], "c"), (9, [2, 1], "d")]
        r = api["marker_bound"](samples)
        self.assertEqual([(g["marker_id"], g["relaxed_max_possible"]) for g in r["groups"]],
                         [(8, 1), (9, 2)])
        self.assertEqual((r["weak_lanes"], r["minimum_misses"]), (4, 1))
        self.assertEqual(api["marker_bound"](samples[:2])["relaxed_max_possible"], 2)

    def test_original_anchor_bound_replays_unchanged(self):
        path = Path(__file__).with_name("normalized-role-order-bound.json")
        self.assertEqual(api["audit"](), json.loads(path.read_bytes()))

    def test_saved_marker_bound_replays(self):
        path = Path(__file__).with_name("normalized-role-marker-order-bound.json")
        self.assertEqual(api["audit"](per_marker=True), json.loads(path.read_bytes()))

    def test_pair_correction_requires_an_open_interval_even_below_one_ulp(self):
        sign = api["interval_sign"]
        tiny = 2.**-80
        self.assertEqual(sign([(1., 0.), (tiny, 1.)]), 1)
        self.assertEqual(sign([(1., 0.), (0., 1.)]), 0)
        self.assertEqual(sign([(1., tiny), (0., 1.)]), -1)
        with self.assertRaises(ValueError):
            sign([(1., 0.)])

    def test_paired_control_replays_from_the_two_stored_margins(self):
        path = Path(__file__).with_name("paired-constant-logit-control.json")
        self.assertEqual(api["paired_control"](), json.loads(path.read_bytes()))

    def test_rejects_non_strict_or_unbounded_problem_size(self):
        for edges in [Counter({(1, 1): 1}), Counter({(3, 4): -1}),
                      Counter({(k, k+1): 1 for k in range(11)})]:
            with self.assertRaises(ValueError):
                api["max_ordered"](edges)


if __name__ == "__main__":
    unittest.main()

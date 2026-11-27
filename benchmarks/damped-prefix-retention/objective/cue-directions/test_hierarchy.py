from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hierarchy as h


class HierarchyTests(unittest.TestCase):
    def test_swap_cancels_surviving_query_signal(self):
        vs = {(0,s,l): h.unit([1-2*l, 1-2*s]) for s in (0,1) for l in (0,1)}
        report, end = h.levels(vs,1)
        self.assertAlmostEqual(report["after_query"]["mean_length"], 2**-.5)
        self.assertEqual(report["after_query"]["bias_mean_length"], 0)
        self.assertEqual(end, (0.,0.))
        self.assertEqual(report["assignment_cosines"], [-1.])

    def test_persistent_direction_is_not_erased(self):
        vs = {(b,s,l): (0.,1.) for b in (0,1) for s in (0,1) for l in (0,1)}
        report, end = h.levels(vs,1)
        self.assertEqual(end,(0.,1.))
        self.assertEqual(report["after_blocks"]["gate_mean_length"],1.)
        del vs[0,0,0]
        with self.assertRaises(ValueError):
            h.levels(vs,1)

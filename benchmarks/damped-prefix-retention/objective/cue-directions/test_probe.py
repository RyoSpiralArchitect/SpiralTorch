import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe


class ProbeTests(unittest.TestCase):
    def test_pair_schedule_is_counterbalanced_and_training_only(self):
        p = probe.plan()
        calls = {key: (r, g, mix) for key,r,g,mix in probe.calls(p)}
        self.assertEqual(len(calls), 72)
        self.assertEqual(set(p["anchors"]).difference(calls), set())
        for kind, a, b in p["comparisons"]:
            (x, g1, m1), (y, g2, m2) = calls[a], calls[b]
            self.assertEqual((x["split"], y["split"]), ("train","train"))
            self.assertEqual(x["block"], y["block"])
            self.assertEqual(x["choices"], y["choices"])
            self.assertEqual((m1, m2), (0.,0.) if kind == "full_control" else (1.,1.))
            self.assertEqual(g1 == g2, kind == "constant_target")
            self.assertEqual(x["ids"] == y["ids"], kind == "same_prompt")
            self.assertEqual(x["swap"] != y["swap"], kind == "opposing_facts")
            self.assertEqual(x["lane"] != y["lane"], kind not in ("opposing_facts","same_prompt"))

    def test_raw_readback_ignores_frozen_value_and_refuses_wrong_block(self):
        def block(u, v, c, residual, n):
            return dict(unit_l2=[u,v], mean_unit_l2=residual, cosine=c, elements=n,
                        retained_fraction=(2*residual/(u+v) if u+v else None))
        w = math.sqrt(0.5)
        t = dict(total=block(1.,1.,0.,w,1536), parameters={probe.pilot.SITE:{
            "bias":block(1.,0.,None,.5,768), "gate":block(0.,1.,None,.5,768)}})
        a = [0.]*1537
        b = a.copy()
        a[0], b[768], a[-1], b[-1] = 4., -1., 1e20, 1e20
        probe.raw_check_pair(t,a,b)
        t["parameters"][probe.pilot.SITE]["gate"]["mean_unit_l2"] = 1.
        with self.assertRaises(ValueError):
            probe.raw_check_pair(t,a,b)

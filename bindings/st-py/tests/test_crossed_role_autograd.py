"""Native CPU only; no torch/NumPy reference or fallback."""
import unittest
import spiraltorch as st


@unittest.skipUnless(hasattr(st,"AutogradTensor") and getattr(st,"_rs",None) is not None,"requires the native extension")
class CrossedRoleTest(unittest.TestCase):
    def test_winner_interaction_and_gradient(self):
        t=st.Tensor(4,3,[1,0,4,-1,0,4,-1,0,4,1,0,4])
        x=st.AutogradTensor.variable(t)
        r=t.crossed_role_contrast(0,1)
        self.assertEqual(r,x.crossed_role_contrast(0,1))
        self.assertEqual([r[k] for k in ("bias","layout","cue","binding")],[0.,0.,0.,1.])
        self.assertEqual(r["pair_winners"],[0,1,1,0]);self.assertEqual(r["greedy_ids"],[2]*4)
        loss=x.crossed_role_loss(0,1);loss.backward(st.Tensor(1,1,[-2.]))
        g=x.grad().tolist();self.assertGreater(g[0][0],0.);self.assertLess(g[1][0],0.)
        self.assertTrue(all(a==-b and c==0. for a,b,c in g))

    def test_rejected_inputs_do_not_mutate_graph(self):
        x=st.AutogradTensor.variable(st.Tensor(4,2,[0]*8))
        for pair in ((0,0),(2,0),(0,True),(0,-1),(0,0.5)):
            for fn in (x.crossed_role_loss,x.crossed_role_contrast):
                with self.assertRaises((TypeError,ValueError,OverflowError)):fn(*pair)
        self.assertIsNone(x.grad())
        short=st.AutogradTensor.variable(st.Tensor(2,2,[0]*4))
        with self.assertRaises(ValueError):short.crossed_role_loss(0,1)


if __name__=="__main__":unittest.main()

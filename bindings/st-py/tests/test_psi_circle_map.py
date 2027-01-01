"""Direct measurements, independent of the online estimator and scheduling."""

import math
import sys
import unittest

import spiraltorch as st


@unittest.skipIf(st.build_info()["features"].get("nn") is False, "requires the native nn feature")
class CircleMapTests(unittest.TestCase):
    def test_grid_size_is_checked_before_either_axis_is_allocated(self):
        for kwargs in ({"wd_bins": sys.maxsize // 4, "lam_bins": 0},
                       {"wd_bins": 0, "lam_bins": sys.maxsize // 4},
                       {"wd_bins": 1 << 30, "lam_bins": 1 << 30}):
            with self.assertRaisesRegex(ValueError, "circle map dimensions"):
                st.psi.CircleLockMapConfig(**kwargs)
        self.assertEqual(st.psi.CircleLockMapConfig(wd_bins=0).wd_bins, 0)

    def test_subnormal_carrier_is_amplified_before_rounding_the_angle(self):
        grid = st.psi.CircleLockMapConfig(burn_in=2, samples=1, qmax=32)
        for n in range(1022, 1075):
            k = 2.0 ** ((n - 2) // 2)
            denominator = 4 if n % 2 == 0 else 8
            for sign in (-1, 1):
                cell = grid.measure(math.ldexp(sign, -n), k)
                p = sign % denominator
                self.assertEqual(cell["mean_turns"], sign / denominator)
                self.assertEqual((cell["ratio_p"], cell["ratio_q"]), (p, denominator))

    def test_return_towards_an_integer_preserves_direction(self):
        grid = st.psi.CircleLockMapConfig(burn_in=1, samples=2, qmax=8)
        d = 2.0**-23
        k = 2.0 - 2.0**-31
        forward = grid.measure(d, k)
        reverse = grid.measure(-d, k)
        self.assertGreater(reverse["mean_turns"], 0.)
        self.assertEqual(reverse["mean_turns"], -forward["mean_turns"])
        for drift in (-d, 1. - d):
            cell = grid.measure(drift, k)
            self.assertEqual((cell["ratio_p"], cell["ratio_q"]), (0, 1))

    def test_reverse_step_retains_the_wrap_residual(self):
        grid = st.psi.CircleLockMapConfig(burn_in=1, samples=1, qmax=8)
        d = 2**-25 - 2**-54
        for k in (1., 1 - 3 * 2**-30):
            forward = grid.measure(d, k)
            reverse = grid.measure(-d, k)
            self.assertLess(reverse["mean_turns"], 0.)
            self.assertEqual(reverse["mean_turns"], -forward["mean_turns"])
            if k < 1:
                self.assertEqual(reverse["rotation"], 1 - 2**-53)
                self.assertEqual((reverse["ratio_p"], reverse["ratio_q"]), (1, 1))

    def test_signed_step_outside_the_old_reduction_cut(self):
        grid = st.psi.CircleLockMapConfig(burn_in=1, samples=1, qmax=8)
        d = 2**-26 + 2**-53
        k = 1 - 2**-28
        for omega in (-d, 1 - d):
            cell = grid.measure(omega, k)
            self.assertEqual((cell["ratio_p"], cell["ratio_q"]), (1, 1))
            self.assertEqual(cell["rotation"], 1 - 2**-53)

    def test_integer_crossing_retains_the_sign_after_translation(self):
        grid = st.psi.CircleLockMapConfig(burn_in=1, samples=2, qmax=8)
        k = math.tau * (0.5 + 2**-53)
        for omega, expected in ((-0.25, 1), (0.75, 1), (0.25, 0)):
            cell = grid.measure(omega, k)
            self.assertEqual((cell["ratio_p"], cell["ratio_q"]), (expected, 1))

    def test_quarter_neighbour_is_not_a_perfect_lock(self):
        grid = st.psi.CircleLockMapConfig(burn_in=2, samples=1, qmax=8)
        offset = 0.25 - 2**-55
        forward = grid.measure(offset, math.tau * 2**47)
        reverse = grid.measure(-offset, math.tau * 2**47)
        self.assertEqual(reverse["mean_turns"], -forward["mean_turns"])
        self.assertEqual((reverse["ratio_p"], reverse["ratio_q"]), (4, 5))
        self.assertGreater(reverse["error"], 0)


    def test_roundoff_around_a_fixed_point_is_not_a_half_turn(self):
        grid = st.psi.CircleLockMapConfig(burn_in=200, samples=300, qmax=8)
        cell = grid.measure(omega=0.72 / 0.70 - 1.0, kappa=1.1180715553605467)
        self.assertAlmostEqual(cell["mean_turns"], 0.0, places=14)
        self.assertEqual((cell["ratio_p"], cell["ratio_q"]), (0, 1))
        self.assertGreater(cell["strength"], 1e5)
        half = grid.measure(0.5, 0.0)
        self.assertEqual((half["ratio_p"], half["ratio_q"]), (1, 2))
        self.assertEqual(half["error"], 0.0)
        self.assertEqual(half["strength"], 1e6)

    def test_signed_lift_and_periodic_observation_are_distinct(self):
        grid = st.psi.CircleLockMapConfig(burn_in=3, samples=5)
        for rate in [-1.25, -0.25, 0.75, 1.75]:
            cell = grid.measure(rate, 0.0)
            self.assertEqual(cell["mean_turns"], rate)
            self.assertEqual(cell["rotation"], 0.75)
            self.assertEqual((cell["ratio_p"], cell["ratio_q"]), (3, 4))
        self.assertEqual(grid.measure(-1e-20, 0.0)["rotation"], 0.0)
        first = st.psi.CircleLockMapConfig(burn_in=0, samples=1)
        self.assertEqual(first.measure(-1e-20, 1.0)["mean_turns"], -1e-20)

    def test_integer_winding_cannot_erase_the_correct_side_of_a_lock(self):
        eps = 2**-53
        grid = st.psi.CircleLockMapConfig(burn_in=1, samples=1, qmax=8)
        for sign in (-1, 1):
            cell = grid.measure(sign * 0.75, -math.tau * (0.75 + eps))
            self.assertEqual(cell["mean_turns"], -sign * eps)
            self.assertEqual(cell["rotation"], (-sign * eps) % 1)
            self.assertEqual(cell["ratio_p"], int(sign > 0))
        pair = st.psi.CircleLockMapConfig(burn_in=0, samples=2, qmax=2)
        for turns in (0, -(2**51)):
            cell = pair.measure(turns + 0.25, -math.tau * eps)
            self.assertEqual(cell["rotation"], 0.25 + eps / 2)
            self.assertEqual((cell["ratio_p"], cell["ratio_q"]), (1, 2))

    def test_integer_seam_does_not_erase_the_next_coupling(self):
        eps = 2**-53
        k = math.tau * (0.5 + eps)
        grid = st.psi.CircleLockMapConfig(burn_in=1, samples=2, qmax=8)
        for omega in (-0.25, 0.75):
            cell = grid.measure(omega, k)
            self.assertEqual((cell["ratio_p"], cell["ratio_q"]), (1, 1))
            self.assertEqual(cell["rotation"], 1 - eps)
        for omega in (0.25, -0.75):
            cell = grid.measure(omega, k)
            self.assertEqual((cell["ratio_p"], cell["ratio_q"]), (0, 1))
            self.assertGreater(cell["rotation"], 0)

    def test_integer_translations_keep_a_retreat_smaller_than_one_ulp(self):
        grid = st.psi.CircleLockMapConfig(burn_in=1, samples=1, qmax=8)
        kappa = math.tau * (0.25 + 2**-53)
        for turns in (0, -1, 1, -(2**50)):
            cell = grid.measure(turns + 0.25, kappa)
            self.assertEqual(cell["rotation"], 1 - 2**-53)
            self.assertEqual((cell["ratio_p"], cell["ratio_q"]), (1, 1))
            self.assertEqual(cell["mean_turns"], turns - 2**-53)

    def test_large_integer_turns_do_not_change_lock(self):
        grid = st.psi.CircleLockMapConfig(burn_in=1, samples=1, qmax=8)
        for turns in (1, 2**50):
            cell = grid.measure(turns - 0.25, math.pi / 4)
            self.assertEqual(cell["mean_turns"], turns - 0.125)
            self.assertEqual(cell["rotation"], 0.875)
            self.assertEqual((cell["ratio_p"], cell["ratio_q"]), (7, 8))

    def test_integer_windings_cancel_before_normalization(self):
        grid = st.psi.CircleLockMapConfig(burn_in=0, samples=3, qmax=12)
        for sign in (-1, 1):
            cell = grid.measure(sign * (2**52 / 3), math.tau * 2**52)
            self.assertEqual(cell["mean_turns"], -sign / 12)
            self.assertAlmostEqual(cell["rotation"], cell["mean_turns"] % 1)

    def test_negative_approach_to_half_turn_keeps_its_offset(self):
        grid = st.psi.CircleLockMapConfig(burn_in=1, samples=1, qmax=8)
        cell = grid.measure(-0.5 + 2.0**-54, 2**52)
        self.assertAlmostEqual(cell["mean_turns"], -0.25)
        self.assertEqual((cell["ratio_p"], cell["ratio_q"]), (3, 4))

    def test_half_turn_has_no_residual_to_amplify(self):
        grid = st.psi.CircleLockMapConfig(burn_in=2, samples=1, qmax=8)
        for omega, p in ((0.25, 1), (-0.25, 3)):
            cell = grid.measure(omega, math.tau * 2**53)
            self.assertEqual(cell["mean_turns"], omega)
            self.assertEqual(cell["rotation"], omega % 1.0)
            self.assertEqual((cell["ratio_p"], cell["ratio_q"]), (p, 4))

    def test_nonlinear_turns_match_a_direct_sum(self):
        grid = st.psi.CircleLockMapConfig(burn_in=11, samples=97, qmax=5)
        for omega in [-1.375, -0.31, 0.31, 1.375]:
            for kappa in [0.2, 0.9]:
                phase = 0.0
                increments = []
                for i in range(grid.burn_in + grid.samples):
                    lifted = phase + omega - kappa / math.tau * math.sin(math.tau * phase)
                    if i >= grid.burn_in:
                        increments.append(lifted - phase)
                    phase = lifted % 1.0
                cell = grid.measure(omega, kappa)
                self.assertAlmostEqual(cell["mean_turns"], math.fsum(increments) / grid.samples)
                self.assertTrue(0 <= cell["rotation"] < 1)
                self.assertLessEqual(cell["ratio_q"], grid.qmax)
                error = abs(cell["rotation"] - cell["ratio_p"] / cell["ratio_q"])
                self.assertEqual(cell["error"], error)
                self.assertEqual(cell["strength"], 1 / (error + 1e-6))

    def test_empty_or_invalid_measurement(self):
        for omega, kappa in [(math.nan, 0.0), (0.0, math.inf)]:
            with self.assertRaises(ValueError):
                st.psi.CircleLockMapConfig().measure(omega, kappa)
        with self.assertRaises(ValueError):
            st.psi.CircleLockMapConfig(samples=0).measure(0.0, 0.0)


if __name__ == "__main__":
    unittest.main()

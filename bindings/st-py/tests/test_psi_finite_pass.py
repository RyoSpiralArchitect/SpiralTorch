"""An offline sample budget is per branch, independent of scheduler speed."""

from fractions import Fraction
import math
import sys
import unittest

import spiraltorch as st


psi = st.psi


def _config(**kwargs):
    grid = psi.CircleLockMapConfig(
        lam_bins=2, wd_bins=2, burn_in=5, samples=5, qmax=1
    )
    return psi.PsiSynchroConfig(circle_map=grid, **kwargs)


def _view(result):
    return [
        (
            h.branch_id,
            h.kappa_hat,
            h.matrix,
            [(t.ratio_p, t.ratio_q, t.rotation, t.peak_strength) for t in h.tongues],
        )
        for h in result.heatmaps
    ]


def _independent_fit(branch, config):
    """Use the tick recurrence but fit a centered regression, not normal equations."""
    tau = deadline = 0.0
    period = math.tau / branch.wd
    data = []
    m = config.metamemb
    while len(data) < config.samples:
        tolerance = min(1e-12 * min(abs(tau), 1.0), config.step * 2.0**-26)
        if tau + tolerance < deadline:
            tau += config.step
            continue
        envelope = sum(
            delta * math.sin(freq * tau + phase)
            for delta, freq, phase in zip(m.delta, m.omega, m.theta)
        )
        wave = branch.omega0 * tau + (
            branch.lambda_ * branch.drift_coupled**branch.gamma * math.tanh(5.0 * envelope)
        )
        carrier = branch.wd * tau + branch.phase0
        data.append(((wave - carrier) / math.tau % 1.0 + 1.0) % 1.0)
        deadline += period
    data = data[-max(config.min_ident_points, config.max_ident_points, 2):]
    x = [math.sin(math.tau * p) for p in data[:-1]]
    # Exact endpoint choice, independent of the Rust subtraction residual.
    half = Fraction(1, 2)
    y = [float((Fraction(q) - Fraction(p) + half) % 1 - half) for p, q in zip(data, data[1:])]
    mean = math.fsum(x) / len(x)
    slope = math.fsum((a - mean) * b for a, b in zip(x, y)) / math.fsum(
        (a - mean) ** 2 for a in x
    )
    return -math.tau * slope / branch.lambda_


@unittest.skipIf(st.build_info()["features"].get("nn") is False, "requires the native nn feature")
class FinitePassTests(unittest.TestCase):
    def test_exact_zero_axis_cell_is_not_a_positive_drive(self):
        h = math.ldexp(1.0, -1023)
        grid = psi.CircleLockMapConfig(
            lam_min=0.0, lam_max=0.0, lam_bins=1,
            wd_min=-8 * h, wd_max=2 * h, wd_bins=11,
            burn_in=0, samples=1, qmax=1,
        )
        cfg = psi.PsiSynchroConfig(
            step=1.125, samples=3, min_ident_points=3, max_ident_points=3,
            circle_map=grid,
        )
        branch = psi.PsiBranchState(
            "zero", wd=math.tau, omega0=1.25 * h, drift_coupled=0.0,
        )
        heat = psi.run_zspace_learning([branch], cfg).heatmaps[0]
        self.assertEqual(list(heat.wd_grid), [(i - 8) * h for i in range(11)])
        self.assertEqual(heat.matrix[0][8], 0.0)
        self.assertEqual(heat.dominant_tongue().wd, h)

    def test_retained_observations_must_fit_an_addressable_array(self):
        opts = dict(step=2.0**64, min_ident_points=3, max_ident_points=sys.maxsize)
        self.assertEqual(_config(samples=3, **opts).identification_range, (0, 3))
        with self.assertRaisesRegex(ValueError, "observations"):
            _config(samples=sys.maxsize, **opts)

    def test_half_turn_has_no_coupling_across_the_rounding_cut(self):
        cfg = _config(step=1.0, samples=3, min_ident_points=3, max_ident_points=3)
        for offset in (-2**-52, 0.0, 2**-52):
            branch = psi.PsiBranchState(
                "opposite", wd=math.tau, omega0=math.pi,
                phase0=-(math.pi / 2 + offset), drift_coupled=0.0,
            )
            result = psi.run_zspace_learning([branch], cfg)
            self.assertEqual(len(result.heatmaps), 1)
            self.assertEqual(result.heatmaps[0].kappa_hat, 0.0)

    def test_constant_speed_has_no_coupling_across_the_zero_seam(self):
        cfg = _config(step=1.0, samples=3, min_ident_points=3, max_ident_points=3)
        for offset in (-2**-55, 0.0, 2**-55):
            branch = psi.PsiBranchState(
                "seam", wd=math.tau, omega0=math.tau * 2**-28,
                phase0=math.tau * offset, drift_coupled=0.0, lambda_=1e-9,
            )
            for run in (psi.run_multibranch_demo, psi.run_zspace_learning):
                rows = run([branch], cfg).heatmaps
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0].kappa_hat, 0.0)

    def test_repeated_case_uses_exactly_the_requested_count(self):
        cfg = _config()
        a = psi.PsiBranchState("a")
        expected = _independent_fit(a, cfg)
        self.assertEqual(cfg.identification_range, (0, 1000))
        views = []
        for _ in range(4):
            views.append(_view(psi.run_multibranch_demo([a], cfg)))
        self.assertEqual(len(views[0]), 1)
        self.assertAlmostEqual(views[0][0][1], expected, delta=1e-12)
        self.assertTrue(all(view == views[0] for view in views))

    def test_slow_or_fast_neighbors_do_not_change_the_window(self):
        cfg = _config(samples=32, step=0.25, min_ident_points=8, max_ident_points=17)
        self.assertEqual(cfg.identification_range, (15, 32))
        a = psi.PsiBranchState("a")
        expected = _view(psi.run_multibranch_demo([a], cfg))
        self.assertEqual(len(expected), 1)
        self.assertAlmostEqual(expected[0][1], _independent_fit(a, cfg), delta=1e-12)
        for freq in (0.25, 2.5):
            other = psi.PsiBranchState("z", wd=freq)
            for branches in ([a, other], [other, a]):
                result = _view(psi.run_zspace_learning(branches, cfg))
                self.assertEqual([x[0] for x in result], ["a", "z"])
                self.assertEqual(result[0], expected[0])
                self.assertAlmostEqual(result[1][1], _independent_fit(other, cfg), delta=1e-12)

    def test_pacing_does_not_change_finite_results(self):
        settings = dict(step=1.0, samples=12, min_ident_points=6, max_ident_points=12)
        a = psi.PsiBranchState("a")
        fast = _view(psi.run_multibranch_demo([a], _config(**settings)))
        paced = _view(psi.run_multibranch_demo([a], _config(ticker_interval=0.00001, **settings)))
        self.assertEqual(len(fast), 1)
        self.assertEqual(paced, fast)

    def test_no_fallback_to_a_longer_window_when_the_last_four_are_constant(self):
        a = psi.PsiBranchState("a", wd=1.0, omega0=math.pi / 128, phase0=-32.0)
        settings = dict(
            step=32.0, samples=5, min_ident_points=3,
            metamemb=psi.MetaMembConfig(delta=[0.0, 0.0, 0.0]),
        )
        whole = _config(max_ident_points=5, **settings)
        clipped = _config(max_ident_points=4, **settings)
        self.assertEqual(len(_view(psi.run_multibranch_demo([a], whole))), 1)
        self.assertEqual(_view(psi.run_multibranch_demo([a], clipped)), [])

    def test_short_sections_do_not_collapse_to_time_zero(self):
        step = 2.0**-42
        cfg = _config(step=step, samples=3, min_ident_points=3, max_ident_points=3)
        wd = math.tau / step
        branch = psi.PsiBranchState("fast", wd=wd, omega0=1.25 * wd, drift_coupled=0.0)
        rows = _view(psi.run_multibranch_demo([branch], cfg))
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0][1], 0.0, delta=1e-13)

    def test_weak_signal_survives_cancellation_at_a_coarse_tick(self):
        for power in (53, 1021):
            t = math.tau * 2**power
            cfg = _config(step=t, samples=3, min_ident_points=3, max_ident_points=3)
            branch = psi.PsiBranchState(
                "weak", wd=1.0, omega0=2.0**(-power - 2), drift_coupled=0.0, phase0=-t
            )
            rows = _view(psi.run_multibranch_demo([branch], cfg))
            self.assertEqual(len(rows), 1)
            # The three sections at [0, t, t] give phases [0, 1/4, 1/4].
            self.assertAlmostEqual(rows[0][1], math.tau / (4.0 * branch.lambda_))

    def test_long_constant_phase_has_no_fit(self):
        cfg = _config(step=math.tau, samples=16384, min_ident_points=3, max_ident_points=4096)
        for offset in (2.0**-37, -(2.0**-37)):
            branch = psi.PsiBranchState(
                "a", wd=1.0, omega0=1.0, drift_coupled=0.0, phase0=offset
            )
            self.assertEqual(_view(psi.run_multibranch_demo([branch], cfg)), [])

    def test_explicit_zero_wait_can_skip_ticks(self):
        a = psi.PsiBranchState("a", wd=math.tau)
        settings = dict(step=2.0**-27, samples=3, min_ident_points=3, max_ident_points=3)
        fast = _view(psi.run_multibranch_demo([a], _config(**settings)))
        zero = _view(psi.run_multibranch_demo([a], _config(ticker_interval=0.0, **settings)))
        self.assertEqual(len(fast), 1)
        self.assertEqual(zero, fast)

    def test_invalid_steps_and_waits_are_python_errors(self):
        for step in (0.0, -0.5, math.nan, math.inf):
            with self.assertRaises(ValueError):
                _config(step=step)
        for delay in (-1.0, math.nan, math.inf, 1e30):
            with self.assertRaises(ValueError):
                _config(ticker_interval=delay)

    def test_last_branch_wins_and_undriven_branches_have_no_fit(self):
        cfg = _config(samples=32, step=0.25, min_ident_points=8, max_ident_points=17)
        a = psi.PsiBranchState("a")
        for freq in (-0.5, 0.0, math.inf, math.nan):
            stopped = psi.PsiBranchState("a", wd=freq)
            self.assertTrue(math.isinf(stopped.poincare_period()))
            self.assertEqual(_view(psi.run_multibranch_demo([a, stopped], cfg)), [])
            self.assertEqual(len(_view(psi.run_multibranch_demo([stopped, a], cfg))), 1)

    def test_no_partial_result_before_minimum(self):
        cfg = _config(samples=7, min_ident_points=8)
        self.assertIsNone(cfg.identification_range)
        self.assertEqual(psi.run_multibranch_demo([psi.PsiBranchState("a")], cfg).heatmaps, [])


if __name__ == "__main__":
    unittest.main()

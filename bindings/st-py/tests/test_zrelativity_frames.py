"""Coordinate checks on the metric jet, through the public native binding."""

import unittest
from math import isfinite, isnan

import spiraltorch as st


def _pullback(diagonal, jacobian):
    # A maps the new coordinates to the original ones. Return A^T D A.
    columns = list(zip(*jacobian))
    return [
        [sum(d * x * y for d, x, y in zip(diagonal, a, b)) for b in columns]
        for a in columns
    ]


def _at(jacobian, amplitude=1.0):
    metric = _pullback((-1, 1, 1, 1), jacobian)
    hessian = _pullback((0, 2, 2, -4), jacobian)
    components = _pullback((1, 1, 1, 1), jacobian)
    # At the origin, dg = 0 and d2g = H (x) Id, with all four indices
    # covariant. The electric Weyl eigenvalues are (-1, -1, 2) times amplitude.
    second = [
        [
            [[amplitude * h * value for value in row] for row in components]
            for h in derivatives
        ]
        for derivatives in hessian
    ]
    model = st.assemble_zrelativity_model(
        metric,
        [[1.0]],
        second_derivatives=second,
        gravitational_constant=1.0,
        speed_of_light=1.0,
        internal_volume=1.0,
    )
    return model.curvature_diagnostics(), metric, model.curvature_frame()


class RicciFrames(unittest.TestCase):
    def test_polar_connection_cancels_the_metric_hessian(self):
        # Flat cylindrical coordinates at r=3: g_pp=r^2. The derivative
        # indices precede both metric indices in each native input.
        axes = range(4)
        for r, p in ((1, 2), (2, 3), (3, 1)):
            metric = [[0.0] * 4 for _ in axes]
            for i, d in enumerate((-1.0, 1.0, 1.0, 1.0)):
                metric[i][i] = d
            metric[p][p] = 9.0
            first = [[[0.0] * 4 for _ in axes] for _ in axes]
            second = [[[[0.0] * 4 for _ in axes] for _ in axes] for _ in axes]
            second[r][r][p][p] = 2.0
            for slope, square in ((6.0, 0.0), (0.0, 4.0 / 81.0)):
                first[r][p][p] = slope
                model = st.assemble_zrelativity_model(
                    metric,
                    [[1.0]],
                    first_derivatives=first,
                    second_derivatives=second,
                    gravitational_constant=1.0,
                    speed_of_light=1.0,
                    internal_volume=1.0,
                )
                d = model.curvature_diagnostics()
                self.assertAlmostEqual(d["kretschmann"], square, places=14)
                self.assertAlmostEqual(d["ricci_square"], square / 2, places=14)

    def test_volume_survives_an_unrepresentable_determinant(self):
        for power in [255, 256, 300, 511]:
            s = 2.0**power
            g = [[0, -s, 0, 0], [-s, 0, 0, 0], [0, 0, s, 0], [0, 0, 0, s]]
            metric = st.lorentzian_metric_scaled(g, 1.0)
            self.assertEqual(metric["volume_element"], s * s)
            self.assertEqual(metric["determinant"], -(s * s) * (s * s))

    def test_rotated_weak_spatial_axis_keeps_the_signature(self):
        for power in (24, 26, 30, 38, 39, 40):
            for sign in (1, -1):
                d = sign * 2.0**-power
                a, b = (1 + d) / 2, (1 - d) / 2
                g = [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, a, b], [0, 0, b, a]]
                if d <= 1e-12:
                    with self.assertRaises(ValueError):
                        st.lorentzian_metric_scaled(g, 1.0)
                else:
                    metric = st.lorentzian_metric_scaled(g, 1.0)
                    self.assertEqual(metric["signature"], [-1, 1, 1, 1])
                    self.assertEqual(metric["components"], g)

    def test_vacuum_wave_keeps_both_weyl_halves(self):
        # At the origin, add (x^2-y^2)/4 * (dt^2+dz^2) to Minkowski space.
        axes = range(4)
        g = [[0.0] * 4 for _ in axes]
        for i, x in enumerate((-1.0, 1.0, 1.0, 1.0)):
            g[i][i] = x
        dg = [[[0.0] * 4 for _ in axes] for _ in axes]
        ddg = [[[[0.0] * 4 for _ in axes] for _ in axes] for _ in axes]
        for a in (0, 3):
            ddg[1][1][a][a] = 0.5
            ddg[2][2][a][a] = -0.5
        model = st.assemble_zrelativity_model(
            g, [[1.0]], first_derivatives=dg, second_derivatives=ddg,
            speed_of_light=1.0, gravitational_constant=1.0, internal_volume=1.0,
        )
        self.assertEqual(model.field_equations().tolist(), [[0.0] * 5] * 5)
        d = model.curvature_diagnostics()
        self.assertEqual(d["ricci_square"], 0.0)
        self.assertAlmostEqual(d["kretschmann"], 1.0)
        self.assertAlmostEqual(d["weyl_square"], 1.0)
        self.assertAlmostEqual(d["weyl_self_dual_invariant_i"], 1 / 16)
        self.assertAlmostEqual(d["weyl_self_dual_invariant_j"], 0.0)
        for key in ("weyl_self_dual_matrix", "weyl_anti_self_dual_matrix"):
            q = d[key]
            self.assertAlmostEqual(
                sum(q[i][j] * q[j][i] for i in range(3) for j in range(3)), 1 / 8
            )

    def test_strong_tidal_residual_in_time_coordinates(self):
        for s, vacuum in ((49.0 / 32.0, True), (1.0, False)):
            metric = [[0.0] * 4 for _ in range(4)]
            for i, x in enumerate((-s * s, 1.0, 1.0, 1.0)):
                metric[i][i] = x
            second = [[[[0.0] * 4 for _ in range(4)] for _ in range(4)] for _ in range(4)]
            if vacuum:
                v = [s, 1.0, 0.0, 0.0]
                for k, scale in ((2, 2.0**27), (3, -(2.0**27))):
                    second[k][k] = [[scale * x * y for y in v] for x in v]
            else:
                m = 2.0**30
                second[2][2][0][:2] = [-2.0 * (m + 1), -2.0 * m]
                second[2][2][1][:2] = [-2.0 * m, -2.0 * (m - 1)]
            d = st.assemble_zrelativity_model(
                metric,
                [[1.0]],
                second_derivatives=second,
                gravitational_constant=1.0,
                speed_of_light=1.0,
                internal_volume=1.0,
            ).curvature_diagnostics()
            self.assertAlmostEqual(d["scalar_curvature"], 0.0 if vacuum else -4.0)
            self.assertAlmostEqual(d["ricci_square"], 0.0 if vacuum else 6.0)
            self.assertAlmostEqual(d["kretschmann"], 0.0 if vacuum else 8.0)
            self.assertAlmostEqual(d["weyl_square"], 0.0 if vacuum else 4.0 / 3.0)
            self.assertAlmostEqual(d["weyl_self_dual_invariant_i"].real, d["weyl_square"] / 16)

    def test_strong_wave_with_a_weak_curved_plane(self):
        for power in (60, 512):
            m = 2.0**power
            g = _pullback((-1, 1, 1, 1), [[int(i == j) for j in range(4)] for i in range(4)])
            h = [[[[0.0] * 4 for _ in range(4)] for _ in range(4)] for _ in range(4)]
            for k, scale in ((2, -2 * m), (3, 2 * m)):
                for a in range(2):
                    for b in range(2):
                        h[k][k][a][b] = scale
            h[2][2][3][3] = -6
            d = st.assemble_zrelativity_model(
                g, [[1.0]], second_derivatives=h, gravitational_constant=1.0,
                speed_of_light=1.0, internal_volume=1.0,
            ).curvature_diagnostics()
            self.assertEqual(d["kretschmann"], 36.0)
            self.assertEqual(d["weyl_square"], 12.0)
            self.assertEqual(d["weyl_self_dual_invariant_i"], 0.75 + 0j)

    def test_one_curved_plane_in_diagonal_and_oblique_charts(self):
        # Pull back the same jet by t' = s*t + shear*x, x' = x.
        for s, shear in ((1.0, 0.0), (2.0, 0.0), (2.0, 0.25), (0.25, -0.375)):
            axes = [
                [s, shear, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ]
            metric = _pullback((-1, 1, 1, 1), axes)
            second = [[[[0.0] * 4 for _ in range(4)] for _ in range(4)] for _ in range(4)]
            second[1][1] = _pullback((-2, 0, 0, 0), axes)
            d = st.assemble_zrelativity_model(
                metric,
                [[1.0]],
                second_derivatives=second,
                gravitational_constant=1.0,
                speed_of_light=1.0,
                internal_volume=1.0,
            ).curvature_diagnostics()
            self.assertAlmostEqual(d["scalar_curvature"], -2.0)
            self.assertAlmostEqual(d["ricci_square"], 2.0)
            self.assertAlmostEqual(d["kretschmann"], 4.0)
            self.assertAlmostEqual(d["weyl_square"], 4.0 / 3.0)


class WeylFrames(unittest.TestCase):
    def assert_electric(self, jacobian, amplitude=1.0):
        d, metric, frame = _at(jacobian, amplitude)
        self.assertEqual([len(row) for row in frame], [4] * 4)
        for i in range(4):
            for j in range(4):
                inner = sum(
                    frame[a][i] * metric[a][b] * frame[b][j]
                    for a in range(4)
                    for b in range(4)
                )
                expected = (-1 if i == 0 else 1) if i == j else 0
                self.assertAlmostEqual(inner, expected, delta=1e-11)
        self.assertAlmostEqual(d["ricci_square"] / amplitude**2, 0.0, delta=1e-10)
        self.assertAlmostEqual(d["weyl_square"] / amplitude**2, 48.0, delta=1e-10)
        self.assertAlmostEqual(d["weyl_self_dual_invariant_i"] / amplitude**2, 3.0, delta=1e-10)
        self.assertAlmostEqual(d["weyl_self_dual_invariant_j"] / amplitude**3, -1.0, delta=1e-10)
        roots = sorted(d["weyl_self_dual_eigenvalues"], key=lambda z: z.real)
        self.assertEqual(len(roots), 3)
        for actual, expected in zip(roots, (-1, -1, 2)):
            self.assertAlmostEqual(actual / amplitude, expected, delta=1e-7)

    def test_returned_frame_reconstructs_both_weyl_matrices(self):
        # The field in _at is diagonal on oriented bivectors. Transform
        # it with the returned observer rather than assuming a preferred
        # boost or comparing only observer-independent invariants.
        pairs = [(0, 1), (0, 2), (0, 3), (2, 3), (3, 1), (1, 2)]
        diagonal = [-1, -1, 2, 1, 1, -2]
        for sign in (-1, 1):
            jacobian = [
                [sign, 0.125, 0, 0], [0.25, 1, 0.25, 0],
                [0, 0, 1, 0.25], [0.125, 0, 0, 1],
            ]
            d, _, frame = _at(jacobian)
            basis = [
                [sum(x * y for x, y in zip(row, col)) for col in zip(*frame)]
                for row in jacobian
            ]
            area = [
                [basis[a][i] * basis[b][j] - basis[a][j] * basis[b][i] for a, b in pairs]
                for i, j in pairs
            ]
            curvature = [
                [sum(w * x * y for w, x, y in zip(diagonal, u, v)) for v in area]
                for u in area[:3]
            ]
            for i, row in enumerate(curvature):
                for j in range(3):
                    expected = complex(row[j], -row[j + 3])
                    self.assertAlmostEqual(d["weyl_self_dual_matrix"][i][j], expected, delta=1e-10)
                    self.assertAlmostEqual(
                        d["weyl_anti_self_dual_matrix"][i][j], expected.conjugate(), delta=1e-10
                    )

    def test_sheared_space_with_different_units(self):
        for power in (40, 60):
            with self.subTest(power=power):
                self.assert_electric(
                    [[2, 0, 0, 0], [1, 2.0**power, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
                )

    def test_change_time_units(self):
        for scale in (1, 2, 0.125):
            with self.subTest(scale=scale):
                self.assert_electric(
                    [[scale, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
                )

    def test_nonzero_curvature_below_a_coordinate_tolerance(self):
        self.assert_electric(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            amplitude=2.0**-45,
        )

    def test_invalid_curvature_is_not_reported_as_flat(self):
        d, _, _ = _at(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            amplitude=float("nan"),
        )
        self.assertFalse(isfinite(d["weyl_self_dual_invariant_i"].real))
        self.assertFalse(isfinite(d["weyl_self_dual_invariant_j"].real))
        self.assertTrue(all(not isfinite(z.real) for z in d["weyl_self_dual_eigenvalues"]))

    def test_derivative_pairs_need_exact_symmetry_for_weyl(self):
        metric = [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        # Adjacent binary64 values on each side of one (including Python 3.8).
        for pair in ("first", "metric", "partial"):
            for other in (1.0, 1.0 + 2.0**-52, 1.0 - 2.0**-53):
                with self.subTest(pair=pair, other=other):
                    first = [[[0.0] * 4 for _ in range(4)] for _ in range(4)]
                    second = [
                        [[[0.0] * 4 for _ in range(4)] for _ in range(4)] for _ in range(4)
                    ]
                    if pair == "first":
                        first[2][0][1] = 1.0
                        first[2][1][0] = other
                    elif pair == "metric":
                        second[2][2][0][1] = 1.0
                        second[2][2][1][0] = other
                    else:
                        second[0][1][2][2] = 1.0
                        second[1][0][2][2] = other
                    model = st.assemble_zrelativity_model(
                        metric,
                        [[1.0]],
                        first_derivatives=first,
                        second_derivatives=second,
                        gravitational_constant=1.0,
                        speed_of_light=1.0,
                        internal_volume=1.0,
                    )
                    d = model.curvature_diagnostics()
                    self.assertTrue(isfinite(d["kretschmann"]))
                    check = isfinite if other == 1.0 else isnan
                    self.assertTrue(check(d["weyl_square"]))
                    for row in d["weyl_self_dual_matrix"]:
                        for z in row:
                            self.assertTrue(check(z.real))
                            self.assertTrue(check(z.imag))

    def test_reversing_orientation_conjugates_the_complex_invariants(self):
        # Trace-free electric and magnetic fields, in the same oriented
        # bivector basis as the native signed magnetic trace test.
        pairs = [(0, 1), (0, 2), (0, 3), (2, 3), (3, 1), (1, 2)]
        curvature = {}
        for i, (e, b) in enumerate([(-3, 0), (-3, 3), (6, -3)]):
            for u, v, value in ((i, i, e), (i + 3, i + 3, -e), (i, i + 3, b), (i + 3, i, b)):
                a, t = pairs[u]
                x, y = pairs[v]
                curvature[a, t, x, y] = curvature[t, a, y, x] = value
                curvature[a, t, y, x] = curvature[t, a, x, y] = -value

        for sign in (-1, 1):
            # In normal coordinates: g_ij,kl = -(R_ikjl + R_iljk)/3.
            # Reflect the time coordinate on every covariant index.
            axes = range(4)
            axis = [sign, 1, 1, 1]
            ddg = [[[[0.0] * 4 for _ in axes] for _ in axes] for _ in axes]
            for (i, k, j, l), value in curvature.items():
                term = value * axis[i] * axis[k] * axis[j] * axis[l] / 3.0
                ddg[k][l][i][j] -= term
                ddg[l][k][i][j] -= term
            d = st.assemble_zrelativity_model(
                [[v if i == j else 0.0 for j in axes] for i, v in enumerate((-1, 1, 1, 1))],
                [[1.0]],
                second_derivatives=ddg,
                speed_of_light=1.0, gravitational_constant=1.0, internal_volume=1.0,
            ).curvature_diagnostics()
            self.assertEqual(d["weyl_self_dual_invariant_i"], complex(18, 27 * sign))
            self.assertEqual(d["weyl_self_dual_invariant_j"], complex(-13.5, -40.5 * sign))
            self.assertEqual(d["weyl_dual_contraction"], -432 * sign)

    def test_strong_electric_and_magnetic_terms_under_spatial_rescaling(self):
        # The input products below are exactly representable. Raising the
        # volume form first can still perturb B by one ulp, spoiling A^2-B^2.
        examples = [
            (2.0**21 + 2.0**-23, 2.0**21 - 2.0**-23, v / 16, 1, 1.0)
            for v in (16, 21, 13, 7, 14, 11)
        ]
        examples.extend(
            (2.0**23, 2.0**23 - 2.0**-24, v / 64, 1, 1.0 - 2.0**-48)
            for v in (49, 7)
        )
        # 2*a*a - b*b == 1: the orthonormal magnetic field is irrational,
        # although the metric jet and both real invariants are exact.
        examples.extend((6625109, 9369319, s, 2, 0.5) for s in (1, 3, 7))
        for a, b, s, axis, expected in examples:
            g = [[0.0] * 4 for _ in range(4)]
            for i, x in enumerate((-1.0, axis * s * s, 1.0, 1.0)):
                g[i][i] = x
            ddg = [[[[0.0] * 4 for _ in range(4)] for _ in range(4)] for _ in range(4)]
            for k, h in ((2, 2.0), (3, -2.0)):
                ddg[k][k][0][0] = h * a
                ddg[k][k][0][1] = ddg[k][k][1][0] = h * s * b
                ddg[k][k][1][1] = h * axis * s * s * a
            d = st.assemble_zrelativity_model(
                g,
                [[1.0]],
                second_derivatives=ddg,
                gravitational_constant=1.0,
                speed_of_light=1.0,
                internal_volume=1.0,
            ).curvature_diagnostics()
            self.assertEqual(d["ricci_square"], 0.0)
            self.assertAlmostEqual(d["weyl_self_dual_invariant_i"], expected + 0j)
            self.assertAlmostEqual(d["weyl_self_dual_invariant_j"], 0j)
            self.assertAlmostEqual(d["weyl_square"], 16.0 * expected)
            self.assertAlmostEqual(d["weyl_dual_contraction"], 0.0)

    def test_transverse_shear_keeps_the_longitudinal_scale(self):
        a, b = 2.0**23, 2.0**23 - 2.0**-24
        expected = 1.0 - 2.0**-48
        for s in (0.75, 0.3125, 3.0):
            # x_old = s*x, y_old = y + z. The y-z block is non-diagonal.
            g = [[-1, 0, 0, 0], [0, s * s, 0, 0], [0, 0, 1, 1], [0, 0, 1, 2]]
            second = [[[[0.0] * 4 for _ in range(4)] for _ in range(4)] for _ in range(4)]
            for i, j in ((2, 2), (2, 3), (3, 2)):
                second[i][j][0][0] = 2 * a
                second[i][j][0][1] = second[i][j][1][0] = 2 * s * b
                second[i][j][1][1] = 2 * s * s * a
            d = st.assemble_zrelativity_model(
                g, [[1.0]], second_derivatives=second,
                gravitational_constant=1.0, speed_of_light=1.0, internal_volume=1.0,
            ).curvature_diagnostics()
            self.assertAlmostEqual(d["weyl_self_dual_invariant_i"], expected, delta=1e-11)
            self.assertAlmostEqual(d["weyl_self_dual_invariant_j"], 0j)
            self.assertAlmostEqual(d["weyl_square"], 16 * expected, delta=1e-11)

    def test_counterpropagating_waves_in_null_coordinates(self):
        metric = [[0, -1, 0, 0], [-1, 0, 0, 0], [0, 0, 0.25, 0], [0, 0, 0, 4]]
        for scale in [1.0, 2.0**22]:
            # The contraction is proportional to the product, not the
            # separate squares. Both waves are exactly representable here.
            second = [[[[0.0] * 4 for _ in range(4)] for _ in range(4)] for _ in range(4)]
            product = 1.0 + 2.0**-13
            for axis, wave in enumerate((scale, product / scale)):
                second[2][2][axis][axis] = -wave / 2
                second[3][3][axis][axis] = 8 * wave
            model = st.assemble_zrelativity_model(
                metric, [[1.0]], second_derivatives=second,
                gravitational_constant=1.0, speed_of_light=1.0, internal_volume=1.0,
            )
            d = model.curvature_diagnostics()
            self.assertAlmostEqual(d["weyl_square"], 16 * product, delta=1e-11)
            self.assertAlmostEqual(d["weyl_self_dual_invariant_i"], product, delta=1e-12)

    def test_oblique_coordinates(self):
        # A boost and shear expose ill-conditioned cancellation in the
        # discriminant although the underlying repeated mode is unchanged.
        self.assert_electric(
            [
                [0.3125, 0.875, 0, 0],
                [0.1875, 0.925, 0, 0],
                [0, 0, 2, 0.5],
                [0, 0, 0, 0.5],
            ]
        )
        self.assert_electric(
            [[1, 0.25, 0, 0], [0, 1, 0, -0.5], [0, 0, 2, 0], [0.5, 0, 0, 1]]
        )
        # The coordinate labelled 0 need not be timelike.
        self.assert_electric(
            [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        )


if __name__ == "__main__":
    unittest.main()

"""Tests for the planner's lateral-skid term (cfg.sideslip_k).

The skid adds k v omega h_perp(theta) to the position dynamics. Check that the
state rows of _ode gain exactly that, that the costate rows gain -d(lam . df)/dx
(finite differences over theta, w_l, w_r in "frozen" mode, where the costates are
the exact Hamiltonian gradient of that term), and that k = 0 changes nothing.
Pure: synthetic field, no map, no ROS.
"""

import sys

import numpy as np
import pytest

_rclpy_mock = sys.modules.pop("rclpy", None)
try:
    from agx_planning.pmp_planner import PlannerConfig, PMPShootingSolver
    from agx_planning.vector_field import VectorFieldGrid
finally:
    if _rclpy_mock is not None:
        sys.modules["rclpy"] = _rclpy_mock

RES = 0.05
K = -0.10


def _solver(**kw):
    xs = np.arange(0.0, 10.0, RES)
    ys = np.arange(-3.0, 3.0, RES)
    X, Y = np.meshgrid(xs, ys)
    T = np.hypot(10.0 - X, 0.5 * Y) / 0.5
    grid = VectorFieldGrid()
    grid.update(T, 0.0, -3.0, RES)
    s = PMPShootingSolver(PlannerConfig(mode="offline", **kw), grid)
    s._goal = np.array([9.0, 0.0, 0.0])
    s._theta_pursuit = 0.0
    return s


# (px, py, theta, w_l, w_r, lx, ly, lth, lwl, lwr): turning, both directions.
Y0 = np.array([
    [3.0, 0.4, 0.3, 4.0, 7.0, 1.5, -0.8, 0.3, 0.2, -0.1],
    [5.0, -0.7, -0.9, 8.0, 5.0, -0.6, 2.0, -0.4, 0.1, 0.3],
    [6.5, 1.1, 2.0, 6.0, 6.5, 0.9, 0.9, 0.0, -0.2, 0.2],
]).T


def _delta_f(s, y, k):
    """The skid's contribution to (dpx, dpy) at one point."""
    c = s.cfg
    v, w = c.c_v * (y[3] + y[4]), c.c_w * (y[4] - y[3])
    return k * v * w * np.array([-np.sin(y[2]), np.cos(y[2])])


def test_zero_k_is_identity():
    a = _solver()._ode(0.0, Y0.copy())
    b = _solver(sideslip_k=0.0)._ode(0.0, Y0.copy())
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("mode", ["frozen", "gated"])
def test_state_rows(mode):
    d = _solver(sideslip_k=K, costate_mode=mode)._ode(0.0, Y0.copy()) - \
        _solver(costate_mode=mode)._ode(0.0, Y0.copy())
    s = _solver()
    for j in range(Y0.shape[1]):
        np.testing.assert_allclose(d[0:2, j], _delta_f(s, Y0[:, j], K), atol=1e-12)
    np.testing.assert_array_equal(d[2:5], 0.0)


def test_costate_rows_are_minus_gradient():
    s = _solver()
    d = _solver(sideslip_k=K, costate_mode="frozen")._ode(0.0, Y0.copy()) - \
        _solver(costate_mode="frozen")._ode(0.0, Y0.copy())
    h = 1e-6
    for j in range(Y0.shape[1]):
        y = Y0[:, j]
        lam = y[5:7]
        grad = np.zeros(5)
        for i in (2, 3, 4):  # the term does not depend on position
            yp, ym = y.copy(), y.copy()
            yp[i] += h
            ym[i] -= h
            grad[i] = (lam @ _delta_f(s, yp, K) - lam @ _delta_f(s, ym, K)) / (2 * h)
        np.testing.assert_allclose(d[5:10, j], -grad, rtol=1e-6, atol=1e-9)

"""Tests for the Frenet kinematic bicycle dynamics."""

import casadi as ca
import numpy as np

from ev_tv.reference.circle_track import CircleTrack
from ev_tv.vehicle.frenet_kinematic import (
    N_CONTROL,
    N_STATE,
    define_a_long_a_lat_exprs,
    define_f_expl_expr,
    f_explicit_numpy_factory,
)
from ev_tv.vehicle.params import FrenetKinematicParams


def _straight_kappa() -> ca.Function:
    s = ca.SX.sym("s")
    return ca.Function("kappa0", [s], [ca.SX(0.0)])


def _a_lat_numeric(vp: FrenetKinematicParams):
    x = ca.SX.sym("x", N_STATE)
    _, a_lat = define_a_long_a_lat_exprs(x, vp)
    return ca.Function("a_lat", [x], [a_lat])


def test_straight_line_progress_and_coast_decel():
    vp = FrenetKinematicParams.from_default_vehicle()
    f = f_explicit_numpy_factory(_straight_kappa(), vp)
    # [s, n, alpha, v, D, delta]; cruising straight, no throttle/steer.
    dx = f(np.array([0.0, 0.0, 0.0, 20.0, 0.0, 0.0]), np.zeros(N_CONTROL))
    assert np.isclose(dx[0], 20.0, atol=1e-6)  # ds/dt = v
    assert np.isclose(dx[1], 0.0, atol=1e-9)   # dn/dt = 0
    assert np.isclose(dx[2], 0.0, atol=1e-9)   # dalpha/dt = 0
    assert dx[3] < 0.0                          # coasting => resistance decel


def test_steady_cornering_alat_equals_v2_over_R():
    R = 150.0
    vp = FrenetKinematicParams.from_default_vehicle()
    a_lat_fn = _a_lat_numeric(vp)
    v = 20.0
    delta = 1.0 / (vp.C2 * R)  # Ackermann steer L/R (since C2 = 1/L)
    a_lat = float(a_lat_fn(np.array([0.0, 0.0, 0.0, v, 0.0, delta])))
    expected = v * v / R
    assert abs(a_lat - expected) / expected < 0.05


def test_numpy_matches_casadi():
    vp = FrenetKinematicParams.from_default_vehicle()
    kappa_fn = CircleTrack(150.0).curvature_casadi()
    x = ca.SX.sym("x", N_STATE)
    u = ca.SX.sym("u", N_CONTROL)
    f_sym = ca.Function("f", [x, u], [define_f_expl_expr(x, u, kappa_fn, vp)])
    f_np = f_explicit_numpy_factory(kappa_fn, vp)

    xv = np.array([10.0, 0.3, 0.05, 18.0, 0.5, 0.02])
    uv = np.array([0.5, -0.1])
    assert np.allclose(f_np(xv, uv), np.asarray(f_sym(xv, uv)).flatten(), atol=1e-9)

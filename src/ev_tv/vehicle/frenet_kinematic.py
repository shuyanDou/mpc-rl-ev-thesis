"""Frenet-frame kinematic bicycle model (CasADi), adapted from leap-c race_car.

Mirrors ``leap_c/examples/race_car/bicycle_model.py`` (PR #295) but:
  - reads coefficients from :class:`ev_tv.vehicle.params.FrenetKinematicParams`
    (real EV from ``DefaultVehicle.m``) instead of the RC-car dict;
  - takes the curvature as a CasADi callable ``kappa(s)`` supplied by the track
    (for a circle this is the constant ``1/R`` from
    :class:`ev_tv.reference.circle_track.CircleTrack`), so no track-spline file
    is needed.

State / control:
    x = [s, n, alpha, v, D, delta]    (nx = 6)
    u = [derD, derDelta]              (nu = 2)
    - s     : arc length along the centerline [m]
    - n     : lateral offset from centerline [m] (n>0 toward the inside)
    - alpha : heading offset from track tangent [rad]
    - v     : longitudinal velocity [m/s]
    - D     : throttle / duty cycle [-]
    - delta : steering angle [rad]

The same continuous expression is used by the acados OCP (via
``integrate_erk4``) and by the env plant (via :func:`f_explicit_numpy_factory`),
keeping plant and prediction model aligned.

Reference:
    Reiter, Nurkanović, Frey, Diehl (2023), "Frenet-Cartesian model
    representations for automotive obstacle avoidance within nonlinear MPC",
    European Journal of Control 74, 100847. arXiv:2212.13115.
"""

from __future__ import annotations

from collections.abc import Callable

import casadi as ca
import numpy as np

from ev_tv.vehicle.params import FrenetKinematicParams

N_STATE = 6
N_CONTROL = 2

# state indices
I_S, I_N, I_ALPHA, I_V, I_D, I_DELTA = range(N_STATE)


def _drive_force(v: ca.SX, D: ca.SX, vp: FrenetKinematicParams) -> ca.SX:
    """Net longitudinal force ``Fxd`` (drive minus rolling/aero resistance)."""
    return (vp.Cm1 - vp.Cm2 * v) * D - vp.Cr2 * v * v - vp.Cr0 * ca.tanh(5.0 * v)


def define_f_expl_expr(
    x: ca.SX,
    u: ca.SX,
    kappa_fn: ca.Function,
    vp: FrenetKinematicParams,
) -> ca.SX:
    """Continuous Frenet-frame bicycle dynamics; returns the 6-vector ``dx/dt``."""
    s, n, alpha, v, D, delta = (x[i] for i in range(N_STATE))
    derD, derDelta = u[0], u[1]

    Fxd = _drive_force(v, D, vp)
    sdot = (v * ca.cos(alpha + vp.C1 * delta)) / (1.0 - kappa_fn(s) * n)
    return ca.vertcat(
        sdot,
        v * ca.sin(alpha + vp.C1 * delta),
        v * vp.C2 * delta - kappa_fn(s) * sdot,
        Fxd / vp.m * ca.cos(vp.C1 * delta),
        derD,
        derDelta,
    )


def define_a_long_a_lat_exprs(
    x: ca.SX,
    vp: FrenetKinematicParams,
) -> tuple[ca.SX, ca.SX]:
    """Symbolic longitudinal/lateral accelerations for the path constraints.

    In steady cornering ``a_lat ≈ v^2 / R`` (since ``C2 = 1/L`` and the
    Ackermann steer ``delta ≈ L/R`` give ``C2 v^2 delta = v^2/R``).
    """
    v, D, delta = x[I_V], x[I_D], x[I_DELTA]
    Fxd = _drive_force(v, D, vp)
    a_long = Fxd / vp.m
    a_lat = vp.C2 * v * v * delta + Fxd * ca.sin(vp.C1 * delta) / vp.m
    return a_long, a_lat


def f_explicit_numpy_factory(
    kappa_fn: ca.Function,
    vp: FrenetKinematicParams,
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Return a numpy-callable ``f(x, u) -> dx`` for the env plant.

    Evaluates the *same* continuous dynamics the OCP discretises.
    """
    x_sym = ca.SX.sym("x", N_STATE)
    u_sym = ca.SX.sym("u", N_CONTROL)
    f_expr = define_f_expl_expr(x_sym, u_sym, kappa_fn, vp)
    f = ca.Function("f_frenet", [x_sym, u_sym], [f_expr])

    def _f(x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.asarray(f(x, u)).flatten()

    return _f

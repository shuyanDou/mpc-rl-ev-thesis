"""Corrected minimal MPCC model used by the v2 fixed-weight controller.

The virtual progress variable has the standard first-order form

    theta_dot = v_theta,

where ``theta`` is the only augmented state and ``v_theta`` is a control.  This
avoids introducing an unobserved ``v_theta`` state whose derivative is optimized
inside the OCP but discarded by the plant-facing controller.
"""

from __future__ import annotations

import casadi as ca

from leap_c.examples.race_car.bicycle_model import define_f_expl_expr

NX_MPCC_V2 = 7
NU_MPCC_V2 = 3
V_THETA_MIN_DEFAULT = 0.0
V_THETA_MAX_DEFAULT = 5.0


def define_f_expl_mpcc_v2_frenet(
    x: ca.SX,
    u: ca.SX,
    kapparef_s: ca.Function,
    vehicle_params: dict[str, float] | None = None,
) -> ca.SX:
    """Frenet bicycle dynamics augmented only by ``theta_dot = v_theta``.

    State: ``[s, n, alpha, v, D, delta, theta]``.
    Input: ``[derD, derDelta, v_theta]``.
    """

    f_physical = define_f_expl_expr(x[:6], u[:2], kapparef_s, vehicle_params)
    return ca.vertcat(f_physical, u[2])


def contour_lag_errors_v2_frenet(x: ca.SX) -> tuple[ca.SX, ca.SX]:
    """Return centerline contouring and lag errors ``(n, s-theta)``."""

    return x[1], x[0] - x[6]


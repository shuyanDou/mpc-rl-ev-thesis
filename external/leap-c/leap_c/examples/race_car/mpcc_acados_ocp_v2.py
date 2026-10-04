"""Fixed-weight Frenet MPCC v2 OCP.

This file is separate from ``mpcc_acados_ocp.py`` by design.  During controller
bring-up all weights are plain constants; learnable parameters are added only
after the fixed-weight controller passes full-lap regression tests.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import casadi as ca
import numpy as np
from acados_template import AcadosOcp

from leap_c.examples.race_car.bicycle_model import (
    ALAT_MAX_DEFAULT,
    ALONG_MAX_DEFAULT,
    DDELTA_MAX_DEFAULT,
    DDELTA_MIN_DEFAULT,
    DEFAULT_TRACK_FILE,
    DELTA_MAX_DEFAULT,
    DELTA_MIN_DEFAULT,
    DTHROTTLE_MAX_DEFAULT,
    DTHROTTLE_MIN_DEFAULT,
    N_MAX_DEFAULT,
    THROTTLE_MAX_DEFAULT,
    THROTTLE_MIN_DEFAULT,
    build_curvature_spline,
    define_a_long_a_lat_exprs,
)
from leap_c.examples.race_car.mpcc_model_v2 import (
    NU_MPCC_V2,
    NX_MPCC_V2,
    V_THETA_MAX_DEFAULT,
    V_THETA_MIN_DEFAULT,
    contour_lag_errors_v2_frenet,
    define_f_expl_mpcc_v2_frenet,
)
from leap_c.examples.utils.casadi import integrate_erk4

MpccV2NlpSolver = Literal["SQP", "SQP_RTI"]
MpccV2ProgressCost = Literal["stage_velocity_ls", "terminal_theta", "integral_vtheta"]

# Fixed bring-up weights.  These preserve the original stage contour/lag and
# progress-residual interpretation while adapting the input block to direct
# v_theta control.
# A common factor does not change the optimizer, but keeps KKT residuals well
# scaled for HPIPM/acados (the raw upstream weights span roughly eight orders of
# magnitude once terminal and input terms are combined).
COST_SCALE = 1.0e-3
Q_C = COST_SCALE * 10_000.0
Q_L = COST_SCALE * 1_000.0
MU = COST_SCALE * 100.0
R_DER_D = COST_SCALE * 1.0e-3
R_DER_DELTA = COST_SCALE * 5.0e-3
Q_E_C = COST_SCALE * 20_000.0
Q_E_L = COST_SCALE * 2_000.0
V_TARGET_RATIO = 2.0


def export_mpcc_v2_frenet_ocp(
    *,
    track_file: Path = DEFAULT_TRACK_FILE,
    N_horizon: int = 50,
    T_horizon: float = 1.0,
    vehicle_params: dict[str, float] | None = None,
    v_theta_max: float = V_THETA_MAX_DEFAULT,
    nlp_solver: MpccV2NlpSolver = "SQP",
    progress_cost: MpccV2ProgressCost = "integral_vtheta",
) -> AcadosOcp:
    """Build the seven-state, direct-``v_theta`` Frenet OCP."""

    ocp = AcadosOcp()
    ocp.solver_options.N_horizon = N_horizon
    ocp.solver_options.tf = T_horizon
    dt = T_horizon / N_horizon

    ocp.model.name = f"race_car_mpcc_v2_frenet_{progress_cost}"
    ocp.dims.nx = NX_MPCC_V2
    ocp.dims.nu = NU_MPCC_V2
    ocp.model.x = ca.SX.sym("x", NX_MPCC_V2)
    ocp.model.u = ca.SX.sym("u", NU_MPCC_V2)
    ocp.model.p = ca.SX.sym("p", 0)
    # ``AcadosDiffMpcTorch`` always builds a sensitivity solver, which requires
    # at least one global parameter.  This fixed dummy is deliberately absent
    # from the OCP expressions and is not a learnable cost weight.
    ocp.model.p_global = ca.SX.sym("p_global_dummy", 1)
    ocp.p_global_values = np.zeros(1)

    kapparef_s, _pathlength = build_curvature_spline(track_file)
    f_expl = define_f_expl_mpcc_v2_frenet(
        ocp.model.x, ocp.model.u, kapparef_s, vehicle_params
    )
    ocp.model.disc_dyn_expr = integrate_erk4(
        f_expl,
        ocp.model.x,
        ocp.model.u,
        ocp.model.p,
        dt,
        num_substeps=3,
    )

    # Step 3 supports the original running velocity residual for comparison and
    # the corrected terminal-progress objective.  The latter makes the progress
    # reward exactly proportional to distance advanced over the horizon.
    e_c, e_l = contour_lag_errors_v2_frenet(ocp.model.x)
    v_target = V_TARGET_RATIO * v_theta_max
    q_v = MU / v_target
    y_base = ca.vertcat(
        np.sqrt(2.0 * Q_C) * e_c,
        np.sqrt(2.0 * Q_L) * e_l,
        np.sqrt(R_DER_D) * ocp.model.u[0],
        np.sqrt(R_DER_DELTA) * ocp.model.u[1],
    )
    if progress_cost == "stage_velocity_ls":
        y = ca.vertcat(y_base, np.sqrt(q_v) * (ocp.model.u[2] - v_target))
        y_e = ca.vertcat(
            np.sqrt(2.0 * Q_E_C) * e_c,
            np.sqrt(2.0 * Q_E_L) * e_l,
        )
        ocp.cost.cost_type_e = "NONLINEAR_LS"
        ocp.model.cost_y_expr_e = y_e
        ocp.cost.yref_e = np.zeros(2)
        ocp.cost.W_e = np.eye(2)
        ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    elif progress_cost == "terminal_theta":
        y = y_base
        ocp.cost.cost_type_e = "EXTERNAL"
        ocp.model.cost_expr_ext_cost_e = Q_E_C * e_c**2 + Q_E_L * e_l**2 - MU * ocp.model.x[6]
        # The terminal expression is convex quadratic/linear in the Frenet
        # states.  Gauss-Newton deliberately omits the generally indefinite
        # second derivatives of the nonlinear vehicle dynamics, which otherwise
        # make HPIPM terminate with ACADOS_MINSTEP from a feasible iterate.
        ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    elif progress_cost == "integral_vtheta":
        # Since theta_dot=v_theta and theta(0) is fixed, this running
        # objective differs from -MU*theta_N only by a constant.  Distributing
        # its gradient over the controls is substantially better conditioned.
        ocp.cost.cost_type = "EXTERNAL"
        ocp.model.cost_expr_ext_cost = (
            Q_C * e_c**2
            + Q_L * e_l**2
            + 0.5 * R_DER_D * ocp.model.u[0] ** 2
            + 0.5 * R_DER_DELTA * ocp.model.u[1] ** 2
            - MU * ocp.model.u[2]
        )
        y_e = ca.vertcat(
            np.sqrt(2.0 * Q_E_C) * e_c,
            np.sqrt(2.0 * Q_E_L) * e_l,
        )
        ocp.cost.cost_type_e = "NONLINEAR_LS"
        ocp.model.cost_y_expr_e = y_e
        ocp.cost.yref_e = np.zeros(2)
        ocp.cost.W_e = np.eye(2)
        ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    else:
        raise ValueError(f"Unknown progress_cost={progress_cost!r}")

    if progress_cost != "integral_vtheta":
        ocp.cost.cost_type = "NONLINEAR_LS"
        ocp.model.cost_y_expr = y
        ny = int(y.shape[0])
        ocp.cost.yref = np.zeros(ny)
        ocp.cost.W = np.eye(ny)

    x0 = np.array([-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0])
    ocp.constraints.x0 = x0
    ocp.constraints.idxbx_0 = np.arange(NX_MPCC_V2)

    ocp.constraints.lbu = np.array(
        [DTHROTTLE_MIN_DEFAULT, DDELTA_MIN_DEFAULT, V_THETA_MIN_DEFAULT]
    )
    ocp.constraints.ubu = np.array(
        [DTHROTTLE_MAX_DEFAULT, DDELTA_MAX_DEFAULT, v_theta_max]
    )
    ocp.constraints.idxbu = np.arange(NU_MPCC_V2)

    # Non-reversing physical speed.
    ocp.constraints.lbx = np.array([0.0])
    ocp.constraints.ubx = np.array([v_theta_max])
    ocp.constraints.idxbx = np.array([3])

    a_long, a_lat = define_a_long_a_lat_exprs(ocp.model.x[:6], vehicle_params)
    D = ocp.model.x[4]
    delta = ocp.model.x[5]
    ocp.model.con_h_expr = ca.vertcat(a_long, a_lat, e_c, D, delta)
    ocp.constraints.lh = np.array(
        [
            -ALONG_MAX_DEFAULT,
            -ALAT_MAX_DEFAULT,
            -N_MAX_DEFAULT,
            THROTTLE_MIN_DEFAULT,
            DELTA_MIN_DEFAULT,
        ]
    )
    ocp.constraints.uh = np.array(
        [
            ALONG_MAX_DEFAULT,
            ALAT_MAX_DEFAULT,
            N_MAX_DEFAULT,
            THROTTLE_MAX_DEFAULT,
            DELTA_MAX_DEFAULT,
        ]
    )
    nsh = 5
    ocp.constraints.lsh = np.zeros(nsh)
    ocp.constraints.ush = np.zeros(nsh)
    ocp.constraints.idxsh = np.arange(nsh)
    ocp.cost.zl = COST_SCALE * 100.0 * np.ones(nsh)
    ocp.cost.zu = COST_SCALE * 100.0 * np.ones(nsh)
    ocp.cost.Zl = COST_SCALE * np.ones(nsh)
    ocp.cost.Zu = COST_SCALE * np.ones(nsh)

    ocp.solver_options.integrator_type = "DISCRETE"
    ocp.solver_options.nlp_solver_type = nlp_solver
    ocp.solver_options.nlp_solver_max_iter = 200
    ocp.solver_options.nlp_solver_tol_stat = 2.0e-2
    ocp.solver_options.nlp_solver_tol_eq = 1.0e-3
    ocp.solver_options.nlp_solver_tol_ineq = 1.0e-3
    ocp.solver_options.nlp_solver_tol_comp = 1.0e-3
    if nlp_solver == "SQP":
        ocp.solver_options.globalization = "FUNNEL_L1PEN_LINESEARCH"
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.qp_solver_ric_alg = 1
    return ocp

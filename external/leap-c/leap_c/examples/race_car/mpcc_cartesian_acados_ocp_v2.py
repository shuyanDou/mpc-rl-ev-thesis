"""Fixed-weight Cartesian MPCC v2 OCP using corrected path splines."""

from __future__ import annotations

from pathlib import Path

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
    define_a_long_a_lat_exprs,
)
from leap_c.examples.race_car.mpcc_acados_ocp_v2 import (
    COST_SCALE,
    MU,
    Q_C,
    Q_E_C,
    Q_E_L,
    Q_L,
    R_DER_D,
    R_DER_DELTA,
    MpccV2NlpSolver,
)
from leap_c.examples.race_car.mpcc_cartesian_model_v2 import (
    build_cartesian_mpcc_path_splines_v2,
    contour_lag_errors_v2_cartesian,
    define_f_expl_mpcc_v2_cartesian,
    frenet_obs_to_cartesian_mpcc_v2_state,
)
from leap_c.examples.race_car.mpcc_model_v2 import (
    NU_MPCC_V2,
    NX_MPCC_V2,
    V_THETA_MAX_DEFAULT,
    V_THETA_MIN_DEFAULT,
)
from leap_c.examples.utils.casadi import integrate_erk4


def export_mpcc_v2_cartesian_ocp(
    *,
    track_file: Path = DEFAULT_TRACK_FILE,
    N_horizon: int = 50,
    T_horizon: float = 1.0,
    vehicle_params: dict[str, float] | None = None,
    v_theta_max: float = V_THETA_MAX_DEFAULT,
    nlp_solver: MpccV2NlpSolver = "SQP_RTI",
) -> AcadosOcp:
    """Build the corrected Cartesian direct-progress MPCC."""

    ocp = AcadosOcp()
    ocp.solver_options.N_horizon = N_horizon
    ocp.solver_options.tf = T_horizon
    dt = T_horizon / N_horizon
    ocp.model.name = "race_car_mpcc_v2_cartesian_integral_vtheta"
    ocp.dims.nx = NX_MPCC_V2
    ocp.dims.nu = NU_MPCC_V2
    ocp.model.x = ca.SX.sym("x", NX_MPCC_V2)
    ocp.model.u = ca.SX.sym("u", NU_MPCC_V2)
    ocp.model.p = ca.SX.sym("p", 0)
    ocp.model.p_global = ca.SX.sym("p_global_dummy", 1)
    ocp.p_global_values = np.zeros(1)

    geom = build_cartesian_mpcc_path_splines_v2(track_file)
    f_expl = define_f_expl_mpcc_v2_cartesian(
        ocp.model.x, ocp.model.u, vehicle_params
    )
    ocp.model.disc_dyn_expr = integrate_erk4(
        f_expl, ocp.model.x, ocp.model.u, ocp.model.p, dt, num_substeps=3
    )

    e_c, e_l = contour_lag_errors_v2_cartesian(ocp.model.x, geom)
    ocp.cost.cost_type = "EXTERNAL"
    ocp.model.cost_expr_ext_cost = (
        Q_C * e_c**2
        + Q_L * e_l**2
        + 0.5 * R_DER_D * ocp.model.u[0] ** 2
        + 0.5 * R_DER_DELTA * ocp.model.u[1] ** 2
        - MU * ocp.model.u[2]
    )
    stage_residual = ca.vertcat(
        np.sqrt(2.0 * Q_C) * e_c,
        np.sqrt(2.0 * Q_L) * e_l,
        np.sqrt(R_DER_D) * ocp.model.u[0],
        np.sqrt(R_DER_DELTA) * ocp.model.u[1],
    )
    residual_jac = ca.jacobian(
        stage_residual, ca.vertcat(ocp.model.u, ocp.model.x)
    )
    ocp.model.cost_expr_ext_cost_custom_hess = residual_jac.T @ residual_jac
    y_e = ca.vertcat(
        np.sqrt(2.0 * Q_E_C) * e_c,
        np.sqrt(2.0 * Q_E_L) * e_l,
    )
    ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.model.cost_y_expr_e = y_e
    ocp.cost.yref_e = np.zeros(2)
    ocp.cost.W_e = np.eye(2)

    x0 = frenet_obs_to_cartesian_mpcc_v2_state(
        np.array([-2.0, 0.0, 0.0, 0.0, 0.0, 0.0]), geom
    )[0]
    ocp.constraints.x0 = x0
    ocp.constraints.idxbx_0 = np.arange(NX_MPCC_V2)
    ocp.constraints.lbu = np.array(
        [DTHROTTLE_MIN_DEFAULT, DDELTA_MIN_DEFAULT, V_THETA_MIN_DEFAULT]
    )
    ocp.constraints.ubu = np.array(
        [DTHROTTLE_MAX_DEFAULT, DDELTA_MAX_DEFAULT, v_theta_max]
    )
    ocp.constraints.idxbu = np.arange(NU_MPCC_V2)
    ocp.constraints.lbx = np.array([0.0])
    ocp.constraints.ubx = np.array([v_theta_max])
    ocp.constraints.idxbx = np.array([3])

    a_long, a_lat = define_a_long_a_lat_exprs(ocp.model.x[:6], vehicle_params)
    ocp.model.con_h_expr = ca.vertcat(
        a_long, a_lat, e_c, ocp.model.x[4], ocp.model.x[5]
    )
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
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    if nlp_solver == "SQP":
        ocp.solver_options.globalization = "FUNNEL_L1PEN_LINESEARCH"
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.qp_solver_ric_alg = 1
    return ocp

"""SAC-FOP-ready parametric Frenet MPCC v2 OCP."""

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
    build_curvature_spline,
    define_a_long_a_lat_exprs,
)
from leap_c.examples.race_car.mpcc_acados_ocp_v2 import (
    COST_SCALE,
    MpccV2NlpSolver,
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
from leap_c.ocp.acados.parameters import AcadosParameterManager


def export_learnable_mpcc_v2_frenet_ocp(
    param_manager: AcadosParameterManager,
    *,
    track_file: Path = DEFAULT_TRACK_FILE,
    N_horizon: int = 50,
    T_horizon: float = 1.0,
    vehicle_params: dict[str, float] | None = None,
    v_theta_max: float = V_THETA_MAX_DEFAULT,
    nlp_solver: MpccV2NlpSolver = "SQP_RTI",
    as_rti_level: int = 4,
    as_rti_iter: int = 1,
    nlp_solver_tol_stat: float = 2.0e-2,
    nlp_solver_max_iter: int = 200,
    model_name_suffix: str = "",
    nlp_solver_tol_eq: float = 1.0e-3,
    nlp_solver_tol_ineq: float = 1.0e-3,
    nlp_solver_tol_comp: float = 1.0e-3,
    qp_tol: float | None = None,
    tau_min: float | None = None,
    n_slack_l1: float | None = None,
    n_bound: float | None = None,
) -> AcadosOcp:
    """Build the validated OCP with its seven surviving weights parameterised.

    ``model_name_suffix`` distinguishes the generated acados model when the same OCP is
    built with a different learnable/fixed split -- without it two variants would generate
    shared libraries with identical names and could not be loaded in one process.

    ``nlp_solver_tol_eq/ineq/comp`` default to the values this OCP always used (1e-3).
    ``qp_tol`` sets all four HPIPM tolerances (``None`` = acados' own choice, derived from the
    NLP tolerances); ``tau_min`` is HPIPM's smallest barrier parameter (``None`` = acados
    default 0). A positive ``tau_min`` stops the interior point short of the active-set
    boundary, i.e. it returns a smoothed solution map. Callers that change any of these must
    also change ``model_name_suffix`` so different settings never share a generated library.

    ``n_slack_l1`` sets the linear slack weight of the contouring bound ``|e_c| <= N_MAX``
    alone (``None`` = the shared ``COST_SCALE * 100`` of every soft constraint). The other four
    soft constraints and every quadratic slack weight keep their values.

    ``n_bound`` is the MPC's own contouring bound ``|e_c| <= n_bound`` (``None`` = ``N_MAX_DEFAULT``,
    the track half-width 0.12 m). A smaller value tightens the planned path only; the track and
    every evaluation rule are unchanged.
    """

    ocp = AcadosOcp()
    ocp.solver_options.N_horizon = N_horizon
    ocp.solver_options.tf = T_horizon
    param_manager.assign_to_ocp(ocp)
    ocp.model.name = "race_car_mpcc_v2_frenet_learnable" + model_name_suffix
    ocp.dims.nx = NX_MPCC_V2
    ocp.dims.nu = NU_MPCC_V2
    ocp.model.x = ca.SX.sym("x", NX_MPCC_V2)
    ocp.model.u = ca.SX.sym("u", NU_MPCC_V2)

    kappa, _ = build_curvature_spline(track_file)
    f_expl = define_f_expl_mpcc_v2_frenet(
        ocp.model.x, ocp.model.u, kappa, vehicle_params
    )
    ocp.model.disc_dyn_expr = integrate_erk4(
        f_expl,
        ocp.model.x,
        ocp.model.u,
        param_manager.p_full,
        T_horizon / N_horizon,
        num_substeps=3,
    )

    q_c_sqrt = param_manager.get("q_c_sqrt")
    q_l_sqrt = param_manager.get("q_l_sqrt")
    mu = param_manager.get("mu")
    r_diag_sqrt = param_manager.get("r_diag_sqrt")
    q_e_c_sqrt = param_manager.get("q_e_c_sqrt")
    q_e_l_sqrt = param_manager.get("q_e_l_sqrt")
    e_c, e_l = contour_lag_errors_v2_frenet(ocp.model.x)

    ocp.cost.cost_type = "EXTERNAL"
    ocp.model.cost_expr_ext_cost = (
        q_c_sqrt**2 * e_c**2
        + q_l_sqrt**2 * e_l**2
        + 0.5 * (r_diag_sqrt[0] * ocp.model.u[0]) ** 2
        + 0.5 * (r_diag_sqrt[1] * ocp.model.u[1]) ** 2
        - mu * ocp.model.u[2]
    )
    stage_residual = ca.vertcat(
        np.sqrt(2.0) * q_c_sqrt * e_c,
        np.sqrt(2.0) * q_l_sqrt * e_l,
        r_diag_sqrt[0] * ocp.model.u[0],
        r_diag_sqrt[1] * ocp.model.u[1],
    )
    residual_jac = ca.jacobian(
        stage_residual, ca.vertcat(ocp.model.u, ocp.model.x)
    )
    ocp.model.cost_expr_ext_cost_custom_hess = residual_jac.T @ residual_jac
    y_e = ca.vertcat(
        np.sqrt(2.0) * q_e_c_sqrt * e_c,
        np.sqrt(2.0) * q_e_l_sqrt * e_l,
    )
    ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.model.cost_y_expr_e = y_e
    ocp.cost.yref_e = np.zeros(2)
    ocp.cost.W_e = np.eye(2)

    ocp.constraints.x0 = np.array([-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0])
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
    n_max = N_MAX_DEFAULT if n_bound is None else float(n_bound)
    ocp.model.con_h_expr = ca.vertcat(
        a_long, a_lat, e_c, ocp.model.x[4], ocp.model.x[5]
    )
    ocp.constraints.lh = np.array(
        [
            -ALONG_MAX_DEFAULT,
            -ALAT_MAX_DEFAULT,
            -n_max,
            THROTTLE_MIN_DEFAULT,
            DELTA_MIN_DEFAULT,
        ]
    )
    ocp.constraints.uh = np.array(
        [
            ALONG_MAX_DEFAULT,
            ALAT_MAX_DEFAULT,
            n_max,
            THROTTLE_MAX_DEFAULT,
            DELTA_MAX_DEFAULT,
        ]
    )
    nsh = 5
    ocp.constraints.lsh = np.zeros(nsh)
    ocp.constraints.ush = np.zeros(nsh)
    ocp.constraints.idxsh = np.arange(nsh)
    z_lin = COST_SCALE * 100.0 * np.ones(nsh)
    if n_slack_l1 is not None:
        z_lin[2] = float(n_slack_l1)  # con_h_expr entry 2 is e_c (= n)
    ocp.cost.zl = z_lin
    ocp.cost.zu = z_lin.copy()
    ocp.cost.Zl = COST_SCALE * np.ones(nsh)
    ocp.cost.Zu = COST_SCALE * np.ones(nsh)

    ocp.solver_options.integrator_type = "DISCRETE"
    ocp.solver_options.nlp_solver_type = nlp_solver
    if nlp_solver == "SQP_RTI":
        ocp.solver_options.as_rti_level = as_rti_level
        ocp.solver_options.as_rti_iter = as_rti_iter
    ocp.solver_options.nlp_solver_max_iter = nlp_solver_max_iter
    ocp.solver_options.nlp_solver_tol_stat = nlp_solver_tol_stat
    ocp.solver_options.nlp_solver_tol_eq = nlp_solver_tol_eq
    ocp.solver_options.nlp_solver_tol_ineq = nlp_solver_tol_ineq
    ocp.solver_options.nlp_solver_tol_comp = nlp_solver_tol_comp
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    if nlp_solver == "SQP":
        ocp.solver_options.globalization = "FUNNEL_L1PEN_LINESEARCH"
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.qp_solver_ric_alg = 1
    if qp_tol is not None:
        ocp.solver_options.qp_solver_tol_stat = qp_tol
        ocp.solver_options.qp_solver_tol_eq = qp_tol
        ocp.solver_options.qp_solver_tol_ineq = qp_tol
        ocp.solver_options.qp_solver_tol_comp = qp_tol
    if tau_min is not None:
        ocp.solver_options.tau_min = tau_min
    return ocp

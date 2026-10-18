"""The MPCC with the lag weight q_l as its run-time parameter (PROTOCOL.md).

The OCP is ``export_learnable_mpcc_v2_frenet_ocp`` of the vendored leap-c with three changes,
and nothing else:

1. q_l (the weight of (s - theta)^2 in the stage cost) is the only acados p_global, so one
   compiled solver covers the whole sweep; the terminal weight of (s_N - theta_N)^2 is tied to
   it as 2 q_l (platform: 1 and 2).
2. The progress weight mu is a compile-time constant (one solver per mu), stored as
   float32(mu) so that it equals the p_global value the mu-only controller used for the same mu.
   mu = 0 is the stage cost without the progress term.
3. The platform settings of formal/mpcc_track_bound are fixed: linear slack weight 100 on the
   |n| bound, MPC bound 0.10 m, the 'smooth' solver profile, SQP limit 200, exact Hessian.

Every other weight, constraint and solver option is the same expression as in the mu-only
controller (exp12 ExperimentPlanner), so q_l = 1 reproduces that controller's problem; the
reconcile stage of ``sweep.py`` checks this on laps.
"""

from __future__ import annotations

import casadi as ca
import gymnasium as gym
import numpy as np
import torch
from acados_template import AcadosOcp

from formal.common import mpcc as P  # noqa: F401  (puts scripts/exp12 on sys.path)

import common as exp12                                     # scripts/exp12
from leap_c.examples.race_car.bicycle_model import (
    ALAT_MAX_DEFAULT, ALONG_MAX_DEFAULT, DDELTA_MAX_DEFAULT, DDELTA_MIN_DEFAULT,
    DEFAULT_TRACK_FILE, DELTA_MAX_DEFAULT, DELTA_MIN_DEFAULT, DTHROTTLE_MAX_DEFAULT,
    DTHROTTLE_MIN_DEFAULT, THROTTLE_MAX_DEFAULT, THROTTLE_MIN_DEFAULT,
    build_curvature_spline, define_a_long_a_lat_exprs,
)
from leap_c.examples.race_car.mpcc_acados_ocp_v2 import COST_SCALE, Q_C, Q_E_C, Q_L, R_DER_D, R_DER_DELTA
from leap_c.examples.race_car.mpcc_initializer_v2 import FrenetMpccV2FeasibleInitializer
from leap_c.examples.race_car.mpcc_learnable_planner_v2 import (
    LearnableFrenetMpccPlannerV2, LearnableFrenetMpccPlannerV2Config,
)
from leap_c.examples.race_car.mpcc_model_v2 import (
    NU_MPCC_V2, NX_MPCC_V2, V_THETA_MIN_DEFAULT, contour_lag_errors_v2_frenet,
    define_f_expl_mpcc_v2_frenet,
)
from leap_c.examples.race_car.mpcc_warmstart_v2 import FrenetMpccV2HorizonShifter
from leap_c.examples.utils.casadi import integrate_erk4
from leap_c.ocp.acados.parameters import AcadosParameter, AcadosParameterManager
from leap_c.ocp.acados.torch import AcadosDiffMpcTorch
from leap_c.planner import ControllerFromPlanner

from formal.mpcc_track_bound import bound as B

# ---------------------------------------------------------------------------- settings

PLATFORM = "z100_smooth_b0p10"          # formal/mpcc_track_bound's chosen platform
N_SLACK_L1 = 100.0                      # linear slack weight of the |n| bound
N_BOUND = 0.10                          # the MPC's own |n| bound [m]; the track is 0.12
SOLVER_PROFILE = "smooth"
SQP_MAX_ITER = P.SQP_MAX_ITER           # 200
QL_DEFAULT = 1.0                        # the platform's value (COST_SCALE * 1 000)
QL_BOX = (0.01, 20.0)                   # learnable-parameter box; holds the sweep [0.1, 10]
TERMINAL_RATIO = 2.0                    # terminal weight of (s_N - theta_N)^2 = 2 q_l (platform 2 = 2 x 1)
RATE_SCALE = 1.0e4                      # ExperimentPlanner's input-rate scaling
assert Q_L == QL_DEFAULT


def tag(x: float) -> str:
    return f"{x:g}".replace("-", "m").replace(".", "p")


def mu_compiled(mu: float) -> float:
    """The compiled mu: float32(mu), the value the mu-only controller received as p_global."""
    return float(np.float32(mu))


# --------------------------------------------------------------------------------- OCP

def export_lag_ocp(param_manager: AcadosParameterManager, *, mu: float, N_horizon: int,
                   T_horizon: float, tol_stat: float, tol_eq: float, tol_ineq: float,
                   tol_comp: float, qp_tol: float | None, tau_min: float | None,
                   model_name_suffix: str) -> AcadosOcp:
    """``export_learnable_mpcc_v2_frenet_ocp`` with q_l as the parameter and mu compiled in.

    Stage cost  Q_C n^2 + q_l (s-theta)^2 + 0.5 (r_D dD)^2 + 0.5 (r_d d_delta)^2 - mu v_theta
    Terminal    Q_E_C n_N^2 + 2 q_l (s_N - theta_N)^2       (NONLINEAR_LS, W = I)
    Constraints as the platform (n bound N_BOUND, slack weight N_SLACK_L1 on it).
    """
    ocp = AcadosOcp()
    ocp.solver_options.N_horizon = N_horizon
    ocp.solver_options.tf = T_horizon
    param_manager.assign_to_ocp(ocp)
    ocp.model.name = "race_car_mpcc_v2_frenet_ql" + model_name_suffix
    ocp.dims.nx = NX_MPCC_V2
    ocp.dims.nu = NU_MPCC_V2
    ocp.model.x = ca.SX.sym("x", NX_MPCC_V2)
    ocp.model.u = ca.SX.sym("u", NU_MPCC_V2)

    kappa, _ = build_curvature_spline(DEFAULT_TRACK_FILE)
    f_expl = define_f_expl_mpcc_v2_frenet(ocp.model.x, ocp.model.u, kappa, None)
    ocp.model.disc_dyn_expr = integrate_erk4(f_expl, ocp.model.x, ocp.model.u,
                                             param_manager.p_full, T_horizon / N_horizon,
                                             num_substeps=3)

    # The fixed weights are built exactly as the mu-only controller builds them (fixed
    # parameters are numpy constants: sqrt then squared; r scaled by sqrt(rate_scale)).
    q_l = param_manager.get("q_l")
    q_c_sqrt = np.atleast_1d(np.sqrt(Q_C))
    r_diag_sqrt = np.sqrt(np.array([R_DER_D, R_DER_DELTA])) * np.sqrt(RATE_SCALE)
    q_e_c_sqrt = np.atleast_1d(np.sqrt(Q_E_C))
    mu_c = mu_compiled(mu)
    e_c, e_l = contour_lag_errors_v2_frenet(ocp.model.x)

    ocp.cost.cost_type = "EXTERNAL"
    ocp.model.cost_expr_ext_cost = (
        q_c_sqrt**2 * e_c**2
        + q_l * e_l**2
        + 0.5 * (r_diag_sqrt[0] * ocp.model.u[0]) ** 2
        + 0.5 * (r_diag_sqrt[1] * ocp.model.u[1]) ** 2
        - mu_c * ocp.model.u[2]
    )
    # 0.5 * (sqrt(2 * ratio * q_l) * e_l)^2 = ratio * q_l * e_l^2
    ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.model.cost_y_expr_e = ca.vertcat(np.sqrt(2.0) * q_e_c_sqrt * e_c,
                                         ca.sqrt(2.0 * TERMINAL_RATIO * q_l) * e_l)
    ocp.cost.yref_e = np.zeros(2)
    ocp.cost.W_e = np.eye(2)

    ocp.constraints.x0 = np.array([-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.0])
    ocp.constraints.idxbx_0 = np.arange(NX_MPCC_V2)
    v_theta_max = exp12.V_THETA_MAX
    ocp.constraints.lbu = np.array([DTHROTTLE_MIN_DEFAULT, DDELTA_MIN_DEFAULT, V_THETA_MIN_DEFAULT])
    ocp.constraints.ubu = np.array([DTHROTTLE_MAX_DEFAULT, DDELTA_MAX_DEFAULT, v_theta_max])
    ocp.constraints.idxbu = np.arange(NU_MPCC_V2)
    ocp.constraints.lbx = np.array([0.0])
    ocp.constraints.ubx = np.array([v_theta_max])
    ocp.constraints.idxbx = np.array([3])

    a_long, a_lat = define_a_long_a_lat_exprs(ocp.model.x[:6], None)
    ocp.model.con_h_expr = ca.vertcat(a_long, a_lat, e_c, ocp.model.x[4], ocp.model.x[5])
    ocp.constraints.lh = np.array([-ALONG_MAX_DEFAULT, -ALAT_MAX_DEFAULT, -N_BOUND,
                                   THROTTLE_MIN_DEFAULT, DELTA_MIN_DEFAULT])
    ocp.constraints.uh = np.array([ALONG_MAX_DEFAULT, ALAT_MAX_DEFAULT, N_BOUND,
                                   THROTTLE_MAX_DEFAULT, DELTA_MAX_DEFAULT])
    nsh = 5
    ocp.constraints.lsh = np.zeros(nsh)
    ocp.constraints.ush = np.zeros(nsh)
    ocp.constraints.idxsh = np.arange(nsh)
    z_lin = COST_SCALE * 100.0 * np.ones(nsh)
    z_lin[2] = N_SLACK_L1                       # con_h_expr entry 2 is e_c (= n)
    ocp.cost.zl = z_lin
    ocp.cost.zu = z_lin.copy()
    ocp.cost.Zl = COST_SCALE * np.ones(nsh)
    ocp.cost.Zu = COST_SCALE * np.ones(nsh)

    so = ocp.solver_options
    so.integrator_type = "DISCRETE"
    so.nlp_solver_type = "SQP"
    so.nlp_solver_max_iter = SQP_MAX_ITER
    so.nlp_solver_tol_stat = tol_stat
    so.nlp_solver_tol_eq = tol_eq
    so.nlp_solver_tol_ineq = tol_ineq
    so.nlp_solver_tol_comp = tol_comp
    so.globalization = "FUNNEL_L1PEN_LINESEARCH"
    so.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    if qp_tol is not None:
        so.qp_solver_tol_stat = so.qp_solver_tol_eq = qp_tol
        so.qp_solver_tol_ineq = so.qp_solver_tol_comp = qp_tol
    if tau_min is not None:
        so.tau_min = tau_min
    # ExperimentPlanner(exact=True): exact Hessian with PROJECT regularisation
    so.hessian_approx = "EXACT"
    so.regularize_method = "PROJECT"
    so.reg_epsilon = 1e-6
    so.qp_solver_ric_alg = 0
    return ocp


# ----------------------------------------------------------------------------- planner

class LagPlanner(exp12.ExperimentPlanner):
    """exp12's ExperimentPlanner (shifted warm start, ``no_shift``) on the q_l OCP."""

    def __init__(self, mu: float, threads: int = 1) -> None:
        self.warm_start_mode = "shifted"
        self.solver_profile = SOLVER_PROFILE
        prof = exp12.SOLVER_PROFILES[SOLVER_PROFILE]
        n, horizon = exp12.N_HORIZON, exp12.T_HORIZON
        self.cfg = LearnableFrenetMpccPlannerV2Config(
            N_horizon=n, T_horizon=horizon, learnable_weights="mu", mu_bounds=QL_BOX,
            nlp_solver="SQP", num_threads_batch_solver=threads,
            nlp_solver_tol_stat=prof["tol_stat"], nlp_solver_tol_eq=prof["tol_eq"],
            nlp_solver_tol_ineq=prof["tol_ineq"], nlp_solver_tol_comp=prof["tol_comp"],
            qp_tol=prof["qp_tol"], tau_min=prof["tau_min"])
        parameters = [AcadosParameter(
            "q_l", default=np.array([QL_DEFAULT]),
            space=gym.spaces.Box(low=np.array([QL_BOX[0]]), high=np.array([QL_BOX[1]]),
                                 dtype=np.float64),
            interface="learnable", splits="global")]
        pm = AcadosParameterManager(parameters=parameters, N_horizon=n)
        suffix = f"_mu{tag(mu_compiled(mu))}_nz{tag(N_SLACK_L1)}_nb{tag(N_BOUND)}_{SOLVER_PROFILE}_exact"
        ocp = export_lag_ocp(pm, mu=mu, N_horizon=n, T_horizon=horizon, tol_stat=prof["tol_stat"],
                             tol_eq=prof["tol_eq"], tol_ineq=prof["tol_ineq"],
                             tol_comp=prof["tol_comp"], qp_tol=prof["qp_tol"],
                             tau_min=prof["tau_min"], model_name_suffix=suffix)
        self.model_name = ocp.model.name
        self.mu = mu_compiled(mu)
        initializer = FrenetMpccV2FeasibleInitializer(ocp)
        self._horizon_shifter = FrenetMpccV2HorizonShifter(ocp)
        dm = AcadosDiffMpcTorch(ocp, initializer=initializer, num_threads_batch_solver=threads,
                                dtype=torch.float32, verbose=False)
        super(LearnableFrenetMpccPlannerV2, self).__init__(param_manager=pm, diff_mpc=dm)


def make_controller(mu: float, threads: int = 1):
    return ControllerFromPlanner(LagPlanner(mu, threads=threads))


def make_fallback():
    """The platform's fallback, unchanged: the mu-only controller of formal/mpcc_track_bound
    (q_l 1) re-solving at mu 0.10, then the last plan, then the emergency brake."""
    kw = B.controller_kwargs(PLATFORM)
    return exp12.Fallback(kw, exp12.make_env().unwrapped.cfg)


def platform_controller():
    """The mu-only controller of the platform (q_l 1 compiled in), for the reconcile."""
    return exp12.make_controller(**B.controller_kwargs(PLATFORM))


# ------------------------------------------------------------------------------ one lap

def lap_extras(rows: list[dict]) -> dict:
    """Path statistics the sweep reports besides formal/mpcc_track_bound's lap record."""
    s = np.array([r["x0"] for r in rows])
    n = np.array([r["next_x1"] for r in rows])
    v = np.array([r["next_x3"] for r in rows])
    on = s > 0.0
    lap_n = np.abs(n[on]) if on.any() else np.abs(n)
    lap_v = v[on] if on.any() else v
    return dict(
        mean_abs_n_lap=float(lap_n.mean()),
        p90_abs_n_lap=float(np.percentile(lap_n, 90)),
        mean_v_lap=float(lap_v.mean()),
        max_v=float(v.max()),
        max_abs_n_step_end_lap=float(lap_n.max()),
        steps_over_nbound=int(sum(abs(r["next_x1"]) > N_BOUND + 1e-9 for r in rows)),
        max_abs_a_lat_lap=float(max(r["max_abs_a_lat"] for r in rows)),
        a_lat_steps_over=int(sum(r["a_lat_violation"] for r in rows)),
    )


def plan_extras(rows: list[dict]) -> dict:
    """Planned lag and progress over the lap, from exp12's per-step plan diagnostics."""
    on = [r for r in rows if r["x0"] > 0.0] or rows
    lag = np.array([r["max_lag_error"] for r in on])
    return dict(
        mean_plan_max_lag=float(lag.mean()), max_plan_max_lag=float(lag.max()),
        mean_plan_progress_2s=float(np.mean([r["predicted_physical_progress"] for r in on])),
        mean_plan_theta_progress_2s=float(np.mean([r["dt_sum_v_theta_pred"] for r in on])),
        v_theta_saturation_mean=float(np.mean([r["v_theta_saturation_fraction"] for r in on])),
        max_kkt_stat_lap=float(np.nanmax([r["kkt_stat"] for r in rows])),
    )


def drive(controller, fallback, q_l: float, seed: int = P.LINK_START, save_rows: bool = False):
    """One lap at a constant q_l from ``seed`` (0 = the un-jittered start s = -2 m)."""
    env = P.make_start_env(seed)
    result, rows = exp12.rollout(controller, mu=q_l, fallback=fallback, env=env, seed=seed,
                                 diagnostics=True)
    rec = B.lap_record(result, rows, seed)
    # B.lap_record calls the controller parameter "mu"; here it is q_l
    for k in [k for k in rec if k.startswith("mu")]:
        rec.pop(k)
    rec.update(q_l=float(q_l), q_l_float32=float(np.float32(q_l)), **lap_extras(rows), **plan_extras(rows))
    return (rec, rows) if save_rows else rec

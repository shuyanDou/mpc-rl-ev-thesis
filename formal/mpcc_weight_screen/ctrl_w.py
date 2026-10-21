"""The MPCC with all five cost weights as run-time parameters and the linear slack weight z of the
five soft constraints compiled in (PROTOCOL.md).

The OCP is formal/mpcc_contour_weight/qc.py's ``export_qc_ocp`` (the platform of LEDGER §11 once
z = 100) with three changes and nothing else:

1. p_global = (mu, q_c, q_l, k_D, k_delta): mu multiplies v_theta, q_c multiplies n^2 (terminal
   2 q_c), q_l multiplies (s - theta)^2 (terminal 2 q_l), and k_D, k_delta scale the two input-rate
   terms, whose weights are therefore r_D = 0.005 k_D and r_delta = 0.025 k_delta. The multipliers
   keep each fixed term's expression unchanged at its nominal value (a multiplication by 1.0 is
   exact), so the nominal weights repeat the §11 controller's arithmetic;
2. the linear slack weight z of all five soft constraints (a_long, a_lat, |n|, D, delta) is a
   build-time argument (one solver per z); the quadratic slack weight stays 0.001;
3. per control step the lap record also keeps the solver's SQP iterations and time and the
   largest slack of the plan per soft constraint (``drive``).

The fallback is formal/mpcc_mu_qc_map_z100/ctrl.py's: the same platform (same z) at mu 0.10,
q_c 10, then the last plan, then the brake.
"""

from __future__ import annotations

from types import SimpleNamespace

import casadi as ca
import gymnasium as gym
import numpy as np
import torch
from acados_template import AcadosOcp

from formal.common import mpcc as P  # noqa: F401  (puts scripts/exp12 on sys.path)
from formal.mpcc_track_bound import bound as B
from formal.mpcc_contour_weight import qc as Q
from formal.mpcc_mu_qc_map import map as MAP
from formal.mpcc_mu_qc_map_z100 import ctrl as C

import common as exp12                                     # scripts/exp12
from leap_c.examples.race_car.bicycle_model import (
    ALAT_MAX_DEFAULT, ALONG_MAX_DEFAULT, DDELTA_MAX_DEFAULT, DDELTA_MIN_DEFAULT,
    DEFAULT_TRACK_FILE, DELTA_MAX_DEFAULT, DELTA_MIN_DEFAULT, DTHROTTLE_MAX_DEFAULT,
    DTHROTTLE_MIN_DEFAULT, THROTTLE_MAX_DEFAULT, THROTTLE_MIN_DEFAULT,
    build_curvature_spline, define_a_long_a_lat_exprs,
)
from leap_c.examples.race_car.mpcc_acados_ocp_v2 import COST_SCALE, Q_E_L, R_DER_D, R_DER_DELTA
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

# the five weights in p_global order, their nominal values (the §11 platform) and wide boxes
# (a constant-parameter lap never clips to the box; it only has to hold every scanned value)
NAMES = ("mu", "q_c", "q_l", "k_D", "k_delta")
NOMINAL = dict(mu=0.10, q_c=10.0, q_l=1.0, k_D=1.0, k_delta=1.0)
BOXES = dict(mu=(1e-3, 1e2), q_c=(1e-2, 1e3), q_l=(1e-2, 1e2), k_D=(1e-2, 1e2), k_delta=(1e-2, 1e2))
R_D_NOMINAL = 0.5 * R_DER_D * Q.RATE_SCALE                 # 0.005: weight of dD^2 at k_D = 1
R_DELTA_NOMINAL = 0.5 * R_DER_DELTA * Q.RATE_SCALE         # 0.025: weight of d_delta^2 at k_delta = 1
SLACK_L2 = COST_SCALE                                      # 0.001, quadratic slack weight
SOFT_NAMES = C.SOFT_NAMES                                  # a_long, a_lat, n, D, delta
TERMINAL_RATIO = Q.TERMINAL_RATIO                          # terminal weights 2 q_c, 2 q_l


def export_w_ocp(param_manager: AcadosParameterManager, *, z: float, N_horizon: int,
                 T_horizon: float, prof: dict, model_name_suffix: str) -> AcadosOcp:
    """Stage  q_c n^2 + q_l (s-theta)^2 + k_D 0.5 (r_D dD)^2 + k_delta 0.5 (r_d d_delta)^2 - mu v_theta
    terminal 2 q_c n_N^2 + 2 q_l (s_N - theta_N)^2; constraints and solver options as
    qc.export_qc_ocp, linear slack weight z on all five soft constraints."""
    ocp = AcadosOcp()
    ocp.solver_options.N_horizon = N_horizon
    ocp.solver_options.tf = T_horizon
    param_manager.assign_to_ocp(ocp)
    ocp.model.name = "race_car_mpcc_v2_frenet_w5" + model_name_suffix
    ocp.dims.nx = NX_MPCC_V2
    ocp.dims.nu = NU_MPCC_V2
    ocp.model.x = ca.SX.sym("x", NX_MPCC_V2)
    ocp.model.u = ca.SX.sym("u", NU_MPCC_V2)

    kappa, _ = build_curvature_spline(DEFAULT_TRACK_FILE)
    f_expl = define_f_expl_mpcc_v2_frenet(ocp.model.x, ocp.model.u, kappa, None)
    ocp.model.disc_dyn_expr = integrate_erk4(f_expl, ocp.model.x, ocp.model.u,
                                             param_manager.p_full, T_horizon / N_horizon,
                                             num_substeps=3)

    mu, q_c, q_l, k_d, k_delta = (param_manager.get(k) for k in NAMES)
    # the fixed parts are qc.py's numpy constants, unchanged
    r_diag_sqrt = np.sqrt(np.array([R_DER_D, R_DER_DELTA])) * np.sqrt(Q.RATE_SCALE)
    q_e_l_sqrt = np.atleast_1d(np.sqrt(Q_E_L))
    e_c, e_l = contour_lag_errors_v2_frenet(ocp.model.x)

    ocp.cost.cost_type = "EXTERNAL"
    ocp.model.cost_expr_ext_cost = (
        q_c * e_c**2
        + q_l * e_l**2
        + k_d * (0.5 * (r_diag_sqrt[0] * ocp.model.u[0]) ** 2)
        + k_delta * (0.5 * (r_diag_sqrt[1] * ocp.model.u[1]) ** 2)
        - mu * ocp.model.u[2]
    )
    # 0.5 * (sqrt(2 * ratio * q_c) * n)^2 = ratio * q_c * n^2;
    # 0.5 * (sqrt(2) sqrt(Q_E_L) sqrt(q_l) e_l)^2 = Q_E_L q_l e_l^2 = 2 q_l e_l^2 (qc.py's term at q_l = 1)
    ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.model.cost_y_expr_e = ca.vertcat(ca.sqrt(2.0 * TERMINAL_RATIO * q_c) * e_c,
                                         np.sqrt(2.0) * q_e_l_sqrt * ca.sqrt(q_l) * e_l)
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
    ocp.constraints.lh = np.array([-ALONG_MAX_DEFAULT, -ALAT_MAX_DEFAULT, -Q.N_BOUND,
                                   THROTTLE_MIN_DEFAULT, DELTA_MIN_DEFAULT])
    ocp.constraints.uh = np.array([ALONG_MAX_DEFAULT, ALAT_MAX_DEFAULT, Q.N_BOUND,
                                   THROTTLE_MAX_DEFAULT, DELTA_MAX_DEFAULT])
    nsh = len(SOFT_NAMES)
    ocp.constraints.lsh = np.zeros(nsh)
    ocp.constraints.ush = np.zeros(nsh)
    ocp.constraints.idxsh = np.arange(nsh)
    ocp.cost.zl = float(z) * np.ones(nsh)
    ocp.cost.zu = float(z) * np.ones(nsh)
    ocp.cost.Zl = SLACK_L2 * np.ones(nsh)
    ocp.cost.Zu = SLACK_L2 * np.ones(nsh)

    so = ocp.solver_options
    so.integrator_type = "DISCRETE"
    so.nlp_solver_type = "SQP"
    so.nlp_solver_max_iter = Q.SQP_MAX_ITER
    so.nlp_solver_tol_stat = prof["tol_stat"]
    so.nlp_solver_tol_eq = prof["tol_eq"]
    so.nlp_solver_tol_ineq = prof["tol_ineq"]
    so.nlp_solver_tol_comp = prof["tol_comp"]
    so.globalization = "FUNNEL_L1PEN_LINESEARCH"
    so.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    if prof["qp_tol"] is not None:
        so.qp_solver_tol_stat = so.qp_solver_tol_eq = prof["qp_tol"]
        so.qp_solver_tol_ineq = so.qp_solver_tol_comp = prof["qp_tol"]
    if prof["tau_min"] is not None:
        so.tau_min = prof["tau_min"]
    so.hessian_approx = "EXACT"
    so.regularize_method = "PROJECT"
    so.reg_epsilon = 1e-6
    so.qp_solver_ric_alg = 0
    return ocp


def _box(lo, hi):
    return gym.spaces.Box(low=np.array([lo]), high=np.array([hi]), dtype=np.float64)


class W5Planner(exp12.ExperimentPlanner):
    """exp12's ExperimentPlanner (shifted warm start, ``no_shift``) on the five-weight OCP."""

    def __init__(self, z: float, threads: int = 1) -> None:
        self.warm_start_mode = "shifted"
        self.solver_profile = Q.SOLVER_PROFILE
        prof = exp12.SOLVER_PROFILES[Q.SOLVER_PROFILE]
        n, horizon = exp12.N_HORIZON, exp12.T_HORIZON
        self.cfg = LearnableFrenetMpccPlannerV2Config(
            N_horizon=n, T_horizon=horizon, learnable_weights="mu", mu_bounds=BOXES["mu"],
            nlp_solver="SQP", num_threads_batch_solver=threads,
            nlp_solver_tol_stat=prof["tol_stat"], nlp_solver_tol_eq=prof["tol_eq"],
            nlp_solver_tol_ineq=prof["tol_ineq"], nlp_solver_tol_comp=prof["tol_comp"],
            qp_tol=prof["qp_tol"], tau_min=prof["tau_min"])
        parameters = [AcadosParameter(k, default=np.array([NOMINAL[k]]), space=_box(*BOXES[k]),
                                      interface="learnable", splits="global") for k in NAMES]
        pm = AcadosParameterManager(parameters=parameters, N_horizon=n)
        suffix = f"_nb{Q.tag(Q.N_BOUND)}_{Q.SOLVER_PROFILE}_zall{Q.tag(z)}_exact"
        ocp = export_w_ocp(pm, z=z, N_horizon=n, T_horizon=horizon, prof=prof,
                           model_name_suffix=suffix)
        self.z = float(z)
        self.model_name = ocp.model.name
        initializer = FrenetMpccV2FeasibleInitializer(ocp)
        self._horizon_shifter = FrenetMpccV2HorizonShifter(ocp)
        dm = AcadosDiffMpcTorch(ocp, initializer=initializer, num_threads_batch_solver=threads,
                                dtype=torch.float32, verbose=False)
        super(LearnableFrenetMpccPlannerV2, self).__init__(param_manager=pm, diff_mpc=dm)


def make_controller(z: float, threads: int = 1):
    return ControllerFromPlanner(W5Planner(z, threads=threads))


def make_fallback(z: float):
    """ctrl.py's fallback on the same z: level 1 re-solves at (mu 0.10, q_c 10)."""
    return C.make_fallback(float(z))


def weights(**changes) -> dict:
    """The nominal weights with ``changes`` applied (unknown names are an error)."""
    bad = set(changes) - set(NAMES)
    if bad:
        raise KeyError(f"unknown weights {sorted(bad)}")
    w = dict(NOMINAL)
    w.update({k: float(v) for k, v in changes.items()})
    return w


def param_tensor(w: dict) -> torch.Tensor:
    return torch.tensor([[w[k] for k in NAMES]], dtype=torch.float32)


# ------------------------------------------------------------------------------ one lap

def _solver(controller):
    planner = controller.planner if hasattr(controller, "planner") else controller
    return planner.diff_mpc.diff_mpc_fun.forward_batch_solver.ocp_solvers[0]


class _Constant:
    """A constant-parameter 'policy' for exp12.rollout that also records, per control step, the
    primary solve's SQP iterations and time and the plan's largest slack per soft constraint.
    rollout logs ``param.item()``, so ``param`` is mu alone; the full vector is ``self.p``."""

    def __init__(self, controller, w: dict) -> None:
        self.controller, self.p = controller, param_tensor(w)
        self.sqp_iter: list[int] = []
        self.time_tot: list[float] = []
        self.slack: list[list[float]] = []

    def __call__(self, ob, ctx, deterministic=True):
        ctx_, action = self.controller(ob, self.p, ctx=ctx)
        s = _solver(self.controller)
        try:
            self.sqp_iter.append(int(s.get_stats("sqp_iter")))
            self.time_tot.append(float(s.get_stats("time_tot")))
        except Exception:
            self.sqp_iter.append(-1)
            self.time_tot.append(float("nan"))
        try:   # stages 1..N-1 carry the soft path constraints (none at 0 and N)
            n_stage = int(s.N)
            sl = np.array([s.get(k, "sl") for k in range(1, n_stage)])
            su = np.array([s.get(k, "su") for k in range(1, n_stage)])
            self.slack.append([float(v) for v in np.maximum(sl, su).max(axis=0)])
        except Exception:
            self.slack.append([float("nan")] * len(SOFT_NAMES))
        return SimpleNamespace(ctx=ctx_, action=action, param=self.p[:, :1])


def drive(controller, fallback, w: dict, seed: int) -> dict:
    """One lap at the constant weights ``w`` from ``seed`` (formal/mpcc_mu_qc_map's starts:
    0 = the un-jittered start, any other seed n ~ U[-0.02, 0.02] m)."""
    pol = _Constant(controller, w)
    env = MAP.make_env(seed)
    result, rows = exp12.rollout(controller, policy=pol, fallback=fallback, env=env, seed=seed,
                                 diagnostics=True)
    rec = B.lap_record(result, rows, seed)
    for k in [k for k in rec if k.startswith("mu")]:          # rollout's "mu" = the weight mu here
        rec.pop(k)
    node = np.abs([C.a_lat_of([r[f"next_x{i}"] for i in range(6)]) for r in rows])
    slack = np.array(pol.slack)
    it = np.array(pol.sqp_iter)
    tt = np.array(pol.time_tot)
    rec.update(
        weights={k: float(np.float32(w[k])) for k in NAMES},
        n0=float(rows[0]["x1"]), alpha0=float(rows[0]["x2"]),
        max_abs_a_lat_node=float(node.max()), a_lat_node_over=int((node > 4.0 + 1e-9).sum()),
        max_abs_n_node=float(max(abs(r["next_x1"]) for r in rows)),
        max_abs_a_long_lap=float(max(r["max_abs_a_long"] for r in rows)),
        saturation_steps=int(result.get("saturation_steps", 0)),
        fallback_levels=[str(r["fallback_type"]) for r in rows if r.get("fallback_used")],
        sqp_iter_mean=float(it[it >= 0].mean()) if (it >= 0).any() else None,
        sqp_iter_max=int(it.max()), solve_ms_mean=float(1000 * np.nanmean(tt)),
        solve_ms_max=float(1000 * np.nanmax(tt)),
        plan_max_slack={name: float(np.nanmax(slack[:, i])) for i, name in enumerate(SOFT_NAMES)},
        plan_slack_steps={name: int((slack[:, i] > 1e-3).sum()) for i, name in enumerate(SOFT_NAMES)},
        **Q.lap_extras(rows), **Q.plan_extras(rows))
    return rec

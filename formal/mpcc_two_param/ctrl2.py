"""The MPCC with (ln mu, ln q_c) as its learnable parameters, on the all-100 slack platform
(PROTOCOL.md).

The OCP is formal/mpcc_contour_weight/qc.py's ``export_qc_ocp`` with two changes:

1. both weights are acados p_global parameters, in log coordinates: mu = exp(p[0]) multiplies
   v_theta in the stage cost, q_c = exp(p[1]) multiplies n^2 (terminal weight 2 q_c);
2. the linear slack weights of all five soft constraints are 100, as formal/mpcc_mu_qc_map_z100.

Box: mu in [0.08, 2.0] (the map's grid started at 0.10; 0.08 keeps the anchor strictly inside),
q_c in [1, 30]; default (0.10, 10). Every
other weight, constraint, solver option, the plant, the fallback structure and the lap rules are
those of formal/mpcc_mu_qc_map_z100.

Also here: the 2-D version of exp12's actor alignment, a fallback whose level-1 re-solve uses the
default pair, and the lap driver for a policy that outputs both parameters (exp12's rollout logs
``result.param.item()``, so the policy is wrapped and the full parameters are kept aside).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import casadi as ca
import gymnasium as gym
import numpy as np
import torch
from acados_template import AcadosOcp

from formal.common import mpcc as P
from formal.mpcc_track_bound import bound as B
from formal.mpcc_contour_weight import qc as Q
from formal.mpcc_mu_qc_map import map as MAP

import common as exp12                                     # scripts/exp12
from leap_c.examples.race_car.bicycle_model import (
    ALAT_MAX_DEFAULT, ALONG_MAX_DEFAULT, DDELTA_MAX_DEFAULT, DDELTA_MIN_DEFAULT,
    DEFAULT_TRACK_FILE, DELTA_MAX_DEFAULT, DELTA_MIN_DEFAULT, DTHROTTLE_MAX_DEFAULT,
    DTHROTTLE_MIN_DEFAULT, THROTTLE_MAX_DEFAULT, THROTTLE_MIN_DEFAULT,
    build_curvature_spline, define_a_long_a_lat_exprs,
)
from leap_c.examples.race_car.mpcc_acados_ocp_v2 import COST_SCALE, Q_E_L, Q_L, R_DER_D, R_DER_DELTA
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

SLACK_L1 = 100.0
# mu's lower end is 0.08 (the map started at 0.10): the anchor 0.10 must lie strictly inside the box,
# because the actor's tanh squash puts the box ends at z = +-1 and the alignment takes atanh of the anchor
MU_RANGE, QC_RANGE = (0.08, 2.0), (1.0, 30.0)
MU_DEFAULT, QC_DEFAULT = 0.10, 10.0
LN_MU_BOX = (math.log(MU_RANGE[0]), math.log(MU_RANGE[1]))
LN_QC_BOX = (math.log(QC_RANGE[0]), math.log(QC_RANGE[1]))
DEFAULT = (math.log(MU_DEFAULT), math.log(QC_DEFAULT))
TERMINAL_RATIO = Q.TERMINAL_RATIO                          # terminal n^2 weight = 2 q_c


def export_two_ocp(param_manager: AcadosParameterManager, *, N_horizon: int, T_horizon: float,
                   prof: dict, model_name_suffix: str) -> AcadosOcp:
    """Stage  q_c n^2 + Q_L (s-theta)^2 + 0.5 (r_D dD)^2 + 0.5 (r_d d_delta)^2 - mu v_theta,
    terminal 2 q_c n_N^2 + Q_E_L (s_N - theta_N)^2, mu = exp(ln_mu), q_c = exp(ln_q_c);
    constraints and solver options as qc.export_qc_ocp, all linear slack weights SLACK_L1."""
    ocp = AcadosOcp()
    ocp.solver_options.N_horizon = N_horizon
    ocp.solver_options.tf = T_horizon
    param_manager.assign_to_ocp(ocp)
    ocp.model.name = "race_car_mpcc_v2_frenet_two" + model_name_suffix
    ocp.dims.nx = NX_MPCC_V2
    ocp.dims.nu = NU_MPCC_V2
    ocp.model.x = ca.SX.sym("x", NX_MPCC_V2)
    ocp.model.u = ca.SX.sym("u", NU_MPCC_V2)

    kappa, _ = build_curvature_spline(DEFAULT_TRACK_FILE)
    f_expl = define_f_expl_mpcc_v2_frenet(ocp.model.x, ocp.model.u, kappa, None)
    ocp.model.disc_dyn_expr = integrate_erk4(f_expl, ocp.model.x, ocp.model.u,
                                             param_manager.p_full, T_horizon / N_horizon,
                                             num_substeps=3)

    mu = ca.exp(param_manager.get("ln_mu"))
    q_c = ca.exp(param_manager.get("ln_q_c"))
    q_l_sqrt = np.atleast_1d(np.sqrt(Q_L))
    r_diag_sqrt = np.sqrt(np.array([R_DER_D, R_DER_DELTA])) * np.sqrt(Q.RATE_SCALE)
    q_e_l_sqrt = np.atleast_1d(np.sqrt(Q_E_L))
    e_c, e_l = contour_lag_errors_v2_frenet(ocp.model.x)

    ocp.cost.cost_type = "EXTERNAL"
    ocp.model.cost_expr_ext_cost = (
        q_c * e_c**2
        + q_l_sqrt**2 * e_l**2
        + 0.5 * (r_diag_sqrt[0] * ocp.model.u[0]) ** 2
        + 0.5 * (r_diag_sqrt[1] * ocp.model.u[1]) ** 2
        - mu * ocp.model.u[2]
    )
    ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.model.cost_y_expr_e = ca.vertcat(ca.sqrt(2.0 * TERMINAL_RATIO * q_c) * e_c,
                                         np.sqrt(2.0) * q_e_l_sqrt * e_l)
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
    nsh = 5
    ocp.constraints.lsh = np.zeros(nsh)
    ocp.constraints.ush = np.zeros(nsh)
    ocp.constraints.idxsh = np.arange(nsh)
    ocp.cost.zl = SLACK_L1 * np.ones(nsh)
    ocp.cost.zu = SLACK_L1 * np.ones(nsh)
    ocp.cost.Zl = COST_SCALE * np.ones(nsh)
    ocp.cost.Zu = COST_SCALE * np.ones(nsh)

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


class TwoPlanner(exp12.ExperimentPlanner):
    """exp12's ExperimentPlanner (shifted warm start, ``no_shift``) on the two-parameter OCP."""

    def __init__(self, threads: int = 1) -> None:
        self.warm_start_mode = "shifted"
        self.solver_profile = Q.SOLVER_PROFILE
        prof = exp12.SOLVER_PROFILES[Q.SOLVER_PROFILE]
        n, horizon = exp12.N_HORIZON, exp12.T_HORIZON
        self.cfg = LearnableFrenetMpccPlannerV2Config(
            N_horizon=n, T_horizon=horizon, learnable_weights="mu", mu_bounds=LN_MU_BOX,
            nlp_solver="SQP", num_threads_batch_solver=threads,
            nlp_solver_tol_stat=prof["tol_stat"], nlp_solver_tol_eq=prof["tol_eq"],
            nlp_solver_tol_ineq=prof["tol_ineq"], nlp_solver_tol_comp=prof["tol_comp"],
            qp_tol=prof["qp_tol"], tau_min=prof["tau_min"])
        parameters = [
            AcadosParameter("ln_mu", default=np.array([DEFAULT[0]]), space=_box(*LN_MU_BOX),
                            interface="learnable", splits="global"),
            AcadosParameter("ln_q_c", default=np.array([DEFAULT[1]]), space=_box(*LN_QC_BOX),
                            interface="learnable", splits="global"),
        ]
        pm = AcadosParameterManager(parameters=parameters, N_horizon=n)
        suffix = f"_nb{Q.tag(Q.N_BOUND)}_{Q.SOLVER_PROFILE}_zall{Q.tag(SLACK_L1)}_exact"
        ocp = export_two_ocp(pm, N_horizon=n, T_horizon=horizon, prof=prof, model_name_suffix=suffix)
        self.model_name = ocp.model.name
        initializer = FrenetMpccV2FeasibleInitializer(ocp)
        self._horizon_shifter = FrenetMpccV2HorizonShifter(ocp)
        dm = AcadosDiffMpcTorch(ocp, initializer=initializer, num_threads_batch_solver=threads,
                                dtype=torch.float32, verbose=False)
        super(LearnableFrenetMpccPlannerV2, self).__init__(param_manager=pm, diff_mpc=dm)


def make_controller(threads: int = 1):
    return ControllerFromPlanner(TwoPlanner(threads=threads))


def param_tensor(ln_mu: float, ln_q_c: float) -> torch.Tensor:
    return torch.tensor([[ln_mu, ln_q_c]], dtype=torch.float32)


# ------------------------------------------------------------------------------ fallback

class _FixedParam:
    """Calls the wrapped controller with a fixed parameter, whatever parameter it is given."""

    def __init__(self, controller, param: torch.Tensor) -> None:
        self.controller, self.param = controller, param

    def __call__(self, obs, param=None, ctx=None):
        return self.controller(obs, self.param.expand(obs.shape[0], -1), ctx=ctx)


class Fallback2(exp12.Fallback):
    """exp12's layered fallback; level 1 re-solves at the default pair (mu 0.10, q_c 10)."""

    def __init__(self) -> None:
        super().__init__(dict(n=exp12.N_HORIZON), exp12.make_env().unwrapped.cfg, default_mu=0.0)

    @property
    def controller(self):
        if self._controller is None:
            self._controller = _FixedParam(make_controller(threads=1), param_tensor(*DEFAULT))
        return self._controller


# ------------------------------------------------------------------------- actor init

def align_actor(pi, anchor=DEFAULT, log_std_init: float = exp12.ACTOR_LOG_STD_INIT) -> dict:
    """exp12.align_actor_to_anchor for two parameters: the deterministic policy emits exactly
    ``anchor`` in every state (zeroed output layer, anchor in the bias; log-std rows equal)."""
    d = pi.param_distribution
    k = d.loc.numel()
    a = torch.as_tensor(anchor, dtype=d.loc.dtype, device=d.loc.device).reshape(-1)
    assert a.numel() == k, (a, k)
    lo, hi = (d.loc - d.scale), (d.loc + d.scale)
    if not bool(((lo <= a) & (a <= hi)).all()):
        raise ValueError(f"anchor {a.tolist()} outside the box [{lo.tolist()}, {hi.tolist()}]")
    z = (a - d.loc) / (d.scale * (1.0 - 2.0 * d.padding))
    if not bool((z.abs() < 1.0).all()):
        raise ValueError(f"anchor {a.tolist()} is on or beyond the padded box edge (z = {z.tolist()})")
    desired = torch.atanh(z)
    bias_mean = desired - d.inverse(a.reshape(1, -1)).reshape(-1) if pi.residual else desired
    with torch.no_grad():
        last = exp12.actor_last_linear(pi)
        if last is None:
            pi.mlp.param[:k] = bias_mean
            pi.mlp.param[k:] = float(log_std_init)
            mode = "global_param"
        else:
            if last.out_features != 2 * k:
                raise ValueError(f"expected [mean x{k}, log_std x{k}] output, got {last.out_features}")
            last.weight.zero_()
            last.bias[:k] = bias_mean
            last.bias[k:] = float(log_std_init)
            mode = "mlp_output_layer_zeroed"
    return dict(mode=mode, anchor=[float(x) for x in a], residual=bool(pi.residual),
                mean_bias=[float(x) for x in bias_mean], log_std_init=float(log_std_init),
                box_lo=[float(x) for x in lo], box_hi=[float(x) for x in hi])


# ------------------------------------------------------------------------------ one lap

class _Recorder:
    """Wraps a leap-c actor (or a constant pair) for exp12.rollout: returns the first parameter as
    ``param`` (rollout logs it with ``.item()``) and keeps both parameters of every step."""

    def __init__(self, pi=None, const=None, controller=None) -> None:
        self.pi, self.const, self.controller = pi, const, controller
        self.params: list[tuple[float, float]] = []

    def __call__(self, ob, ctx, deterministic=True):
        if self.pi is not None:
            out = self.pi(ob, ctx, deterministic=deterministic)
            ctx_, action, p = out.ctx, out.action, out.param
        else:
            p = param_tensor(*self.const)
            ctx_, action = self.controller(ob, p, ctx=ctx)
        self.params.append(tuple(float(x) for x in p.reshape(-1)[:2]))
        return SimpleNamespace(ctx=ctx_, action=action, param=p.reshape(-1)[:1])


def make_start_env(seed: int):
    """formal/mpcc_mu_qc_map's starts: seed 0 un-jittered, others n ~ U[-0.02, 0.02] only."""
    return MAP.make_env(seed)


def drive(controller, fallback, seed: int, pi=None, const=None, keep_profile: bool = True) -> dict:
    """One lap from ``seed`` with an actor ``pi`` (deterministic) or a constant (ln_mu, ln_q_c)."""
    rec_ = _Recorder(pi=pi, const=const, controller=controller)
    env = make_start_env(seed)
    result, rows = exp12.rollout(controller, policy=rec_, fallback=fallback, env=env, seed=seed,
                                 diagnostics=False)
    rec = B.lap_record(result, rows, seed)
    for k in [k for k in rec if k.startswith("mu")]:          # rollout's "mu" is ln_mu here
        rec.pop(k)
    s = np.array([r["x0"] for r in rows])
    lm = np.array([p[0] for p in rec_.params])
    lq = np.array([p[1] for p in rec_.params])
    on = s > 0.0
    lm_l, lq_l = (lm[on], lq[on]) if on.any() else (lm, lq)
    rec.update(
        n0=float(rows[0]["x1"]), alpha0=float(rows[0]["x2"]),
        ln_mu_mean=float(lm_l.mean()), ln_qc_mean=float(lq_l.mean()),
        ln_mu_p10=float(np.percentile(lm_l, 10)), ln_mu_p90=float(np.percentile(lm_l, 90)),
        ln_qc_p10=float(np.percentile(lq_l, 10)), ln_qc_p90=float(np.percentile(lq_l, 90)),
        mu_geo_mean=float(np.exp(lm_l.mean())), qc_geo_mean=float(np.exp(lq_l.mean())),
        max_abs_a_lat_lap=float(max(r["max_abs_a_lat"] for r in rows)),
        fallback_levels=[str(r["fallback_type"]) for r in rows if r.get("fallback_used")])
    rec["ln_mu_spread"] = rec["ln_mu_p90"] - rec["ln_mu_p10"]
    rec["ln_qc_spread"] = rec["ln_qc_p90"] - rec["ln_qc_p10"]
    if keep_profile:
        rec["profile"] = dict(s=[round(float(x), 4) for x in s],
                              ln_mu=[round(float(x), 5) for x in lm], ln_q_c=[round(float(x), 5) for x in lq])
    return rec

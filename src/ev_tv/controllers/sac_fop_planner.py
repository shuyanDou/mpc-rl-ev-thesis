"""Learnable, differentiable Frenet progress-MPC for SAC-FOP (MPC+RL).

This is the RL-ready twin of :mod:`ev_tv.controllers.frenet_mpc`. The pure-MPC
:class:`~ev_tv.controllers.frenet_mpc.FrenetMPCController` solves a *fixed*-cost
OCP with a plain ``AcadosOcpSolver``; SAC-FOP instead needs

  1. the cost weights exposed as **learnable parameters** (so a policy can pick
     them per observation), declared via leap-c's ``AcadosParameterManager``;
  2. a **differentiable** solver (``AcadosDiffMpcTorch``) that returns the
     action-vs-parameter Jacobian ``du0/dp`` for back-propagation.

The OCP itself (dynamics, constraints, NONLINEAR_LS structure, time-scaling) is
identical to :func:`ev_tv.controllers.frenet_mpc.export_frenet_ocp` — only the
numeric cost diagonals become symbolic ``q_diag_sqrt`` / ``r_diag_sqrt`` /
``q_e_diag_sqrt`` parameters, and the per-stage ``s_ref`` carrot becomes a
non-learnable parameter written in :meth:`FrenetSacFopPlanner.forward` (instead
of via ``cost_set`` at solve time). This mirrors the leap-c race_car planner
(PR #295 / #301): ``acados_ocp.py::export_parametric_ocp`` + ``planner.py``.

The dynamics (``define_f_expl_expr``) and accelerations
(``define_a_long_a_lat_exprs``) are reused unchanged, so the prediction model
stays aligned with the env plant in :mod:`ev_tv.envs.circle_env`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import casadi as ca
import gymnasium as gym
import numpy as np
import torch
from acados_template import AcadosOcp

from leap_c.examples.utils.casadi import integrate_erk4
from leap_c.ocp.acados.parameters import AcadosParameter, AcadosParameterManager
from leap_c.ocp.acados.planner import AcadosPlanner
from leap_c.ocp.acados.torch import AcadosDiffMpcCtx, AcadosDiffMpcTorch
from leap_c.planner import ControllerFromPlanner

from ev_tv.controllers.frenet_mpc import (
    SLACK_LINEAR_DEFAULT,
    SLACK_QUADRATIC_DEFAULT,
    mode_weights,
)
from ev_tv.vehicle.frenet_kinematic import (
    N_CONTROL,
    N_STATE,
    define_a_long_a_lat_exprs,
    define_f_expl_expr,
)
from ev_tv.vehicle.params import FrenetKinematicParams


def create_frenet_sac_fop_params(
    mode: str = "fast",
    *,
    N_horizon: int = 50,
    T_horizon: float = 2.0,
    param_range: float = 0.1,
) -> list[AcadosParameter]:
    """Declare the learnable cost weights + the non-learnable ``s_ref`` parameter.

    The logical diagonals come from the same cost presets as the pure MPC
    (:func:`ev_tv.controllers.frenet_mpc.mode_weights`). As in race_car, the
    ``W = (N/T) blkdiag(Q, R)`` / ``W_e = Qe / (N/T)`` time-scaling is baked into
    the parameter *defaults* (we store the diagonal square roots), so the
    realized weights match the pure-MPC controller exactly.

    Each learnable weight is given a box of ``default * (1 ± param_range)`` — the
    squashed-gaussian SAC-FOP actor samples cost weights inside this box.

    Args:
        mode: Cost preset ("fast" or "centerline"); sets the box centers.
        N_horizon: MPC shooting intervals.
        T_horizon: Horizon duration [s] (used only for the time-scaling).
        param_range: Half-width of the learnable box as a fraction of the default.

    Returns:
        The list of :class:`AcadosParameter` for the OCP.
    """
    q_diag, r_diag, qe_diag = mode_weights(mode)
    unscale = N_horizon / T_horizon
    q_sqrt = np.sqrt(q_diag * unscale)
    r_sqrt = np.sqrt(r_diag * unscale)
    qe_sqrt = np.sqrt(qe_diag / unscale)

    def _box(default: np.ndarray) -> gym.spaces.Box:
        return gym.spaces.Box(
            low=default * (1.0 - param_range),
            high=default * (1.0 + param_range),
            dtype=np.float64,
        )

    return [
        AcadosParameter("q_diag_sqrt", default=q_sqrt, space=_box(q_sqrt), interface="learnable"),
        AcadosParameter("r_diag_sqrt", default=r_sqrt, space=_box(r_sqrt), interface="learnable"),
        AcadosParameter(
            "q_e_diag_sqrt", default=qe_sqrt, space=_box(qe_sqrt), interface="learnable"
        ),
        AcadosParameter("s_ref", default=np.array([0.0]), interface="non-learnable"),
    ]


def export_parametric_frenet_ocp(
    param_manager: AcadosParameterManager,
    params: FrenetKinematicParams,
    track,
    *,
    N_horizon: int = 50,
    T_horizon: float = 2.0,
    slack_linear: float = SLACK_LINEAR_DEFAULT,
    slack_quadratic: float = SLACK_QUADRATIC_DEFAULT,
    solver_type: str = "SQP_RTI",
    levenberg_marquardt: float = 1e-2,
    nlp_solver_max_iter: int = 100,
    name: str = "frenet_sac_fop",
) -> AcadosOcp:
    """Build the parametric (learnable-cost) AcadosOcp for SAC-FOP.

    Same problem as :func:`ev_tv.controllers.frenet_mpc.export_frenet_ocp` but
    with symbolic cost ``W`` from ``param_manager`` and a non-learnable ``s_ref``.
    """
    ocp = AcadosOcp()
    ocp.solver_options.N_horizon = N_horizon
    ocp.solver_options.tf = T_horizon
    dt = T_horizon / N_horizon

    # Wire the learnable (p_global) and non-learnable (p) parameters into the OCP.
    param_manager.assign_to_ocp(ocp)

    # ---- model ----
    ocp.model.name = name
    x = ca.SX.sym("x", N_STATE)
    u = ca.SX.sym("u", N_CONTROL)
    ocp.model.x = x
    ocp.model.u = u

    kappa_fn = track.curvature_casadi()
    f_expl = define_f_expl_expr(x, u, kappa_fn, params)
    # The dynamics do not depend on p, but leap-c's integrator threads p_full so
    # acados registers the parameters used by the cost.
    ocp.model.disc_dyn_expr = integrate_erk4(
        f_expl, x, u, param_manager.p_full, dt, num_substeps=3
    )

    # ---- cost (NONLINEAR_LS, Gauss-Newton), learnable diagonal W ----
    s_ref = param_manager.get("s_ref")
    q_diag_sqrt = param_manager.get("q_diag_sqrt")
    r_diag_sqrt = param_manager.get("r_diag_sqrt")
    q_e_diag_sqrt = param_manager.get("q_e_diag_sqrt")

    W_sqrt = ca.diag(ca.vertcat(q_diag_sqrt, r_diag_sqrt))
    W_e_sqrt = ca.diag(q_e_diag_sqrt)
    W = W_sqrt @ W_sqrt.T
    W_e = W_e_sqrt @ W_e_sqrt.T

    yref = ca.vertcat(s_ref, ca.SX.zeros(N_STATE + N_CONTROL - 1))
    yref_e = ca.vertcat(s_ref, ca.SX.zeros(N_STATE - 1))

    ocp.cost.cost_type = "NONLINEAR_LS"
    ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.model.cost_y_expr = ca.vertcat(x, u)
    ocp.model.cost_y_expr_e = x
    ocp.cost.W = W
    ocp.cost.W_e = W_e
    ocp.cost.yref = yref
    ocp.cost.yref_e = yref_e
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"

    # ---- constraints (identical to the pure-MPC OCP) ----
    ocp.constraints.x0 = np.zeros(N_STATE)

    ocp.constraints.lbu = np.array([-params.dD_max, -params.ddelta_max])
    ocp.constraints.ubu = np.array([params.dD_max, params.ddelta_max])
    ocp.constraints.idxbu = np.arange(N_CONTROL)

    ocp.constraints.idxbx = np.array([4, 5])  # D, delta
    ocp.constraints.lbx = np.array([-params.D_max, -params.delta_max])
    ocp.constraints.ubx = np.array([params.D_max, params.delta_max])

    a_long, a_lat = define_a_long_a_lat_exprs(x, params)
    ocp.model.con_h_expr = ca.vertcat(a_long, a_lat, x[1])  # [a_long, a_lat, n]
    ocp.constraints.lh = np.array([-params.a_long_max, -params.a_lat_max, -track.n_max])
    ocp.constraints.uh = np.array([params.a_long_max, params.a_lat_max, track.n_max])
    nsh = 3
    ocp.constraints.idxsh = np.arange(nsh)
    ocp.constraints.lsh = np.zeros(nsh)
    ocp.constraints.ush = np.zeros(nsh)
    ocp.cost.zl = slack_linear * np.ones(nsh)
    ocp.cost.zu = slack_linear * np.ones(nsh)
    ocp.cost.Zl = slack_quadratic * np.ones(nsh)
    ocp.cost.Zu = slack_quadratic * np.ones(nsh)

    # ---- solver options ----
    ocp.solver_options.integrator_type = "DISCRETE"
    ocp.solver_options.nlp_solver_type = solver_type
    ocp.solver_options.nlp_solver_max_iter = nlp_solver_max_iter
    ocp.solver_options.tol = 1e-4
    # Same v=0 conditioning fix the pure MPC uses (see exp07): near standstill
    # every steering term is ∝ v, so delta is unobservable and full SQP never
    # reaches tol (status 2) -> SAC-FOP would mask *every* sample. SQP_RTI (the
    # standard receding-horizon scheme) returns a usable warm-started step
    # (status 0) every cycle, and its solution sensitivities du0/dp are well
    # scaled; a small Levenberg-Marquardt term keeps the GN Hessian invertible.
    ocp.solver_options.levenberg_marquardt = levenberg_marquardt
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.qp_solver_ric_alg = 1

    return ocp


@dataclass(kw_only=True)
class FrenetSacFopPlannerConfig:
    """Scalar configuration for :class:`FrenetSacFopPlanner`.

    The vehicle ``params`` and the ``track`` are passed to the planner directly
    (they are objects, not config scalars). Defaults target the LMS track at the
    same horizon the pure MPC uses there (``N=50``, ``T=2 s``, lookahead 40 m).
    """

    N_horizon: int = 50
    T_horizon: float = 2.0
    sref_lookahead: float = 40.0
    mode: str = "fast"
    param_range: float = 0.1
    solver_type: str = "SQP_RTI"
    levenberg_marquardt: float = 1e-2
    nlp_solver_max_iter: int = 100
    discount_factor: float | None = None
    n_batch_init: int | None = None
    num_threads_batch_solver: int | None = None
    dtype: torch.dtype | None = None


class FrenetSacFopPlanner(AcadosPlanner[AcadosDiffMpcCtx]):
    """Differentiable Frenet MPC planner with learnable cost weights (SAC-FOP).

    Mirrors leap-c's ``RaceCarPlanner``: wraps an ``AcadosDiffMpcTorch`` around
    the parametric OCP and overrides ``forward`` to write the per-stage ``s_ref``
    arc-length carrot from the current observation.
    """

    cfg: FrenetSacFopPlannerConfig

    def __init__(
        self,
        params: FrenetKinematicParams,
        track,
        cfg: FrenetSacFopPlannerConfig | None = None,
        export_directory: Path | None = None,
    ) -> None:
        cfg = FrenetSacFopPlannerConfig() if cfg is None else cfg

        acados_params = create_frenet_sac_fop_params(
            cfg.mode,
            N_horizon=cfg.N_horizon,
            T_horizon=cfg.T_horizon,
            param_range=cfg.param_range,
        )
        param_manager = AcadosParameterManager(
            parameters=acados_params, N_horizon=cfg.N_horizon
        )
        ocp = export_parametric_frenet_ocp(
            param_manager,
            params,
            track,
            N_horizon=cfg.N_horizon,
            T_horizon=cfg.T_horizon,
            solver_type=cfg.solver_type,
            levenberg_marquardt=cfg.levenberg_marquardt,
            nlp_solver_max_iter=cfg.nlp_solver_max_iter,
        )
        diff_mpc = AcadosDiffMpcTorch(
            ocp,
            discount_factor=cfg.discount_factor,
            export_directory=export_directory,
            n_batch_init=cfg.n_batch_init,
            num_threads_batch_solver=cfg.num_threads_batch_solver,
            dtype=cfg.dtype,
            verbose=False,
        )
        super().__init__(param_manager=param_manager, diff_mpc=diff_mpc)

        self.cfg = cfg
        self.N_horizon = cfg.N_horizon
        self.sref_lookahead = cfg.sref_lookahead

    def forward(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        param: torch.Tensor | None = None,
        ctx: AcadosDiffMpcCtx | None = None,
    ) -> tuple[AcadosDiffMpcCtx, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Solve the MPC, writing a per-stage ``s_ref`` ramp from ``obs[:, 0]``.

            s_ref[j] = s0 + sref_lookahead * j / N,    j = 0, ..., N

        Returns ``(ctx, u0, x_plan, u_plan, value)`` from ``AcadosDiffMpcTorch``;
        ``u0`` is in native units ``[derD, derDelta]`` (matches ``CircleEnv``).
        """
        x0 = obs
        batch_size = x0.shape[0]
        N = self.N_horizon

        s0 = x0[:, 0:1].detach().cpu().numpy()  # (B, 1)
        j = np.arange(N + 1, dtype=np.float64).reshape(1, N + 1, 1)
        s_ref_staged = s0[:, np.newaxis, :] + self.sref_lookahead * j / N  # (B, N+1, 1)

        p_stagewise = self.param_manager.combine_non_learnable_parameter_values(
            s_ref=s_ref_staged
        )

        if param is None and self.param_manager.learnable_default_flat.size > 0:
            default_flat = torch.from_numpy(
                np.asarray(self.param_manager.learnable_default_flat).flatten()
            ).to(device=x0.device, dtype=x0.dtype)
            param = default_flat.unsqueeze(0).expand(batch_size, -1).contiguous()

        return self.diff_mpc(x0, action, param, p_stagewise, ctx=ctx)


def build_frenet_controller(
    params: FrenetKinematicParams,
    track,
    cfg: FrenetSacFopPlannerConfig | None = None,
    export_directory: Path | None = None,
) -> ControllerFromPlanner:
    """Build the SAC-FOP-ready controller (planner wrapped as a controller).

    The returned :class:`ControllerFromPlanner` exposes ``param_space`` /
    ``default_param`` / ``jacobian_action_param`` (``du0/dp``) and plugs straight
    into ``leap_c.torch.rl.sac_fop.SacFopTrainer``.
    """
    planner = FrenetSacFopPlanner(params, track, cfg=cfg, export_directory=export_directory)
    return ControllerFromPlanner(planner)

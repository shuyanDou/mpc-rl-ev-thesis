"""Frenet progress-MPC (pure, no learning) on a circular track via acados.

Mirrors the leap-c race_car OCP (``acados_ocp.py`` + ``planner.py``, PR #295):
a NONLINEAR_LS cost that tracks a moving arc-length carrot ``s_ref`` (the
"go fast" objective) and pulls the lateral offset ``n`` toward zero (the
"stay near the centerline" objective), subject to soft accel/lane constraints
and hard steering/throttle bounds.

Differences vs race_car:
  - Real-EV coefficients from :class:`ev_tv.vehicle.params.FrenetKinematicParams`.
  - Constant-curvature :class:`ev_tv.reference.circle_track.CircleTrack`.
  - Cost weights are plain numeric ``W`` (passed as constructor arguments, not
    magic numbers). The structure is deliberately the same one race_car makes
    *learnable* via ``AcadosParameterManager`` — so the later MPC+RL step only
    swaps the numeric ``W`` for symbolic parameters.
  - The ``s_ref`` carrot is written per-stage with ``cost_set(k, "yref", ...)``
    each solve, instead of through a non-learnable acados parameter.

RL-readiness: the controller implements :class:`BaseController`, so a pure-RL or
hybrid controller can be dropped into the same experiment loop.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import casadi as ca
import numpy as np
from acados_template import AcadosOcp, AcadosOcpSolver

from ev_tv.controllers.base import BaseController, ControlResult
from ev_tv.reference.circle_track import CircleTrack
from ev_tv.vehicle.frenet_kinematic import (
    N_CONTROL,
    N_STATE,
    define_a_long_a_lat_exprs,
    define_f_expl_expr,
)
from ev_tv.vehicle.params import FrenetKinematicParams
from ev_tv.utils.integrators import integrate_erk4

# Logical cost-weight diagonals over [s, n, alpha, v, D, delta] (stage) / [derD,
# derDelta] (controls). Realised W = (N/T) * blkdiag(Q, R) and W_e = Qe / (N/T),
# the same time-scaling race_car uses so the tracking weights stay comparable to
# the slack penalty (zl/zu). Unlike race_car (which zeroes n to get a racing
# line), Q[n] and Qe[n] are positive here to keep the car near the centerline.
Q_DIAG_DEFAULT = np.array([1e-1, 5e-1, 1e-8, 1e-8, 1e-3, 5e-3])
R_DIAG_DEFAULT = np.array([1e-3, 5e-3])
QE_DIAG_DEFAULT = np.array([5e0, 1e1, 1e-8, 1e-8, 5e-3, 2e-3])

# Cost presets that separate the two (conflicting) objectives. Both keep the
# progress term on s (the car must want to move); they differ only in how hard
# they pull the lateral offset n toward the centerline.
#   "fast"       : n free (≈0 weight) -> racing line, max progress; n stays in
#                  the lane only via the soft constraint. Like race_car PR #295.
#   "centerline" : large n weight -> hug the centerline as fast as the a_lat
#                  limit allows (n -> 0).
Q_DIAG_FAST = np.array([1e-1, 1e-6, 1e-8, 1e-8, 1e-3, 5e-3])
QE_DIAG_FAST = np.array([5e0, 1e-2, 1e-8, 1e-8, 5e-3, 2e-3])
Q_DIAG_CENTERLINE = np.array([1e-1, 5e0, 1e-8, 1e-8, 1e-3, 5e-3])
QE_DIAG_CENTERLINE = np.array([5e0, 5e1, 1e-8, 1e-8, 5e-3, 2e-3])

# Slack penalty for the soft path constraints [a_long, a_lat, n].
SLACK_LINEAR_DEFAULT = 1e2
SLACK_QUADRATIC_DEFAULT = 1e0


def mode_weights(mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(q_diag, r_diag, qe_diag)`` for a cost ``mode``."""
    if mode == "fast":
        return Q_DIAG_FAST, R_DIAG_DEFAULT, QE_DIAG_FAST
    if mode == "centerline":
        return Q_DIAG_CENTERLINE, R_DIAG_DEFAULT, QE_DIAG_CENTERLINE
    raise ValueError(f"unknown cost mode {mode!r}; use 'fast' or 'centerline'")


def export_frenet_ocp(
    params: FrenetKinematicParams,
    track: CircleTrack,
    *,
    N_horizon: int = 50,
    T_horizon: float = 1.0,
    q_diag: np.ndarray | None = None,
    r_diag: np.ndarray | None = None,
    qe_diag: np.ndarray | None = None,
    slack_linear: float = SLACK_LINEAR_DEFAULT,
    slack_quadratic: float = SLACK_QUADRATIC_DEFAULT,
    solver_type: str = "SQP_RTI",
    levenberg_marquardt: float = 1e-2,
    nlp_solver_max_iter: int = 100,
    name: str = "frenet_circle",
) -> AcadosOcp:
    """Build the (non-learning) parametric-in-spirit AcadosOcp for the circle."""
    q_diag = Q_DIAG_DEFAULT if q_diag is None else np.asarray(q_diag, float)
    r_diag = R_DIAG_DEFAULT if r_diag is None else np.asarray(r_diag, float)
    qe_diag = QE_DIAG_DEFAULT if qe_diag is None else np.asarray(qe_diag, float)

    ocp = AcadosOcp()
    ocp.solver_options.N_horizon = N_horizon
    ocp.solver_options.tf = T_horizon
    dt = T_horizon / N_horizon

    # ---- model ----
    ocp.model.name = name
    x = ca.SX.sym("x", N_STATE)
    u = ca.SX.sym("u", N_CONTROL)
    ocp.model.x = x
    ocp.model.u = u

    kappa_fn = track.curvature_casadi()
    f_expl = define_f_expl_expr(x, u, kappa_fn, params)
    ocp.model.disc_dyn_expr = integrate_erk4(f_expl, x, u, dt, num_substeps=3)

    # ---- cost (NONLINEAR_LS, Gauss-Newton) ----
    # Realised weights: time-scaled like race_car so W is comparable to slacks.
    unscale = N_horizon / T_horizon
    W = np.diag(np.concatenate([q_diag, r_diag]) * unscale)
    W_e = np.diag(qe_diag / unscale)

    ocp.cost.cost_type = "NONLINEAR_LS"
    ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.model.cost_y_expr = ca.vertcat(x, u)
    ocp.model.cost_y_expr_e = x
    ocp.cost.W = W
    ocp.cost.W_e = W_e
    # yref is overwritten per-stage at solve time (the s_ref carrot); the rest 0.
    ocp.cost.yref = np.zeros(N_STATE + N_CONTROL)
    ocp.cost.yref_e = np.zeros(N_STATE)
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"

    # ---- constraints ----
    ocp.constraints.x0 = np.zeros(N_STATE)  # s=n=alpha=v=D=delta=0 (standstill)

    # Hard control-rate bounds on u = [derD, derDelta].
    ocp.constraints.lbu = np.array([-params.dD_max, -params.ddelta_max])
    ocp.constraints.ubu = np.array([params.dD_max, params.ddelta_max])
    ocp.constraints.idxbu = np.arange(N_CONTROL)

    # Hard state-box on D (idx 4) and delta (idx 5).
    ocp.constraints.idxbx = np.array([4, 5])
    ocp.constraints.lbx = np.array([-params.D_max, -params.delta_max])
    ocp.constraints.ubx = np.array([params.D_max, params.delta_max])

    # Soft nonlinear path constraints h = [a_long, a_lat, n].
    a_long, a_lat = define_a_long_a_lat_exprs(x, params)
    ocp.model.con_h_expr = ca.vertcat(a_long, a_lat, x[1])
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
    # Near standstill every steering term is scaled by v, so delta is almost
    # unobservable and the Gauss-Newton Hessian has a near-null direction. A
    # small Levenberg-Marquardt term regularises it so the problem stays
    # well-posed from v=0. SQP_RTI (the standard receding-horizon scheme) then
    # returns a usable, warm-started step every cycle (status 0); switch to
    # ``solver_type="SQP"`` for a fully-converged solve when profiling.
    ocp.solver_options.levenberg_marquardt = levenberg_marquardt
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.qp_solver_ric_alg = 1

    return ocp


class FrenetMPCController(BaseController):
    """Pure Frenet progress-MPC for the circular track (acados solver)."""

    def __init__(
        self,
        params: FrenetKinematicParams,
        track: CircleTrack,
        *,
        N_horizon: int = 50,
        T_horizon: float = 1.0,
        sref_lookahead: float = 25.0,
        mode: str | None = None,
        q_diag: np.ndarray | None = None,
        r_diag: np.ndarray | None = None,
        qe_diag: np.ndarray | None = None,
        solver_type: str = "SQP_RTI",
        levenberg_marquardt: float = 1e-2,
        name: str = "frenet_circle",
        export_dir: str | None = None,
        verbose: bool = False,
    ) -> None:
        self.params = params
        self.track = track
        self.N = N_horizon
        self.T = T_horizon
        self.sref_lookahead = sref_lookahead
        self.mode = mode
        self._dt = T_horizon / N_horizon

        # A named mode supplies the cost weights unless they are given explicitly.
        if mode is not None:
            mq, mr, mqe = mode_weights(mode)
            q_diag = mq if q_diag is None else q_diag
            qe_diag = mqe if qe_diag is None else qe_diag

        ocp = export_frenet_ocp(
            params,
            track,
            N_horizon=N_horizon,
            T_horizon=T_horizon,
            q_diag=q_diag,
            r_diag=r_diag,
            qe_diag=qe_diag,
            solver_type=solver_type,
            levenberg_marquardt=levenberg_marquardt,
            name=name,
        )

        build_root = Path(export_dir) if export_dir else Path(tempfile.gettempdir()) / "ev_tv_acados"
        build_root.mkdir(parents=True, exist_ok=True)
        export_dir_str = str(build_root / f"c_generated_code_{name}")
        json_file = str(build_root / f"acados_ocp_{name}.json")
        # Prefer the current acados code-gen API; fall back for older versions.
        if hasattr(ocp, "code_gen_opts"):
            ocp.code_gen_opts.code_export_directory = export_dir_str
            ocp.code_gen_opts.json_file = json_file
            self.solver = AcadosOcpSolver(ocp, verbose=verbose)
        else:  # pragma: no cover - depends on acados version
            ocp.code_export_directory = export_dir_str
            self.solver = AcadosOcpSolver(ocp, json_file=json_file, verbose=verbose)

    # ------------------------------------------------------------------
    # BaseController interface
    # ------------------------------------------------------------------

    def act(
        self,
        state: np.ndarray,
        reference: np.ndarray | None = None,
        params: dict[str, np.ndarray] | None = None,
    ) -> ControlResult:
        """Solve the OCP for the current state and return the first control."""
        state = np.asarray(state, dtype=float).flatten()
        s0 = float(state[0])

        # Pin the initial state.
        self.solver.set(0, "lbx", state)
        self.solver.set(0, "ubx", state)

        # Moving arc-length carrot: linear ramp s0 -> s0 + lookahead over the horizon.
        for k in range(self.N):
            yref = np.zeros(N_STATE + N_CONTROL)
            yref[0] = s0 + self.sref_lookahead * k / self.N
            self.solver.cost_set(k, "yref", yref)
        yref_e = np.zeros(N_STATE)
        yref_e[0] = s0 + self.sref_lookahead
        self.solver.cost_set(self.N, "yref", yref_e)

        t0 = time.perf_counter()
        status = self.solver.solve()
        solve_ms = (time.perf_counter() - t0) * 1e3

        u0 = np.asarray(self.solver.get(0, "u")).flatten()
        try:
            sqp_iter = int(self.solver.get_stats("sqp_iter"))
        except Exception:
            sqp_iter = -1
        return ControlResult(
            action=u0,
            solver_status=int(status),
            cost=float(self.solver.get_cost()),
            solve_time_ms=solve_ms,
            info={"sqp_iter": sqp_iter},
        )

    def reset(self, seed: int | None = None) -> None:
        """Clear the warm start (zero the internal primal/dual iterate)."""
        for k in range(self.N + 1):
            self.solver.set(k, "x", np.zeros(N_STATE))
        for k in range(self.N):
            self.solver.set(k, "u", np.zeros(N_CONTROL))

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def n_state(self) -> int:
        return N_STATE

    @property
    def n_control(self) -> int:
        return N_CONTROL

"""Dynamic-bicycle NMPC for the full-size EV double-lane-change experiment."""

from __future__ import annotations

import ctypes
import os
import tempfile
import time
from pathlib import Path

import casadi as ca
import numpy as np
from acados_template import AcadosOcp, AcadosOcpSolver

from ev_tv.controllers.base import BaseController, ControlResult
from ev_tv.reference.dlc import DLCReference
from ev_tv.utils.integrators import integrate_erk4
from ev_tv.vehicle.double_track import (
    I_DELTA,
    I_PSI,
    I_VX,
    I_VY,
    I_X,
    I_Y,
    I_YAW_RATE,
    N_STATE,
)
from ev_tv.vehicle.dynamic_bicycle import (
    I_STEERING_RATE,
    I_YAW_MOMENT,
    N_CONTROL,
    dynamic_bicycle_casadi,
    sideslip_expression,
)
from ev_tv.vehicle.params import VehicleParams


# The OCP's second control is a normalized yaw-moment fraction in [-1, 1].
# Physical N m are restored at the controller boundary.  This normalization is
# essential because acados regularization also acts on control coordinates.
STAGE_WEIGHTS = np.array([50.0, 40.0, 2.0, 30.0, 5.0, 0.5, 1.0, 0.05])
TERMINAL_WEIGHTS = np.array([100.0, 80.0, 5.0, 50.0, 10.0, 1.0])


def _ensure_acados_runtime() -> None:
    """Make local acados dependencies discoverable even without sourcing activate.sh.

    Linux reads ``LD_LIBRARY_PATH`` when the Python process starts, so assigning it
    from Python alone is not sufficient on every system.  Loading the three local
    dependencies globally before ``libacados`` makes tests and batch launchers
    reproducible while still respecting an explicitly configured acados tree.
    """
    fallback = Path(__file__).resolve().parents[3] / "external" / "acados"
    source = Path(os.environ.get("ACADOS_SOURCE_DIR", fallback))
    os.environ.setdefault("ACADOS_SOURCE_DIR", str(source))
    lib_dir = source / "lib"
    candidates = [
        lib_dir / "libqpOASES_e.so",
        next(iter(sorted(lib_dir.glob("libblasfeo.so.*"))), lib_dir / "libblasfeo.so"),
        lib_dir / "libhpipm.so",
    ]
    for library in candidates:
        if library.exists():
            ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)


def export_dlc_ocp(
    params: VehicleParams,
    reference: DLCReference,
    *,
    N_horizon: int = 30,
    T_horizon: float = 1.5,
    tv_enabled: bool = True,
    stage_weights: np.ndarray | None = None,
    terminal_weights: np.ndarray | None = None,
    solver_type: str = "SQP_RTI",
    name: str = "ev_dlc_mpc",
) -> AcadosOcp:
    """Create the nonlinear tracking OCP used by the pure-MPC baseline."""
    if N_horizon < 2 or T_horizon <= 0:
        raise ValueError("invalid MPC horizon")
    stage_weights = STAGE_WEIGHTS if stage_weights is None else np.asarray(stage_weights, float)
    terminal_weights = (
        TERMINAL_WEIGHTS if terminal_weights is None else np.asarray(terminal_weights, float)
    )
    if stage_weights.shape != (8,) or terminal_weights.shape != (6,):
        raise ValueError("stage_weights must have 8 and terminal_weights 6 entries")
    if np.any(stage_weights <= 0) or np.any(terminal_weights <= 0):
        raise ValueError("MPC cost weights must be positive")

    ocp = AcadosOcp()
    ocp.solver_options.N_horizon = N_horizon
    ocp.solver_options.tf = T_horizon

    x = ca.SX.sym("x", N_STATE)
    u = ca.SX.sym("u", N_CONTROL)
    ocp.model.name = name
    ocp.model.x = x
    ocp.model.u = u
    physical_control = ca.vertcat(u[I_STEERING_RATE], u[I_YAW_MOMENT] * params.yaw_moment_max)
    f_expl = dynamic_bicycle_casadi(x, physical_control, params, reference.target_speed)
    ocp.model.disc_dyn_expr = integrate_erk4(
        f_expl, x, u, T_horizon / N_horizon, num_substeps=3
    )

    beta = sideslip_expression(x)
    stage_output = ca.vertcat(
        x[I_Y],
        x[I_PSI],
        x[I_VX],
        beta,
        x[I_YAW_RATE],
        x[I_DELTA],
        u[I_STEERING_RATE],
        u[I_YAW_MOMENT],
    )
    terminal_output = ca.vertcat(
        x[I_Y], x[I_PSI], x[I_VX], beta, x[I_YAW_RATE], x[I_DELTA]
    )
    ocp.cost.cost_type = "NONLINEAR_LS"
    ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.model.cost_y_expr = stage_output
    ocp.model.cost_y_expr_e = terminal_output
    ocp.cost.W = np.diag(stage_weights)
    ocp.cost.W_e = np.diag(terminal_weights)
    ocp.cost.yref = np.zeros(8)
    ocp.cost.yref_e = np.zeros(6)

    ocp.constraints.x0 = np.array([0.0, 0.0, 0.0, reference.target_speed, 0.0, 0.0, 0.0])
    yaw_bound = 1.0 if tv_enabled else 1e-9
    ocp.constraints.idxbu = np.arange(N_CONTROL)
    ocp.constraints.lbu = np.array([-params.steering_rate_max, -yaw_bound])
    ocp.constraints.ubu = np.array([params.steering_rate_max, yaw_bound])
    ocp.constraints.idxbx = np.array([I_DELTA])
    ocp.constraints.lbx = np.array([-params.steering_angle_max])
    ocp.constraints.ubx = np.array([params.steering_angle_max])

    # Soft stability envelope: beta and vx*r (lateral-acceleration proxy).
    ocp.model.con_h_expr = ca.vertcat(beta, x[I_VX] * x[I_YAW_RATE])
    ocp.constraints.lh = np.array([-params.beta_max, -0.85 * params.mu * params.g])
    ocp.constraints.uh = np.array([params.beta_max, 0.85 * params.mu * params.g])
    ocp.constraints.idxsh = np.arange(2)
    ocp.constraints.lsh = np.zeros(2)
    ocp.constraints.ush = np.zeros(2)
    ocp.cost.zl = np.full(2, 1e4)
    ocp.cost.zu = np.full(2, 1e4)
    ocp.cost.Zl = np.full(2, 1e2)
    ocp.cost.Zu = np.full(2, 1e2)

    ocp.solver_options.integrator_type = "DISCRETE"
    ocp.solver_options.nlp_solver_type = solver_type
    ocp.solver_options.nlp_solver_max_iter = 100
    ocp.solver_options.hessian_approx = "GAUSS_NEWTON"
    ocp.solver_options.levenberg_marquardt = 1e-3
    ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    ocp.solver_options.qp_solver_ric_alg = 1
    ocp.solver_options.tol = 1e-4
    return ocp


class DLCMPCController(BaseController):
    """Pure NMPC returning ``[steering_rate, requested_yaw_moment]``."""

    def __init__(
        self,
        params: VehicleParams,
        reference: DLCReference,
        *,
        N_horizon: int = 30,
        T_horizon: float = 1.5,
        tv_enabled: bool = True,
        stage_weights: np.ndarray | None = None,
        terminal_weights: np.ndarray | None = None,
        solver_type: str = "SQP_RTI",
        export_dir: str | Path | None = None,
        verbose: bool = False,
    ) -> None:
        _ensure_acados_runtime()
        self.params = params
        self.reference = reference
        self.N = int(N_horizon)
        self.T = float(T_horizon)
        self.tv_enabled = bool(tv_enabled)
        self._dt = self.T / self.N
        self._has_solution = False

        suffix = "tv" if self.tv_enabled else "equal"
        name = f"ev_dlc_mpc_{suffix}_n{self.N}"
        ocp = export_dlc_ocp(
            params,
            reference,
            N_horizon=self.N,
            T_horizon=self.T,
            tv_enabled=self.tv_enabled,
            stage_weights=stage_weights,
            terminal_weights=terminal_weights,
            solver_type=solver_type,
            name=name,
        )
        root = Path(export_dir) if export_dir else Path(tempfile.gettempdir()) / "ev_tv_acados"
        root.mkdir(parents=True, exist_ok=True)
        if hasattr(ocp, "code_gen_opts"):
            ocp.code_gen_opts.code_export_directory = str(root / f"c_generated_code_{name}")
            ocp.code_gen_opts.json_file = str(root / f"acados_ocp_{name}.json")
            self.solver = AcadosOcpSolver(ocp, verbose=verbose)
        else:  # pragma: no cover - old acados API
            ocp.code_export_directory = str(root / f"c_generated_code_{name}")
            self.solver = AcadosOcpSolver(
                ocp, json_file=str(root / f"acados_ocp_{name}.json"), verbose=verbose
            )

    def _set_references(self, state: np.ndarray) -> None:
        horizon = self.reference.horizon(
            float(state[I_X]), dt=self._dt, steps=self.N, speed=max(float(state[I_VX]), 0.0)
        )
        for k in range(self.N):
            yref = np.zeros(8)
            yref[:3] = [horizon.y[k], horizon.heading[k], horizon.speed[k]]
            yref[4] = horizon.speed[k] * horizon.curvature[k]
            self.solver.cost_set(k, "yref", yref)
        terminal = np.zeros(6)
        terminal[:3] = [horizon.y[-1], horizon.heading[-1], horizon.speed[-1]]
        terminal[4] = horizon.speed[-1] * horizon.curvature[-1]
        self.solver.cost_set(self.N, "yref", terminal)

    def _cold_start(self, state: np.ndarray) -> None:
        horizon = self.reference.horizon(
            float(state[I_X]), dt=self._dt, steps=self.N, speed=max(float(state[I_VX]), 0.0)
        )
        for k in range(self.N + 1):
            guess = np.array(
                [
                    horizon.x[k],
                    horizon.y[k],
                    horizon.heading[k],
                    horizon.speed[k],
                    0.0,
                    horizon.speed[k] * horizon.curvature[k],
                    np.arctan(self.params.wheelbase * horizon.curvature[k]),
                ]
            )
            self.solver.set(k, "x", guess)
        for k in range(self.N):
            ddelta = (
                np.arctan(self.params.wheelbase * horizon.curvature[k + 1])
                - np.arctan(self.params.wheelbase * horizon.curvature[k])
            ) / self._dt
            self.solver.set(
                k,
                "u",
                np.array([np.clip(ddelta, -self.params.steering_rate_max, self.params.steering_rate_max), 0.0]),
            )

    def _shift_warm_start(self) -> None:
        xs = [np.asarray(self.solver.get(k, "x")).copy() for k in range(self.N + 1)]
        us = [np.asarray(self.solver.get(k, "u")).copy() for k in range(self.N)]
        for k in range(self.N):
            self.solver.set(k, "x", xs[k + 1])
            self.solver.set(k, "u", us[min(k + 1, self.N - 1)])
        self.solver.set(self.N, "x", xs[-1])

    def act(
        self,
        state: np.ndarray,
        reference: np.ndarray | None = None,
        params: dict[str, np.ndarray] | None = None,
    ) -> ControlResult:
        del reference, params
        state = np.asarray(state, dtype=float).reshape(-1)
        if state.shape != (N_STATE,):
            raise ValueError("DLC MPC state must have shape (7,)")
        if not self._has_solution:
            self._cold_start(state)
        self._set_references(state)
        self.solver.set(0, "lbx", state)
        self.solver.set(0, "ubx", state)

        start = time.perf_counter()
        status = int(self.solver.solve())
        elapsed_ms = 1e3 * (time.perf_counter() - start)
        action = np.asarray(self.solver.get(0, "u"), dtype=float).reshape(-1)
        action[0] = np.clip(
            action[0], -self.params.steering_rate_max, self.params.steering_rate_max
        )
        if self.tv_enabled:
            action[1] = self.params.yaw_moment_max * np.clip(action[1], -1.0, 1.0)
        else:
            action[1] = 0.0
        self._has_solution = status == 0
        if self._has_solution:
            self._shift_warm_start()
        try:
            sqp_iter = int(self.solver.get_stats("sqp_iter"))
        except Exception:
            sqp_iter = -1
        return ControlResult(
            action=action,
            solver_status=status,
            cost=float(self.solver.get_cost()),
            solve_time_ms=elapsed_ms,
            info={"sqp_iter": sqp_iter, "tv_enabled": self.tv_enabled},
        )

    def reset(self, seed: int | None = None) -> None:
        del seed
        self._has_solution = False

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def n_state(self) -> int:
        return N_STATE

    @property
    def n_control(self) -> int:
        return N_CONTROL

    @property
    def name(self) -> str:
        return "dlc_mpc_tv" if self.tv_enabled else "dlc_mpc_equal"

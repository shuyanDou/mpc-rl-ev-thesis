"""Abstract base class for all vehicle controllers.

Three concrete subclasses are planned:
  - PureMPCController  : acados OLTV, no learning
  - PureRLController   : gymnasium-compatible policy (Phase 2)
  - HybridController   : MPC with RL-adjusted parameters (Phase 2)

All subclasses must implement act() and the three abstract properties.
reset() has a default no-op implementation; override when the controller
maintains warm-start solutions or recurrent hidden states.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclass
class ControlResult:
    """Unified return value from BaseController.act().

    Fields
    ------
    action : np.ndarray, shape [n_control]
        Control vector u to be applied at the current timestep.
        Convention matches the vehicle model in planar_dt.py:
        u = [delta_f, Fx_total]  for the baseline MPC formulation,
        or a longer vector for the over-actuated variant.

    solver_status : int
        0  = solved to requested tolerance (acados ACADOS_SUCCESS).
        >0 = solver failure; action is the best available solution
             (warm-start fallback) and should be used with caution.
        RL controllers set this to 0 unconditionally.

    cost : float | None
        Value of the OCP objective at the returned solution.
        None for RL controllers (no explicit cost is computed).

    solve_time_ms : float
        Wall-clock time spent inside the solver [milliseconds].
        Used for real-time feasibility analysis.

    info : dict[str, Any]
        Catch-all for solver-specific diagnostics not covered by the
        fields above.  Consumers should treat this as optional.

        Conventions for MPC controllers:
          "sqp_iter"       : int   – number of SQP iterations taken
          "qp_solver_stat" : int   – inner QP solver status
          "warm_start_used": bool  – whether a previous solution was used

        Conventions for RL controllers:
          "log_prob"       : float – log-probability of sampled action
          "value_estimate" : float – critic value V(s)
    """

    action: np.ndarray
    solver_status: int = 0
    cost: float | None = None
    solve_time_ms: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def is_success(self) -> bool:
        """True when solver_status == 0."""
        return self.solver_status == 0


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class BaseController(ABC):
    """Abstract base class for all vehicle controllers.

    Design answers
    --------------
    act() inputs
        (state, reference, params).  state and reference stay as plain
        np.ndarray to keep the interface numpy-native and compatible with
        the acados C interface.  An Observation wrapper would add
        indirection with no benefit here.

    reference : np.ndarray | None
        Shape [N+1, n_ref] for MPC/hybrid controllers, where N is the
        prediction horizon and n_ref is the number of tracked quantities
        (e.g. [X, Y, psi, vx]).  None is valid for pure RL, where the
        reference is baked into the observation and reward.

    params : dict[str, np.ndarray] | None
        Named MPC parameter updates from the RL policy in hybrid mode.
        A dict is used (not a flat np.ndarray) because MPC parameters
        have semantic structure: Q_diag, R_diag, terminal weight, etc.
        Using a dict lets the hybrid controller apply partial updates
        (e.g. only adjust Q) without requiring a fixed global ordering.
        pure_mpc and pure_rl controllers ignore this argument.

    horizon N
        Not in the base class.  N is a property of MPC controllers only;
        RL has no explicit horizon.  MPC subclasses expose N as an
        instance attribute set during __init__.

    reset(seed)
        Accepts an optional seed.  RL controllers need it for reproducible
        stochastic rollouts; MPC controllers can ignore it.  A shared
        signature avoids per-subclass surprises in experiment loops.
    """

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    @abstractmethod
    def act(
        self,
        state: np.ndarray,
        reference: np.ndarray | None = None,
        params: dict[str, np.ndarray] | None = None,
    ) -> ControlResult:
        """Compute the control action for the current timestep.

        Parameters
        ----------
        state : np.ndarray, shape [n_state]
            Current vehicle state vector.
            Convention (Wenliang 2020 IEEE TVT, eq. 17a):
            [vx, vy, omega_z, psi, X, Y]
            where vx/vy are longitudinal/lateral velocity in body frame,
            omega_z is yaw rate, psi is yaw angle, X/Y are global position.

        reference : np.ndarray or None, shape [N+1, 5]
            Reference trajectory for the upcoming prediction horizon.
            Rows are timesteps k = 0 … N.
            Columns (Wenliang 2020 IEEE TVT, eq. 15c / 16c / 17c):
              col 0 : omega_z_ref  – reference yaw rate   [rad/s]
              col 1 : beta_ref     – reference side-slip angle [rad]
              col 2 : psi_ref      – reference yaw angle  [rad]
              col 3 : Y_ref        – reference lateral position [m]
              col 4 : vx_ref       – reference longitudinal speed [m/s]
            Pass None for pure RL controllers.

        params : dict[str, np.ndarray] or None
            Run-time parameter adjustments from an RL policy (hybrid mode).
            Keys match the parameter names in the acados OCP formulation,
            e.g. {"Q_diag": np.array([...]), "R_diag": np.array([...])}.
            Pass None for pure MPC and pure RL controllers.

        Returns
        -------
        ControlResult
            See ControlResult docstring for field conventions.
        """
        ...

    def reset(self, seed: int | None = None) -> None:
        """Reset internal state at the start of a new episode.

        Override in subclasses that maintain:
        - MPC warm-start solutions (PureMPCController)
        - RNN / transformer hidden states (PureRLController)
        - Both (HybridController)

        Parameters
        ----------
        seed : int or None
            Random seed for stochastic controllers (RL sampling).
            MPC controllers may ignore this argument.
        """
        pass

    @property
    def name(self) -> str:
        """Human-readable controller name for logging and plot legends.

        Defaults to the class name.  Override in subclasses to include
        hyperparameter details, e.g. "PureMPC_N20_OLTV".
        """
        return self.__class__.__name__

    # ------------------------------------------------------------------
    # Abstract properties — enforced on every subclass
    # ------------------------------------------------------------------

    @property

    @abstractmethod
    def dt(self) -> float:
        """Control sampling interval [seconds].

        Must match the discretisation timestep of the vehicle simulator
        and the acados OCP formulation.
        """
        ...

    @property
    @abstractmethod
    def n_state(self) -> int:
        """Dimension of the state vector passed to act()."""
        ...

    @property
    @abstractmethod
    def n_control(self) -> int:
        """Dimension of the action vector returned in ControlResult.action.

        Warning
        -------
        Different MPC formulations (OLEA / OLTV / two-level) produce different
        control dimensions. Downstream code must read n_control from the
        instance, never hard-code it.
        """
        ...

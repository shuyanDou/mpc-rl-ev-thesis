"""Pure MPC controller — one-level torque vectoring (OLTV) formulation.

Implements the acados-based OLTV optimal control problem from:
    Wenliang 2020 IEEE TVT, Section III.B and eq. (32).

The OLTV formulation treats [delta_f, Fxd, Fyd, Mzd] as a single control
vector and solves a single OCP over the prediction horizon N.  No lower-level
allocation is needed (handled separately in the tyre model).

OCP cost (eq. 32):
    stage cost  : y'Qy + u'Ru + du'Rdu  (tracking + effort + rate)
    terminal    : y_N' Q_N y_N
    soft constr : slack penalty Qs (two slack variables for tyre saturation)
"""

from __future__ import annotations

import numpy as np

from leap_ev.controllers.base import BaseController, ControlResult
from leap_ev.vehicle.params import VehicleParams


class PureMPCController(BaseController):
    """acados OLTV MPC controller.

    Parameters
    ----------
    config_path : str
        Path to the YAML config file (configs/controllers/pure_mpc_oltv.yaml).
    vehicle_params : VehicleParams
        Vehicle parameters used to build the acados OCP.
    """

    def __init__(self, config_path: str, vehicle_params: VehicleParams) -> None:
        # TODO: load config, build acados OCP, compile solver (Phase 1)
        self._config_path = config_path
        self._vehicle_params = vehicle_params
        self._solver = None

    # ------------------------------------------------------------------
    # BaseController abstract properties
    # ------------------------------------------------------------------

    @property
    def dt(self) -> float:
        """Control sampling interval [s]; read from config."""
        # TODO: return value from loaded config (Phase 1)
        raise NotImplementedError

    @property
    def n_state(self) -> int:
        """State dimension: 6 (vx, vy, omega_z, psi, X, Y)."""
        return 6

    @property
    def n_control(self) -> int:
        """Control dimension: 4 (delta_f, Fxd, Fyd, Mzd) for OLTV."""
        return 4

    @property
    def name(self) -> str:
        return "pure_mpc_oltv"

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def act(
        self,
        state: np.ndarray,
        reference: np.ndarray | None = None,
        params: dict[str, np.ndarray] | None = None,
    ) -> ControlResult:
        """Solve the OLTV OCP and return the first control action.

        TODO: implement (Phase 1)
        """
        raise NotImplementedError

    def reset(self, seed: int | None = None) -> None:
        """Clear warm-start solution at episode start.

        TODO: implement (Phase 1)
        """
        pass

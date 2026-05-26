"""Numerical simulator wrapping the CasADi symbolic dynamics.

Compiles the CasADi symbolic model into a numeric callable and integrates
forward in time using one of:
  - "rk4"         : explicit Runge-Kutta 4  (default, fast, fixed step)
  - "collocation" : implicit collocation     (Phase 1 extension if needed)

The CasADi function is compiled once in __init__ and reused across steps,
so step() has negligible Python overhead after construction.
"""

from __future__ import annotations

import numpy as np

from leap_ev.vehicle.planar_dt import PlanarDoubleTrackModel


class Simulator:
    """Forward-time numerical integrator for the double-track model.

    Parameters
    ----------
    model : PlanarDoubleTrackModel
        Symbolic dynamics model (must have build_casadi_function() ready).
    dt : float
        Integration step [s].
    method : str
        Numerical integration method: "rk4" (default) or "collocation".
    """

    def __init__(
        self,
        model: PlanarDoubleTrackModel,
        dt: float,
        method: str = "rk4",
    ) -> None:
        self.model = model
        self.dt = dt
        self.method = method
        # TODO: compile CasADi function to numeric callable here (Phase 1)
        self._integrator = None

    def step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Integrate one time step forward.

        Parameters
        ----------
        x : np.ndarray, shape (6,)
            Current state [vx, vy, omega_z, psi, X, Y].
        u : np.ndarray, shape (4,)
            Control input [delta_f, Fxd, Fyd, Mzd].

        Returns
        -------
        x_next : np.ndarray, shape (6,)
            State at t + dt.

        TODO: implement (Phase 1)
        """
        raise NotImplementedError

    def rollout(
        self,
        x0: np.ndarray,
        u_seq: np.ndarray,
    ) -> np.ndarray:
        """Simulate an open-loop trajectory.

        Parameters
        ----------
        x0 : np.ndarray, shape (6,)
            Initial state.
        u_seq : np.ndarray, shape (T, 4)
            Sequence of T control inputs.

        Returns
        -------
        traj : np.ndarray, shape (T+1, 6)
            State trajectory including x0 at row 0.

        TODO: implement (Phase 1)
        """
        raise NotImplementedError

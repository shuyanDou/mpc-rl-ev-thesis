"""Planar double-track vehicle dynamics model (CasADi symbolic).

Implements the continuous-time equations of motion from:
    Wenliang 2020 IEEE TVT, eq. (1)–(10) (tyre kinematics + Dugoff forces)
    and eq. (17a–c) (state-space formulation with over-actuation).

State vector  x = [vx, vy, omega_z, psi, X, Y]   (6 states)
Control vector u = [delta_f, Fxd, Fyd, Mzd]       (4 inputs, OLTV upper level)

    vx      – longitudinal velocity in body frame   [m/s]
    vy      – lateral velocity in body frame         [m/s]
    omega_z – yaw rate                               [rad/s]
    psi     – yaw angle (global)                     [rad]
    X       – global longitudinal position           [m]
    Y       – global lateral position                [m]

    delta_f – front steering angle                   [rad]
    Fxd     – desired total longitudinal force       [N]
    Fyd     – desired total lateral force            [N]
    Mzd     – desired yaw moment (DYC)               [N·m]
"""

from __future__ import annotations

import casadi

from leap_ev.vehicle.params import VehicleParams
from leap_ev.vehicle.tyre import TyreModel

N_STATE = 6
N_CONTROL = 4  # [delta_f, Fxd, Fyd, Mzd]


class PlanarDoubleTrackModel:
    """Symbolic planar double-track model built with CasADi MX.

    Parameters
    ----------
    params : VehicleParams
        Physical vehicle parameters (Table I, Wenliang 2020).
    tyre : TyreModel
        Tyre force model instance (e.g. DugoffTyre).
    """

    def __init__(self, params: VehicleParams, tyre: TyreModel) -> None:
        self.params = params
        self.tyre = tyre
        self._f: casadi.Function | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def continuous_dynamics(
        self,
        x: casadi.MX,
        u: casadi.MX,
    ) -> casadi.MX:
        """Return x_dot = f(x, u) as a CasADi MX expression.

        Parameters
        ----------
        x : casadi.MX, shape (6,)
            State [vx, vy, omega_z, psi, X, Y].
        u : casadi.MX, shape (4,)
            Control [delta_f, Fxd, Fyd, Mzd].

        Returns
        -------
        x_dot : casadi.MX, shape (6,)
            Time derivative of state vector.

        TODO: implement equations (1)–(10) and (17a–c) (Phase 1)
        """
        raise NotImplementedError

    def build_casadi_function(self) -> casadi.Function:
        """Compile continuous_dynamics into a named CasADi Function.

        Returns
        -------
        casadi.Function
            f(x, u) -> x_dot, suitable for use in acados OCP or RK4 integrator.

        TODO: implement (Phase 1)
        """
        raise NotImplementedError

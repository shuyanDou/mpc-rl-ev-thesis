"""DLC (Double Lane Change) reference trajectory generator.

Generates a kinematically consistent reference for the ISO 3888-1:1999
double lane change manoeuvre.

Cone layout (ISO 3888-1, Section 4, Table 1) — approximate gate centres:
  Entry straight : X ∈ [0, 12] m
  Lane-change 1  : X ∈ [12, 13.5] m  (transition, width 3 m + car width)
  Lane 2         : X ∈ [13.5, 57] m
  Lane-change 2  : X ∈ [57, 58.5] m  (transition back)
  Exit straight  : X ∈ [58.5, 125] m

Reference columns follow base.py convention:
  col 0 : omega_z_ref  [rad/s]
  col 1 : beta_ref     [rad]
  col 2 : psi_ref      [rad]
  col 3 : Y_ref        [m]
  col 4 : vx_ref       [m/s]

Internal helpers implement Wenliang 2020 IEEE TVT, eq. (21)–(25):
  _compute_reference_yaw_rate   – eq. (21)–(22)
  _compute_reference_sideslip   – eq. (23)–(25)
"""

from __future__ import annotations

import numpy as np

from leap_ev.vehicle.params import VehicleParams


def generate_dlc_reference(
    vx_target: float,
    mu: float,
    params: VehicleParams,
    track_length: float = 125.0,
    dt: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a DLC reference trajectory at constant longitudinal speed.

    Parameters
    ----------
    vx_target : float
        Target longitudinal speed [m/s].
    mu : float
        Road–tyre friction coefficient [-].
    params : VehicleParams
        Vehicle parameters (needed for eq. 21–25).
    track_length : float
        Total track length [m].  Default 125 m (ISO 3888-1).
    dt : float
        Time step [s].

    Returns
    -------
    t_array : np.ndarray, shape (T,)
        Time stamps [s].
    ref_array : np.ndarray, shape (T, 5)
        Reference trajectory; columns follow base.py convention.

    TODO: implement (Phase 1)
    """
    raise NotImplementedError


def _compute_reference_yaw_rate(
    Y_ref: np.ndarray,
    vx: float,
    dt: float,
) -> np.ndarray:
    """Compute reference yaw rate from lateral position profile.

    Implements Wenliang 2020 IEEE TVT, eq. (21)–(22).

    TODO: implement (Phase 1)
    """
    raise NotImplementedError


def _compute_reference_sideslip(
    omega_z_ref: np.ndarray,
    vx: float,
    params: VehicleParams,
    mu: float,
) -> np.ndarray:
    """Compute reference sideslip angle from yaw rate and vehicle parameters.

    Implements Wenliang 2020 IEEE TVT, eq. (23)–(25).

    TODO: implement (Phase 1)
    """
    raise NotImplementedError

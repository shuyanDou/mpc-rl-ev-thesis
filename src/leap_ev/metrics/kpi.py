"""Key performance indicators for MPC and RL evaluation.

All functions are Phase 1 stubs.  Signatures are stable and must not change
without updating experiment scripts and the hybrid controller interface.

KPIs correspond to Wenliang 2020 IEEE TVT, Section IV:
  - passing_velocity   : primary DLC metric (Table II)
  - rms/max tracking   : trajectory accuracy
  - tyre_utilization   : eq. (35), friction circle usage
  - solver_time_stats  : real-time feasibility audit
"""

from __future__ import annotations

import numpy as np

from leap_ev.controllers.base import ControlResult


def passing_velocity(
    trajectory: np.ndarray,
    cones: np.ndarray,
) -> float | None:
    """Maximum entry speed at which the vehicle passes all DLC cones.

    Parameters
    ----------
    trajectory : np.ndarray, shape (T, 6)
        State trajectory [vx, vy, omega_z, psi, X, Y].
    cones : np.ndarray, shape (N_cones, 2)
        Cone positions (X, Y) in global frame.

    Returns
    -------
    float or None
        Maximum passing speed [m/s], or None if the vehicle hits a cone.

    TODO: implement (Phase 1)
    """
    raise NotImplementedError


def rms_tracking_error(
    traj: np.ndarray,
    ref: np.ndarray,
    field: str,
) -> float:
    """Root-mean-square tracking error for a named signal.

    Parameters
    ----------
    traj : np.ndarray, shape (T, n)
    ref  : np.ndarray, shape (T, n)
    field : str
        One of "omega_z", "beta", "psi", "Y", "vx".

    Returns
    -------
    float  RMS error [signal units]

    TODO: implement (Phase 1)
    """
    raise NotImplementedError


def max_tracking_error(
    traj: np.ndarray,
    ref: np.ndarray,
    field: str,
) -> float:
    """Peak absolute tracking error for a named signal.

    TODO: implement (Phase 1)
    """
    raise NotImplementedError


def tyre_utilization(
    Fx: np.ndarray,
    Fy: np.ndarray,
    Fz: np.ndarray,
    mu: float,
) -> np.ndarray:
    """Tyre friction circle utilisation ratio.

    Implements Wenliang 2020 IEEE TVT, eq. (35):
        rho_i = sqrt(Fx_i² + Fy_i²) / (mu * Fz_i)

    Parameters
    ----------
    Fx, Fy : np.ndarray, shape (T, 4)
        Longitudinal and lateral tyre forces per wheel per timestep [N].
    Fz : np.ndarray, shape (T, 4)
        Normal loads per wheel per timestep [N].
    mu : float
        Road friction coefficient [-].

    Returns
    -------
    rho : np.ndarray, shape (T, 4)
        Utilisation ratio (0 = no load, 1 = at friction limit).

    TODO: implement (Phase 1)
    """
    raise NotImplementedError


def solver_time_stats(results: list[ControlResult]) -> dict:
    """Summarise acados solver timing over a closed-loop run.

    Parameters
    ----------
    results : list[ControlResult]
        One ControlResult per timestep from a closed-loop experiment.

    Returns
    -------
    dict with keys:
        "mean_ms"   : float  – mean solve time [ms]
        "max_ms"    : float  – worst-case solve time [ms]
        "p99_ms"    : float  – 99th-percentile solve time [ms]
        "n_failed"  : int    – number of timesteps with solver_status != 0

    TODO: implement (Phase 1)
    """
    raise NotImplementedError

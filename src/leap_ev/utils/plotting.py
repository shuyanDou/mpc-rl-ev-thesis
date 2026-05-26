"""Plotting utilities for trajectory, time-series and stability analysis.

All functions accept an optional ax argument for embedding in larger figures.
When ax is None a new figure is created and (fig, ax) is returned.
Style convention: matplotlib with default rcParams; no seaborn dependency.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def plot_xy_trajectory(
    traj: np.ndarray,
    ref: np.ndarray,
    cones: np.ndarray | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot vehicle X–Y path against reference and optional cone layout.

    Parameters
    ----------
    traj : np.ndarray, shape (T, 6)
        State trajectory [vx, vy, omega_z, psi, X, Y].
    ref : np.ndarray, shape (T, 5)
        Reference [omega_z, beta, psi, Y, vx]; X reconstructed from vx·dt.
    cones : np.ndarray or None, shape (N, 2)
        Cone positions (X, Y) [m].
    ax : matplotlib Axes or None

    Returns
    -------
    (fig, ax)

    TODO: implement (Phase 1)
    """
    raise NotImplementedError


def plot_time_series(
    t: np.ndarray,
    signals: dict[str, np.ndarray],
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot multiple named signals on a shared time axis.

    Parameters
    ----------
    t : np.ndarray, shape (T,)
        Time vector [s].
    signals : dict[str, np.ndarray]
        Mapping signal_name -> array of shape (T,).
    ax : matplotlib Axes or None

    Returns
    -------
    (fig, ax)

    TODO: implement (Phase 1)
    """
    raise NotImplementedError


def plot_yaw_rate_and_sideslip(
    t: np.ndarray,
    omega_z: np.ndarray,
    beta: np.ndarray,
    limits: dict[str, float] | None = None,
) -> tuple[Figure, Any]:
    """Plot omega_z and beta on separate axes with optional saturation limits.

    Parameters
    ----------
    t : np.ndarray, shape (T,)
        Time vector [s].
    omega_z : np.ndarray, shape (T,)
        Yaw rate [rad/s].
    beta : np.ndarray, shape (T,)
        Sideslip angle [rad].
    limits : dict or None
        Optional keys "omega_z_max", "beta_max" [same units as signals].

    Returns
    -------
    (fig, axes)  where axes is an array of two Axes objects

    TODO: implement (Phase 1)
    """
    raise NotImplementedError

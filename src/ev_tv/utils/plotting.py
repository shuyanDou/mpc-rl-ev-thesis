"""Plotting helpers for the Frenet pure-MPC experiments.

Style convention: matplotlib with default rcParams; no seaborn dependency.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure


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
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 4))
    else:
        fig = ax.figure
    for label, y in signals.items():
        ax.plot(t, y, label=label)
    ax.set_xlabel("t [s]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig, ax


def plot_frenet_run(
    track: Any,
    s: np.ndarray,
    n: np.ndarray,
    v: np.ndarray,
    delta: np.ndarray,
    a_lat: np.ndarray,
    t: np.ndarray,
) -> tuple[Figure, Any]:
    """Four-panel summary of a single closed-loop run on a Frenet track.

    Panels: (1) Cartesian centerline + lane edges + driven path,
    (2) speed v(t), (3) lateral offset n(t) with ±n_max band,
    (4) steering delta(t) and lateral accel a_lat(t).

    Works for any track exposing ``centerline_xy``, ``boundary_xy`` and
    ``frenet_to_cartesian`` (``CircleTrack`` or ``SplineTrack``).
    """
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))

    # (1) Cartesian path.
    cx, cy = track.centerline_xy()
    (ix, iy), (ox, oy) = track.boundary_xy()
    px, py, _ = track.frenet_to_cartesian(s, n)
    ax = axs[0, 0]
    ax.plot(cx, cy, "k--", lw=1, label="centerline")
    ax.plot(ix, iy, color="0.6", lw=0.8)
    ax.plot(ox, oy, color="0.6", lw=0.8, label="lane edges")
    ax.plot(px, py, "b-", lw=1.5, label="vehicle")
    ax.set_aspect("equal")
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
    ax.set_title("Track — path"); ax.legend(); ax.grid(True, alpha=0.3)

    # (2) Speed.
    ax = axs[0, 1]
    ax.plot(t, v, "b-")
    ax.set_xlabel("t [s]"); ax.set_ylabel("v [m/s]")
    ax.set_title("Speed"); ax.grid(True, alpha=0.3)

    # (3) Lateral offset.
    ax = axs[1, 0]
    ax.plot(t, n, "b-")
    ax.axhline(track.n_max, color="r", ls="--", lw=0.8)
    ax.axhline(-track.n_max, color="r", ls="--", lw=0.8, label="±n_max")
    ax.set_xlabel("t [s]"); ax.set_ylabel("n [m]")
    ax.set_title("Lateral offset from centerline"); ax.legend(); ax.grid(True, alpha=0.3)

    # (4) Steering + lateral accel.
    ax = axs[1, 1]
    ax.plot(t, np.degrees(delta), "g-", label="delta [deg]")
    ax.plot(t, a_lat, "m-", label="a_lat [m/s²]")
    ax.set_xlabel("t [s]")
    ax.set_title("Steering & lateral acceleration"); ax.legend(); ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig, axs

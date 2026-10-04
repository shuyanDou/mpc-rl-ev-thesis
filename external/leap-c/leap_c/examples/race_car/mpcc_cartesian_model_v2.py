"""Corrected Cartesian path geometry and direct-progress MPCC v2 model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import casadi as ca
import numpy as np

from leap_c.examples.race_car.bicycle_model import (
    DEFAULT_TRACK_FILE,
    VEHICLE_PARAMS_DEFAULT,
    get_track,
)


@dataclass(frozen=True)
class CartesianMpccV2TrackGeometry:
    xref: ca.Function
    yref: ca.Function
    psiref: ca.Function
    kapparef: ca.Function
    pathlength: float


def build_cartesian_mpcc_path_splines_v2(
    track_file: Path = DEFAULT_TRACK_FILE,
) -> CartesianMpccV2TrackGeometry:
    """Tile exactly one previous/current/next lap on a common sample index.

    The original Cartesian builder offsets its negative ``s`` slice by one
    sample relative to the x/y/psi/kappa slices.  Here every geometry value at
    index ``j`` is paired with exactly ``s[j] +/- pathlength``.
    """

    s, x, y, psi, kappa = get_track(track_file)
    psi = np.unwrap(psi)
    pathlength = float(s[-1])
    dpsi_lap = float(psi[-1] - psi[0])

    # Exclude the duplicated end/start sample in the neighbouring laps so the
    # interpolation grid remains strictly increasing.
    s_full = np.concatenate((s[:-1] - pathlength, s, s[1:] + pathlength))
    x_full = np.concatenate((x[:-1], x, x[1:]))
    y_full = np.concatenate((y[:-1], y, y[1:]))
    psi_full = np.concatenate((psi[:-1] - dpsi_lap, psi, psi[1:] + dpsi_lap))
    kappa_full = np.concatenate((kappa[:-1], kappa, kappa[1:]))

    if not np.all(np.diff(s_full) > 0.0):
        raise ValueError("Cartesian MPCC v2 spline grid must be strictly increasing")

    return CartesianMpccV2TrackGeometry(
        xref=ca.interpolant("xref_s_mpcc_v2", "bspline", [s_full], x_full),
        yref=ca.interpolant("yref_s_mpcc_v2", "bspline", [s_full], y_full),
        psiref=ca.interpolant("psiref_s_mpcc_v2", "bspline", [s_full], psi_full),
        kapparef=ca.interpolant("kapparef_s_mpcc_v2", "bspline", [s_full], kappa_full),
        pathlength=pathlength,
    )


def define_f_expl_mpcc_v2_cartesian(
    x: ca.SX,
    u: ca.SX,
    vehicle_params: dict[str, float] | None = None,
) -> ca.SX:
    """State ``[x,y,psi,v,D,delta,theta]``, input ``[derD,derDelta,v_theta]``."""

    vp = VEHICLE_PARAMS_DEFAULT if vehicle_params is None else vehicle_params
    m, C1, C2 = vp["m"], vp["C1"], vp["C2"]
    psi, v, D, delta = x[2], x[3], x[4], x[5]
    Fxd = (
        (vp["Cm1"] - vp["Cm2"] * v) * D
        - vp["Cr2"] * v * v
        - vp["Cr0"] * ca.tanh(5.0 * v)
    )
    return ca.vertcat(
        v * ca.cos(psi + C1 * delta),
        v * ca.sin(psi + C1 * delta),
        v * C2 * delta,
        Fxd / m * ca.cos(C1 * delta),
        u[0],
        u[1],
        u[2],
    )


def contour_lag_errors_v2_cartesian(
    x: ca.SX, geom: CartesianMpccV2TrackGeometry
) -> tuple[ca.SX, ca.SX]:
    theta = x[6]
    psi_ref = geom.psiref(theta)
    ex = x[0] - geom.xref(theta)
    ey = x[1] - geom.yref(theta)
    e_l = ca.cos(psi_ref) * ex + ca.sin(psi_ref) * ey
    e_c = -ca.sin(psi_ref) * ex + ca.cos(psi_ref) * ey
    return e_c, e_l


def frenet_obs_to_cartesian_mpcc_v2_state(
    obs: np.ndarray, geom: CartesianMpccV2TrackGeometry
) -> np.ndarray:
    """Convert the environment observation on the same extended spline branch."""

    arr = np.atleast_2d(np.asarray(obs, dtype=np.float64))
    out = np.empty((arr.shape[0], 7), dtype=np.float64)
    for i, (s, n, alpha, v, D, delta) in enumerate(arr[:, :6]):
        xr = float(geom.xref(s))
        yr = float(geom.yref(s))
        psi_ref = float(geom.psiref(s))
        out[i] = np.array(
            [
                xr - n * np.sin(psi_ref),
                yr + n * np.cos(psi_ref),
                psi_ref + alpha,
                v,
                D,
                delta,
                s,
            ]
        )
    return out

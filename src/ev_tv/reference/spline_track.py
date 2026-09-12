"""Varying-curvature closed track in Frenet coordinates (curvature B-spline).

This is the race-track analogue of :class:`ev_tv.reference.circle_track.CircleTrack`
(constant curvature): a closed circuit with straights and bends of differing
radius, represented by a curvature profile ``kappa(s)`` built as a CasADi
B-spline. It exposes the *same* interface CircleTrack does
(``curvature_casadi``, ``pathlength``, ``n_max``, ``frenet_to_cartesian``,
``centerline_xy``, ``boundary_xy``), so the OCP in
:mod:`ev_tv.controllers.frenet_mpc` and the env in
:mod:`ev_tv.envs.circle_env` reuse it unchanged — the circle is just the
constant-``kappa`` special case.

The geometry is the leap-c race_car ``LMS_Track.txt`` (vendored under
``assets/``) scaled up to passenger-EV dimensions: scaling all positions by
``scale`` multiplies arc length by ``scale`` and divides curvature by ``scale``
(turn radius ``R = 1/|kappa|`` grows by ``scale``). The spline-building and
Frenet->Cartesian routines are ported from race_car ``bicycle_model.py``.
"""

from __future__ import annotations

from pathlib import Path

import casadi as ca
import numpy as np

_ASSETS_DIR = Path(__file__).parent / "assets"
_LMS_TRACK_FILE = _ASSETS_DIR / "LMS_Track.txt"


class SplineTrack:
    """Closed track defined by samples ``(s, x, y, psi, kappa)`` of the centerline."""

    def __init__(
        self,
        s: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        psi: np.ndarray,
        kappa: np.ndarray,
        n_max: float = 1.75,
    ) -> None:
        self.sref = np.asarray(s, dtype=float)
        self.xref = np.asarray(x, dtype=float)
        self.yref = np.asarray(y, dtype=float)
        self.psiref = np.asarray(psi, dtype=float)
        self.kapparef = np.asarray(kappa, dtype=float)
        self.n_max = n_max
        if self.sref.size < 81:
            raise ValueError("SplineTrack needs >= 81 samples for the wrap-around spline")
        self._kappa_fn = self._build_curvature_spline()

    @property
    def pathlength(self) -> float:
        """Centerline length of one lap [m]."""
        return float(self.sref[-1])

    def curvature_casadi(self) -> ca.Function:
        """CasADi B-spline ``kappa(s)`` (valid slightly before s=0 and past one lap)."""
        return self._kappa_fn

    def _build_curvature_spline(self) -> ca.Function:
        """Port of race_car ``build_curvature_spline``: wrap-around extended B-spline."""
        s0 = self.sref.copy()
        kapparef = self.kapparef.copy()
        length = len(s0)
        # Extend one lap forward (MPC looks past the finish line)...
        s0 = np.append(s0, s0[length - 1] + s0[1:length])
        kapparef = np.append(kapparef, kapparef[1:length])
        # ...and ~80 samples backward (valid for s slightly < 0).
        s0 = np.append(-s0[length - 2] + s0[length - 81 : length - 2], s0)
        kapparef = np.append(kapparef[length - 80 : length - 1], kapparef)
        return ca.interpolant("kapparef_s", "bspline", [s0], kapparef)

    def frenet_to_cartesian(
        self,
        s: np.ndarray | float,
        n: np.ndarray | float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map Frenet ``(s, n)`` to Cartesian ``(x, y, psi_track)`` (linear interp)."""
        sref, xref, yref, psiref = self.sref, self.xref, self.yref, self.psiref
        tracklength = sref[-1]
        s_mod = np.atleast_1d(np.asarray(s, dtype=float)) % tracklength
        n_arr = np.atleast_1d(np.asarray(n, dtype=float))

        idx = np.searchsorted(sref, s_mod, side="right") - 1
        idx = np.clip(idx, 0, sref.size - 2)
        idx_next = idx + 1
        seg = sref[idx_next] - sref[idx]
        seg = np.where(seg > 1e-12, seg, 1e-12)
        t = (s_mod - sref[idx]) / seg

        x0 = (1 - t) * xref[idx] + t * xref[idx_next]
        y0 = (1 - t) * yref[idx] + t * yref[idx_next]
        psi0 = (1 - t) * psiref[idx] + t * psiref[idx_next]
        x = x0 - n_arr * np.sin(psi0)
        y = y0 + n_arr * np.cos(psi0)
        return x, y, psi0

    def centerline_xy(self, num: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return the centerline samples ``(x, y)`` (``num`` ignored; uses samples)."""
        return self.xref.copy(), self.yref.copy()

    def boundary_xy(self, num: int | None = None) -> tuple[tuple, tuple]:
        """Return ``((x_in, y_in), (x_out, y_out))`` lane edges at ``±n_max``."""
        inner = self.frenet_to_cartesian(self.sref, np.full_like(self.sref, self.n_max))[:2]
        outer = self.frenet_to_cartesian(self.sref, np.full_like(self.sref, -self.n_max))[:2]
        return inner, outer


def load_lms_track(
    scale: float = 120.0,
    n_max: float = 0.8,
    track_file: str | Path | None = None,
) -> SplineTrack:
    """Load the race_car LMS track, scaled to passenger-EV dimensions.

    Parameters
    ----------
    scale : float
        Geometric scale factor. The RC track has 0.25 m turn radii; ``scale=120``
        gives ~30 m turns and an ~1.05 km lap (``v_corner=sqrt(a_lat*R)≈11 m/s``).
    n_max : float
        Lane half-width [m].
    track_file : path or None
        Override the default vendored ``assets/LMS_Track.txt``.
    """
    path = Path(track_file) if track_file is not None else _LMS_TRACK_FILE
    s, x, y, psi, kappa = np.loadtxt(path).T
    return SplineTrack(scale * s, scale * x, scale * y, psi, kappa / scale, n_max=n_max)

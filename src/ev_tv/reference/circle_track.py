"""Constant-curvature circular track in Frenet coordinates.

Replaces the race_car ``LMS_Track.txt`` + B-spline machinery: a pure circle has
constant curvature ``kappa(s) = 1/R``, so the curvature "spline" collapses to a
constant and the Frenet->Cartesian map is analytic.

Sign / placement convention
---------------------------
The centerline starts at the origin heading +x and turns *left* (CCW) with
curvature ``+1/R`` about the center ``(0, R)``::

    theta(s) = s / R
    psi(s)   = theta                     (track tangent heading)
    x0(s)    = R sin(theta)
    y0(s)    = R (1 - cos(theta))

A lateral offset ``n`` is applied perpendicular to the tangent (same formula as
race_car ``frenet_to_cartesian``); ``n > 0`` moves toward the inside of the bend
(toward the center ``(0, R)``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import casadi as ca
import numpy as np


@dataclass
class CircleTrack:
    """A circular centerline of radius ``radius`` with lane half-width ``n_max``."""

    radius: float
    n_max: float = 0.8  # lane half-width [m] (~3.5 m lane)

    @property
    def curvature(self) -> float:
        """Constant signed curvature ``1/R`` [1/m]."""
        return 1.0 / self.radius

    @property
    def pathlength(self) -> float:
        """Centerline length of one lap ``2 pi R`` [m]."""
        return 2.0 * math.pi * self.radius

    def curvature_casadi(self) -> ca.Function:
        """CasADi callable ``kappa(s)`` returning the constant ``1/R``.

        Keeps the same call signature as the race_car curvature spline so the
        dynamics in :mod:`ev_tv.vehicle.frenet_kinematic` are reused unchanged.
        """
        s = ca.SX.sym("s")
        return ca.Function("kappa", [s], [ca.SX(self.curvature)])

    def frenet_to_cartesian(
        self,
        s: np.ndarray | float,
        n: np.ndarray | float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map Frenet ``(s, n)`` to Cartesian ``(x, y, psi_track)``. Vectorised."""
        theta = np.atleast_1d(np.asarray(s, dtype=float)) / self.radius
        n_arr = np.atleast_1d(np.asarray(n, dtype=float))
        psi0 = theta
        x0 = self.radius * np.sin(theta)
        y0 = self.radius * (1.0 - np.cos(theta))
        x = x0 - n_arr * np.sin(psi0)
        y = y0 + n_arr * np.cos(psi0)
        return x, y, psi0

    def centerline_xy(self, num: int = 400) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(x, y)`` samples of the centerline over one lap (for plots)."""
        s = np.linspace(0.0, self.pathlength, num)
        x, y, _ = self.frenet_to_cartesian(s, np.zeros_like(s))
        return x, y

    def boundary_xy(self, num: int = 400) -> tuple[tuple, tuple]:
        """Return ``((x_in, y_in), (x_out, y_out))`` lane edges at ``±n_max``."""
        s = np.linspace(0.0, self.pathlength, num)
        inner = self.frenet_to_cartesian(s, np.full_like(s, self.n_max))[:2]
        outer = self.frenet_to_cartesian(s, np.full_like(s, -self.n_max))[:2]
        return inner, outer

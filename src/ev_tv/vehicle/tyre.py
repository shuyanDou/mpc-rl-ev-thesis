"""Combined-slip brush tyre forces for the four-wheel EV plant.

The cubic brush saturation is the same polynomial used by the supplied group
``tireForcesBrush.m`` model.  The planar plant omits wheel-speed states, so the
longitudinal input is a requested contact force rather than a slip ratio.  The
requested longitudinal force and the linear lateral force are saturated together;
this retains the physically important friction sharing without inventing wheel-speed
dynamics that are outside the declared model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TyreForceResult:
    fx: np.ndarray
    fy: np.ndarray
    utilization: np.ndarray
    saturated: np.ndarray


class BrushTyre:
    """Static combined-slip brush model with a friction-circle limit."""

    def forces(
        self,
        alpha: np.ndarray | float,
        fx_request: np.ndarray | float,
        normal_load: np.ndarray | float,
        mu: np.ndarray | float,
        cornering_stiffness: np.ndarray | float,
    ) -> TyreForceResult:
        """Return longitudinal/lateral tyre forces in each wheel frame.

        ``alpha`` is positive when the wheel points left of its velocity vector;
        positive alpha therefore produces positive lateral force.  Inputs broadcast
        following NumPy rules.
        """
        alpha, fx_request, normal_load, mu, stiffness = np.broadcast_arrays(
            np.asarray(alpha, dtype=float),
            np.asarray(fx_request, dtype=float),
            np.asarray(normal_load, dtype=float),
            np.asarray(mu, dtype=float),
            np.asarray(cornering_stiffness, dtype=float),
        )
        if np.any(normal_load <= 0) or np.any(mu <= 0) or np.any(stiffness <= 0):
            raise ValueError("normal load, friction, and cornering stiffness must be positive")

        fy_linear = stiffness * np.tan(alpha)
        demand = np.hypot(fx_request, fy_linear)
        limit = mu * normal_load

        # Fiala/brush cubic transition.  It reaches the Coulomb limit continuously
        # at demand == 3*limit and stays on the friction circle thereafter.
        q = np.minimum(demand, 3.0 * limit)
        magnitude = q - q**2 / (3.0 * limit) + q**3 / (27.0 * limit**2)
        magnitude = np.where(demand >= 3.0 * limit, limit, magnitude)
        scale = np.divide(magnitude, demand, out=np.ones_like(demand), where=demand > 1e-12)

        fx = fx_request * scale
        fy = fy_linear * scale
        utilization = np.hypot(fx, fy) / limit
        return TyreForceResult(
            fx=fx,
            fy=fy,
            utilization=utilization,
            saturated=demand >= 3.0 * limit,
        )

"""exp10's copy of ``create_mpcc_v2_mu_only_params`` (checklist 16 + user decision on the box).

`leap_c` is NOT modified. The upstream factory is copied here verbatim except for two
deliberate changes, both forced by the measured safe-mu set:

1. Upstream asserts ``0 < low <= MU <= high`` with ``MU = 0.1``. The scan
   (docs/04_mu_scan.md) shows mu = 0.1 runs off the track at dt = 0.1 / N = 20, so the
   chosen actor box [0.03, 0.09] cannot contain it. That assert is replaced by one that
   only demands a positive, increasing box containing the requested default.
2. The default (== the residual anchor the actor learns an offset from, and the value
   ``learnable_default_flat`` returns) becomes a caller-supplied ``mu_default`` instead of
   the hard-coded 0.1. Leaving it at 0.1 would put the anchor OUTSIDE the box and trip
   ``SquashedGaussian.inverse``'s bounds assertion.

Everything else -- which weights are learnable, which are compile-time fixed, and their
numeric values -- is unchanged, so the generated OCP is the same problem exp09 solved.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from leap_c.examples.race_car.mpcc_acados_ocp_v2 import (
    MU,
    Q_C,
    Q_E_C,
    Q_E_L,
    Q_L,
    R_DER_D,
    R_DER_DELTA,
)
from leap_c.ocp.acados.parameters import AcadosParameter

UPSTREAM_MU_DEFAULT = MU  # 0.1; kept only so the deviation is visible in run_config.json


def create_exp10_mu_only_params(
    mu_bounds: tuple[float, float],
    mu_default: float,
) -> list[AcadosParameter]:
    """Expose ``mu`` alone; every other MPCC v2 weight stays fixed at its validated default."""
    low, high = map(float, mu_bounds)
    mu_default = float(mu_default)
    if not 0.0 < low <= mu_default <= high or low >= high:
        raise ValueError(
            f"mu_bounds must be positive, increasing and contain mu_default; "
            f"got bounds=({low}, {high}) default={mu_default}"
        )

    def fixed(name: str, value: np.ndarray | float) -> AcadosParameter:
        return AcadosParameter(name, default=np.atleast_1d(np.asarray(value, dtype=np.float64)))

    return [
        fixed("q_c_sqrt", np.sqrt(Q_C)),
        fixed("q_l_sqrt", np.sqrt(Q_L)),
        AcadosParameter(
            "mu",
            default=np.array([mu_default], dtype=np.float64),
            space=gym.spaces.Box(
                low=np.array([low], dtype=np.float64),
                high=np.array([high], dtype=np.float64),
                dtype=np.float64,
            ),
            interface="learnable",
            splits="global",
        ),
        fixed("r_diag_sqrt", np.sqrt(np.array([R_DER_D, R_DER_DELTA]))),
        fixed("q_e_c_sqrt", np.sqrt(Q_E_C)),
        fixed("q_e_l_sqrt", np.sqrt(Q_E_L)),
    ]

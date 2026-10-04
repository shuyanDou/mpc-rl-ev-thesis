"""Learnable fixed-baseline weight interface for direct-progress MPCC v2."""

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


MPCC_V2_WEIGHT_DIM = 7
"""q_c, q_l, mu, two physical input-rate weights, q_e_c, q_e_l."""


def create_mpcc_v2_weight_params(relative_range: float = 0.2) -> list[AcadosParameter]:
    """Expose only weights that remain in the validated direct-progress OCP.

    The old nine-dimensional formulation included ``dv_theta`` regularisation
    and terminal ``v_theta-v_target`` progress tracking.  Both terms were
    intentionally removed in steps 2/3, so the corrected interface has seven
    dimensions and does not silently reintroduce them.
    """

    if not 0.0 < relative_range < 1.0:
        raise ValueError("relative_range must lie in (0, 1)")

    def scalar(name: str, default_value: float) -> AcadosParameter:
        default = np.array([default_value], dtype=np.float64)
        return AcadosParameter(
            name,
            default=default,
            space=gym.spaces.Box(
                low=(1.0 - relative_range) * default,
                high=(1.0 + relative_range) * default,
                dtype=np.float64,
            ),
            interface="learnable",
            splits="global",
        )

    r_default = np.sqrt(np.array([R_DER_D, R_DER_DELTA]))
    return [
        scalar("q_c_sqrt", float(np.sqrt(Q_C))),
        scalar("q_l_sqrt", float(np.sqrt(Q_L))),
        scalar("mu", MU),
        AcadosParameter(
            "r_diag_sqrt",
            default=r_default,
            space=gym.spaces.Box(
                low=(1.0 - relative_range) * r_default,
                high=(1.0 + relative_range) * r_default,
                dtype=np.float64,
            ),
            interface="learnable",
            splits="global",
        ),
        scalar("q_e_c_sqrt", float(np.sqrt(Q_E_C))),
        scalar("q_e_l_sqrt", float(np.sqrt(Q_E_L))),
    ]


MPCC_V2_MU_ONLY_DIM = 1
"""Only the progress weight ``mu`` is learnable; the other six are compile-time constants."""


def create_mpcc_v2_mu_only_params(
    relative_range: float = 0.2,
    mu_bounds: tuple[float, float] | None = None,
) -> list[AcadosParameter]:
    """Expose ``mu`` alone, with every other weight frozen at its validated default.

    ``mu`` is the multiplier on the integral progress term ``-mu * v_theta`` -- the single
    knob that trades lap progress against the contour/lag penalties, so it is the natural
    one-dimensional slice of the seven-weight interface.  The remaining weights use
    ``interface="fix"``, which makes ``AcadosParameterManager.get`` return their numeric
    default: they are baked into the generated code rather than being runtime parameters,
    so the policy's action space is exactly one number.
    """

    if not 0.0 < relative_range < 1.0:
        raise ValueError("relative_range must lie in (0, 1)")

    def fixed(name: str, value: np.ndarray | float) -> AcadosParameter:
        return AcadosParameter(name, default=np.atleast_1d(np.asarray(value, dtype=np.float64)))

    mu_default = np.array([MU], dtype=np.float64)
    if mu_bounds is None:
        mu_low = (1.0 - relative_range) * mu_default
        mu_high = (1.0 + relative_range) * mu_default
    else:
        low, high = map(float, mu_bounds)
        if not 0.0 < low <= MU <= high or low >= high:
            raise ValueError("mu_bounds must be positive, increasing, and contain MU")
        mu_low = np.array([low], dtype=np.float64)
        mu_high = np.array([high], dtype=np.float64)
    return [
        fixed("q_c_sqrt", np.sqrt(Q_C)),
        fixed("q_l_sqrt", np.sqrt(Q_L)),
        AcadosParameter(
            "mu",
            default=mu_default,
            space=gym.spaces.Box(
                low=mu_low,
                high=mu_high,
                dtype=np.float64,
            ),
            interface="learnable",
            splits="global",
        ),
        fixed("r_diag_sqrt", np.sqrt(np.array([R_DER_D, R_DER_DELTA]))),
        fixed("q_e_c_sqrt", np.sqrt(Q_E_C)),
        fixed("q_e_l_sqrt", np.sqrt(Q_E_L)),
    ]

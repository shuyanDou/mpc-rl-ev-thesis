"""RK4 integrators shared by the OCP (symbolic) and the env plant (numeric).

The symbolic :func:`integrate_erk4` mirrors
``leap_c.examples.utils.casadi.integrate_erk4`` (dropping the ``p`` argument,
since our Frenet OCP carries no acados parameters yet). Using the *same*
continuous dynamics for both the discrete acados model and the numpy RK4 plant
in the environment keeps the plant and the prediction model aligned — exactly
the pattern the leap-c race_car example relies on so that an RL policy later
trains against the dynamics the MPC predicts.
"""

from __future__ import annotations

from collections.abc import Callable

import casadi as ca
import numpy as np


def integrate_erk4(
    f_expl: ca.SX,
    x: ca.SX,
    u: ca.SX,
    dt: float,
    num_substeps: int = 1,
) -> ca.SX:
    """Discretise continuous dynamics ``f_expl`` with explicit RK4 (symbolic).

    Parameters
    ----------
    f_expl : ca.SX
        Continuous dynamics expression ``dx/dt = f(x, u)``.
    x, u : ca.SX
        State and control symbols that ``f_expl`` is built from.
    dt : float
        Integration step.
    num_substeps : int
        Internal RK4 sub-steps over ``dt`` (matches acados ``sim_method_num_steps``).

    Returns
    -------
    ca.SX
        The next-state expression ``x_{k+1}``.
    """
    ode = ca.Function("ode", [x, u], [f_expl])
    h = dt / num_substeps
    x_next = x
    for _ in range(num_substeps):
        k1 = ode(x_next, u)
        k2 = ode(x_next + h / 2 * k1, u)
        k3 = ode(x_next + h / 2 * k2, u)
        k4 = ode(x_next + h * k3, u)
        x_next = x_next + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x_next


def rk4_step(
    f: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x: np.ndarray,
    u: np.ndarray,
    dt: float,
    num_substeps: int = 1,
) -> np.ndarray:
    """Advance the numeric plant one ``dt`` with explicit RK4.

    ``f`` is a numpy-callable ``f(x, u) -> dx`` (e.g. from
    :func:`ev_tv.vehicle.frenet_kinematic.f_explicit_numpy_factory`).
    """
    h = dt / num_substeps
    x_next = np.asarray(x, dtype=float)
    for _ in range(num_substeps):
        k1 = f(x_next, u)
        k2 = f(x_next + h / 2 * k1, u)
        k3 = f(x_next + h / 2 * k2, u)
        k4 = f(x_next + h * k3, u)
        x_next = x_next + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x_next

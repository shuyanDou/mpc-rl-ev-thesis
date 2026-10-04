"""Dynamics-feasible first-horizon initializer for the fixed-weight MPCC v2."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import casadi as ca
import numpy as np
from acados_template import AcadosOcp, AcadosOcpFlattenedIterate

from leap_c.examples.race_car.bicycle_model import (
    ALAT_MAX_DEFAULT,
    DDELTA_MAX_DEFAULT,
    DDELTA_MIN_DEFAULT,
    DEFAULT_TRACK_FILE,
    DELTA_MAX_DEFAULT,
    DELTA_MIN_DEFAULT,
    DTHROTTLE_MAX_DEFAULT,
    DTHROTTLE_MIN_DEFAULT,
    THROTTLE_MAX_DEFAULT,
    THROTTLE_MIN_DEFAULT,
    VEHICLE_PARAMS_DEFAULT,
    build_curvature_spline,
)
from leap_c.ocp.acados.data import AcadosOcpSolverInput
from leap_c.ocp.acados.initializer import AcadosDiffMpcInitializer


class FrenetMpccV2FeasibleInitializer(AcadosDiffMpcInitializer):
    """Roll out the exact discrete model under a conservative forward controller.

    The initial primal trajectory therefore satisfies every shooting equality.
    It also respects input bounds and steers approximately at the local
    centre-line curvature.  This initializer is used for the first solve and as
    the retry fallback; it is intentionally independent of learned weights.
    """

    def __init__(
        self,
        ocp: AcadosOcp,
        *,
        track_file: Path = DEFAULT_TRACK_FILE,
        target_speed: float = 1.2,
        v_theta_max: float = 5.0,
    ) -> None:
        # Creating a default iterate calls ``ocp.make_consistent()``.  Doing
        # that before AcadosDiffMpc generates its solvers makes this acados
        # version run consistency processing twice and breaks template
        # rendering, so defer it until the first actual initialization.
        self._ocp = ocp
        self._template: AcadosOcpFlattenedIterate | None = None
        self._N = int(ocp.solver_options.N_horizon)
        self._dt = float(ocp.solver_options.tf) / self._N
        self._target_speed = target_speed
        self._v_theta_max = v_theta_max
        self._kappa, _ = build_curvature_spline(track_file)
        self._disc_dyn = ca.Function(
            "mpcc_v2_initializer_disc_dyn",
            [ocp.model.x, ocp.model.u, ocp.model.p],
            [ocp.model.disc_dyn_expr],
        )
        self._path_constraints = ca.Function(
            "mpcc_v2_initializer_path_constraints",
            [ocp.model.x, ocp.model.u],
            [ocp.model.con_h_expr],
        )
        self._lh = np.asarray(ocp.constraints.lh)
        self._uh = np.asarray(ocp.constraints.uh)

    def single_iterate(
        self, solver_input: AcadosOcpSolverInput
    ) -> AcadosOcpFlattenedIterate:
        if self._template is None:
            self._template = self._ocp.create_default_initial_iterate().flatten()
        iterate = deepcopy(self._template)
        x = np.asarray(solver_input.x0, dtype=np.float64).copy()
        xs = [x.copy()]
        us: list[np.ndarray] = []

        vp = VEHICLE_PARAMS_DEFAULT
        for _ in range(self._N):
            s, n, alpha, v, D, delta, _theta = x
            kappa = float(self._kappa(s))
            preview_kappa = max(
                abs(float(self._kappa(s + ds)))
                for ds in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
            )

            # At n=alpha=0, delta=kappa/C2 cancels alpha_dot.  Small
            # feedback terms keep the conservative rollout near that manifold.
            delta_ref = np.clip(
                kappa / vp["C2"] - 1.5 * n - 0.35 * alpha,
                DELTA_MIN_DEFAULT,
                DELTA_MAX_DEFAULT,
            )
            der_delta = np.clip(
                (delta_ref - delta) / self._dt,
                DDELTA_MIN_DEFAULT,
                DDELTA_MAX_DEFAULT,
            )

            drag = vp["Cr2"] * v * v + vp["Cr0"] * np.tanh(5.0 * v)
            motor_gain = max(vp["Cm1"] - vp["Cm2"] * v, 1.0e-3)
            D_ff = drag / motor_gain
            curve_speed = np.sqrt(0.75 * ALAT_MAX_DEFAULT / max(preview_kappa, 0.1))
            speed_ref = min(self._target_speed, curve_speed)
            D_ref = np.clip(
                D_ff + 0.8 * (speed_ref - v),
                THROTTLE_MIN_DEFAULT,
                THROTTLE_MAX_DEFAULT,
            )
            der_D = np.clip(
                (D_ref - D) / self._dt,
                DTHROTTLE_MIN_DEFAULT,
                DTHROTTLE_MAX_DEFAULT,
            )

            # Match virtual progress to the current physical Frenet speed.  The
            # car accelerates due to D_ref, so the resulting theta trajectory is
            # nondecreasing and becomes strictly forward after the first stage.
            denom = max(1.0 - kappa * n, 0.2)
            s_dot = v * np.cos(alpha + vp["C1"] * delta) / denom
            v_theta = np.clip(s_dot, 0.0, self._v_theta_max)
            u = np.array([der_D, der_delta, v_theta], dtype=np.float64)
            us.append(u)

            x = np.asarray(self._disc_dyn(x, u, np.empty(0))).reshape(-1)
            # Only suppress round-off below the hard non-reversing bound.
            if -1.0e-12 < x[3] < 0.0:
                x[3] = 0.0
            xs.append(x.copy())

        iterate.x = np.asarray(xs).reshape(-1)
        iterate.u = np.asarray(us).reshape(-1)
        # Path constraints are present at stages 1..N-1 and are soft.  Populate
        # their slacks so the complete primal initial iterate is feasible, not
        # merely the multiple-shooting dynamics.
        h = np.asarray(
            [
                np.asarray(self._path_constraints(xs[k], us[k])).reshape(-1)
                for k in range(1, self._N)
            ]
        )
        sl = np.maximum(self._lh - h, 0.0).reshape(-1)
        su = np.maximum(h - self._uh, 0.0).reshape(-1)
        if sl.size != iterate.sl.size or su.size != iterate.su.size:
            raise RuntimeError("Unexpected MPCC v2 soft-constraint layout")
        iterate.sl = sl
        iterate.su = su
        return iterate

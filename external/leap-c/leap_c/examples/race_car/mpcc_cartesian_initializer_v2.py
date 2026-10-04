"""Feasible first-horizon initializer for Cartesian MPCC v2."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import casadi as ca
import numpy as np
from acados_template import AcadosOcp
from acados_template.acados_ocp_iterate import AcadosOcpFlattenedIterate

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
)
from leap_c.examples.race_car.mpcc_cartesian_model_v2 import (
    build_cartesian_mpcc_path_splines_v2,
)
from leap_c.ocp.acados.data import AcadosOcpSolverInput
from leap_c.ocp.acados.initializer import AcadosDiffMpcInitializer


class CartesianMpccV2FeasibleInitializer(AcadosDiffMpcInitializer):
    def __init__(
        self,
        ocp: AcadosOcp,
        *,
        track_file: Path = DEFAULT_TRACK_FILE,
        target_speed: float = 1.2,
        v_theta_max: float = 5.0,
    ) -> None:
        self._ocp = ocp
        self._template: AcadosOcpFlattenedIterate | None = None
        self._N = int(ocp.solver_options.N_horizon)
        self._dt = float(ocp.solver_options.tf) / self._N
        self._target_speed = target_speed
        self._v_theta_max = v_theta_max
        self._geom = build_cartesian_mpcc_path_splines_v2(track_file)
        self._disc_dyn = ca.Function(
            "mpcc_v2_cart_initializer_disc_dyn",
            [ocp.model.x, ocp.model.u, ocp.model.p],
            [ocp.model.disc_dyn_expr],
        )
        self._path_constraints = ca.Function(
            "mpcc_v2_cart_initializer_h",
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
        state = np.asarray(solver_input.x0, dtype=np.float64).copy()
        xs = [state.copy()]
        us: list[np.ndarray] = []
        vp = VEHICLE_PARAMS_DEFAULT

        for _ in range(self._N):
            xpos, ypos, psi, v, D, delta, theta = state
            psi_ref = float(self._geom.psiref(theta))
            kappa = float(self._geom.kapparef(theta))
            ex = xpos - float(self._geom.xref(theta))
            ey = ypos - float(self._geom.yref(theta))
            e_c = -np.sin(psi_ref) * ex + np.cos(psi_ref) * ey
            alpha = np.arctan2(np.sin(psi - psi_ref), np.cos(psi - psi_ref))

            preview_kappa = max(
                abs(float(self._geom.kapparef(theta + ds)))
                for ds in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
            )
            delta_ref = np.clip(
                kappa / vp["C2"] - 1.5 * e_c - 0.35 * alpha,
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
            v_theta = np.clip(
                v * np.cos(alpha + vp["C1"] * delta), 0.0, self._v_theta_max
            )
            control = np.array([der_D, der_delta, v_theta])
            us.append(control)
            state = np.asarray(
                self._disc_dyn(state, control, np.empty(0))
            ).reshape(-1)
            if -1.0e-12 < state[3] < 0.0:
                state[3] = 0.0
            xs.append(state.copy())

        iterate.x = np.asarray(xs).reshape(-1)
        iterate.u = np.asarray(us).reshape(-1)
        h = np.asarray(
            [
                np.asarray(self._path_constraints(xs[k], us[k])).reshape(-1)
                for k in range(1, self._N)
            ]
        )
        iterate.sl = np.maximum(self._lh - h, 0.0).reshape(-1)
        iterate.su = np.maximum(h - self._uh, 0.0).reshape(-1)
        return iterate

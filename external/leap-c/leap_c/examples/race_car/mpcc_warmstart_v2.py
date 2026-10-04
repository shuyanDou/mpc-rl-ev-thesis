"""Stage-consistent horizon shifting for MPCC v2 closed-loop warm starts."""

from __future__ import annotations

import casadi as ca
import numpy as np
from acados_template import AcadosOcp
from acados_template.acados_ocp_iterate import AcadosOcpFlattenedBatchIterate

from leap_c.ocp.acados.diff_mpc import AcadosDiffMpcCtx


class FrenetMpccV2HorizonShifter:
    """Shift all primal-dual stage fields and extend the terminal state."""

    def __init__(self, ocp: AcadosOcp) -> None:
        self._N = int(ocp.solver_options.N_horizon)
        self._nx = int(ocp.dims.nx)
        self._nu = int(ocp.dims.nu)
        self._nsh = int(np.asarray(ocp.constraints.idxsh).size)
        self._disc_dyn = ca.Function(
            "mpcc_v2_shift_disc_dyn",
            [ocp.model.x, ocp.model.u, ocp.model.p],
            [ocp.model.disc_dyn_expr],
        )
        self._path_constraints = ca.Function(
            "mpcc_v2_shift_path_constraints",
            [ocp.model.x, ocp.model.u],
            [ocp.model.con_h_expr],
        )
        self._lh = np.asarray(ocp.constraints.lh)
        self._uh = np.asarray(ocp.constraints.uh)

    def shift(self, ctx: AcadosDiffMpcCtx, new_x0: np.ndarray) -> AcadosDiffMpcCtx:
        """Return a context whose iterate has moved forward by one stage."""

        old = ctx.iterate
        batch = old.N_batch
        if new_x0.shape != (batch, self._nx):
            raise ValueError(f"Expected new_x0 shape {(batch, self._nx)}, got {new_x0.shape}")

        x_old = old.x.reshape(batch, self._N + 1, self._nx)
        u_old = old.u.reshape(batch, self._N, self._nu)
        x_new = np.empty_like(x_old)
        u_new = np.empty_like(u_old)
        x_new[:, :-1] = x_old[:, 1:]
        x_new[:, 0] = new_x0
        u_new[:, :-1] = u_old[:, 1:]
        u_new[:, -1] = u_old[:, -1]
        for b in range(batch):
            x_new[b, -1] = np.asarray(
                self._disc_dyn(x_old[b, -1], u_new[b, -1], np.empty(0))
            ).reshape(-1)

        pi_old = old.pi.reshape(batch, self._N, self._nx)
        pi_new = np.empty_like(pi_old)
        pi_new[:, :-1] = pi_old[:, 1:]
        pi_new[:, -1] = pi_old[:, -1]

        # This OCP has h/slacks at stages 1..N-1 only.
        sl_old = old.sl.reshape(batch, self._N - 1, self._nsh)
        su_old = old.su.reshape(batch, self._N - 1, self._nsh)
        sl_new = np.empty_like(sl_old)
        su_new = np.empty_like(su_old)
        sl_new[:, :-1] = sl_old[:, 1:]
        su_new[:, :-1] = su_old[:, 1:]
        for b in range(batch):
            h_last = np.asarray(
                self._path_constraints(x_new[b, -2], u_new[b, -2])
            ).reshape(-1)
            sl_new[b, -1] = np.maximum(self._lh - h_last, 0.0)
            su_new[b, -1] = np.maximum(h_last - self._uh, 0.0)

        # lam stage dimensions are 20 at stage 0 (x0 + input bounds), 28
        # at stages 1..N-1 (bounds + h + slack bounds), and 0 terminal.
        lam0_dim = 2 * (self._nx + self._nu)
        lam_mid_dim = 2 * (1 + self._nu + self._nsh + self._nsh)
        expected_lam = lam0_dim + (self._N - 1) * lam_mid_dim
        if old.lam.shape[1] != expected_lam:
            raise RuntimeError("Unexpected MPCC v2 multiplier layout")
        lam_new = np.zeros_like(old.lam)
        mid_old = old.lam[:, lam0_dim:].reshape(batch, self._N - 1, lam_mid_dim)
        mid_new = lam_new[:, lam0_dim:].reshape(batch, self._N - 1, lam_mid_dim)
        mid_new[:, :-1] = mid_old[:, 1:]
        # The last-stage multipliers remain zero for the newly extended stage.

        shifted = AcadosOcpFlattenedBatchIterate(
            x=x_new.reshape(batch, -1),
            u=u_new.reshape(batch, -1),
            z=old.z.copy(),
            sl=sl_new.reshape(batch, -1),
            su=su_new.reshape(batch, -1),
            pi=pi_new.reshape(batch, -1),
            lam=lam_new,
            N_batch=batch,
        )
        return AcadosDiffMpcCtx(
            iterate=shifted,
            status=ctx.status,
            log=ctx.log,
            solver_input=ctx.solver_input,
        )

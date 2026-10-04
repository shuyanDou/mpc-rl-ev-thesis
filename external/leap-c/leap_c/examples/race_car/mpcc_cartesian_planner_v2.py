"""Planner wrapper for the corrected fixed-weight Cartesian MPCC v2."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from leap_c.examples.race_car.bicycle_model import DEFAULT_TRACK_FILE
from leap_c.examples.race_car.mpcc_acados_ocp_v2 import MpccV2NlpSolver
from leap_c.examples.race_car.mpcc_cartesian_acados_ocp_v2 import (
    export_mpcc_v2_cartesian_ocp,
)
from leap_c.examples.race_car.mpcc_cartesian_initializer_v2 import (
    CartesianMpccV2FeasibleInitializer,
)
from leap_c.examples.race_car.mpcc_cartesian_model_v2 import (
    build_cartesian_mpcc_path_splines_v2,
    frenet_obs_to_cartesian_mpcc_v2_state,
)
from leap_c.examples.race_car.mpcc_warmstart_v2 import FrenetMpccV2HorizonShifter
from leap_c.ocp.acados.diff_mpc import AcadosDiffMpcCtx
from leap_c.ocp.acados.parameters import AcadosParameterManager
from leap_c.ocp.acados.planner import AcadosPlanner
from leap_c.ocp.acados.torch import AcadosDiffMpcTorch


@dataclass(kw_only=True)
class CartesianMpccPlannerV2Config:
    N_horizon: int = 50
    T_horizon: float = 1.0
    v_theta_max: float = 5.0
    nlp_solver: MpccV2NlpSolver = "SQP_RTI"
    track_file: Path = field(default_factory=lambda: DEFAULT_TRACK_FILE)
    initializer_target_speed: float = 1.2
    shift_warm_start: bool = True
    n_batch_init: int | None = None
    num_threads_batch_solver: int | None = None
    dtype: torch.dtype | None = None
    verbose: bool = False
    initial_rti_iterations: int = 10


class CartesianMpccPlannerV2(AcadosPlanner[AcadosDiffMpcCtx]):
    def __init__(
        self,
        cfg: CartesianMpccPlannerV2Config | None = None,
        export_directory: Path | None = None,
    ) -> None:
        self.cfg = CartesianMpccPlannerV2Config() if cfg is None else cfg
        ocp = export_mpcc_v2_cartesian_ocp(
            track_file=self.cfg.track_file,
            N_horizon=self.cfg.N_horizon,
            T_horizon=self.cfg.T_horizon,
            v_theta_max=self.cfg.v_theta_max,
            nlp_solver=self.cfg.nlp_solver,
        )
        initializer = CartesianMpccV2FeasibleInitializer(
            ocp,
            track_file=self.cfg.track_file,
            target_speed=self.cfg.initializer_target_speed,
            v_theta_max=self.cfg.v_theta_max,
        )
        self._horizon_shifter = FrenetMpccV2HorizonShifter(ocp)
        self._track_geom = build_cartesian_mpcc_path_splines_v2(self.cfg.track_file)
        param_manager = AcadosParameterManager(
            parameters=[], N_horizon=self.cfg.N_horizon
        )
        diff_mpc = AcadosDiffMpcTorch(
            ocp,
            initializer=initializer,
            export_directory=export_directory,
            n_batch_init=self.cfg.n_batch_init,
            num_threads_batch_solver=self.cfg.num_threads_batch_solver,
            dtype=self.cfg.dtype,
            verbose=self.cfg.verbose,
        )
        super().__init__(param_manager=param_manager, diff_mpc=diff_mpc)

    def forward(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        param: torch.Tensor | None = None,
        ctx: AcadosDiffMpcCtx | None = None,
    ) -> tuple[AcadosDiffMpcCtx, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del param
        x0_np = frenet_obs_to_cartesian_mpcc_v2_state(
            obs.detach().cpu().numpy(), self._track_geom
        )
        x0 = torch.as_tensor(x0_np, dtype=obs.dtype, device=obs.device).contiguous()
        if ctx is not None and self.cfg.shift_warm_start:
            ctx = self._horizon_shifter.shift(ctx, x0_np)
        dummy = torch.zeros((obs.shape[0], 1), dtype=obs.dtype, device=obs.device)
        solve_count = (
            self.cfg.initial_rti_iterations
            if ctx is None and self.cfg.nlp_solver == "SQP_RTI"
            else 1
        )
        for _ in range(solve_count):
            ctx, u0, x_plan, u_plan, value = self.diff_mpc(
                x0, action, dummy, None, ctx=ctx
            )
        return (
            ctx,
            u0[..., :2].contiguous(),
            x_plan,
            u_plan[..., :2].contiguous(),
            value,
        )

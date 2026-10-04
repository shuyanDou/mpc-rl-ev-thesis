"""Planner for the corrected, fixed-weight MPCC v2 formulation."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from leap_c.examples.race_car.bicycle_model import DEFAULT_TRACK_FILE
from leap_c.examples.race_car.mpcc_acados_ocp_v2 import (
    MpccV2NlpSolver,
    MpccV2ProgressCost,
    export_mpcc_v2_frenet_ocp,
)
from leap_c.examples.race_car.mpcc_initializer_v2 import FrenetMpccV2FeasibleInitializer
from leap_c.examples.race_car.mpcc_warmstart_v2 import FrenetMpccV2HorizonShifter
from leap_c.ocp.acados.diff_mpc import AcadosDiffMpcCtx
from leap_c.ocp.acados.parameters import AcadosParameterManager
from leap_c.ocp.acados.planner import AcadosPlanner
from leap_c.ocp.acados.torch import AcadosDiffMpcTorch


@dataclass(kw_only=True)
class FrenetMpccPlannerV2Config:
    """Configuration for the fixed-weight Frenet MPCC v2."""

    N_horizon: int = 50
    T_horizon: float = 1.0
    v_theta_max: float = 5.0
    nlp_solver: MpccV2NlpSolver = "SQP_RTI"
    progress_cost: MpccV2ProgressCost = "integral_vtheta"
    track_file: Path = field(default_factory=lambda: DEFAULT_TRACK_FILE)
    n_batch_init: int | None = None
    num_threads_batch_solver: int | None = None
    dtype: torch.dtype | None = None
    initializer_target_speed: float = 1.2
    verbose: bool = False
    shift_warm_start: bool = True


class FrenetMpccPlannerV2(AcadosPlanner[AcadosDiffMpcCtx]):
    """Seven-state Frenet MPCC with direct virtual-progress control."""

    def __init__(
        self,
        cfg: FrenetMpccPlannerV2Config | None = None,
        export_directory: Path | None = None,
    ) -> None:
        self.cfg = FrenetMpccPlannerV2Config() if cfg is None else cfg
        ocp = export_mpcc_v2_frenet_ocp(
            track_file=self.cfg.track_file,
            N_horizon=self.cfg.N_horizon,
            T_horizon=self.cfg.T_horizon,
            v_theta_max=self.cfg.v_theta_max,
            nlp_solver=self.cfg.nlp_solver,
            progress_cost=self.cfg.progress_cost,
        )
        self._empty_param_manager = AcadosParameterManager(
            parameters=[], N_horizon=self.cfg.N_horizon
        )
        initializer = FrenetMpccV2FeasibleInitializer(
            ocp,
            track_file=self.cfg.track_file,
            target_speed=self.cfg.initializer_target_speed,
            v_theta_max=self.cfg.v_theta_max,
        )
        self._horizon_shifter = FrenetMpccV2HorizonShifter(ocp)
        diff_mpc = AcadosDiffMpcTorch(
            ocp,
            initializer=initializer,
            export_directory=export_directory,
            n_batch_init=self.cfg.n_batch_init,
            num_threads_batch_solver=self.cfg.num_threads_batch_solver,
            dtype=self.cfg.dtype,
            verbose=self.cfg.verbose,
        )
        super().__init__(param_manager=self._empty_param_manager, diff_mpc=diff_mpc)

    def forward(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        param: torch.Tensor | None = None,
        ctx: AcadosDiffMpcCtx | None = None,
    ) -> tuple[AcadosDiffMpcCtx, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Augment the Frenet observation with ``theta=s`` and solve the OCP."""

        del param  # fixed-weight bring-up; step 9 adds the parameter interface
        x0 = torch.cat((obs[:, :6], obs[:, 0:1]), dim=1).contiguous()
        if ctx is not None and self.cfg.shift_warm_start:
            ctx = self._horizon_shifter.shift(ctx, x0.detach().cpu().numpy())
        p_global_dummy = torch.zeros((obs.shape[0], 1), dtype=obs.dtype, device=obs.device)
        ctx, u0, x_plan, u_plan, value = self.diff_mpc(
            x0, action, p_global_dummy, None, ctx=ctx
        )
        return ctx, u0[..., :2].contiguous(), x_plan, u_plan[..., :2].contiguous(), value

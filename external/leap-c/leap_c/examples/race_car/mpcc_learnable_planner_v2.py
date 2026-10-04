"""SAC-FOP-facing planner for the validated Frenet MPCC v2 baseline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch

from leap_c.examples.race_car.bicycle_model import DEFAULT_TRACK_FILE
from leap_c.examples.race_car.mpcc_acados_ocp_v2 import MpccV2NlpSolver
from leap_c.examples.race_car.mpcc_initializer_v2 import FrenetMpccV2FeasibleInitializer
from leap_c.examples.race_car.mpcc_learnable_acados_ocp_v2 import (
    export_learnable_mpcc_v2_frenet_ocp,
)
from leap_c.examples.race_car.mpcc_warmstart_v2 import FrenetMpccV2HorizonShifter
from leap_c.examples.race_car.mpcc_weights_v2 import (
    create_mpcc_v2_mu_only_params,
    create_mpcc_v2_weight_params,
)
from leap_c.ocp.acados.diff_mpc import AcadosDiffMpcCtx
from leap_c.ocp.acados.parameters import AcadosParameterManager
from leap_c.ocp.acados.planner import AcadosPlanner
from leap_c.ocp.acados.torch import AcadosDiffMpcTorch


def _tol_stat_suffix(tol: float) -> str:
    """C-identifier-safe tag for a stationarity tolerance.

    The tolerance is baked into the generated code, so two solvers built with different
    tolerances must not share a model name -- their shared libraries would collide and
    only the first one loaded would ever be used. ``2e-2`` (the validated default) maps
    to the empty string so every existing controller keeps its current library name.
    """
    if tol == 2.0e-2:
        return ""
    return "_tol" + f"{tol:.0e}".replace("-", "m").replace("+", "p").replace(".", "")


def _solver_profile_suffix(tol_eq: float, tol_ineq: float, tol_comp: float,
                           qp_tol: float | None, tau_min: float | None) -> str:
    """C-identifier-safe tag for the non-stationarity tolerances, the QP tolerance and tau_min.

    Empty for the historical setting (1e-3 / 1e-3 / 1e-3 / acados QP default / tau_min unset),
    so every existing controller keeps its library name; any other value gets its own name.
    """
    if (tol_eq, tol_ineq, tol_comp, qp_tol, tau_min) == (1.0e-3, 1.0e-3, 1.0e-3, None, None):
        return ""
    tag = lambda v: "d" if v is None else f"{v:.0e}".replace("-", "m").replace("+", "p").replace(".", "")
    return f"_eq{tag(tol_eq)}in{tag(tol_ineq)}co{tag(tol_comp)}qp{tag(qp_tol)}tau{tag(tau_min)}"


@dataclass(kw_only=True)
class LearnableFrenetMpccPlannerV2Config:
    N_horizon: int = 50
    T_horizon: float = 1.0
    v_theta_max: float = 5.0
    nlp_solver: MpccV2NlpSolver = "SQP_RTI"
    as_rti_level: int = 4
    as_rti_iter: int = 1
    nlp_solver_tol_stat: float = 2.0e-2
    nlp_solver_max_iter: int = 200
    nlp_solver_tol_eq: float = 1.0e-3
    nlp_solver_tol_ineq: float = 1.0e-3
    nlp_solver_tol_comp: float = 1.0e-3
    qp_tol: float | None = None
    tau_min: float | None = None
    track_file: Path = field(default_factory=lambda: DEFAULT_TRACK_FILE)
    weight_relative_range: float = 0.2
    mu_bounds: tuple[float, float] | None = None
    learnable_weights: Literal["all", "mu"] = "all"
    initializer_target_speed: float = 1.2
    shift_warm_start: bool = True
    n_batch_init: int | None = None
    num_threads_batch_solver: int | None = None
    dtype: torch.dtype | None = None
    verbose: bool = False


class LearnableFrenetMpccPlannerV2(AcadosPlanner[AcadosDiffMpcCtx]):
    """MPCC weights exposed through ``AcadosPlanner.param_space``.

    ``learnable_weights="all"`` gives the seven-weight interface; ``"mu"`` leaves only
    the progress weight learnable and freezes the rest at their validated defaults.
    """

    def __init__(
        self,
        cfg: LearnableFrenetMpccPlannerV2Config | None = None,
        export_directory: Path | None = None,
    ) -> None:
        self.cfg = LearnableFrenetMpccPlannerV2Config() if cfg is None else cfg
        parameters = (
            create_mpcc_v2_weight_params(self.cfg.weight_relative_range)
            if self.cfg.learnable_weights == "all"
            else create_mpcc_v2_mu_only_params(
                self.cfg.weight_relative_range, self.cfg.mu_bounds
            )
        )
        param_manager = AcadosParameterManager(
            parameters=parameters,
            N_horizon=self.cfg.N_horizon,
        )
        ocp = export_learnable_mpcc_v2_frenet_ocp(
            param_manager,
            track_file=self.cfg.track_file,
            N_horizon=self.cfg.N_horizon,
            T_horizon=self.cfg.T_horizon,
            v_theta_max=self.cfg.v_theta_max,
            nlp_solver=self.cfg.nlp_solver,
            as_rti_level=self.cfg.as_rti_level,
            as_rti_iter=self.cfg.as_rti_iter,
            nlp_solver_tol_stat=self.cfg.nlp_solver_tol_stat,
            nlp_solver_max_iter=self.cfg.nlp_solver_max_iter,
            nlp_solver_tol_eq=self.cfg.nlp_solver_tol_eq,
            nlp_solver_tol_ineq=self.cfg.nlp_solver_tol_ineq,
            nlp_solver_tol_comp=self.cfg.nlp_solver_tol_comp,
            qp_tol=self.cfg.qp_tol,
            tau_min=self.cfg.tau_min,
            model_name_suffix=(
                "" if self.cfg.learnable_weights == "all" else "_mu"
            ) + (
                f"_as{self.cfg.as_rti_level}i{self.cfg.as_rti_iter}"
                if self.cfg.nlp_solver == "SQP_RTI" and self.cfg.as_rti_level != 4
                else ("_sqp" if self.cfg.nlp_solver == "SQP" else "")
            ) + _tol_stat_suffix(self.cfg.nlp_solver_tol_stat)
              + ("" if self.cfg.nlp_solver_max_iter == 200
                 else f"_it{self.cfg.nlp_solver_max_iter}")
              + _solver_profile_suffix(self.cfg.nlp_solver_tol_eq, self.cfg.nlp_solver_tol_ineq,
                                       self.cfg.nlp_solver_tol_comp, self.cfg.qp_tol,
                                       self.cfg.tau_min),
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
        super().__init__(param_manager=param_manager, diff_mpc=diff_mpc)

    def forward(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        param: torch.Tensor | None = None,
        ctx: AcadosDiffMpcCtx | None = None,
    ) -> tuple[AcadosDiffMpcCtx, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x0 = torch.cat((obs[:, :6], obs[:, 0:1]), dim=1).contiguous()
        if ctx is not None and self.cfg.shift_warm_start:
            ctx = self._horizon_shifter.shift(ctx, x0.detach().cpu().numpy())
        if param is None:
            default = torch.as_tensor(
                self.param_manager.learnable_default_flat,
                dtype=obs.dtype,
                device=obs.device,
            )
            param = default.unsqueeze(0).expand(obs.shape[0], -1).contiguous()
        p_stagewise = self.param_manager.combine_non_learnable_parameter_values(
            obs.shape[0]
        )
        ctx, u0, x_plan, u_plan, value = self.diff_mpc(
            x0, action, param, p_stagewise, ctx=ctx
        )
        return (
            ctx,
            u0[..., :2].contiguous(),
            x_plan,
            u_plan[..., :2].contiguous(),
            value,
        )

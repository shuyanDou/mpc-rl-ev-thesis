"""Inference adapters for pure SAC and residual SAC on the common DLC interface."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

from leap_c.torch.nn.extractor import get_extractor_cls
from leap_c.torch.nn.mlp import MlpConfig
from leap_c.torch.rl.sac import SacActor

from ev_tv.controllers.base import BaseController, ControlResult
from ev_tv.reference.dlc import DLC_OBSERVATION_SCALE, DLCReference
from ev_tv.vehicle.params import VehicleParams


class DLCSACController(BaseController):
    """Load a trained actor and expose it as a deterministic DLC controller.

    The same class represents pure SAC and residual SAC.  In residual mode the
    actor output is added to a frozen MPC baseline and limited to 20 percent of
    the physical actuator range.  The reported time is end-to-end controller
    time; separate neural-network and baseline times are retained in ``info``.
    """

    def __init__(
        self,
        params: VehicleParams,
        reference: DLCReference,
        *,
        tv_enabled: bool,
        checkpoint: str | Path | None = None,
        baseline: BaseController | None = None,
        residual_fraction: float = 0.2,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if baseline is None and not 0.0 < residual_fraction <= 1.0:
            raise ValueError("residual_fraction must lie in (0, 1]")
        self.params = params
        self.reference = reference
        self.tv_enabled = bool(tv_enabled)
        self.baseline = baseline
        self.residual_fraction = float(residual_fraction)
        self.device = torch.device(device)
        self.dtype = dtype
        self.previous_command = np.zeros(2, dtype=float)

        if self.tv_enabled:
            limits = np.array([params.steering_rate_max, params.yaw_moment_max])
        else:
            limits = np.array([params.steering_rate_max])
        if self.baseline is not None:
            limits *= self.residual_fraction
        self.action_space = spaces.Box(
            low=-limits.astype(np.float32), high=limits.astype(np.float32), dtype=np.float32
        )
        observation_space = spaces.Box(
            low=np.full(12, -10.0, dtype=np.float32),
            high=np.full(12, 10.0, dtype=np.float32),
            dtype=np.float32,
        )
        mlp_cfg = MlpConfig(
            hidden_dims=(256, 256, 256), activation="relu", weight_init="orthogonal"
        )
        self.actor = SacActor(
            get_extractor_cls("identity"),
            self.action_space,
            observation_space,
            "squashed_gaussian",
            mlp_cfg,
        ).to(self.device, self.dtype)
        if checkpoint is not None:
            state_dict = torch.load(Path(checkpoint), map_location=self.device, weights_only=False)
            self.actor.load_state_dict(state_dict)
        self.actor.eval()

    def act(self, state, reference=None, params=None) -> ControlResult:
        del reference, params
        start = time.perf_counter()
        raw_obs = self.reference.policy_observation(state, self.previous_command)
        obs = np.clip(raw_obs / DLC_OBSERVATION_SCALE, -10.0, 10.0).astype(np.float32)
        tensor = torch.as_tensor(obs, device=self.device, dtype=self.dtype).unsqueeze(0)
        nn_start = time.perf_counter()
        with torch.inference_mode():
            learned, _log_prob, _stats = self.actor(tensor, deterministic=True)
        nn_ms = 1e3 * (time.perf_counter() - nn_start)
        learned_action = learned.detach().cpu().numpy()[0].astype(float)

        baseline_ms = 0.0
        if self.baseline is None:
            command = np.array(
                [learned_action[0], learned_action[1] if self.tv_enabled else 0.0], dtype=float
            )
            baseline_action = np.zeros(2, dtype=float)
        else:
            baseline_result = self.baseline.act(np.asarray(state, dtype=float))
            baseline_ms = baseline_result.solve_time_ms
            baseline_action = baseline_result.action.copy()
            command = baseline_action.copy()
            command[0] += learned_action[0]
            if self.tv_enabled:
                command[1] += learned_action[1]

        command[0] = np.clip(
            command[0], -self.params.steering_rate_max, self.params.steering_rate_max
        )
        command[1] = (
            np.clip(command[1], -self.params.yaw_moment_max, self.params.yaw_moment_max)
            if self.tv_enabled
            else 0.0
        )
        self.previous_command = command.copy()
        total_ms = 1e3 * (time.perf_counter() - start)
        return ControlResult(
            action=command,
            solve_time_ms=total_ms,
            info={
                "nn_time_ms": nn_ms,
                "baseline_time_ms": baseline_ms,
                "learned_action": learned_action,
                "baseline_action": baseline_action,
                "residual": self.baseline is not None,
            },
        )

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            torch.manual_seed(seed)
        self.previous_command = np.zeros(2, dtype=float)
        if self.baseline is not None:
            self.baseline.reset(seed)

    @property
    def dt(self) -> float:
        return 0.05

    @property
    def n_state(self) -> int:
        return 7

    @property
    def n_control(self) -> int:
        return 2

    @property
    def name(self) -> str:
        method = "residual_sac_mpc" if self.baseline is not None else "pure_sac"
        return f"{method}_{'tv' if self.tv_enabled else 'equal'}"

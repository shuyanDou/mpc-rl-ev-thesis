"""Pure RL controller — placeholder for Phase 2.

Will implement a gymnasium-compatible policy (SAC or PPO) trained in DLCEnv.
"""

from __future__ import annotations

import numpy as np

from leap_ev.controllers.base import BaseController, ControlResult


class PureRLController(BaseController):
    """Deep RL policy controller.

    Placeholder — all methods raise NotImplementedError until Phase 2.
    """

    @property
    def dt(self) -> float:
        raise NotImplementedError("Phase 2")

    @property
    def n_state(self) -> int:
        raise NotImplementedError("Phase 2")

    @property
    def n_control(self) -> int:
        raise NotImplementedError("Phase 2")

    @property
    def name(self) -> str:
        return "pure_rl"

    def act(
        self,
        state: np.ndarray,
        reference: np.ndarray | None = None,
        params: dict[str, np.ndarray] | None = None,
    ) -> ControlResult:
        raise NotImplementedError("Phase 2")

    def reset(self, seed: int | None = None) -> None:
        raise NotImplementedError("Phase 2")

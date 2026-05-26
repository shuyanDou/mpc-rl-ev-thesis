"""Gymnasium environment for the ISO 3888-1 Double Lane Change task.

Placeholder — all methods raise NotImplementedError until Phase 2.
The environment will wrap Simulator + generate_dlc_reference and expose
a standard gymnasium.Env interface for SAC / PPO training.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import gymnasium


class DLCEnv(gymnasium.Env):
    """DLC Gymnasium environment.

    Observation : vehicle state [vx, vy, omega_z, psi, X, Y] + reference preview
    Action      : control vector [delta_f, Fxd, Fyd, Mzd] (OLTV) or
                  MPC parameter adjustments (hybrid, Phase 3)

    Placeholder — Phase 2.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        # TODO: define observation_space and action_space (Phase 2)
        self.observation_space: gymnasium.Space = None  # type: ignore[assignment]
        self.action_space: gymnasium.Space = None       # type: ignore[assignment]

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset environment to initial state.

        TODO: implement (Phase 2)
        """
        raise NotImplementedError("Phase 2")

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Apply action and return (obs, reward, terminated, truncated, info).

        TODO: implement (Phase 2)
        """
        raise NotImplementedError("Phase 2")

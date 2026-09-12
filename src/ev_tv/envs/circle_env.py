"""Gymnasium environment: Frenet kinematic vehicle on a circular track.

Mirrors the leap-c race_car ``env.py`` (PR #295): the plant integrates the
*same* continuous dynamics the MPC predicts (via
:func:`ev_tv.vehicle.frenet_kinematic.f_explicit_numpy_factory` + RK4), and the
reward is arc-length progress ``ds``. The pure-MPC experiment uses this as the
plant; a future RL policy plugs into the identical ``reset``/``step`` loop.

Observation : x = [s, n, alpha, v, D, delta]   (6,)
Action      : u = [derD, derDelta]             (2,)
Reward      : "progress" (default) -> ds = s_{k+1} - s_k   (go fast, saturates)
              "hybrid"             -> ds - time_cost*dt (+lap_bonus / -penalty)
                                      breaks the progress-only lap-time saturation
"""

from __future__ import annotations

from typing import Any

import numpy as np
import gymnasium
from gymnasium import spaces

from ev_tv.reference.circle_track import CircleTrack
from ev_tv.vehicle.frenet_kinematic import (
    I_N,
    I_S,
    I_V,
    N_CONTROL,
    N_STATE,
    f_explicit_numpy_factory,
)
from ev_tv.vehicle.params import FrenetKinematicParams
from ev_tv.utils.integrators import rk4_step


class CircleEnv(gymnasium.Env):
    """Closed-loop plant for the circular-track Frenet kinematic vehicle."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        params: FrenetKinematicParams,
        track: CircleTrack,
        *,
        dt: float = 0.02,
        num_substeps: int = 3,
        max_steps: int = 2500,
        off_track_margin: float = 0.5,
        v_max: float = 60.0,
        reward_mode: str = "progress",
        time_cost: float = 0.1,
        lap_bonus: float = 100.0,
        violation_penalty: float = 50.0,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if reward_mode not in ("progress", "hybrid"):
            raise ValueError(
                f"reward_mode must be 'progress' or 'hybrid', got {reward_mode!r}"
            )
        self.params = params
        self.track = track
        self.dt = dt
        self.num_substeps = num_substeps
        self.max_steps = max_steps
        self.off_track_margin = off_track_margin
        self.reward_mode = reward_mode
        self.time_cost = time_cost
        self.lap_bonus = lap_bonus
        self.violation_penalty = violation_penalty
        self.render_mode = render_mode
        self._fig = None  # lazily created on first render

        self._f = f_explicit_numpy_factory(track.curvature_casadi(), params)
        self.state = np.zeros(N_STATE)
        self.steps = 0

        self.action_space = spaces.Box(
            low=np.array([-params.dD_max, -params.ddelta_max], dtype=np.float64),
            high=np.array([params.dD_max, params.ddelta_max], dtype=np.float64),
        )
        obs_high = np.array(
            [np.inf, np.inf, np.pi, v_max, params.D_max, params.delta_max],
            dtype=np.float64,
        )
        self.observation_space = spaces.Box(low=-obs_high, high=obs_high)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        x0 = np.zeros(N_STATE)
        if options is not None and "state" in options:
            x0 = np.asarray(options["state"], dtype=float).flatten()
        self.state = x0
        self.steps = 0
        return self.state.copy(), {}

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(
            np.asarray(action, dtype=float).flatten(),
            self.action_space.low,
            self.action_space.high,
        )
        s_prev = self.state[I_S]
        self.state = rk4_step(self._f, self.state, action, self.dt, self.num_substeps)
        self.steps += 1

        ds = float(self.state[I_S] - s_prev)
        n = self.state[I_N]
        terminated = bool(self.state[I_S] >= self.track.pathlength)
        off_track = abs(n) > self.track.n_max + self.off_track_margin
        truncated = bool(off_track or self.steps >= self.max_steps)

        if self.reward_mode == "hybrid":
            # Lap-time reward: dense progress minus a time cost, plus a terminal
            # bonus / off-track penalty so "finish fast" maximises return.
            # Breaks the progress-only saturation: sum(ds) == pathlength is
            # constant per lap, but -time_cost*dt accumulates to
            # -time_cost*lap_time, so a faster lap earns a higher return.
            reward = ds - self.time_cost * self.dt
            if terminated:
                reward += self.lap_bonus
            if off_track:
                reward -= self.violation_penalty
        else:  # "progress"
            reward = ds  # progress reward (RL hook)

        info = {"ds": ds, "off_track": off_track, "v": float(self.state[I_V])}
        return self.state.copy(), reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        """Top-down ``rgb_array`` frame: track edges + the current vehicle pose.

        Only needed when validation rendering is enabled
        (``cfg.trainer.val_num_render_rollouts > 0``); the default training run
        does not render. Returns ``None`` unless ``render_mode == "rgb_array"``.
        """
        if self.render_mode != "rgb_array":
            return None

        import matplotlib

        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt

        if self._fig is None:
            self._fig, self._ax = plt.subplots(figsize=(5, 5))
            cx, cy = self.track.centerline_xy()
            (ix, iy), (ox, oy) = self.track.boundary_xy()
            self._ax.plot(cx, cy, "k--", lw=0.8)
            self._ax.plot(ix, iy, color="0.6", lw=0.6)
            self._ax.plot(ox, oy, color="0.6", lw=0.6)
            self._ax.set_aspect("equal")
            self._ax.set_xlabel("X [m]")
            self._ax.set_ylabel("Y [m]")
            (self._dot,) = self._ax.plot([], [], "bo", ms=6)

        px, py, _ = self.track.frenet_to_cartesian(self.state[I_S], self.state[I_N])
        self._dot.set_data(px, py)
        self._fig.canvas.draw()
        w, h = self._fig.canvas.get_width_height()
        buf = np.frombuffer(self._fig.canvas.buffer_rgba(), dtype=np.uint8)
        return buf.reshape(h, w, 4)[..., :3].copy()

    def close(self) -> None:
        if self._fig is not None:
            import matplotlib.pyplot as plt

            plt.close(self._fig)
            self._fig = None

"""Gymnasium environments for pure and residual control of the EV DLC task."""

from __future__ import annotations

import time
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ev_tv.controllers.base import BaseController
from ev_tv.controllers.speed import LongitudinalSpeedPI
from ev_tv.reference.dlc import DLC_OBSERVATION_SCALE, DLCReference
from ev_tv.vehicle.double_track import DoubleTrackPlant
from ev_tv.vehicle.params import VehicleParams
from ev_tv.vehicle.torque_allocator import TorqueAllocator

class DLCEnv(gym.Env):
    """Nonlinear double-track DLC plant with a shared longitudinal PI loop.

    The learned policy observes a normalized 12-vector.  The physical state remains
    available through :attr:`state`, allowing an MPC controller to use the same env.
    TV-on actions are ``[steering_rate, yaw_moment]``; TV-off actions contain only the
    steering rate and the environment fixes yaw moment to zero.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        params: VehicleParams | None = None,
        reference: DLCReference | None = None,
        *,
        dt: float = 0.05,
        plant_substeps: int = 5,
        tv_enabled: bool = True,
        randomize_initial: bool = False,
        max_time: float = 12.0,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if dt <= 0 or max_time <= 0:
            raise ValueError("dt and max_time must be positive")
        self.params = VehicleParams() if params is None else params
        self.reference = (
            DLCReference() if reference is None else reference
        )
        self.dt = float(dt)
        self.tv_enabled = bool(tv_enabled)
        self.randomize_initial = bool(randomize_initial)
        self.max_steps = int(np.ceil(max_time / dt))
        self.render_mode = render_mode

        self.plant = DoubleTrackPlant(
            self.params, dt=self.dt, num_substeps=plant_substeps
        )
        self.allocator = TorqueAllocator(self.params)
        self.speed_controller = LongitudinalSpeedPI(self.params)
        if self.tv_enabled:
            self.action_space = spaces.Box(
                low=np.array(
                    [-self.params.steering_rate_max, -self.params.yaw_moment_max],
                    dtype=np.float32,
                ),
                high=np.array(
                    [self.params.steering_rate_max, self.params.yaw_moment_max],
                    dtype=np.float32,
                ),
                dtype=np.float32,
            )
        else:
            self.action_space = spaces.Box(
                low=np.array([-self.params.steering_rate_max], dtype=np.float32),
                high=np.array([self.params.steering_rate_max], dtype=np.float32),
                dtype=np.float32,
            )
        self.observation_space = spaces.Box(
            low=np.full(12, -10.0, dtype=np.float32),
            high=np.full(12, 10.0, dtype=np.float32),
            dtype=np.float32,
        )
        self.state = self.plant.initial_state(speed=self.reference.target_speed)
        self.previous_command = np.zeros(2)
        self.previous_lateral_forces = np.zeros(4)
        self.steps = 0
        self.return_sum = 0.0
        self._history: list[dict[str, Any]] = []
        self._fig = None

    def _observation(self) -> np.ndarray:
        raw = self.reference.policy_observation(self.state, self.previous_command)
        return np.clip(raw / DLC_OBSERVATION_SCALE, -10.0, 10.0).astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = {} if options is None else options
        speed = float(options.get("target_speed", self.reference.target_speed))
        y = float(options.get("initial_y", 0.0))
        psi = float(options.get("initial_heading", 0.0))
        speed_error = float(options.get("initial_speed_error", 0.0))
        has_explicit_initial_state = any(
            key in options for key in ("initial_y", "initial_heading", "initial_speed_error")
        )
        if self.randomize_initial and not has_explicit_initial_state:
            y = float(self.np_random.uniform(-0.10, 0.10))
            psi = float(self.np_random.uniform(-0.02, 0.02))
            speed_error = float(self.np_random.uniform(-0.5, 0.5))
        self.state = self.plant.initial_state(speed=max(speed + speed_error, 0.5), y=y)
        self.state[2] = psi
        self.previous_command = np.zeros(2)
        self.previous_lateral_forces = np.zeros(4)
        self.steps = 0
        self.return_sum = 0.0
        self._history = []
        self.speed_controller.reset()
        return self._observation(), {"state": self.state.copy()}

    def _decode_action(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=float).reshape(-1)
        expected = 2 if self.tv_enabled else 1
        if action.size not in (expected, 2):
            raise ValueError(f"expected action with {expected} values, got {action.size}")
        steer_rate = float(
            np.clip(action[0], -self.params.steering_rate_max, self.params.steering_rate_max)
        )
        yaw_moment = 0.0
        if self.tv_enabled:
            yaw_moment = float(
                np.clip(action[1], -self.params.yaw_moment_max, self.params.yaw_moment_max)
            )
        return np.array([steer_rate, yaw_moment])

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        command = self._decode_action(action)
        fx_request = self.speed_controller.act(
            float(self.state[3]), self.reference.target_speed, self.dt
        )
        allocation = self.allocator.allocate(
            fx_request,
            command[1],
            steering_angle=float(self.state[6]),
            tv_enabled=self.tv_enabled,
            lateral_forces=self.previous_lateral_forces,
            mu=self.params.mu,
        )
        state_next, diagnostics = self.plant.step(
            self.state, allocation.wheel_torques, command[0]
        )
        self.state = state_next
        self.previous_command = command
        self.previous_lateral_forces = diagnostics.fy_wheel.copy()
        self.steps += 1

        lateral_error, heading_error = self.reference.tracking_errors(self.state)
        target_yaw_rate = float(
            self.reference.target_speed * self.reference.sample(self.state[0]).curvature[0]
        )
        yaw_error = self.state[5] - target_yaw_rate
        stage_cost = (
            (lateral_error / 0.7) ** 2
            + 0.5 * (heading_error / 0.2) ** 2
            + 0.2 * ((self.state[3] - self.reference.target_speed) / 5.0) ** 2
            + 0.5 * (diagnostics.beta / self.params.beta_max) ** 2
            + 0.2 * (yaw_error / 1.0) ** 2
            + 0.02 * (command[0] / self.params.steering_rate_max) ** 2
            + 0.01 * (command[1] / self.params.yaw_moment_max) ** 2
        )
        reward = -self.dt * float(stage_cost)

        clearance = self.reference.vehicle_clearance(self.state, self.params)
        off_road = clearance < 0.0
        unstable = abs(diagnostics.beta) > 2.0 * self.params.beta_max
        reverse_or_stopped = self.state[3] < 5.0
        reached_end = self.state[0] >= self.reference.length
        success = bool(reached_end and not off_road and not unstable)
        failure = bool(off_road or unstable or reverse_or_stopped)
        terminated = bool(success or failure)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        if success:
            reward += 100.0
        elif failure:
            reward -= 100.0
        self.return_sum += reward

        info: dict[str, Any] = {
            "state": self.state.copy(),
            "command": command.copy(),
            "fx_request": fx_request,
            "allocation": allocation,
            "plant": diagnostics,
            "lateral_error": lateral_error,
            "heading_error": heading_error,
            "yaw_rate_error": float(yaw_error),
            "clearance": clearance,
            "off_road": off_road,
            "unstable": unstable,
            "success": success,
        }
        self._history.append(info)
        if terminated or truncated:
            info["task"] = {
                "return": self.return_sum,
                "success": float(success),
                "completion_time": self.steps * self.dt if success else np.nan,
                "max_abs_lateral_error": max(
                    abs(float(item["lateral_error"])) for item in self._history
                ),
                "max_tyre_utilization": max(
                    float(np.max(item["plant"].tyre_utilization)) for item in self._history
                ),
            }
        return self._observation(), reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        import matplotlib

        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt

        if self._fig is None:
            self._fig, self._ax = plt.subplots(figsize=(8, 3))
            x = np.linspace(0.0, self.reference.length, 1000)
            sample = self.reference.sample(x)
            self._ax.plot(x, sample.y, "k--", lw=1.0)
            self._ax.plot(x, sample.y + self.reference.corridor_half_width, color="0.6")
            self._ax.plot(x, sample.y - self.reference.corridor_half_width, color="0.6")
            (self._dot,) = self._ax.plot([], [], "bo")
            self._ax.set_aspect("equal")
            self._ax.set(xlim=(0, self.reference.length), xlabel="X [m]", ylabel="Y [m]")
        self._dot.set_data([self.state[0]], [self.state[1]])
        self._fig.canvas.draw()
        width, height = self._fig.canvas.get_width_height()
        frame = np.frombuffer(self._fig.canvas.buffer_rgba(), dtype=np.uint8)
        return frame.reshape(height, width, 4)[..., :3].copy()

    def close(self) -> None:
        if self._fig is not None:
            import matplotlib.pyplot as plt

            plt.close(self._fig)
            self._fig = None


class ResidualDLCEnv(gym.Env):
    """Train an SAC policy over bounded residuals around a frozen MPC command."""

    metadata = DLCEnv.metadata

    def __init__(
        self,
        env: DLCEnv,
        baseline: BaseController,
        *,
        residual_fraction: float = 0.2,
    ) -> None:
        super().__init__()
        if not 0.0 < residual_fraction <= 1.0:
            raise ValueError("residual_fraction must lie in (0, 1]")
        self.env = env
        self.baseline = baseline
        self.residual_fraction = float(residual_fraction)
        self.observation_space = env.observation_space
        if env.tv_enabled:
            limits = residual_fraction * np.array(
                [env.params.steering_rate_max, env.params.yaw_moment_max]
            )
        else:
            limits = residual_fraction * np.array([env.params.steering_rate_max])
        self.action_space = spaces.Box(-limits.astype(np.float32), limits.astype(np.float32))

    @property
    def state(self) -> np.ndarray:
        return self.env.state

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        self.baseline.reset(seed)
        return self.env.reset(seed=seed, options=options)

    def step(self, residual: np.ndarray):
        residual = np.asarray(residual, dtype=float).reshape(-1)
        start = time.perf_counter()
        baseline_result = self.baseline.act(self.env.state)
        baseline_ms = 1e3 * (time.perf_counter() - start)
        command = baseline_result.action.copy()
        command[0] += residual[0]
        if self.env.tv_enabled:
            command[1] += residual[1]
        command[0] = np.clip(
            command[0], -self.env.params.steering_rate_max, self.env.params.steering_rate_max
        )
        command[1] = (
            np.clip(command[1], -self.env.params.yaw_moment_max, self.env.params.yaw_moment_max)
            if self.env.tv_enabled
            else 0.0
        )
        obs, reward, terminated, truncated, info = self.env.step(command)
        info["baseline_action"] = baseline_result.action.copy()
        info["residual_action"] = residual.copy()
        info["combined_action"] = command.copy()
        info["baseline_solver_status"] = baseline_result.solver_status
        info["baseline_time_ms"] = baseline_ms
        return obs, reward, terminated, truncated, info

    def render(self):
        return self.env.render()

    def close(self) -> None:
        self.env.close()

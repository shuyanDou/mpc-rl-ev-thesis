"""Unified episode recording and KPIs for the EV DLC comparison."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ev_tv.controllers.base import BaseController, ControlResult
from ev_tv.envs.dlc_env import DLCEnv


@dataclass(frozen=True)
class DLCEpisodeSummary:
    method: str
    tv_enabled: bool
    plant_condition: str
    evaluation_seed: int
    target_speed_mps: float
    success: bool
    terminated: bool
    truncated: bool
    steps: int
    completion_time_s: float
    return_sum: float
    lateral_rms_m: float
    lateral_max_m: float
    heading_rms_rad: float
    beta_max_rad: float
    beta_violation_fraction: float
    yaw_violation_fraction: float
    footprint_violation_fraction: float
    tyre_utilization_max: float
    tyre_utilization_mean: float
    requested_mz_rms_nm: float
    achieved_mz_rms_nm: float
    vehicle_yaw_moment_rms_nm: float
    allocation_saturation_fraction: float
    controller_time_mean_ms: float
    controller_time_p95_ms: float
    solver_failures: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DLCRollout:
    summary: DLCEpisodeSummary
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    controller_results: list[ControlResult]
    infos: list[dict[str, Any]]


def summarize_dlc_episode(
    *,
    env: DLCEnv,
    method: str,
    plant_condition: str,
    evaluation_seed: int,
    rewards: list[float],
    results: list[ControlResult],
    infos: list[dict[str, Any]],
    terminated: bool,
    truncated: bool,
) -> DLCEpisodeSummary:
    if not infos or not results or len(infos) != len(results):
        raise ValueError("a DLC summary requires one info and controller result per step")

    lateral = np.asarray([item["lateral_error"] for item in infos], dtype=float)
    heading = np.asarray([item["heading_error"] for item in infos], dtype=float)
    beta = np.asarray([item["plant"].beta for item in infos], dtype=float)
    vx = np.asarray([item["state"][3] for item in infos], dtype=float)
    yaw_rate = np.asarray([item["state"][5] for item in infos], dtype=float)
    clearance = np.asarray([item["clearance"] for item in infos], dtype=float)
    utilization = np.asarray([item["plant"].tyre_utilization for item in infos], dtype=float)
    requested_mz = np.asarray([item["allocation"].requested_mz for item in infos], dtype=float)
    achieved_mz = np.asarray([item["allocation"].achieved_mz for item in infos], dtype=float)
    vehicle_yaw_moment = np.asarray(
        [item["plant"].total_yaw_moment for item in infos], dtype=float
    )
    saturated = np.asarray([item["allocation"].saturated for item in infos], dtype=float)
    controller_time = np.asarray([item.solve_time_ms for item in results], dtype=float)
    success = bool(infos[-1]["success"])

    yaw_limit = 0.85 * env.params.mu * env.params.g
    return DLCEpisodeSummary(
        method=method,
        tv_enabled=env.tv_enabled,
        plant_condition=plant_condition,
        evaluation_seed=evaluation_seed,
        target_speed_mps=env.reference.target_speed,
        success=success,
        terminated=terminated,
        truncated=truncated,
        steps=len(infos),
        completion_time_s=len(infos) * env.dt if success else float("nan"),
        return_sum=float(np.sum(rewards)),
        lateral_rms_m=float(np.sqrt(np.mean(lateral**2))),
        lateral_max_m=float(np.max(np.abs(lateral))),
        heading_rms_rad=float(np.sqrt(np.mean(heading**2))),
        beta_max_rad=float(np.max(np.abs(beta))),
        beta_violation_fraction=float(np.mean(np.abs(beta) > env.params.beta_max)),
        yaw_violation_fraction=float(np.mean(np.abs(vx * yaw_rate) > yaw_limit)),
        footprint_violation_fraction=float(np.mean(clearance < 0.0)),
        tyre_utilization_max=float(np.max(utilization)),
        tyre_utilization_mean=float(np.mean(utilization)),
        requested_mz_rms_nm=float(np.sqrt(np.mean(requested_mz**2))),
        achieved_mz_rms_nm=float(np.sqrt(np.mean(achieved_mz**2))),
        vehicle_yaw_moment_rms_nm=float(np.sqrt(np.mean(vehicle_yaw_moment**2))),
        allocation_saturation_fraction=float(np.mean(saturated)),
        controller_time_mean_ms=float(np.mean(controller_time)),
        controller_time_p95_ms=float(np.percentile(controller_time, 95)),
        solver_failures=int(sum(not item.is_success for item in results)),
    )


def rollout_controller(
    env: DLCEnv,
    controller: BaseController,
    *,
    seed: int = 0,
    method: str | None = None,
    plant_condition: str = "nominal",
) -> DLCRollout:
    """Run a deterministic controller on the common DLC environment."""
    _, reset_info = env.reset(seed=seed)
    controller.reset(seed)
    states = [np.asarray(reset_info["state"], dtype=float)]
    actions: list[np.ndarray] = []
    rewards: list[float] = []
    results: list[ControlResult] = []
    infos: list[dict[str, Any]] = []
    terminated = truncated = False
    while not (terminated or truncated):
        result = controller.act(env.state)
        _, reward, terminated, truncated, info = env.step(result.action)
        states.append(env.state.copy())
        actions.append(result.action.copy())
        rewards.append(float(reward))
        results.append(result)
        infos.append(info)

    summary = summarize_dlc_episode(
        env=env,
        method=controller.name if method is None else method,
        plant_condition=plant_condition,
        evaluation_seed=seed,
        rewards=rewards,
        results=results,
        infos=infos,
        terminated=terminated,
        truncated=truncated,
    )
    return DLCRollout(
        summary=summary,
        states=np.asarray(states),
        actions=np.asarray(actions),
        rewards=np.asarray(rewards),
        controller_results=results,
        infos=infos,
    )

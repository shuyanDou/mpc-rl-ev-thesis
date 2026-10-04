"""Regression tests for the fixed-weight direct-progress MPCC v2."""

from __future__ import annotations

import numpy as np
import torch

from leap_c.examples import create_controller
from leap_c.examples.race_car.bicycle_model import get_track
from leap_c.examples.race_car.env import RaceCarEnv, RaceCarEnvConfig
from leap_c.examples.race_car.mpcc_cartesian_model_v2 import (
    build_cartesian_mpcc_path_splines_v2,
)
from leap_c.examples.race_car.mpcc_planner_v2 import FrenetMpccPlannerV2
from leap_c.examples.race_car.mpcc_weights_v2 import MPCC_V2_WEIGHT_DIM


def test_cartesian_negative_progress_extension_keeps_samples_aligned() -> None:
    s, x, y, _psi, _kappa = get_track()
    geom = build_cartesian_mpcc_path_splines_v2()
    for j in (1, len(s) // 2, len(s) - 2):
        s_previous_lap = s[j] - geom.pathlength
        actual = np.array(
            [float(geom.xref(s_previous_lap)), float(geom.yref(s_previous_lap))]
        )
        np.testing.assert_allclose(actual, np.array([x[j], y[j]]), atol=1.0e-10)


def test_frenet_mpcc_v2_completes_lap_without_solver_failure() -> None:
    max_steps = 600
    env = RaceCarEnv(cfg=RaceCarEnvConfig(max_steps=max_steps))
    planner = FrenetMpccPlannerV2()
    obs, _ = env.reset(seed=0)
    ctx = None
    statuses: list[int] = []
    terminated = truncated = False

    for _ in range(max_steps):
        obs_t = torch.as_tensor(obs, dtype=torch.float64).unsqueeze(0)
        with torch.no_grad():
            ctx, action_t, _x_plan, _u_plan, _value = planner(obs_t, ctx=ctx)
        statuses.append(int(ctx.status.item()))
        action = action_t[0].cpu().numpy().astype(np.float64)
        obs, _reward, terminated, truncated, _info = env.step(action)
        if terminated or truncated:
            break

    pathlength = float(get_track()[0][-1])
    assert terminated is True
    assert truncated is False
    assert obs[0] > pathlength
    assert len(statuses) <= max_steps
    assert statuses and all(status == 0 for status in statuses)


def test_mpcc_v2_weights_are_exposed_with_finite_sac_fop_gradient() -> None:
    controller = create_controller("race_car_mpcc_v2")
    env = RaceCarEnv()
    obs, _ = env.reset(seed=0)
    default = controller.default_param(obs)
    assert default.shape == (MPCC_V2_WEIGHT_DIM,)
    assert controller.param_space.shape == (MPCC_V2_WEIGHT_DIM,)
    assert controller.param_space.contains(default.astype(controller.param_space.dtype))

    obs_t = torch.as_tensor(obs, dtype=torch.float64).unsqueeze(0)
    param_t = torch.as_tensor(default, dtype=torch.float64).unsqueeze(0)
    param_t.requires_grad_(True)
    ctx, action = controller(obs_t, param_t)
    action.sum().backward()

    assert int(ctx.status.item()) == 0
    assert param_t.grad is not None
    assert torch.isfinite(param_t.grad).all()

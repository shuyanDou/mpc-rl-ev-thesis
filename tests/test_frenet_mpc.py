"""Tests for the Frenet progress-MPC controller (acados).

These build and compile an acados solver, so they need the acados env vars
(set by ``tests/conftest.py`` / ``source activate.sh``).
"""

import numpy as np
import pytest

from ev_tv.reference.circle_track import CircleTrack
from ev_tv.vehicle.params import FrenetKinematicParams


@pytest.fixture(scope="module")
def controller():
    from ev_tv.controllers.frenet_mpc import FrenetMPCController

    params = FrenetKinematicParams.from_default_vehicle()
    track = CircleTrack(150.0)
    return FrenetMPCController(
        params, track,
        N_horizon=30, T_horizon=1.0, sref_lookahead=25.0,
        name="frenet_test",
    )


def test_ocp_builds_and_solves_one_step(controller):
    res = controller.act(np.zeros(controller.n_state))
    assert res.action.shape == (controller.n_control,)
    assert res.solver_status == 0
    assert res.solve_time_ms >= 0.0


def test_closed_loop_progress_and_stays_on_track(controller):
    from ev_tv.envs.circle_env import CircleEnv

    track = controller.track
    env = CircleEnv(controller.params, track, dt=controller.dt,
                    num_substeps=3, max_steps=300)
    obs, _ = env.reset()
    controller.reset()

    statuses, s_hist, n_hist = [], [obs[0]], [obs[1]]
    for _ in range(200):
        res = controller.act(obs)
        statuses.append(res.solver_status)
        obs, _r, terminated, truncated, _info = env.step(res.action)
        s_hist.append(obs[0])
        n_hist.append(obs[1])
        if terminated or truncated:
            break

    s_hist = np.asarray(s_hist)
    n_hist = np.asarray(n_hist)
    assert s_hist[-1] > s_hist[0] + 20.0                     # real forward progress
    assert np.all(np.abs(n_hist) <= track.n_max + 0.5)       # stayed near the track
    assert sum(st != 0 for st in statuses) <= 0.1 * len(statuses)  # mostly solved

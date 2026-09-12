import numpy as np

from ev_tv.controllers.base import BaseController, ControlResult
from ev_tv.envs.dlc_env import DLCEnv, ResidualDLCEnv
from ev_tv.reference.dlc import DLCReference
from ev_tv.vehicle.params import VehicleParams


class ConstantController(BaseController):
    def __init__(self, action):
        self._action = np.asarray(action, dtype=float)

    def act(self, state, reference=None, params=None):
        return ControlResult(action=self._action.copy(), solve_time_ms=0.1)

    @property
    def dt(self):
        return 0.05

    @property
    def n_state(self):
        return 7

    @property
    def n_control(self):
        return 2


def test_dlc_env_reset_and_step_are_finite():
    env = DLCEnv(
        VehicleParams(), DLCReference(target_speed=50.0 / 3.6), tv_enabled=True
    )
    obs, info = env.reset(seed=7)
    obs_next, reward, terminated, truncated, step_info = env.step(np.zeros(2))

    assert obs.shape == (12,)
    assert obs_next.shape == (12,)
    assert np.all(np.isfinite(obs_next))
    assert np.isfinite(reward)
    assert not terminated
    assert not truncated
    assert info["state"].shape == (7,)
    assert step_info["allocation"].wheel_torques.shape == (4,)


def test_tv_off_ignores_supplied_yaw_moment():
    env = DLCEnv(tv_enabled=False)
    env.reset(seed=1)
    _, _, _, _, info = env.step(np.array([0.0, 5000.0]))
    assert info["command"][1] == 0.0
    assert info["allocation"].requested_mz == 0.0
    assert np.isclose(info["allocation"].wheel_torques[0], info["allocation"].wheel_torques[1])


def test_randomized_initial_state_is_reproducible():
    env = DLCEnv(randomize_initial=True)
    obs_a, _ = env.reset(seed=123)
    obs_b, _ = env.reset(seed=123)
    assert np.allclose(obs_a, obs_b)


def test_training_mode_option_does_not_disable_initial_randomization():
    env = DLCEnv(randomize_initial=True)
    obs_a, _ = env.reset(seed=123, options={"mode": "train"})
    obs_b, _ = env.reset(seed=124, options={"mode": "train"})
    assert not np.allclose(obs_a[:3], obs_b[:3])


def test_residual_env_combines_and_clips_commands():
    base = DLCEnv(tv_enabled=True)
    wrapper = ResidualDLCEnv(base, ConstantController([0.95, 5900.0]), residual_fraction=0.2)
    wrapper.reset(seed=2)
    _, _, _, _, info = wrapper.step(np.array([0.2, 1200.0]))

    assert np.allclose(info["combined_action"], [1.0, 6000.0])
    assert np.allclose(info["residual_action"], [0.2, 1200.0])

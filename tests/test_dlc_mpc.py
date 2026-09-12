import numpy as np
import pytest

from ev_tv.reference.dlc import DLCReference
from ev_tv.vehicle.params import VehicleParams


@pytest.fixture(scope="module")
def controllers():
    from ev_tv.controllers.dlc_mpc import DLCMPCController

    params = VehicleParams()
    reference = DLCReference(target_speed=50.0 / 3.6)
    return (
        DLCMPCController(params, reference, N_horizon=15, T_horizon=0.75, tv_enabled=True),
        DLCMPCController(params, reference, N_horizon=15, T_horizon=0.75, tv_enabled=False),
    )


def test_dlc_mpc_builds_and_returns_bounded_action(controllers):
    tv, _ = controllers
    state = np.array([0.0, 0.0, 0.0, tv.reference.target_speed, 0.0, 0.0, 0.0])
    result = tv.act(state)

    assert result.action.shape == (2,)
    assert np.all(np.isfinite(result.action))
    assert abs(result.action[0]) <= tv.params.steering_rate_max + 1e-9
    assert abs(result.action[1]) <= tv.params.yaw_moment_max + 1e-9
    assert np.isfinite(result.cost)


def test_tv_off_controller_forces_zero_yaw_moment(controllers):
    _, equal = controllers
    state = np.array([12.0, 0.0, 0.0, equal.reference.target_speed, 0.0, 0.0, 0.0])
    result = equal.act(state)
    assert result.action[1] == 0.0

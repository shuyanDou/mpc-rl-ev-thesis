import numpy as np

from ev_tv.controllers.base import BaseController, ControlResult
from ev_tv.controllers.sac import DLCSACController
from ev_tv.reference.dlc import DLCReference
from ev_tv.vehicle.params import VehicleParams


class FixedBaseline(BaseController):
    def act(self, state, reference=None, params=None):
        return ControlResult(np.array([0.9, 5500.0]), solve_time_ms=0.2)

    @property
    def dt(self):
        return 0.05

    @property
    def n_state(self):
        return 7

    @property
    def n_control(self):
        return 2


def test_untrained_pure_actor_has_physical_output_shape():
    params = VehicleParams()
    reference = DLCReference(target_speed=50.0 / 3.6)
    controller = DLCSACController(params, reference, tv_enabled=False)
    result = controller.act(np.array([0, 0, 0, reference.target_speed, 0, 0, 0]))
    assert result.action.shape == (2,)
    assert result.action[1] == 0.0
    assert abs(result.action[0]) <= params.steering_rate_max
    assert result.solve_time_ms >= result.info["nn_time_ms"]


def test_residual_actor_stays_inside_combined_actuator_limits():
    params = VehicleParams()
    reference = DLCReference()
    controller = DLCSACController(
        params, reference, tv_enabled=True, baseline=FixedBaseline(), residual_fraction=0.2
    )
    result = controller.act(np.array([0, 0, 0, reference.target_speed, 0, 0, 0]))
    assert abs(result.action[0]) <= params.steering_rate_max
    assert abs(result.action[1]) <= params.yaw_moment_max
    assert result.info["residual"]

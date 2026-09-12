import casadi as ca
import numpy as np

from ev_tv.vehicle.double_track import I_VX, I_VY, I_YAW_RATE
from ev_tv.vehicle.dynamic_bicycle import dynamic_bicycle_casadi, dynamic_bicycle_numpy
from ev_tv.vehicle.params import VehicleParams


def test_dynamic_bicycle_numpy_matches_casadi():
    params = VehicleParams()
    target = 70.0 / 3.6
    state = np.array([12.0, 0.3, 0.04, 19.0, 0.4, 0.12, 0.03])
    control = np.array([0.08, 900.0])
    x = ca.SX.sym("x", 7)
    u = ca.SX.sym("u", 2)
    fn = ca.Function("dynamic_bicycle_test", [x, u], [dynamic_bicycle_casadi(x, u, params, target)])

    expected = dynamic_bicycle_numpy(state, control, params, target)
    actual = np.asarray(fn(state, control)).reshape(-1)
    assert np.allclose(expected, actual, rtol=1e-11, atol=1e-11)


def test_dynamic_bicycle_target_speed_straight_equilibrium():
    params = VehicleParams()
    target = 70.0 / 3.6
    state = np.array([0.0, 0.0, 0.0, target, 0.0, 0.0, 0.0])
    derivative = dynamic_bicycle_numpy(state, np.zeros(2), params, target)

    assert abs(derivative[I_VX]) < 1e-10
    assert abs(derivative[I_VY]) < 1e-12
    assert abs(derivative[I_YAW_RATE]) < 1e-12


def test_positive_steering_and_yaw_moment_have_positive_yaw_acceleration():
    params = VehicleParams()
    target = 20.0
    steered = np.array([0.0, 0.0, 0.0, target, 0.0, 0.0, 0.04])
    straight = steered.copy()
    straight[6] = 0.0

    steer_dx = dynamic_bicycle_numpy(steered, np.zeros(2), params, target)
    moment_dx = dynamic_bicycle_numpy(straight, np.array([0.0, 1000.0]), params, target)
    assert steer_dx[I_YAW_RATE] > 0.0
    assert steer_dx[I_VY] > 0.0
    assert moment_dx[I_YAW_RATE] > 0.0

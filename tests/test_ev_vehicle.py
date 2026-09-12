import numpy as np

from ev_tv.vehicle.double_track import DoubleTrackPlant, I_YAW_RATE
from ev_tv.vehicle.params import VehicleParams
from ev_tv.vehicle.torque_allocator import TorqueAllocator
from ev_tv.vehicle.tyre import BrushTyre


def test_static_loads_and_parameter_overrides():
    nominal = VehicleParams()
    assert np.isclose(sum(nominal.static_normal_loads), nominal.m * nominal.g)
    low_mu = nominal.with_overrides(mu=0.7)
    assert low_mu.mu == 0.7
    assert nominal.mu == 1.0


def test_brush_tyre_is_odd_and_respects_friction_limit():
    tyre = BrushTyre()
    alpha = np.array([-0.2, -0.05, 0.05, 0.2])
    fz = np.full(4, 4000.0)
    result = tyre.forces(alpha, np.zeros(4), fz, 0.8, np.full(4, 80_000.0))

    assert np.allclose(result.fy, -result.fy[::-1])
    assert np.all(result.utilization <= 1.0 + 1e-12)


def test_allocator_equal_torque_has_zero_yaw_moment():
    params = VehicleParams()
    allocator = TorqueAllocator(params)
    result = allocator.allocate(4000.0, 2000.0, tv_enabled=False, steering_angle=0.0)

    assert np.isclose(result.wheel_torques[0], result.wheel_torques[1])
    assert np.isclose(result.wheel_torques[2], result.wheel_torques[3])
    assert abs(result.requested_mz) < 1e-12
    assert abs(result.achieved_mz) < 1e-10


def test_allocator_tracks_feasible_differential_yaw_moment():
    allocator = TorqueAllocator(VehicleParams())
    result = allocator.allocate(3000.0, 1500.0, tv_enabled=True, steering_angle=0.0)

    assert np.isclose(result.achieved_fx, 3000.0, atol=1e-8)
    assert np.isclose(result.achieved_mz, 1500.0, atol=1e-8)
    assert np.all(np.abs(result.wheel_forces) <= result.force_limits + 1e-9)
    assert result.wheel_torques[1] > result.wheel_torques[0]


def test_straight_equal_torque_preserves_lateral_equilibrium():
    params = VehicleParams()
    plant = DoubleTrackPlant(params, dt=0.01, num_substeps=2)
    state = plant.initial_state(speed=20.0)
    torque = np.full(4, 100.0)

    state_next, diagnostics = plant.step(state, torque, steering_rate=0.0)
    assert abs(state_next[1]) < 1e-12
    assert abs(state_next[I_YAW_RATE]) < 1e-12
    assert abs(diagnostics.total_yaw_moment) < 1e-9
    assert np.all(diagnostics.tyre_utilization <= 1.0 + 1e-12)


def test_differential_torque_produces_positive_yaw_response():
    params = VehicleParams()
    plant = DoubleTrackPlant(params, dt=0.02, num_substeps=2)
    state = plant.initial_state(speed=20.0)
    torque = np.array([-150.0, 150.0, -150.0, 150.0])

    state_next, diagnostics = plant.step(state, torque, steering_rate=0.0)
    assert diagnostics.total_yaw_moment > 0.0
    assert state_next[I_YAW_RATE] > 0.0


def test_integration_converges_when_step_is_halved():
    params = VehicleParams()
    coarse = DoubleTrackPlant(params, dt=0.02, num_substeps=1)
    fine = DoubleTrackPlant(params, dt=0.01, num_substeps=1)
    state0 = coarse.initial_state(speed=18.0)
    torque = np.array([80.0, 130.0, 80.0, 130.0])

    coarse_state, _ = coarse.step(state0, torque, steering_rate=0.15)
    fine_state, _ = fine.step(state0, torque, steering_rate=0.15)
    fine_state, _ = fine.step(fine_state, torque, steering_rate=0.15)
    assert np.allclose(coarse_state, fine_state, rtol=2e-4, atol=2e-5)

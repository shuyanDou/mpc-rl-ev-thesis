"""Unit tests for the planar double-track vehicle model and simulator.

All tests are skipped until Phase 1 implementation is complete.
"""

import pytest
import numpy as np

from leap_ev.vehicle.params import VehicleParams
from leap_ev.vehicle.tyre import DugoffTyre
from leap_ev.vehicle.planar_dt import PlanarDoubleTrackModel
from leap_ev.vehicle.simulator import Simulator


@pytest.fixture
def rcv_sim() -> Simulator:
    params = VehicleParams.rcv_default()
    tyre = DugoffTyre(Calpha=params.Calpha, Ckappa=params.Ckappa)
    model = PlanarDoubleTrackModel(params=params, tyre=tyre)
    return Simulator(model=model, dt=0.01)


@pytest.mark.skip("Phase 1 todo")
def test_zero_input_zero_acceleration(rcv_sim: Simulator) -> None:
    """With u = 0 and forward velocity, longitudinal acc should be near zero."""
    x0 = np.array([20.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    u0 = np.zeros(4)
    x1 = rcv_sim.step(x0, u0)
    assert abs(x1[0] - x0[0]) < 0.5


@pytest.mark.skip("Phase 1 todo")
def test_straight_line_yaw_rate_zero(rcv_sim: Simulator) -> None:
    """Straight-line driving with zero steering should produce omega_z ≈ 0."""
    x0 = np.array([20.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    u0 = np.zeros(4)
    traj = rcv_sim.rollout(x0, np.tile(u0, (100, 1)))
    assert np.all(np.abs(traj[:, 2]) < 1e-6)


@pytest.mark.skip("Phase 1 todo")
def test_simulator_rk4_conservation(rcv_sim: Simulator) -> None:
    """RK4 step must conserve speed to within integration tolerance."""
    x0 = np.array([20.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    u0 = np.zeros(4)
    x1 = rcv_sim.step(x0, u0)
    speed_0 = np.hypot(x0[0], x0[1])
    speed_1 = np.hypot(x1[0], x1[1])
    assert abs(speed_1 - speed_0) < 0.1

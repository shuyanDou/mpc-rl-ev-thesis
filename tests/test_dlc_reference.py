import numpy as np

from ev_tv.reference.dlc import DLCReference
from ev_tv.vehicle.params import VehicleParams


def test_dlc_reference_has_two_smooth_lane_changes():
    ref = DLCReference()
    samples = ref.sample(np.array([0.0, 15.0, 40.0, 50.0, 60.0, 85.0, 125.0]))

    assert np.allclose(samples.y, [0.0, 0.0, 3.5, 3.5, 3.5, 0.0, 0.0])
    assert np.allclose(samples.heading[[0, 1, 2, 4, 5, 6]], 0.0, atol=1e-12)
    assert np.allclose(samples.curvature[[0, 1, 2, 4, 5, 6]], 0.0, atol=1e-12)
    assert np.any(ref.sample(np.linspace(15.1, 39.9, 100)).curvature > 0.0)
    assert np.any(ref.sample(np.linspace(15.1, 39.9, 100)).curvature < 0.0)
    assert ref.path_length > ref.length


def test_vehicle_footprint_corridor_and_policy_observation():
    params = VehicleParams()
    ref = DLCReference()
    centre = np.array([50.0, 3.5, 0.0, ref.target_speed, 0.0, 0.0, 0.0])
    outside = centre.copy()
    outside[1] += 1.0

    assert ref.contains_vehicle(centre, params)
    assert not ref.contains_vehicle(outside, params)
    obs = ref.policy_observation(centre, np.array([0.1, 100.0]))
    assert obs.shape == (12,)
    assert np.all(np.isfinite(obs))
    assert abs(obs[0]) < 1e-12


def test_horizon_is_monotone_and_clamped_to_route():
    ref = DLCReference(target_speed=20.0)
    horizon = ref.horizon(120.0, dt=0.1, steps=10)
    assert np.all(np.diff(horizon.x) >= 0.0)
    assert horizon.x[-1] == ref.length

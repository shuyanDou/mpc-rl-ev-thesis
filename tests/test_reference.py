"""Unit tests for the DLC reference trajectory generator.

All tests are skipped until Phase 1 implementation is complete.
"""

import pytest
import numpy as np

from leap_ev.vehicle.params import VehicleParams
from leap_ev.reference.dlc import generate_dlc_reference


@pytest.fixture
def rcv_params() -> VehicleParams:
    return VehicleParams.rcv_default()


@pytest.mark.skip("Phase 1 todo")
def test_dlc_reference_shape(rcv_params: VehicleParams) -> None:
    """Reference array must have shape (T, 5)."""
    vx = 85.0 / 3.6
    t, ref = generate_dlc_reference(vx_target=vx, mu=1.0, params=rcv_params)
    assert ref.ndim == 2
    assert ref.shape[1] == 5
    assert ref.shape[0] == len(t)


@pytest.mark.skip("Phase 1 todo")
def test_dlc_reference_dimensions(rcv_params: VehicleParams) -> None:
    """Reference time vector must span roughly track_length / vx_target seconds."""
    vx = 85.0 / 3.6
    track = 125.0
    t, ref = generate_dlc_reference(
        vx_target=vx, mu=1.0, params=rcv_params, track_length=track
    )
    expected_duration = track / vx
    assert abs(t[-1] - expected_duration) < 1.0

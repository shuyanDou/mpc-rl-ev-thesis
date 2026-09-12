"""Tests for the varying-curvature (scaled LMS) spline track."""

import numpy as np

from ev_tv.reference.spline_track import load_lms_track

LMS_LAP = 8.7105  # raw LMS lap length [m]


def test_scaling_of_pathlength_and_curvature():
    scale = 120.0
    tr = load_lms_track(scale=scale)
    assert abs(tr.pathlength - scale * LMS_LAP) < 1e-2
    # curvature = 1/radius, so it scales by 1/scale: peak |kappa| ~ 4/scale.
    assert abs(np.max(np.abs(tr.kapparef)) - 4.0 / scale) < 1e-9


def test_curvature_spline_reasonable():
    scale = 100.0
    tr = load_lms_track(scale=scale)
    k = tr.curvature_casadi()
    # In the middle of a straight section the spline curvature is ~0.
    straight = np.where(np.abs(tr.kapparef) < 1e-6)[0]
    i = straight[len(straight) // 2]
    assert abs(float(k(tr.sref[i]))) < 1e-2
    # Peak curvature over a lap is ~ the scaled R_min (= scale * 0.25 m). The
    # B-spline overshoots the piecewise-constant kappa at its steps, so allow
    # some headroom above 4/scale.
    grid = np.linspace(0.0, tr.pathlength, 2000)
    kmax = max(abs(float(k(s))) for s in grid)
    assert 0.9 * (4.0 / scale) <= kmax <= 1.4 * (4.0 / scale)


def test_frenet_to_cartesian_centerline_matches_samples():
    tr = load_lms_track(scale=100.0)
    x, y, _ = tr.frenet_to_cartesian(tr.sref, np.zeros_like(tr.sref))
    assert np.allclose(x, tr.xref, atol=1e-6)
    assert np.allclose(y, tr.yref, atol=1e-6)


def test_offset_is_perpendicular_and_unit():
    tr = load_lms_track(scale=100.0)
    s = tr.sref[50]
    x0, y0, psi = tr.frenet_to_cartesian(s, 0.0)
    xn, yn, _ = tr.frenet_to_cartesian(s, 1.0)
    d = np.array([xn[0] - x0[0], yn[0] - y0[0]])
    assert abs(np.hypot(*d) - 1.0) < 1e-6                      # |offset| == |n|
    tangent = np.array([np.cos(psi[0]), np.sin(psi[0])])
    assert abs(float(d @ tangent)) < 1e-6                      # perpendicular to track

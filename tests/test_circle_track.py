"""Tests for the constant-curvature circular track."""

import math

import numpy as np

from ev_tv.reference.circle_track import CircleTrack

R = 150.0
CENTER = (0.0, R)  # convention: circle center at (0, R)


def test_curvature_and_pathlength():
    tr = CircleTrack(R)
    assert math.isclose(tr.curvature, 1.0 / R)
    assert math.isclose(tr.pathlength, 2.0 * math.pi * R)


def test_curvature_casadi_is_constant():
    k = CircleTrack(R).curvature_casadi()
    assert math.isclose(float(k(0.0)), 1.0 / R)
    assert math.isclose(float(k(123.4)), 1.0 / R)


def test_frenet_to_cartesian_origin():
    x, y, psi = CircleTrack(R).frenet_to_cartesian(0.0, 0.0)
    assert np.allclose([x[0], y[0], psi[0]], [0.0, 0.0, 0.0], atol=1e-9)


def test_centerline_lies_on_circle():
    cx, cy = CircleTrack(R).centerline_xy(200)
    radius = np.hypot(cx - CENTER[0], cy - CENTER[1])
    assert np.allclose(radius, R, atol=1e-6)


def test_positive_offset_moves_inward():
    s = np.array([10.0, 50.0, 200.0])
    x, y, _ = CircleTrack(R).frenet_to_cartesian(s, np.ones_like(s))
    radius = np.hypot(x - CENTER[0], y - CENTER[1])
    # n>0 is toward the center, so the radius shrinks by exactly n.
    assert np.allclose(radius, R - 1.0, atol=1e-6)

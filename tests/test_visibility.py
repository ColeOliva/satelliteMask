import numpy as np

from satmask.orbit.tle import angular_separation_deg, filter_visible_positions


def test_angular_separation():
    a = angular_separation_deg(10.0, 20.0, 10.0, 20.0)
    assert abs(a) < 1e-8

    b = angular_separation_deg(0.0, 0.0, 180.0, 0.0)
    assert abs(b - 180.0) < 1e-6


def test_filter_visible_positions():
    ra = np.array([180.0, 181.0])
    dec = np.array([0.0, 0.0])
    alt = np.array([-10.0, 10.0])
    center_ra = 180.0
    center_dec = 0.0
    fov = 10.0

    mask = filter_visible_positions(
        ra, dec, alt, center_ra, center_dec, fov, min_alt_deg=0.0
    )
    assert mask.tolist() == [False, True]

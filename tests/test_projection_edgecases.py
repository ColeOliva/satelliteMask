import math

from satmask.geometry.projection import ra_dec_to_pixel


def test_ra_wraparound_near_center():
    w, h = 800, 600
    center_ra, center_dec = 0.0, 0.0
    # RA 359 deg should be 1 deg west of center
    px, py = ra_dec_to_pixel(
        359.0,
        0.0,
        center_ra,
        center_dec,
        fov_deg=10.0,
        width=w,
        height=h,
    )
    # center pixel
    cx, cy = w / 2.0, h / 2.0
    # compute expected pixel shift for 1 deg offset
    fov_rad = math.radians(10.0)
    focal_scale = w / (2.0 * math.tan(fov_rad / 2.0))
    expected_shift = focal_scale * math.radians(1.0)
    assert px < cx
    assert abs(abs(px - cx) - expected_shift) < 2.0  # within a few pixels
    assert abs(py - cy) < 1e-6


def test_near_pole_projection():
    w, h = 800, 600
    center_ra, center_dec = 0.0, 89.0
    # a point at dec 89.5 (near pole) should not raise and should be near center
    px, py = ra_dec_to_pixel(
        10.0,
        89.5,
        center_ra,
        center_dec,
        fov_deg=5.0,
        width=w,
        height=h,
    )
    assert 0 <= px <= w
    assert 0 <= py <= h

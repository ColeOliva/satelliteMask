from satmask.geometry.projection import ra_dec_to_pixel


def test_center_maps_to_center():
    w, h = 800, 600
    ra0, dec0 = 150.0, 20.0
    px, py = ra_dec_to_pixel(
        ra0,
        dec0,
        ra0,
        dec0,
        fov_deg=10.0,
        width=w,
        height=h,
    )
    assert abs(px - w / 2) < 1e-6
    assert abs(py - h / 2) < 1e-6

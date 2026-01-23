import numpy as np

from satmask.orbit.tle import (_circle_overlap_fraction,
                               shadow_status_from_positions)


def test_circle_overlap_no_overlap():
    assert _circle_overlap_fraction(0.1, 0.1, 0.3) == 0.0


def test_circle_overlap_full_inside():
    # small circle inside big one
    assert _circle_overlap_fraction(0.1, 0.5, 0.0) == 1.0


def test_shadow_status_simple():
    # Place sun far along +x, earth center at origin.
    # Satellite directly behind Earth on -x should be umbra
    sat_pos = np.array([[ -7000.0, 0.0, 0.0 ]])
    sun_pos = np.array([[ 1.5e8, 0.0, 0.0 ]])  # far +x
    stat = shadow_status_from_positions(sat_pos, sun_pos)
    assert stat[0] == 2  # umbra

    # Satellite to side should be lit
    sat_pos2 = np.array([[ 7000.0, 7000.0, 0.0 ]])
    stat2 = shadow_status_from_positions(sat_pos2, sun_pos)
    assert stat2[0] == 0  # lit

    # Satellite near limb should be penumbra (sep close to alpha_e +/- alpha_s)
    sat_pos3 = np.array([[ -6371.0 - 700.0, 0.0, 0.0 ]])
    stat3 = shadow_status_from_positions(sat_pos3, sun_pos)
    assert stat3[0] in (1, 2)  # penumbra or umbra depending on numbers

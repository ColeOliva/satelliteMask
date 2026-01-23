from types import SimpleNamespace

import numpy as np
from astropy.time import Time

from satmask.orbit.tle import sample_satellite_radec


class DummyRA:
    def __init__(self, hours):
        self.hours = np.array(hours)


class DummyDec:
    def __init__(self, degrees):
        self.degrees = np.array(degrees)


class DummySat:
    def at(self, times):
        # ignore times, return object with radec() method
        def radec():
            return (
                DummyRA([10.0, 10.1, 10.2]),
                DummyDec([20.0, 20.0, 20.0]),
                None,
            )

        return SimpleNamespace(radec=radec)


def test_sample_satellite_radec_basic():
    sat = DummySat()
    t0 = Time("2026-01-01T00:00:00")
    times, ra_deg, dec_deg, alt, az = sample_satellite_radec(sat, t0, 10.0, samples=3)
    assert len(ra_deg) == 3
    assert len(dec_deg) == 3
    # ra in degrees is hours * 15
    assert abs(ra_deg[0] - 150.0) < 1e-6
    # alt/az are None because no observer passed
    assert alt is None
    assert az is None

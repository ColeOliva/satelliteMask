from types import SimpleNamespace

import numpy as np

from satmask.orbit.tle import compute_illumination_fraction


class DummySat:
    def __init__(self, pos):
        self._pos = np.array(pos)

    def at(self, times):
        return SimpleNamespace(position=SimpleNamespace(km=self._pos.T))


class DummySun:
    def __init__(self, pos):
        self._pos = np.array(pos)

    def at(self, times):
        return SimpleNamespace(position=SimpleNamespace(km=self._pos.T))


class FakeLoad:
    def __init__(self, sun):
        self._sun = sun

    def __getitem__(self, key):
        if key == "sun":
            return self._sun
        raise KeyError


def test_illumination_umbra_penumbra(monkeypatch):
    # satellite behind earth => umbra => illumination close to 0
    sat_pos = np.array([[-7000.0, 0.0, 0.0]])
    sun_pos = np.array([[1.5e8, 0.0, 0.0]])

    sat = DummySat(sat_pos)
    sun = DummySun(sun_pos)

    # monkeypatch load to return our FakeLoad
    monkeypatch.setattr("satmask.orbit.tle.load", lambda x: FakeLoad(sun))

    # call compute_illumination_fraction without observer (observer at earth center proxy)
    frac = compute_illumination_fraction(sat, None, None, None, None)
    assert np.all(frac == 0.0)

    # satellite to side => lit
    sat2 = DummySat(np.array([[7000.0, 7000.0, 0.0]]))
    frac2 = compute_illumination_fraction(sat2, None, None, None, None)
    assert np.all(frac2 > 0.1)

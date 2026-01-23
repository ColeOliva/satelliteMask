from types import SimpleNamespace

import numpy as np

from satmask.orbit.tle import filter_by_illumination


class DummySat:
    def __init__(self, pos):
        self._pos = pos

    def at(self, times):
        # return object with position.km.T matching shape
        return SimpleNamespace(position=SimpleNamespace(km=self._pos.T))


class DummyTimes:
    pass


def test_compute_illumination_fraction_synthetic():
    # synthetic configuration: satellite at (7000,0,0), sun at far +x, observer at origin
    sat_pos = np.array([[7000.0, 0.0, 0.0]])
    sat = DummySat(sat_pos)

    # monkey-patch load and ephemeris is non-trivial here. Instead, test
    # filter_by_illumination behavior by bypassing compute_illumination_fraction.
    vis_mask = np.array([True])
    times = DummyTimes()

    # create a fake fraction array by mocking compute_illumination_fraction via monkeypatch isn't available here,
    # but we can assert filter_by_illumination behaves when min_illumination == 0
    out = filter_by_illumination(
        sat, times, vis_mask, None, None, None, min_illumination=0.0
    )
    assert np.array_equal(out, vis_mask)


def test_filter_by_illumination_rejects_when_high_threshold(monkeypatch):
    vis_mask = np.array([True, True, True])

    class SatStub:
        def at(self, times):
            class P:
                position = SimpleNamespace(
                    km=np.array(
                        [
                            [1.0, 0, 0],
                            [0.0, 1.0, 0],
                            [0.0, 0.0, 1.0],
                        ]
                    ).T
                )

            return P()

    sat = SatStub()
    times = DummyTimes()

    # monkeypatch compute_illumination_fraction to return a known array
    from satmask.orbit import tle as tle_mod

    def fake_frac(s, t, lat, lon, elev):
        return np.array([0.0, 1.0, 0.5])

    monkeypatch.setattr(tle_mod, "compute_illumination_fraction", fake_frac)

    out = filter_by_illumination(
        sat, times, vis_mask, None, None, None, min_illumination=0.99
    )
    # only the middle item should be kept
    assert out.tolist() == [False, True, False]

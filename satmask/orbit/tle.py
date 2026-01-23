from datetime import timedelta
from typing import List

import numpy as np
from skyfield.api import EarthSatellite, load


def load_tles(path: str) -> List[EarthSatellite]:
    """Load TLE file (simple format: each satellite is two or three lines)"""
    sats: List[EarthSatellite] = []
    lines = open(path).read().strip().splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("1 ") or lines[i].startswith("2 "):
            # assume previous line was name
            if i >= 1:
                name = lines[i - 1].strip()
            else:
                name = "unknown"
            line1 = lines[i]
            line2 = lines[i + 1]
            sats.append(EarthSatellite(line1, line2, name))
            i += 2
        else:
            # a named line preceding tle
            i += 1
    return sats


def sample_satellite_radec(sat: EarthSatellite, t0, exptime_s: float, samples: int = 20):
    """Return arrays of (times, ra_deg, dec_deg, alt_deg, az_deg) sampled across exposure.

    t0 should be a skyfield Time object.
    """
    ts = load.timescale()
    ts_ = ts
    times = ts_.utc(
        t0.utc.year,
        t0.utc.month,
        t0.utc.day,
        t0.utc.hour,
        t0.utc.minute,
        t0.utc.second + np.linspace(0, exptime_s, samples),
    )

    geocentric = sat.at(times)
    astrometric = geocentric
    # get RA/Dec in degrees
    ra_hours, dec_deg, distance = astrometric.radec()
    # alt/az require observer; leave to geometry/orbit-level code if needed

    return times, ra_hours.hours * 15.0, dec_deg.degrees

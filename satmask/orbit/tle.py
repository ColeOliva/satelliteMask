import math
from datetime import timedelta
from typing import List, Optional, Tuple

import numpy as np
from skyfield.api import EarthSatellite, load, wgs84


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


def _build_timescale(t0, exptime_s: float, samples: int):
    ts = load.timescale()
    # t0 is astropy.time.Time; use its UTC components
    # allow fractional seconds by adding linspace to the second
    times = ts.utc(
        t0.utc.year,
        t0.utc.month,
        t0.utc.day,
        t0.utc.hour,
        t0.utc.minute,
        t0.utc.second + np.linspace(0, exptime_s, samples),
    )
    return times


def sample_satellite_radec(
    sat: EarthSatellite,
    t0,
    exptime_s: float,
    samples: int = 20,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    elevation_m: Optional[float] = None,
) -> Tuple:
    """Sample a satellite across the exposure and return arrays:

    returns: times, ra_deg, dec_deg, alt_deg_or_None, az_deg_or_None

    If lat/lon/elevation are provided, alt/az arrays are returned, otherwise None for alt/az.
    """
    times = _build_timescale(t0, exptime_s, samples)

    geocentric = sat.at(times)
    ra_hours, dec, distance = geocentric.radec()
    ra_deg = ra_hours.hours * 15.0
    dec_deg = dec.degrees

    alt_deg = None
    az_deg = None
    if lat is not None and lon is not None:
        observer = wgs84.latlon(latitude_degrees=lat, longitude_degrees=lon, elevation_m=elevation_m or 0)
        topocentric = (sat - observer).at(times)
        a, z, d = topocentric.altaz()
        alt_deg = a.degrees
        az_deg = z.degrees

    return times, ra_deg, dec_deg, alt_deg, az_deg


def angular_separation_deg(ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float) -> float:
    """Return angular separation in degrees between two RA/Dec points."""
    ra1 = math.radians(ra1_deg)
    dec1 = math.radians(dec1_deg)
    ra2 = math.radians(ra2_deg)
    dec2 = math.radians(dec2_deg)

    sin_d1 = math.sin(dec1)
    sin_d2 = math.sin(dec2)
    cos_d1 = math.cos(dec1)
    cos_d2 = math.cos(dec2)
    delta_ra = ra2 - ra1
    cos_delta = math.cos(delta_ra)

    cos_angle = sin_d1 * sin_d2 + cos_d1 * cos_d2 * cos_delta
    # numerical safety
    cos_angle = min(1.0, max(-1.0, cos_angle))
    angle_rad = math.acos(cos_angle)
    return math.degrees(angle_rad)


def filter_visible_positions(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    alt_deg: Optional[np.ndarray],
    center_ra_deg: float,
    center_dec_deg: float,
    fov_deg: float,
    min_alt_deg: float = 0.0,
) -> np.ndarray:
    """Return boolean mask for positions that are above horizon and inside FOV.

    - If alt_deg is None, horizon check is skipped.
    - fov_deg is the full width; we use a circular radius = fov_deg/2 for simplicity.
    """
    n = len(ra_deg)
    mask = np.ones(n, dtype=bool)

    # horizon check
    if alt_deg is not None:
        mask &= np.array(alt_deg) >= min_alt_deg

    # FOV check (angular separation from center)
    radius = fov_deg / 2.0
    ang_sep = np.array([
        angular_separation_deg(r, d, center_ra_deg, center_dec_deg) for r, d in zip(ra_deg, dec_deg)
    ])
    mask &= ang_sep <= radius

    return mask


def compute_illumination_fraction(
    sat: EarthSatellite, times, lat: Optional[float], lon: Optional[float], elevation_m: Optional[float]
) -> np.ndarray:
    """Compute illuminated fraction for satellite at given times as seen from observer.

    Returns array of fractions in [0, 1]. If observer lat/lon is None, returns fraction based on phase angle between
    sun-satellite and satellite-observer vectors computed with Earth's center as proxy for observer.

    Note: This is an approximation sufficient for filtering; for precise photometry, use detailed BRDF/phase models.
    """
    # load ephemeris lazily
    eph = load("de421.bsp")
    sun = eph["sun"]

    sat_pos = sat.at(times).position.km.T  # shape (n, 3)
    sun_pos = sun.at(times).position.km.T  # shape (n, 3)

    if lat is not None and lon is not None:
        observer = wgs84.latlon(latitude_degrees=lat, longitude_degrees=lon, elevation_m=elevation_m or 0)
        obs_pos = observer.at(times).position.km.T
    else:
        # use Earth's center as proxy (sub-optimal but OK for coarse filtering)
        obs_pos = np.zeros_like(sat_pos)

    v_sun = sun_pos - sat_pos
    v_obs = obs_pos - sat_pos

    # angle between v_sun and v_obs
    dot = np.sum(v_sun * v_obs, axis=1)
    norms = np.linalg.norm(v_sun, axis=1) * np.linalg.norm(v_obs, axis=1)
    # avoid division by zero
    norms = np.where(norms == 0, 1e-12, norms)
    cos_phase = dot / norms
    cos_phase = np.clip(cos_phase, -1.0, 1.0)
    phase_rad = np.arccos(cos_phase)

    frac = (1.0 + np.cos(phase_rad)) / 2.0
    return frac


def filter_by_illumination(
    sat: EarthSatellite,
    times,
    vis_mask: np.ndarray,
    lat: Optional[float],
    lon: Optional[float],
    elevation_m: Optional[float],
    min_illumination: float = 0.0,
) -> np.ndarray:
    """Return updated visibility mask where positions have illumination fraction >= min_illumination.

    Uses `compute_illumination_fraction` to estimate illuminated fraction.
    """
    if min_illumination <= 0.0:
        return vis_mask

    frac = compute_illumination_fraction(sat, times, lat, lon, elevation_m)
    illum_mask = frac >= min_illumination
    new_mask = vis_mask & illum_mask
    return new_mask


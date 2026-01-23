import math
from typing import List, Optional, Tuple

import numpy as np

try:
    from skyfield.api import EarthSatellite, load, wgs84
except Exception:  # pragma: no cover - optional dependency
    EarthSatellite = None
    load = None
    wgs84 = None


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
    # t0 is astropy.time.Time; convert to a Python datetime to access components
    try:
        dt = t0.to_datetime()
    except Exception:
        # fallback: try attributes that may exist
        dt = getattr(t0, 'utc', t0)
    secs = dt.second + np.linspace(0, exptime_s, samples)
    times = ts.utc(dt.year, dt.month, dt.day, dt.hour, dt.minute, secs)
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


def _circle_overlap_fraction(r: float, R: float, d: float) -> float:
    """Return fractional overlap area of two circles.

    Radii r (sun) and R (earth) are in the same units (radians here for angular
    radii). Returns fraction of the small circle that is covered by overlap.
    """
    # if no overlap
    if d >= r + R:
        return 0.0
    # if one circle is fully inside the other
    if d <= abs(R - r):
        return 1.0 if r <= R else (np.pi * r * r) / (np.pi * r * r)

    # general overlap area (two-circle intersection); use formula for area,
    # then divide by small circle area (pi*r^2)
    r2 = r * r
    R2 = R * R
    d2 = d * d

    alpha = np.arccos((d2 + r2 - R2) / (2 * d * r))
    beta = np.arccos((d2 + R2 - r2) / (2 * d * R))
    term = max(0.0, (-d + r + R) * (d + r - R) * (d - r + R) * (d + r + R))
    overlap = r2 * alpha + R2 * beta - 0.5 * np.sqrt(term)
    small_area = np.pi * r2
    return float(np.clip(overlap / small_area, 0.0, 1.0))


def compute_illumination_fraction(
    sat: EarthSatellite,
    times,
    lat: Optional[float],
    lon: Optional[float],
    elevation_m: Optional[float],
) -> np.ndarray:
    """Compute illuminated fraction for satellite at given times as seen from observer.

    Returns array of fractions in [0, 1]. If observer lat/lon is None, returns fraction
    based on phase angle between sun-satellite and satellite-observer vectors computed
    with Earth's center as proxy for observer.

    This implementation improves on a simple phase-only model by accounting for Earth's
    umbral and penumbral occlusion of the Sun (partial or total eclipses). The final
    illumination is roughly:
      illumination = phase_fraction * solar_visibility_fraction
    where solar_visibility_fraction accounts for partial/total blocking by the Earth
    as seen from the satellite.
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
        # use Earth's center as proxy
        obs_pos = np.zeros_like(sat_pos)

    v_sun = sun_pos - sat_pos
    v_obs = obs_pos - sat_pos

    # phase angle between sun direction and observer direction (as seen from satellite)
    dot = np.sum(v_sun * v_obs, axis=1)
    norms = np.linalg.norm(v_sun, axis=1) * np.linalg.norm(v_obs, axis=1)
    norms = np.where(norms == 0, 1e-12, norms)
    cos_phase = dot / norms
    cos_phase = np.clip(cos_phase, -1.0, 1.0)
    phase_rad = np.arccos(cos_phase)
    phase_frac = (1.0 + np.cos(phase_rad)) / 2.0

    # compute shadow status and solar visibility
    status = shadow_status_from_positions(sat_pos, sun_pos)
    solar_vis = np.ones(len(status), dtype=float)
    # if umbra -> zero
    solar_vis[status == 2] = 0.0
    # if penumbra -> compute partial blocking fraction
    pen_idx = np.where(status == 1)[0]
    if pen_idx.size > 0:
        for i in pen_idx:
            sp = sat_pos[i]
            ss = sun_pos[i]
            v_sun = ss - sp
            v_earth = -sp
            d_sun = np.linalg.norm(v_sun)
            d_earth = np.linalg.norm(v_earth)
            alpha_s = np.arcsin(min(1.0, 695700.0 / d_sun))
            alpha_e = np.arcsin(min(1.0, 6371.0 / d_earth))
            # angular separation
            cos_sep = np.dot(v_sun, v_earth) / (d_sun * d_earth)
            cos_sep = float(np.clip(cos_sep, -1.0, 1.0))
            sep = np.arccos(cos_sep)
            overlap_frac = _circle_overlap_fraction(alpha_s, alpha_e, sep)
            # fraction of solar disk still visible
            solar_vis[i] = max(0.0, 1.0 - overlap_frac)

    illum = phase_frac * solar_vis
    # clip numerical issues
    return np.clip(illum, 0.0, 1.0)


def shadow_status_from_positions(
    sat_pos: np.ndarray,
    sun_pos: np.ndarray,
    earth_radius_km: float = 6371.0,
    sun_radius_km: float = 695700.0,
) -> np.ndarray:
    """Determine shadow status for each position.

    Returns integer array: 0=lit, 1=penumbra, 2=umbra.

    Algorithm (per-satellite, per-time):
      - compute vector from satellite to Sun and to Earth center
      - compute angular radii (alpha_e, alpha_s) = arcsin(radius / distance)
      - compute angular separation between Sun and Earth centers as seen from
        satellite
      - if sep <= alpha_e - alpha_s => umbra
      - elif sep <= alpha_e + alpha_s => penumbra
      - else lit
    """
    sat_pos = np.asarray(sat_pos)
    sun_pos = np.asarray(sun_pos)
    n = sat_pos.shape[0]
    status = np.zeros(n, dtype=int)

    for i in range(n):
        sp = sat_pos[i]
        ss = sun_pos[i]
        # vector from satellite to sun and to earth center
        v_sun = ss - sp
        v_earth = -sp
        d_sun = np.linalg.norm(v_sun)
        d_earth = np.linalg.norm(v_earth)
        if d_sun == 0 or d_earth == 0:
            status[i] = 0
            continue

        # angular radii
        alpha_s = np.arcsin(min(1.0, sun_radius_km / d_sun))
        alpha_e = np.arcsin(min(1.0, earth_radius_km / d_earth))

        # angular separation between sun and earth centers as seen from satellite
        cos_sep = np.dot(v_sun, v_earth) / (d_sun * d_earth)
        cos_sep = float(np.clip(cos_sep, -1.0, 1.0))
        sep = np.arccos(cos_sep)

        if sep <= max(0.0, alpha_e - alpha_s):
            status[i] = 2  # umbra
        elif sep <= (alpha_e + alpha_s):
            status[i] = 1  # penumbra
        else:
            status[i] = 0  # lit

    return status


def compute_illumination_fraction(
    sat: EarthSatellite, times, lat: Optional[float], lon: Optional[float], elevation_m: Optional[float]
) -> np.ndarray:
    """Compute illuminated fraction for satellite at given times as seen from observer.

    Returns array of fractions in [0, 1]. If observer lat/lon is None, returns fraction based on phase angle between
    sun-satellite and satellite-observer vectors computed with Earth's center as proxy for observer.

    This implementation improves on a simple phase-only model by accounting for Earth's umbral and penumbral
    occlusion of the Sun (partial or total eclipses). The final illumination is roughly:
      illumination = phase_fraction * solar_visibility_fraction
    where solar_visibility_fraction accounts for partial/total blocking by the Earth as seen from the satellite.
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
        # use Earth's center as proxy
        obs_pos = np.zeros_like(sat_pos)

    v_sun = sun_pos - sat_pos
    v_obs = obs_pos - sat_pos

    # phase angle between sun direction and observer direction (as seen from satellite)
    dot = np.sum(v_sun * v_obs, axis=1)
    norms = np.linalg.norm(v_sun, axis=1) * np.linalg.norm(v_obs, axis=1)
    norms = np.where(norms == 0, 1e-12, norms)
    cos_phase = dot / norms
    cos_phase = np.clip(cos_phase, -1.0, 1.0)
    phase_rad = np.arccos(cos_phase)
    phase_frac = (1.0 + np.cos(phase_rad)) / 2.0

    # compute shadow status and solar visibility
    status = shadow_status_from_positions(sat_pos, sun_pos)
    solar_vis = np.ones(len(status), dtype=float)
    # if umbra -> zero
    solar_vis[status == 2] = 0.0
    # if penumbra -> compute partial blocking fraction
    pen_idx = np.where(status == 1)[0]
    if pen_idx.size > 0:
        for i in pen_idx:
            sp = sat_pos[i]
            ss = sun_pos[i]
            v_sun = ss - sp
            v_earth = -sp
            d_sun = np.linalg.norm(v_sun)
            d_earth = np.linalg.norm(v_earth)
            alpha_s = np.arcsin(min(1.0, 695700.0 / d_sun))
            alpha_e = np.arcsin(min(1.0, 6371.0 / d_earth))
            # angular separation
            cos_sep = np.dot(v_sun, v_earth) / (d_sun * d_earth)
            cos_sep = float(np.clip(cos_sep, -1.0, 1.0))
            sep = np.arccos(cos_sep)
            overlap_frac = _circle_overlap_fraction(alpha_s, alpha_e, sep)
            # fraction of solar disk still visible
            solar_vis[i] = max(0.0, 1.0 - overlap_frac)

    illum = phase_frac * solar_vis
    # clip numerical issues
    return np.clip(illum, 0.0, 1.0)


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


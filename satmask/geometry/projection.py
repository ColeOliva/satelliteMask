import math
from typing import Tuple


def gnomonic_project(
    ra_deg: float,
    dec_deg: float,
    center_ra_deg: float,
    center_dec_deg: float,
) -> Tuple[float, float]:
    """Project spherical coords (RA, Dec in degrees) into gnomonic plane coords.

    Returns (x, y) where x,y are tangential plane coordinates (dimensionless).
    Formula from standard astronomy references.
    """
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    ra0 = math.radians(center_ra_deg)
    dec0 = math.radians(center_dec_deg)

    cosc = (
        math.sin(dec0) * math.sin(dec)
        + math.cos(dec0) * math.cos(dec) * math.cos(ra - ra0)
    )
    if cosc <= 0:
        # point is on the opposite hemisphere -> projection singular
        raise ValueError("Point projects behind the plane (cosc<=0)")

    x = (math.cos(dec) * math.sin(ra - ra0)) / cosc
    y = (
        (math.cos(dec0) * math.sin(dec))
        - (math.sin(dec0) * math.cos(dec) * math.cos(ra - ra0))
    ) / cosc

    return x, y


def sky_to_pixel(
    x: float,
    y: float,
    fov_deg: float,
    width: int,
    height: int,
) -> Tuple[float, float]:
    """Convert tangent-plane coords to pixel coordinates.

    - fov_deg is the full field of view across the image width.
    - width/height image pixels.
    """
    # focal scale: pixels per radian on tangent plane
    fov_rad = math.radians(fov_deg)
    focal_scale = width / (
        2.0 * math.tan(fov_rad / 2.0)
    )

    px = (width / 2.0) + x * focal_scale
    py = (height / 2.0) - y * focal_scale  # y downwards in image coordinates
    return px, py


def ra_dec_to_pixel(
    ra_deg: float,
    dec_deg: float,
    center_ra_deg: float,
    center_dec_deg: float,
    fov_deg: float,
    width: int,
    height: int,
) -> Tuple[float, float]:
    x, y = gnomonic_project(ra_deg, dec_deg, center_ra_deg, center_dec_deg)
    return sky_to_pixel(x, y, fov_deg, width, height)

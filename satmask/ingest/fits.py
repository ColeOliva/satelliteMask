from typing import Any, Dict


def extract_fits_metadata(path: str) -> Dict[str, Any]:
    """Extract common observation metadata from a FITS header.

    Returns keys:
      - date_obs (astropy.time.Time)
      - exptime (float)
      - naxis1, naxis2 (int)
      - ra, dec (float, degrees) if present
      - lat, lon, alt (observer) if present

    This function imports astropy lazily. Tests that don't require FITS can import this
    module even if astropy isn't available.
    """
    try:
        from astropy.io import fits
        from astropy.time import Time
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "astropy is required to read FITS files; install astropy or run tests with astropy "
            "available"
        ) from exc

    with fits.open(path) as hdul:
        hdr = hdul[0].header

    meta: Dict[str, Any] = {}

    if "DATE-OBS" in hdr:
        meta["date_obs"] = Time(hdr["DATE-OBS"])  # timezone-independent
    if "EXPTIME" in hdr:
        meta["exptime"] = float(hdr["EXPTIME"])
    if "NAXIS1" in hdr:
        meta["naxis1"] = int(hdr["NAXIS1"])
    if "NAXIS2" in hdr:
        meta["naxis2"] = int(hdr["NAXIS2"])

    # pointing
    if "RA" in hdr and "DEC" in hdr:
        try:
            meta["ra"] = float(hdr["RA"])  # degrees
            meta["dec"] = float(hdr["DEC"])  # degrees
        except Exception:
            pass

    # optional observer location
    if "LAT-OBS" in hdr or "OBS-LAT" in hdr:
        lat_key = "LAT-OBS" if "LAT-OBS" in hdr else "OBS-LAT"
        meta["lat"] = float(hdr[lat_key])
    if "LON-OBS" in hdr or "OBS-LONG" in hdr or "LONG-OBS" in hdr:
        lon_key = (
            "LON-OBS"
            if "LON-OBS" in hdr
            else ("OBS-LONG" if "OBS-LONG" in hdr else "LONG-OBS")
        )
        meta["lon"] = float(hdr[lon_key])
    if "ELEVATION" in hdr:
        meta["elevation"] = float(hdr["ELEVATION"])

    return meta

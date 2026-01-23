Demo:
- Place a FITS file with correct headers (DATE-OBS, EXPTIME, NAXIS1/NAXIS2, RA/DEC)
- Provide a TLE file (tle.txt)
- Run: `satmask predict image.fits --tle tle.txt --out mask.png`

Notes:
- Skyfield may download ephemeris data on first run.
- This demo is intentionally minimal for an MVP; extend with better filtering (horizon, brightness) and validation overlays.

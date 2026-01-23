# Demo / How to use 💡

This folder contains a minimal example to demonstrate `satmask` on a sample FITS file.

1. Inspect the sample files:
   - `sample.fits` — example FITS file (must include headers: `DATE-OBS`, `EXPTIME`, `NAXIS1`, `NAXIS2`, and RA/DEC or Alt/Az information).
   - `tle.txt` — a simple TLE file with one or more satellite TLEs.

2. Run the CLI:

```bash
satmask predict sample.fits --tle tle.txt --out mask.png
```

3. Inspect the output `mask.png` locally (it is a binary raster mask of predicted satellite trails).

Notes:
- Skyfield may download ephemeris data on first run (internet required).
- This demo is intentionally minimal for clarity — extend it with additional filtering (e.g., horizon checks, magnitude/brightness filters, or overlay visualizations).

If you want a guided test run, install dependencies as documented in the project `README.md` and then run the above command from the `demo/` directory.
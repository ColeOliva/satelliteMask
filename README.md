# satmask ✅

**Predict satellite tracks and generate pixel-accurate masks from telescope FITS metadata and TLEs.**

## What it does 

- Read observation metadata from FITS headers (DATE-OBS, EXPTIME, RA/DEC or ALT/AZ, image size).
- Load and propagate TLEs across the exposure window using Skyfield.
- Filter satellites by visibility and camera field-of-view.
- Project celestial coordinates into image pixels (gnomonic projection).
- Rasterize satellite trails into binary masks using OpenCV.

## Project scope & goals 

**In-scope (MVP):**
- Accurate satellite trail prediction for single exposure FITS images.
- CLI for generating masks from local FITS files and TLE lists.
- Small, well-documented codebase and tests.

**Out-of-scope (non-goals):**
- Automated catalog downloads or web APIs for TLEs (users provide TLE files).
- Full astronomy pipeline (this is focused on mask generation only).
- Photometric brightness filtering and detailed observational quality metrics (may be added later).

## Installation 

Prerequisites:
- Python 3.9 or newer

**Recommended: create and activate a virtual environment**

Windows (cmd / Powershell):

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pip install -e .
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pip install -e .
```

**Troubleshooting:**
- If you see errors about failing to rename or write console scripts (for example: `Could not install packages due to an OSError: ... fits2bitmap.exe.deleteme`), prefer installing into a virtual environment to avoid system-level conflicts.
- As a last resort, locate and remove or temporarily create a placeholder for the offending script in your system `Scripts` folder (e.g., `C:\Python312\Scripts\fits2bitmap.exe`) and retry the install.

> Note: dependencies are declared in `pyproject.toml`. Using `pip install -e .` will also install them.

## Quickstart / Demo 

A minimal demo is provided in the `demo/` folder. Example:

```bash
cd demo
satmask predict sample.fits --tle tle.txt --out mask.png
```

This will produce `mask.png` showing predicted satellite trails for `sample.fits` using `tle.txt`.

## Usage

Basic CLI:

```bash
satmask predict <image.fits> --tle <tle.txt> --out <mask.png>
```

See `satmask --help` for full options and advanced flags.

## Notes & gotchas 

- Skyfield may download ephemeris data the first time it runs (internet access required).
- Make sure FITS headers contain required fields (`DATE-OBS`, `EXPTIME`, `NAXIS1`, `NAXIS2`, and at least RA/DEC or Alt/Az).

## Testing 

Run the test suite with:

```bash
pytest
```

## Contributing

Contributions are welcome. Please open issues or PRs for bugs and feature requests. Add tests for new behavior.

---

### Project layout

```
satmask/
├── ingest/        # FITS metadata
├── orbit/         # TLE & Skyfield propagation
├── geometry/      # projection math
├── raster/        # OpenCV mask generation
├── cli.py
├── demo/
└── tests/
```

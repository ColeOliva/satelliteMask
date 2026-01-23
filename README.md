# satmask ✅

Generate pixel-accurate satellite masks from telescope metadata + TLEs.

MVP workflow:
1. Read observation metadata from FITS headers.
2. Load TLEs and propagate satellites across exposure window using Skyfield.
3. Filter by visibility and camera FOV.
4. Project RA/Dec (or Alt/Az) into image pixels using gnomonic projection.
5. Rasterize trails with OpenCV into binary masks.

Quick start (after installing dependencies):

satmask predict image.fits --tle tle.txt --out mask.png

Project layout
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

Interview hook: “I extract observation metadata directly from FITS headers to ensure reproducibility.”

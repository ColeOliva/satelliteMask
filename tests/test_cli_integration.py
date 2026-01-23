
import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image

from satmask.cli import cli

# astropy is only required for this test; import inside the test to allow
# collection on systems without astropy installed.



def test_cli_predict_smoke(monkeypatch, tmp_path):
    runner = CliRunner()
    demo_dir = tmp_path
    # create a small sample fits

    pytest.importorskip("astropy")
    from astropy.io import fits

    hdr = fits.Header()
    hdr["DATE-OBS"] = "2026-01-01T00:00:00"
    hdr["EXPTIME"] = 10.0
    hdr["RA"] = 150.0
    hdr["DEC"] = 20.0
    hdr["LAT-OBS"] = 34.0
    hdr["LON-OBS"] = -118.0
    hdr["ELEVATION"] = 100.0
    p = demo_dir / "test.fits"
    # create a small data array so NAXIS keywords are consistent
    data = np.zeros((80, 100), dtype=np.uint8)
    hdu = fits.PrimaryHDU(data=data, header=hdr)
    hdu.writeto(p)

    # create a simple TLE file (won't be parsed because we monkeypatch load_tles)
    tle = demo_dir / "tle.txt"
    tle.write_text(
        "dummy\n"
        "1 00000U 00000A   00000.00000000  .00000000  00000-0  00000-0 0  0000\n"
        "2 00000  0.0000  0.0000 0000000  0.0000  0.0000  0.00000000    00\n"
    )

    # monkeypatch sample_satellite_radec to return a single short track that is inside the FOV
    def fake_sample(
        sat, t0, exptime_s, samples=30, lat=None, lon=None, elevation_m=None
    ):
        times = None
        ra = [150.0 - 0.01, 150.0 + 0.01]
        dec = [20.0, 20.0]
        alt = [30.0, 30.0]
        az = [0.0, 0.0]
        return times, ra, dec, alt, az

    # patch the function used by the CLI (it imports the function at module import time)
    monkeypatch.setattr("satmask.cli.sample_satellite_radec", fake_sample)

    # run CLI
    out_mask = demo_dir / "mask.png"
    overlay = demo_dir / "overlay.png"
    gt = demo_dir / "gt_mask.png"
    # create a small ground truth mask
    img = Image.new("L", (100, 80), 0)
    for y in range(30, 34):
        for x in range(48, 52):
            img.putpixel((x, y), 255)
    img.save(gt)

    result = runner.invoke(
        cli,
        [
            "predict",
            str(p),
            "--tle",
            str(tle),
            "--out",
            str(out_mask),
            "--overlay-out",
            str(overlay),
            "--gt-mask",
            str(gt),
        ],
    )
    assert result.exit_code == 0
    assert out_mask.exists()
    assert overlay.exists()
    # CLI should print validation metrics
    assert "Validation metrics:" in result.output

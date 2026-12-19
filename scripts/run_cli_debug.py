import traceback
from pathlib import Path

from astropy.io import fits
import numpy as np
from click.testing import CliRunner
from PIL import Image

from satmask import cli as satcli
from satmask.cli import cli

runner = CliRunner()
# setup files
p = Path("tests/tmp_test.fits")
# header
hdr = fits.Header()
hdr["DATE-OBS"] = "2026-01-01T00:00:00"
hdr["EXPTIME"] = 10.0
hdr["RA"] = 150.0
hdr["DEC"] = 20.0
hdr["LAT-OBS"] = 34.0
hdr["LON-OBS"] = -118.0
hdr["ELEVATION"] = 100.0

data = np.zeros((80, 100), dtype=np.uint8)
hdu = fits.PrimaryHDU(data=data, header=hdr)
hdu.writeto(p, overwrite=True)

tle = Path("tests/tmp_tle.txt")
text = (
    "dummy\n"
    "1 00000U 00000A   00000.00000000  .00000000  00000-0  00000-0 0  0000\n"
    "2 00000  0.0000  0.0000 0000000  0.0000  0.0000  0.00000000    00\n"
)
tle.write_text(text)

# monkeypatch: replace sample_satellite_radec in satmask.cli



def fake_sample(
    sat,
    t0,
    exptime_s,
    samples=30,
    lat=None,
    lon=None,
    elevation_m=None,
):
    times = None
    ra = [150.0 - 0.01, 150.0 + 0.01]
    dec = [20.0, 20.0]
    alt = [30.0, 30.0]
    az = [0.0, 0.0]
    return times, ra, dec, alt, az


# assign the fake sample function
satcli.sample_satellite_radec = fake_sample

out_mask = "tests/tmp_mask.png"
overlay = "tests/tmp_overlay.png"
gt = "tests/tmp_gt.png"
img = Image.new("L", (100, 80), 0)
for y in range(30, 34):
    for x in range(48, 52):
        img.putpixel((x, y), 255)
img.save(gt)

res = runner.invoke(
    cli,
    [
        "predict",
        str(p),
        "--tle",
        str(tle),
        "--out",
        out_mask,
        "--overlay-out",
        overlay,
        "--gt-mask",
        gt,
    ],
)
print("exit_code", res.exit_code)
print("exception", res.exception)
if res.exception:
    traceback.print_exception(
        type(res.exception), res.exception, res.exception.__traceback__
    )
print("output:\n", res.output)

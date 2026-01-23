
import numpy as np
import pytest

from satmask.raster.mask import overlay_mask_on_image

# Import PIL/astropy in tests that need them to avoid collection-time import errors.


def test_overlay_on_png(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image

    img_path = tmp_path / "img.png"
    out_path = tmp_path / "overlay.png"
    # create simple RGB image
    img = Image.new("RGB", (100, 80), color=(10, 20, 30))
    img.save(img_path)

    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[20:30, 40:60] = 255

    overlay_mask_on_image(str(img_path), mask, str(out_path))
    assert out_path.exists()


def test_overlay_on_fits(tmp_path):
    pytest.importorskip("astropy")
    from astropy.io import fits

    fits_path = tmp_path / "img.fits"
    out_path = tmp_path / "overlay_fits.png"
    data = np.zeros((50, 60), dtype=np.uint8)
    hdu = fits.PrimaryHDU(data)
    hdu.writeto(fits_path)

    mask = np.zeros((50, 60), dtype=np.uint8)
    overlay_mask_on_image(str(fits_path), mask, str(out_path))
    assert out_path.exists()

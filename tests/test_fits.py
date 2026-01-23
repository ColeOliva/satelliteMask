import numpy as np
import pytest
from astropy.time import Time

from satmask.ingest.fits import extract_fits_metadata

# astropy imports are done inside tests to allow collection without astropy installed.



def test_extract_fits_metadata(tmp_path):
    pytest.importorskip("astropy")
    from astropy.io import fits

    hdr = fits.Header()
    hdr["DATE-OBS"] = "2020-01-01T00:00:00"
    hdr["EXPTIME"] = 30.0
    hdr["RA"] = 180.0
    hdr["DEC"] = 45.0

    p = tmp_path / "test.fits"
    data = np.zeros((600, 800), dtype=np.uint8)
    hdu = fits.PrimaryHDU(data=data, header=hdr)
    hdu.writeto(p)

    meta = extract_fits_metadata(str(p))
    assert meta["exptime"] == 30.0
    assert meta["naxis1"] == 800
    assert meta["ra"] == 180.0
    assert isinstance(meta["date_obs"], Time)

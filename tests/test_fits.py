import pytest

pytest.importorskip("astropy")

import tempfile

from astropy.io import fits
from astropy.time import Time

from satmask.ingest.fits import extract_fits_metadata


def test_extract_fits_metadata(tmp_path):
    hdr = fits.Header()
    hdr['DATE-OBS'] = '2020-01-01T00:00:00'
    hdr['EXPTIME'] = 30.0
    hdr['NAXIS1'] = 800
    hdr['NAXIS2'] = 600
    hdr['RA'] = 180.0
    hdr['DEC'] = 45.0

    p = tmp_path / "test.fits"
    hdu = fits.PrimaryHDU(header=hdr)
    hdu.writeto(p)

    meta = extract_fits_metadata(str(p))
    assert meta['exptime'] == 30.0
    assert meta['naxis1'] == 800
    assert meta['ra'] == 180.0
    assert isinstance(meta['date_obs'], Time)

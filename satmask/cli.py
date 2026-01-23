import click

from satmask.geometry.projection import ra_dec_to_pixel
from satmask.ingest.fits import extract_fits_metadata
from satmask.orbit.tle import load_tles, sample_satellite_radec
from satmask.raster.mask import create_blank_mask, draw_trail, save_mask_png


@click.group()
def cli():
    pass


@cli.command()
@click.argument("image")
@click.option("--tle", "tle_file", required=True, help="TLE file path")
@click.option("--out", required=True, help="Output mask PNG")
@click.option("--fov", default=10.0, help="Field of view in degrees (width)")
@click.option("--samples", default=30, help="Samples per satellite across exposure")
@click.option("--trail-width", default=3, help="Width of trail in pixels")
def predict(image, tle_file, out, fov, samples, trail_width):
    """Predict satellite masks for a FITS image."""
    meta = extract_fits_metadata(image)
    if not all(k in meta for k in ("date_obs", "exptime", "naxis1", "naxis2")):
        raise RuntimeError("Missing required FITS metadata (DATE-OBS, EXPTIME, NAXIS1/NAXIS2)")

    print("Loaded FITS metadata")
    sats = load_tles(tle_file)
    print(f"Loaded {len(sats)} satellites from TLEs")

    width = meta["naxis1"]
    height = meta["naxis2"]

    # center pointing: prefer RA/DEC if present
    if "ra" in meta and "dec" in meta:
        center_ra = meta["ra"]
        center_dec = meta["dec"]
    else:
        raise RuntimeError("Pointing (RA/DEC) missing from FITS header for this MVP")

    mask = create_blank_mask(width, height)

    for sat in sats:
        times, ra_deg, dec_deg = sample_satellite_radec(sat, meta["date_obs"], meta["exptime"], samples=samples)
        # project consecutive pairs
        pts = []
        for ra, dec in zip(ra_deg, dec_deg):
            try:
                px, py = ra_dec_to_pixel(ra, dec, center_ra, center_dec, fov, width, height)
                pts.append((px, py))
            except Exception:
                pts.append(None)
        # draw visible segments
        last = None
        for p in pts:
            if p is not None and last is not None:
                draw_trail(mask, last, p, trail_width)
            last = p if p is not None else None

    save_mask_png(out, mask)
    print(f"Saved mask to {out}")


def main():
    cli()


if __name__ == "__main__":
    main()

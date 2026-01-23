import click

from satmask.geometry.projection import ra_dec_to_pixel
from satmask.ingest.fits import extract_fits_metadata
from satmask.orbit.tle import (filter_visible_positions, load_tles,
                               sample_satellite_radec)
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

    # observer info (optional)
    lat = meta.get("lat")
    lon = meta.get("lon")
    elevation = meta.get("elevation")

    mask = create_blank_mask(width, height)

    kept = 0
    for sat in sats:
        times, ra_deg, dec_deg, alt_deg, az_deg = sample_satellite_radec(
            sat, meta["date_obs"], meta["exptime"], samples=samples, lat=lat, lon=lon, elevation_m=elevation
        )

        vis_mask = filter_visible_positions(ra_deg, dec_deg, alt_deg, center_ra, center_dec, fov)
        if vis_mask.sum() < 2:
            continue
        kept += 1

        prev_pt = None
        for idx in range(len(vis_mask)):
            if not vis_mask[idx]:
                prev_pt = None
                continue
            ra = ra_deg[idx]
            dec = dec_deg[idx]
            try:
                px, py = ra_dec_to_pixel(ra, dec, center_ra, center_dec, fov, width, height)
            except Exception:
                prev_pt = None
                continue

            curr_pt = (px, py)
            if prev_pt is not None:
                draw_trail(mask, prev_pt, curr_pt, trail_width)
            prev_pt = curr_pt

    print(f"Kept {kept} satellites after horizon/FOV filtering")

    save_mask_png(out, mask)
    print(f"Saved mask to {out}")


def main():
    cli()


if __name__ == "__main__":
    main()

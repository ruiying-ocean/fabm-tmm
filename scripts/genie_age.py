"""Validate FABM-TMM ideal age against online cGENIE age1 on the same grid.

  genie_age.py init RUN OUT.nc                          cGENIE restart age as a FABM initial state
  genie_age.py compare RUN FABM_RESTART [--masks PREFIX] [--plot FIG]
                                                        volume-weighted bias and RMS by region
  genie_age.py drift RUN FABM_MEANS [--window 500]      global mean age drift of both runs

RUN is a cGENIE run directory (biogem/_restart.nc, biogem/fields_biogem_3d.nc and
biogem/biogem_series_misc_col_age.res). cGENIE age1 is in years, FABM age in days of 365.25,
cGENIE's year: prepare the circulation with --year-days 365.25. --plot needs matplotlib.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import xarray as xr

YEAR = 365.25


def cgenie(run):
    """Volume, coordinates and the restart age (years) of a cGENIE run."""
    with xr.open_dataset(run / "biogem/fields_biogem_3d.nc", decode_times=False) as ds:
        volume = ds.phys_ocn_V.isel(time=-1).values.astype(float)
        depth = ds.zt.values.copy()
    with xr.open_dataset(run / "biogem/_restart.nc", decode_times=False) as ds:
        return volume, depth, ds.lat.values.copy(), ds.lon.values.copy(), ds.ocn_colr.values.astype(float)


def metrics(fabm, ref, volume):
    w = volume / volume.sum()
    d = fabm - ref
    return {"cells": d.size, "fabm": np.sum(w * fabm), "cgenie": np.sum(w * ref), "bias": np.sum(w * d),
            "rms": np.sqrt(np.sum(w * d ** 2)), "max": np.max(abs(d))}


def compare(run, restart, masks=None):
    """Scores by region and the cGENIE/FABM age fields (years), matched cell by cell."""
    volume, depth, lat, lon, ref = cgenie(run)
    with xr.open_dataset(restart, decode_times=False) as ds:
        np.testing.assert_allclose(ds.lat, lat)
        np.testing.assert_allclose(ds.lon, lon)
        fabm = ds.age_age_of_water.values.astype(float) / YEAR
        years = ds.attrs.get("time_years")
    wet = np.isfinite(volume) & (volume > 0)
    assert (np.isfinite(fabm) == wet).all() and (np.isfinite(ref) == wet).all(), "wet cells differ"
    deep = np.broadcast_to(depth[:, None, None] > 2000, wet.shape)
    regions = {"whole ocean": wet, "surface": wet & (np.arange(len(depth)) == 0)[:, None, None],
               "below 2000 m": wet & deep}
    if masks:
        for basin in ["Atlantic", "Pacific", "Indian", "Southern"]:
            # Same orientation conversion as cgeniepy.GridOperation.GENIE_grid_mask.
            mask = np.flip(np.fliplr(np.loadtxt(f"{masks}{basin}.txt", dtype=int))) == 1
            regions[basin] = wet & mask
        regions["deep Pacific"] = regions["Pacific"] & deep
    scores = {name: metrics(fabm[m], ref[m], volume[m]) for name, m in regions.items()}
    return scores, fabm, ref, (depth, lat, lon), years


def show(scores, fabm, ref, coords, years):
    print(f"FABM restart after {years} years" if years is not None else "FABM restart")
    print(f"{'region':<14}{'cells':>7}{'FABM mean':>11}{'cGENIE mean':>13}{'bias':>9}{'bias %':>8}{'RMS':>9}{'max |d|':>9}")
    for name, s in scores.items():
        print(f"{name:<14}{s['cells']:>7}{s['fabm']:>11.3f}{s['cgenie']:>13.3f}{s['bias']:>9.3f}"
              f"{100 * s['bias'] / s['cgenie']:>8.2f}{s['rms']:>9.3f}{s['max']:>9.2f}")
    k, j, i = np.unravel_index(np.nanargmax(abs(fabm - ref)), fabm.shape)
    depth, lat, lon = coords
    print(f"largest difference at {lat[j]:.1f}N {lon[i] % 360:.1f}E {depth[k]:.0f} m: "
          f"FABM {fabm[k, j, i]:.2f}, cGENIE {ref[k, j, i]:.2f} years")


def plot(fabm, ref, coords, path):
    """1:1 scatter of every wet cell and the bottom-water difference map."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    _, lat, lon = coords
    wet = np.isfinite(ref)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    a.scatter(ref[wet], fabm[wet], s=2, alpha=.4)
    limits = [min(ref[wet].min(), fabm[wet].min()), max(ref[wet].max(), fabm[wet].max())]
    a.plot(limits, limits, "k--", lw=1)
    a.set(xlim=limits, ylim=limits, aspect="equal", xlabel="cGENIE age (years)", ylabel="FABM age (years)")
    bottom = wet.sum(axis=0) - 1
    j, i = np.indices(bottom.shape)
    field = (fabm - ref)[np.maximum(bottom, 0), j, i]
    field[bottom < 0] = np.nan
    order = np.argsort(lon % 360)  # Pacific in the middle
    limit = np.nanmax(abs(field))
    im = b.pcolormesh(lon[order] % 360, lat, field[:, order], cmap="RdBu_r", shading="nearest",
                      norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit))
    b.set(xlabel="Longitude (°E)", ylabel="Latitude (°N)", title="Bottom water", facecolor="#dddddd")  # grey land
    fig.colorbar(im, ax=b, label="FABM − cGENIE (years)")
    fig.savefig(path, dpi=180)


def drift(run, means, window):
    """Fitted global mean age drift (years per century) over each run's final window."""
    volume = cgenie(run)[0]
    with xr.open_dataset(means, decode_times=False) as ds:
        assert ds.time.attrs["units"].startswith("days since")
        age = ds.age_age_of_water.values.astype(float) / YEAR
        series = {"FABM": (ds.time.values / YEAR, np.nansum(age * volume, axis=(1, 2, 3)) / np.nansum(volume))}
    values = np.loadtxt(run / "biogem/biogem_series_misc_col_age.res", comments="%")
    series["cGENIE"] = values[:, 0], values[:, 1]
    result = {}
    for name, (time, mean) in series.items():
        last = time > time[-1] - window
        assert last.sum() >= 2, f"{name} has fewer than two outputs in the final {window} years"
        result[name] = (time[last][0], time[-1], mean[-1], 100 * np.polyfit(time[last], mean[last], 1)[0])
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description="Validate FABM-TMM ideal age against online cGENIE age1")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("init", help="write a cGENIE restart's age as a FABM initial state")
    s.add_argument("run", type=Path)
    s.add_argument("output", type=Path)
    s = sub.add_parser("compare", help="compare a FABM restart with the cGENIE restart after the same time")
    s.add_argument("run", type=Path)
    s.add_argument("restart", type=Path)
    s.add_argument("--masks", help="basin mask prefix, e.g. cgeniepy's data/mask_worjh2_")
    s.add_argument("--plot", type=Path, help="write a 1:1 scatter and bottom-water map here")
    s = sub.add_parser("drift", help="global mean age drift of FABM means and the cGENIE time series")
    s.add_argument("run", type=Path)
    s.add_argument("means", type=Path)
    s.add_argument("--window", type=float, default=500, help="final years to fit")
    a = p.parse_args(argv)
    if a.command == "init":
        _, _, lat, lon, age = cgenie(a.run)
        xr.Dataset({"age_age_of_water": (("z", "lat", "lon"), age * YEAR, {"units": "days"})},
                   coords={"lat": lat, "lon": lon},
                   attrs={"source": str(a.run / "biogem/_restart.nc"), "year_length_days": YEAR}).to_netcdf(a.output)
    elif a.command == "compare":
        scores, fabm, ref, coords, years = compare(a.run, a.restart, a.masks)
        show(scores, fabm, ref, coords, years)
        if a.plot:
            plot(fabm, ref, coords, a.plot)
    else:
        print(f"{'run':<8}{'window (years)':>18}{'final mean':>12}{'drift per century':>19}")
        for name, (start, end, final, slope) in drift(a.run, a.means, a.window).items():
            print(f"{name:<8}{start:>9.0f}-{end:<8.0f}{final:>12.3f}{slope:>19.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Monthly climatologies of CMIP6 ACCESS-ESM1-5 fields for OTMB (transport_MM.nc) and convert-access (forcing_clim.nc).

RAW holds the CMIP6 files (any layout below it), named <var>_<table>_<model>_<experiment>_<member>_<grid>_<dates>.nc.
"""

import argparse
import shutil
from pathlib import Path

import xarray as xr

from fabmtmm.forcing_ocim import monthly_climatology

TRANSPORT = {"umo": "Omon", "vmo": "Omon", "mlotst": "Omon"}
FORCING = {"thetao": "Omon", "so": "Omon", "siconc": "SImon", "sfcWind": "Amon", "rsds": "Amon", "rsus": "Amon"}
FIXED = {"volcello": "Ofx", "areacello": "Ofx"}


def files(raw, var, table):
    found = sorted(Path(raw).glob(f"**/{var}_{table}_*.nc"))
    if not found:
        raise FileNotFoundError(f"no {var}_{table}_*.nc under {raw}")
    return found


def climatology(raw, var, table, years):
    """(month, ...) mean over the years, one year in memory at a time (no dask): umo for 30 years is ~8 GB."""
    total, done, encoding = None, set(), {}
    for f in files(raw, var, table):
        with xr.open_dataset(f) as ds:
            da = ds[var]
            encoding = {k: da.encoding[k] for k in ("_FillValue", "dtype") if k in da.encoding}
            for y in sorted(set(da.time.dt.year.values.tolist()) & set(range(years[0], years[1] + 1))):
                if y in done:
                    raise ValueError(f"{var}: year {y} is in more than one file")
                clim = monthly_climatology(da, (y, y), f"{f.name} {y}").astype("f8")
                total = clim if total is None else total + clim
                done.add(y)
    missing = sorted(set(range(years[0], years[1] + 1)) - done)
    if missing:
        raise ValueError(f"{var}: no data for years {missing}")
    total = total / len(done)
    total.encoding = encoding
    return total


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("raw", type=Path, help="directory with the CMIP6 files")
    p.add_argument("out", type=Path, help="output directory")
    p.add_argument("--years", type=int, nargs=2, required=True, metavar=("Y0", "Y1"), help="first and last year")
    a = p.parse_args(argv)
    if a.years[0] > a.years[1]:
        p.error("--years: Y0 must not be after Y1")
    a.out.mkdir(parents=True, exist_ok=True)
    years = tuple(a.years)
    with xr.set_options(keep_attrs=True):
        transport = {v: climatology(a.raw, v, t, years) for v, t in TRANSPORT.items()}
        for m in range(1, 13):
            # only index coordinates: u- and v-point lat/lon differ and would not merge
            ds = xr.Dataset({v: da.sel(month=m, drop=True).reset_coords(drop=True) for v, da in transport.items()})
            ds.to_netcdf(a.out / f"transport_{m:02d}.nc", encoding={v: da.encoding for v, da in transport.items()})
        # only index coordinates: the ocean's 2-D lat/lon may share names with the atmosphere's 1-D axes
        forcing = xr.Dataset({v: climatology(a.raw, v, t, years).reset_coords(drop=True) for v, t in FORCING.items()})
    with xr.open_dataset(files(a.raw, "thetao", "Omon")[0]) as ds:
        forcing.attrs = dict(ds.attrs, climatology_years=f"{years[0]}-{years[1]}")
    forcing.to_netcdf(a.out / "forcing_clim.nc")
    for v, t in FIXED.items():
        shutil.copy(files(a.raw, v, t)[0], a.out / f"{v}.nc")


if __name__ == "__main__":
    main()

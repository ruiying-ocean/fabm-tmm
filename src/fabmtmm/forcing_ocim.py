"""Add forcing built from public data (ERA5, MERRA-2) to a prepared OCIM directory."""

from pathlib import Path

import numpy as np
import xarray as xr

from .prepared import read_prepared
from .regrid import conservative, edges_from_centres

YEARS = (1991, 2020)
ERA5 = "Copernicus Climate Change Service (C3S) ERA5, CC-BY 4.0"
MERRA2 = "NASA GMAO MERRA-2 M2TMNXADG, public (NASA data policy)"
DUST = [f"DUDP00{n}" for n in range(1, 6)] + [f"DUWT00{n}" for n in range(1, 6)]


def monthly_climatology(da, years=YEARS, source="data"):
    """(12, lat, lon) mean over the years for each calendar month; da has a time coordinate."""
    t = da[[d for d in da.dims if d not in ("latitude", "longitude", "lat", "lon")][0]]
    da = da.isel({t.name: ((t.dt.year >= years[0]) & (t.dt.year <= years[1])).values})
    t = da[t.name]
    n = years[1] - years[0] + 1
    count = np.bincount(t.dt.month.values, minlength=13)[1:]
    if (count != n).any():
        short = {int(m) + 1: int(c) for m, c in enumerate(count) if c != n}
        raise ValueError(f"{source}: need {n} records per calendar month for {years[0]}-{years[1]}; got {short}")
    return da.groupby(t.dt.month).mean()


def _regrid_months(clim, grid, lat="latitude", lon="longitude"):
    la, lo = clim[lat].values, clim[lon].values
    la_e, lo_e = edges_from_centres(la, -90, 90), edges_from_centres(lo)
    return conservative(clim.transpose(..., lat, lon).values, la_e, lo_e, grid)


def merra2_dust(merra2_dir, grid):
    """(12, lat, lon) MERRA-2 total (dry + wet, all bins) dust deposition, kg m-2 s-1, on the grid."""
    totals = []
    for f in sorted(Path(merra2_dir).glob("**/*.nc4")):
        with xr.open_dataset(f) as ds:
            totals.append(sum(ds[v] for v in DUST).isel(time=0, drop=True).expand_dims(time=ds.time.values[:1]).load())
    dust = xr.concat(totals, "time")
    return _regrid_months(monthly_climatology(dust, source="MERRA-2 M2TMNXADG"), grid, "lat", "lon")


def add_public_forcing(prepared_dir, era5_dir, merra2_dir):
    grid = read_prepared(prepared_dir).grid
    era5_dir, merra2_dir = Path(era5_dir), Path(merra2_dir)
    fields = {}  # name -> (values, units, source, long_name)

    def era5(name, var, scale=1.0):
        with xr.open_dataset(era5_dir / f"{name}.nc") as ds:
            da = ds[var].load()
        return _regrid_months(monthly_climatology(da, source=f"ERA5 {name}") * scale, grid)

    fields["wind_speed"] = (era5("10m_wind_speed", "si10"), "m s-1", ERA5)
    fields["ice_area_fraction"] = (np.clip(era5("sea_ice_cover", "siconc"), 0, 1), "1", ERA5)
    fields["shortwave"] = (era5("surface_net_solar_radiation", "ssr", scale=1 / 86400), "W m-2", ERA5)

    fields["dust_deposition_flux"] = (merra2_dust(merra2_dir, grid), "kg m-2 s-1", MERRA2)

    path = Path(prepared_dir) / "forcing.nc"
    with xr.open_dataset(path) as ds:
        forcing = ds.load()
    for name, (values, units, source) in fields.items():
        forcing[name] = (("time", "lat", "lon"), values, {
            "units": units, "source": source, "license": source.split(", ", 1)[1]})
    forcing = forcing.assign_coords(time=np.arange(1, 13))
    forcing.to_netcdf(path)

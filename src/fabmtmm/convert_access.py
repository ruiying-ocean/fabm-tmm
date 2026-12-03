"""Prepare an ACCESS-ESM1-5 circulation from OceanTransportMatrixBuilder (OTMB) matrices and CMIP6 climatologies."""

import logging
from pathlib import Path

import numpy as np
import scipy.sparse
import xarray as xr

from .convert_ocim import ocim_step_matrices, split_by_column
from .forcing_ocim import MERRA2, _regrid_months, merra2_dust
from .prepared import PreparedGrid, write_prepared

log = logging.getLogger(__name__)

SECONDS_PER_YEAR = 365.25 * 86400


def otmb_order(Lwet, nx, ny, nz):
    """Return (perm, nwet, k, j, i): perm maps OTMB order to prepared order (columns in (j, i) order,
    surface first); k, j, i are 0-based in prepared order. Lwet is 1-based, i fastest then j then k."""
    L = np.asarray(Lwet) - 1
    i, j, k = L % nx, (L // nx) % ny, L // (nx * ny)
    perm = np.lexsort((k, i, j))
    nwet = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(nwet, (j, i), 1)
    k, j, i = k[perm], j[perm], i[perm]
    n = nwet[nwet > 0]
    column = np.repeat(np.arange(len(n)), n)
    if (k != np.arange(len(perm)) - (np.cumsum(n) - n)[column]).any():
        raise ValueError("OTMB wet columns are not contiguous from the surface")
    return perm, nwet, k, j, i


def read_T(path):
    """Read one month's T (OTMB order, s^-1, dc/dt = -T c): returns (T, Lwet, (nx, ny, nz))."""
    with xr.open_dataset(path) as ds:
        i, j, v, Lwet = (ds[n].values for n in ("i", "j", "v", "Lwet"))
        dims = tuple(int(ds.attrs[a]) for a in ("nx", "ny", "nz"))
    N = len(Lwet)
    T = scipy.sparse.coo_array((v, (i - 1, j - 1)), shape=(N, N)).tocsr()  # duplicates are summed
    return T, Lwet, dims


def pick_dt(TRs, column, volume, candidates=(28800.0, 14400.0, 7200.0)):
    """Largest candidate dt (s) that keeps the explicit step stable for every TR (1/yr, prepared order)."""
    limit = max(np.abs(split_by_column(TR, column, volume)[1].diagonal()).max() for TR in TRs)
    for dt in sorted(candidates, reverse=True):
        if dt / SECONDS_PER_YEAR * limit < 1:
            log.info("dt %.0f s: stability margin dt*max|diag H| = %.3f (must stay below 1)", dt, dt / SECONDS_PER_YEAR * limit)
            return float(dt)
    raise ValueError(f"no candidate dt is stable; need dt < {SECONDS_PER_YEAR / limit:.3g} s")


def surface_row_error(Ae, is_surface):
    """(max, mean) of |row sum - 1| over surface points."""
    err = np.abs(np.asarray(Ae[is_surface].sum(axis=1)).ravel() - 1)
    return float(err.max()), float(err.mean())


def _latlon(ds):
    """The 2-D (lat, lon) of a CMIP6 ocean file, whichever name pair it uses."""
    names = ("latitude", "longitude") if "latitude" in ds.variables else ("lat", "lon")
    return tuple(ds[n].values for n in names)


def convert_access(otmb_dir, clim_dir, outdir, merra2_dir, dt=None, year_days=365.0):
    otmb_dir, clim_dir = Path(otmb_dir), Path(clim_dir)
    Ts = [read_T(otmb_dir / f"T_{m:02d}.nc") for m in range(1, 13)]
    Lwet, dims = Ts[0][1], Ts[0][2]
    if any(len(L) != len(Lwet) or (L != Lwet).any() or d != dims for _, L, d in Ts):
        raise ValueError("the 12 OTMB matrices do not share one grid")
    with xr.open_dataset(otmb_dir / "T_01.nc") as ds:
        otmb_version = ds.attrs["otmb_version"]
    perm, nwet, k, j, i = otmb_order(Lwet, *dims)

    with xr.open_dataset(clim_dir / "areacello.nc") as ds:
        geolat, geolon = _latlon(ds)
        area = ds.areacello.values.astype(np.float64)  # CMIP float32; the C++ repair takes float64 volumes
    with xr.open_dataset(clim_dir / "volcello.nc") as ds:
        volcello, lev_bnds = ds.volcello.values.astype(np.float64), ds.lev_bnds.values
    wet = np.isfinite(volcello) & (volcello > 0)
    if wet.shape != dims[::-1] or wet.sum() != len(Lwet) or not wet[k, j, i].all():
        raise ValueError("the OTMB wet points differ from the wet cells of volcello")

    j0 = np.flatnonzero(geolat.mean(axis=1) < 60)[-1]  # a regular row, south of the tripolar fold
    lon = np.rad2deg(np.unwrap(np.deg2rad(geolon[j0])))
    if (np.diff(lon) <= 0).any():
        raise ValueError(f"longitudes of row {j0} are not monotonic")
    ramp = 1e-3 * np.arange(nwet.shape[0])  # nominal axis: row means, nudged to strictly increasing
    lat = np.maximum.accumulate(geolat.mean(axis=1) - ramp) + ramp
    grid = PreparedGrid(lon, lat, np.append(lev_bnds[:, 0], lev_bnds[-1, 1]), nwet, area[nwet > 0],
                        volcello[k, j, i] / area[j, i], volcello[k, j, i], geolon, geolat)

    column = np.repeat(np.arange(grid.ncol), grid.column_length)
    TRs = [-T[perm][:, perm] * SECONDS_PER_YEAR for T, _, _ in Ts]
    del Ts  # the 12 monthly matrices are large on a 1-degree grid
    dt = float(dt) if dt else pick_dt(TRs, column, grid.volume)
    log.info("transport time step %g s", dt)
    Ae, Ai = zip(*(ocim_step_matrices(TR, column, grid.volume, dt) for TR in TRs))
    del TRs
    for m, A in enumerate(Ae, 1):
        log.info("month %02d: surface row sums of Ae differ from 1 by max %.3g, mean %.3g "
                 "(explicit part only: split plus freshwater)", m, *surface_row_error(A, grid.point_k == 0))

    with xr.open_dataset(clim_dir / "forcing_clim.nc") as ds:
        clim = ds.load()
    a = clim.attrs
    model = f"{a['source_id']} {a['experiment_id']} {a['variant_label']} {a['grid_label']} {a['climatology_years']}"
    attrs = {"source": f"CMIP6 {model}", "license": a["license"]}
    ice = np.clip(clim.siconc.values / 100, 0, 1)
    missing = wet[0] & np.isnan(ice)
    if missing.any():
        log.warning("siconc: %d of %d month-columns missing at wet columns, set to 0 (open ocean)",
                    int(missing.sum()), missing.size)
    ice = np.where(missing, 0.0, ice)
    atm = lambda da: _regrid_months(da, grid, *da.dims[-2:])
    fields = {
        "ice_area_fraction": (ice, "1"),
        "wind_speed": (atm(clim.sfcWind), "m s-1"),
        "shortwave": (atm(clim.rsds - clim.rsus), "W m-2"),  # net, as ERA5 ssr for OCIM
    }
    forcing = xr.Dataset(
        {name: (("time", "lat", "lon"), np.where(wet[0], v, np.nan), {"units": u, **attrs})
         for name, (v, u) in fields.items()}, coords={"time": np.arange(1, 13)})
    for name, var, units in (("temperature", "thetao", "degC"), ("salinity", "so", "0.001")):
        values = np.where(wet, clim[var].values, np.nan)  # CMIP fill values on land must not leak
        if np.isnan(values[:, wet]).any():
            raise ValueError(f"{var} is missing at wet points")
        forcing[name] = (("time", "z", "lat", "lon"), values, {"units": units, **attrs})
    forcing["dust_deposition_flux"] = (("time", "lat", "lon"), merra2_dust(merra2_dir, grid), {
        "units": "kg m-2 s-1", "source": MERRA2, "license": MERRA2.split(", ", 1)[1]})
    write_prepared(outdir, grid, list(Ae), list(Ai), dt, f"{model}, OceanTransportMatrixBuilder {otmb_version}",
                   forcing, year_days)

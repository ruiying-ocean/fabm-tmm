"""The prepared circulation: grid, transport matrices and optional forcing in one directory."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse
import xarray as xr

from .petscio import read_mat, write_int_list, write_mat, write_raw_doubles

# CF calendar of each supported model-year length (days): julian is the CF calendar whose years average 365.25 days
YEAR_CALENDARS = {360.0: "360_day", 365.0: "365_day", 365.25: "julian"}


@dataclass
class PreparedGrid:
    lon: np.ndarray
    lat: np.ndarray
    z_interface: np.ndarray  # m, positive down
    nwet: np.ndarray  # (ny, nx)
    area: np.ndarray  # (ncol,) m2
    dz: np.ndarray  # (npoint,) m
    volume: np.ndarray  # (npoint,) m3
    geolon: np.ndarray | None = None  # (ny, nx) degrees, true cell positions (tripolar grids)
    geolat: np.ndarray | None = None

    @property
    def nz(self):
        return self.z_interface.size - 1

    @property
    def ncol(self):
        return self.area.size

    @property
    def npoint(self):
        return self.dz.size

    @property
    def column_lon(self):
        if self.geolon is None:
            return self.lon[np.nonzero(self.nwet > 0)[1]]
        return self.geolon[self.nwet > 0]

    @property
    def column_lat(self):
        if self.geolat is None:
            return self.lat[np.nonzero(self.nwet > 0)[0]]
        return self.geolat[self.nwet > 0]

    @property
    def column_j(self):  # per point
        return np.repeat(np.nonzero(self.nwet > 0)[0], self.column_length)

    @property
    def column_i(self):
        return np.repeat(np.nonzero(self.nwet > 0)[1], self.column_length)

    @property
    def column_length(self):
        return self.nwet[self.nwet > 0].astype(int)

    @property
    def column_start(self):
        return np.cumsum(self.column_length) - self.column_length

    @property
    def point_k(self):
        return np.arange(self.npoint) - np.repeat(self.column_start, self.column_length)

    @property
    def depth(self):
        top = np.cumsum(self.dz) - self.dz
        top = top - np.repeat(top[self.column_start], self.column_length)
        return top + self.dz / 2

    @property
    def bottom_depth(self):
        return np.add.reduceat(self.dz, self.column_start)

    def to_points(self, field):
        return np.asarray(field)[self.point_k, self.column_j, self.column_i]

    def to_columns(self, field):
        return np.asarray(field)[self.nwet > 0]

    def from_points(self, values):
        out = np.full((self.nz,) + self.nwet.shape, np.nan)
        out[self.point_k, self.column_j, self.column_i] = values
        return out

    def from_columns(self, values):
        out = np.full(self.nwet.shape, np.nan)
        out[self.nwet > 0] = values
        return out


@dataclass
class PreparedCirculation:
    path: Path
    grid: PreparedGrid
    dt: float
    n_matrices: int
    source: str
    year_days: float = 360.0  # the model year; grid.nc files without year_length_days are 360-day


def _names(base, n):
    return [base] if n == 1 else [f"{base}_{m:02d}" for m in range(n)]


def write_prepared(directory, grid, Ae, Ai, dt, source, forcing, year_days=360.0):
    if len(Ae) != len(Ai) or len(Ae) not in (1, 12):
        raise ValueError("need 1 (steady) or 12 (monthly) matrices each for Ae and Ai")
    if year_days not in YEAR_CALENDARS:
        raise ValueError(f"year length {year_days} days is not one of {sorted(YEAR_CALENDARS)}")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    n = len(Ae)
    variables = {
        "nwet": (("lat", "lon"), grid.nwet.astype(np.int32)),
        "area": (("column",), grid.area.astype(np.float64)),
        "dz": (("point",), grid.dz.astype(np.float64)),
        "volume": (("point",), grid.volume.astype(np.float64)),
    }
    for name in ("geolon", "geolat"):  # float64 everywhere: the C++ repair requires it
        if getattr(grid, name) is not None:
            variables[name] = (("lat", "lon"), getattr(grid, name).astype(np.float64))
    xr.Dataset(
        variables,
        coords={"lon": grid.lon, "lat": grid.lat, "z_interface": grid.z_interface},
        attrs={"transport_timestep": float(dt), "source": source, "n_matrices": n,
               "year_length_days": float(year_days), "calendar": YEAR_CALENDARS[year_days]},
    ).to_netcdf(directory / "grid.nc")
    for base, mats in (("Ae", Ae), ("Ai", Ai)):
        for name, A in zip(_names(base, n), mats):
            write_mat(directory / name, A)
    if n == 12:
        write_raw_doubles(directory / "periodic_times.bin", (30 * np.arange(12) + 15) / 360)
    start = grid.column_start
    write_int_list(directory / "gStartIndices.bin", start + 1)
    write_int_list(directory / "gEndIndices.bin", start + grid.column_length)
    if forcing is not None:
        forcing.to_netcdf(directory / "forcing.nc")


def read_prepared(directory):
    directory = Path(directory)
    with xr.open_dataset(directory / "grid.nc") as ds:
        grid = PreparedGrid(
            ds.lon.values, ds.lat.values, ds.z_interface.values, ds.nwet.values.astype(int),
            ds.area.values, ds.dz.values, ds.volume.values,
            *(ds[n].values if n in ds else None for n in ("geolon", "geolat")),
        )
        return PreparedCirculation(
            directory, grid, float(ds.attrs["transport_timestep"]), int(ds.attrs["n_matrices"]), str(ds.attrs["source"]),
            float(ds.attrs.get("year_length_days", 360.0)),
        )


def check_prepared(directory):
    circ = read_prepared(directory)
    v = circ.grid.volume
    out = {}
    for base in ("Ae", "Ai"):
        worst = 0.0
        for name in _names(base, circ.n_matrices):
            A = read_mat(circ.path / name)
            worst = max(worst, float(np.max(np.abs(A.T @ v - v)) / v.max()))
        out[f"{base}_mass"] = worst
    s = np.fromfile(circ.path / "gStartIndices.bin", ">i4")[1:]
    e = np.fromfile(circ.path / "gEndIndices.bin", ">i4")[1:]
    n = circ.grid.npoint
    out["profiles_ok"] = float(
        s.size == e.size == circ.grid.ncol and s[0] == 1 and e[-1] == n and np.all(s[1:] == e[:-1] + 1) and np.all(e >= s)
    )
    return out

"""FABM input fields on the prepared grid, read from NetCDF, local rank only, monthly climatologies."""
from pathlib import Path

import numpy as np
import xarray as xr

NMONTH = 12


def monthly_weights(t_years):
    """(i0, i1, w1) for records at t_m = (30 m + 15)/360 years, periodic: value = (1-w1) rec[i0] + w1 rec[i1]."""
    x = (t_years % 1.0) * NMONTH - 0.5  # in record units; record m sits at x = m
    x = round(x) if abs(x - round(x)) < 1e-9 else x  # snap rounding noise at record times
    i0 = int(np.floor(x))
    w1 = float(x - i0)
    return i0 % NMONTH, (i0 + 1) % NMONTH, w1


def parse_input_spec(spec, base):
    """A number gives a float; "path:variable" gives (Path, variable), relative paths taken against base."""
    if not isinstance(spec, str):
        return float(spec)
    path, variable = spec.rsplit(":", 1)
    return Path(base) / path, variable


class InputField:
    """Values at the rank's points (interior) or columns (horizontal). at() may return a cached array: do not modify it."""

    def __init__(self, values):
        self.values = values  # (npoint|ncol,) or (12, npoint|ncol)

    @classmethod
    def load(cls, path, variable, grid, columns, kind):
        spatial = {"interior": ("z", "lat", "lon"), "horizontal": ("lat", "lon")}[kind]
        sizes = {"z": grid.nz, "lat": len(grid.lat), "lon": len(grid.lon), "time": NMONTH}
        with xr.open_dataset(path, decode_times=False) as ds:
            if variable not in ds.variables:
                raise KeyError(f"{path}: variable {variable!r} not found (has {sorted(ds.variables)})")
            var = ds[variable]
            data = var.values
            dims = var.dims
        has_time = dims[:1] == ("time",)
        want = (("time",) if has_time else ()) + spatial
        if dims != want or data.shape != tuple(sizes[d] for d in want):
            raise ValueError(f"{path}, variable {variable!r}: dims {dims} shape {data.shape}, "
                             f"expected dims {want} shape {tuple(sizes[d] for d in want)} (time must be 12)")
        data = np.asarray(data, dtype=np.float64).reshape((-1,) + data.shape[-len(spatial):])
        if kind == "interior":
            p0 = grid.column_start[columns.first_column]
            sel = lambda f: grid.to_points(f)[p0:p0 + columns.npoint]
            wet = lambda f: grid.to_points(f)
        else:
            sel = lambda f: grid.to_columns(f)[columns.first_column:columns.first_column + columns.ncol]
            wet = lambda f: grid.to_columns(f)
        nbad = sum(int(np.isnan(wet(f)).sum()) for f in data)
        if nbad:
            raise ValueError(f"{path}, variable {variable!r}: {nbad} NaN values at wet {kind} points/columns")
        values = np.stack([sel(f) for f in data])
        return cls(values[0] if not has_time else values)

    def at(self, t_years):
        if self.values.ndim == 1:
            return self.values
        i0, i1, w1 = monthly_weights(t_years)
        return (1 - w1) * self.values[i0] + w1 * self.values[i1]

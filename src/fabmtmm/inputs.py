"""FABM input fields on the prepared grid, read from NetCDF, local rank only, monthly climatologies."""
from pathlib import Path

import numpy as np
import xarray as xr

NMONTH = 12


def monthly_weights(t_years):
    """(i0, i1, w1) for records at t_m = (m + 1/2)/12 years (mid-month of 12 equal months), periodic: value = (1-w1) rec[i0] + w1 rec[i1]."""
    x = (t_years % 1.0) * NMONTH - 0.5  # in record units; record m sits at x = m
    x = round(x) if abs(x - round(x)) < 1e-9 else x  # snap rounding noise at record times
    i0 = int(np.floor(x))
    w1 = float(x - i0)
    return i0 % NMONTH, (i0 + 1) % NMONTH, w1


def parse_input_spec(spec, base):
    """A number gives a float; "path:variable" gives (Path, variable), relative paths taken against base."""
    if not isinstance(spec, str):
        return float(spec)
    if ":" not in spec:
        raise ValueError(f"input spec {spec!r} must be a number or 'path:variable'")
    path, variable = spec.rsplit(":", 1)
    return Path(base) / path, variable


class InputField:
    """Values at the rank's points (interior) or columns (horizontal). at() may return a cached array: do not modify it."""

    def __init__(self, values):
        self.values = values  # (npoint|ncol,) or (12, npoint|ncol)

    @classmethod
    def load(cls, path, variable, grid, columns, kind):
        spatial = {"interior": (grid.nz, len(grid.lat), len(grid.lon)), "horizontal": (len(grid.lat), len(grid.lon))}[kind]
        with xr.open_dataset(path, decode_times=False) as ds:
            if variable not in ds.variables:
                raise KeyError(f"{path}: variable {variable!r} not found (has {sorted(ds.variables)})")
            data = ds[variable].values
        # dims are matched by position and size, not name (files use z/lat/lon or z/y/x)
        has_time = data.ndim == len(spatial) + 1 and data.shape[0] == NMONTH
        if data.shape != ((NMONTH,) if has_time else ()) + spatial:
            raise ValueError(f"{path}, variable {variable!r}: shape {data.shape}, expected {spatial} "
                             f"or ({NMONTH},) + {spatial} (monthly)")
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
        values = values if has_time else values[0]
        if values.ndim == 1:
            values.flags.writeable = False
        return cls(values)

    def at(self, t_years):
        if self.values.ndim == 1:
            return self.values
        i0, i1, w1 = monthly_weights(t_years)
        return (1 - w1) * self.values[i0] + w1 * self.values[i1]

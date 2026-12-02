"""NetCDF mean output, restarts and the log of global totals. Files are written by rank 0 after a gather."""
import logging
from pathlib import Path

import netCDF4
import numpy as np

from .prepared import YEAR_CALENDARS

TIME_UNITS = "days since 0001-01-01 00:00:00"


def _gather(columns, local):
    """Concatenate per-rank arrays (last axis = points or columns) in global order on rank 0; None elsewhere."""
    parts = columns.comm.gather(local, root=0)
    if parts is None:
        return None
    return {k: np.concatenate([p[k] for p in parts], axis=-1) for k in local}


def _bottom_surface(biology):
    """(name, variable, local (ncol,) values) for every bottom, then every surface state variable."""
    m = biology.model
    return ([(v.output_name, v, m.bottom_state[i]) for i, v in enumerate(m.bottom_state_variables)]
            + [(v.output_name, v, m.surface_state[i]) for i, v in enumerate(m.surface_state_variables)])


def _create_coords(ds, grid):
    ds.createDimension("z", grid.nz); ds.createDimension("lat", grid.lat.size); ds.createDimension("lon", grid.lon.size)
    for name, dims, vals, units in (("z", ("z",), (grid.z_interface[:-1] + grid.z_interface[1:]) / 2, "m"),
                                    ("lat", ("lat",), grid.lat, "degrees_north"), ("lon", ("lon",), grid.lon, "degrees_east")):
        v = ds.createVariable(name, "f8", dims); v[:] = vals; v.units = units
    if grid.geolat is not None:  # true cell positions; lat/lon stay the nominal axes
        for name, vals, units in (("geolat", grid.geolat, "degrees_north"), ("geolon", grid.geolon, "degrees_east")):
            v = ds.createVariable(name, "f8", ("lat", "lon")); v[:] = vals; v.units = units


class MeanWriter:
    """Time-weighted means of every interior tracer, bottom and surface state and the named diagnostics.

    Means are stored as float32 (files stay small); restarts are float64.
    A new instance overwrites `path` at its first write and appends afterwards. An interval that is not a whole number
    of steps ends at the next step boundary (time_bnds hold the real span). The run calls `add` from inside each biology
    step, after FABM's sources: tracers, bottom/surface state and diagnostics are those of the state the step starts
    from, as in pygetm's time averages (fabmos), so an interval's mean includes its first state but not its last.
    With biology substeps, pygetm takes the transported tracers at transport-step starts only and the rest at every
    substep: the run passes the tracers in the first substep only, weighted by the transport step.
    """

    def __init__(self, path, grid, columns, biology, interval_days, diagnostics, year_days=360.0):
        m = biology.model
        # a diagnostic without a value is not saved by FABM (disabled), so it is not available
        diags = {v.output_name: v for v in list(m.interior_diagnostic_variables) + list(m.horizontal_diagnostic_variables)
                 if v.value is not None}
        unknown = [d for d in diagnostics if d not in diags]
        if unknown:
            raise ValueError(f"unknown diagnostics {unknown}; available: {sorted(diags)}")
        self.path, self.grid, self.columns, self.biology = Path(path), grid, columns, biology
        self.interval = interval_days * 86400.0
        self.year_days = year_days
        self._diags = [diags[d] for d in diagnostics]
        self._interior = set(biology.interior_names) | {v.output_name for v in self._diags if np.ndim(v.value) == 2}
        self._started = False  # the first write of an instance truncates: a resubmitted segment must not append to a partial file
        self._sums = None
        self._weight = 0.0

    def _sample(self, c):
        cols = self.columns
        out = {n: np.asarray(v, dtype=float) for n, v in zip(self.biology.interior_names, c or [])}
        for name, _, values in _bottom_surface(self.biology):
            out[name] = np.array(values, dtype=float)
        for v in self._diags:
            val = np.asarray(v.value, dtype=float)
            out[v.output_name] = cols.from_fabm(val) if val.ndim == 2 else val.copy()
        return out

    def add(self, c, dt, c_dt=None):
        """Accumulate `dt` seconds of the bottom/surface states and diagnostics in FABM, and `c_dt` (default `dt`) seconds
        of the tracers in `c` (none if `c` is None). Over an interval, the tracer weights must add up to the others."""
        if self._sums is None:
            self._sums = {}
        for k, v in self._sample(c).items():
            w = c_dt if c_dt is not None and k in self.biology.interior_names else dt
            self._sums[k] = self._sums.get(k, 0.0) + v * w
        self._weight += dt

    def flush_if_due(self, t_years):
        """Write the mean if an interval is complete; returns True when it did (on every rank)."""
        if self._sums is None or self._weight < self.interval * (1 - 1e-9):
            return False
        means = _gather(self.columns, {k: v / self._weight for k, v in self._sums.items()})
        end = t_years * self.year_days
        if means is not None:
            self._write(means, end - self._weight / 86400.0, end)
        self._sums, self._weight = None, 0.0
        return True

    def _meta(self):
        m = self.biology.model
        meta = {n: (v.units, v.long_name) for n, v in zip(self.biology.interior_names, m.interior_state_variables)}
        meta.update({n: (v.units, v.long_name) for n, v, _ in _bottom_surface(self.biology)})
        meta.update({v.output_name: (v.units, v.long_name) for v in self._diags})
        return meta

    def _write(self, means, start, end):
        grid = self.grid
        meta = self._meta()
        with netCDF4.Dataset(self.path, "a" if self._started else "w") as ds:
            if "time" not in ds.dimensions:
                ds.createDimension("time", None); ds.createDimension("bnds", 2)
                _create_coords(ds, grid)
                t = ds.createVariable("time", "f8", ("time",))
                t.units, t.calendar, t.bounds = TIME_UNITS, YEAR_CALENDARS[self.year_days], "time_bnds"
                ds.createVariable("time_bnds", "f8", ("time", "bnds"))
            self._started = True
            n = len(ds["time"])
            ds["time"][n] = (start + end) / 2
            ds["time_bnds"][n, :] = [start, end]
            for name, vals in means.items():
                interior = name in self._interior
                if name not in ds.variables:
                    v = ds.createVariable(name, "f4", ("time", "z", "lat", "lon") if interior else ("time", "lat", "lon"),
                                          fill_value=np.float32(np.nan))
                    v.units, v.long_name = meta[name]
                ds[name][n] = grid.from_points(vals) if interior else grid.from_columns(vals)


def write_restart(path, t_years, c, biology, prepared):
    """float64 restart: every interior tracer on (z, lat, lon), every bottom/surface variable on (lat, lon), NaN on dry.

    shortcut: diagnostics FABM carries between evaluations (MOPS carbon/surf_ph, the first guess of its one-iteration pH
    solve) are not saved, so a restart starts them over (MOPS: 1e-6 relative in DIC a year later); save part_of_state
    diagnostics, as pygetm does, if a model's memory matters more."""
    cols, grid = biology.columns, prepared.grid
    local = {n: np.asarray(v, dtype=float) for n, v in zip(biology.interior_names, c)}
    hmeta = {n: (v.units, v.long_name) for n, v, _ in _bottom_surface(biology)}
    flat = {n: np.array(v, dtype=float) for n, _, v in _bottom_surface(biology)}
    for n, (v, units, long_name) in biology.redistribution_state().items():
        flat[n], hmeta[n] = np.array(v, dtype=float), (units, long_name)
    interior = _gather(cols, local)
    horizontal = _gather(cols, flat)
    if interior is None:
        return
    with netCDF4.Dataset(path, "w") as ds:
        _create_coords(ds, grid)
        ds.time_years, ds.prepared_source, ds.transport_timestep = float(t_years), prepared.source, float(prepared.dt)
        meta = {n: v for n, v in zip(biology.interior_names, biology.model.interior_state_variables)}
        for name, vals in interior.items():
            v = ds.createVariable(name, "f8", ("z", "lat", "lon"), fill_value=np.nan)
            v[:] = grid.from_points(vals); v.units, v.long_name = meta[name].units, meta[name].long_name
        for name, vals in horizontal.items():
            v = ds.createVariable(name, "f8", ("lat", "lon"), fill_value=np.nan)
            v[:] = grid.from_columns(vals); v.units, v.long_name = hmeta[name]


def read_restart(path, prepared):
    """-> (t_years, interior, bottom): dicts name -> global (npoint,) / (ncol,) arrays. Surface variables are in `bottom`.
    Raises ValueError if the restart was made for another circulation or transport time step."""
    grid = prepared.grid
    with netCDF4.Dataset(path) as ds:
        if getattr(ds, "prepared_source", None) != prepared.source:
            raise ValueError(f"restart {path} has prepared_source {getattr(ds, 'prepared_source', None)!r}, not {prepared.source!r}")
        if getattr(ds, "transport_timestep", None) != prepared.dt:
            raise ValueError(f"restart {path} has transport_timestep {getattr(ds, 'transport_timestep', None)}, not {prepared.dt}")
        interior, bottom = {}, {}
        for name, v in ds.variables.items():
            if v.dimensions == ("z", "lat", "lon"):
                interior[name] = grid.to_points(np.ma.filled(v[:], np.nan))
            elif v.dimensions == ("lat", "lon") and name not in ("lat", "lon"):
                bottom[name] = grid.to_columns(np.ma.filled(v[:], np.nan))
        return float(ds.time_years), interior, bottom


def log_totals(biology):
    totals = biology.conserved_totals()  # collective: every rank must call it
    if biology.columns.comm.rank != 0:
        return
    for long_name, units, total, mean in totals:
        # pygetm's format (fabmos), which the user's log parsers read; FABM's long_name already starts with "total"
        logging.getLogger().info(f"  {long_name}: {total:.15e} {units} m3 (mean {long_name}: {mean} {units})")

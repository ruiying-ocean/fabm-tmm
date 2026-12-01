"""One run segment: C++ transport of the transport matrices, FABM biology, conservative repair, output."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from .biology import Biology
from .columns import LocalColumns
from .conservation import VirtualFlux
from .cpp_transport import CppTransport, profile_config
from .inputs import InputField, parse_input_spec
from .output import MeanWriter, log_totals, read_restart, write_restart
from .prepared import read_prepared

log = logging.getLogger()


@dataclass
class RunConfig:
    circulation: Path
    fabm_yaml: Path
    biology_substeps: int = 1
    inputs: dict = field(default_factory=dict)  # FABM dependency -> number or "path:variable" (path from circulation)
    virtual_flux: str | None = None  # "path:variable" of precipitation minus evaporation (m s-1)
    initial_state: str | None = None  # NetCDF with <instance>_<var> on the grid; other tracers keep FABM's values
    output_diagnostics: list = field(default_factory=list)
    redistribute: dict = field(default_factory=dict)  # horizontal diagnostic -> horizontal dependency, yearly (fabmos)
    burial: dict = field(default_factory=dict)  # group -> inputs, pools, minus: bury what rivers and dust add (Biology._bury)
    transport: str = "cpp"  # the only transport; configs may name it (the tmm4py backend was removed after f8928c4)

    @classmethod
    def from_yaml(cls, path):
        path = Path(path)
        with open(path) as f:
            d = yaml.safe_load(f)
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"{path}: unknown settings {sorted(unknown)}")
        base = path.parent
        d["circulation"] = base / d["circulation"]
        d["fabm_yaml"] = base / d["fabm_yaml"]
        if d.get("initial_state"):
            d["initial_state"] = str(base / d["initial_state"])
        return cls(**d)


def _input(spec, base, grid, columns):
    spec = parse_input_spec(spec, base)
    if isinstance(spec, float):
        return spec
    path, variable = spec
    with xr.open_dataset(path, decode_times=False) as ds:
        shape = ds[variable].shape if variable in ds.variables else ()  # a missing variable is reported by InputField.load
    # shortcut: (12, lat, lon) is taken as monthly horizontal, so a static interior field on a 12-layer grid is refused;
    # decide by the FABM dependency if such a grid comes up
    kind = "interior" if len(shape) == 4 or (len(shape) == 3 and shape[0] != 12) else "horizontal"
    return InputField.load(path, variable, grid, columns, kind)


def run(config, output, years, days=0, restart=None, save_restart=None, interval_days=30):
    """Run `years` years (of the circulation's year length) plus `days` days from t = 0 or from `restart`; means of each
    interval go to `output`. One run per process."""
    from mpi4py import MPI

    if config.transport != "cpp":
        raise ValueError(f"transport {config.transport!r} is not available: only 'cpp' (tmm4py was removed after commit f8928c4)")
    comm = MPI.COMM_WORLD
    prepared = read_prepared(config.circulation)
    grid = prepared.grid
    ndays = prepared.year_days * years + days
    nsteps = ndays * 86400 / prepared.dt
    if nsteps < 1 or abs(nsteps - round(nsteps)) > 1e-9 * nsteps:
        raise ValueError(f"{years} years of {prepared.year_days} days and {days} days are not a positive whole number "
                         f"of {prepared.dt} s transport steps")
    nsteps = round(nsteps)
    if comm.rank == 0 and ndays % interval_days:
        log.warning(f"the run does not end on a {interval_days}-day output interval; its last partial interval is not written")
    t0 = 0.0
    if restart is not None:  # before any setup: a mismatched restart is refused at once on every rank
        t0, interior, horizontal = read_restart(restart, prepared)
    dt = prepared.dt / (prepared.year_days * 86400)

    columns = LocalColumns(grid, profile_config(grid, comm), comm)
    inputs = {name: _input(spec, config.circulation, grid, columns) for name, spec in config.inputs.items()}
    nsub = config.biology_substeps
    biology = Biology(config.fabm_yaml, columns, inputs, prepared.dt / nsub, diagnostics=config.output_diagnostics,
                      year_days=prepared.year_days, redistribute=config.redistribute, burial=config.burial)
    vflux = None
    if config.virtual_flux:
        path, variable = parse_input_spec(config.virtual_flux, config.circulation)
        vflux = VirtualFlux(InputField.load(path, variable, grid, columns, "horizontal"), biology, columns)

    state = CppTransport(prepared, columns, len(biology.interior_names))

    def sample(k, dt_bio):
        # as pygetm's time averages in fabmos: states the steps start from; transported tracers only at transport steps
        writer.add(biology.get_interior() if k == 0 else None, dt_bio, nsub * dt_bio)

    p0 = grid.column_start[columns.first_column]
    points = slice(p0, p0 + columns.npoint)
    cols = slice(columns.first_column, columns.first_column + columns.ncol)
    m = biology.model
    if restart is not None:
        hvars = list(m.bottom_state_variables) + list(m.surface_state_variables)
        redist = biology.redistribution_state()
        missing = ([n for n in biology.interior_names if n not in interior]
                   + [n for n in [v.output_name for v in hvars] + list(redist) if n not in horizontal])
        if missing:
            raise ValueError(f"restart {restart} lacks state variables {missing}")
        for name, (arr, _, _) in redist.items():
            arr[...] = horizontal[name][cols]
        c0 = [interior[n][points] for n in biology.interior_names]
        for arr, variables in ((m.bottom_state, m.bottom_state_variables), (m.surface_state, m.surface_state_variables)):
            for i, v in enumerate(variables):
                arr[i] = horizontal[v.output_name][cols]
    else:
        c0 = biology.get_interior()  # FABM's initial values
        if config.initial_state:
            with xr.open_dataset(config.initial_state) as ds:
                found = [n for n in biology.interior_names if n in ds.variables]
            if not found:
                raise ValueError(f"initial state {config.initial_state} has none of the tracers {biology.interior_names}")
            if comm.rank == 0:
                log.info(f"initial state from {config.initial_state}: {found}")
            for name in found:
                c0[biology.interior_names.index(name)] = InputField.load(config.initial_state, name, grid, columns,
                                                                         "interior").at(0.0)
    for x, v in zip(state.c, c0):
        x[:] = v

    writer = MeanWriter(output, grid, columns, biology, interval_days, config.output_diagnostics, prepared.year_days)
    biology.set_interior(state.c)
    log_totals(biology)
    start = time.time()
    for i in range(1, nsteps + 1):
        tc, tf = t0 + (i - 1) * dt, t0 + i * dt
        state.begin(m.interior_state)
        biology.advance(tc, nsub, vflux, sample)
        state.step(tc, m.interior_state)  # c = Ai (Ae c + c_bio - c)
        state.repair(biology)
        if writer.flush_if_due(tf):
            biology.set_interior(state.c)  # FABM holds repair's clipped, not yet rescaled values
            log_totals(biology)
    for name, (buried, lacking) in biology.burial_totals.items():
        if comm.rank == 0:
            log.info(f"burial {name}: {buried:.6e} buried, {lacking:.6e} lacking since the start of this run")
    log.info(f"Time spent in main loop: {time.time() - start:.1f} s")
    if save_restart is not None:
        write_restart(save_restart, t0 + nsteps * dt, state.c, biology, prepared)

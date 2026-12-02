import dataclasses
import logging
from pathlib import Path

import netCDF4
import numpy as np
import pytest
from helpers import serial_columns, toy_grid

from fabmtmm.biology import Biology
from fabmtmm.output import MeanWriter, log_totals, read_restart, write_restart
from fabmtmm.prepared import PreparedCirculation

DATA = Path(__file__).parent / "data"
INPUTS = {"downwelling_photosynthetic_radiative_flux": 50.0, "surface_downwelling_photosynthetic_radiative_flux": 200.0}
MPI_OUTPUT = Path(__file__).parent / "mpi_output.py"


def circ(source="a", dt=28800.0):
    return PreparedCirculation(Path("."), toy_grid(), dt, 1, source)


def test_log_line_matches_fabmos(caplog):
    class Stub:
        columns = type("C", (), {"comm": type("M", (), {"rank": 0})()})()

        def conserved_totals(self):
            return [("total silicate", "mmol m-3", 7.476138806374854e+18, 5.5065)]

    with caplog.at_level(logging.INFO):
        log_totals(Stub())
    # a line from a fabmos (pygetm) log, as logging.basicConfig formats it
    line = logging.Formatter(logging.BASIC_FORMAT).format(caplog.records[0])
    assert line == "INFO:root:  total silicate: 7.476138806374854e+18 mmol m-3 m3 (mean total silicate: 5.5065 mmol m-3)"


def test_restart_roundtrip(tmp_path):
    cols = serial_columns(toy_grid()); b = Biology(DATA / "npzd.yaml", cols, INPUTS, 3600.0)
    rng = np.random.default_rng(1)
    c = [rng.uniform(0, 1, cols.npoint) for _ in b.interior_names]
    b.model.bottom_state[:] = rng.uniform(0, 1, b.model.bottom_state.shape)
    write_restart(tmp_path / "r.nc", 12.5, c, b, circ())
    t, interior, bottom = read_restart(tmp_path / "r.nc", circ())
    assert t == 12.5 and list(interior) == b.interior_names
    assert all(np.array_equal(interior[n], v) for n, v in zip(b.interior_names, c))
    assert all(np.array_equal(bottom[n], b.model.bottom_state[i]) for i, n in enumerate(b.bottom_names))


def test_restart_from_other_circulation_refused(tmp_path):
    cols = serial_columns(toy_grid()); b = Biology(DATA / "npzd.yaml", cols, INPUTS, 3600.0)
    write_restart(tmp_path / "r.nc", 1.0, b.get_interior(), b, circ())
    with pytest.raises(ValueError, match="prepared_source"):
        read_restart(tmp_path / "r.nc", circ(source="b"))
    with pytest.raises(ValueError, match="transport_timestep"):
        read_restart(tmp_path / "r.nc", circ(dt=3600.0))


def test_mean_of_constant_is_constant(tmp_path):
    g = toy_grid(); cols = serial_columns(g); b = Biology(DATA / "npzd.yaml", cols, INPUTS, 3600.0)
    c = [np.full(cols.npoint, 2.5) for _ in b.interior_names]
    w = MeanWriter(tmp_path / "m.nc", g, cols, b, 30, [])
    flushed = []
    for k in range(30):
        w.add(c, 86400.0)
        flushed.append(w.flush_if_due((k + 1) / 360))
    assert flushed == [False] * 29 + [True]
    with netCDF4.Dataset(tmp_path / "m.nc") as ds:
        v = ds[b.interior_names[0]]
        assert v.dimensions == ("time", "z", "lat", "lon") and v.shape[0] == 1
        assert np.allclose(v[0][~np.isnan(v[0])], 2.5)
        assert ds["time"].calendar == "360_day" and ds["time"][0] == 15.0
        assert ds["time_bnds"][0].tolist() == [0.0, 30.0]
    with pytest.raises(ValueError, match="npzd_nope.*available"):
        MeanWriter(tmp_path / "x.nc", g, cols, b, 30, ["npzd_nope"])


def test_one_and_two_ranks_write_identical_files(mpiexec, tmp_path):
    for n in (1, 2):
        mpiexec(n, MPI_OUTPUT, tmp_path / str(n))
    for name in ("m.nc", "r.nc"):
        with netCDF4.Dataset(tmp_path / "1" / name) as a, netCDF4.Dataset(tmp_path / "2" / name) as b:
            assert a.variables.keys() == b.variables.keys()
            for k in a.variables:
                assert np.array_equal(a[k][:], b[k][:], equal_nan=True), k


def test_fresh_writer_overwrites_partial_file(tmp_path):
    g = toy_grid(); cols = serial_columns(g); b = Biology(DATA / "npzd.yaml", cols, INPUTS, 3600.0)
    c = [np.full(cols.npoint, 1.0) for _ in b.interior_names]
    for _ in range(2):  # a resubmitted segment writes the same file again
        w = MeanWriter(tmp_path / "m.nc", g, cols, b, 1, [])
        w.add(c, 86400.0); w.flush_if_due(1 / 360)
    with netCDF4.Dataset(tmp_path / "m.nc") as ds:
        assert ds["time"][:].tolist() == [0.5]


@pytest.mark.parametrize("curvilinear", [True, False])
def test_output_geolat_only_when_grid_has_it(tmp_path, curvilinear):
    g = toy_grid()
    if curvilinear:
        g = dataclasses.replace(g, geolon=g.lon[None, :] + g.lat[:, None], geolat=g.lat[:, None] + 0 * g.lon[None, :] + 0.5)
    cols = serial_columns(g); b = Biology(DATA / "npzd.yaml", cols, INPUTS, 3600.0)
    c = [np.full(cols.npoint, 2.5) for _ in b.interior_names]
    w = MeanWriter(tmp_path / "m.nc", g, cols, b, 1, [])
    w.add(c, 86400.0); w.flush_if_due(1 / 360)
    with netCDF4.Dataset(tmp_path / "m.nc") as ds:
        assert ("geolat" in ds.variables) == curvilinear and ("geolon" in ds.variables) == curvilinear
        if curvilinear:
            assert ds["geolat"].dimensions == ("lat", "lon") and ds["geolon"].units == "degrees_east"
            assert np.array_equal(ds["geolat"][:], g.geolat) and np.array_equal(ds["geolon"][:], g.geolon)

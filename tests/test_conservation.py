from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from helpers import serial_columns, toy_grid

from fabmtmm.biology import Biology
from fabmtmm.conservation import VirtualFlux, repair
from fabmtmm.inputs import InputField

DATA = Path(__file__).parent / "data"
MPI_CONSERVATION = Path(__file__).parent / "mpi_conservation.py"


def content(cols, c):
    return cols.global_column_sums(cols.column_sums(cols.volume * np.array(c)))


def test_repair_removes_negatives_and_keeps_content():
    g = toy_grid(); cols = serial_columns(g)
    b = Biology(DATA / "passive.yaml", cols, {}, 3600.0)
    c = [np.random.default_rng(0).uniform(-0.3, 1.0, g.npoint)]
    before = content(cols, c); arr = c[0]
    repair(c, b, cols)
    assert c[0] is arr and arr.min() >= 0
    assert abs(content(cols, c) - before)[0] < 1e-14 * before[0]


def test_repair_keeps_what_the_model_lowers():
    # iow/age zeroes the surface age in check_state: a sink, not a clip to compensate
    g = toy_grid(); cols = serial_columns(g)
    b = Biology(DATA / "age.yaml", cols, {}, 3600.0)
    old = np.random.default_rng(0).uniform(-0.3, 1.0, g.npoint)
    c = [old.copy()]
    repair(c, b, cols)
    surface = g.point_k == 0
    kept = content(cols, [np.minimum(old, np.where(surface, 0.0, np.maximum(old, 0.0)))])
    assert np.all(c[0][surface] == 0) and c[0].min() >= 0
    assert abs(content(cols, c) - kept)[0] < 1e-14 * kept[0]


@pytest.mark.parametrize("yaml", ["passive.yaml", "age.yaml"])
@pytest.mark.parametrize("transport", ["tmm", "cpp"])
def test_repair_same_on_1_and_3_ranks(mpiexec, tmp_path, transport, yaml):
    one = mpiexec(1, MPI_CONSERVATION, tmp_path / "a", transport, yaml).stdout
    three = mpiexec(3, MPI_CONSERVATION, tmp_path / "b", transport, yaml).stdout
    result = lambda out: [x for x in out.splitlines() if x.startswith("RESULT ")]
    assert len(result(one)) == 1 and result(one) == result(three)


def make_flux(tmp_path, mask=None):
    g = toy_grid(); cols = serial_columns(g)
    b = Biology(DATA / "passive.yaml", cols, {}, 3600.0)
    if mask is not None:  # no stock FABM model sets no_precipitation_dilution, so override the mask here
        b.virtual_flux_tracers = np.array(mask)
    pe = np.random.default_rng(2).uniform(-1, 1, (len(g.lat), len(g.lon))) * 1e-7
    xr.Dataset({"pe": (("lat", "lon"), pe)}).to_netcdf(tmp_path / "pe.nc")
    return g, cols, VirtualFlux(InputField.load(tmp_path / "pe.nc", "pe", g, cols, "horizontal"), b, cols), b


def surface_content(cols, state):
    return cols.global_column_sums((state[:, 0, :] * cols.h[0] * cols.area))


def test_virtual_flux_conserves_and_reshapes(tmp_path):
    g, cols, vf, b = make_flux(tmp_path)
    state = np.random.default_rng(3).uniform(0.5, 1.5, (1, g.nz, cols.ncol))
    state *= cols.mask
    old = state.copy()
    vf.apply(state, 0.0, 3600.0 * 24)
    assert abs(surface_content(cols, state) - surface_content(cols, old))[0] < 1e-14 * surface_content(cols, old)[0]
    assert not np.allclose(state[:, 0], old[:, 0]) and np.array_equal(state[:, 1:], old[:, 1:])


def test_virtual_flux_skips_no_dilution_tracers(tmp_path):
    g, cols, vf, b = make_flux(tmp_path, mask=[False])
    state = np.random.default_rng(3).uniform(0.5, 1.5, (1, g.nz, cols.ncol))
    old = state.copy()
    vf.apply(state, 0.0, 3600.0)
    assert np.array_equal(state, old)

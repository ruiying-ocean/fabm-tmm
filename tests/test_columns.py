from pathlib import Path

import numpy as np
from helpers import fake_profile_config, serial_columns, toy_grid
from mpi4py import MPI

from fabmtmm.columns import LocalColumns

MPI_COLUMNS = Path(__file__).parent / "mpi_columns.py"


def test_roundtrip_fabm_layout():
    g = toy_grid(); cols = LocalColumns(g, fake_profile_config(g), MPI.COMM_SELF)
    v = np.arange(g.npoint, dtype=float); a = np.zeros((g.nz, g.ncol))
    cols.to_fabm(v, a); assert np.array_equal(cols.from_fabm(a), v)
    assert cols.bottom_index.dtype == np.int32
    assert cols.bottom_index.tolist() == g.column_length.tolist()


def test_serial_columns_fields():
    g = toy_grid(); cols = serial_columns(g)
    assert cols.mask.sum() == g.npoint and cols.mask.dtype == np.int32
    assert np.allclose(cols.h.sum(axis=0), g.bottom_depth)
    assert np.allclose(cols.column_sums(g.volume[None, :])[0], np.add.reduceat(g.volume, g.column_start))


def test_global_sums_identical_for_1_and_3_ranks(mpiexec):
    # mpi_columns.py splits toy_grid's 7 columns as a run would and prints the sums' hex
    one = mpiexec(1, MPI_COLUMNS).stdout; three = mpiexec(3, MPI_COLUMNS).stdout
    assert one.splitlines()[-1] == three.splitlines()[-1]


def test_more_ranks_than_columns(mpiexec):
    r = mpiexec(8, MPI_COLUMNS, check=False)
    assert r.returncode != 0 and "more MPI ranks than water columns" in r.stderr


def test_latitude_uses_geolat():
    g = toy_grid()
    g.geolat = 10.0 * np.arange(12.0).reshape(3, 4)
    np.testing.assert_array_equal(serial_columns(g).latitude, g.column_lat)

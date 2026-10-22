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


def test_global_sums_identical_for_1_and_3_ranks(mpiexec, tmp_path):
    # mpi_columns.py splits toy_grid's 7 columns as tmm4py would and prints the sums' hex
    one = mpiexec(1, MPI_COLUMNS, tmp_path / "a").stdout; three = mpiexec(3, MPI_COLUMNS, tmp_path / "b").stdout
    assert one.splitlines()[-1] == three.splitlines()[-1]


def test_more_ranks_than_columns(mpiexec, tmp_path):
    r = mpiexec(8, MPI_COLUMNS, tmp_path, check=False)
    assert r.returncode != 0 and "more MPI ranks than water columns" in r.stderr

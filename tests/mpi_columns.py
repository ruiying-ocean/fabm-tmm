"""Global column sums on tmm4py's own decomposition of the toy grid.

Usage: mpiexec -n N python mpi_columns.py WORKDIR   (last stdout line: hex of the sums, from rank 0)
"""
import os
import sys

import numpy as np
import petsc4py

petsc4py.init([sys.argv[0]])
import scipy.sparse
from mpi4py import MPI
from petsc4py import PETSc

from fabmtmm.columns import LocalColumns
from fabmtmm.prepared import read_prepared, write_prepared
from helpers import toy_grid

comm = MPI.COMM_WORLD
workdir = sys.argv[1]
grid = toy_grid()
if comm.rank == 0:
    eye = scipy.sparse.identity(grid.npoint, format="csr")
    write_prepared(workdir, grid, [eye], [eye], 28800.0, "toy", None)
comm.Barrier()
circ = read_prepared(workdir)
os.chdir(workdir)  # -use_profiles reads the index files from the working directory
opts = PETSc.Options()
for k, v in {**circ.tmm_options(), "-deltat_clock": 0.1, "-t0": 0, "-iter0": 0, "-max_steps": 1}.items():
    opts.setValue(k[1:], v)
import tmm4py

tmm4py.initialize()
cols = LocalColumns(grid, tmm4py.getProfileConfig(), comm)

# column sums chosen so that summing the 7 columns as 3+1+3 rounds differently from summing them in order
field = np.zeros(grid.npoint)
field[grid.column_start] = [1e16, 1e16, 1e16, 1e16, 1e16, 3.0, 3.0]
p0 = grid.column_start[cols.first_column]
local = field[p0:p0 + cols.npoint]
total = cols.global_column_sums(cols.column_sums(local[None, :]))
# Reuse the column counts with multiple fields, a non-contiguous view, and no selected fields.
fields = np.vstack([field, -field, np.arange(grid.npoint, dtype=float)])
per_column = cols.column_sums(fields[:, p0:p0 + cols.npoint])[::-1]
expected = np.add.reduceat(fields, grid.column_start, axis=1)[::-1].sum(axis=1)
np.testing.assert_array_equal(cols.global_column_sums(per_column), expected)
assert cols.global_column_sums(np.empty((0, cols.ncol))).shape == (0,)
np.testing.assert_array_equal(cols.global_column_sums(cols.column_sums(local[None, :])), total)
if comm.size == 3:  # the split must be uneven, or the test proves nothing
    assert comm.allgather(cols.ncol) == [3, 1, 3]
if comm.rank == 0:
    print(float(total[0]).hex())

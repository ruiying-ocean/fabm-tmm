"""Global column sums on the toy grid, split over the ranks as a run splits it.

Usage: mpiexec -n N python mpi_columns.py   (last stdout line: hex of the sums, from rank 0)
"""
import numpy as np
from mpi4py import MPI

from fabmtmm.columns import LocalColumns
from fabmtmm.cpp_transport import profile_config
from helpers import toy_grid

comm = MPI.COMM_WORLD
grid = toy_grid()
cols = LocalColumns(grid, profile_config(grid, comm), comm)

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

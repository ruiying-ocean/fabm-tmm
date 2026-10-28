"""C++ repair against the NumPy reference on the toy grid, split over the ranks as a run splits it.

Usage: mpiexec -n N python mpi_conservation.py WORKDIR [FABM yaml in data/]   (last stdout line: hex of the repaired state, rank 0)
"""
import os
import sys

import numpy as np
import scipy.sparse
from mpi4py import MPI

from fabmtmm.biology import Biology
from fabmtmm.columns import LocalColumns
from fabmtmm.conservation import repair
from fabmtmm.cpp_transport import CppTransport, profile_config
from fabmtmm.prepared import read_prepared, write_prepared
from helpers import toy_grid

comm = MPI.COMM_WORLD
workdir = sys.argv[1]
yaml = sys.argv[2] if len(sys.argv) > 2 else "passive.yaml"
grid = toy_grid()
if comm.rank == 0:
    eye = scipy.sparse.identity(grid.npoint, format="csr")
    write_prepared(workdir, grid, [eye], [eye], 28800.0, "toy", None)
comm.Barrier()
circ = read_prepared(workdir)
cols = LocalColumns(grid, profile_config(grid, comm), comm)
state = CppTransport(circ, cols, 1)
if comm.size == 3:
    assert comm.allgather(cols.ncol) == [3, 1, 3]
bio = Biology(os.path.join(os.path.dirname(__file__), "data", yaml), cols, {}, 3600.0)

# huge positive values with a few negatives: the content of each column is large and rounding depends on grouping
rng = np.random.default_rng(1)
field = rng.uniform(-1, 1, grid.npoint) * 1e3
field[grid.column_start] = [1e16, 1e16, 1e16, 1e16, 1e16, 3.0, 3.0]
p0 = grid.column_start[cols.first_column]
reference = [field[p0:p0 + cols.npoint].copy()]
repair(reference, bio, cols)
c = state.c
c[0][:] = field[p0:p0 + cols.npoint]
state.repair(bio)
np.testing.assert_array_equal(c, reference)
parts = comm.gather(c[0], root=0)
if comm.rank == 0:
    out = np.concatenate(parts)
    assert out.min() >= 0
    print("RESULT", out.tobytes().hex(), flush=True)  # tag the line: MPI and FABM output can interleave

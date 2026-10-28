"""Repair on tmm4py's own decomposition of the toy grid.

Usage: mpiexec -n N python mpi_conservation.py WORKDIR [tmm|cpp] [FABM yaml in data/]   (last stdout line: hex of the repaired state, rank 0)
"""
import os
import sys

import numpy as np
import scipy.sparse
from mpi4py import MPI

from fabmtmm.biology import Biology
from fabmtmm.columns import LocalColumns
from fabmtmm.conservation import repair
from fabmtmm.prepared import read_prepared, write_prepared
from helpers import toy_grid

comm = MPI.COMM_WORLD
workdir = sys.argv[1]
transport = sys.argv[2] if len(sys.argv) > 2 else "tmm"
yaml = sys.argv[3] if len(sys.argv) > 3 else "passive.yaml"
grid = toy_grid()
if comm.rank == 0:
    eye = scipy.sparse.identity(grid.npoint, format="csr")
    write_prepared(workdir, grid, [eye], [eye], 28800.0, "toy", None)
comm.Barrier()
circ = read_prepared(workdir)
if transport == "cpp":
    from fabmtmm.cpp_transport import CppTransport, profile_config

    cols = LocalColumns(grid, profile_config(grid, comm), comm)
    state = CppTransport(circ, cols, 1)
else:
    import petsc4py

    petsc4py.init([sys.argv[0]])
    from petsc4py import PETSc

    os.chdir(workdir)
    opts = PETSc.Options()
    for k, v in {**circ.tmm_options(), "-deltat_clock": 0.1, "-t0": 0, "-iter0": 0, "-max_steps": 1}.items():
        opts.setValue(k[1:], v)
    import tmm4py

    tmm4py.initialize()
    cols = LocalColumns(grid, tmm4py.getProfileConfig(), comm)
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
if transport == "cpp":
    c = state.c
    c[0][:] = field[p0:p0 + cols.npoint]
    state.repair(bio)
    np.testing.assert_array_equal(c, reference)
else:
    c = reference
parts = comm.gather(c[0], root=0)
if comm.rank == 0:
    out = np.concatenate(parts)
    assert out.min() >= 0
    print("RESULT", out.tobytes().hex(), flush=True)  # tmm4py output can interleave, so tag the line

"""Compare C++ transport against SciPy, with changing monthly sparsity and remote implicit entries."""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from mpi4py import MPI

from fabmtmm.columns import LocalColumns
from fabmtmm.cpp_transport import CppTransport, profile_config
from fabmtmm.inputs import monthly_weights
from fabmtmm.prepared import read_prepared, write_prepared
from helpers import toy_grid

comm = MPI.COMM_WORLD
directory = Path(sys.argv[1])
tracers = int(sys.argv[2])
months = int(sys.argv[3])
grid = toy_grid()
n = grid.npoint
index = np.arange(n)
explicit = [0.8 * sp.eye(n, format="csr") + sp.coo_array((np.full(n, 0.2), (index, (index + m + 1) % n)))
            for m in range(months)]
implicit = [0.9 * sp.eye(n, format="csr") + sp.coo_array((np.full(n, 0.1), (index, (index - 2 * m - 1) % n)))
            for m in range(months)]
if comm.rank == 0:
    write_prepared(directory, grid, explicit, implicit, 28800, "cpp-test", None)
comm.Barrier()
cols = LocalColumns(grid, profile_config(grid, comm), comm)
state = CppTransport(read_prepared(directory), cols, tracers)
first = grid.column_start[cols.first_column]
reference = np.random.default_rng(42).uniform(size=(n, tracers))
state.explicit.local[:] = reference[first:first + cols.npoint]
fabm = np.full((tracers, grid.nz, cols.ncol), -123.0)
for step, t in enumerate((-1 / 24, 0, 1 / 24, 0.25, 0.99, 1.5)):
    before = state.explicit.local.copy()
    state.begin(fabm)
    np.testing.assert_array_equal(fabm[:, cols.k, cols.point_column].T, before)
    assert np.all(fabm[:, ~cols.mask.astype(bool)] == -123.0)
    increment = 0.01 * (step + 1)
    fabm[:, cols.k, cols.point_column] += increment
    state.step(t, fabm)
    a, b, w = monthly_weights(t) if months == 12 else (0, 0, 0)
    reference = ((1 - w) * implicit[a] + w * implicit[b]) @ (
        ((1 - w) * explicit[a] + w * explicit[b]) @ reference + increment)
    actual = np.concatenate(comm.allgather(state.explicit.local.copy()))
    np.testing.assert_allclose(actual, reference, rtol=3e-15, atol=3e-16)
assert "tmm4py" not in sys.modules and "petsc4py" not in sys.modules
if comm.rank == 0:
    print("C++ transport agrees with SciPy")

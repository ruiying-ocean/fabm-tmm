"""Writes a mean file m.nc and a restart r.nc of the toy grid; compared across rank counts by test_output.py.

Usage: mpiexec -n N python mpi_output.py WORKDIR
"""
import os
import sys
from pathlib import Path

import numpy as np
import petsc4py

petsc4py.init([sys.argv[0]])
import scipy.sparse
from mpi4py import MPI
from petsc4py import PETSc

from fabmtmm.biology import Biology
from fabmtmm.columns import LocalColumns
from fabmtmm.output import MeanWriter, write_restart
from fabmtmm.prepared import read_prepared, write_prepared
from helpers import toy_grid

comm = MPI.COMM_WORLD
work = Path(sys.argv[1])
grid = toy_grid()
prep = work / "prep"
if comm.rank == 0:
    os.makedirs(prep, exist_ok=True)
    eye = scipy.sparse.identity(grid.npoint, format="csr")
    write_prepared(prep, grid, [eye], [eye], 28800.0, "toy", None)
comm.Barrier()
circ = read_prepared(prep)
os.chdir(prep)
opts = PETSc.Options()
for k, v in {**circ.tmm_options(), "-deltat_clock": 0.1, "-t0": 0, "-iter0": 0, "-max_steps": 1}.items():
    opts.setValue(k[1:], v)
import tmm4py

tmm4py.initialize()
cols = LocalColumns(grid, tmm4py.getProfileConfig(), comm)
data = Path(__file__).parent / "data"
b = Biology(data / "npzd.yaml", cols, {"downwelling_photosynthetic_radiative_flux": 50.0,
                                       "surface_downwelling_photosynthetic_radiative_flux": 200.0}, 3600.0)
diag = ["npzd_PPR", "total_nitrogen"]
p0 = grid.column_start[cols.first_column]
sl = slice(p0, p0 + cols.npoint)
w = MeanWriter(work / "m.nc", grid, cols, b, 2, diag)
rng = np.random.default_rng(0)
base = [rng.uniform(0, 1, grid.npoint) for _ in b.interior_names]
for step in range(4):
    c = [(x * (1 + step))[sl] for x in base]
    b.step(c, step / 360, 1)  # fills diagnostics
    w.add(c, 86400.0)
    w.flush_if_due((step + 1) / 360)
write_restart(work / "r.nc", 4 / 360, c, b, circ)

"""Smoke test of tmm4py under MPI: Ae = Ai = I on 2 columns x 2 layers, c set from Python.

Usage: mpiexec -n 2 python engine_tmm4py.py WORKDIR
"""
import os
import sys

import numpy as np
import petsc4py

workdir = sys.argv[1]
petsc4py.init([sys.argv[0]])
from petsc4py import PETSc
from mpi4py import MPI

comm = MPI.COMM_WORLD
os.makedirs(workdir, exist_ok=True)
if comm.rank == 0:
    n = 4
    for name in ("Ae", "Ai"):
        eye = PETSc.Mat().createAIJ((n, n), nnz=1, comm=PETSc.COMM_SELF)
        for i in range(n):
            eye[i, i] = 1.0
        eye.assemble()
        viewer = PETSc.Viewer().createBinary(os.path.join(workdir, name), "w", comm=PETSc.COMM_SELF)
        eye.view(viewer)
        viewer.destroy()
    for name, idx in (("gStartIndices.bin", [1, 3]), ("gEndIndices.bin", [2, 4])):
        np.array([len(idx), *idx], dtype=">i4").tofile(os.path.join(workdir, name))
comm.Barrier()
os.chdir(workdir)  # -use_profiles reads the index files from the working directory

opts = PETSc.Options()
for k, v in dict(numtracers=1, external_forcing=None, use_profiles=None, me="Ae", mi="Ai",
                 deltat_clock=0.1, t0=0, iter0=0, max_steps=10).items():
    opts.setValue(k, v)

import tmm4py

iter0, max_steps, time0, dt = tmm4py.initialize()
state = tmm4py.TMMState()
state.create()
state.setFromOptions(prefix="", doOutput=False)
state.c[0][:] = 5.0


def calc(tc, Iter, iLoop, state, *args, **kwargs):
    state.qef[0][:] = 1.0


# TMM requires ini and fin callbacks even when they do nothing
state.setIniExternalForcingFunction(lambda tc, Iter, state, *a, **k: None)
state.setFinExternalForcingFunction(lambda tc, Iter, state, *a, **k: None)
state.setCalcExternalForcingFunction(calc)
for i in range(1, max_steps + 1):
    tc = time0 + dt * (i - 1)
    tf = time0 + dt * i
    tmm4py.updateTMs(tc)
    state.forcingUpdate(tc, iter0 + i - 1, i)
    state.timeStep(tc, iter0 + i - 1, i)
    state.timeStepPost(tf, iter0 + i - 1, i)

lo = comm.allreduce(float(state.c[0].min()), op=MPI.MIN)
hi = comm.allreduce(float(state.c[0].max()), op=MPI.MAX)
if comm.rank == 0:
    print(f"min {lo} max {hi}")

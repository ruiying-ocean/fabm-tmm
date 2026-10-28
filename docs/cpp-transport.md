# C++ transport

fabm-tmm steps the transport matrices with its own C++ core. A run YAML may say `transport: cpp`, the only
value. The tmm4py backend, used to validate this one, was removed after commit 1160b1f: check out that commit
to run against tmm4py again.

The C++ core needs no tmm4py, PETSc/petsc4py or Numba. fabm-tmm needs FABM/pyfabm, mpi4py, NumPy, SciPy,
and the existing YAML/NetCDF readers. SciPy is used to prepare sparse matrix storage at startup; the timestep's
matrix products run in C++. It implements the transport path fabm-tmm uses, not the complete tmm4py API.

## Build

`./dev_rebuild.sh` now builds both FABM and the C++ core. A normal package build also builds both libraries.
To build only the C++ core, from the repository root:

```sh
cmake -S src/fabmtmm/native -B .dev-build/tmm_cpp \
    -DCMAKE_BUILD_TYPE=Release -DTMM_CPP_DIR="$PWD/src/fabmtmm"
cmake --build .dev-build/tmm_cpp --parallel
```

This needs CMake and a C++17 compiler. The C++ library itself does not link to MPI or PETSc: mpi4py handles
communication using NumPy buffers. The library is loaded through ctypes, as the FABM library is.

## Data flow

The numerical step remains `c_new = Ai(t) @ (Ae(t) @ c_old + c_biology - c_old)` followed by conservative repair.

- Each process reads its own matrix rows. Both steady and twelve-month circulations are supported, including
  monthly changes in the sparsity pattern.
- All tracers share a persistent array with tracers adjacent in memory. Each sparse coefficient is used for
  every tracer in one C++ loop. Monthly interpolation happens inside that loop.
- Startup determines which remote points each matrix needs. Only those values are exchanged, using reusable
  buffers. The explicit exchange starts before biology and finishes before the matrix product. Remote entries
  in the implicit matrix are supported too.
- C++ copies the wet state into FABM and adds the biology increment directly to the explicit result. There is
  no separate list of native tracer vectors or temporary array of biology increments.
- Conservation repair retains FABM's clipping and the existing NumPy column/global summation order. C++ fuses
  the state transfers and volume weighting, then applies the same global correction factors. Its temporary
  storage is reused between steps.

Floating-point contraction is disabled in the C++ build. Neither fast-math nor a relaxed conservation rule is
used. Matrix arithmetic can still round differently from PETSc, so final states are compared with numerical
tolerances rather than requiring bitwise identity.

## Validation

The tests compare against SciPy for one and three processes, one/four/43 tracers, steady and monthly matrices,
changing sparsity, annual wraparound and remote implicit entries. Before the tmm4py backend was removed, complete
PlankTOM runs matched it with one and two biology substeps, including means, diagnostics and restarts (1e-11
relative), and a one-tracer ideal age matched it bit for bit. The repair test checks exact
agreement with the shared repair implementation and independence from the process count.

See [the UVic comparison](validation/uvic-vs-fabmos.md) for full-model results and measured runtime.

On this Mac, three alternating four-process UVic runs gave median loop times of 10.0 s for C++, 10.642 s for
fabmos and 12.8 s for patched TMM over 30 model days. C++ used about 6% less loop time than fabmos. All 47 targeted
tests passed, and full-model means, restarts and totals agreed within the existing tolerances. On HALI
(Linux, 32 ranks), a 205-year OCIM2 PlankTOM spin-up ran with the C++ backend; that environment has no tmm4py
or PETSc, so it was not compared with TMM there.

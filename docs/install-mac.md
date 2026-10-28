# Installing fabm-tmm on macOS

The steps below set up the original TMM backend. The optional [C++ backend](cpp-transport.md) needs FABM,
mpi4py and the scientific Python/file-reading packages, but does not need the TMM/PETSc setup in steps 1–2.

```sh
ENV=$HOME/.local/share/mamba/envs/fabm-tmm; PY=$ENV/bin/python
# 1. environment (mamba 2 has no --clone, use conda); source env has tmm4py, petsc4py, mpich, gfortran
~/miniforge3/bin/conda create -y -p $ENV --clone $HOME/.local/share/mamba/envs/tmm4py-macos
~/miniforge3/bin/mamba install -y -p $ENV -c conda-forge mpi4py scipy xarray pyyaml pytest cmake setuptools_scm
$PY -m pip install -e ~/OCIM

# 2. libtmm.so: the cloned tmm4py_core .so needs it and none ships with the env;
#    built with the block-transport patch (see below; ~/tmm-official is Samar's main @336fdc1)
B=$(mktemp -d) && cp -r ~/tmm-official/. $B && cd $B
git checkout 336fdc1 && git apply --unidiff-zero ~/fabm-tmm/patches/tmm/block-transport.U0.patch
env PATH=$ENV/bin:$PATH PETSC_DIR=$ENV make
cp build/libtmm.so $ENV/lib/
T=$(ls $ENV/lib/python3.11/site-packages/tmm4py/tmm4py_core*.so)
install_name_tool -add_rpath $ENV/lib $T
codesign -f -s - $T $ENV/lib/libtmm.so
$PY -c "import tmm4py, petsc4py, mpi4py, scipy, xarray, pyocim"

# 3. Optional, for PlankTOM runs and tests: name a fabm-planktom checkout (with its mocsy submodule).
#    Without FABMTMM_PLANKTOM the library is plain FABM and the PlankTOM tests are skipped.
export FABMTMM_PLANKTOM=~/fabm-planktom
git -C $FABMTMM_PLANKTOM submodule update --init

# 4. fabm-tmm
cd ~/fabm-tmm
git submodule update --init --recursive
$PY -m pip install --no-deps ./extern/fabm
$PY -m pip install --no-deps -e .
./dev_rebuild.sh        # builds the library (with the uea models if FABMTMM_PLANKTOM is set); sets PATH and SDKROOT itself
$PY -m pytest tests -q
```

Rerun `./dev_rebuild.sh` after any `pip install -e .`, which replaces the library with one without the uea models,
and after changing `FABMTMM_PLANKTOM`.

## Block transport (patched libtmm)

TMM transports one tracer at a time: per step, two sparse products per tracer, which read the transport
matrices 2 × 43 times for PlankTOM. A small local patch to TMM's C core adds the runtime option
`-tmm_block_transport`: all tracers are packed into one interleaved vector and transported with one product by
PETSc's multi-component wrappers (MAIJ) of `Ae` and `Ai`. UVic PlankTOM, 30 days on 4 ranks: transport products
7.3 → 2.4 s, main loop 20.5 → 16.8 s; restarts agree to 1e-13 relative (not bitwise: the sums run in another order).
`run.py` sets the option unless the run configuration says `block_transport: false`. A libtmm without the patch
ignores it (PETSc then lists it as an unused option at the end of the run), and
`tests/test_run.py::test_block_transport_equals_per_tracer_transport` fails, saying so.

The patch is `patches/tmm/block-transport.U0.patch` (see `patches/tmm/README.md`). TMM's README asks people not to
re-post its code, so it is a zero-context patch: it holds only the lines added for this change, none of TMM's own,
and applies to TMM commit 336fdc1 with `git apply --unidiff-zero`.

On HALI (or any other machine), apply it to a clean copy of TMM at 336fdc1 and build with that environment's PETSc
as in step 2 (no `codesign` on Linux). Replace the `libtmm.so` that tmm4py's extension actually loads, keeping the original as
`libtmm.so.orig`: `ldd $(python -c "import tmm4py.tmm4py_core as m; print(m.__file__)") | grep libtmm` shows it.
On this Mac the original is kept as `$ENV/lib/libtmm.so.orig`.

## C++ transport without tmm4py

`./dev_rebuild.sh` also builds the C++ transport library. `transport: cpp`, the default, uses it and does not
require the TMM library, PETSc or Numba. `transport: tmm` selects the original tmm4py backend.
See [C++ transport](cpp-transport.md) for the build command, supported inputs and validation.

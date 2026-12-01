# Installing fabm-tmm on macOS

fabm-tmm needs FABM (built here), mpi4py, a C++17 and a Fortran compiler, and the scientific Python and NetCDF
packages; not TMM, tmm4py or PETSc (see [C++ transport](cpp-transport.md)).

```sh
ENV=$HOME/miniforge3/envs/fabm-tmm; PY=$ENV/bin/python   # any path you like
# 1. environment
mamba create -y -p $ENV -c conda-forge python=3.11 numpy scipy xarray netcdf4 h5py pyyaml mpi4py mpich \
    cmake make fortran-compiler cxx-compiler pytest setuptools_scm
$PY -m pip install -e PYOCIM   # optional: a pyocim checkout, for fabm-tmm convert-ocim

# 2. Optional, for PlankTOM runs and tests: name a fabm-planktom checkout (with its mocsy submodule).
#    Without FABMTMM_PLANKTOM the library is plain FABM and the PlankTOM tests are skipped.
export FABMTMM_PLANKTOM=$HOME/fabm-planktom
git -C $FABMTMM_PLANKTOM submodule update --init

# 3. fabm-tmm
cd fabm-tmm           # this repository
git submodule update --init --recursive
$PY -m pip install --no-deps ./extern/fabm
$PY -m pip install --no-deps -e .
FABMTMM_ENV=$ENV ./dev_rebuild.sh        # builds the library (with the uea models if FABMTMM_PLANKTOM is set); sets PATH and SDKROOT itself
MPIEXEC=$ENV/bin/mpiexec $PY -m pytest tests -q
```

Rerun `./dev_rebuild.sh` after any `pip install -e .`, which replaces the library with one without the uea models,
and after changing `FABMTMM_PLANKTOM`.

`./dev_rebuild.sh` also builds the C++ transport library; see [C++ transport](cpp-transport.md) for the build
command, supported inputs and validation.

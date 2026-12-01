# Installing fabm-tmm on macOS

fabm-tmm needs FABM (built here), mpi4py, a C++17 and a Fortran compiler, and the scientific Python and NetCDF
packages; not TMM, tmm4py or PETSc (see [C++ transport](cpp-transport.md)).

```sh
ENV=$HOME/miniforge3/envs/fabm-tmm   # any path you like
# 1. environment
mamba create -y -p $ENV -c conda-forge python=3.11 numpy scipy xarray netcdf4 h5py pyyaml mpi4py mpich \
    cmake make fortran-compiler cxx-compiler pytest "setuptools>=77.0.3" setuptools_scm wheel
conda activate $ENV
pip install -e PYOCIM   # optional: a pyocim checkout, for fabm-tmm convert-ocim

# 2. Optional, for PlankTOM runs and tests: name a fabm-planktom checkout (with its mocsy submodule).
#    Without FABMTMM_PLANKTOM the library is plain FABM and the PlankTOM tests are skipped.
export FABMTMM_PLANKTOM=$HOME/fabm-planktom
git -C $FABMTMM_PLANKTOM submodule update --init

# 3. fabm-tmm
cd fabm-tmm           # this repository
git submodule update --init --recursive
pip install --no-deps -e .       # with the uea models if FABMTMM_PLANKTOM is set
MPIEXEC=$ENV/bin/mpiexec pytest tests -q
```

After changing Fortran or C++ code, or `FABMTMM_PLANKTOM`, run `python setup.py build_ext --inplace`. Keep
`FABMTMM_PLANKTOM` set for every build: a build without it makes a library without the uea models.
See [C++ transport](cpp-transport.md) for the transport library.

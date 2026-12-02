# Installing fabm-tmm on macOS

fabm-tmm needs FABM (built here), mpi4py, a C++17 and a Fortran compiler, and the scientific Python and NetCDF
packages; not TMM, tmm4py or PETSc (see [C++ transport](cpp-transport.md)).

```sh
ENV=$HOME/miniforge3/envs/fabm-tmm   # any path you like
# 1. environment
mamba create -y -p $ENV -c conda-forge python=3.11 numpy scipy xarray netcdf4 h5py pyyaml mpi4py mpich \
    "libfabric<2.2" cmake make fortran-compiler cxx-compiler pytest "setuptools>=77.0.3" setuptools_scm wheel
printf 'libfabric <2.2\nlibfabric1 <2.2\n' >> $ENV/conda-meta/pinned   # keeps it there on later installs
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

libfabric, the network layer under conda-forge's MPICH, stays below 2.2. From 2.2 on (still in 2.7.0) its macOS
event code also registers every read wait as a write wait, so the sockets provider, which MPICH picks by default,
runs two threads per rank that never sleep: about 1.3 cores per rank, even idle. Once ranks and those threads
outnumber the cores, runs slow down severalfold. 2.1.0 works with MPICH 5.0.2. Where the pin is not possible,
`export FI_PROVIDER=tcp` avoids the sockets provider instead.

After changing Fortran or C++ code, or `FABMTMM_PLANKTOM`, run `python setup.py build_ext --inplace`. Keep
`FABMTMM_PLANKTOM` set for every build: a build without it makes a library without the uea models.
See [C++ transport](cpp-transport.md) for the transport library.

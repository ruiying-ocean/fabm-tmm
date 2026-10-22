# Installing fabm-tmm on macOS

```sh
ENV=$HOME/.local/share/mamba/envs/fabm-tmm; PY=$ENV/bin/python
# 1. environment (mamba 2 has no --clone, use conda); source env has tmm4py, petsc4py, mpich, gfortran
~/miniforge3/bin/conda create -y -p $ENV --clone $HOME/.local/share/mamba/envs/tmm4py-macos
~/miniforge3/bin/mamba install -y -p $ENV -c conda-forge mpi4py scipy xarray pyyaml pytest cmake setuptools_scm
$PY -m pip install -e ~/OCIM

# 2. libtmm.so: the cloned tmm4py_core .so needs it and none ships with the env
cp -r ~/tmm-official /tmp/tmm-build && cd /tmp/tmm-build
env PATH=$ENV/bin:$PATH PETSC_DIR=$ENV make
cp build/libtmm.so $ENV/lib/
T=$(ls $ENV/lib/python3.11/site-packages/tmm4py/tmm4py_core*.so)
install_name_tool -add_rpath $ENV/lib $T
codesign -f -s - $T $ENV/lib/libtmm.so
$PY -c "import tmm4py, petsc4py, mpi4py, scipy, xarray, pyocim"

# 3. PlankTOM inputs: worktree plus its mocsy submodule
git -C ~/fabm-planktom worktree add -b fabm-tmm-inputs ~/fabm-planktom-fabmtmm main
git -C ~/fabm-planktom-fabmtmm submodule update --init

# 4. fabm-tmm
cd ~/fabm-tmm
git submodule update --init --recursive
cp setup.cfg.example setup.cfg
$PY -m pip install --no-deps ./extern/fabm
$PY -m pip install --no-deps -e .
./dev_rebuild.sh        # builds the uea-enabled library; sets PATH and SDKROOT itself
$PY -m pytest tests -q
```

Rerun `./dev_rebuild.sh` after any `pip install -e .`, which replaces the library with one without the uea models.

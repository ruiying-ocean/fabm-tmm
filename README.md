# fabm-tmm

fabm-tmm runs [FABM](https://fabm.net) biogeochemistry model offline on ocean transport matrices.

- **Circulations:** OCIM2 (one annual-mean matrix pair) and Prof. Khatiwala-format TMM packages such as UVic and MITgcm
  (twelve monthly pairs, or their annual mean).
- **Biology:** any FABM `fabm.yaml`, through pyfabm, with forward-Euler substeps and sinking.
- **Conservation:** negative concentrations are clipped, then each tracer is rescaled to take back the mass that added.
  The freshwater flux can be applied as a virtual tracer flux that leaves global content unchanged.
- **Long runs:** restarts, time-mean NetCDF output and a Slurm script that runs a spin-up in resumable segments.

The transport core is a small C++ library and doesn't use tmm4py or PETSc.

It seems to be fast: on an Apple M5 Pro with 6 MPI ranks, a 43-tracer plankton model on the UVic circulation (8-hour steps) runs at about
1,000 model years per day.

## Install

You need git and conda or mamba; the commands below install everything else, including the compilers and MPI.
They were tested on macOS (Apple silicon), where the Xcode command line tools are also needed.

1. Create and activate an environment:

   ```sh
   mamba create -n fabm-tmm -c conda-forge python=3.11 numpy scipy xarray netcdf4 h5py pyyaml mpi4py mpich \
       cmake make fortran-compiler cxx-compiler pytest "setuptools>=77.0.3" setuptools_scm wheel
   mamba activate fabm-tmm
   ```

2. Get the code with its submodules. If you cloned without `--recursive`, run
   `git submodule update --init --recursive`.

   ```sh
   git clone --recursive https://github.com/ruiying-ocean/fabm-tmm.git
   cd fabm-tmm
   ```

3. Install fabm-tmm. This compiles FABM and the C++ transport library, and takes about half a minute on a recent laptop.

   ```sh
   pip install --no-deps -e .
   ```

4. Check the installation:

   ```sh
   MPIEXEC=$CONDA_PREFIX/bin/mpiexec pytest tests -q
   ```

Changes to the Python code take effect directly. After changing Fortran or C++ code, rebuild the two libraries with the
following command, which recompiles only what changed:

```sh
python setup.py build_ext --inplace
```

fabm-tmm also installs pyfabm, without the libraries for running 0-D and 1-D models, so give it an environment of its own.

Some commands need more packages:

| For | Install |
|---|---|
| `fabm-tmm convert-ocim` | pyocim |
| `scripts/download_era5.py` | cdsapi, and a Copernicus CDS account |
| `scripts/genie_age.py --plot` | matplotlib |

## Quick start: ideal age

Circulations are not part of this repository. Khatiwala's packages, including `UVicOSUpicdefault` and several MITgcm
configurations, can be requested through the form on the
[TMM page](https://sites.google.com/view/samarkhatiwala-research-tmm). Please don't post the files elsewhere, as the TMM
README asks.
Use the time step recommended there as `--dt`. The converter has been tested with UVic and cGENIE packages; MITgcm is
untested.

Prepare a circulation from your copy:

```sh
fabm-tmm convert-khatiwala PACKAGE prepared/mycirc    # a Khatiwala TMM package, or
fabm-tmm convert-ocim prepared/mycirc                 # OCIM2 CTL_He, through pyocim
fabm-tmm check prepared/mycirc                        # mass conservation and profiles
```

Write `fabm.yaml`:

```yaml
instances:
  age:
    model: iow/age
    parameters:
      track_surface_age: true
```

and `run.yaml` next to it:

```yaml
circulation: prepared/mycirc
fabm_yaml: fabm.yaml
```

Then run, here 10 years and 10 more from the restart:

```sh
mpiexec -n 4 fabm-tmm run run.yaml years_001-010.nc --years 10 --interval-days 360 --save-restart restart_010.nc
mpiexec -n 4 fabm-tmm run run.yaml years_011-020.nc --years 10 --interval-days 360 --restart restart_010.nc \
    --save-restart restart_020.nc
```

A model year is 360 days unless the circulation was prepared with `--year-days 365` or `365.25`.
`--dt` sets the transport step when preparing (default 28800 s). See `fabm-tmm COMMAND --help` for all options.

## Run configuration

Unknown settings are refused.

| Key | Meaning |
|---|---|
| `circulation` | prepared circulation directory (required) |
| `fabm_yaml` | FABM configuration (required) |
| `biology_substeps` | biology steps per transport step (default 1) |
| `inputs` | FABM dependency: a number, or `file.nc:variable` |
| `virtual_flux` | `file.nc:variable` of precipitation minus evaporation (m s⁻¹) |
| `initial_state` | NetCDF file with tracers on the grid; tracers it lacks start at FABM's values |
| `output_diagnostics` | FABM diagnostics to write |
| `redistribute` | horizontal diagnostic: horizontal dependency; each year's global total is fed back evenly the next year |
| `burial` | groups of `inputs`, `pools` and optional `minus`; removes from the sea floor what the inputs add |

Paths in `circulation`, `fabm_yaml` and `initial_state` are relative to the configuration file. Paths in `inputs` and
`virtual_flux` are relative to the circulation. Input fields are on the prepared grid, constant or twelve monthly
records. The converters also write `forcing.nc` into the circulation directory, with the fields they find in the source:

```yaml
inputs:
  temperature: forcing.nc:temperature
  practical_salinity: forcing.nc:salinity
  surface_air_pressure: 101325.0
```

For OCIM2, `fabm-tmm forcing-ocim` adds ERA5 and MERRA-2 fields, downloaded with the scripts in `scripts/`.

## Long spin-ups on Slurm

`jobs/hali.job` runs a spin-up in segments. Submitting it again continues after the last finished segment. It was
written for the HALI cluster at UEA; the options are listed at the top of the file.

```sh
sbatch -p compute --exclusive --export=ALL,CONFIG=/abs/run.yaml,RUNDIR=/abs/dir jobs/hali.job
```

## Tests

Tests that need an external model are skipped, as are those on real
circulations unless `FABMTMM_DATA_TESTS=1`. Set `MPIEXEC` to your environment's `mpiexec`.

## Documentation

- [C++ transport](docs/cpp-transport.md)
- [macOS installation](docs/install-mac.md)
- [Validation: UVic against fabmos](docs/validation/uvic-vs-fabmos.md)
- [Validation: ideal age against cGENIE](docs/validation/cgenie-vs-fabm-age.md)

## References

- FABM: Bruggeman & Bolding (2014), [doi:10.1016/j.envsoft.2014.04.002](https://doi.org/10.1016/j.envsoft.2014.04.002)
- Transport matrix method: Khatiwala et al. (2005), [doi:10.1016/j.ocemod.2004.04.002](https://doi.org/10.1016/j.ocemod.2004.04.002)
- OCIM2: DeVries & Holzer (2019), [doi:10.1029/2018JC014716](https://doi.org/10.1029/2018JC014716)

Please cite these, and the source of your circulation, if you publish results made with fabm-tmm.

## License

[GPL-2.0-or-later](LICENSE). FABM (GPL-2) is a submodule in `extern/fabm`; some of the models bundled with it carry their
own licenses. Circulations and forcing data keep the terms of their providers.

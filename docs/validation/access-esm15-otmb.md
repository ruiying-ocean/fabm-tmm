# ACCESS-ESM1-5 piControl circulation from OTMB

Date: 2026-12-03. **Result: pass.** The circulation conserves tracer mass to round-off, its ideal age is plausible, and
PlankTOM ran 2 model years on it on HALI without NaNs.

A monthly transport-matrix circulation from CMIP6 ACCESS-ESM1-5 `piControl` (`r1i1p1f1`, `gn`, years 1071–1100),
built with OceanTransportMatrixBuilder.jl (OTMB) 0.8.3 and prepared for fabm-tmm by `fabm-tmm convert-access`.
- **Grid:** 360 × 300 × 50, 2,665,319 wet cells in 69,782 columns (the spec guessed ~1.5e6).
- **Time step:** 28800 s, the largest candidate that is stable in all 12 months. The model year is 365 days.
- **Conservation:** `fabm-tmm check` gives `Ae_mass` 2.7e-16 and `Ai_mass` 5.4e-16. OCIM2 gives 3.8e-16 on the
  same check, and the test suite's tolerance for it is 1e-13.
- **Ideal age:** the global mean is 619 y (OCIM2: 615 y). The deep North Pacific is the oldest water at 1571 y,
  against 393 y in the deep North Atlantic.
- **PlankTOM:** 2 model years on HALI with `transport: cpp`, 32 ranks, about 2000 s per model year. It finished
  cleanly, with no NaNs and plausible totals.

## Pipeline as run

The raw CMIP6 files are in `~/data/access_esm15` (Mac), outside the repository. The comment on each command says
which task ran it. Task 9 ran `fabm-tmm …` as `PYTHONPATH=$PWD/src FI_PROVIDER=tcp python -m fabmtmm.cli …`.

    python scripts/access_otmb/fetch.py ~/data/access_esm15 --years 1071 1100                                # Task 6
    python scripts/access_otmb/climatology.py ~/data/access_esm15 ~/data/access_esm15_clim --years 1071 1100 # Task 7
    julia --project=scripts/access_otmb scripts/access_otmb/build.jl ~/data/access_esm15_clim ~/data/access_esm15_otmb  # Task 7
    scripts/download_merra2_dust.sh    # controller, before Task 9: MERRA-2 M2TMNXADG 1991–2020, 360 files in ~/data/merra2
    fabm-tmm convert-access ~/data/access_esm15_otmb ~/data/access_esm15_clim \
        prepared/access_esm15_picontrol_dt28800 --merra2 ~/data/merra2                                     # Task 9
    fabm-tmm check prepared/access_esm15_picontrol_dt28800                                                 # Task 9
    python scripts/steady_age_check.py --age prepared/access_esm15_picontrol_dt28800 ~/data/access_esm15_age.nc  # Task 9

`convert-access` first wrote the output to a temporary name, which was then renamed to the `dt28800` name once it
had chosen the time step. It took 164 s with a peak memory footprint of 25 GB. The prepared directory is 18 GB, with
an `Ai` of 1.36 GB per month.

**GM bolus.** `umo` and `vmo` already include the Gent-McWilliams bolus transport, so it is not added again
(as in Pasquier et al.). The files say so: `umo:comment = "X-ward mass transport from resolved and parameterized
advective transport."` and `vmo:comment = "Y-ward mass transport from resolved and parameterized advective transport."`

The first PlankTOM run then failed at its first step. `grid.nc` held CMIP's float32 `volcello`/`areacello`, and the
C++ repair takes float64 volumes. `convert_access.py` now reads both as float64 (commit `aca5e22`; the synthetic
test now writes float32 CMIP files). `convert-access` was rerun into the same directory: 108 s, exit 0. The 24
matrices and `forcing.nc` came out bit for bit the same (MD5 checked for months 0 and 6 and for `forcing.nc`), and
only `grid.nc` changed. The check and the age below are therefore valid for both versions.

`FI_PROVIDER=tcp` must be set on the Mac. Without it, the first run exited with status 143 from an MPI_Finalize
error after all files were written.

## Surface rows

`convert-access` logs how much the surface rows of `Ae` differ from 1:

| month | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| max | 0.085 | 0.098 | 0.125 | 0.134 | 0.130 | 0.123 | 0.149 | 0.149 | 0.114 | 0.133 | 0.144 | 0.089 |
| mean | 0.0024 | 0.0024 | 0.0023 | 0.0022 | 0.0021 | 0.0022 | 0.0023 | 0.0023 | 0.0022 | 0.0021 | 0.0021 | 0.0022 |

These numbers are larger than the freshwater effect itself. `Ae` holds only the explicit (horizontal) part of the
step. The split sets each part's diagonal so that the part conserves tracer mass, not so that its rows sum to zero.
`Ae`'s row sums therefore mix a split term, which is there even for a divergence-free circulation, with the share of
the freshwater divergence that falls in the horizontal part. OCIM2, which has no freshwater divergence, gives a max
of 0.012 and a mean of 0.0009 on the same measure. The freshwater effect alone is the row sum of the whole step,
`Ai·Ae·1 − 1`. For January this is 0.0141 at most and 4.1e-5 on average over the surface points, and zero
below the surface. OCIM2 gives 2.3e-9 at most. In other words, one 8-hour step can dilute or concentrate the
surface cell with the largest freshwater flux by up to 1.4 %. The largest flux is at the Amazon mouth (Task 7). As
the constraints require, this stays in the matrix and there is no `pe` virtual flux. The volume-weighted mean of the
row sum is −1e-17, and the volume-weighted column sums of `Ai·Ae` are 1 to 5e-16. Tracer mass is therefore
conserved, while concentrations respond to the freshwater flux.

## Ideal age

This is the steady ideal age (1 year per year, 0 at the surface) from `scripts/steady_age_check.py --age`. It is
solved straight from the prepared `Ae`/`Ai`, with no spin-up. The operator is `(Ai⁻¹ − Ae)/dt_yr = −TR`, averaged
over the 12 months, with `dt_yr = dt / (365.25 × 86400)`. Volume-weighted means:

| | ACCESS-ESM1-5 (OTMB) | OCIM2 CTL_He (same script) |
|---|---|---|
| global mean | **619 y** | 615 y |
| oldest | 1786 y | 1437 y |
| North Pacific 20–60°N, 150°E–120°W, below 2000 m | **1571 y** | 1220 y |
| North Atlantic 20–60°N, 80°W–0°, below 2000 m | **393 y** | 252 y |
| Southern Ocean south of 60°S, below 2000 m | 337 y | 345 y |

![zonal-mean ideal age](access-esm15-otmb-age.png)

The global mean is of the expected order (several hundred years), and the deep North Pacific is the oldest water.
In the zonal mean (figure) its oldest water lies near the bottom at about 30–50°N, and the Atlantic is about four times younger. The Southern Ocean
is about as old as in OCIM2. Compared with OCIM2, ACCESS has an older deep North Pacific and an older deep North
Atlantic, but the same global mean.

**Reference:** Pasquier et al. (2025, GRL, "The Sequestration Efficiency of the Deep Ocean",
doi:10.1029/2025GL116799) built ACCESS-ESM1.5 matrices with OTMB and the same diffusivities. The comparison with
that paper is **qualitative only**. Its abstract gives no ideal-age numbers for the control circulation, and its
main text was not read here. The comparison is therefore only the expected pattern: the oldest water in the deep
North Pacific and younger North Atlantic and Southern Ocean deep water. It is not a check against their figures.

**Solver.** SuperLU on the full interior operator (2.6e6 unknowns) does not fit on the Mac. On OCIM2, with the
round-off of the dense column inverses dropped, the fill is already 2e8 for 1.9e5 unknowns. The ACCESS case was
therefore solved iteratively, in scipy only:
- **Method:** GMRES(200) on the exact averaged operator. The preconditioner is an incomplete LU (`spilu`,
  `drop_tol` 1e-4, `fill_factor` 10) of the same operator with entries below 1e-8 of their row's diagonal removed.
  These entries are the round-off of the dense column inverses. The counts show a clear gap: 2,902,131 entries
  below 1e-10 against 2,906,465 below 1e-8, out of 5.7e6 in OCIM2.
- **Stopping rule:** relative residual ‖A·age − 1‖/‖1‖ ≤ 1e-8. ACCESS reached 6.8e-9 after 17 restart cycles
  (about 3400 iterations) in 35 min, with a 7.4 GB peak footprint.
- **Rejected:** column block-Jacobi, which stalled at a preconditioned residual of 2e-2. A tolerance of 1e-10,
  which ACCESS had not reached after 4000 iterations.
- **Checked on OCIM2:** the same path agrees to 7.6e-11 (relative, cells older than 10 y) with the 1e-10 GMRES
  solution. That solution agrees to 3.6e-6 with a direct LU of the dropped operator, and the 1e-8 solution agrees to
  1.8e-9 with the 1e-10 one.

Circulations with up to 1e6 points keep the direct `spsolve` as before (OCIM2, UVic). pyocim is now imported only
by the OCIM2 comparison. It is not installed in the current environment (its `.pth` points to a missing
`~/OCIM/src`), so the OCIM2 comparison (`test_steady_age_matches_pyocim`, a `FABMTMM_DATA_TESTS` test) was not
rerun. The direct OCIM2 path was not rerun either: its dense-block SuperLU solve ran for over an hour and was
stopped. The OCIM2 numbers above come from the GMRES path, which was checked against the direct LU as described.

## PlankTOM inputs

These were made with the fabm-planktom tools at `eb4d87f` (worktree `~/fabm-planktom-access-otmb`). Both tools take
the curvilinear path because `grid.nc` has `geolat`. The outputs sit in the prepared directory, named as the OCIM2
ones are:

    python tools/make_initial_state.py ~/ocean_data/climatology/WOA18 \
        ~/ocean_data/climatology/GLODAPv2.2016b_MappedClimatologies ~/ocean_data/climatology/Huang2022_fe_global.nc \
        --grid prepared/access_esm15_picontrol_dt28800/grid.nc \
        --output prepared/access_esm15_picontrol_dt28800/PlankTOM_INIT_ACCESS.nc
    python tools/make_coastal_fraction_etopo.py data/etopo/ETOPO_2022_v1_60s_N90W180_surface.nc \
        --grid prepared/access_esm15_picontrol_dt28800/grid.nc \
        --output prepared/access_esm15_picontrol_dt28800/PlankTOM_BATHY_ACCESS.nc

- **Initial state:** took 13 s, with a peak footprint of 0.3 GB (RSS 1.0 GB). Mean values (the source file's mean in brackets):
  - `din_n` 30.9 (30.3) µmol/kg
  - `po4_p` 2.17 (2.12) µmol/kg
  - `sil_si` 89.8 (88.2) µmol/kg
  - `oxy_oxy` 163 (172) µmol/kg
  - `dic_c` 2251 (2244) µmol/kg
  - `tal_tal` 2364 (2361) µmol/kg
  - `fer_fe` 0.66 (0.63) nmol/L

  42 % of the wet cells were filled from a neighbour for WOA18 and GLODAP, and 61 % for iron. This comes from the
  method: the curvilinear path gives each 1° source cell to its nearest target cell. ACCESS cells are finer than 1°
  (1/3° of latitude near the equator), so many of them get no source cell and take the value of the nearest one at
  the same level. The forcing (wind, shortwave, sea ice, from the coarser Amon/SImon grids) is likewise
  effectively nearest-neighbour filled on the 1° ocean grid.
- **Iron:** from `~/ocean_data/climatology/Huang2022_fe_global.nc` (Huang et al. 2022, variable `fe`, 1°, 31
  depths). `PlankTOM_INIT_OCIM.nc` came from a different iron file. Its `fer_fe` differs from what this file gives on
  the OCIM2 grid, and its other six tracers match (Task 8). The 2026-10-22 plan names
  `Huang2022_dFe_AM_expanded.nc`. The two circulations therefore start from slightly different iron fields.
- **Coastal fraction:** took 237 s, with a peak footprint of 1.1 GB (RSS 2.0 GB). It covers 69,782 ocean columns. The sea-floor fraction summed over
  each column has a mean of 0.984 (minimum 0.001, maximum 1).
- **File layout:** the same variables, dtype (float64) and `(z, y, x)` layout as the OCIM2 files, on the 50 × 300 ×
  360 grid.

## PlankTOM on HALI, 2 model years

The OCIM2 PlankTOM run configuration is no longer on HALI. The config was therefore copied from the closest one, the
latest UVic run `~/scratch/fabm-tmm/uvic_owngc_0a99d36`. Its `fabm.yaml` is fabm-planktom `0a99d36`
`testcases/fabm_tmm_uvic.yaml`, which matches the built library. Changes from that config:
- the ACCESS circulation path;
- no `virtual_flux`;
- `initial_state` from `PlankTOM_INIT_ACCESS.nc`;
- dust from `forcing.nc:dust_deposition_flux` (MERRA-2, as for OCIM2);
- coastal fraction from `PlankTOM_BATHY_ACCESS.nc`.

Like that config, it uses `transport: cpp` and `biology_substeps: 1`.

- **Code:** the access-otmb branch (`f87d069`, plus the `convert_access.py` fix of `aca5e22`, which the run does
  not use) was copied to HALI `~/fabm/fabm-tmm-access-otmb` (tracked files only). The built `libfabm_tmm.so` and `libtmm_cpp.so` are symlinks into `~/fabm/fabm-tmm/src/fabmtmm` (fabm-tmm
  `3b99a29` + fabm-planktom `0a99d36`). The branch changes only Python files. The job script
  `jobs/hali_access.job` is `jobs/hali.job` with that directory's `src` first on `PYTHONPATH`. An import check on
  HALI confirmed that `PreparedGrid` has `geolat`.
- **Data:** `~/scratch/fabm-tmm/prepared/access_esm15_picontrol_dt28800` (MD5 of `grid.nc` and `Ai_11` checked
  against the Mac).
- **Run directory:** `~/scratch/fabm-tmm/access_planktom_2y_f87d069` (`config.yaml`, `fabm.yaml`, `submit.txt`, which
  lists every submission).
- **Submitted with:**

      sbatch -p compute -t 8:00:00 --mem=100G -J planktom-tmm -o $R/slurm-%j.out \
        --export=ALL,CONFIG=$R/config.yaml,RUNDIR=$R,SPINUP_YEARS=0,FINAL_YEARS=2,FINAL_MEAN_DAYS=365,FABMTMM_PLANKTOM=$HOME/fabm/fabm-planktom \
        jobs/hali_access.job

  That is 32 ranks, as for the UVic runs, writing one segment `years_001-002` with annual means.

**Result:** job 5247321 finished cleanly (COMPLETED, 04:17–05:28 on 3 Dec, wall time 1 h 11 min). It wrote
`years_001-002.nc` (2 annual means), `restart_002.nc` and `years_001-002.done`.
- **Speed:** the main loop took 3998.6 s for 2 years, about **2000 s per model year** on 32 ranks. The UVic run
  `uvic_default_ddfe1d5` takes about 46 s per year (228.5 s for 5 years). ACCESS has about 30 times as many points (2,665,319 against 87,307), and its
  `Ai` has dense 50-level column blocks. The node, compute063, was shared with another user's jobs (load 53 on 64
  cores), so this time is an upper bound.
- **NaNs:** none at wet points in any of the 68 output fields. The only non-finite values are the 2 × 38,218 land
  columns of the 2-D sediment fields.
- **Tracer totals** (log, start → year 1 → year 2):

  | tracer | start | year 1 | year 2 | change |
  |---|---|---|---|---|
  | phosphorus | 2.8529509e18 | 2.8529515e18 | 2.8529522e18 | +2.2e-7 per year, the same each year (dust) |
  | silicate | 1.1542591e20 | 1.1542613e20 | 1.1542635e20 | +1.9e-6 per year, the same each year (dust) |
  | nitrogen | 4.0818e19 | 4.0846e19 | 4.0863e19 | +0.07 % then +0.04 % (fixation larger than denitrification) |
  | iron | 8.2934e17 | 8.2923e17 | 8.2905e17 | −0.01 % then −0.02 % |
  | carbon | 2.9721976e21 | 2.9722150e21 | 2.9722144e21 | +6e-6, then flat |

  Units are mmol (µmol for iron).
- **Ranges** (year 1 → year 2): chlorophyll (`total_chlorophyll`) at most 4.7 → 4.0. Oxygen has a minimum of 2e-9 mol/L in year 2,
  so some water is anoxic. Nitrate's minimum reaches 0.

Two years of an un-spun-up model say nothing about the biogeochemical state. They show that the circulation, its
inputs and the HALI setup run PlankTOM cleanly. Nothing longer was run.

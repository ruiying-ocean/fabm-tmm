# ACCESS-ESM1-5 circulation via OceanTransportMatrixBuilder.jl — design

## Intent

Run FABM-PlankTOM in fabm-tmm on an ACCESS circulation, alongside the existing OCIM2 and UVic
circulations on HALI. The transport matrices are built from CMIP6 ACCESS-ESM1-5 output with
OceanTransportMatrixBuilder.jl (OTMB, Pasquier et al. 2025, GRL, doi:10.1029/2025GL116799) and
written as a standard fabm-tmm prepared circulation (`grid.nc`, `Ae*`, `Ai*`, `forcing.nc`).

## Goals

- A prepared circulation `prepared/access_esm15_picontrol_<dt>/` with 12 monthly `Ae`/`Ai` pairs that passes
  `fabm-tmm check` (mass conservation) and runs PlankTOM on HALI with `transport: cpp`, starting from a proper
  initial state and with coastal-sediment iron, like the OCIM2 and UVic runs.
- Surface forcing from the same ACCESS piControl run (sea ice, wind, shortwave), with MERRA-2 dust.
- Correct latitude/longitude per water column on ACCESS's tripolar grid, including the Arctic (option B below):
  FABM's latitude (light, day length) and the regridded surface forcing use the true cell positions.
- Existing circulations (OCIM2, UVic, GENIE, Khatiwala packages) keep working without re-preparing.

## Non-goals

- ECCOv4, LLC grids, or other CMIP models (OTMB is only tested on ACCESS models).
- Redi/GM tensors or spatially varying diffusivities: OTMB's defaults are used
  (κH = 500, κVML = 0.1, κVdeep = 1e-5 m² s⁻¹, upwind advection), as in Pasquier et al.
- Full curvilinear support in fabm-tmm (2-D lon/lat everywhere, curvilinear conservative regridding: option C).
- Historical or future scenarios; transient (year-to-year varying) matrices.

## Anti-goals

- Breaking or silently changing results on the existing 1-D lat/lon circulations.
- A matrix that runs but loses tracer: every `Ae`/`Ai` must conserve Σ volume·c (checked by `fabm-tmm check`).
- Adding a heavy regridding dependency (xESMF/ESMF).

## Constraints

- Source: CMIP6 ACCESS-ESM1-5 `piControl`, `r1i1p1f1`, ocean grid `gn` (MOM5, 1° tripolar, 360 × 300 × 50).
  Variables: `umo`, `vmo`, `mlotst`, `thetao`, `so` (Omon); `siconc` (SImon); `sfcWind`, `rsds` (and `rsus` if
  needed) (Amon); `volcello`, `areacello` (Ofx), with their `lat`/`lon` and vertex bounds. `umo` piControl r1i1p1f1
  gn is confirmed on ESGF. Calendar is proleptic Gregorian → `year_days = 365`.
- About 1.5 M wet cells, ~7× OCIM2: building and PlankTOM runs are meant for HALI. Building may also run on the Mac.
- Julia is installed locally (`~/.juliaup`). OTMB v0.8.3, MIT licence. Its `makegridmetrics` and
  `facefluxesfrommasstransport` expect arrays with `.properties` (NetCDF.jl / YAXArrays style).
- fabm-tmm's prepared format needs 1 or 12 `Ae`/`Ai` pairs (`prepared.py:write_prepared`), with points ordered
  by water column (columns in (lat, lon) row-major order of `nwet`, surface first).

## Approaches considered

For the matrices:

1. **OTMB from CMIP6 transports (chosen).** Tested on ACCESS, handles the tripolar fold, returns the flux-divergence
   operator and its parts. Its mixing is constant, not ACCESS's own GM/Redi/KPP.
2. Khatiwala tracer-perturbation runs of MOM5: these would include all of ACCESS's mixing, but need the ACCESS-ESM1-5
   ocean configuration and a large HPC campaign. Rejected as far more work.

For the tripolar Arctic (rows north of ~65°N are not lines of latitude):

- A. Nominal 1-D axes only: no fabm-tmm changes, but the Arctic gets wrong latitude and misplaced forcing.
- **B. True per-column positions (chosen by the user).** `grid.nc` keeps 1-D nominal axes for array shapes and output
  dimensions and adds the true lon/lat of each column. FABM latitude and forcing regridding use the true positions.
- C. Full curvilinear support: most correct, but needs a new dependency and touches every grid consumer.

## Design

### 1. Data (`scripts/access_otmb/fetch.sh` or a documented download)

Download the CMIP6 files above from ESGF into a data directory outside the repo (HALI scratch, or `~/data` on the
Mac). piControl monthly `umo`+`vmo` for 30 years is about 16 GB. Use a fixed 30-year window, the last 30 years of
the published piControl run, recorded in the output's `source` attribute.

### 2. Monthly climatologies

From the 30-year window, for each calendar month m = 1..12: the mean of `umo`, `vmo`, `mlotst` (for the matrices)
and of the forcing variables in section 4. Done in Python (xarray; `forcing_ocim.monthly_climatology` already checks
for complete months), with the transport fields written to one NetCDF per month, so the Julia step only reads 12
small files.

### 3. Build matrices with OTMB (`scripts/access_otmb/build.jl`, own `Project.toml`)

For each month m, as in OTMB's README example:

```julia
gridmetrics = makegridmetrics(; areacello, volcello, lon, lat, lev, lon_vertices, lat_vertices)
indices = makeindices(gridmetrics.v3D)
ϕ = facefluxesfrommasstransport(; umo, vmo, gridmetrics, indices)
(; T) = transportmatrix(; ϕ, mlotst, gridmetrics, indices, ρ = 1035.0)  # defaults for κH, κVML, κVdeep
```

Write `T` (s⁻¹, flux divergence) as COO triplets `(i, j, v)` plus `indices.Lwet` (1-based linear index into
(nx, ny, nz), column-major) to `T_mm.nc`. Write the grid metrics once to `grid_otmb.nc`: wet mask, volume, area,
cell thickness, cell-centre lon/lat (2-D), the depth axis. `volcello` is the fixed reference volume.

### 4. Convert to a prepared circulation (`src/fabmtmm/convert_access.py`, CLI `convert-access`)

- Reorder from OTMB order (x fastest, then y, then z) to prepared order (columns in (j, i) order, surface first),
  check columns are contiguous from the surface (as `convert_ocim` does).
- Per month: `TR = −T · seconds_per_year`, then reuse `convert_ocim.ocim_step_matrices(TR, column, volume, dt)`.
  It splits TR into within-column (implicit) and other (explicit) parts, makes each conserve Σ volume·c, and checks
  explicit-step stability. Use the same `seconds_per_year` that `ocim_step_matrices` assumes (it converts dt with
  365.25 d), so TR's units match.
- `dt`: the largest of 28800, 14400, 7200 s (8, 4, 2 h) that passes the stability check for all 12 months, or a
  value set on the command line.
- `PreparedGrid`: nominal 1-D `lon` = i index mapped to the grid's longitude along a row south of the fold,
  `lat` = j index mapped to the zonal-mean latitude of each row (monotonic). These only give array shapes and output
  dimensions. True per-column `column_lon`, `column_lat` come from OTMB's cell centres.
- `forcing.nc`: monthly climatologies (12 months, same 30-year window as the transports) from the same piControl run,
  so the forcing matches the circulation (**user's decision**):
  - `temperature`, `salinity` from `thetao`, `so` (Omon), and `ice_area_fraction` from `siconc` (SImon, %, → 0–1).
    All three are on the native ocean grid, so no regridding.
  - `wind_speed` from `sfcWind` and `shortwave` from `rsds` (Amon, on ACCESS's regular atmosphere grid), regridded
    with `regrid.conservative` (per-column path, section 5). `rsds` is downward shortwave, whereas the OCIM forcing uses
    ERA5 net (`ssr`). Check what PlankTOM's `shortwave` input expects; if it is net, use `rsds − rsus` (also Amon).
  - `dust_deposition_flux` from MERRA-2, exactly as `forcing_ocim.add_public_forcing` does (ACCESS-ESM1-5 piControl
    publishes no dust deposition). Reuse its MERRA-2 code rather than copying it.
  - The same names, units and attributes as the OCIM `forcing.nc`, so PlankTOM configs only change their paths.
- `write_prepared(..., year_days=365)`.

### 4b. PlankTOM inputs on the ACCESS grid (fabm-planktom repo, **in scope by user's decision**)

`/Users/vhf24tbu/fabm-planktom/tools/make_initial_state.py` and `make_coastal_fraction_etopo.py` read `grid.nc`'s 1-D
`lat`/`lon` as a regular grid (edges from centres, separable overlap, meshgrid fill). When `grid.nc` has
`geolat`/`geolon`/`column_lat`/`column_lon`, both use the true positions (the same nearest-target-cell rule as
section 5). Without them they behave exactly as now, so OCIM2/UVic/GENIE outputs are unchanged (check by
regenerating one existing file and comparing). Produce `PlankTOM_INIT_ACCESS.nc` and `PlankTOM_BATHY_ACCESS.nc` for the
prepared ACCESS directory. The coastal fraction uses ACCESS's own partial-cell bottom depths from `grid.nc`, not
nominal level edges.

### 5. fabm-tmm: per-column true positions (option B)

- `PreparedGrid` gets optional `column_lon`, `column_lat` (`(ncol,)`, degrees, default `None`).
  `write_prepared`/`read_prepared` store them in `grid.nc` when present. Older `grid.nc` files without them read
  as `None`.
- `LocalColumns.latitude` (`columns.py:32`) uses `grid.column_lat` when present, else the current `grid.lat[...]`.
- `regrid.conservative`: when `grid.column_lat` is present, each finite source cell is assigned to the nearest
  target cell **of the whole grid, land included** (great circle, `scipy.spatial.cKDTree` on unit vectors over the
  true centres of all nx × ny cells; scipy is already a dependency). Source cells that land on a dry target cell
  are dropped, so land values (dust over the Sahara, wind over continents) stay on land, as the current
  overlap method keeps them. Each wet target column takes the area-weighted mean of its source cells. This is
  approximately conservative when the source is finer than the target (ERA5 0.25°, MERRA-2 0.5° × 0.625° vs
  ACCESS 1°). To support this, `grid.nc` also stores the true 2-D `geolon`/`geolat` of every cell (wet or dry),
  and `column_lon`/`column_lat` are those at wet columns. Wet targets with no source cell use the existing
  nearest-wet-cell fill, which must then measure distance with the true positions, not the nominal axes
  (`regrid.py` lines 38–45). Without them the current separable 1-D method is unchanged.
  `forcing-ocim` then works on an ACCESS prepared directory unchanged (it may be renamed or aliased later; not now).
- `output.py`: when `column_lat` is present, also write 2-D `geolat`/`geolon` (lat, lon) variables so output can be
  plotted. Dimensions stay `(z, lat, lon)` on the nominal axes.

### 6. Validation

- `fabm-tmm check` on the prepared directory: conservation within the tolerance used for OCIM2.
- Unit tests: per-column positions round-trip through `grid.nc`, and old files still read; the nearest-column regrid
  conserves a constant and an area integral on a small synthetic curvilinear grid; the OTMB → prepared reordering on a
  tiny synthetic T.
- Steady ideal age straight from the prepared matrices with `scripts/steady_age_check.py` (no spin-up): check the
  global-mean and zonal-mean age, and compare it qualitatively with Pasquier et al.'s ACCESS age. Any time-stepped
  age or PlankTOM spin-up longer than a few years is run only after asking the user.
- Surface freshwater residual: OTMB skips the top face at k = 1, so `T` conserves Σ volume·c but its surface rows
  do not sum to zero (the matrix itself dilutes and concentrates by E − P − R and dη/dt). **Decision (builder's
  call, for the user to check): keep it, as Pasquier et al. and OCIM2 do. Do not add a `pe` virtual flux, which
  would count it twice.** The converter logs max and mean |row sum of `Ae` − 1| over surface points per month, so
  the size of the effect is on record.
- A short PlankTOM run (a few years) on HALI with `transport: cpp`, to show it runs and to time it per model year.

## Left to the builder

- Exact ESGF dataset versions and the download tool (`wget` scripts or `esgpull`); where on HALI the raw data lives.
- Whether `umo`/`vmo` in ACCESS-ESM1-5 include the GM bolus transport. Check the variable attributes and follow what
  Pasquier et al. did. Do not add the bolus terms separately unless they clearly need it.
- The NetCDF reader on the Julia side (NetCDF.jl as in OTMB's tests, or YAXArrays) and the triplet file layout.
- How the nominal 1-D axes are derived, as long as they are monotonic and the right length.

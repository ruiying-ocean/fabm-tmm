# ACCESS-ESM1-5 circulation via OTMB — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A fabm-tmm prepared circulation built from CMIP6 ACCESS-ESM1-5 piControl with OceanTransportMatrixBuilder.jl (12 monthly `Ae`/`Ai`, ACCESS forcing, true per-column positions on the tripolar grid), plus PlankTOM initial-state and coastal-iron files for it, running PlankTOM on HALI.

**Architecture:** Python downloads the CMIP6 files and makes monthly climatologies. A Julia script calls OTMB once per month and writes the flux-divergence matrix `T` as COO triplets. `fabmtmm.convert_access` reorders `T` into prepared order and reuses `convert_ocim.ocim_step_matrices`, then writes the grid (with true `geolon`/`geolat`) and the forcing. fabm-tmm's grid, columns, regridding and output learn the optional true positions. The two fabm-planktom tools learn them too.

**Tech Stack:** Python 3 (numpy, scipy, xarray, netCDF4, pytest), Julia ≥ 1.10 with OceanTransportMatrixBuilder.jl 0.8.3 and NetCDF.jl, ESGF search REST API.

**Spec:** `docs/superpowers/specs/2026-12-02-access-otmb-circulation-design.md`

## Global Constraints

- Source: CMIP6 ACCESS-ESM1-5 `piControl`, `r1i1p1f1`, grid `gn`. Variables: Omon `umo vmo mlotst thetao so`, SImon `siconc`, Amon `sfcWind rsds rsus`, Ofx `volcello areacello`.
- 30-year window: the last 30 complete years in the published piControl files (expected 1071–1100; take the actual range from the file names and record it in `source`).
- OTMB call: `transportmatrix(; ϕ, mlotst, gridmetrics, indices, ρ = 1035.0)` with defaults κH = 500, κVML = 0.1, κVdeep = 1e-5 m² s⁻¹, upwind.
- `TR = −T × 365.25 × 86400` (per year of 365.25 d, which `ocim_step_matrices` assumes).
- `year_days = 365` (proleptic Gregorian).
- dt: largest of 28800, 14400, 7200 s that is stable for all 12 months, unless `--dt` is given.
- No `pe` virtual flux. The surface freshwater effect stays in the matrix, and its size is logged.
- `shortwave` is **net** surface shortwave (as ERA5 `ssr` for OCIM and `qsr` for GENIE): `rsds − rsus`.
- `dust_deposition_flux` from MERRA-2 exactly as `forcing_ocim.add_public_forcing` does.
- Forcing names, units and attributes match the OCIM `forcing.nc`.
- Existing circulations (no `geolon`/`geolat` in `grid.nc`) must behave exactly as before. No new Python dependency.
- Raw CMIP6 data lives outside the repo (HALI `~/scratch/access_esm15/`, or `~/data/access_esm15/` on the Mac).
- Ask the user before any time-stepped run longer than a few model years.
- fabm-planktom has uncommitted user changes (`README.md`, `tests/`, `agent.md`, `claude.md`). Commit only the two tool files there.

## Review Focus

1. **Old `grid.nc` files** (OCIM2, UVic, GENIE) read, run, regrid and write output exactly as before. Pinned by the tests in Tasks 1–3 that compare against the 1-D path.
2. **Land values must not reach the ocean in regridding** (e.g. dust that is finite only over land). Pinned in Task 2.
3. **Longitude conventions:** ACCESS `lon` runs about −280…80, ERA5/MERRA use 0…360 or −180…180. Nearest-cell matching must not care. Pinned in Task 2 by a source grid shifted by −360.
4. **Fill values in CMIP6 files** (1e20 on land in `umo/vmo/thetao`, 0 or NaN in `volcello`). The wet mask comes only from `volcello` and must equal OTMB's `Lwet`. Asserted in Task 7.
5. **Months with an incomplete record** in the window give a clear error, not a biased mean. `forcing_ocim.monthly_climatology` already raises; Task 5 reuses it.

---

### Task 1: True per-cell positions in `PreparedGrid` and FABM latitude

**Files:**
- Modify: `src/fabmtmm/prepared.py` (`PreparedGrid`, `write_prepared`, `read_prepared`)
- Modify: `src/fabmtmm/columns.py:32`
- Test: `tests/test_prepared.py`, `tests/test_columns.py`

**Interfaces:**
- Produces: `PreparedGrid(..., geolon: np.ndarray | None = None, geolat: np.ndarray | None = None)`, both `(ny, nx)` degrees, wet and dry cells. Properties `column_lon`, `column_lat` → `(ncol,)` from `geo*[nwet > 0]`, or the current 1-D values broadcast when `geo*` is `None`. In `grid.nc` they are variables `geolon`, `geolat` with dims `("lat", "lon")`, written only when not `None`.

- [ ] **Step 1: Write failing tests**

```python
def test_geo_positions_round_trip(tmp_path):  # tests/test_prepared.py
    grid = small_grid()  # existing helper or a 2x3 grid with nwet = [[1,0,2],[3,1,0]]
    grid.geolat = np.array([[10., 11., 12.], [20., 21., 85.]])
    grid.geolon = np.array([[0., 1., 2.], [3., 4., 5.]])
    write_prepared(tmp_path, grid, [Ae], [Ai], 3600.0, "test", None)
    back = read_prepared(tmp_path).grid
    np.testing.assert_array_equal(back.geolat, grid.geolat)
    np.testing.assert_array_equal(back.column_lat, [10., 12., 20., 21.])

def test_old_grid_has_no_geo(tmp_path):
    write_prepared(tmp_path, small_grid(), [Ae], [Ai], 3600.0, "test", None)
    back = read_prepared(tmp_path).grid
    assert back.geolat is None
    np.testing.assert_array_equal(back.column_lat, back.lat[np.nonzero(back.nwet > 0)[0]])
```

In `tests/test_columns.py`: `test_latitude_uses_geolat`, a grid with `geolat` set gives `LocalColumns.latitude == grid.column_lat` on one rank (follow the file's existing single-rank setup).

- [ ] **Step 2: Run, expect FAIL** — `pytest tests/test_prepared.py tests/test_columns.py -v` (unexpected keyword `geolat`).
- [ ] **Step 3: Implement.** Add the two dataclass fields with default `None` after `volume`, the two properties, conditional write and read (`ds.get("geolat")`). In `columns.py`: `self.latitude = grid.column_lat[cols]`.
- [ ] **Step 4: Run the whole suite, expect PASS** — `pytest -q` (all existing tests unchanged).
- [ ] **Step 5: Commit** — `git commit -m "Prepared grids may carry the true position of every cell"`

### Task 2: Regridding onto grids with true positions

**Files:**
- Modify: `src/fabmtmm/regrid.py`
- Test: `tests/test_regrid.py`

**Interfaces:**
- Consumes: `grid.geolat`, `grid.geolon`, `grid.nwet` (Task 1).
- Produces: `nearest_cell(lat, lon, geolat, geolon) -> np.ndarray[int]`: flat index into `geolat.ravel()` of the nearest cell (great circle, via `scipy.spatial.cKDTree` on unit vectors) for each point of `lat`, `lon` (any matching shape). `conservative(values, lat_edges_s, lon_edges_s, grid, fill=True)` keeps its signature. When `grid.geolat is not None` it uses the per-cell path below. `fill` measures distance with `grid.geolat/geolon` when present.

Per-cell path: source centres are edge midpoints, and source weights are `Δsin(lat) × Δlon`. Every finite source cell goes to `nearest_cell` over **all** target cells. Cells landing on dry targets are dropped. Each wet target gets the weighted mean of its source cells.

- [ ] **Step 1: Write failing tests**

```python
def curvi_grid():  # 1° target over a box, rows tilted so lat varies along i like the tripolar Arctic
    ...  # PreparedGrid with nominal 1-D axes, geolat = lat2d + 0.3*i, some dry cells

def test_curvilinear_constant_is_preserved():
    out = conservative(np.full((40, 80), 5.0), lat_e_quarter, lon_e_quarter, curvi_grid())
    assert np.allclose(out[g.nwet > 0], 5.0)

def test_curvilinear_land_only_values_stay_on_land():
    src = np.where(source_over_dry_target_cells, 100.0, 0.0)  # finite everywhere, 100 only under dry targets
    out = conservative(src, ..., g, fill=False)
    assert np.nanmax(out[g.nwet > 0]) == 0.0

def test_curvilinear_ignores_longitude_convention():
    a = conservative(src, lat_e, lon_e, g); b = conservative(src, lat_e, lon_e - 360.0, g)
    np.testing.assert_allclose(a, b)

def test_fill_uses_true_positions():
    # a wet target with no source cell is filled from the truly nearest wet cell, which differs from the nominal-axes nearest
```

Plus `test_regular_grid_unchanged`: an existing regular-grid case gives bit-identical output to before (call with `geolat=None`).

- [ ] **Step 2: Run, expect FAIL** — `pytest tests/test_regrid.py -v`
- [ ] **Step 3: Implement** `nearest_cell` and the per-cell branch. In `fill`, take `lat2/lon2` from `grid.geolat/geolon` when present.
- [ ] **Step 4: Run, expect PASS** — `pytest -q`
- [ ] **Step 5: Commit** — `git commit -m "Regrid onto curvilinear grids by nearest cell, keeping land values on land"`

### Task 3: 2-D positions in mean output

**Files:**
- Modify: `src/fabmtmm/output.py` (`_create_coords`)
- Test: `tests/test_output.py`

**Interfaces:**
- Consumes: `grid.geolat/geolon` (Task 1).
- Produces: output files have `geolat`, `geolon` (`f8`, dims `("lat","lon")`, units degrees_north/east) when the grid has them. Nothing changes otherwise.

- [ ] **Step 1:** `test_output_has_geolat` (grid with `geolat` → variable present and equal) and `test_output_without_geolat` (absent). Follow the file's existing writer setup.
- [ ] **Step 2:** `pytest tests/test_output.py -v`, expect FAIL.
- [ ] **Step 3:** Write the two variables in `_create_coords` when `grid.geolat is not None`.
- [ ] **Step 4:** `pytest -q`, expect PASS. Also `mpirun -n 2 python tests/mpi_output.py` if that is how the existing MPI tests run (see `tests/conftest.py`).
- [ ] **Step 5: Commit** — `git commit -m "Mean output carries 2-D positions on curvilinear grids"`

### Task 4: `convert_access` matrix core (no real data)

**Files:**
- Create: `src/fabmtmm/convert_access.py`
- Test: `tests/test_convert_access.py`

**Interfaces:**
- Consumes: `convert_ocim.split_by_column`, `convert_ocim.ocim_step_matrices`.
- Produces:
  - `otmb_order(Lwet: np.ndarray, nx: int, ny: int, nz: int) -> tuple[perm, nwet, k, j, i]`. `Lwet` is 1-based column-major (i fastest, then j, then k), as OTMB's `indices.Lwet`. `perm` maps OTMB order to prepared order (`np.lexsort((k, i, j))`, as in `convert_ocim`). `nwet` is `(ny, nx)` int32. `k, j, i` are 0-based in prepared order. Raises `ValueError` if a column is not contiguous from the surface.
  - `read_T(path) -> tuple[scipy.sparse.csr_array, Lwet, (nx, ny, nz)]` for the Task 7 file format.
  - `pick_dt(TRs: list, column, volume, candidates=(28800.0, 14400.0, 7200.0)) -> float`: the largest candidate with `dt_yr × max|diag(H)| < 1` for every TR (H from `split_by_column`). Raises `ValueError` naming the needed dt if none is stable.
  - `surface_row_error(Ae, is_surface) -> tuple[float, float]`: (max, mean) of |row sum − 1| over surface points.

- [ ] **Step 1: Write failing tests** on a synthetic 3×2×4 grid with a ragged wet mask:

```python
def test_otmb_order_matches_prepared_order():  # columns in (j, i) order, surface first
def test_otmb_order_rejects_column_with_gap():  # wet at k=0 and k=2 only -> ValueError
def test_converted_matrices_conserve():  # random conservative T (v @ T == 0) -> Ae, Ai with v @ Ae == v, v @ Ai == v
def test_pick_dt_takes_largest_stable():  # TR with max|diag H| such that 28800 unstable, 14400 stable -> 14400.0
def test_pick_dt_raises_when_none_stable():
def test_surface_row_error_zero_for_row_conserving():  # T with T @ 1 == 0 -> (0, 0)
```

- [ ] **Step 2:** `pytest tests/test_convert_access.py -v`, expect FAIL (module missing).
- [ ] **Step 3: Implement** the four functions. `TR = -T * (365.25 * 86400)` is applied by the caller (Task 5).
- [ ] **Step 4:** `pytest tests/test_convert_access.py -v`, expect PASS.
- [ ] **Step 5: Commit** — `git commit -m "convert_access: reorder OTMB matrices and pick a stable step"`

### Task 5: `convert_access` grid, forcing and CLI

**Files:**
- Modify: `src/fabmtmm/convert_access.py`, `src/fabmtmm/cli.py`
- Create: `scripts/access_otmb/climatology.py`
- Test: `tests/test_convert_access.py`

**Interfaces:**
- Consumes: Tasks 1, 2, 4; `forcing_ocim.monthly_climatology`; the MERRA-2 part of `forcing_ocim.add_public_forcing`. Factor it out as `forcing_ocim.merra2_dust(merra2_dir, grid) -> (12, ny, nx)` and call it from both places (OCIM behaviour unchanged).
- Produces:
  - `scripts/access_otmb/climatology.py RAW OUT --years Y0 Y1`: writes `OUT/transport_MM.nc` (MM = 01..12; `umo`, `vmo` `(lev, j, i)`, `mlotst` `(j, i)`, original attributes including `_FillValue`), and `OUT/forcing_clim.nc` with `(month, …)` for `thetao so siconc` (ocean grid) and `sfcWind rsds rsus` (atmosphere `lat`, `lon`). It copies the Ofx files `volcello`, `areacello` (with `lat`, `lon`, `vertices_latitude`, `vertices_longitude`, `lev_bnds`) to `OUT/`.
  - `convert_access(otmb_dir, clim_dir, outdir, merra2_dir, dt=None, year_days=365.0)`: reads `T_01.nc…T_12.nc` from `otmb_dir` (Task 7), builds the `PreparedGrid` (nominal `lon` = `lon[j0, :]` at a row `j0` south of 60°N, unwrapped to be monotonic; nominal `lat` = row-mean of `lat`, made strictly increasing; `geolon/geolat` = CMIP `lon/lat`; `z_interface` from `lev_bnds`; `dz = volcello / areacello` at wet points; `volume` from `volcello`). It then picks dt, makes the 12 `Ae/Ai`, logs `surface_row_error` per month, writes forcing (`temperature`, `salinity`, `ice_area_fraction` = `siconc/100` clipped 0–1, `wind_speed`, `shortwave` = `rsds − rsus` via `regrid.conservative`, `dust_deposition_flux` via `merra2_dust`) and calls `write_prepared(..., year_days)` with `source` naming the model, experiment, member, years and OTMB version.
  - CLI: `fabm-tmm convert-access OTMB_DIR CLIM_DIR OUTDIR --merra2 DIR [--dt S] [--year-days 365]`.

- [ ] **Step 1: Write failing test** `test_convert_access_end_to_end_synthetic`. Write tiny synthetic `T_MM.nc`, `forcing_clim.nc`, `volcello.nc`, `areacello.nc` into `tmp_path` (3×2×4 ocean grid with curvilinear `lat`; 4×6 regular atmosphere grid) and a tiny MERRA-2 stand-in (or monkeypatch `merra2_dust` to return zeros). Run `convert_access`. Assert: `check_prepared` passes; `read_prepared(...).n_matrices == 12`; `year_days == 365`; `grid.geolat` equals the input `lat`; `forcing.nc` has the six names with the OCIM units; and `shortwave == rsds − rsus` where the atmosphere grid is uniform.
- [ ] **Step 2:** `pytest tests/test_convert_access.py -v`, expect FAIL.
- [ ] **Step 3: Implement** `convert_access`, the CLI subcommand (mirror `convert-ocim`), `merra2_dust`, and `climatology.py` (xarray, `monthly_climatology` per variable, `open_mfdataset` over the raw files).
- [ ] **Step 4:** `pytest -q`, expect PASS (OCIM forcing tests unchanged).
- [ ] **Step 5: Commit** — `git commit -m "convert-access: prepared circulation and ACCESS forcing from OTMB matrices"`

### Task 6: Download the CMIP6 data

**Files:**
- Create: `scripts/access_otmb/fetch.py`

**Interfaces:**
- Produces: `python scripts/access_otmb/fetch.py OUT [--years Y0 Y1] [--list]` queries the ESGF search REST API (`type=File`, `source_id=ACCESS-ESM1-5`, `experiment_id=piControl`, `member_id=r1i1p1f1`, `grid_label=gn`, `latest=true`, and each `table_id`/`variable_id` from Global Constraints). It picks one replica per file and downloads the files whose year range overlaps the window via their HTTPServer URL (stdlib `urllib`). It verifies the checksum ESGF gives and skips files already present with a matching checksum. `--list` prints files, sizes and the full year range without downloading.

- [ ] **Step 1:** Implement `fetch.py`. Its self-check: `python scripts/access_otmb/fetch.py /tmp/x --list` prints all 10 variables and the year range.
- [ ] **Step 2:** On HALI, test reaching ESGF (`--list`). If HALI can't, download on the Mac to `~/data/access_esm15/` and `rsync` to HALI `~/scratch/access_esm15/`. Expected size is about 20–25 GB.
- [ ] **Step 3:** Set the window to the last 30 complete years from the listing. Download.
- [ ] **Step 4: Commit** — `git commit -m "Fetch ACCESS-ESM1-5 piControl files from ESGF"`

### Task 7: OTMB build script (Julia)

**Files:**
- Create: `scripts/access_otmb/Project.toml` (deps: OceanTransportMatrixBuilder = 0.8.3, NetCDF), `scripts/access_otmb/build.jl`, `scripts/access_otmb/README.md` (the whole pipeline in order: fetch → climatology → build → convert-access → check)

**Interfaces:**
- Consumes: `CLIM_DIR` from Task 5's `climatology.py`.
- Produces: `julia --project=scripts/access_otmb scripts/access_otmb/build.jl CLIM_DIR OUT_DIR` writes `OUT_DIR/T_MM.nc` for MM = 01..12. Variables: `i`, `j` (Int64, 1-based, dim `nnz`), `v` (Float64, s⁻¹, dim `nnz`), `Lwet` (Int64, dim `N`). Global attributes: `nx`, `ny`, `nz`, `otmb_version`. `read_T` (Task 4) reads this.

- [ ] **Step 1:** Write `build.jl` following OTMB's README example with the Global Constraints call, looping over months. `makegridmetrics` and `makeindices` are computed once. Wrap the arrays so `.properties` (with `_FillValue`) exists, as NetCDF.jl's `NcVar` provides. Assert `sum(v3D[wet] .* (T' * ones))` / total ≈ 0 (rtol 1e-10) per month.
- [ ] **Step 2: Verify on real data** (after Task 6's download): `julia --project=scripts/access_otmb -e 'using Pkg; Pkg.instantiate()'`, then run for all months. Expected: 12 files; logged N ≈ 1.5e6; the conservation assert passes.
- [ ] **Step 3:** In Python, `read_T` on `T_01.nc`, then `otmb_order(...)`. Assert the wet mask from `volcello` (finite and > 0) equals the one from `Lwet` (Review Focus 4).
- [ ] **Step 4: Commit** — `git add scripts/access_otmb && git commit -m "OTMB build script for ACCESS-ESM1-5 monthly matrices"`

### Task 8: PlankTOM initial state and coastal iron on curvilinear grids (fabm-planktom)

**Files:**
- Modify: `/Users/vhf24tbu/fabm-planktom/tools/make_initial_state.py`, `/Users/vhf24tbu/fabm-planktom/tools/make_coastal_fraction_etopo.py`

**Interfaces:**
- Consumes: `grid.nc` with `geolat/geolon` (Task 1 layout).
- Produces: unchanged CLI. When `--grid` has `geolat`, positions are true:
  - `make_initial_state.py`: each source cell (WOA18, GLODAP, Huang Fe) goes to the nearest target cell of the full grid (all cells, as in Task 2), dry targets dropped, and vertical overlap as now. `fill_from_nearest` uses `geolat/geolon`.
  - `make_coastal_fraction_etopo.py`: `Accumulator.add` bins ETOPO points by nearest target cell instead of `searchsorted` on edges, processed in the existing latitude bands.
  - Both carry a local copy of the ~10-line `nearest_cell` (unit vectors + `cKDTree`). Why a copy: the tools are standalone scripts with no fabmtmm import.

- [ ] **Step 1:** Add a curvilinear case to each tool's `self_check()`. A constant field stays constant on a tilted 1° grid with geolat. For coastal fraction, an all-land source gives fraction 0 and all-deep gives 0 coastal.
- [ ] **Step 2:** Run `python tools/make_initial_state.py --self-check` (or however `self_check` is invoked in `main`) for each tool; expect the new case to FAIL.
- [ ] **Step 3:** Implement the curvilinear branches.
- [ ] **Step 4:** Self-checks pass. Regenerate one existing file (e.g. the OCIM2 `PlankTOM_BATHY` from its `grid.nc`) and compare with the existing one: identical (Review Focus 1).
- [ ] **Step 5: Commit only these two files** — `cd ~/fabm-planktom && git add tools/make_initial_state.py tools/make_coastal_fraction_etopo.py && git commit -m "Initial state and coastal fraction on curvilinear prepared grids"`

### Task 9: Build, check and run on real data

**Files:**
- Modify: `scripts/steady_age_check.py` (`prepared_age` averages the 12 monthly operators when `n_matrices == 12`; uses `365.25 × 86400` directly so it does not need pyocim for this path)
- Create: `docs/validation/access-esm15-otmb.md`

- [ ] **Step 1:** `python scripts/access_otmb/climatology.py RAW CLIM --years Y0 Y1`, then `build.jl CLIM OTMB`, then `fabm-tmm convert-access OTMB CLIM prepared/access_esm15_picontrol_dt<dt> --merra2 ...`. Expected: logged dt, the surface row error per month, and no errors.
- [ ] **Step 2:** `fabm-tmm check prepared/access_esm15_picontrol_dt<dt>`. Expected: conservation within the tolerance OCIM2 meets.
- [ ] **Step 3:** Steady ideal age with `prepared_age`. Expected: global-mean age of the right order (several hundred years) and an old North Pacific. Record the numbers and a zonal-mean figure in `docs/validation/access-esm15-otmb.md`, with Pasquier et al.'s ACCESS age as a qualitative reference.
- [ ] **Step 4:** Make `PlankTOM_INIT_ACCESS.nc` and `PlankTOM_BATHY_ACCESS.nc` with the Task 8 tools.
- [ ] **Step 5:** On HALI, run PlankTOM for **2 model years** with `transport: cpp` (config copied from the OCIM2 one with paths changed, no `virtual_flux`). Record seconds per model year. **Ask the user before anything longer.**
- [ ] **Step 6: Commit** — `git add scripts/steady_age_check.py docs/validation/access-esm15-otmb.md && git commit -m "Validate the ACCESS-ESM1-5 OTMB circulation"`

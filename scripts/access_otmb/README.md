# ACCESS-ESM1-5 piControl circulation from OTMB

Builds a monthly transport-matrix circulation from CMIP6 ACCESS-ESM1-5 `piControl` (`r1i1p1f1`, `gn`)
with [OceanTransportMatrixBuilder.jl](https://github.com/TMIP-code/OceanTransportMatrixBuilder.jl) 0.8.3.
Keep the data outside the repository. Run from the repository root, with `fabm-tmm` installed (or `PYTHONPATH=src`).

1. Fetch the CMIP6 files (umo, vmo, mlotst, thetao, so, siconc, sfcWind, rsds, rsus, volcello, areacello):

       python scripts/access_otmb/fetch.py ~/data/access_esm15 --list            # suggests --years
       python scripts/access_otmb/fetch.py ~/data/access_esm15 --years 1071 1100

2. Monthly climatologies (`transport_MM.nc`, `forcing_clim.nc`, and copies of `volcello.nc`, `areacello.nc`):

       python scripts/access_otmb/climatology.py ~/data/access_esm15 ~/data/access_esm15_clim --years 1071 1100

3. The 12 OTMB matrices `T_MM.nc` (ρ = 1035 kg m⁻³, κH = 500, κVML = 0.1, κVdeep = 1e-5 m² s⁻¹, upwind).
   Each month asserts that tracer mass is conserved column by column (vol' T = 0) and logs the size of
   the surface freshwater divergence T·1, which stays in the matrix:

       julia --project=scripts/access_otmb -e 'using Pkg; Pkg.instantiate()'
       julia --project=scripts/access_otmb scripts/access_otmb/build.jl ~/data/access_esm15_clim ~/data/access_esm15_otmb

   Check that OTMB's wet cells are the cells where `volcello` is finite and positive:

       python scripts/access_otmb/check_wetmask.py ~/data/access_esm15_otmb ~/data/access_esm15_clim

4. The prepared circulation:

       fabm-tmm convert-access ~/data/access_esm15_otmb ~/data/access_esm15_clim prepared/access_esm15_picontrol_dt<dt> --merra2 MERRA2_DIR

   `convert-access` peaks at about 25 GB of memory for ACCESS-ESM1-5 (`Ai` is 1.36 GB per month): fine on a 38 GB
   Mac or on HALI. It chooses dt and logs it only at the end, so the output name `dt<dt>` comes from that log
   line (or pass `--dt` to fix it in advance).

5. Check it:

       fabm-tmm check prepared/access_esm15_picontrol_dt<dt>

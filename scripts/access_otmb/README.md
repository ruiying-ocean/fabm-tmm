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
   Each month asserts that tracer mass is conserved column by column (vol' T = 0):

       julia --project=scripts/access_otmb -e 'using Pkg; Pkg.instantiate()'
       julia --project=scripts/access_otmb scripts/access_otmb/build.jl ~/data/access_esm15_clim ~/data/access_esm15_otmb

   Check that OTMB's wet cells are the cells where `volcello` is finite and positive:

       python -c 'import sys, numpy as np, xarray as xr; from fabmtmm.convert_access import read_T, otmb_order
       _, L, (nx, ny, nz) = read_T(sys.argv[1] + "/T_01.nc"); otmb_order(L, nx, ny, nz)
       v = xr.open_dataset(sys.argv[2] + "/volcello.nc").volcello.values; w = np.zeros(v.size, bool); w[L - 1] = True
       assert (w.reshape(v.shape) == (np.isfinite(v) & (v > 0))).all()' ~/data/access_esm15_otmb ~/data/access_esm15_clim

4. The prepared circulation:

       fabm-tmm convert-access ~/data/access_esm15_otmb ~/data/access_esm15_clim prepared/access_esm15_picontrol_dt<dt> --merra2 MERRA2_DIR

5. Check it:

       fabm-tmm check prepared/access_esm15_picontrol_dt<dt>

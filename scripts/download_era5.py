"""Download ERA5 monthly means 1991-2020 (one file per variable) into OUTDIR. Needs ~/.cdsapirc. Re-runnable."""

import sys
from pathlib import Path

import cdsapi

outdir = Path(sys.argv[1]).expanduser()
outdir.mkdir(parents=True, exist_ok=True)
client = cdsapi.Client()
for variable in ("10m_wind_speed", "sea_ice_cover", "surface_net_solar_radiation"):
    target = outdir / f"{variable}.nc"
    if target.exists():
        continue
    print("requesting", variable, flush=True)
    client.retrieve(
        "reanalysis-era5-single-levels-monthly-means",
        {
            "product_type": "monthly_averaged_reanalysis",
            "variable": [variable],
            "year": [str(y) for y in range(1991, 2021)],
            "month": [f"{m:02d}" for m in range(1, 13)],
            "time": "00:00",
            "grid": [0.5, 0.5],
            "data_format": "netcdf",
            "download_format": "unarchived",
        },
        str(target) + ".part",
    )
    Path(str(target) + ".part").rename(target)
    print("done", target, flush=True)

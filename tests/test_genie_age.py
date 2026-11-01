"""scripts/genie_age.py on a tiny cGENIE run: two layers on a 2 x 3 grid with one land column."""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from genie_age import YEAR, compare, drift, main  # noqa: E402


def make_run(run):
    """Age 10 years at the surface and 100 below 2000 m, equal volumes; cGENIE drifts 1 year per century."""
    lat, lon, zt = [-30., 30.], [0., 120., 240.], [10., 3000.]
    age = np.array([10., 100.])[:, None, None] * np.ones((2, 2, 3))
    age[:, 0, 0] = np.nan
    (run / "biogem").mkdir(parents=True)
    xr.Dataset({"ocn_colr": (("zt", "lat", "lon"), age)}, coords={"lat": lat, "lon": lon}
               ).to_netcdf(run / "biogem/_restart.nc")
    xr.Dataset({"phys_ocn_V": (("time", "zt", "lat", "lon"), (age * 0 + 1)[None])},
               coords={"zt": zt, "lat": lat, "lon": lon}).to_netcdf(run / "biogem/fields_biogem_3d.nc")
    np.savetxt(run / "biogem/biogem_series_misc_col_age.res", np.c_[np.arange(1000.), 50 + 0.01 * np.arange(1000.)])
    return age


def test_init_then_compare(tmp_path):
    age = make_run(tmp_path / "run")
    main(["init", str(tmp_path / "run"), str(tmp_path / "init.nc")])
    with xr.open_dataset(tmp_path / "init.nc") as ds:
        np.testing.assert_allclose(ds.age_age_of_water.values, age * YEAR)
        restart = ds.load().assign_attrs(time_years=0.0)
    restart.to_netcdf(tmp_path / "same.nc")
    assert compare(tmp_path / "run", tmp_path / "same.nc")[0]["whole ocean"]["rms"] == 0
    restart.age_age_of_water.values[1] -= YEAR  # deep water one year younger
    restart.to_netcdf(tmp_path / "younger.nc")
    s = compare(tmp_path / "run", tmp_path / "younger.nc")[0]
    assert np.isclose(s["whole ocean"]["bias"], -.5) and np.isclose(s["whole ocean"]["rms"], np.sqrt(.5))
    assert s["surface"]["rms"] == 0 and np.isclose(s["below 2000 m"]["bias"], -1)


def test_drift(tmp_path):
    age = make_run(tmp_path / "run")
    years = np.arange(50., 1000., 100.)  # centres of 100-year means
    field = (age[None] + .02 * years[:, None, None, None]) * YEAR
    xr.Dataset({"age_age_of_water": (("time", "z", "lat", "lon"), field)},
               coords={"time": ("time", years * YEAR, {"units": "days since 0001-01-01"})}
               ).to_netcdf(tmp_path / "means.nc")
    result = drift(tmp_path / "run", tmp_path / "means.nc", 500)
    assert np.isclose(result["FABM"][3], 2) and np.isclose(result["cGENIE"][3], 1)

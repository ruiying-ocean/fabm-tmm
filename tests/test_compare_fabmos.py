"""scripts/compare_fabmos.py on two tiny files laid out as fabm-tmm (float32 means, lat/lon) and fabmos (float64, y/x) write them."""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_fabmos import main  # noqa: E402

LOG = "INFO:root:  total carbon: {:.15e} mmol m-3 m3 (mean total carbon: 1.0 mmol m-3)\n"


def write(tmp_path, scale=1.0, dry_in_new=(0, 2, 3), end_total=2.0):
    x = np.random.default_rng(0).uniform(1, 2, (1, 2, 3, 4))
    x[(0,) + (0, 2, 3)] = np.nan  # dry in both
    new = (x * scale).astype(np.float32)
    new[(0,) + dry_in_new] = np.nan
    xr.Dataset({"dic_c": (("time", "z", "lat", "lon"), new)}).to_netcdf(tmp_path / "new.nc")
    xr.Dataset({"dic_c": (("time", "z", "y", "x"), x)}).to_netcdf(tmp_path / "ref.nc")
    (tmp_path / "new.log").write_text(LOG.format(1.0) + LOG.format(end_total))
    (tmp_path / "ref.log").write_text(LOG.format(1.0) + LOG.format(2.0))
    return [str(tmp_path / f) for f in ("new.nc", "ref.nc")] + ["--logs"] + [str(tmp_path / f) for f in ("new.log", "ref.log")]


def test_float32_rounding_passes_and_real_differences_fail(tmp_path):
    assert main(write(tmp_path)) == 0  # float32 rounding is within the float32 tolerance
    assert main(write(tmp_path, scale=1 + 1e-6)) == 1
    assert main(write(tmp_path, dry_in_new=(1, 0, 0))) == 1  # wet points differ
    assert main(write(tmp_path, end_total=2.0 * (1 + 1e-7))) == 1  # totals differ

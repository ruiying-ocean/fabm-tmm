"""Runs of fabm-tmm on the real OCIM2 and UVic circulations (needs the prepared directories; FABMTMM_DATA_TESTS=1)."""
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from fabmtmm.prepared import check_prepared, read_prepared
from fabmtmm.output import read_restart
from fabmtmm.petscio import read_mat
from test_run import cli

ROOT = Path(__file__).parent.parent
OCIM2 = ROOT / "prepared/ocim2_ctl_he_dt28800"
UVIC = ROOT / "prepared/uvic_dt28800"
pytestmark = pytest.mark.data


def need(path):
    if not path.exists():
        pytest.skip(f"{path} is missing: make it with fabm-tmm convert-ocim / convert-khatiwala (see the plan)")


def dye_run(mpiexec, tmp_path, prepared, extra=""):
    """One year on 4 ranks from a dye patch (1 in the Pacific columns within 20 degrees of the equator, 0 elsewhere).
    Returns the relative content drift and the negative mass that the first transport step makes (what repair undoes)."""
    p = read_prepared(prepared)
    g = p.grid
    lon, lat = g.lon[g.column_i], g.lat[g.column_j]
    c0 = ((lon % 360 > 160) & (lon % 360 < 260) & (np.abs(lat) < 20)).astype(float)
    xr.Dataset({"tracer_c": (("z", "lat", "lon"), g.from_points(c0))}).to_netcdf(tmp_path / "initial.nc")
    shutil.copy(Path(__file__).parent / "data/passive.yaml", tmp_path / "passive.yaml")
    (tmp_path / "run.yaml").write_text(
        f"circulation: {prepared}\nfabm_yaml: passive.yaml\ninitial_state: initial.nc\n{extra}")
    t = time.time()
    cli(mpiexec, 4, "run", tmp_path / "run.yaml", tmp_path / "out.nc", "--years", 1, "--save-restart", tmp_path / "r.nc")
    seconds = time.time() - t
    _, interior, _ = read_restart(tmp_path / "r.nc", p)
    c1 = interior["tracer_c"]
    drift = abs((g.volume * c1).sum() / (g.volume * c0).sum() - 1)
    names = ["Ae", "Ai"] if p.n_matrices == 1 else ["Ae_00", "Ai_00"]
    Ae, Ai = (read_mat(p.path / n) for n in names)
    first = Ai @ (Ae @ c0)
    neg = (g.volume * np.minimum(first, 0)).sum() / (g.volume * c0).sum()
    print(f"\n{prepared.name}: 1 year on 4 ranks took {seconds:.0f} s; content drift {drift:.2e}; first step makes "
          f"{-neg:.2e} of the content as negative mass (min {first.min():.2e}); final min {c1.min():.2e}", file=sys.stderr)
    assert np.nanmin(c1) >= 0, f"the run's final state has negative values ({np.nanmin(c1):.2e}): repair did not run"
    assert neg < 0, "no undershoot in the first step: the repair was not exercised"
    return drift


def test_passive_ocim2_one_year(mpiexec, tmp_path):
    need(OCIM2)
    assert check_prepared(OCIM2)["Ae_mass"] < 1e-13
    assert dye_run(mpiexec, tmp_path, OCIM2) < 1e-11


def test_passive_uvic_one_year(mpiexec, tmp_path):
    need(UVIC)
    assert check_prepared(UVIC)["Ae_mass"] < 1e-9
    assert dye_run(mpiexec, tmp_path, UVIC, "virtual_flux: forcing.nc:pe\n") < 1e-9


def test_steady_age_matches_pyocim():
    need(OCIM2)
    sys.path.insert(0, str(ROOT / "scripts"))
    from steady_age_check import compare

    diff, oldest = compare(OCIM2)
    print(f"\nmax relative age difference {diff:.2e} (oldest {oldest:.0f} y)", file=sys.stderr)
    assert diff < 1e-6

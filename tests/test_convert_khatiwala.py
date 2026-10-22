import os
from pathlib import Path

import numpy as np
import pytest
import scipy.io
import scipy.sparse
import xarray as xr

from fabmtmm.convert_khatiwala import convert_khatiwala
from fabmtmm.prepared import check_prepared, read_prepared
from helpers import conservative_operator, toy_grid

UVIC = Path(os.environ.get("FABMTMM_UVIC", Path.home() / "fabmos/UVicOSUpicdefault"))
YEAR = 365.25 * 86400


def toy_package(tmp_path, relax=0, **switches):
    """A package in MATLAB v5 format: arrays stored in MATLAB order (x, y, z, month), TMM wet order (z, y, x)."""
    g = toy_grid(); ny, nx = g.nwet.shape; nz = g.nz
    root = tmp_path / "pkg"
    for d in ("Matrix1/TMs", "Matrix1/Data", "GCM", "BiogeochemData"):
        (root / d).mkdir(parents=True)
    ideep = g.nwet
    wet3 = np.arange(nz)[:, None, None] < ideep
    jj, ii, kk = np.nonzero(np.moveaxis(wet3, 0, 2))  # prepared order
    tmm = np.lexsort((ii, jj, kk))  # prepared points sorted into TMM (z, y, x) order
    order = np.empty(g.npoint, dtype=int); order[tmm] = np.arange(g.npoint)  # TMM index of each prepared point
    full = lambda a: np.broadcast_to(a, (nz, ny, nx)).copy()
    dz3 = np.diff(g.z_interface)[:, None, None] * wet3
    da = np.ones((ny, nx))
    da[ideep > 0] = g.area
    savemat = lambda f, **kw: scipy.io.savemat(root / f, kw)
    savemat("grid.mat", x=g.lon[None], y=g.lat[None], dznom=np.diff(g.z_interface)[None], deltaT=[[28800.0]], ideep=ideep.T,
            dz=dz3.T, dv=(dz3 * da).T, da=full(da).T, bathy=ideep.T)
    savemat("config_data.mat", matrixPath="Matrix1", explicitMatrixFileBase="Matrix1/TMs/matrix_nocorrection",
            implicitMatrixFileBase="Matrix1/TMs/matrix_nocorrection",
            explicitAnnualMeanMatrixFile="Matrix1/TMs/matrix_nocorrection_annualmean",
            implicitAnnualMeanMatrixFile="Matrix1/TMs/matrix_nocorrection_annualmean",
            fixEmP=[[0]], rescaleForcing=[[0]], useAreaWeighting=np.zeros((0, 0)))
    savemat("Matrix1/Data/profile_data.mat", Ir_pre=(order + 1.0)[None])
    inv = np.argsort(order)  # prepared -> TMM order
    Aexp = (conservative_operator(g, 0) / YEAR)[inv][:, inv]
    I = scipy.sparse.identity(g.npoint, format="csc")
    for m in range(12):
        savemat(f"Matrix1/TMs/matrix_nocorrection_{m + 1:02d}.mat", Aexp=scipy.sparse.csc_matrix(Aexp), Aimp=I)
    savemat("Matrix1/TMs/matrix_nocorrection_annualmean.mat", Aexpms=scipy.sparse.csc_matrix(Aexp), Aimpms=I)
    rng = np.random.default_rng(1)
    t3 = lambda: rng.uniform(1, 30, (12, nz, ny, nx)).transpose(3, 2, 1, 0)
    t2 = lambda: rng.uniform(0, 1e-8, (12, ny, nx)).transpose(2, 1, 0)
    savemat("GCM/Theta_gcm.mat", Tgcm=t3())
    savemat("GCM/Salt_gcm.mat", Sgcm=t3() + 5)
    savemat("GCM/FreshWaterForcing_gcm.mat", EmPgcm=t2() if not relax else np.zeros((0, 0)),
            saltRelaxTimegcm=[[relax]] if relax else np.zeros((0, 0)),
            Srelaxgcm=(rng.uniform(30, 36, (12, ny, nx)).transpose(2, 1, 0) if relax else np.zeros((0, 0))))
    savemat("BiogeochemData/wind_speed.mat", windspeed=t2())
    savemat("BiogeochemData/ice_fraction.mat", Fice=t2())
    savemat("BiogeochemData/MEDUSA_input_data.mat", qsr=t2())
    if switches:  # overwrite config entries
        cfg = scipy.io.loadmat(root / "config_data.mat")
        cfg.update({k: [[v]] for k, v in switches.items()})
        scipy.io.savemat(root / "config_data.mat", {k: v for k, v in cfg.items() if not k.startswith("__")})
    return root


@pytest.mark.parametrize("switch", ["fixEmP", "useAreaWeighting", "rescaleForcing"])
def test_refuses_unsupported_switches(tmp_path, switch):
    pkg = toy_package(tmp_path, **{switch: 1})
    with pytest.raises(ValueError, match=switch):
        convert_khatiwala(pkg, tmp_path / "out")


def test_step_not_multiple_of_online_step(tmp_path):
    with pytest.raises(ValueError, match="multiple"):
        convert_khatiwala(toy_package(tmp_path), tmp_path / "out", dt=10000.0)


@pytest.mark.parametrize("relax,periodic", [(0, True), (0, False), (86400.0 * 30, True)])
def test_toy_conserves_and_pe_mean_zero(tmp_path, relax, periodic):
    convert_khatiwala(toy_package(tmp_path, relax=relax), tmp_path / "out", dt=57600.0, periodic=periodic)
    assert check_prepared(tmp_path / "out")["Ae_mass"] < 1e-13
    f = xr.open_dataset(tmp_path / "out/forcing.nc"); g = read_prepared(tmp_path / "out").grid
    assert abs((g.to_columns(f.pe.mean("time").values) * g.area).sum()) < 1e-12 * g.area.sum()
    assert np.isnan(f.temperature.values[:, 0, 0, 0]).all() and not np.isnan(f.temperature.values[:, 0, 1, 1]).any()


def test_toy_ordering_and_values(tmp_path):
    pkg = toy_package(tmp_path)
    convert_khatiwala(pkg, tmp_path / "out", dt=28800.0)
    g = read_prepared(tmp_path / "out").grid; t = toy_grid()
    assert (g.dz == t.dz).all() and (g.volume == t.volume).all() and (g.area == t.area).all()
    T = scipy.io.loadmat(pkg / "GCM/Theta_gcm.mat")["Tgcm"]  # (x, y, z, month)
    f = xr.open_dataset(tmp_path / "out/forcing.nc")
    assert f.temperature.values[3, 2, 1, 1] == T[1, 1, 2, 3]


@pytest.mark.data
def test_uvic(tmp_path):
    convert_khatiwala(UVIC, tmp_path, 28800.0)
    p = read_prepared(tmp_path); assert p.grid.npoint == 87307 and p.n_matrices == 12
    assert check_prepared(tmp_path)["Ae_mass"] < 1e-9

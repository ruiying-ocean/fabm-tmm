import os
from pathlib import Path

import numpy as np
import pytest
import scipy.io
import scipy.sparse
import scipy.sparse.linalg
import xarray as xr

from fabmtmm.convert_khatiwala import convert_khatiwala
from fabmtmm.prepared import check_prepared, read_prepared
from helpers import conservative_operator, toy_grid

UVIC = Path(os.environ.get("FABMTMM_UVIC", Path.home() / "fabmos/UVicOSUpicdefault"))
YEAR = 365.25 * 86400


def toy_aimp(g):
    """Non-symmetric, volume-conserving implicit step in prepared order."""
    TR = conservative_operator(g, 1)
    return (scipy.sparse.identity(g.npoint) + 0.2 / abs(TR.diagonal()).max() * TR).tocsr()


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
    Aimp = scipy.sparse.csc_matrix(toy_aimp(g)[inv][:, inv])
    for m in range(12):
        savemat(f"Matrix1/TMs/matrix_nocorrection_{m + 1:02d}.mat", Aexp=scipy.sparse.csc_matrix(Aexp), Aimp=Aimp)
    savemat("Matrix1/TMs/matrix_nocorrection_annualmean.mat", Aexpms=scipy.sparse.csc_matrix(Aexp), Aimpms=Aimp)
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


@pytest.mark.parametrize("dt", [10000.0, 40000.0])
def test_step_not_multiple_of_online_step(tmp_path, dt):
    with pytest.raises(ValueError, match="multiple"):
        convert_khatiwala(toy_package(tmp_path), tmp_path / "out", dt=dt)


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
    chk = check_prepared(tmp_path)
    assert chk["Ae_mass"] < 1e-9 and chk["Ai_mass"] < 1e-12


@pytest.mark.parametrize("dt,periodic", [(28800.0, True), (57600.0, True), (86400.0, False)])
def test_toy_Ai_is_power_of_prepared_Aimp(tmp_path, dt, periodic):
    from fabmtmm.petscio import read_mat
    convert_khatiwala(toy_package(tmp_path), tmp_path / "out", dt=dt, periodic=periodic)
    expect = scipy.sparse.linalg.matrix_power(toy_aimp(toy_grid()), round(dt / 28800.0))
    got = read_mat(tmp_path / "out" / ("Ai_00" if periodic else "Ai"))
    assert abs(got - expect).max() < 1e-13
    Ae = read_mat(tmp_path / "out" / ("Ae_00" if periodic else "Ae"))  # mass check cannot see a column permutation
    g = toy_grid()
    assert abs(Ae - (scipy.sparse.identity(g.npoint) + dt / YEAR * conservative_operator(g, 0))).max() < 1e-13
    assert check_prepared(tmp_path / "out")["Ai_mass"] < 1e-13


@pytest.mark.parametrize("relax", [0, 86400.0 * 30])
def test_toy_pe_hand_calculation(tmp_path, relax):
    pkg = toy_package(tmp_path, relax=relax)
    convert_khatiwala(pkg, tmp_path / "out", dt=28800.0)
    f = xr.open_dataset(tmp_path / "out/forcing.nc"); g = toy_grid(); wet = g.nwet > 0
    if relax:
        S0 = scipy.io.loadmat(pkg / "GCM/Salt_gcm.mat")["Sgcm"].transpose(3, 2, 1, 0)[:, 0]
        Sr = scipy.io.loadmat(pkg / "GCM/FreshWaterForcing_gcm.mat")["Srelaxgcm"].transpose(2, 1, 0)
        raw = (1 - Sr / S0) * 10.0 / relax  # top layer is 10 m thick
    else:
        raw = -scipy.io.loadmat(pkg / "GCM/FreshWaterForcing_gcm.mat")["EmPgcm"].transpose(2, 1, 0)
    area = np.zeros(wet.shape); area[wet] = g.area
    expect = raw - (raw.mean(0) * area).sum() / area.sum()
    assert np.allclose(f.pe.values[:, wet], expect[:, wet], rtol=1e-12, atol=1e-20)


def test_genie_input_file_and_year_length(tmp_path):
    pkg = toy_package(tmp_path)
    bgc = pkg / "BiogeochemData"
    qsr = scipy.io.loadmat(bgc / "MEDUSA_input_data.mat")["qsr"]  # (x, y, month)
    (bgc / "MEDUSA_input_data.mat").rename(bgc / "GENIEX_input_data.mat")  # as GENIE packages name it
    convert_khatiwala(pkg, tmp_path / "out", dt=28800.0, year_days=365.25)
    assert read_prepared(tmp_path / "out").year_days == 365.25
    with xr.open_dataset(tmp_path / "out/forcing.nc") as f:
        assert f.shortwave.attrs["source"].startswith("BiogeochemData/GENIEX_input_data.mat")
        assert f.shortwave.values[3, 2, 1] == qsr[1, 2, 3]

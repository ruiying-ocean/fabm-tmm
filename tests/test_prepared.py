import numpy as np
from pathlib import Path
import scipy.sparse
import xarray as xr
from helpers import conservative_operator, toy_grid

from fabmtmm.petscio import read_mat
from fabmtmm.prepared import check_prepared, read_prepared, write_prepared


def test_point_order_is_columns_surface_first():
    g = toy_grid()
    assert g.column_start.tolist() == list(np.cumsum([0] + g.column_length.tolist()[:-1]))
    assert (g.point_k[g.column_start] == 0).all()
    assert {1, 4} <= set(g.column_length.tolist()) and g.ncol == 7
    f = np.random.default_rng(0).random((g.nz,) + g.nwet.shape)
    back = g.from_points(g.to_points(f))
    assert np.array_equal(g.to_points(back), g.to_points(f)) and np.isnan(back).sum() == f.size - g.npoint
    assert np.allclose(g.depth[g.column_start], g.dz[g.column_start] / 2)
    assert np.allclose(g.bottom_depth, g.z_interface[g.column_length])
    assert np.array_equal(g.to_columns(g.from_columns(g.area)), g.area)


def test_conservative_operator():
    g = toy_grid()
    TR = conservative_operator(g, 1)
    assert abs(g.volume @ TR).max() < 1e-9 * abs(TR).max() * g.volume.max()
    assert abs(TR @ np.ones(g.npoint)).max() < 1e-9
    assert 1 <= abs(TR.diagonal()).min() and abs(TR.diagonal()).max() <= 100


def test_roundtrip_steady_and_periodic(tmp_path):
    g = toy_grid()
    for n in (1, 12):
        d = tmp_path / str(n)
        mats = [scipy.sparse.eye(g.npoint, format="csr") + 1e-3 * conservative_operator(g, m) for m in range(n)]
        forcing = xr.Dataset({"x": (("lat",), g.lat)})
        write_prepared(d, g, mats, mats, 28800.0, "toy", forcing)
        c = read_prepared(d)
        assert (c.dt, c.n_matrices, c.source) == (28800.0, n, "toy")
        assert np.array_equal(c.grid.dz, g.dz) and np.array_equal(c.grid.nwet, g.nwet)
        o = c.tmm_options()
        assert "-use_profiles" in o and o["-use_profiles"] is None
        assert o["-me"].startswith(str(d.resolve()))
        assert (d / "forcing.nc").exists()
        if n == 1:
            assert "-periodic_matrix" not in o and (read_mat(d / "Ae") != mats[0]).nnz == 0
        else:
            assert (Path(o["-me"] + "_11")).exists() and (read_mat(d / "Ae_11") != mats[11]).nnz == 0
            t = np.fromfile(d / "periodic_times.bin", ">f8")
            assert np.allclose(t, (30 * np.arange(12) + 15) / 360)
        r = check_prepared(d)
        assert r["profiles_ok"] == 1.0 and r["Ae_mass"] < 1e-12 and r["Ai_mass"] < 1e-12


def test_check_detects_broken_matrix(tmp_path):
    g = toy_grid(); I = scipy.sparse.eye(g.npoint, format="csr")
    write_prepared(tmp_path, g, [I], [I], 28800.0, "toy", None)
    assert check_prepared(tmp_path)["Ae_mass"] == 0.0
    bad = (I + scipy.sparse.coo_array(([0.5], ([0], [1])), shape=I.shape)).tocsr()
    write_prepared(tmp_path, g, [bad], [I], 28800.0, "toy", None)
    assert check_prepared(tmp_path)["Ae_mass"] > 1e-3

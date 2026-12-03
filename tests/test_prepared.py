import numpy as np
import pytest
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
        assert (d / "forcing.nc").exists()
        if n == 1:
            assert not (d / "Ae_00").exists() and (read_mat(d / "Ae") != mats[0]).nnz == 0
        else:
            assert (read_mat(d / "Ae_11") != mats[11]).nnz == 0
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


def test_year_length(tmp_path):
    g = toy_grid(); I = scipy.sparse.eye(g.npoint, format="csr")
    write_prepared(tmp_path / "a", g, [I], [I], 21600.0, "toy", None, year_days=365.25)
    assert read_prepared(tmp_path / "a").year_days == 365.25
    with xr.open_dataset(tmp_path / "a/grid.nc") as ds:
        assert ds.attrs["calendar"] == "julian"
    write_prepared(tmp_path / "b", g, [I], [I], 21600.0, "toy", None)
    with xr.open_dataset(tmp_path / "b/grid.nc") as ds:
        old = ds.load()
    assert old.attrs["calendar"] == "360_day"
    del old.attrs["year_length_days"]  # as written before year lengths were recorded
    old.to_netcdf(tmp_path / "b/grid.nc")
    assert read_prepared(tmp_path / "b").year_days == 360.0
    with pytest.raises(ValueError, match="year length"):
        write_prepared(tmp_path / "c", g, [I], [I], 21600.0, "toy", None, year_days=364.0)


def _write_toy(d, g):
    eye = [scipy.sparse.eye(g.npoint, format="csr")]
    write_prepared(d, g, eye, eye, 3600.0, "toy", None)


def test_geo_positions_round_trip(tmp_path):
    g = toy_grid()
    g.geolat = 10.0 * np.arange(12.0).reshape(3, 4)
    g.geolon = np.arange(12.0).reshape(3, 4)
    _write_toy(tmp_path, g)
    back = read_prepared(tmp_path).grid
    np.testing.assert_array_equal(back.geolat, g.geolat)
    np.testing.assert_array_equal(back.column_lat, g.geolat[g.nwet > 0])
    np.testing.assert_array_equal(back.column_lon, g.geolon[g.nwet > 0])


def test_old_grid_has_no_geo(tmp_path):
    _write_toy(tmp_path, toy_grid())
    back = read_prepared(tmp_path).grid
    assert back.geolat is None and back.geolon is None
    np.testing.assert_array_equal(back.column_lat, back.lat[np.nonzero(back.nwet > 0)[0]])
    np.testing.assert_array_equal(back.column_lon, back.lon[np.nonzero(back.nwet > 0)[1]])


def test_grid_written_as_float64(tmp_path):
    g = toy_grid()
    for n in ("area", "dz", "volume"):
        setattr(g, n, getattr(g, n).astype(np.float32))
    g.geolat = np.zeros((3, 4), np.float32)
    g.geolon = np.zeros((3, 4), np.float32)
    _write_toy(tmp_path, g)
    with xr.open_dataset(tmp_path / "grid.nc") as ds:
        assert {n: ds[n].dtype for n in ("area", "dz", "volume", "geolat", "geolon")} == {n: np.float64 for n in ("area", "dz", "volume", "geolat", "geolon")}

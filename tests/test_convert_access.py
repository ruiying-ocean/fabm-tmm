import netCDF4
import numpy as np
import pytest
import scipy.sparse

from fabmtmm.convert_access import otmb_order, pick_dt, read_T, surface_row_error
from fabmtmm.convert_ocim import ocim_step_matrices
from fabmtmm.petscio import read_mat

NX, NY, NZ = 3, 2, 4
DEPTHS = {(0, 0): 4, (1, 0): 2, (2, 0): 1, (0, 1): 3, (1, 1): 4, (2, 1): 2}  # (i, j) -> wet levels


def lwet():
    """OTMB order is column-major over (i, j, k): k slowest."""
    L = [i + NX * j + NX * NY * k for k in range(NZ) for j in range(NY) for i in range(NX) if k < DEPTHS[i, j]]
    return np.array(L, dtype=np.int64) + 1


def write_T(path, i, j, v, L, version="test"):
    """The T_MM.nc format written by scripts/access_otmb/build.jl (1-based COO triplets)."""
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("nnz", len(v))
        nc.createDimension("N", len(L))
        for name, data, dt in (("i", i, "i8"), ("j", j, "i8"), ("v", v, "f8")):
            nc.createVariable(name, dt, "nnz")[:] = data
        nc.createVariable("Lwet", "i8", "N")[:] = L
        nc.nx, nc.ny, nc.nz, nc.otmb_version = NX, NY, NZ, version


def prepared_columns():
    return np.repeat(np.arange(6), [DEPTHS[i, j] for j in range(NY) for i in range(NX)])


def test_otmb_order_matches_prepared_order():
    perm, nwet, k, j, i = otmb_order(lwet(), NX, NY, NZ)
    assert nwet.dtype == np.int32 and nwet.shape == (NY, NX)
    assert nwet.tolist() == [[4, 2, 1], [3, 4, 2]]
    expect = [(j_, i_, k_) for j_ in range(NY) for i_ in range(NX) for k_ in range(DEPTHS[i_, j_])]
    assert list(zip(j, i, k)) == expect


def test_otmb_order_rejects_column_with_gap():
    L = np.array([1, 1 + NX * NY * 2])  # wet at k=0 and k=2 only
    with pytest.raises(ValueError, match="contiguous"):
        otmb_order(L, NX, NY, NZ)


def conservative_T(n, v, rng, scale=1e-8):
    M = scipy.sparse.random_array((n, n), density=0.3, rng=rng).toarray() * scale
    np.fill_diagonal(M, 0)
    T = -M
    T[np.diag_indices(n)] = (v @ M) / v  # v @ T == 0
    return scipy.sparse.csr_array(T)


def test_converted_matrices_conserve():
    rng = np.random.default_rng(0)
    n = len(lwet())
    v = rng.uniform(1, 2, n)
    T = conservative_T(n, v, rng)
    assert abs(v @ T).max() < 1e-12
    perm, *_ = otmb_order(lwet(), NX, NY, NZ)
    Tp = T[perm][:, perm]
    Ae, Ai = ocim_step_matrices(-Tp * (365.25 * 86400), prepared_columns(), v[perm], 28800.0)
    vp = v[perm]
    assert np.allclose(vp @ Ae, vp) and np.allclose(vp @ Ai, vp)


def test_pick_dt_takes_largest_stable():
    TR = scipy.sparse.csr_array(np.array([[-1500.0, 1500.0], [1500.0, -1500.0]]))
    assert pick_dt([TR], np.array([0, 1]), np.ones(2)) == 14400.0


def test_pick_dt_raises_when_none_stable():
    TR = scipy.sparse.csr_array(np.array([[-1e5, 1e5], [1e5, -1e5]]))
    with pytest.raises(ValueError, match="dt"):
        pick_dt([TR], np.array([0, 1]), np.ones(2))


def test_surface_row_error_zero_for_row_conserving():
    T = scipy.sparse.csr_array(np.array([[-2.0, 2.0, 0], [1.0, -1.0, 0], [0, 3.0, -3.0]]))
    Ae = scipy.sparse.identity(3, format="csr") - 1e-3 * T
    mx, mean = surface_row_error(Ae, np.array([True, True, False]))
    assert (mx, mean) == pytest.approx((0.0, 0.0), abs=1e-14)
    assert type(mx) is float and type(mean) is float
    Ae = scipy.sparse.csr_array(np.diag([1.1, 1.0, 1.0, 0.7]))
    assert surface_row_error(Ae, np.array([True, True, True, False])) == pytest.approx((0.1, 0.1 / 3))


def test_read_T_roundtrip(tmp_path):
    L = lwet()
    n = len(L)
    i = np.array([1, 2, 2, 2], dtype=np.int64)
    j = np.array([1, 2, 1, 1], dtype=np.int64)  # duplicate (2, 1) summed
    v = np.array([1.0, 2.0, 0.5, 0.25])
    write_T(tmp_path / "T.nc", i, j, v, L)
    T, Lw, dims = read_T(tmp_path / "T.nc")
    assert T.shape == (n, n) and dims == (NX, NY, NZ) and (Lw == L).all()
    assert T[1, 0] == 0.75 and T[0, 0] == 1.0 and T[1, 1] == 2.0


def test_convert_access_end_to_end_synthetic(tmp_path, monkeypatch):
    import xarray as xr

    import fabmtmm.convert_access as ca
    from fabmtmm.prepared import check_prepared, read_prepared

    L = lwet()
    k, j, i = (L - 1) // (NX * NY), (L - 1) // NX % NY, (L - 1) % NX
    z = np.array([0.0, 10, 30, 70, 150])
    area = np.array([[1.0, 2, 3], [4, 5, 6]]) * 1e10
    volcello = np.zeros((NZ, NY, NX))
    volcello[k, j, i] = area[j, i] * np.diff(z)[k]
    volcello[-1][volcello[-1] == 0] = np.nan  # land is 0 or NaN in CMIP files
    rng = np.random.default_rng(1)
    otmb, clim = tmp_path / "otmb", tmp_path / "clim"
    otmb.mkdir(), clim.mkdir()
    Ts = [conservative_T(len(L), volcello[k, j, i], rng) for m in range(12)]
    for m, T in enumerate(Ts, 1):
        T = T.tocoo()
        write_T(otmb / f"T_{m:02d}.nc", T.row + 1, T.col + 1, T.data, L, version="0.9.9")
    lat = np.array([[-40.0, -41, -40], [20, 21, 22]])
    lon = np.array([[100.0, -140, -20], [100, -140, -20]])  # one row wraps through the dateline
    coords = {"latitude": (("j", "i"), lat), "longitude": (("j", "i"), lon)}
    # CMIP stores volcello and areacello as float32
    xr.Dataset({"volcello": (("lev", "j", "i"), volcello.astype(np.float32)), "lev_bnds": (("lev", "bnds"), np.c_[z[:-1], z[1:]])},
               coords=coords).to_netcdf(clim / "volcello.nc")
    xr.Dataset({"areacello": (("j", "i"), area.astype(np.float32))}, coords=coords).to_netcdf(clim / "areacello.nc")
    month = np.arange(12.0)
    wet3 = np.isfinite(volcello) & (volcello > 0)
    thetao = np.where(wet3, 10.0, 1e20) + month[:, None, None, None]  # fill values on land must not leak
    siconc = np.full((12, NY, NX), 50.0)
    siconc[:, 0, 0], siconc[:, 0, 1] = np.nan, 150.0
    la, lo = np.array([-67.5, -22.5, 22.5, 67.5]), np.arange(0.0, 360, 60)
    atm = lambda v: (("month", "lat", "lon"), np.broadcast_to(v[:, None, None], (12, 4, 6)).copy())
    xr.Dataset({
        "thetao": (("month", "lev", "j", "i"), thetao), "so": (("month", "lev", "j", "i"), thetao * 0 + 35.0),
        "siconc": (("month", "j", "i"), siconc),
        "sfcWind": atm(5 + month), "rsds": atm(200 + month), "rsus": atm(20 + 0 * month),
    }, coords={"month": np.arange(1, 13), "lat": la, "lon": lo},
       attrs={"source_id": "ACCESS-ESM1-5", "experiment_id": "piControl", "variant_label": "r1i1p1f1",
              "grid_label": "gn", "license": "CC BY 4.0", "climatology_years": "1071-1100"}).to_netcdf(clim / "forcing_clim.nc")
    monkeypatch.setattr(ca, "merra2_dust", lambda d, g: np.full((12,) + g.nwet.shape, 1e-11))

    ca.convert_access(otmb, clim, tmp_path / "out", tmp_path / "merra2")

    check = check_prepared(tmp_path / "out")
    assert check["Ae_mass"] < 1e-12 and check["Ai_mass"] < 1e-12 and check["profiles_ok"] == 1.0
    circ = read_prepared(tmp_path / "out")
    g = circ.grid
    assert circ.n_matrices == 12 and circ.year_days == 365.0 and circ.dt == 28800.0
    assert all(s in circ.source for s in ("ACCESS-ESM1-5", "piControl", "r1i1p1f1", "1071-1100", "0.9.9"))
    assert np.array_equal(g.geolat, lat) and np.array_equal(g.geolon, lon)
    assert np.allclose(g.lon, [100, 220, 340]) and (np.diff(g.lat) > 0).all()
    assert g.volume.dtype == g.dz.dtype == g.area.dtype == np.float64  # the C++ repair takes float64 volumes
    assert np.array_equal(g.z_interface, z) and np.allclose(g.dz, np.diff(z)[g.point_k])
    assert np.allclose(g.volume, g.dz * g.area[np.repeat(np.arange(g.ncol), g.column_length)])
    # mass checks hold for any order or sign (split_by_column resets the diagonal), so compare the matrices
    perm = otmb_order(L, NX, NY, NZ)[0]
    want = ocim_step_matrices(-Ts[0][perm][:, perm] * (365.25 * 86400), prepared_columns(), g.volume, 28800.0)
    for name, W in zip(("Ae_00", "Ai_00"), want):
        assert abs(read_mat(tmp_path / "out" / name) - W).max() < 1e-12 * abs(W).max()
    f = xr.load_dataset(tmp_path / "out" / "forcing.nc")
    units = {"wind_speed": "m s-1", "ice_area_fraction": "1", "shortwave": "W m-2", "dust_deposition_flux": "kg m-2 s-1"}
    assert {n: f[n].attrs["units"] for n in units} == units
    assert f.temperature.dims == ("time", "z", "lat", "lon") and f.salinity.dims == f.temperature.dims
    assert list(f.time.values) == list(range(1, 13))
    assert np.allclose(f.temperature.values[:, wet3], 10 + month[:, None]) and np.isnan(f.temperature.values[:, ~wet3]).all()
    assert np.allclose(f.shortwave.values, (180 + month)[:, None, None])
    assert np.allclose(f.wind_speed.values, (5 + month)[:, None, None])
    assert np.allclose(f.ice_area_fraction.values, [[0.0, 1, 0.5], [0.5, 0.5, 0.5]])
    assert np.allclose(f.dust_deposition_flux.values, 1e-11)

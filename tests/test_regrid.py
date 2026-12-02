import numpy as np

from fabmtmm.prepared import PreparedGrid
from fabmtmm.regrid import conservative, nearest_cell
from helpers import R_EARTH, toy_grid


def _cell_area(lat_e, lon_e):
    dsin = np.diff(np.sin(np.radians(lat_e)))
    return R_EARTH**2 * np.radians(np.diff(lon_e))[None, :] * np.abs(dsin)[:, None]


def target_integral(out, grid):
    wet = grid.nwet > 0
    return np.sum(out[wet] * grid.from_columns(grid.area)[wet])


def footprint_integral(src, grid):
    """Integral of the 5-degree source over the wet target cells (10-degree cells centred on the grid)."""
    lat_e = np.linspace(-90, 90, 37); lon_e = np.linspace(0, 360, 73)
    area = _cell_area(lat_e, lon_e)
    lat_c = (lat_e[:-1] + lat_e[1:]) / 2; lon_c = (lon_e[:-1] + lon_e[1:]) / 2
    j = np.abs(lat_c[:, None] - grid.lat[None, :]) < 5
    i = np.abs(lon_c[:, None] - grid.lon[None, :]) < 5
    inside = (j[:, :, None, None] & i[None, None, :, :]).transpose(1, 3, 0, 2)  # (ny, nx, ny_s, nx_s)
    return sum((src * area)[inside[a, b]].sum() for a, b in zip(*np.nonzero(grid.nwet > 0)))


def test_uniform_field_stays_uniform():
    g = toy_grid(); lat_e = np.linspace(-90, 90, 37); lon_e = np.linspace(0, 360, 73)
    out = conservative(np.full((36, 72), 3.0), lat_e, lon_e, g)
    assert np.allclose(out[g.nwet > 0], 3.0)


def test_area_integral_preserved_when_all_covered():
    g = toy_grid(); rng = np.random.default_rng(0); src = rng.random((36, 72))
    out = conservative(src, np.linspace(-90, 90, 37), np.linspace(0, 360, 73), g, fill=False)
    assert np.isclose(target_integral(out, g), footprint_integral(src, g), rtol=1e-12)


def test_descending_latitude_and_shifted_longitude():
    g = toy_grid(); src = np.random.default_rng(1).random((36, 72))
    lat_e = np.linspace(-90, 90, 37); lon_e = np.linspace(0, 360, 73)
    ref = conservative(src, lat_e, lon_e, g)
    flipped = conservative(src[::-1], lat_e[::-1], lon_e, g)
    rolled = conservative(np.roll(src, -10, axis=1), lat_e, lon_e + 50, g)  # starts at 50E, wraps past 360
    assert np.allclose(flipped, ref, equal_nan=True)
    assert np.allclose(rolled, ref, equal_nan=True)


def test_nan_source_is_ignored_and_fill_uses_nearest():
    g = toy_grid(); lat_e = np.linspace(-90, 90, 37); lon_e = np.linspace(0, 360, 73)
    src = np.full((36, 72), 2.0)
    src[:, :4] = np.nan  # lon 0-20: no data under the wet cells of the first two grid columns
    src[7, 5] = np.nan   # a single missing source cell must not bias its neighbours
    no_fill = conservative(src, lat_e, lon_e, g, fill=False)
    wet = g.nwet > 0
    assert np.isnan(no_fill[wet & (np.arange(4)[None, :] < 2)]).all()
    assert np.allclose(no_fill[wet & (np.arange(4)[None, :] >= 2)], 2.0)
    assert np.allclose(conservative(src, lat_e, lon_e, g)[wet], 2.0)
    assert np.isnan(conservative(src, lat_e, lon_e, g)[~wet]).all()


def test_add_public_forcing_climatology_and_units(tmp_path):
    import pandas as pd
    import scipy.sparse
    import xarray as xr

    from fabmtmm.forcing_ocim import add_public_forcing
    from fabmtmm.prepared import write_prepared

    g = toy_grid(); I = scipy.sparse.eye(g.npoint, format="csr")
    write_prepared(tmp_path / "p", g, [I], [I], 28800.0, "toy", xr.Dataset({"temperature": (("lat",), g.lat)}))
    (tmp_path / "era5").mkdir(); (tmp_path / "merra2").mkdir()
    time = pd.date_range("1990-01-16", "2021-12-16", freq="MS") + pd.Timedelta(days=15)  # years outside 1991-2020 differ
    month = time.month.values; out_of_range = (time.year < 1991) | (time.year > 2020)
    la = np.arange(90, -90.1, -0.5); lo = np.arange(0, 360, 0.5)
    def era5(var, base, nan_land=False):
        data = np.full((time.size, la.size, lo.size), 1.0) * (base + month - 1)[:, None, None]
        data[out_of_range] = 9999.0
        if nan_land:
            data[:, :, :10] = np.nan
        xr.Dataset({var: (("valid_time", "latitude", "longitude"), data)},
                   coords={"valid_time": time, "latitude": la, "longitude": lo}).to_netcdf(tmp_path / "era5" / f"{FILES[var]}.nc")
    FILES = {"si10": "10m_wind_speed", "siconc": "sea_ice_cover", "ssr": "surface_net_solar_radiation"}
    era5("si10", 5.0); era5("siconc", 0.1, nan_land=True); era5("ssr", 86400.0 * 100)
    mla = np.arange(-90, 90.1, 5.0); mlo = -180 + 2.5 * np.arange(144)
    for y in range(1990, 2022):
        for m in range(1, 13):
            v = 9999.0 if y in (1990, 2021) else m * 1e-12
            ds = xr.Dataset({n: (("time", "lat", "lon"), np.full((1, mla.size, mlo.size), v * (k + 1)))
                             for k, n in enumerate([f"DUDP00{k}" for k in range(1, 6)] + [f"DUWT00{k}" for k in range(1, 6)])},
                            coords={"time": pd.to_datetime([f"{y}-{m:02d}-01"]), "lat": mla, "lon": mlo})
            ds.to_netcdf(tmp_path / "merra2" / f"MERRA2_400.tavgM_2d_adg_Nx.{y}{m:02d}.nc4")
    add_public_forcing(tmp_path / "p", tmp_path / "era5", tmp_path / "merra2")
    f = xr.load_dataset(tmp_path / "p" / "forcing.nc"); wet = g.nwet > 0
    assert "temperature" in f
    assert f.sizes["time"] == 12
    assert np.allclose(f.wind_speed.values[:, wet], (5.0 + np.arange(12))[:, None])
    assert np.allclose(f.shortwave.values[:, wet], (100.0 + np.arange(12) / 86400)[:, None])  # J m-2 per day -> W m-2
    assert np.isnan(f.wind_speed.values[:, ~wet]).all()
    assert np.allclose(f.dust_deposition_flux.values[:, wet], (55e-12 * np.arange(1, 13))[:, None])  # 1+2+...+10 times m
    # land (NaN) in the source is missing, not zero ice: the half-land coastal cell keeps the ocean value
    assert np.allclose(f.ice_area_fraction.values[:, wet], np.minimum(0.1 + np.arange(12), 1.0)[:, None])
    assert f.wind_speed.attrs["license"] == "CC-BY 4.0" and "ERA5" in f.wind_speed.attrs["source"]


def test_climatology_rejects_missing_month():
    import pandas as pd
    import pytest
    import xarray as xr

    from fabmtmm.forcing_ocim import monthly_climatology

    time = pd.date_range("1991-01-01", "2020-12-01", freq="MS") + pd.Timedelta(days=14)
    da = xr.DataArray(np.ones((time.size, 2, 2)), dims=("valid_time", "latitude", "longitude"), coords={"valid_time": time})
    assert monthly_climatology(da).shape == (12, 2, 2)
    short = da.isel(valid_time=~((time.year == 2005) & (time.month == 7)))
    with pytest.raises(ValueError, match=r"TESTSRC.*\{7: 29\}"):
        monthly_climatology(short, source="TESTSRC")


def curvi_grid(dry=((2, 3), (5, 10), (8, 20))):
    """1-degree target over lat 0-10, lon 0-30 whose true latitudes are tilted along i, with a few dry cells."""
    lat = np.arange(0.5, 10); lon = np.arange(0.5, 30)
    geolon, geolat = np.meshgrid(lon, lat)
    geolat = geolat + 0.3 * np.arange(30)[None, :] / 10
    nwet = np.ones((10, 30), dtype=np.int32)
    for d in dry:
        nwet[d] = 0
    area = np.ones((nwet > 0).sum()); dz = np.ones(nwet[nwet > 0].sum())
    return PreparedGrid(lon, lat, np.array([0.0, 1.0]), nwet, area, dz, dz, geolon, geolat)


Q_LAT = np.linspace(0, 10, 41); Q_LON = np.linspace(0, 30, 121)


def test_curvilinear_constant_is_preserved():
    g = curvi_grid()
    out = conservative(np.full((2, 40, 120), 5.0), Q_LAT, Q_LON, g)
    assert np.allclose(out[:, g.nwet > 0], 5.0)
    assert np.isnan(out[:, g.nwet == 0]).all()


def test_curvilinear_land_only_values_stay_on_land():
    g = curvi_grid()
    j, i = np.nonzero(g.nwet == 0)
    cell = nearest_cell(*np.meshgrid((Q_LAT[1:] + Q_LAT[:-1]) / 2, (Q_LON[1:] + Q_LON[:-1]) / 2, indexing="ij"), g.geolat, g.geolon)
    src = np.where(np.isin(cell, j * 30 + i), 100.0, 0.0)
    out = conservative(src, Q_LAT, Q_LON, g, fill=False)
    assert src.max() == 100.0 and np.nanmax(out[g.nwet > 0]) == 0.0


def test_curvilinear_ignores_longitude_convention_and_nan():
    g = curvi_grid(); src = np.random.default_rng(2).random((40, 120)); src[3:6, 10:20] = np.nan
    a = conservative(src, Q_LAT, Q_LON, g)
    np.testing.assert_allclose(a, conservative(src, Q_LAT, Q_LON - 360.0, g))
    assert np.isfinite(a[g.nwet > 0]).all()


def test_fill_uses_true_positions():
    g = curvi_grid(dry=())
    g.geolon[0, 0] = 29.5  # truly next to the last column, though nominally at lon 0.5
    src = np.full((40, 120), np.nan)
    src[:, 100:] = 1.0; src[:, 20:30] = 2.0  # lon 5-7.5 holds 2, lon 25-30 holds 1
    src[0:4, :] = np.nan  # nothing under cell (0, 0)
    out = conservative(src, Q_LAT, Q_LON, g)
    assert out[0, 0] == 1.0  # nominal nearest data would be 2.0


def test_regular_grid_unchanged():
    """Pre-change separable formula, and dense nearest-wet fill, inlined as the reference."""
    from fabmtmm.regrid import _overlap, edges_from_centres
    g = toy_grid(); assert g.geolat is None
    lat_s = np.linspace(-90, 90, 37); lon_s = np.linspace(0, 360, 73)
    src = np.random.default_rng(3).random((2, 36, 72)); src[:, 8:12, 3:9] = np.nan; src[:, :, :4] = np.nan
    wlat = _overlap(np.sin(np.radians(edges_from_centres(g.lat, -90, 90))), np.sin(np.radians(lat_s)))
    wlon = sum(_overlap(edges_from_centres(g.lon), lon_s + s, ) for s in (-360.0, 0.0, 360.0))
    fin = np.isfinite(src)
    with np.errstate(invalid="ignore", divide="ignore"):
        ref = (wlat @ np.where(fin, src, 0.0) @ wlon.T) / (wlat @ fin.astype(float) @ wlon.T)
    wet = g.nwet > 0
    ref = np.where(wet, ref, np.nan)
    np.testing.assert_array_equal(conservative(src, lat_s, lon_s, g, fill=False), ref)
    assert np.isnan(ref[:, wet]).any()  # the fill is exercised
    lat2, lon2 = np.meshgrid(np.radians(g.lat), np.radians(g.lon), indexing="ij")
    xyz = np.stack([np.cos(lat2) * np.cos(lon2), np.cos(lat2) * np.sin(lon2), np.sin(lat2)], -1)
    for o in ref:
        have = wet & np.isfinite(o); need = wet & ~have
        d = np.linalg.norm(xyz[need][:, None] - xyz[have][None], axis=-1)
        o[need] = o[have][d.argmin(1)]
    np.testing.assert_array_equal(conservative(src, lat_s, lon_s, g), ref)


def test_curvilinear_wrapped_source_edges():
    g = curvi_grid(); src = np.random.default_rng(4).random((40, 120))
    lon_w = (Q_LON + 180) % 360 - 180 + 150  # edges 150..180 then wrap to -180..
    lon_w = np.where(lon_w > 180, lon_w - 360, lon_w)
    g.geolon[:] = (g.geolon + 150 + 180) % 360 - 180  # same target, shifted by 150 deg
    a = conservative(src, Q_LAT, Q_LON + 150, g)
    np.testing.assert_allclose(conservative(src, Q_LAT, lon_w, g), a)

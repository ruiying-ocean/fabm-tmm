import numpy as np
import pytest
import xarray as xr

from fabmtmm.inputs import InputField, monthly_weights, parse_input_spec
from helpers import serial_columns, toy_grid

G = toy_grid()
COLS = serial_columns(G)


def write(tmp_path, name, var, dims, data):
    path = tmp_path / name
    xr.Dataset({var: (dims, data)}).to_netcdf(path)
    return path


def test_weights_at_record_times_and_wraparound():
    assert monthly_weights(15 / 360) == (0, 1, 0.0)
    assert monthly_weights(0.0) == (11, 0, 0.5)
    assert monthly_weights(1 + 345 / 360) == (11, 0, 0.0)
    i0, i1, w1 = monthly_weights(30 / 360)
    assert (i0, i1) == (0, 1) and w1 == pytest.approx(0.5)


def test_constant_field(tmp_path):
    f3 = np.random.default_rng(0).uniform(size=(G.nz, len(G.lat), len(G.lon)))
    p = write(tmp_path, "c.nc", "temperature", ("z", "lat", "lon"), f3)
    fld = InputField.load(p, "temperature", G, COLS, "interior")
    assert np.array_equal(fld.at(0.3), G.to_points(f3))
    assert np.array_equal(fld.at(0.3), fld.at(0.9))
    f2 = f3[0]
    p = write(tmp_path, "h.nc", "ice", ("lat", "lon"), f2)
    assert InputField.load(p, "ice", G, COLS, "horizontal").at(0.0).shape == (G.ncol,)


def test_monthly_interpolation(tmp_path):
    rec = np.arange(12.0)[:, None, None, None] * np.ones((12, G.nz, len(G.lat), len(G.lon)))
    p = write(tmp_path, "m.nc", "t", ("time", "z", "lat", "lon"), rec)
    fld = InputField.load(p, "t", G, COLS, "interior")
    assert fld.at(15 / 360).shape == (G.npoint,)
    assert np.allclose(fld.at(30 / 360), 0.5)
    assert np.allclose(fld.at(0.0), 5.5)


def test_wrong_grid_names_file_and_variable(tmp_path):
    p = write(tmp_path, "bad.nc", "temperature", ("z", "lat", "lon"), np.zeros((G.nz + 1, len(G.lat), len(G.lon))))
    with pytest.raises(ValueError, match=r"bad\.nc.*temperature"):
        InputField.load(p, "temperature", G, COLS, "interior")


def test_missing_variable(tmp_path):
    p = write(tmp_path, "a.nc", "x", ("lat", "lon"), np.zeros((len(G.lat), len(G.lon))))
    with pytest.raises(KeyError, match=r"a\.nc"):
        InputField.load(p, "y", G, COLS, "horizontal")


def test_nan_at_wet_point(tmp_path):
    f = np.zeros((G.nz, len(G.lat), len(G.lon)))
    f[0, 1, 1] = np.nan  # wet (nwet=4 there)
    f[3, 0, 0] = np.nan  # dry, fine
    p = write(tmp_path, "n.nc", "t", ("z", "lat", "lon"), f)
    with pytest.raises(ValueError, match=r"n\.nc.*t.*1"):
        InputField.load(p, "t", G, COLS, "interior")
    f[0, 1, 1] = 0
    InputField.load(write(tmp_path, "n2.nc", "t", ("z", "lat", "lon"), f), "t", G, COLS, "interior")


def test_time_length_13_refused(tmp_path):
    p = write(tmp_path, "t13.nc", "t", ("time", "lat", "lon"), np.zeros((13, len(G.lat), len(G.lon))))
    with pytest.raises(ValueError, match=r"t13\.nc.*t"):
        InputField.load(p, "t", G, COLS, "horizontal")


def test_parse_input_spec(tmp_path):
    assert parse_input_spec(3, tmp_path) == 3.0 and isinstance(parse_input_spec(3, tmp_path), float)
    assert parse_input_spec("forcing.nc:temperature", tmp_path) == (tmp_path / "forcing.nc", "temperature")
    assert parse_input_spec("/a/b.nc:v", tmp_path) == (tmp_path.__class__("/a/b.nc"), "v")

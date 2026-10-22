from pathlib import Path

import numpy as np
import pytest
from helpers import serial_columns, toy_grid

from fabmtmm.biology import Biology
from fabmtmm.inputs import InputField

DATA = Path(__file__).parent / "data"


def test_vertical_movement_refused():
    b = Biology(DATA / "sinking.yaml", serial_columns(toy_grid()), {}, 3600.0)
    with pytest.raises(RuntimeError, match="vertical movement"):
        b.step([np.ones(toy_grid().npoint)], 0.0, 1)


def test_missing_dependency_listed():
    with pytest.raises(RuntimeError, match="surface_downwelling_photosynthetic_radiative_flux"):
        Biology(DATA / "npzd.yaml", serial_columns(toy_grid()), {"downwelling_photosynthetic_radiative_flux": 50.0}, 3600.0)


def test_step_leaves_c_unchanged_and_returns_increment():
    cols = serial_columns(toy_grid())
    b = Biology(DATA / "passive.yaml", cols, {}, 3600.0)
    c = [np.full(cols.npoint, 2.0)]
    d = b.step(c, 0.0, 2)
    assert np.all(c[0] == 2.0) and np.all(d[0] == 0.0)
    assert b.interior_names == ["tracer_c"] and b.bottom_names == []


def test_npzd_nitrogen_conserved_in_short_and_full_columns():
    g = toy_grid(); cols = serial_columns(g)
    b = Biology(DATA / "npzd.yaml", cols, {"downwelling_photosynthetic_radiative_flux": 50.0, "surface_downwelling_photosynthetic_radiative_flux": 200.0}, 3600.0)
    c = b.get_interior(); before = b.conserved_totals()[0][2]
    for _ in range(100):
        c = [x + d for x, d in zip(c, b.step(c, 0.0, 1))]; b.set_interior(c)
    assert abs(b.conserved_totals()[0][2] - before) < 1e-13 * abs(before)


def test_planktom_closed_column_of_one_layer(planktom_dir):
    # Constant inputs: temperature 15 C, salinity 35, wind 5 m/s, ice 0, shortwave 200 W m-2, air pressure 101325 Pa,
    # dust 1e-10 kg m-2 s-1, coastal sediment fraction 0.01 in the bottom layer only.
    g = toy_grid(); cols = serial_columns(g)
    coastal = cols.from_fabm_zeros()
    coastal[cols.bottom_index - 1, np.arange(cols.ncol)] = 0.01
    inputs = {"temperature": 15.0, "practical_salinity": 35.0, "wind_speed": 5.0, "ice_area_fraction": 0.0,
              "surface_downwelling_shortwave_flux": 200.0, "surface_air_pressure": 101325.0,
              "dust/dust_deposition_flux": 1e-10, "iron/coastal_sediment_fraction": InputField(cols.from_fabm(coastal))}
    b = Biology(planktom_dir / "testcases/fabm_tmm_closed.yaml", cols, inputs, 8 * 3600.0)
    names = [q[0] for q in b.conserved_totals()]
    before = {n: t for n, _, t, _ in b.conserved_totals()}
    sed0 = b.model.bottom_state.copy()
    c = b.get_interior()
    for i in range(10):
        c = [x + d for x, d in zip(c, b.step(c, i * 8 * 3600 / (360 * 86400), 1))]; b.set_interior(c)
    after = {n: t for n, _, t, _ in b.conserved_totals()}
    assert not np.array_equal(sed0, b.model.bottom_state)
    for n in names:
        if "phosph" in n or "silic" in n:
            assert abs(after[n] - before[n]) < 1e-12 * abs(before[n]), (n, after[n] / before[n] - 1)

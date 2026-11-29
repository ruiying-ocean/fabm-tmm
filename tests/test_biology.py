from pathlib import Path

import numpy as np
import pytest
import yaml
from helpers import serial_columns, toy_grid

from fabmtmm.biology import Biology
from fabmtmm.inputs import InputField

DATA = Path(__file__).parent / "data"


def test_sinking_moves_tracer_down_and_conserves_columns():
    g = toy_grid(); cols = serial_columns(g)
    d = Biology(DATA / "sinking.yaml", cols, {}, 86400.0).step([np.ones(g.npoint)], 0.0, 1)[0]  # 1 m d-1 for a day
    n = np.repeat(g.column_length, g.column_length)
    # upwind with c = 1: 1 m of tracer leaves every cell above the bottom and enters every cell below the surface
    assert np.allclose(d, ((g.point_k > 0).astype(float) - (g.point_k < n - 1)) / g.dz, rtol=1e-12, atol=0)
    assert np.allclose(cols.column_sums((d * g.dz)[None]), 0.0, atol=1e-12)


def test_sinking_beyond_one_cell_per_step_refused():
    b = Biology(DATA / "sinking.yaml", serial_columns(toy_grid()), {}, 20 * 86400.0)  # 20 m through a 10 m top cell
    with pytest.raises(RuntimeError, match="biology_substeps"):
        b.step([np.ones(toy_grid().npoint)], 0.0, 1)


def test_field_inputs_hold_values_before_the_first_step():
    # the run evaluates FABM for its totals before stepping; MOPS keeps the surface pH of each evaluation as the next
    # one's first guess, so one evaluation on placeholder zeros (salinity 0) poisons the run with NaN
    g = toy_grid(); cols = serial_columns(g)
    b = Biology(DATA / "npzd.yaml", cols, {"downwelling_photosynthetic_radiative_flux": InputField(np.full(g.npoint, 7.0)),
                                           "surface_downwelling_photosynthetic_radiative_flux": 200.0}, 3600.0)
    assert (cols.from_fabm(b.model.dependencies.find("downwelling_photosynthetic_radiative_flux").value) == 7.0).all()


def test_day_of_year_follows_the_circulation_year():
    b = Biology(DATA / "insolation.yaml", serial_columns(toy_grid()), {}, 3600.0, year_days=365.25)
    b.advance(2.25, 1)
    assert b.model.dependencies.find("number_of_days_since_start_of_the_year").value == 0.25 * 365.25


def test_burial_returns_evenly_the_year_after():
    g = toy_grid(); cols = serial_columns(g)
    dt = 30 * 86400.0
    b = Biology(DATA / "mops_burial.yaml", cols, {}, dt, redistribute={"det/burial": "runoff/source"})
    burial = b.model.horizontal_diagnostic_variables.find("det/burial")
    state = b.redistribution_state()
    target, year_sum = state["det_burial_redistributed"][0], state["det_burial_year_sum"][0]
    column = lambda name: cols.column_sums((b.get_interior()[b.interior_names.index(name)] * g.dz)[None])[0]
    buried = 0.0
    for i in range(12):
        det0 = column("det_c")
        b.advance(i / 12, 1)
        # sinking conserves the column, so det falls by the burial, in mmol P m-2 d-1
        assert np.allclose(column("det_c") - det0, -burial.value * dt / 86400, rtol=1e-10)
        buried += (burial.value * cols.area).sum() * dt
        assert i == 11 or not target.any()
    assert np.allclose(target, buried / (cols.area.sum() * 360 * 86400), rtol=1e-12) and target[0] > 0
    assert not year_sum.any()
    pho0 = column("pho_c")
    b.advance(1.0, 1)  # the next year: every column gains the mean burial
    assert np.allclose(column("pho_c") - pho0, target * dt / 86400, rtol=1e-10)


def mops_with_burial(burial, dt=86400.0):
    g = toy_grid(); cols = serial_columns(g)
    b = Biology(DATA / "mops_burial.yaml", cols, {"runoff/source": 0.0}, dt, burial=burial)
    b.set_interior([np.random.default_rng(1).uniform(1.0, 2.0, g.npoint) for _ in b.interior_names])
    return g, cols, b, {n: i for i, n in enumerate(b.interior_names)}


def test_burial_takes_the_same_fraction_from_every_column_bottom():
    # as NEMO PlankTOM bgcsed: the global input over the global pool scales the pool everywhere
    g, cols, b, i = mops_with_burial({"p": {"inputs": {"det/burial": 1 / 86400}, "pools": {"pho/c": 1.0}}})
    pho = b.get_interior()[i["pho_c"]]
    b.advance(0.0, 1)
    added = (b.model.horizontal_diagnostic_variables.find("det/burial").value * cols.area).sum()  # mmol in a 86400 s step
    bottom = np.zeros(g.npoint, dtype=bool); bottom[np.cumsum(g.column_length) - 1] = True
    content = (pho * g.dz * np.repeat(g.area, g.column_length))[bottom].sum()
    assert 0 < added < content
    expected = np.where(bottom, pho * (1 - added / content), pho)
    assert np.allclose(b.get_interior()[i["pho_c"]], expected, rtol=1e-12, atol=0)
    assert np.allclose(b.burial_totals["p"], [added, 0.0], rtol=1e-12)


def test_burial_beyond_the_pool_empties_it_and_records_what_it_lacked():
    g, cols, b, i = mops_with_burial({"p": {"inputs": {"det/burial": 1.0}, "pools": {"pho/c": 1.0}}})  # 86400 x too much
    pho = b.get_interior()[i["pho_c"]]
    b.advance(0.0, 1)
    added = (b.model.horizontal_diagnostic_variables.find("det/burial").value * cols.area).sum() * 86400
    last = np.cumsum(g.column_length) - 1
    content = (pho * g.dz)[last] @ g.area
    assert added > content
    assert (b.get_interior()[i["pho_c"]][last] == 0.0).all()
    assert np.allclose(b.burial_totals["p"], [content, added - content], rtol=1e-12)


def test_burial_subtracts_what_an_earlier_group_buried():
    g, cols, b, i = mops_with_burial({
        "p": {"inputs": {"det/burial": 1 / 86400}, "pools": {"pho/c": 1.0}},
        "n": {"inputs": {"det/burial": 5 / 86400}, "minus": {"pho/c": 2.0}, "pools": {"din/c": 1.0}},   # 5 - 2 x 1 = 3
        "c": {"inputs": {"det/burial": 1 / 86400}, "minus": {"pho/c": 2.0}, "pools": {"dic/c": 1.0}}})  # 1 - 2 x 1 < 0
    before = b.get_interior()
    b.advance(0.0, 1)
    after = b.get_interior()
    added = (b.model.horizontal_diagnostic_variables.find("det/burial").value * cols.area).sum()
    lost = lambda n: ((before[i[n]] - after[i[n]]) * g.volume).sum()
    assert np.allclose([lost("pho_c"), lost("din_c")], [added, 3 * added], rtol=1e-9)
    assert np.array_equal(after[i["dic_c"]], before[i["dic_c"]])


@pytest.mark.parametrize("burial, match", [
    ({"p": {"inputs": {"det/nonsense": 1.0}, "pools": {"pho/c": 1.0}}}, "det/nonsense"),
    ({"p": {"inputs": {"det/burial": 1.0}, "pools": {"pho/nonsense": 1.0}}}, "pho/nonsense"),
    ({"p": {"inputs": {"det/burial": 1.0}, "minus": {"din/c": 1.0}, "pools": {"pho/c": 1.0}}}, "din/c"),  # not buried before
    ({"p": {"inputs": {"det/burial": 1.0}, "pool": {"pho/c": 1.0}}}, "pool"),
    ({"p": {"inputs": {"det/burial": 1.0}, "pools": {"pho/c": 1.0}},
      "q": {"inputs": {"det/burial": 1.0}, "pools": {"pho/c": 1.0}}}, "more than one group"),
])
def test_burial_refuses_names_it_cannot_use(burial, match):
    with pytest.raises((KeyError, ValueError), match=match):
        Biology(DATA / "mops_burial.yaml", serial_columns(toy_grid()), {"runoff/source": 0.0}, 86400.0, burial=burial)


def test_missing_dependency_listed():
    with pytest.raises(RuntimeError, match="surface_downwelling_photosynthetic_radiative_flux"):
        Biology(DATA / "npzd.yaml", serial_columns(toy_grid()), {"downwelling_photosynthetic_radiative_flux": 50.0}, 3600.0)


def test_step_leaves_c_unchanged_and_returns_increment():
    cols = serial_columns(toy_grid())
    b = Biology(DATA / "npzd.yaml", cols, {"downwelling_photosynthetic_radiative_flux": 50.0,
                                           "surface_downwelling_photosynthetic_radiative_flux": 200.0}, 3600.0)
    c = b.get_interior(); copy = [x.copy() for x in c]
    d = b.step(c, 0.0, 2)
    assert all(np.array_equal(x, y) for x, y in zip(c, copy)) and any(np.any(x != 0) for x in d)
    with pytest.raises(ValueError, match="interior tracers"):
        b.step(c[:1], 0.0, 1)
    p = Biology(DATA / "passive.yaml", cols, {}, 3600.0)
    assert p.interior_names == ["tracer_c"] and p.bottom_names == []
    with pytest.raises(KeyError, match="nonsense"):
        Biology(DATA / "passive.yaml", cols, {"nonsense": 1.0}, 3600.0)


def test_npzd_nitrogen_conserved_in_short_and_full_columns():
    g = toy_grid(); cols = serial_columns(g)
    b = Biology(DATA / "npzd.yaml", cols, {"downwelling_photosynthetic_radiative_flux": 50.0, "surface_downwelling_photosynthetic_radiative_flux": 200.0}, 3600.0)
    c = b.get_interior(); before = b.conserved_totals()[0][2]
    for _ in range(100):
        c = [x + d for x, d in zip(c, b.step(c, 0.0, 1))]; b.set_interior(c)
    assert abs(b.conserved_totals()[0][2] - before) < 1e-13 * abs(before)


@pytest.mark.parametrize("diagnostics", [None, ["total_silicate"]])
def test_planktom_closed_column_of_one_layer(planktom_dir, diagnostics):
    # Constant inputs: temperature 15 C, salinity 35, wind 5 m/s, ice 0, shortwave 200 W m-2, air pressure 101325 Pa,
    # dust 1e-10 kg m-2 s-1, coastal sediment fraction 0.01 in the bottom layer only.
    g = toy_grid(); cols = serial_columns(g)
    coastal = cols.from_fabm_zeros()
    coastal[cols.bottom_index - 1, np.arange(cols.ncol)] = 0.01
    inputs = {"temperature": 15.0, "practical_salinity": 35.0, "wind_speed": 5.0, "ice_area_fraction": 0.0,
              "surface_downwelling_shortwave_flux": 200.0, "surface_air_pressure": 101325.0,
              "dust/dust_deposition_flux": 1e-10, "iron/coastal_sediment_fraction": InputField(cols.from_fabm(coastal))}
    b = Biology(planktom_dir / "testcases/fabm_tmm_closed.yaml", cols, inputs, 8 * 3600.0, diagnostics=diagnostics)
    assert all(v.value is not None for v in b.model.diagnostic_variables if v.part_of_state)
    names = [q[0] for q in b.conserved_totals()]
    before = {n: t for n, _, t, _ in b.conserved_totals()}
    sed0 = b.model.bottom_state.copy()
    c = b.get_interior()
    for i in range(10):
        c = [x + d for x, d in zip(c, b.step(c, i * 8 * 3600 / (360 * 86400), 1))]; b.set_interior(c)
    after = {n: t for n, _, t, _ in b.conserved_totals()}
    assert (b.model.bottom_state - sed0)[:, cols.bottom_index == 1].max() > 0  # sediment of the 1-layer columns gained
    checked = [n for n in names if "phosph" in n or "silic" in n]
    assert len(checked) == 2, names
    for n in checked:
        assert abs(after[n] - before[n]) < 1e-12 * abs(before[n]), (n, after[n] / before[n] - 1)


NC, DUST = 16 / 122, 1e-10
PLANKTOM_INPUTS = {"temperature": 15.0, "practical_salinity": 35.0, "wind_speed": 5.0, "ice_area_fraction": 0.0,
                   "surface_downwelling_shortwave_flux": 200.0, "surface_air_pressure": 101325.0, "dust/dust_deposition_flux": DUST}
# the burial block of fabm-planktom's README, rivers on
PLANKTOM_BURIAL = {
    "silicon": {"inputs": {"dust/si_dust_flux": 1, "river/sil_river_flux": 1}, "pools": {"sediment/sed_dsi": 1}},
    "organic": {"inputs": {"dust/p_dust_flux": 122, "river/po4_river_flux": 122, "river/poc_river_flux": 1},
                "pools": {"sediment/sed_poc": 1, "sediment/sed_goc": 1, "sediment/sed_hoc": 1}},
    "nitrogen": {"inputs": {"river/din_river_flux": 1, "river/poc_river_flux": NC},
                 "minus": {"sediment/sed_poc": NC, "sediment/sed_hoc": NC}, "pools": {"sediment/sed_gon": 1}},
    "doc": {"inputs": {"river/doc_river_flux": 1}, "pools": {"doc/c": 1000}},
    "caco3": {"inputs": {"river/dic_river_flux": 0.5}, "pools": {"sediment/sed_cal": 1, "sediment/sed_ara": 1}},
    "dic": {"inputs": {"river/dic_river_flux": 0.5, "river/po4_river_flux": -122, "dust/p_dust_flux": -122}, "pools": {"dic/c": 1000}},
}


def planktom_with_rivers(planktom_dir, tmp_path, burial):
    d = yaml.safe_load(open(planktom_dir / "testcases/fabm_tmm_uvic.yaml"))
    del d["instances"]["river"]["use"]
    path = tmp_path / "fabm.yaml"
    yaml.safe_dump(d, open(path, "w"), sort_keys=False)
    rivers = {"dic": 2e-6, "doc": 1e-7, "poc": 4e-7, "din": 6e-8, "po4": 3e-9, "sil": 2e-7, "fer": 0.0}  # mol m-2 s-1
    inputs = {**PLANKTOM_INPUTS, **{f"river/river_{k}_flux": v for k, v in rivers.items()}}
    b = Biology(path, serial_columns(toy_grid()), inputs, 8 * 3600.0, burial=burial)
    b.model.bottom_state[...] = 1.0
    return b


def test_planktom_burial_removes_exactly_the_river_and_dust_inputs(planktom_dir, tmp_path):
    with_burial = planktom_with_rivers(planktom_dir, tmp_path, PLANKTOM_BURIAL)
    without = planktom_with_rivers(planktom_dir, tmp_path, None)
    for b in (with_burial, without):
        b.advance(0.0, 1)  # burial follows the sources, so one step differs by the burial alone
    total = lambda b: {n: t for n, _, t, _ in b.conserved_totals()}
    diff = {n: total(without)[n] - t for n, t in total(with_burial).items()}
    poc = 0.55 * 4e-7  # rn_rivpoc
    dust_si, dust_p = DUST * 1e3 * 0.308 * 0.075 / 28.01, DUST * 1e3 * 0.035 * 0.021 * 0.1 / 31.0
    want = {"silic": 2e-7 + dust_si, "phosph": 3e-9 + dust_p + (poc + 1e-7) / 122, "nitrogen": 6e-8 + (poc + 1e-7) * NC,
            "carbon": 2e-6 + 1e-7 + poc}  # mol m-2 s-1
    area = with_burial.columns.area.sum()
    for key, flux in want.items():
        name, = [n for n in diff if key in n]
        assert np.isclose(diff[name], flux * 8 * 3600 * area * 1e3, rtol=1e-6), (name, diff[name], flux * 8 * 3600 * area * 1e3)  # mmol
    cal = with_burial.burial_totals["caco3"][0]
    assert np.isclose(2 * cal, 2e-6 * 8 * 3600 * area, rtol=1e-12)  # two alkalinity per CaCO3: the river's alkalinity
    iron, = [n for n in diff if "iron" in n]
    assert diff[iron] == 0.0


def test_planktom_dust_silicon_and_phosphorus_do_not_accumulate(planktom_dir):
    groups = {"silicon": {"inputs": {"dust/si_dust_flux": 1}, "pools": PLANKTOM_BURIAL["silicon"]["pools"]},
              "organic": {"inputs": {"dust/p_dust_flux": 122}, "pools": PLANKTOM_BURIAL["organic"]["pools"]}}
    b = Biology(planktom_dir / "testcases/fabm_tmm_uvic.yaml", serial_columns(toy_grid()), PLANKTOM_INPUTS, 8 * 3600.0, burial=groups)
    b.model.bottom_state[...] = 1.0
    before = {n: t for n, _, t, _ in b.conserved_totals()}
    for k in range(30):
        b.advance(k * 8 * 3600 / (360 * 86400), 1)
    after = {n: t for n, _, t, _ in b.conserved_totals()}
    checked = [n for n in before if "phosph" in n or "silic" in n]
    assert len(checked) == 2
    for n in checked:
        assert abs(after[n] - before[n]) < 1e-12 * before[n], (n, after[n] / before[n] - 1)
    assert [l for _, l in b.burial_totals.values()] == [0.0, 0.0] and all(t > 0 for t, _ in b.burial_totals.values())


def test_sources_come_from_the_state_before_the_virtual_flux():
    # as in fabmos (pygetm evaluates the sources before advance_fabm dilutes the surface): increment = flux change + dt S(c)
    class HalveSurface:
        def apply(self, interior, t, dt):
            interior[:, 0, :] *= 0.5

    cols = serial_columns(toy_grid())
    b = Biology(DATA / "npzd.yaml", cols, {"downwelling_photosynthetic_radiative_flux": 50.0,
                                           "surface_downwelling_photosynthetic_radiative_flux": 200.0}, 3600.0)
    c = [np.full(cols.npoint, v) for v in (4.5, 1.0, 0.5, 1.0)]
    plain = b.step(c, 0.0, 1)
    diluted = b.step(c, 0.0, 1, HalveSurface())
    surface = cols.k == 0
    for x, d0, d1 in zip(c, plain, diluted):
        assert np.allclose(d1, d0 - np.where(surface, 0.5 * x, 0.0), rtol=1e-12, atol=0.0)


def test_set_get_interior_roundtrip_in_short_and_full_columns():
    g = toy_grid(); cols = serial_columns(g)
    b = Biology(DATA / "npzd.yaml", cols, {"downwelling_photosynthetic_radiative_flux": 50.0,
                                           "surface_downwelling_photosynthetic_radiative_flux": 200.0}, 3600.0)
    assert 1 in g.column_length and g.nz in g.column_length
    c = [np.arange(g.npoint) * (i + 1.5) + i for i in range(len(b.interior_names))]
    dry = ~cols.mask.astype(bool); before = np.array(b.model.interior_state)[:, dry]
    b.set_interior(c)
    assert all(np.array_equal(x, y) for x, y in zip(b.get_interior(), c))
    assert np.array_equal(np.array(b.model.interior_state)[:, dry], before)  # masked layers untouched


def test_selected_diagnostics_preserve_sources_and_totals():
    cols = serial_columns(toy_grid())
    inputs = {"downwelling_photosynthetic_radiative_flux": 50.0, "surface_downwelling_photosynthetic_radiative_flux": 200.0}
    full = Biology(DATA / "npzd.yaml", cols, inputs, 3600.0)
    selected = Biology(DATA / "npzd.yaml", cols, inputs, 3600.0, diagnostics=["npzd_PPR"])
    c = full.get_interior()
    np.testing.assert_array_equal(full.step(c, 0.0, 2), selected.step(c, 0.0, 2))
    assert full.conserved_totals() == selected.conserved_totals()
    diags = {v.output_name: v for v in selected.model.diagnostic_variables}
    assert diags["npzd_NPR"].value is None
    reference = next(v for v in full.model.diagnostic_variables if v.output_name == "npzd_PPR")
    np.testing.assert_array_equal(diags["npzd_PPR"].value, reference.value)

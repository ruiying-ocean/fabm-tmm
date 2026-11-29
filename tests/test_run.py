"""The run loop and command line, on the toy circulation. Every run is its own process, as on the command line."""
import shutil
from pathlib import Path

import netCDF4
import numpy as np
import pytest
import xarray as xr
import yaml
from helpers import conservative_operator, toy_grid

from fabmtmm.convert_ocim import ocim_step_matrices
from fabmtmm.prepared import write_prepared

DATA = Path(__file__).parent / "data"


def prepare(directory, dt=28800.0, months=1, year_days=360.0):
    g = toy_grid()
    Ae, Ai = zip(*(ocim_step_matrices(conservative_operator(g, m), np.repeat(np.arange(g.ncol), g.column_length), g.volume, dt)
                   for m in range(months)))
    write_prepared(directory, g, Ae, Ai, dt, "toy", None, year_days)
    return g


def passive_setup(work, dt=28800.0, year_days=360.0):
    """run_passive.yaml next to the toy circulation, passive.yaml and a non-uniform initial state."""
    work.mkdir(parents=True, exist_ok=True)
    g = prepare(work / "prepared", dt, year_days=year_days)
    for name in ("run_passive.yaml", "passive.yaml"):
        shutil.copy(DATA / name, work / name)
    c0 = np.random.default_rng(4).uniform(0.5, 1.5, g.npoint)
    xr.Dataset({"tracer_c": (("z", "lat", "lon"), g.from_points(c0))}).to_netcdf(work / "initial.nc")
    return g, c0


def cli(mpiexec, n, *args, ok=True):
    r = mpiexec(n, "-m", "fabmtmm.cli", *args, check=False)
    if ok:
        assert r.returncode == 0, r.stderr
    return r


def restart_fields(path):
    with netCDF4.Dataset(path) as ds:
        fields = {k: np.ma.filled(v[:], np.nan) for k, v in ds.variables.items() if k not in ("z", "lat", "lon")}
        return float(ds.time_years), fields


def max_rel_diff(a, b):
    assert a.keys() == b.keys()
    return max(np.nanmax(np.abs(a[k] - b[k])) / max(np.nanmax(np.abs(a[k])), 1e-300) for k in a)  # all-zero fields too


def test_passive_content_conserved(mpiexec, tmp_path):
    g, c0 = passive_setup(tmp_path)
    cli(mpiexec, 1, "run", tmp_path / "run_passive.yaml", tmp_path / "out.nc", "--years", 1, "--save-restart", tmp_path / "r.nc")
    t, fields = restart_fields(tmp_path / "r.nc")
    c1 = g.to_points(fields["tracer_c"])
    before, after = (g.volume * c0).sum(), (g.volume * c1).sum()
    assert abs(t - 1.0) < 1e-12
    assert np.abs(c1 - c0).max() > 0.1  # transport moved the tracer
    assert abs(after - before) < 1e-12 * before, after / before - 1
    with netCDF4.Dataset(tmp_path / "out.nc") as ds:
        assert len(ds["time"]) == 12  # 30-day means


def test_1_and_3_ranks_agree(mpiexec, tmp_path):
    for n in (1, 3):
        passive_setup(tmp_path / str(n))
        cli(mpiexec, n, "run", tmp_path / str(n) / "run_passive.yaml", tmp_path / str(n) / "out.nc", "--days", 90,
            "--save-restart", tmp_path / str(n) / "r.nc")
    _, one = restart_fields(tmp_path / "1/r.nc")
    _, three = restart_fields(tmp_path / "3/r.nc")
    assert max_rel_diff(one, three) < 1e-12


def test_restart_chain_equals_continuous_run(mpiexec, tmp_path):
    passive_setup(tmp_path)
    cfg = tmp_path / "run_passive.yaml"
    cli(mpiexec, 1, "run", cfg, tmp_path / "a.nc", "--days", 180, "--save-restart", tmp_path / "r1.nc")
    cli(mpiexec, 1, "run", cfg, tmp_path / "b.nc", "--days", 180, "--restart", tmp_path / "r1.nc", "--save-restart", tmp_path / "r2.nc")
    cli(mpiexec, 1, "run", cfg, tmp_path / "c.nc", "--years", 1, "--save-restart", tmp_path / "rc.nc")
    t_chain, chain = restart_fields(tmp_path / "r2.nc")
    t_cont, cont = restart_fields(tmp_path / "rc.nc")
    assert abs(t_chain - t_cont) < 1e-12
    assert max_rel_diff(chain, cont) < 1e-12


def test_redistribution_survives_a_restart_mid_year(mpiexec, tmp_path):
    passive_setup(tmp_path)
    shutil.copy(DATA / "mops_burial.yaml", tmp_path / "passive.yaml")
    cfg = tmp_path / "run_passive.yaml"
    d = yaml.safe_load(open(cfg)); del d["initial_state"]; d["redistribute"] = {"det/burial": "runoff/source"}
    yaml.safe_dump(d, open(cfg, "w"))
    # the year ends inside the second segment: the restart carries the partial year's burial
    cli(mpiexec, 1, "run", cfg, tmp_path / "a.nc", "--days", 200, "--save-restart", tmp_path / "r1.nc")
    cli(mpiexec, 2, "run", cfg, tmp_path / "b.nc", "--days", 200, "--restart", tmp_path / "r1.nc", "--save-restart", tmp_path / "r2.nc")
    cli(mpiexec, 1, "run", cfg, tmp_path / "c.nc", "--days", 400, "--save-restart", tmp_path / "rc.nc")
    _, chain = restart_fields(tmp_path / "r2.nc")
    _, cont = restart_fields(tmp_path / "rc.nc")
    assert np.nanmin(cont["det_burial_redistributed"]) > 0 and np.nanmax(restart_fields(tmp_path / "r1.nc")[1]["det_burial_year_sum"]) > 0
    assert max_rel_diff(chain, cont) < 1e-12


def test_burial_does_not_depend_on_ranks_or_restarts(mpiexec, tmp_path):
    passive_setup(tmp_path)
    shutil.copy(DATA / "mops_burial.yaml", tmp_path / "passive.yaml")
    cfg = tmp_path / "run_passive.yaml"
    d = yaml.safe_load(open(cfg)); del d["initial_state"]
    d["inputs"] = {**(d.get("inputs") or {}), "runoff/source": 0.0}
    d["burial"] = {"p": {"inputs": {"det/burial": 1 / 86400}, "pools": {"pho/c": 1.0}}}
    f = yaml.safe_load(open(tmp_path / "passive.yaml")); f["instances"]["pho"]["initialization"] = {"c": 5.0}
    yaml.safe_dump(f, open(tmp_path / "passive.yaml", "w"), sort_keys=False)
    yaml.safe_dump(d, open(cfg, "w"))
    cli(mpiexec, 1, "run", cfg, tmp_path / "a.nc", "--days", 90, "--save-restart", tmp_path / "r1.nc")
    cli(mpiexec, 3, "run", cfg, tmp_path / "b.nc", "--days", 90, "--restart", tmp_path / "r1.nc", "--save-restart", tmp_path / "r2.nc")
    r = cli(mpiexec, 1, "run", cfg, tmp_path / "c.nc", "--days", 180, "--save-restart", tmp_path / "rc.nc")
    _, chain = restart_fields(tmp_path / "r2.nc")
    _, cont = restart_fields(tmp_path / "rc.nc")
    assert np.nanmax(cont["pho_c"]) < 5.0  # burial acted
    assert max_rel_diff(chain, cont) < 1e-12
    assert "burial p:" in r.stdout + r.stderr


def test_restart_from_other_step_refused(mpiexec, tmp_path):
    passive_setup(tmp_path / "a")
    cli(mpiexec, 1, "run", tmp_path / "a/run_passive.yaml", tmp_path / "a/out.nc", "--days", 1, "--save-restart", tmp_path / "r.nc")
    passive_setup(tmp_path / "b", dt=57600.0)
    r = cli(mpiexec, 1, "run", tmp_path / "b/run_passive.yaml", tmp_path / "b/out.nc", "--days", 2, "--restart", tmp_path / "r.nc", ok=False)
    assert r.returncode != 0 and "transport_timestep" in r.stderr


def test_years_follow_the_circulation_year(mpiexec, tmp_path):
    passive_setup(tmp_path / "a", dt=21600.0, year_days=365.25)  # 1461 steps per year
    cli(mpiexec, 1, "run", tmp_path / "a/run_passive.yaml", tmp_path / "a/out.nc", "--years", 1, "--interval-days", 365.25,
        "--save-restart", tmp_path / "a/r.nc")
    assert abs(restart_fields(tmp_path / "a/r.nc")[0] - 1.0) < 1e-12
    with netCDF4.Dataset(tmp_path / "a/out.nc") as ds:
        assert ds["time"].calendar == "julian" and list(ds["time_bnds"][:].ravel()) == [0.0, 365.25]
    passive_setup(tmp_path / "b", year_days=365.25)  # 28800 s steps do not fill a 365.25-day year
    r = cli(mpiexec, 1, "run", tmp_path / "b/run_passive.yaml", tmp_path / "b/out.nc", "--years", 1, ok=False)
    assert r.returncode != 0 and "not a positive whole number" in r.stderr


def test_biology_error_stops_run(mpiexec, tmp_path):
    # an error in the biology must stop the run on every rank
    passive_setup(tmp_path)
    fast = yaml.safe_load(open(DATA / "sinking.yaml"))
    fast["instances"]["tracer"]["parameters"]["vertical_velocity"] = -1000.0  # m d-1: 333 m per 8 h step
    yaml.safe_dump(fast, open(tmp_path / "passive.yaml", "w"))
    r = cli(mpiexec, 3, "run", tmp_path / "run_passive.yaml", tmp_path / "out.nc", "--days", 1, ok=False)
    assert r.returncode != 0 and "biology_substeps" in r.stderr


def test_cli_check_reports_mass(mpiexec, tmp_path):
    prepare(tmp_path / "prepared")
    r = cli(mpiexec, 1, "check", tmp_path / "prepared")
    assert "Ae_mass" in r.stdout


PLANKTOM_INPUTS = {"temperature": 15.0, "practical_salinity": 35.0, "wind_speed": 5.0, "ice_area_fraction": 0.0,
                   "surface_downwelling_shortwave_flux": 200.0, "surface_air_pressure": 101325.0,
                   "dust/dust_deposition_flux": 1e-10, "iron/coastal_sediment_fraction": 0.01}


def planktom_setup(work, planktom_dir, files=False, months=1):
    """Closed PlankTOM on the toy circulation with constant inputs; with files=True, three of them come from
    prepared/forcing.nc: monthly interior, monthly horizontal and static interior."""
    g = prepare(work / "prepared", months=months)
    inputs = dict(PLANKTOM_INPUTS)
    if files:
        dims = {"time": 12, "z": g.nz, "lat": g.lat.size, "lon": g.lon.size}
        full = lambda *d: (d, np.ones([dims[k] for k in d]))
        ds = xr.Dataset({"temperature": full("time", "z", "lat", "lon"), "wind_speed": full("time", "lat", "lon"),
                         "coastal": full("z", "lat", "lon")})
        for name, var in (("temperature", "temperature"), ("wind_speed", "wind_speed"), ("iron/coastal_sediment_fraction", "coastal")):
            ds[var] = ds[var] * inputs[name]
            inputs[name] = f"forcing.nc:{var}"
        ds.to_netcdf(work / "prepared/forcing.nc")
    cfg = work / "run.yaml"
    cfg.write_text(yaml.safe_dump({"circulation": "prepared", "fabm_yaml": str(planktom_dir / "testcases/fabm_tmm_closed.yaml"),
                                   "inputs": inputs}))
    return cfg


def test_planktom_restart_chain(mpiexec, tmp_path, planktom_dir):
    # 3 + 3 steps of 8 h joined by a restart equal 6 steps in one run, interior and bottom (sediment) state alike.
    # The second segment reads the restart on 3 ranks (3/1/3 columns), so the restart slicing is tested too.
    cfg = planktom_setup(tmp_path, planktom_dir)
    cli(mpiexec, 1, "run", cfg, tmp_path / "a.nc", "--days", 1, "--save-restart", tmp_path / "r1.nc")
    cli(mpiexec, 3, "run", cfg, tmp_path / "b.nc", "--days", 1, "--restart", tmp_path / "r1.nc", "--save-restart", tmp_path / "r2.nc")
    cli(mpiexec, 1, "run", cfg, tmp_path / "c.nc", "--days", 2, "--save-restart", tmp_path / "rc.nc")
    _, first = restart_fields(tmp_path / "r1.nc")
    _, chain = restart_fields(tmp_path / "r2.nc")
    _, cont = restart_fields(tmp_path / "rc.nc")
    with netCDF4.Dataset(tmp_path / "rc.nc") as ds:
        assert any(ds[k].dimensions == ("lat", "lon") for k in chain)  # bottom state is in the comparison
    assert max_rel_diff(chain, cont) < 1e-12
    # transport and repair keep each tracer's content to ~1e-14, so a change in O2 content shows the biology acted
    g = toy_grid()
    o2 = [(g.volume * g.to_points(f["oxy_oxy"])).sum() for f in (first, cont)]
    assert abs(o2[1] / o2[0] - 1) > 1e-6


def test_file_inputs_equal_float_inputs(mpiexec, tmp_path, planktom_dir):
    # interior/horizontal and monthly/static inputs read from files on 3 ranks give the run with the same numbers on 1 rank
    for name, files, n in (("floats", False, 1), ("files", True, 3)):
        cfg = planktom_setup(tmp_path / name, planktom_dir, files)
        cli(mpiexec, n, "run", cfg, tmp_path / name / "m.nc", "--days", 1, "--save-restart", tmp_path / name / "r.nc")
    assert max_rel_diff(restart_fields(tmp_path / "floats/r.nc")[1], restart_fields(tmp_path / "files/r.nc")[1]) < 1e-12


def test_means_sample_the_state_at_the_start_of_each_step(mpiexec, tmp_path):
    # as pygetm's time averages (fabmos): one-step intervals hold the initial state, then the state after step 1
    g, c0 = passive_setup(tmp_path, dt=86400.0)
    cli(mpiexec, 1, "run", tmp_path / "run_passive.yaml", tmp_path / "out.nc", "--days", 2, "--interval-days", 1,
        "--save-restart", tmp_path / "r.nc")
    _, fields = restart_fields(tmp_path / "r.nc")
    with netCDF4.Dataset(tmp_path / "out.nc") as ds:
        means = [g.to_points(np.ma.filled(ds["tracer_c"][i], np.nan)) for i in range(2)]
    assert np.allclose(means[0], c0, rtol=2e-7, atol=0.0)  # float32
    assert np.abs(means[1] - g.to_points(fields["tracer_c"])).max() > 1e-3  # not the final state


def test_substep_means_take_tracers_once_per_transport_step(mpiexec, tmp_path):
    # pygetm averages transported tracers at transport-step starts only (they are MACRO-varying), so with 2 biology
    # substeps a one-step mean is the initial state, not the mean of it and the half-step biology state
    g, _ = passive_setup(tmp_path, dt=86400.0)
    shutil.copy(DATA / "npzd.yaml", tmp_path / "npzd.yaml")
    cfg = {"circulation": "prepared", "fabm_yaml": "npzd.yaml", "biology_substeps": 2,
           "inputs": {"downwelling_photosynthetic_radiative_flux": 50.0, "surface_downwelling_photosynthetic_radiative_flux": 200.0}}
    (tmp_path / "npzd_run.yaml").write_text(yaml.safe_dump(cfg))
    cli(mpiexec, 1, "run", tmp_path / "npzd_run.yaml", tmp_path / "out.nc", "--days", 1, "--interval-days", 1,
        "--save-restart", tmp_path / "r.nc")
    _, fields = restart_fields(tmp_path / "r.nc")
    with netCDF4.Dataset(tmp_path / "out.nc") as ds:
        det = g.to_points(np.ma.filled(ds["npzd_det"][0], np.nan))
    assert np.allclose(det, 4.5, rtol=2e-7, atol=0.0)  # the configured initial value
    assert np.abs(g.to_points(fields["npzd_det"]) - 4.5).max() > 1e-3  # the biology did change it

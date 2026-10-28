"""The run loop and command line, on the toy circulation. Every run is its own process: tmm4py runs once per process."""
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


def prepare(directory, dt=28800.0, months=1):
    g = toy_grid()
    Ae, Ai = zip(*(ocim_step_matrices(conservative_operator(g, m), np.repeat(np.arange(g.ncol), g.column_length), g.volume, dt)
                   for m in range(months)))
    write_prepared(directory, g, Ae, Ai, dt, "toy", None)
    return g


def passive_setup(work, dt=28800.0):
    """run_passive.yaml next to the toy circulation, passive.yaml and a non-uniform initial state."""
    work.mkdir(parents=True, exist_ok=True)
    g = prepare(work / "prepared", dt)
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


@pytest.mark.parametrize("transport", ["tmm", "cpp"])
def test_1_and_3_ranks_agree(mpiexec, tmp_path, transport):
    for n in (1, 3):
        passive_setup(tmp_path / str(n))
        cfg = tmp_path / str(n) / "run_passive.yaml"
        cfg.write_text(yaml.safe_dump({**yaml.safe_load(cfg.read_text()), "transport": transport}))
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


def test_restart_from_other_step_refused(mpiexec, tmp_path):
    passive_setup(tmp_path / "a")
    cli(mpiexec, 1, "run", tmp_path / "a/run_passive.yaml", tmp_path / "a/out.nc", "--days", 1, "--save-restart", tmp_path / "r.nc")
    passive_setup(tmp_path / "b", dt=57600.0)
    r = cli(mpiexec, 1, "run", tmp_path / "b/run_passive.yaml", tmp_path / "b/out.nc", "--days", 2, "--restart", tmp_path / "r.nc", ok=False)
    assert r.returncode != 0 and "transport_timestep" in r.stderr


@pytest.mark.parametrize("transport", ["tmm", "cpp"])
def test_biology_error_stops_run(mpiexec, tmp_path, transport):
    # tmm4py ignores exceptions raised in its callbacks: the run must still stop, on every rank
    passive_setup(tmp_path)
    cfg = tmp_path / "run_passive.yaml"
    cfg.write_text(yaml.safe_dump({**yaml.safe_load(cfg.read_text()), "transport": transport}))
    shutil.copy(DATA / "sinking.yaml", tmp_path / "passive.yaml")
    r = cli(mpiexec, 3, "run", tmp_path / "run_passive.yaml", tmp_path / "out.nc", "--days", 1, ok=False)
    assert r.returncode != 0 and "vertical movement" in r.stderr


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


@pytest.mark.parametrize("transport", ["tmm", "cpp"])
def test_planktom_restart_chain(mpiexec, tmp_path, planktom_dir, transport):
    # 3 + 3 steps of 8 h joined by a restart equal 6 steps in one run, interior and bottom (sediment) state alike.
    # The second segment reads the restart on 3 ranks (3/1/3 columns), so the restart slicing is tested too.
    cfg = planktom_setup(tmp_path, planktom_dir)
    cfg.write_text(yaml.safe_dump({**yaml.safe_load(cfg.read_text()), "transport": transport}))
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


def test_block_transport_equals_per_tracer_transport(mpiexec, tmp_path, planktom_dir):
    # TMM's block transport (one MAIJ product for all 43 tracers) against its per-tracer loop, on 3 ranks with
    # 12 different monthly matrices, so the wrappers must follow TMM's in-place interpolation of Ae and Ai
    runs = {}
    for block in (True, False):
        cfg = planktom_setup(tmp_path / str(block), planktom_dir, months=12)
        cfg.write_text(yaml.safe_dump({**yaml.safe_load(cfg.read_text()), "transport": "tmm", "block_transport": block}))
        r = cli(mpiexec, 3, "run", cfg, tmp_path / str(block) / "m.nc", "--days", 2, "--interval-days", 1,
                "--save-restart", tmp_path / str(block) / "r.nc")
        totals = [float(line.split(": ")[2].split()[0]) for line in r.stderr.splitlines() if line.startswith("INFO:root:  total")]
        runs[block] = r.stdout, totals, restart_fields(tmp_path / str(block) / "r.nc")[1]
    assert "Block transport of 43 tracers" in runs[True][0], "libtmm.so lacks block transport: see docs/install-mac.md"
    assert "Block transport" not in runs[False][0]
    assert max_rel_diff(runs[True][2], runs[False][2]) <= 1e-12
    assert len(runs[True][1]) == len(runs[False][1]) > 0
    assert np.allclose(runs[True][1], runs[False][1], rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("substeps", [1, 2])
def test_cpp_run_matches_tmm(mpiexec, tmp_path, planktom_dir, substeps):
    results = {}
    for transport in ("tmm", "cpp"):
        work = tmp_path / transport
        cfg = planktom_setup(work, planktom_dir, files=True, months=12)
        cfg.write_text(yaml.safe_dump({**yaml.safe_load(cfg.read_text()), "transport": transport,
                                       "biology_substeps": substeps, "output_diagnostics": ["total_carbon"]}))
        cli(mpiexec, 3, "run", cfg, work / "out.nc", "--days", 32, "--interval-days", 16,
            "--save-restart", work / "r.nc")
        results[transport] = restart_fields(work / "r.nc")[1]
    assert max_rel_diff(results["cpp"], results["tmm"]) < 1e-11
    with xr.open_dataset(tmp_path / "cpp/out.nc") as cpp, xr.open_dataset(tmp_path / "tmm/out.nc") as tmm:
        xr.testing.assert_allclose(cpp, tmm, rtol=2e-7, atol=0.0)

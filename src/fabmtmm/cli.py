"""The fabm-tmm command."""
import os

# One thread per MPI rank: BLAS/OpenMP pools inside every rank oversubscribe the cores. Set before numpy is imported.
for _n in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_n, "1")

import argparse
import logging
import sys
import traceback
from pathlib import Path


def _run(a):
    from .run import RunConfig, run

    run(RunConfig.from_yaml(a.config), a.output, a.years, a.days, a.restart, a.save_restart, a.interval_days)


def _convert_ocim(a):
    from .convert_ocim import convert_ocim

    convert_ocim(a.outdir, a.variant, a.dt, a.year_days)


def _convert_access(a):
    from .convert_access import convert_access

    convert_access(a.otmb_dir, a.clim_dir, a.outdir, a.merra2, a.dt, a.year_days)


def _convert_khatiwala(a):
    from .convert_khatiwala import convert_khatiwala

    convert_khatiwala(a.package, a.outdir, a.dt, periodic=not a.annual_mean, year_days=a.year_days)


def _forcing_ocim(a):
    from .forcing_ocim import add_public_forcing

    add_public_forcing(a.prepared, a.era5, a.merra2)


def _check(a):
    from .prepared import check_prepared

    for k, v in check_prepared(a.prepared).items():
        print(f"{k}: {v!r}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="fabm-tmm", description="Run FABM biogeochemistry on ocean transport matrices")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("run", help="run one segment")
    s.add_argument("config", type=Path, help="run configuration (YAML)")
    s.add_argument("output", type=Path, help="NetCDF file for the means")
    s.add_argument("--years", type=int, default=0, help="model years, of the year length set when the circulation was prepared")
    s.add_argument("--days", type=int, default=0, help="in addition to --years")
    s.add_argument("--restart", type=Path, help="continue from this restart file")
    s.add_argument("--save-restart", type=Path, help="write the final state here")
    s.add_argument("--interval-days", type=float, default=30, help="averaging interval of the means")
    s.set_defaults(func=_run)
    s = sub.add_parser("convert-ocim", help="prepare an OCIM2 circulation (pyocim)")
    s.add_argument("outdir", type=Path)
    s.add_argument("--variant", default="CTL_He")
    s.add_argument("--year-days", type=float, default=360.0, help="model year in days, 360, 365 or 365.25: what a run's --years means and the length of the monthly cycle")
    s.add_argument("--dt", type=float, default=28800.0, help="transport time step (s)")
    s.set_defaults(func=_convert_ocim)
    s = sub.add_parser("convert-access", help="prepare an ACCESS-ESM1-5 circulation from OTMB matrices")
    s.add_argument("otmb_dir", type=Path, help="T_01.nc ... T_12.nc from scripts/access_otmb/build.jl")
    s.add_argument("clim_dir", type=Path, help="output of scripts/access_otmb/climatology.py")
    s.add_argument("outdir", type=Path)
    s.add_argument("--merra2", type=Path, required=True, help="MERRA-2 M2TMNXADG files for dust deposition")
    s.add_argument("--dt", type=float, help="transport time step (s); default: the largest of 8, 4, 2 h that is stable")
    s.add_argument("--year-days", type=float, default=365.0, help="model year in days, 360, 365 or 365.25: what a run's --years means and the length of the monthly cycle")
    s.set_defaults(func=_convert_access)
    s = sub.add_parser("convert-khatiwala", help="prepare a circulation from a Khatiwala TMM package")
    s.add_argument("package", type=Path)
    s.add_argument("outdir", type=Path)
    s.add_argument("--dt", type=float, default=28800.0, help="transport time step (s)")
    s.add_argument("--annual-mean", action="store_true", help="one annual-mean matrix pair instead of 12 monthly")
    s.add_argument("--year-days", type=float, default=360.0, help="model year in days, 360, 365 or 365.25: what a run's --years means and the length of the monthly cycle")
    s.set_defaults(func=_convert_khatiwala)
    s = sub.add_parser("forcing-ocim", help="add ERA5 and MERRA-2 forcing to a prepared OCIM circulation")
    s.add_argument("prepared", type=Path)
    s.add_argument("--era5", type=Path, required=True)
    s.add_argument("--merra2", type=Path, required=True)
    s.set_defaults(func=_forcing_ocim)
    s = sub.add_parser("check", help="check mass conservation and profiles of a prepared circulation")
    s.add_argument("prepared", type=Path)
    s.set_defaults(func=_check)
    args = p.parse_args(argv)

    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    logging.basicConfig(level=logging.INFO if comm.rank == 0 else logging.WARNING)
    try:
        args.func(args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if comm.size > 1:
            comm.Abort(1)  # the other ranks may be waiting in a collective call
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

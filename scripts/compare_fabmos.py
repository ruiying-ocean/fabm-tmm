"""Compare a fabm-tmm NetCDF file (means or restart) with the fabmos file from the same run.

For every variable in both files, prints max|fabm-tmm - fabmos| / max|fabmos| over the wet points (where the
fabm-tmm value is finite), and with --logs the relative differences of the global totals in the two run logs
(first and last "total <name>:" line of each). Exits 1 if any difference is above the tolerance (1e-8), or if
the wet points of the two files differ.

A variable stored as float32 in either file cannot be compared below float32 resolution: rounding alone
gives differences up to eps32/2 * max|x|, so its tolerance is raised to eps32 (1.2e-7).
Dimensions are matched by position: fabm-tmm writes ([time,] z, lat, lon), fabmos ([time,] z, y, x).
"""
import argparse
import re
import sys

import numpy as np
import xarray as xr

TOLERANCE = 1e-8
SKIP = {"time", "time_bnds", "time_av", "lon", "lat", "z", "zc"}


def _records(da):
    """(nrecord, spatial...) float64 array with NaN for missing values; spatial is (z, y, x) or (y, x)."""
    nspatial = 3 if da.ndim >= 3 and da.dims[-3] == "z" else 2
    return np.asarray(da.values, dtype=float).reshape((-1,) + da.shape[-nspatial:])


def compare_fields(path_new, path_ref):
    """-> list of (name, rel_diff, tolerance, problem) for the variables in both files."""
    rows = []
    with xr.open_dataset(path_new, decode_times=False) as new, xr.open_dataset(path_ref, decode_times=False) as ref:
        for name in sorted((set(new.data_vars) & set(ref.data_vars)) - SKIP):
            a, b = _records(new[name]), _records(ref[name])
            tol = TOLERANCE if new[name].dtype == ref[name].dtype == np.float64 else max(TOLERANCE, np.finfo(np.float32).eps)
            if a.shape != b.shape:
                rows.append((name, np.nan, tol, f"shapes {a.shape} and {b.shape}"))
                continue
            wet = np.isfinite(a)
            if not np.array_equal(wet, np.isfinite(b)):
                rows.append((name, np.nan, tol, f"wet points differ at {int((wet != np.isfinite(b)).sum())} points"))
                continue
            scale = np.abs(b[wet]).max(initial=0.0)
            diff = np.abs(a[wet] - b[wet]).max(initial=0.0)
            rows.append((name, diff / scale if scale > 0 else diff, tol, ""))
    return rows


def read_totals(path):
    """{quantity: [total, ...]} from the "  total <name>: <value>" log lines, in log order."""
    totals = {}
    with open(path) as f:
        for line in f:
            m = re.search(r"  (total [^:(]+): (\S+) ", line)
            if m:
                totals.setdefault(m.group(1), []).append(float(m.group(2)))
    return totals


def compare_totals(log_new, log_ref):
    """-> list of (quantity, which, rel_diff) for the first and last total of each quantity."""
    new, ref = read_totals(log_new), read_totals(log_ref)
    if set(new) != set(ref) or not new:
        raise ValueError(f"the logs report different quantities: {sorted(new)} and {sorted(ref)}")
    return [(q, which, abs(new[q][i] / ref[q][i] - 1.0)) for q in sorted(new) for which, i in (("start", 0), ("end", -1))]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("fabmtmm_nc")
    p.add_argument("fabmos_nc")
    p.add_argument("--logs", nargs=2, metavar=("FABMTMM_LOG", "FABMOS_LOG"), help="compare the global totals too")
    a = p.parse_args(argv)
    failed = []
    print(f"{'variable':32s} {'max|d|/max|x|':>14s} {'tolerance':>10s}")
    for name, rel, tol, problem in compare_fields(a.fabmtmm_nc, a.fabmos_nc):
        bad = bool(problem) or not rel <= tol
        failed += [name] if bad else []
        print(f"{name:32s} {rel:14.3e} {tol:10.1e} {problem}{' FAIL' if bad else ''}")
    if a.logs:
        print(f"\n{'global total':32s} {'when':>6s} {'rel. diff':>10s}")
        for q, which, rel in compare_totals(*a.logs):
            bad = not rel <= TOLERANCE
            failed += [f"{q} ({which})"] if bad else []
            print(f"{q:32s} {which:>6s} {rel:10.3e}{' FAIL' if bad else ''}")
    print(f"\n{len(failed)} above tolerance" + (f": {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

"""Steady ideal age from a prepared circulation; for OCIM2, versus pyocim's own, as an end-to-end check of the conversion.

Ai^-1 (dense inverse per water column) minus Ae is -dt_yr*TR up to round-off, so (Ai^-1 - Ae)/dt_yr is the positive
operator whose interior block solves for the age that has 1 year per year of source and 0 at the surface.
A monthly circulation uses the mean of its 12 operators.
usage: steady_age_check.py PREPARED [OCIM2 name, default CTL_He]
       steady_age_check.py --age PREPARED OUT.nc   (any circulation: write the age, print a summary)
"""
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fabmtmm.petscio import read_mat
from fabmtmm.prepared import _names, read_prepared

SECONDS_PER_YEAR = 365.25 * 86400  # TR is per 365.25-day year (ocim_step_matrices), whatever the model year
DIRECT_MAX = 1_000_000  # SuperLU fill on a larger 3-D grid outgrows a workstation's memory


def column_blocks(A, start, length):
    return [A[s:s + n, s:s + n].toarray() for s, n in zip(start, length)]


def prepared_age(path, rtol=1e-8):
    p = read_prepared(path)
    g = p.grid
    start, length = g.column_start, g.column_length
    M = 0
    for ae, ai in zip(_names("Ae", p.n_matrices), _names("Ai", p.n_matrices)):
        Ai = read_mat(p.path / ai).tocsr()
        Ainv = sp.block_diag([np.linalg.inv(b) for b in column_blocks(Ai, start, length)], format="csr")
        del Ai
        M = M + (Ainv - read_mat(p.path / ae).tocsr())
        del Ainv
    M = M / (p.n_matrices * p.dt / SECONDS_PER_YEAR)  # = -TR, averaged over the months
    inner = g.point_k > 0
    A = M[inner][:, inner].tocsr()
    del M
    b = np.ones(A.shape[0])
    age = np.zeros(g.npoint)
    if g.npoint <= DIRECT_MAX:
        age[inner] = spla.spsolve(A.tocsc(), b)
        return g, age
    # GMRES on the exact operator, preconditioned by an incomplete LU of it without the round-off of the dense
    # column inverses: entries below 1e-8 of their row's diagonal (a clear gap). Column block-Jacobi stalled.
    d = np.repeat(np.abs(A.diagonal()), np.diff(A.indptr))
    C = A.copy()
    C.data[np.abs(C.data) < 1e-8 * d] = 0
    C.eliminate_zeros()
    del d
    ilu = spla.spilu(C.tocsc(), drop_tol=1e-4, fill_factor=10)
    del C
    P = spla.LinearOperator(A.shape, ilu.solve)
    cycles = [0]

    def progress(x):  # once per restart cycle of 200 iterations
        cycles[0] += 1
        res = np.linalg.norm(A @ x - b) / np.linalg.norm(b)
        print(f"GMRES: cycle {cycles[0]}, relative residual {res:.2e}", file=sys.stderr, flush=True)

    x, info = spla.gmres(A, b, M=P, rtol=rtol, restart=200, maxiter=50, callback=progress, callback_type="x")
    res = np.linalg.norm(A @ x - b) / np.linalg.norm(b)
    print(f"GMRES: info {info}, relative residual {res:.2e} (rtol {rtol:g})", file=sys.stderr)
    if info != 0:
        raise RuntimeError(f"GMRES did not converge (info {info}, residual {res:.2e})")
    age[inner] = x
    return g, age


def pyocim_age(g, name):
    import pyocim  # only the OCIM2 comparison needs it

    o = pyocim.load_ocim2(name)
    k, j, i = np.unravel_index(o.grid.iwet, o.grid.shape)
    return pyocim.ideal_age(o.transport)[np.lexsort((k, i, j))]  # prepared order


def compare(path, name="CTL_He"):
    g, age = prepared_age(path)
    ref = pyocim_age(g, name)
    old = ref > 10
    return float(np.max(np.abs(age[old] - ref[old]) / ref[old])), float(ref.max())


def write_age(path, out):
    import xarray as xr

    g, age = prepared_age(path)
    v = g.volume
    print(f"volume-mean age {np.sum(age * v) / v.sum():.1f} y, oldest {age.max():.0f} y")
    xr.Dataset({"age": (("z", "lat", "lon"), g.from_points(age), {"units": "year"})},
               coords={"z": (g.z_interface[:-1] + g.z_interface[1:]) / 2}).to_netcdf(out)


if __name__ == "__main__":
    if sys.argv[1] == "--age":
        write_age(*sys.argv[2:4])
    else:
        d, amax = compare(*sys.argv[1:])
        print(f"max relative difference over points older than 10 y: {d:.3e} (oldest age {amax:.0f} y)")

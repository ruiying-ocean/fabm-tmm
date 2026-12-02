"""Reorder OceanTransportMatrixBuilder (OTMB) matrices into the prepared point order."""

import numpy as np
import scipy.sparse
import xarray as xr

from .convert_ocim import split_by_column

SECONDS_PER_YEAR = 365.25 * 86400


def otmb_order(Lwet, nx, ny, nz):
    """Return (perm, nwet, k, j, i): perm maps OTMB order to prepared order (columns in (j, i) order,
    surface first); k, j, i are 0-based in prepared order. Lwet is 1-based, i fastest then j then k."""
    L = np.asarray(Lwet) - 1
    i, j, k = L % nx, (L // nx) % ny, L // (nx * ny)
    perm = np.lexsort((k, i, j))
    nwet = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(nwet, (j, i), 1)
    k, j, i = k[perm], j[perm], i[perm]
    n = nwet[nwet > 0]
    column = np.repeat(np.arange(len(n)), n)
    if (k != np.arange(len(perm)) - (np.cumsum(n) - n)[column]).any():
        raise ValueError("OTMB wet columns are not contiguous from the surface")
    return perm, nwet, k, j, i


def read_T(path):
    """Read one month's T (OTMB order, s^-1, dc/dt = -T c): returns (T, Lwet, (nx, ny, nz))."""
    with xr.open_dataset(path) as ds:
        i, j, v, Lwet = (ds[n].values for n in ("i", "j", "v", "Lwet"))
        dims = tuple(int(ds.attrs[a]) for a in ("nx", "ny", "nz"))
    N = len(Lwet)
    T = scipy.sparse.coo_array((v, (i - 1, j - 1)), shape=(N, N)).tocsr()  # duplicates are summed
    return T, Lwet, dims


def pick_dt(TRs, column, volume, candidates=(28800.0, 14400.0, 7200.0)):
    """Largest candidate dt (s) that keeps the explicit step stable for every TR (1/yr, prepared order)."""
    limit = max(np.abs(split_by_column(TR, column, volume)[1].diagonal()).max() for TR in TRs)
    for dt in sorted(candidates, reverse=True):
        if dt / SECONDS_PER_YEAR * limit < 1:
            return float(dt)
    raise ValueError(f"no candidate dt is stable; need dt < {SECONDS_PER_YEAR / limit:.3g} s")


def surface_row_error(Ae, is_surface):
    """(max, mean) of |row sum - 1| over surface points."""
    err = np.abs(np.asarray(Ae[is_surface].sum(axis=1)).ravel() - 1)
    return float(err.max()), float(err.mean())

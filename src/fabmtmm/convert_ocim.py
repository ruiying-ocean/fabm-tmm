"""Convert the OCIM2 annual-mean transport operator into explicit/implicit step matrices."""

import logging

import numpy as np
import scipy.sparse
import xarray as xr

from .prepared import PreparedGrid, write_prepared

log = logging.getLogger(__name__)


def split_by_column(TR, column_of_point, volume):
    """Split TR (1/yr, dc/dt = TR c) into (V, H): V holds the off-diagonals inside a water column,
    H the others. Each part gets the diagonal that makes it conserve sum(volume * c)."""
    C = scipy.sparse.coo_array(TR)
    same = (C.row != C.col) & (column_of_point[C.row] == column_of_point[C.col])
    other = (C.row != C.col) & ~same
    parts = []
    for keep in (same, other):
        M = scipy.sparse.coo_array((C.data[keep], (C.row[keep], C.col[keep])), shape=C.shape).tocsr()
        d = -np.asarray(M.T @ volume).ravel() / volume
        parts.append((M + scipy.sparse.diags_array(d)).tocsr())
    return parts[0], parts[1]


def ocim_step_matrices(TR, column_of_point, volume, dt_seconds):
    """Return (Ae, Ai) = (I + dt H, (I - dt V)^-1), the latter from a dense inverse per column."""
    dt_yr = dt_seconds / (365.25 * 86400)  # pyocim.transport.SECONDS_PER_YEAR
    V, H = split_by_column(TR, column_of_point, volume)
    limit = np.abs(H.diagonal()).max()
    if dt_yr * limit >= 1:
        raise ValueError(f"explicit step unstable: dt_yr*max|diag(H)| = {dt_yr * limit:.3g} >= 1; "
                         f"use dt < {365.25 * 24 / limit:.3g} h")
    n = len(volume)
    Ae = (scipy.sparse.identity(n, format="csr") + dt_yr * H).tocsr()
    A = (scipy.sparse.identity(n, format="csr") - dt_yr * V).tocsr()
    edges = np.concatenate([[0], np.flatnonzero(np.diff(column_of_point)) + 1, [n]])
    blocks = [np.linalg.inv(A[a:b, a:b].toarray()) for a, b in zip(edges[:-1], edges[1:])]
    Ai = scipy.sparse.block_diag(blocks, format="csr")
    log.info("Ai: %d of %d entries are negative", int((Ai.data < 0).sum()), Ai.nnz)
    return Ae, Ai


def convert_ocim(outdir, variant="CTL_He", dt=28800.0, year_days=360.0):
    import pyocim

    o = pyocim.load_ocim2(variant)
    og = o.grid
    k, j, i = np.unravel_index(og.iwet, og.shape)
    perm = np.lexsort((k, i, j))  # TR order -> prepared order (columns in (lat, lon) order, surface first)
    nwet = np.zeros(og.shape[1:], dtype=np.int32)
    np.add.at(nwet, (j, i), 1)
    wet_k = k[perm]
    column = np.repeat(np.arange(int((nwet > 0).sum())), nwet[nwet > 0])
    start = np.cumsum(nwet[nwet > 0]) - nwet[nwet > 0]
    if (wet_k != np.arange(len(perm)) - start[column]).any():
        raise ValueError("OCIM wet columns are not contiguous from the surface")
    grid = PreparedGrid(
        np.asarray(og.lon), np.asarray(og.lat),
        np.append(og.depth_top, og.depth_bottom[-1]), nwet,
        np.asarray(og.area)[nwet > 0], np.asarray(og.dz)[k, j, i][perm], np.asarray(og.volume)[k, j, i][perm],
    )
    TR = o.TR.tocsr()[perm][:, perm]
    Ae, Ai = ocim_step_matrices(TR, column, grid.volume, dt)
    attrs = {"source": f"OCIM2 {variant} (DeVries & Holzer 2019) via pyocim",
             "license": "see https://tdevries.eri.ucsb.edu/models-and-data-products/"}
    forcing = xr.Dataset({
        name: (("z", "lat", "lon"), grid.from_points(np.asarray(o.fields[name].values)[k, j, i][perm]), attrs)
        for name in ("temperature", "salinity")
    })
    write_prepared(outdir, grid, [Ae], [Ai], dt, attrs["source"], forcing, year_days)

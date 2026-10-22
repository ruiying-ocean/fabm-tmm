"""Steady ideal age from a prepared OCIM circulation versus pyocim's own, as an end-to-end check of the conversion.

Ai^-1 (dense inverse per water column) minus Ae is -dt_yr*TR up to round-off, so (Ai^-1 - Ae)/dt_yr is the positive
operator whose interior block solves for the age that has 1 year per year of source and 0 at the surface.
usage: steady_age_check.py PREPARED [OCIM2 name, default CTL_He]
"""
import sys

import numpy as np
import pyocim
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fabmtmm.petscio import read_mat
from fabmtmm.prepared import read_prepared


def prepared_age(path):
    p = read_prepared(path)
    g = p.grid
    Ae, Ai = (read_mat(p.path / n).tocsr() for n in ("Ae", "Ai"))
    start, length = g.column_start, g.column_length
    blocks = [np.linalg.inv(Ai[s:s + n, s:s + n].toarray()) for s, n in zip(start, length)]
    M = (sp.block_diag(blocks, format="csr") - Ae) / (p.dt / pyocim.SECONDS_PER_YEAR)  # = -TR; TR is per pyocim year (365.25 d), not the 360-day model year
    inner = g.point_k > 0
    age = np.zeros(g.npoint)
    age[inner] = spla.spsolve(M[inner][:, inner].tocsc(), np.ones(inner.sum()))
    return g, age


def pyocim_age(g, name):
    o = pyocim.load_ocim2(name)
    k, j, i = np.unravel_index(o.grid.iwet, o.grid.shape)
    return pyocim.ideal_age(o.transport)[np.lexsort((k, i, j))]  # prepared order


def compare(path, name="CTL_He"):
    g, age = prepared_age(path)
    ref = pyocim_age(g, name)
    old = ref > 10
    return float(np.max(np.abs(age[old] - ref[old]) / ref[old])), float(ref.max())


if __name__ == "__main__":
    d, amax = compare(*sys.argv[1:])
    print(f"max relative difference over points older than 10 y: {d:.3e} (oldest age {amax:.0f} y)")

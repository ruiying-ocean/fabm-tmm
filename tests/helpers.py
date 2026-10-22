import numpy as np
import scipy.sparse

from fabmtmm.prepared import PreparedGrid

R_EARTH = 6.371e6


def toy_grid():
    lon = np.array([5.0, 15.0, 25.0, 35.0])
    lat = np.array([-10.0, 0.0, 10.0])
    z_interface = np.array([0.0, 10.0, 30.0, 60.0, 100.0])
    nwet = np.array([[0, 1, 2, 0], [3, 4, 0, 2], [0, 1, 3, 0]], dtype=np.int32)
    dlon = np.radians(10.0)
    band = np.sin(np.radians(lat + 5)) - np.sin(np.radians(lat - 5))
    area2d = R_EARTH**2 * dlon * band[:, None] * np.ones(lon.size)
    dz = np.concatenate([np.diff(z_interface)[:n] for n in nwet[nwet > 0]])
    area = area2d[nwet > 0]
    return PreparedGrid(lon, lat, z_interface, nwet, area, dz, np.repeat(area, nwet[nwet > 0]) * dz)


def conservative_operator(grid, seed):
    """Per-year TR = Vol^-1 (F - diag(F 1)) with F symmetric and positive, so v'TR = 0 and TR 1 = 0."""
    rng = np.random.default_rng(seed)
    index = {}  # (j, i, k) -> point
    for p in range(grid.npoint):
        index[grid.column_j[p], grid.column_i[p], grid.point_k[p]] = p
    pairs = [(p, index[j + dj, i + di, k + dk]) for (j, i, k), p in index.items()
             for dj, di, dk in [(0, 0, 1), (0, 1, 0), (1, 0, 0)] if (j + dj, i + di, k + dk) in index]
    p, q = np.array(pairs).T
    f = rng.uniform(1, 2, p.size) * 5 * (grid.volume[p] + grid.volume[q]) / 2
    F = scipy.sparse.coo_array((f, (p, q)), shape=(grid.npoint,) * 2)
    F = F + F.T
    L = F - scipy.sparse.diags_array(np.asarray(F.sum(axis=1)).ravel())
    return (scipy.sparse.diags_array(1 / grid.volume) @ L).tocsr()


def fake_profile_config(grid):
    """A one-rank getProfileConfig() dict (0-based local indices)."""
    n = grid.column_length.astype(np.int32)
    return {"useProfiles": True, "lSize": int(n.sum()), "lNumProfiles": grid.ncol, "totalNumProfiles": grid.ncol,
            "lProfileLength": n, "lStartIndices": (grid.column_start).astype(np.int32),
            "lEndIndices": (grid.column_start + n - 1).astype(np.int32)}


def serial_columns(grid):
    from mpi4py import MPI

    from fabmtmm.columns import LocalColumns

    return LocalColumns(grid, fake_profile_config(grid), MPI.COMM_SELF)

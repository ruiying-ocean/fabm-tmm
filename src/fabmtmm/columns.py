"""This rank's water columns as FABM (nz, ncol) arrays, and sums that do not depend on the decomposition."""

import numpy as np


class LocalColumns:
    def __init__(self, grid, profile_config, comm):
        n = int(profile_config["lNumProfiles"])
        if comm.allreduce(n, op=min) == 0:  # tmm4py gives some ranks zero profiles; all ranks must stop
            raise RuntimeError("more MPI ranks than water columns")
        self.comm = comm
        self.nz = grid.nz
        self.ncol = n
        self.first_column = comm.exscan(n) or 0
        cols = slice(self.first_column, self.first_column + n)
        length = grid.column_length[cols]
        start = grid.column_start[cols]
        p0 = start[0]
        self.npoint = int(length.sum())
        # tmm4py's lStartIndices are 0-based and local to the rank
        assert np.array_equal(profile_config["lStartIndices"], start - p0), "tmm4py profiles differ from prepared grid"
        assert np.array_equal(profile_config["lProfileLength"], length)
        pts = slice(p0, p0 + self.npoint)
        self._starts = start - p0
        self.point_column = np.repeat(np.arange(n), length)
        self.k = grid.point_k[pts]
        self.bottom_index = length.astype(np.int32)
        self.mask = (np.arange(self.nz)[:, None] < length[None, :]).astype(np.int32)
        self.volume = grid.volume[pts]
        self.area = grid.area[cols]
        self.bottom_depth = grid.bottom_depth[cols]
        self.latitude = grid.lat[np.nonzero(grid.nwet > 0)[0]][cols]
        self.h = self.from_fabm_zeros()
        self.to_fabm(grid.dz[pts], self.h)
        self.depth = self.from_fabm_zeros()
        self.to_fabm(grid.depth[pts], self.depth)

    def from_fabm_zeros(self):
        return np.zeros((self.nz, self.ncol))

    def to_fabm(self, vec, out):
        out[self.k, self.point_column] = vec

    def from_fabm(self, arr):
        return np.asarray(arr)[self.k, self.point_column]

    def column_sums(self, values):
        return np.add.reduceat(np.asarray(values, dtype=float), self._starts, axis=1)

    def global_column_sums(self, per_column):
        values = np.ascontiguousarray(per_column, dtype=float)
        if self.comm.size == 1:
            return values.sum(axis=1)
        from mpi4py import MPI

        if not hasattr(self, "_sum_counts"):
            counts = self.comm.gather(self.ncol, root=0)
            self._sum_counts = np.array(counts, dtype=np.int64) if counts is not None else None
        nfield = values.shape[0]
        if self.comm.rank == 0:
            received = np.empty((self._sum_counts.sum(), nfield))
            target = (received, self._sum_counts * nfield, None, MPI.DOUBLE)
        else:
            target = None
        self.comm.Gatherv(np.ascontiguousarray(values.T), target, root=0)
        if self.comm.rank == 0:
            # Contiguous rows keep NumPy's original summation order, independent of the rank count.
            total = np.ascontiguousarray(received.T).sum(axis=1)
        else:
            total = np.empty(nfield)
        self.comm.Bcast(total, root=0)
        return total

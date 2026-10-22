"""Batched C++ transport with persistent buffers and selective, asynchronous MPI exchange."""
import ctypes
import functools
import sys
from pathlib import Path

import numpy as np

from .inputs import monthly_weights
from .petscio import read_mat
from .prepared import _names


@functools.lru_cache(maxsize=1)
def _kernels():
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    path = Path(__file__).with_name("libtmm_cpp" + suffix)
    if not path.exists():
        raise RuntimeError("C++ transport library is missing; build it with ./dev_rebuild.sh")
    lib = ctypes.CDLL(str(path))
    i64, i32, real = ctypes.c_int64, ctypes.c_int, ctypes.c_double
    array = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))
    longs, ints, doubles = array(np.int64), array(np.int32), array(np.float64)
    for name, args in {
        "tmm_product": [i64, i32, longs, ints, doubles, doubles, real, doubles, doubles],
        "tmm_pack_rows": [i64, i32, longs, doubles, doubles],
        "tmm_to_fabm": [i64, i32, i64, longs, doubles, doubles],
        "tmm_add_biology": [i64, i32, i64, longs, doubles, doubles, doubles],
        "tmm_prepare_repair": [i64, i32, i64, longs, doubles, doubles, doubles, doubles],
        "tmm_finish_repair": [i64, i32, i64, longs, doubles, doubles, doubles, doubles],
        "tmm_scale": [i64, i32, doubles, doubles],
    }.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = args, None
    return lib


def profile_config(grid, comm):
    """Assign whole columns by their midpoint in wet-point order, as in TMM's default partition."""
    owners = ((grid.column_start + 0.5 * grid.column_length) * comm.size / grid.npoint).astype(int)
    columns = np.flatnonzero(owners == comm.rank)
    start = grid.column_start[columns]
    return {"lNumProfiles": columns.size, "lStartIndices": start - (start[0] if start.size else 0),
            "lProfileLength": grid.column_length[columns]}


class _Matrix:
    def __init__(self, prepared, base, bounds, tracers, comm):
        from mpi4py import MPI

        self.comm, self.tracers = comm, tracers
        first, last = bounds[comm.rank:comm.rank + 2]
        self.rows = int(last - first)
        matrices = [read_mat(prepared.path / name, (first, last)) for name in _names(base, prepared.n_matrices)]
        for a in matrices:
            if a.shape != (self.rows, prepared.grid.npoint):
                raise ValueError(f"{base}: matrix dimensions do not match the prepared grid")
            a.check_format(full_check=True)  # the C++ kernels trust these offsets and column indices
            a.sum_duplicates()
        pattern = matrices[0]
        same_pattern = all(np.array_equal(a.indptr, pattern.indptr) and np.array_equal(a.indices, pattern.indices)
                           for a in matrices[1:])
        if same_pattern:
            self.values = np.stack([a.data for a in matrices])
        else:
            pattern = pattern.copy()
            pattern.data.fill(1.0)
            for a in matrices[1:]:
                other = a.copy()
                other.data.fill(1.0)
                pattern = pattern + other
            keys = lambda a: np.repeat(np.arange(self.rows, dtype=np.int64), np.diff(a.indptr)) * a.shape[1] + a.indices
            positions = keys(pattern)
            self.values = np.zeros((len(matrices), pattern.nnz))
            for values, a in zip(self.values, matrices):
                values[np.searchsorted(positions, keys(a))] = a.data
        self.offsets = np.ascontiguousarray(pattern.indptr, dtype=np.int64)
        required = np.unique(pattern.indices).astype(np.int64)
        remote = required[(required < first) | (required >= last)]
        owners = np.searchsorted(bounds[1:], remote, side="right")
        receive_counts = np.bincount(owners, minlength=comm.size).astype(np.int64)
        send_counts = np.empty_like(receive_counts)
        comm.Alltoall(receive_counts, send_counts)
        requested = np.empty(send_counts.sum(), dtype=np.int64)
        comm.Alltoallv([remote, receive_counts, None, MPI.INT64_T], [requested, send_counts, None, MPI.INT64_T])
        self.send_indices = requested - first
        self.send = np.empty((requested.size, tracers))
        self.x = np.empty((self.rows + remote.size, tracers))
        self.local = self.x[:self.rows]
        self.receive_buffer = (self.x[self.rows:], receive_counts * tracers, None, MPI.DOUBLE)
        self.send_buffer = (self.send, send_counts * tracers, None, MPI.DOUBLE)
        self.exchange = comm.allreduce(bool(remote.size), op=MPI.LOR)
        lookup = np.empty(prepared.grid.npoint, dtype=np.int32)
        lookup[first:last] = np.arange(self.rows)
        lookup[remote] = self.rows + np.arange(remote.size)
        self.indices = np.ascontiguousarray(lookup[pattern.indices], dtype=np.int32)
        self.request = None
        self.lib = _kernels()

    def begin(self):
        if self.exchange:
            self.lib.tmm_pack_rows(self.send_indices.size, self.tracers, self.send_indices, self.local, self.send)
            self.request = self.comm.Ialltoallv(self.send_buffer, self.receive_buffer)

    def wait(self):
        if self.request is not None:
            self.request.Wait()
            self.request = None

    def multiply(self, t, out):
        self.wait()
        i0, i1, w = monthly_weights(t) if len(self.values) == 12 else (0, 0, 0.0)
        self.lib.tmm_product(self.rows, self.tracers, self.offsets, self.indices,
                             self.values[i0], self.values[i1], w, self.x, out)


class CppTransport:
    def __init__(self, prepared, columns, tracers):
        if prepared.n_matrices not in (1, 12):
            raise ValueError("C++ transport needs one steady or twelve monthly matrix pairs")
        if tracers < 1:
            raise ValueError("C++ transport needs at least one interior tracer")
        bounds = np.r_[0, np.cumsum(columns.comm.allgather(columns.npoint))]
        self.explicit = _Matrix(prepared, "Ae", bounds, tracers, columns.comm)
        self.implicit = _Matrix(prepared, "Ai", bounds, tracers, columns.comm)
        self.c = list(self.explicit.local.T)
        self.rows, self.tracers = columns.npoint, tracers
        self.shape = (tracers, columns.nz, columns.ncol)
        self.stride = columns.nz * columns.ncol
        self.wet = np.ascontiguousarray(columns.k * columns.ncol + columns.point_column, dtype=np.int64)
        self.columns = columns
        self.weighted = np.empty((tracers, columns.npoint))
        self.lib = _kernels()

    def begin(self, fabm):
        if fabm.shape != self.shape or not fabm.flags.writeable:
            raise ValueError(f"expected writable FABM state with shape {self.shape}")
        self.explicit.begin()
        self.lib.tmm_to_fabm(self.rows, self.tracers, self.stride, self.wet, self.explicit.local, fabm)

    def step(self, t, fabm):
        if fabm.shape != self.shape:
            raise ValueError(f"expected FABM state with shape {self.shape}")
        self.explicit.multiply(t, self.implicit.local)
        self.lib.tmm_add_biology(self.rows, self.tracers, self.stride, self.wet,
                                 fabm, self.explicit.local, self.implicit.local)
        self.implicit.begin()
        self.implicit.multiply(t, self.explicit.local)

    def repair(self, biology):
        """The shared repair algorithm, with fused transfers and identical NumPy column reductions."""
        m, cols = biology.model, self.columns
        self.lib.tmm_prepare_repair(self.rows, self.tracers, self.stride, self.wet, cols.volume,
                                    self.explicit.local, m.interior_state, self.weighted)
        before = cols.column_sums(self.weighted)
        m.check_state(True)
        self.lib.tmm_finish_repair(self.rows, self.tracers, self.stride, self.wet, cols.volume,
                                   m.interior_state, self.explicit.local, self.weighted)
        after = cols.column_sums(self.weighted)
        before, after = np.split(cols.global_column_sums(np.vstack([before, after])), 2)
        scale = np.divide(before, after, out=np.ones_like(before), where=(before > 0.0) & (after > 0.0))
        self.lib.tmm_scale(self.rows, self.tracers, scale, self.explicit.local)

"""Read and write PETSc binary files, the format of TMM's transport matrices. Big-endian, no PETSc import."""

import numpy as np
import scipy.sparse

MAT_CLASSID = 1211216
VEC_CLASSID = 1211214


def _read(f, dtype, count, path):
    arr = np.fromfile(f, dtype, count)
    if arr.size != count:
        raise ValueError(f"{path}: file is truncated (expected {count} {np.dtype(dtype)} values)")
    return arr


def _check_classid(header, classid, path):
    if header[0] != classid:
        raise ValueError(f"{path}: not a PETSc file of the expected type (classid {header[0]})")


def write_mat(path, A):
    A = scipy.sparse.csr_array(A, copy=True)
    A.sum_duplicates()  # also sorts the column indices within each row
    M, N = A.shape
    with open(path, "wb") as f:
        np.array([MAT_CLASSID, M, N, A.nnz], ">i4").tofile(f)
        np.diff(A.indptr).astype(">i4").tofile(f)
        A.indices.astype(">i4").tofile(f)
        A.data.astype(">f8").tofile(f)


def read_mat(path, rows=None):
    with open(path, "rb") as f:
        header = _read(f, ">i4", 4, path)
        _check_classid(header, MAT_CLASSID, path)
        M, N, nnz = (int(x) for x in header[1:])
        rowlens = _read(f, ">i4", M, path)
        start, stop = (0, M) if rows is None else rows
        if not 0 <= start <= stop <= M:
            raise ValueError(f"{path}: row interval {rows} outside matrix with {M} rows")
        skip = int(rowlens[:start].sum())
        count = int(rowlens[start:stop].sum())
        offset = f.tell()
        f.seek(offset + 4 * skip)
        indices = _read(f, ">i4", count, path)
        f.seek(offset + 4 * nnz + 8 * skip)
        values = _read(f, ">f8", count, path)
        rowlens = rowlens[start:stop]
    indptr = np.concatenate([[0], np.cumsum(rowlens)])
    return scipy.sparse.csr_array(
        (values.astype(float), indices.astype(np.int32), indptr), shape=(stop - start, N)
    )


def write_vec(path, x):
    x = np.asarray(x)
    with open(path, "wb") as f:
        np.array([VEC_CLASSID, x.size], ">i4").tofile(f)
        x.astype(">f8").tofile(f)


def read_vec(path):
    with open(path, "rb") as f:
        header = _read(f, ">i4", 2, path)
        _check_classid(header, VEC_CLASSID, path)
        return _read(f, ">f8", int(header[1]), path).astype(float)


def write_int_list(path, values):
    values = np.asarray(values)
    with open(path, "wb") as f:
        np.array([values.size], ">i4").tofile(f)
        values.astype(">i4").tofile(f)


def write_raw_doubles(path, values):
    np.asarray(values).astype(">f8").tofile(path)

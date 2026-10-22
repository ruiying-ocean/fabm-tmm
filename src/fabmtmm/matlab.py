"""Readers for MATLAB files of Khatiwala-format TMM packages (v7.3/HDF5 and older v5)."""

import os

import h5py
import numpy as np
import scipy.io
import scipy.sparse


# load_mat and read_config are ported from fabmos (src/fabmos/transport/tmm.py: _load_mat, _read_config)
def read_config(fn):
    if not os.path.isfile(fn):
        raise FileNotFoundError(f"Configuration file {fn} does not exist")
    config = {}
    try:
        # MATLAB >= 7.3 format (HDF5)
        with h5py.File(fn) as ds:
            for k in ds.keys():
                v = np.squeeze(ds[k][...])
                if v.dtype == "<u2":
                    v = bytes(v[:]).decode("utf16")
                config[k] = v
    except OSError:
        # MATLAB < 7.3 format
        for k, v in scipy.io.loadmat(fn).items():
            if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, "U"):
                v = str(v[0])
            config[k] = v
    for k in ("fixEmP", "rescaleForcing", "useAreaWeighting"):
        config[k] = (config[k] != 0).any()
    return config


def load_mat(fn, *names, dtype=None, slc=(Ellipsis,)):
    if not os.path.isfile(fn):
        raise FileNotFoundError(f"File {fn} does not exist")
    values = []
    try:
        # MATLAB >= 7.3 format (HDF5)
        with h5py.File(fn) as ds:
            for name in names:
                values.append(np.asarray(ds[name][slc], dtype=dtype))
    except OSError:
        # MATLAB < 7.3 format: column-major arrays come back reversed, so transpose
        name2values = scipy.io.loadmat(fn, variable_names=names)
        for name in names:
            values.append(name2values[name].T[slc])

    def _process(data):
        while data.ndim and data.shape[0] == 1:
            data = data[0, ...]
        return data

    values = [_process(v) for v in values]
    return values[0] if len(names) == 1 else tuple(values)


def read_sparse(fn, name):
    """A MATLAB sparse matrix as csc_array; HDF5 stores it as a group with data, ir, jc (CSC)."""
    try:
        with h5py.File(fn) as ds:
            g = ds[name]
            jc = np.asarray(g["jc"], dtype=np.intp)
            return scipy.sparse.csc_array(
                (np.asarray(g["data"]), np.asarray(g["ir"], dtype=np.intp), jc), (jc.size - 1,) * 2
            )
    except OSError:
        return scipy.sparse.csc_array(scipy.io.loadmat(fn, variable_names=(name,))[name])

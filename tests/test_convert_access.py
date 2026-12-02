import netCDF4
import numpy as np
import pytest
import scipy.sparse

from fabmtmm.convert_access import otmb_order, pick_dt, read_T, surface_row_error
from fabmtmm.convert_ocim import ocim_step_matrices

NX, NY, NZ = 3, 2, 4
DEPTHS = {(0, 0): 4, (1, 0): 2, (2, 0): 1, (0, 1): 3, (1, 1): 4, (2, 1): 2}  # (i, j) -> wet levels


def lwet(order="otmb"):
    """OTMB order is column-major over (i, j, k): k slowest."""
    L = [i + NX * j + NX * NY * k for k in range(NZ) for j in range(NY) for i in range(NX) if k < DEPTHS[i, j]]
    return np.array(L, dtype=np.int64) + 1


def prepared_columns():
    return np.repeat(np.arange(6), [DEPTHS[i, j] for j in range(NY) for i in range(NX)])


def test_otmb_order_matches_prepared_order():
    perm, nwet, k, j, i = otmb_order(lwet(), NX, NY, NZ)
    assert nwet.dtype == np.int32 and nwet.shape == (NY, NX)
    assert nwet.tolist() == [[4, 2, 1], [3, 4, 2]]
    expect = [(j_, i_, k_) for j_ in range(NY) for i_ in range(NX) for k_ in range(DEPTHS[i_, j_])]
    assert list(zip(j, i, k)) == expect


def test_otmb_order_rejects_column_with_gap():
    L = np.array([1, 1 + NX * NY * 2])  # wet at k=0 and k=2 only
    with pytest.raises(ValueError, match="contiguous"):
        otmb_order(L, NX, NY, NZ)


def conservative_T(n, v, rng, scale=1e-8):
    M = scipy.sparse.random_array((n, n), density=0.3, rng=rng).toarray() * scale
    np.fill_diagonal(M, 0)
    T = -M
    T[np.diag_indices(n)] = (v @ M) / v  # v @ T == 0
    return scipy.sparse.csr_array(T)


def test_converted_matrices_conserve():
    rng = np.random.default_rng(0)
    n = len(lwet())
    v = rng.uniform(1, 2, n)
    T = conservative_T(n, v, rng)
    assert abs(v @ T).max() < 1e-12
    perm, *_ = otmb_order(lwet(), NX, NY, NZ)
    Tp = T[perm][:, perm]
    Ae, Ai = ocim_step_matrices(-Tp * (365.25 * 86400), prepared_columns(), v[perm], 28800.0)
    vp = v[perm]
    assert np.allclose(vp @ Ae, vp) and np.allclose(vp @ Ai, vp)


def test_pick_dt_takes_largest_stable():
    TR = scipy.sparse.csr_array(np.array([[-1500.0, 1500.0], [1500.0, -1500.0]]))
    assert pick_dt([TR], np.array([0, 1]), np.ones(2)) == 14400.0


def test_pick_dt_raises_when_none_stable():
    TR = scipy.sparse.csr_array(np.array([[-1e5, 1e5], [1e5, -1e5]]))
    with pytest.raises(ValueError, match="dt"):
        pick_dt([TR], np.array([0, 1]), np.ones(2))


def test_surface_row_error_zero_for_row_conserving():
    T = scipy.sparse.csr_array(np.array([[-2.0, 2.0, 0], [1.0, -1.0, 0], [0, 3.0, -3.0]]))
    Ae = scipy.sparse.identity(3, format="csr") - 1e-3 * T
    mx, mean = surface_row_error(Ae, np.array([True, True, False]))
    assert (mx, mean) == pytest.approx((0.0, 0.0), abs=1e-14)
    assert type(mx) is float and type(mean) is float


def test_read_T_roundtrip(tmp_path):
    L = lwet()
    n = len(L)
    i = np.array([1, 2, 2, 2], dtype=np.int64)
    j = np.array([1, 2, 1, 1], dtype=np.int64)  # duplicate (2, 1) summed
    v = np.array([1.0, 2.0, 0.5, 0.25])
    with netCDF4.Dataset(tmp_path / "T.nc", "w") as nc:
        nc.createDimension("nnz", 4)
        nc.createDimension("N", n)
        for name, data, dt in (("i", i, "i8"), ("j", j, "i8"), ("v", v, "f8")):
            nc.createVariable(name, dt, "nnz")[:] = data
        nc.createVariable("Lwet", "i8", "N")[:] = L
        nc.nx, nc.ny, nc.nz, nc.otmb_version = NX, NY, NZ, "test"
    T, Lw, dims = read_T(tmp_path / "T.nc")
    assert T.shape == (n, n) and dims == (NX, NY, NZ) and (Lw == L).all()
    assert T[1, 0] == 0.75 and T[0, 0] == 1.0 and T[1, 1] == 2.0

import numpy as np
import pytest
import xarray as xr

from fabmtmm.convert_ocim import convert_ocim, ocim_step_matrices, split_by_column
from fabmtmm.prepared import check_prepared, read_prepared
from helpers import conservative_operator, toy_grid


def test_split_reproduces_and_conserves():
    g = toy_grid(); TR = conservative_operator(g, 0); col = np.repeat(np.arange(g.ncol), g.column_length)
    V, H = split_by_column(TR, col, g.volume)
    assert abs(V + H - TR).max() < 1e-14 * abs(TR).max()
    for M in (V, H):
        assert np.abs(M.T @ g.volume).max() < 1e-14 * np.abs(g.volume * M.diagonal()).max()


def test_step_matrices_conserve_and_stay_in_columns():
    g = toy_grid(); TR = conservative_operator(g, 0); col = np.repeat(np.arange(g.ncol), g.column_length)
    Ae, Ai = ocim_step_matrices(TR, col, g.volume, 28800.0)
    for M in (Ae, Ai):
        assert np.abs(M.T @ g.volume - g.volume).max() < 1e-13 * g.volume.max()
    r, c = Ai.nonzero(); assert (col[r] == col[c]).all()


def test_unstable_step_refused():
    g = toy_grid(); TR = 1e6 * conservative_operator(g, 0); col = np.repeat(np.arange(g.ncol), g.column_length)
    with pytest.raises(ValueError, match="explicit"):
        ocim_step_matrices(TR, col, g.volume, 28800.0)


@pytest.mark.data
def test_ocim2_ctl_he(tmp_path):
    import pyocim
    o = pyocim.load_ocim2("CTL_He"); TR = o.TR.tocsr()
    convert_ocim(tmp_path, "CTL_He", 28800.0)
    p = read_prepared(tmp_path); assert p.grid.npoint == 200160
    chk = check_prepared(tmp_path)
    assert chk["Ae_mass"] < 1e-13 and chk["Ai_mass"] < 1e-12
    # max|diag(H)| of the split, in prepared order
    g = p.grid
    k, j, i = np.unravel_index(o.grid.iwet, o.grid.shape)
    perm = np.lexsort((k, i, j))
    col = np.repeat(np.arange(g.ncol), g.column_length)
    _, H = split_by_column(TR[perm][:, perm], col, g.volume)
    assert abs(np.abs(H.diagonal()).max() - 581.367) < 0.01


@pytest.mark.data
def test_ocim2_ordering_against_source(tmp_path):
    import pyocim
    from fabmtmm.petscio import read_mat
    o = pyocim.load_ocim2("CTL_He"); TR = o.TR.tocsr()
    convert_ocim(tmp_path, "CTL_He", 28800.0)
    g = read_prepared(tmp_path).grid
    k, j, i = np.unravel_index(o.grid.iwet, o.grid.shape)  # (k, j, i) of each TR row
    wet_cols = np.flatnonzero((g.nwet > 0).ravel())

    def prepared_index(r):  # independent of the converter's sort: column rank, then depth
        col = np.searchsorted(wet_cols, j[r] * g.nwet.shape[1] + i[r])
        assert g.column_j[g.column_start[col]] == j[r] and g.column_i[g.column_start[col]] == i[r]
        return g.column_start[col] + k[r]

    # temperature and salinity at spread-out points equal the source
    forcing = xr.open_dataset(tmp_path / "forcing.nc")
    for r in np.linspace(0, len(k) - 1, 9).astype(int):
        for name in ("temperature", "salinity"):
            assert forcing[name].values[k[r], j[r], i[r]] == o.fields[name].values[k[r], j[r], i[r]]
        p = prepared_index(r)
        assert (g.point_k[p], g.column_j[p], g.column_i[p]) == (k[r], j[r], i[r])
        assert g.dz[p] == o.grid.dz[k[r], j[r], i[r]]

    # the matrices relate the same physical points as TR does
    dt_yr = 28800.0 / pyocim.transport.SECONDS_PER_YEAR
    Ae, Ai = read_mat(tmp_path / "Ae"), read_mat(tmp_path / "Ai")
    C = TR.tocoo(); same = (j[C.row] == j[C.col]) & (i[C.row] == i[C.col]) & (C.row != C.col)
    between = np.flatnonzero(~same & (C.row != C.col))
    for n in between[np.linspace(0, between.size - 1, 12).astype(int)]:
        ra, rb = C.row[n], C.col[n]
        assert Ae[prepared_index(ra), prepared_index(rb)] == pytest.approx(dt_yr * C.data[n], rel=1e-12)
    inside = np.flatnonzero(same)
    for n in inside[np.linspace(0, inside.size - 1, 12).astype(int)]:
        pa, pb = prepared_index(C.row[n]), prepared_index(C.col[n])
        assert Ae[pa, pb] == 0 and Ai[pa, pb] != 0

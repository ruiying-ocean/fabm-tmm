import numpy as np
import pytest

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

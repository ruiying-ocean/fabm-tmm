import numpy as np
import scipy.sparse
import pytest

from fabmtmm.petscio import read_mat, read_vec, write_int_list, write_mat, write_vec


def test_mat_roundtrip_and_petsc4py(tmp_path):
    A = scipy.sparse.random(50, 50, density=0.1, format="csr", random_state=0) + scipy.sparse.eye(50)
    write_mat(tmp_path / "A", A)
    assert (read_mat(tmp_path / "A") != A).nnz == 0
    PETSc = pytest.importorskip("petsc4py.PETSc")  # the cross-check with PETSc itself, where it is installed
    M = PETSc.Mat().load(PETSc.Viewer().createBinary(str(tmp_path / "A"), "r"))
    assert np.array_equal(M.getValuesCSR()[2], A.sorted_indices().data)


def test_vec_and_int_list(tmp_path):
    write_vec(tmp_path / "v", np.arange(5.0))
    assert np.array_equal(read_vec(tmp_path / "v"), np.arange(5.0))
    write_int_list(tmp_path / "g", np.array([1, 4]))
    assert np.fromfile(tmp_path / "g", ">i4").tolist() == [2, 1, 4]


def test_read_local_matrix_rows(tmp_path):
    a = scipy.sparse.random(13, 17, density=0.3, format="csr", random_state=5)
    write_mat(tmp_path / "A", a)
    for rows in ((0, 4), (4, 13), (13, 13)):
        local = read_mat(tmp_path / "A", rows)
        np.testing.assert_array_equal(local.toarray(), a[rows[0]:rows[1]].toarray())
    with pytest.raises(ValueError, match="row interval"):
        read_mat(tmp_path / "A", (0, 14))

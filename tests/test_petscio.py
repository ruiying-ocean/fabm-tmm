import numpy as np
import scipy.sparse
from petsc4py import PETSc

from fabmtmm.petscio import read_mat, read_vec, write_int_list, write_mat, write_vec


def test_mat_roundtrip_and_petsc4py(tmp_path):
    A = scipy.sparse.random(50, 50, density=0.1, format="csr", random_state=0) + scipy.sparse.eye(50)
    write_mat(tmp_path / "A", A)
    assert (read_mat(tmp_path / "A") != A).nnz == 0
    M = PETSc.Mat().load(PETSc.Viewer().createBinary(str(tmp_path / "A"), "r"))
    assert np.array_equal(M.getValuesCSR()[2], A.sorted_indices().data)


def test_vec_and_int_list(tmp_path):
    write_vec(tmp_path / "v", np.arange(5.0))
    assert np.array_equal(read_vec(tmp_path / "v"), np.arange(5.0))
    write_int_list(tmp_path / "g", np.array([1, 4]))
    assert np.fromfile(tmp_path / "g", ">i4").tolist() == [2, 1, 4]

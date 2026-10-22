from pathlib import Path

import pytest


@pytest.mark.parametrize("ranks,tracers,months", [(1, 1, 1), (3, 4, 1), (1, 43, 12), (3, 43, 12)])
def test_cpp_transport_matches_scipy(mpiexec, tmp_path, ranks, tracers, months):
    result = mpiexec(ranks, Path(__file__).with_name("mpi_cpp_transport.py"), tmp_path, tracers, months, check=False)
    assert result.returncode == 0, result.stderr
    assert "C++ transport agrees with SciPy" in result.stdout

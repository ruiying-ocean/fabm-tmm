import os
import subprocess
import sys
from pathlib import Path

import pytest

ENV = Path.home() / ".local/share/mamba/envs/fabm-tmm"
MPIEXEC = os.environ.get("MPIEXEC", str(ENV / "bin/mpiexec"))
PY = os.environ.get("PY", sys.executable)


def pytest_collection_modifyitems(config, items):
    if os.environ.get("FABMTMM_DATA_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="set FABMTMM_DATA_TESTS=1 to run real-data tests")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def mpiexec():
    def run(n, script, *args, check=True):
        return subprocess.run(
            [MPIEXEC, "-n", str(n), PY, str(script), *map(str, args)],
            capture_output=True,
            text=True,
            check=check,
            timeout=600,  # an MPI deadlock fails the test instead of hanging the suite
        )

    return run


@pytest.fixture
def planktom_dir():
    """The fabm-planktom checkout named by FABMTMM_PLANKTOM; tests that need it are skipped when it is unset."""
    path = os.environ.get("FABMTMM_PLANKTOM")
    if not path:
        pytest.skip("set FABMTMM_PLANKTOM to a fabm-planktom checkout to run the PlankTOM tests")
    return Path(path).expanduser()

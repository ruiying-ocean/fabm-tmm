import os
import subprocess
import sys
from pathlib import Path

import pytest

from fabmtmm import institutes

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


def external_institute(name):
    """Source directory of an institute from outside FABM; the test is skipped unless FABMTMM_INSTITUTES names it."""
    path = institutes.from_environment().get(name)
    if path is None:
        pytest.skip(f"needs the external FABM institute {name}: add {name}=PATH to {institutes.VARIABLE} and rebuild")
    return Path(path)


@pytest.fixture
def planktom_dir():
    """A fabm-planktom checkout: the source of the external institute uea."""
    return external_institute("uea")

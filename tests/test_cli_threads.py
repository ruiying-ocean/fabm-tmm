import os
import subprocess
import sys

NAMES = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]


def _openblas(**extra):
    env = {k: v for k, v in os.environ.items() if k not in NAMES} | extra
    code = "import fabmtmm.cli, os; print(os.environ['OPENBLAS_NUM_THREADS'])"
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout.strip()


def test_thread_defaults_set_before_numpy():
    assert _openblas() == "1"
    assert _openblas(OPENBLAS_NUM_THREADS="3") == "3"

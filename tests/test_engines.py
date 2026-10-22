from pathlib import Path

import pyfabm
import pytest
import fabmtmm

ENGINE_SCRIPT = Path(__file__).parent / "engine_tmm4py.py"


def test_tmm4py_two_ranks_with_python_state(tmp_path, mpiexec):
    out = mpiexec(2, ENGINE_SCRIPT, tmp_path).stdout
    assert "min 15.0 max 15.0" in out


def test_pyfabm_loads_planktom(planktom_dir):
    try:
        model = pyfabm.Model(
            str(planktom_dir / "testcases/fabm_tmm_uvic.yaml"),
            shape=(19, 3),
            libname=fabmtmm.LIBNAME,
        )
    except Exception as e:
        # pip install -e . replaces the library with one that lacks the uea models
        pytest.fail(f"cannot load PlankTOM; library lacks uea models? run ./dev_rebuild.sh ({e})")
    assert len(model.interior_state_variables) == 43
    assert len(model.bottom_state_variables) == 10
    assert [q.name for q in model.conserved_quantities] == [
        "total_silicate", "total_iron", "total_carbon", "total_nitrogen", "total_phosphorus"]

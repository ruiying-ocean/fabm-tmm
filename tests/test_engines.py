import pyfabm
import pytest
import fabmtmm

def test_pyfabm_loads_planktom(planktom_dir):
    try:
        model = pyfabm.Model(
            str(planktom_dir / "testcases/fabm_tmm_uvic.yaml"),
            shape=(19, 3),
            libname=fabmtmm.LIBNAME,
        )
    except Exception as e:
        # FABMTMM_INSTITUTES names uea, but the library may have been built while it did not
        pytest.fail(f"cannot load PlankTOM; library lacks the uea models? run python setup.py build_ext --inplace ({e})")
    assert len(model.interior_state_variables) == 43
    assert len(model.bottom_state_variables) == 10
    assert [q.name for q in model.conserved_quantities] == [
        "total_silicate", "total_iron", "total_carbon", "total_nitrogen", "total_phosphorus"]

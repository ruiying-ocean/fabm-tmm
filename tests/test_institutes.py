import os

import pytest

from fabmtmm import institutes


def test_unset_or_empty_names_no_institutes():
    assert institutes.from_environment({}) == {}
    assert institutes.parse("  ") == {}


def test_entries_keep_their_order_and_paths_become_absolute():
    found = institutes.parse("uea=~/fabm-planktom \n  foo=relative/dir")
    assert list(found) == ["uea", "foo"]
    assert found["uea"] == os.path.join(os.path.expanduser("~"), "fabm-planktom")
    assert found["foo"] == os.path.abspath("relative/dir")


@pytest.mark.parametrize("text", ["uea", "uea=", "=path", "UEA=path", "1abc=path", "a-b=path", "uea=a uea=b"])
def test_malformed_entries_are_refused(text):
    with pytest.raises(ValueError, match="FABMTMM_INSTITUTES"):
        institutes.parse(text)


def test_cmake_args_name_every_institute_and_its_source():
    assert institutes.cmake_args({"uea": "/src/uea", "foo": "/src/foo"}) == [
        "-DFABM_EXTRA_INSTITUTES=uea;foo", "-DFABM_UEA_BASE=/src/uea", "-DFABM_FOO_BASE=/src/foo"]


def test_cmake_args_clear_an_earlier_choice_when_there_are_none():
    # a build directory caches FABM_EXTRA_INSTITUTES: it must be passed, empty, to drop institutes built before
    assert institutes.cmake_args({}) == ["-DFABM_EXTRA_INSTITUTES="]

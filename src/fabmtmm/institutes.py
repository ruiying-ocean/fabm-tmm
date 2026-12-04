"""FABM institutes from outside FABM, compiled into the FABM library at build time.

FABMTMM_INSTITUTES names them as whitespace-separated institute=path entries, for example
"myinst=~/my-fabm-models other=/opt/other": each path is the source directory of an institute, the directory with its
CMakeLists.txt. Read by setup.py when the library is built, and by the tests that need an external institute."""
import os
import re

VARIABLE = "FABMTMM_INSTITUTES"


def parse(text):
    """{institute: absolute source directory}, in the order given. The directories are not checked here."""
    found = {}
    for entry in text.split():
        name, _, path = entry.partition("=")
        if not path or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError(f"{VARIABLE}: {entry!r} is not institute=path, with a lower-case institute name")
        if name in found:
            raise ValueError(f"{VARIABLE}: institute {name!r} is named twice")
        found[name] = os.path.abspath(os.path.expanduser(path))
    return found


def from_environment(environ=os.environ):
    return parse(environ.get(VARIABLE, ""))


def cmake_args(institutes):
    """FABM's CMake options for them. FABM_EXTRA_INSTITUTES is always passed, empty when there are none, because a
    build directory keeps it: otherwise a rebuild would keep institutes that are no longer named."""
    return ([f"-DFABM_EXTRA_INSTITUTES={';'.join(institutes)}"]
            + [f"-DFABM_{name.upper()}_BASE={path}" for name, path in institutes.items()])

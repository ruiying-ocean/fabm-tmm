import glob
import os
import sys
import subprocess
from setuptools import setup

HERE = os.path.abspath(os.path.dirname(__file__))
FABM_BASE = os.path.join(HERE, "extern/fabm")
sys.path.insert(0, os.path.join(FABM_BASE, "src/drivers/python"))
sys.path.insert(0, os.path.join(HERE, "src"))

from build_cmake import CMakeExtension, bdist_wheel, CMakeBuild
from fabmtmm import institutes

os.environ.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", str(os.cpu_count() or 1))

# Optional: institutes from outside FABM, named by FABMTMM_INSTITUTES (see fabmtmm/institutes.py)
try:
    external = institutes.from_environment()
except ValueError as e:
    sys.exit(str(e))
for name, path in external.items():
    if not os.path.isfile(os.path.join(path, "CMakeLists.txt")):
        sys.exit(f"{institutes.VARIABLE}: {path}, the source of institute {name}, has no CMakeLists.txt")


class Build(CMakeBuild):
    def build_extension(self, ext):
        # the library may come from another build directory, with other models: cmake would think it up to date
        destination = os.path.dirname(os.path.abspath(self.get_ext_fullpath(ext.name)))
        for old in glob.glob(os.path.join(destination, f"lib{ext.name.rsplit('.', 1)[-1]}.*")):
            os.remove(old)
        if ext.name != "fabmtmm.tmm_cpp":
            return super().build_extension(ext)
        build_dir = os.path.join(self.build_temp, ext.name)
        subprocess.check_call(["cmake", "-S", "src/fabmtmm/native", "-B", build_dir,
                               f"-DTMM_CPP_DIR={destination}", "-DCMAKE_BUILD_TYPE=Release"])
        subprocess.check_call(["cmake", "--build", build_dir, "--config", "Release"])


setup(
    # pyfabm is pure Python; its own install would also compile two FABM libraries that fabm-tmm does not use
    packages=["fabmtmm", "pyfabm", "pyfabm.utils"],
    package_dir={"": "src", "pyfabm": "extern/fabm/src/pyfabm"},
    ext_modules=[
        CMakeExtension(
            "fabmtmm.fabm_tmm",
            "-DPYFABM_DEFINITIONS=_FABM_DIMENSION_COUNT_=2;_FABM_DEPTH_DIMENSION_INDEX_=2;_FABM_MASK_TYPE_=integer;_FABM_MASKED_VALUE_=0;_FABM_BOTTOM_INDEX_=-1",
            *institutes.cmake_args(external),
        ),
        CMakeExtension("fabmtmm.tmm_cpp"),
    ],
    cmdclass={"bdist_wheel": bdist_wheel, "build_ext": Build},
    zip_safe=False,
)

import glob
import os
import sys
import subprocess
from setuptools import setup

FABM_BASE = os.path.join(os.path.abspath(os.path.dirname(__file__)), "extern/fabm")
sys.path.insert(0, os.path.join(FABM_BASE, "src/drivers/python"))

from build_cmake import CMakeExtension, bdist_wheel, CMakeBuild

os.environ.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", str(os.cpu_count() or 1))

# Optional: fabm-planktom's uea (PlankTOM) models, from the checkout FABMTMM_PLANKTOM names. Both options are passed
# even when it is unset, so that an existing build directory does not keep an earlier choice.
planktom = os.environ.get("FABMTMM_PLANKTOM", "")
if planktom:
    planktom = os.path.abspath(os.path.expanduser(planktom))
    if not os.path.isdir(planktom):
        sys.exit(f"FABMTMM_PLANKTOM={planktom} is not a directory")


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
            f"-DFABM_EXTRA_INSTITUTES={'uea' if planktom else ''}",
            f"-DFABM_UEA_BASE={planktom}",
        ),
        CMakeExtension("fabmtmm.tmm_cpp"),
    ],
    cmdclass={"bdist_wheel": bdist_wheel, "build_ext": Build},
    zip_safe=False,
)

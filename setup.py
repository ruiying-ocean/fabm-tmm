import os
import sys
import subprocess
from setuptools import setup

FABM_BASE = os.path.join(os.path.abspath(os.path.dirname(__file__)), "extern/fabm")
sys.path.insert(0, os.path.join(FABM_BASE, "src/drivers/python"))

from build_cmake import CMakeExtension, bdist_wheel, CMakeBuild


class Build(CMakeBuild):
    def build_extension(self, ext):
        if ext.name != "fabmtmm.tmm_cpp":
            return super().build_extension(ext)
        build_dir = os.path.join(self.build_temp, ext.name)
        destination = os.path.dirname(os.path.abspath(self.get_ext_fullpath(ext.name)))
        subprocess.check_call(["cmake", "-S", "src/fabmtmm/native", "-B", build_dir,
                               f"-DTMM_CPP_DIR={destination}", "-DCMAKE_BUILD_TYPE=Release"])
        subprocess.check_call(["cmake", "--build", build_dir, "--config", "Release"])


setup(
    packages=["fabmtmm"],
    package_dir={"": "src"},
    ext_modules=[
        CMakeExtension(
            "fabmtmm.fabm_tmm",
            "-DPYFABM_DEFINITIONS=_FABM_DIMENSION_COUNT_=2;_FABM_DEPTH_DIMENSION_INDEX_=2;_FABM_MASK_TYPE_=integer;_FABM_MASKED_VALUE_=0;_FABM_BOTTOM_INDEX_=-1",
        ),
        CMakeExtension("fabmtmm.tmm_cpp"),
    ],
    cmdclass={"bdist_wheel": bdist_wheel, "build_ext": Build},
    zip_safe=False,
)

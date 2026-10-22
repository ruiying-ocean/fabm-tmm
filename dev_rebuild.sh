#!/bin/sh
# Fast incremental rebuild of the FABM library (fabm_tmm) with the uea models.
#
# pip install -e . runs cmake in a throwaway directory; this script keeps the
# build state under .dev-build/ so later runs recompile only changed sources.
# fabmtmm is an editable install, so Python loads the library written to
# src/fabmtmm. pip install -e . overwrites it with a library without uea:
# delete src/fabmtmm/libfabm_*, then run ./dev_rebuild.sh again.

set -e

ROOT=$(cd "$(dirname "$0")" && pwd)
SRC=$ROOT/extern/fabm/src/drivers/python
DEST=$ROOT/src/fabmtmm
BUILDDIR=$ROOT/.dev-build/fabm_tmm
flags='-DPYFABM_DEFINITIONS=_FABM_DIMENSION_COUNT_=2;_FABM_DEPTH_DIMENSION_INDEX_=2;_FABM_MASK_TYPE_=integer;_FABM_MASKED_VALUE_=0;_FABM_BOTTOM_INDEX_=-1'

if [ ! -f "$BUILDDIR/CMakeCache.txt" ]; then
    echo ">>> Configuring fabm_tmm"
    cmake -B "$BUILDDIR" -S "$SRC" \
          -DPYFABM_NAME=fabm_tmm \
          -DPYFABM_DIR="$DEST" \
          -DCMAKE_BUILD_TYPE=Release \
          -DFABM_EXTRA_INSTITUTES=uea \
          -DFABM_UEA_BASE="$HOME/fabm-planktom-fabmtmm" \
          "$flags"
fi
echo ">>> Building fabm_tmm"
cmake --build "$BUILDDIR" --config Release --parallel

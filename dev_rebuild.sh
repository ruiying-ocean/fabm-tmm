#!/bin/sh
# Fast incremental rebuild of the FABM library (fabm_tmm); fabm-planktom's uea (PlankTOM) models are built in
# when FABMTMM_PLANKTOM names a fabm-planktom checkout.
#
# pip install -e . runs cmake in a throwaway directory; this script keeps the
# build state under .dev-build/ so later runs recompile only changed sources.
# fabmtmm is an editable install, so Python loads the library written to
# src/fabmtmm. pip install -e . overwrites it with a library without uea, so
# this script deletes the library first; the relink is cheap.
# Needs the fabm-tmm env (override with FABMTMM_ENV) and, on macOS, the SDK path.

set -e

ENVDIR=${FABMTMM_ENV:-$HOME/.local/share/mamba/envs/fabm-tmm}
[ -d "$ENVDIR/bin" ] && PATH=$ENVDIR/bin:$PATH
for tool in cmake gfortran; do
    command -v $tool >/dev/null || { echo "$tool not found: set FABMTMM_ENV to the fabm-tmm env" >&2; exit 1; }
done
if [ "$(uname)" = Darwin ] && [ -z "$SDKROOT" ]; then
    SDKROOT=$(xcrun --show-sdk-path) || { echo "xcrun failed: install the Xcode command line tools" >&2; exit 1; }
    export SDKROOT
fi

ROOT=$(cd "$(dirname "$0")" && pwd)
SRC=$ROOT/extern/fabm/src/drivers/python
DEST=$ROOT/src/fabmtmm
BUILDDIR=$ROOT/.dev-build/fabm_tmm
flags='-DPYFABM_DEFINITIONS=_FABM_DIMENSION_COUNT_=2;_FABM_DEPTH_DIMENSION_INDEX_=2;_FABM_MASK_TYPE_=integer;_FABM_MASKED_VALUE_=0;_FABM_BOTTOM_INDEX_=-1'

if [ -n "$FABMTMM_PLANKTOM" ] && [ ! -d "$FABMTMM_PLANKTOM" ]; then
    echo "FABMTMM_PLANKTOM=$FABMTMM_PLANKTOM is not a directory" >&2; exit 1
fi
echo ">>> Configuring fabm_tmm (uea models: ${FABMTMM_PLANKTOM:-none})"
# configured every time, so setting or changing FABMTMM_PLANKTOM takes effect; unchanged sources are not recompiled
cmake -B "$BUILDDIR" -S "$SRC" \
      -DPYFABM_NAME=fabm_tmm \
      -DPYFABM_DIR="$DEST" \
      -DCMAKE_BUILD_TYPE=Release \
      -DFABM_EXTRA_INSTITUTES="${FABMTMM_PLANKTOM:+uea}" \
      -DFABM_UEA_BASE="$FABMTMM_PLANKTOM" \
      "$flags" > /dev/null
rm -f "$DEST"/libfabm_*  # the library of a pip install -e . may have other models
echo ">>> Building fabm_tmm"
cmake --build "$BUILDDIR" --config Release --parallel

echo ">>> Building C++ transport"
cmake -S "$ROOT/src/fabmtmm/native" -B "$ROOT/.dev-build/tmm_cpp" \
      -DTMM_CPP_DIR="$DEST" -DCMAKE_BUILD_TYPE=Release
cmake --build "$ROOT/.dev-build/tmm_cpp" --config Release --parallel

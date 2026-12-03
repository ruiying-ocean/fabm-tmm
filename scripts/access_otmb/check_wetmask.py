"""Check that OTMB's wet cells (Lwet in OTMB_DIR/T_01.nc) are the cells where CLIM_DIR/volcello.nc is finite and > 0.

    python check_wetmask.py OTMB_DIR CLIM_DIR
"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

from fabmtmm.convert_access import otmb_order, read_T

otmb, clim = map(Path, sys.argv[1:3])
_, Lwet, dims = read_T(otmb / "T_01.nc")
otmb_order(Lwet, *dims)  # raises unless the wet columns are contiguous from the surface
with xr.open_dataset(clim / "volcello.nc") as ds:
    v = ds.volcello.values
wet = np.zeros(v.size, bool)
wet[Lwet - 1] = True  # Lwet is 1-based with i fastest: C order of (lev, j, i)
expected = np.isfinite(v) & (v > 0)
differ = int((wet.reshape(v.shape) != expected).sum())
print(f"wet cells: Lwet {len(Lwet)}, volcello {int(expected.sum())}, differing {differ}")
assert differ == 0

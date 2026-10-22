"""Conservative (area-weighted) regridding of regular lat/lon fields onto a prepared grid."""

import numpy as np


def edges_from_centres(c, lo=None, hi=None):
    """Midpoint cell edges; the outer ones are extrapolated and clipped to [lo, hi]."""
    c = np.asarray(c, float)
    e = np.concatenate([[1.5 * c[0] - 0.5 * c[1]], (c[1:] + c[:-1]) / 2, [1.5 * c[-1] - 0.5 * c[-2]]])
    return np.clip(e, lo, hi)


def _overlap(a, b):
    """(n_target, n_source) overlap of the intervals between consecutive edges; either order."""
    a0, a1 = np.minimum(a[:-1], a[1:]), np.maximum(a[:-1], a[1:])
    b0, b1 = np.minimum(b[:-1], b[1:]), np.maximum(b[:-1], b[1:])
    return np.clip(np.minimum(a1[:, None], b1[None]) - np.maximum(a0[:, None], b0[None]), 0, None)


def conservative(values, lat_edges_s, lon_edges_s, grid, fill=True):
    """Area-weighted mean of the finite source cells in each target cell; NaN on dry columns.

    With fill, wet cells without source data take the value of the nearest (great circle) wet cell with data.
    """
    values = np.asarray(values, float)
    lat_e = np.radians(edges_from_centres(grid.lat, -90, 90))
    lon_e = edges_from_centres(grid.lon)
    wlat = _overlap(np.sin(lat_e), np.sin(np.radians(lat_edges_s)))
    lon_s = np.asarray(lon_edges_s, float)
    wlon = sum(_overlap(lon_e, lon_s + s) for s in (-360.0, 0.0, 360.0))  # periodic
    finite = np.isfinite(values)
    num = wlat @ np.where(finite, values, 0.0) @ wlon.T
    den = wlat @ finite.astype(float) @ wlon.T
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, num / den, np.nan)
    wet = grid.nwet > 0
    out = np.where(wet, out, np.nan)
    if fill:
        lat2, lon2 = np.meshgrid(np.radians(grid.lat), np.radians(grid.lon), indexing="ij")
        xyz = np.stack([np.cos(lat2) * np.cos(lon2), np.cos(lat2) * np.sin(lon2), np.sin(lat2)], -1)
        for idx in np.ndindex(out.shape[:-2]):
            o = out[idx]
            have = wet & np.isfinite(o)
            need = wet & ~have
            if need.any() and have.any():
                chord = np.linalg.norm(xyz[need][:, None] - xyz[have][None], axis=-1)  # monotone in angle
                o[need] = o[have][chord.argmin(axis=1)]
    return out

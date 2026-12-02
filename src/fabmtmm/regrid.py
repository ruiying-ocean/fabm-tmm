"""Conservative (area-weighted) regridding of regular lat/lon fields onto a prepared grid."""

import numpy as np
from scipy.spatial import cKDTree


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


def _unit_vectors(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)


def nearest_cell(lat, lon, geolat, geolon):
    """Flat index into geolat.ravel() of the nearest (great circle) cell for each point of lat, lon."""
    tree = cKDTree(_unit_vectors(geolat, geolon).reshape(-1, 3))  # chord is monotone in angle
    return tree.query(_unit_vectors(np.asarray(lat, float), np.asarray(lon, float)))[1]


def _curvilinear(values, lat_edges_s, lon_edges_s, grid):
    """Weighted mean of the finite source cells whose centre is nearest to each target cell (dry targets dropped)."""
    lat_edges_s, lon_edges_s = np.asarray(lat_edges_s, float), np.asarray(lon_edges_s, float)
    lat_c = (lat_edges_s[:-1] + lat_edges_s[1:]) / 2
    dlon = (np.diff(lon_edges_s) + 180) % 360 - 180  # edges may wrap through the dateline
    lon_c = lon_edges_s[:-1] + dlon / 2
    w = np.abs(np.diff(np.sin(np.radians(lat_edges_s))))[:, None] * np.abs(np.radians(dlon))[None]
    cell = nearest_cell(*(a.ravel() for a in np.meshgrid(lat_c, lon_c, indexing="ij")), grid.geolat, grid.geolon)
    w = w.ravel()
    n = grid.geolat.size
    flat = values.reshape(-1, w.size)
    out = np.full((flat.shape[0], n), np.nan)
    for k, v in enumerate(flat):
        f = np.isfinite(v)
        num = np.bincount(cell[f], w[f] * v[f], n)
        den = np.bincount(cell[f], w[f], n)
        out[k] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    return out.reshape(values.shape[:-2] + grid.geolat.shape)


def conservative(values, lat_edges_s, lon_edges_s, grid, fill=True):
    """Area-weighted mean of the finite source cells in each target cell; NaN on dry columns.

    With fill, wet cells without source data take the value of the nearest (great circle) wet cell with data.
    """
    values = np.asarray(values, float)
    if grid.geolat is not None:
        out = _curvilinear(values, lat_edges_s, lon_edges_s, grid)
    else:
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
        if grid.geolat is not None:
            xyz = _unit_vectors(grid.geolat, grid.geolon)
        else:
            xyz = _unit_vectors(*np.meshgrid(grid.lat, grid.lon, indexing="ij"))
        for idx in np.ndindex(out.shape[:-2]):
            o = out[idx]
            have = wet & np.isfinite(o)
            need = wet & ~have
            if need.any() and have.any():
                o[need] = o[have][cKDTree(xyz[have]).query(xyz[need])[1]]  # chord is monotone in angle
    return out

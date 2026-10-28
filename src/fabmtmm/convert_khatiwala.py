"""Convert a Khatiwala-format TMM package (MATLAB files) into the prepared-circulation format."""

import logging
import os

import numpy as np
import scipy.sparse
import xarray as xr

from .matlab import load_mat, read_config, read_sparse
from .prepared import PreparedGrid, write_prepared

log = logging.getLogger(__name__)

# (output name, file, variable, units)
FORCING_3D = [("temperature", "GCM/Theta_gcm.mat", "Tgcm", "degC"), ("salinity", "GCM/Salt_gcm.mat", "Sgcm", "PSU/1")]
# 2D: (output name, candidate files, variable, units), the first file present is read; GENIE packages (muffin.forge
# tools/package_tmm.py) name MEDUSA's input file GENIEX_input_data.mat
FORCING_2D = [
    ("wind_speed", ("BiogeochemData/wind_speed.mat",), "windspeed", "m s-1"),
    ("ice_area_fraction", ("BiogeochemData/ice_fraction.mat",), "Fice", "1"),
    ("shortwave", ("BiogeochemData/MEDUSA_input_data.mat", "BiogeochemData/GENIEX_input_data.mat"), "qsr", "W m-2"),
]


def convert_khatiwala(package_dir, outdir, dt=28800.0, periodic=True, year_days=360.0):
    root = str(package_dir)
    path = lambda *p: os.path.join(root, *p)
    config = read_config(path("config_data.mat"))
    for switch in ("fixEmP", "useAreaWeighting", "rescaleForcing"):
        if config[switch]:
            raise ValueError(f"{switch} is set in the package; the converter does not support it")
    gfile = path("grid.mat")
    lon, lat, dznom = (np.ravel(load_mat(gfile, n)) for n in ("x", "y", "dznom"))
    ideep = load_mat(gfile, "ideep", dtype=int)  # (y, x)
    dz3, dv3, da3 = (load_mat(gfile, n) for n in ("dz", "dv", "da"))  # (z, y, x)
    delta_t = float(load_mat(gfile, "deltaT"))
    nphys = dt / delta_t
    if abs(nphys - round(nphys)) > 1e-8 or round(nphys) < 1:
        raise ValueError(f"dt = {dt} s must be a multiple of the online step deltaT = {delta_t} s")

    nz = dz3.shape[0]
    wet3 = np.arange(nz)[:, None, None] < ideep  # (z, y, x)
    wetcol = ideep > 0
    # prepared order: wet columns in (y, x) order, surface first; TMM order: (z, y, x) C-order over wet points
    tmm_index = np.full(wet3.shape, -1)
    tmm_index[wet3] = np.arange(wet3.sum())
    order = np.moveaxis(tmm_index, 0, 2)[np.moveaxis(wet3, 0, 2)]  # TMM index of each prepared point
    Ir_pre = np.ravel(load_mat(path(str(config["matrixPath"]), "Data/profile_data.mat"), "Ir_pre", dtype=int))
    if Ir_pre.shape != order.shape or (Ir_pre - 1 != order).any():
        raise ValueError("Ir_pre in profile_data.mat does not match the wet-point order of grid.mat")

    jj, ii, kk = np.nonzero(np.moveaxis(wet3, 0, 2))  # prepared order
    grid = PreparedGrid(lon, lat, np.concatenate([[0.0], np.cumsum(dznom)]), np.where(wetcol, ideep, 0).astype(np.int32),
                        da3[0][wetcol], dz3[kk, jj, ii], dv3[kk, jj, ii])

    def matrices(fexp, fimp, nexp, nimp):
        Ae = Aexp_to_Ae(read_sparse(fexp, nexp))
        Ai = scipy.sparse.identity(order.size, format="csr")
        A = read_sparse(fimp, nimp).tocsr()[order][:, order]
        for _ in range(round(nphys)):
            Ai = (Ai @ A).tocsr()
        return Ae, Ai

    def Aexp_to_Ae(Aexp):  # Aexp is per second
        return (scipy.sparse.identity(order.size, format="csr") + dt * Aexp.tocsr()[order][:, order]).tocsr()

    if periodic:
        pairs = [matrices(path(f"{config['explicitMatrixFileBase']}_{m:02d}.mat"),
                          path(f"{config['implicitMatrixFileBase']}_{m:02d}.mat"), "Aexp", "Aimp") for m in range(1, 13)]
    else:
        pairs = [matrices(path(f"{config['explicitAnnualMeanMatrixFile']}.mat"),
                          path(f"{config['implicitAnnualMeanMatrixFile']}.mat"), "Aexpms", "Aimpms")]
    Ae, Ai = [list(m) for m in zip(*pairs)]

    forcing = {}
    for name, f, var, units in FORCING_3D:
        v = np.where(wet3, load_mat(path(f), var), np.nan)
        forcing[name] = (("time", "z", "lat", "lon"), v, {"units": units, "source": f"{f}:{var}"})
    for name, files, var, units in FORCING_2D:
        f = next((f for f in files if os.path.exists(path(f))), files[0])  # none present: load_mat reports the first
        v = np.where(wetcol, load_mat(path(f), var), np.nan)
        forcing[name] = (("time", "lat", "lon"), v, {"units": units, "source": f"{f}:{var}"})

    # pe as in fabmos load_environment: from EmP, or from salinity relaxation when saltRelaxTimegcm is non-zero
    fwf = path("GCM/FreshWaterForcing_gcm.mat")
    tau = load_mat(fwf, "saltRelaxTimegcm")
    if np.any(tau):
        Srelax = load_mat(fwf, "Srelaxgcm")
        S0 = load_mat(path("GCM/Salt_gcm.mat"), "Sgcm")[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            pe = (1.0 - Srelax / S0) * (dz3[0] / float(tau))
        src = "salinity relaxation (Srelaxgcm)"
    else:
        pe = -load_mat(fwf, "EmPgcm")
        src = "-EmPgcm"
    pe = np.where(wetcol, pe, 0.0)
    pe = pe - (pe.mean(axis=0) * da3[0])[wetcol].sum() / da3[0][wetcol].sum()  # zero area-weighted global mean
    forcing["pe"] = (("time", "lat", "lon"), np.where(wetcol, pe, np.nan),
                     {"units": "m s-1", "source": f"GCM/FreshWaterForcing_gcm.mat: {src}, shifted to zero global mean"})

    source = f"Khatiwala-format TMM package {os.path.basename(os.path.normpath(root))}"
    write_prepared(outdir, grid, Ae, Ai, dt, source, xr.Dataset(forcing, attrs={"source": source}), year_days)

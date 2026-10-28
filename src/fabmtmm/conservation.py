"""Mass-conserving repair of negative concentrations and virtual freshwater flux; sums do not depend on the decomposition."""
import numpy as np


def repair(c, biology, columns):
    """Let FABM clip invalid tracer values, then rescale each tracer so the mass clipping added is taken back
    (as NEMO's trc_rad does). The transport matrices are not monotone, so each transport step makes some negative
    concentrations; clipping them without compensation would create mass. Works in place on the arrays in c.
    CppTransport.repair is the fused version the run uses; tests hold the two to the same bits.

    Only raised values are compensated: the target content is that of min(before, after), so what a model lowers
    on purpose in check_state (iow/age zeroing the surface age, values above a maximum) stays removed.
    Content is only preserved exactly for tracers that FABM clips at zero: rescaling moves values clipped at any
    other bound out of range again. FABM also clips surface- and bottom-attached state here, uncompensated.
    """
    volume = columns.volume
    biology.set_interior(c)
    biology.model.check_state(True)
    clipped = biology.get_interior()
    kept = columns.column_sums(np.array([volume * np.minimum(x, y) for x, y in zip(c, clipped)]))
    after = columns.column_sums(np.array([volume * y for y in clipped]))
    kept, after = np.split(columns.global_column_sums(np.vstack([kept, after])), 2)
    # shortcut: a tracer without positive content stays as clipped (not conserved), and compensation is global;
    # make it column-local if nonlocal fluxes matter
    scale = np.divide(kept, after, out=np.ones_like(kept), where=(kept > 0.0) & (after > 0.0))
    for x, y, s in zip(c, clipped, scale):
        np.multiply(y, s, out=x)


class VirtualFlux:
    """Dilute or concentrate the surface layer by precipitation minus evaporation (pe, m s-1, shifted to an
    area-weighted global mean of zero) without changing the global content of any tracer."""

    def __init__(self, pe, biology, columns):
        self.pe, self.columns = pe, columns
        self.select = np.flatnonzero(biology.virtual_flux_tracers)

    def apply(self, interior, t_years, dt):
        cols = self.columns
        pe = self.pe.at(t_years)
        area = cols.area
        total = cols.global_column_sums(np.vstack([area, area * pe]))
        pe = pe - total[1] / total[0]
        h = cols.h[0]
        scale = 1.0 - dt * pe / h
        w = h * area
        surface = interior[self.select, 0, :]  # a copy; written back below
        sums = cols.global_column_sums(np.vstack([surface * w, surface * (w * scale)]))
        before, after = np.split(sums, 2)
        ratio = np.divide(before, after, out=np.ones_like(before), where=after > 0.0)
        interior[self.select, 0, :] = surface * scale * ratio[:, None]

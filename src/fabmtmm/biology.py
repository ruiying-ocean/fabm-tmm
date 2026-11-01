"""A FABM model run through pyfabm on this rank's water columns, with forward-Euler substeps."""
import logging

import numpy as np
import pyfabm

from fabmtmm import LIBNAME
from fabmtmm.inputs import InputField

log = logging.getLogger(__name__)


class Biology:
    def __init__(self, yaml_path, columns, inputs, dt_bio, libname=LIBNAME, diagnostics=None, year_days=360.0,
                 redistribute=None):
        """redistribute: {horizontal diagnostic: horizontal dependency}, as fabmos request_redistribution without
        weights: each year's global integral of the diagnostic is fed back, the next year, evenly per unit area."""
        self.columns = columns
        self.dt_bio = float(dt_bio)
        self.year_seconds = year_days * 86400.0  # the length of the years in t_years
        nz, ncol = columns.nz, columns.ncol
        m = self.model = pyfabm.Model(str(yaml_path), shape=(nz, ncol), libname=libname)
        # FABM keeps references to everything linked: keep them alive and never rebind them
        self._mask = np.ascontiguousarray(columns.mask, dtype=np.intc)
        self._hmask = np.ascontiguousarray(columns.mask[0], dtype=np.intc)
        self._bottom = np.ascontiguousarray(columns.bottom_index, dtype=np.intc)
        self._h = np.ascontiguousarray(columns.h)
        m.link_mask(self._mask, self._hmask)
        m.link_bottom_index(self._bottom)
        m.link_cell_thickness(self._h)
        host = {"cell_thickness": columns.h, "depth": columns.depth, "pressure": columns.depth, "bottom_depth": columns.bottom_depth,
                "latitude": columns.latitude, "maximum_time_step": self.dt_bio}
        for name, value in host.items():
            try:
                m.dependencies.find(name).value = value
            except KeyError:
                pass  # model does not use it
        self._dynamic = []  # (linked array, InputField)
        for name, value in inputs.items():
            try:
                dep = m.dependencies.find(name)
            except KeyError:
                raise KeyError(f"input {name!r} is not a dependency of {yaml_path}; it has {[d.name for d in m.dependencies]}") from None
            if isinstance(value, InputField):
                dep.value = 0.0
                if dep.value.ndim == 0:
                    raise ValueError(f"input {name!r}: a field cannot feed a scalar dependency")
                self._dynamic.append((dep.value, value))
            else:
                dep.value = float(value)
        try:  # updated every substep, as pygetm does
            self._yearday = m.dependencies.find("number_of_days_since_start_of_the_year")
            self._yearday.value = 0.0
        except KeyError:
            self._yearday = None
        self._update_inputs(0.0)  # FABM is evaluated for totals before the first step: never on placeholder zeros
        self._redistribute = []  # (diagnostic variable, linked dependency array, sum of diagnostic x seconds this year)
        for source, target in (redistribute or {}).items():
            found = [v for v in m.horizontal_diagnostic_variables if v.name == source]
            if not found:
                raise KeyError(f"redistribute: {source!r} is not a horizontal diagnostic of {yaml_path}")
            dep = m.dependencies.find(target)
            dep.value = 0.0  # until the first year is complete, as fabmos's initial_value
            self._redistribute.append((found[0], dep.value, np.zeros(columns.ncol)))
        deps = list(m.interior_dependencies) + list(m.horizontal_dependencies) + list(m.scalar_dependencies)
        missing = [d.name for d in deps if d.required and d.value is None]
        if diagnostics is not None:
            for v in m.diagnostic_variables:
                v.save = v.output_name in diagnostics or v.part_of_state
        for v, _, _ in self._redistribute:
            v.save = True
        if not m.start() or missing:
            raise RuntimeError(f"FABM model {yaml_path} cannot start; unlinked required dependencies: {missing}; "
                               f"FABM says: {pyfabm.getError()}")
        self.interior_names = [v.output_name for v in m.interior_state_variables]
        self.bottom_names = [v.output_name for v in m.bottom_state_variables]
        self.virtual_flux_tracers = np.array([not v.no_precipitation_dilution for v in m.interior_state_variables], dtype=bool)
        self._sources = tuple(np.zeros_like(a) for a in (m.interior_state, m.surface_state, m.bottom_state))
        self._vm = np.zeros_like(m.interior_state)
        self._wet = columns.mask.astype(bool)
        self._inv_h = np.divide(1.0, columns.h, out=np.zeros_like(columns.h), where=self._wet)
        self._both_wet = self._wet[:-1] & self._wet[1:]  # interfaces between two wet cells
        self._total_area = columns.global_column_sums(columns.area[None])[0]

    def set_interior(self, c):
        if len(c) != len(self.interior_names):
            raise ValueError(f"expected {len(self.interior_names)} interior tracers, got {len(c)}")
        self.model.interior_state[:, self.columns.k, self.columns.point_column] = np.stack(c)

    def get_interior(self):
        return list(self.model.interior_state[:, self.columns.k, self.columns.point_column])

    def _update_inputs(self, t_years):
        if self._yearday is not None:
            self._yearday.value = (t_years % 1.0) * self.year_seconds / 86400.0
        for arr, field in self._dynamic:
            if arr.ndim == 2:
                self.columns.to_fabm(field.at(t_years), out=arr)
            else:
                np.copyto(arr, field.at(t_years))

    def step(self, c, t_years, nsub, vflux=None, sample=None):
        """Increments of the interior tracers over nsub Euler substeps from c. sample(k, dt_bio) is called in substep k
        once FABM's state, sources and diagnostics all belong to the state the substep starts from."""
        self.set_interior(c)
        self.advance(t_years, nsub, vflux, sample)
        return [new - old for new, old in zip(self.get_interior(), c)]

    def advance(self, t_years, nsub, vflux=None, sample=None):
        """Advance the state already linked to FABM; used by transport that reads the increment directly."""
        m = self.model
        states = (m.interior_state, m.surface_state, m.bottom_state)
        for k in range(nsub):
            t = t_years + k * self.dt_bio / self.year_seconds
            self._update_inputs(t)
            m.check_state(True)
            m.get_sources(t * self.year_seconds, out=self._sources)
            m.get_vertical_movement(self._vm)
            if np.any(self._vm):
                self._add_sinking(self._sources[0])
            if sample is not None:
                sample(k, self.dt_bio)
            if vflux is not None:  # after the sources, as in fabmos: both tendencies come from the same state
                vflux.apply(m.interior_state, t, self.dt_bio)
            for s, src in zip(states, self._sources):
                s += self.dt_bio * src
            if self._redistribute:
                for v, _, total in self._redistribute:
                    total += self.dt_bio * v.value
                t_end = t + self.dt_bio / self.year_seconds
                if np.floor(t_end + 1e-9) > np.floor(t + 1e-9):  # a year is complete
                    self._redistribute_year()

    def _add_sinking(self, src):
        """FABM vertical movement as fabmos applies it (pygetm vertical_advection_to_sources): first-order upwind, the
        velocity at an interface the mean of the cells either side, nothing through the surface or the bottom."""
        c = self.model.interior_state
        down = -0.5 * (self._vm[:, :-1] + self._vm[:, 1:]) * self._both_wet  # m s-1 towards the deeper cell
        courant = np.abs(down) * self.dt_bio * np.maximum(self._inv_h[:-1], self._inv_h[1:])
        if courant.max() > 1.0:
            raise RuntimeError(f"vertical movement crosses {courant.max():.2f} cells in one {self.dt_bio:g} s biology step; "
                               "explicit upwind needs at most 1: raise biology_substeps")
        flux = np.where(down > 0, c[:, :-1], c[:, 1:]) * down
        src[:, :-1] -= flux * self._inv_h[:-1]
        src[:, 1:] += flux * self._inv_h[1:]

    def _redistribute_year(self):
        cols = self.columns
        sums = cols.global_column_sums(np.stack([total * cols.area for _, _, total in self._redistribute]))
        for (v, target, total), s in zip(self._redistribute, sums):
            target[...] = s / (self._total_area * self.year_seconds)  # the year's mean, evenly per unit area
            total[...] = 0.0
            if cols.comm.rank == 0:
                log.info(f"redistribution: global mean {v.name} over the year = {target.flat[0]} {v.units}")

    def redistribution_state(self):
        """name -> (local (ncol,) array, units, long_name): what a restart must keep for the redistribution."""
        out = {}
        for v, target, total in self._redistribute:
            out[f"{v.output_name}_redistributed"] = (target, v.units, f"{v.long_name}, mean of the last complete year")
            out[f"{v.output_name}_year_sum"] = (total, f"({v.units}) s", f"{v.long_name}, summed over the year so far")
        return out

    def conserved_totals(self):
        """(long_name, units, total, mean) of the model's current state. Recomputes FABM diagnostics (calls get_sources),
        so call it after writing diagnostics and after set_interior(c) following transport."""
        m, cols = self.model, self.columns
        m.get_sources(0.0, out=self._sources)  # FABM only updates what the conserved sums read when sources are evaluated
        q = np.zeros((len(m.conserved_quantities), cols.ncol))
        m.get_conserved_quantities(out=q)
        total = cols.global_column_sums(q * cols.area)
        volume = cols.global_column_sums(cols.column_sums(cols.volume[None]))[0]
        return [(cq.long_name, cq.units, float(t), float(t / volume)) for cq, t in zip(m.conserved_quantities, total)]

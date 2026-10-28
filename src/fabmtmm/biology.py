"""A FABM model run through pyfabm on this rank's water columns, with forward-Euler substeps."""
import numpy as np
import pyfabm

from fabmtmm import LIBNAME
from fabmtmm.inputs import InputField


class Biology:
    def __init__(self, yaml_path, columns, inputs, dt_bio, libname=LIBNAME, diagnostics=None, year_days=360.0):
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
        deps = list(m.interior_dependencies) + list(m.horizontal_dependencies) + list(m.scalar_dependencies)
        missing = [d.name for d in deps if d.required and d.value is None]
        if diagnostics is not None:
            for v in m.diagnostic_variables:
                v.save = v.output_name in diagnostics or v.part_of_state
        if not m.start() or missing:
            raise RuntimeError(f"FABM model {yaml_path} cannot start; unlinked required dependencies: {missing}; "
                               f"FABM says: {pyfabm.getError()}")
        self.interior_names = [v.output_name for v in m.interior_state_variables]
        self.bottom_names = [v.output_name for v in m.bottom_state_variables]
        self.virtual_flux_tracers = np.array([not v.no_precipitation_dilution for v in m.interior_state_variables], dtype=bool)
        self._sources = tuple(np.zeros_like(a) for a in (m.interior_state, m.surface_state, m.bottom_state))
        self._vm = np.zeros_like(m.interior_state)
        self._wet = columns.mask.astype(bool)

    def set_interior(self, c):
        if len(c) != len(self.interior_names):
            raise ValueError(f"expected {len(self.interior_names)} interior tracers, got {len(c)}")
        self.model.interior_state[:, self.columns.k, self.columns.point_column] = np.stack(c)

    def get_interior(self):
        return list(self.model.interior_state[:, self.columns.k, self.columns.point_column])

    def _update_inputs(self, t_years):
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
            # checked every substep, the thorough choice: one extra FABM call, and a first-step check would miss state-dependent velocities
            m.get_vertical_movement(self._vm)
            if np.any(self._vm[:, self._wet] != 0):
                raise RuntimeError("FABM model has vertical movement; the host transports tracers, so sinking must be off")
            if sample is not None:
                sample(k, self.dt_bio)
            if vflux is not None:  # after the sources, as in fabmos: both tendencies come from the same state
                vflux.apply(m.interior_state, t, self.dt_bio)
            for s, src in zip(states, self._sources):
                s += self.dt_bio * src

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

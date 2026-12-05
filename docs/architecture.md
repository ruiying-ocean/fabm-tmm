# How fabm-tmm is put together

fabm-tmm is a FABM host, like NEMO, GOTM or ROMS, written in Python. It loads two compiled libraries, FABM for the
biology and a small C++ library for the transport, and runs the time loop itself. This page explains how the pieces
fit, starting with how FABM works with any host.

## FABM and its hosts

FABM couples biogeochemical models to physical models. It has no grid, time stepping, transport or file I/O: the host
owns those. FABM answers one question: given the state and environment of these cells now, how fast is each variable
changing? It returns rates per second, and the host integrates them.

```
 fabm.yaml                        Biogeochemical models ("institutes")
 ─────────                        ────────────────────────────────────
 instances:                       extern/fabm/src/models/<institute>/...
   npzd:                          or an institute outside FABM
     model: gotm/npzd   ───────►    each model extends type_base_model
     parameters: {...}              and overrides some of:
     initialization: {...}            initialize             register variables and parameters
     coupling: {...}                  do                     interior rates
                │                     do_surface, do_bottom  fluxes at the surface and sea floor
                ▼                     get_vertical_movement  sinking velocities
 ┌─────────────────────────────┐      check_state, initialize_state, ...
 │ FABM core                   │◄────────────────┘
 │  builds the model tree      │
 │  resolves couplings         │
 │  orders the work            │
 │  loops over the grid        │
 └──────────────▲──────────────┘
                │  type_fabm_model (Fortran API)
 ┌──────────────┴──────────────┐
 │ Host                        │  NEMO, GOTM, ROMS, ...: Fortran
 │  grid, environment,         │  fabm-tmm: Python, through FABM's C
 │  time stepping, transport,  │            interface and pyfabm
 │  input and output           │
 └─────────────────────────────┘
```

A model never sees the grid. Its loops and array accesses are preprocessor macros (`_LOOP_BEGIN_`, `_GET_`,
`_ADD_SOURCE_`), expanded from definitions each host sets: the number of dimensions, which one is depth, the type of
the mask. The same model code therefore compiles for a 0-D box, a water column, a 3-D ocean or fabm-tmm's 2-D
(depth × column) layout, and every host compiles its own FABM. `extern/fabm/src/models/gotm/npzd.F90` is a short
example of a model.

Models ask for their inputs by standard name (temperature, downwelling PAR, ...), without knowing whether the host or
another model will provide them. `fabm.yaml` creates instances of models, with their parameters and initial values,
and couples one instance's dependency to another instance's variable.

A host calls FABM in this order:

```
fabm_create_model(yaml)       read the yaml, create the instances, call each initialize, resolve couplings
set_domain(shape)             grid size
set_mask, set_bottom_index    wet cells; deepest wet layer of each column
link state and environment    FABM keeps pointers to the host's arrays: it never owns the data
choose diagnostics to save
start()                       check that required inputs are linked; plan only the work needed for the
                              saved diagnostics and for other models; allocate storage

each time step:
   host updates the environment arrays in place
   prepare_inputs(t)          work that other models depend on, such as light
   get_interior_sources       every instance's do
   get_surface_sources        do_surface
   get_bottom_sources         do_bottom
   finalize_outputs           diagnostics
   get_vertical_movement      sinking velocities; the host moves the tracers
   host integrates, transports, and calls check_state(repair) to clip to valid ranges
```

| Fixed when FABM is compiled | Chosen at run time, in `fabm.yaml` |
|---|---|
| the host's grid layout | which models run, and how many instances of each |
| which institutes exist (a generated `fabm_library.F90` registers each one) | parameters and initial values |
| compiler and precision | couplings between instances |

A Fortran host such as NEMO builds FABM with `cmake -DFABM_HOST=nemo`, which takes the layout from
`extern/fabm/src/drivers/nemo/fabm_driver.h`, and links the library into its executable. Changing a model's Fortran
means rebuilding FABM and relinking; the yaml can change for every run.

## What fabm-tmm builds

`pip install` and `python setup.py build_ext --inplace` build two shared libraries into `src/fabmtmm`:

```
FABMTMM_INSTITUTES="myinst=$HOME/my-fabm-models"     optional
        │
        ▼  setup.py
CMake options:  -DPYFABM_DEFINITIONS=...     2-D layout: depth × column, integer mask, bottom index per column
                -DFABM_EXTRA_INSTITUTES=myinst
                -DFABM_MYINST_BASE=$HOME/my-fabm-models
        │
        ├──► libfabm_tmm    FABM core, FABM's own models, the named institutes, FABM's C interface
        └──► libtmm_cpp     the transport (src/fabmtmm/native)
```

This is NEMO's arrangement with one difference: the FABM library is shared and opened by Python at run time instead
of linked into an executable, so fabm-tmm runs any model compiled into it without building a host executable. After
changing a model's Fortran, run `python setup.py build_ext --inplace` with the same `FABMTMM_INSTITUTES`; without it
the library is rebuilt without those institutes. Changing `fabm.yaml` needs no rebuild.

Neither library calls the other, and the C++ library links neither FABM nor MPI. Python calls both through ctypes, on
the same NumPy arrays, and mpi4py does the communication.

## pyfabm

pyfabm is pure Python; setup.py installs it from the FABM submodule, without the 0-D and 1-D libraries its own install
would build. It does no biology. It:

1. opens `libfabm_tmm` with ctypes and declares the argument types of its C functions;
2. shares memory between NumPy and FABM without copying. It allocates NumPy arrays for the state and for every
   dependency the host sets, and passes their addresses to FABM; after `start` it wraps FABM's diagnostics as NumPy
   views. When fabm-tmm writes new forcing into a dependency array, or the transport writes the state, FABM sees it
   without a call;
3. keeps the metadata: names, units, long names and flags of the state variables, dependencies, parameters,
   diagnostics and conserved quantities. fabm-tmm uses them for output, burial, redistribution and error messages;
4. forwards the calls of the time step. `get_sources` in FABM's C interface runs `prepare_inputs`, the interior,
   surface and bottom sources and `finalize_outputs` in one call, and divides the surface and bottom fluxes by the
   cell thickness.

```
fabm-tmm (biology.py)
   │  m.get_sources(t, out=...)                     Python
   ▼
pyfabm                                              extern/fabm/src/pyfabm
   │  get_sources(model, t, arrays...)              C call through ctypes
   ▼
FABM C interface                                    extern/fabm/src/c/fabm_c.F90
   │  prepare_inputs; loops over interior, surface, bottom; fluxes / cell thickness
   ▼
FABM core and models (Fortran)
```

Each call works on a process's whole (depth × column) block, so going through Python costs little next to the
Fortran. Replacing pyfabm would not shorten the source calculation; profiles are in
[the UVic comparison](validation/uvic-vs-fabmos.md).

## One time step

From the loop in `src/fabmtmm/run.py`:

```
Python (run.py)                  C++ libtmm_cpp                 Fortran libfabm_tmm
───────────────                  ──────────────                 ───────────────────
state.begin
   ├─ pack values to send ─────► tmm_pack_rows
   │  mpi4py Ialltoallv          (exchange runs during the biology)
   └───────────────────────────► tmm_to_fabm: c → FABM's array

biology.advance, per substep                            ─────► check_state
   (NumPy: inputs, sinking,                             ─────► get_sources
    burial, virtual flux)                               ─────► get_vertical_movement
                                                               FABM's array += dt · sources

state.step
   ├─ wait for the exchange
   ├───────────────────────────► tmm_product      Ae c
   ├───────────────────────────► tmm_add_biology  + (c_bio − c)
   ├─ pack + exchange
   └───────────────────────────► tmm_product      Ai (...)

state.repair
   ├───────────────────────────► tmm_to_fabm
   ├─────────────────────────────────────────────────────────► check_state(repair): clip
   ├───────────────────────────► tmm_finish_repair (volume weights)
   ├─ NumPy + mpi4py: global sums, scale factors
   └───────────────────────────► tmm_scale
```

That is `c_new = Ai (Ae c + c_bio − c)`, followed by the conservative repair. Transport and FABM keep the state in
different layouts, and the C++ converts between them:

- transport: `x[point, tracer]`, wet points only, tracers adjacent, so each matrix coefficient is applied to every
  tracer in one loop;
- FABM: `interior_state[tracer, depth, column]`, the full block including dry cells.

`tmm_to_fabm` and `tmm_add_biology` index FABM's array by `depth × ncol + column` and write into it directly.

| Work | Where |
|---|---|
| matrix products, monthly interpolation | C++ |
| conversion between the two layouts | C++ |
| biology rates | FABM (Fortran) |
| exchange of the remote points each matrix needs | Python, mpi4py, in buffers the C++ fills |
| reading matrices, planning the exchange, sparse storage | Python, at startup |
| time loop, forcing, sinking, burial, output, restarts | Python, NumPy |

More on the transport is in [C++ transport](cpp-transport.md).

## fabm-tmm as a FABM host

| FABM | fabm-tmm |
|---|---|
| `fabm_create_model`, `set_domain` | `pyfabm.Model(yaml, shape=(nz, ncol))` in `Biology.__init__` |
| mask, bottom index, links | `link_mask`, `link_bottom_index`, `dependencies.find(name).value = ...` |
| diagnostics to save, `start` | `v.save = ...`, `m.start()` |
| `prepare_inputs` to `finalize_outputs` | `m.get_sources` |
| vertical movement, moved by the host | `m.get_vertical_movement`, `Biology._add_sinking` |
| integration, `check_state(repair)` | forward Euler in `Biology.advance`, `m.check_state(True)` |
| transport | the C++ library |

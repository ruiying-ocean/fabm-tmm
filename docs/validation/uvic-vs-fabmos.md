# UVic: fabm-tmm against fabmos

Date: 2026-10-22. **Result: pass.**

fabm-tmm (tmm4py + FABM) reproduces the user's fabmos (pygetm) PlankTOM run on the UVic matrices for 30 days. Both
used the same matrices, forcing, initial state and PlankTOM library.
- **Final state:** every tracer agrees to 7.0e-12 of its maximum.
- **Conserved totals:** agree to 1.1e-15.
- **30-day means:** agree to float32 resolution. fabm-tmm stores means as float32; rounding fabmos's float64 means
  to float32 gives fabm-tmm's values bit for bit at all but one of 5.1 million values, which differs by 1 ulp.

Getting there took two fixes in fabm-tmm. The remaining 7e-12 is explained: it comes from how pygetm represents time
when it interpolates.

## Setup

| | fabmos | fabm-tmm |
|---|---|---|
| code | `~/fabmos` `src` at `0b38630`, copied to a scratch directory, run with `PYTHONPATH` | this repository |
| PlankTOM library | fabm-tmm's `src/fabmtmm/libfabm_tmm.dylib`, symlinked into the copy | the same file |
| FABM, PlankTOM | FABM `87fb1b93` (fabmos's submodule), fabm-planktom `fabm-tmm-inputs` `4b28f5b` | same |
| FABM yaml | `testcases/fabm_tmm_noriver.yaml` (rivers off) | same |
| matrices | `UVicOSUpicdefault` `.mat` files, `Ae = I + dt·Aexp`, `Ai = Aimp` | `prepared/uvic_dt28800` (12 monthly pairs, same construction) |
| T, S, wind, ice, shortwave (MEDUSA `qsr`), `pe` | package `.mat` files | the same data in `prepared/uvic_dt28800/forcing.nc` |
| dust, coastal fraction, initial state | `BiogeochemData/MERRA2_DUST.MONTHLY_UVic.raw.nc:DEP`, `PlankTOM_BATHY_UVic.nc`, `PlankTOM_INIT_UVic.nc` | same files |
| time | 360_day calendar from 2000-01-01, 90 steps of 28800 s, biology step 28800 s (also 14400 s) | 90 steps, `biology_substeps` 1 (also 2) |
| ranks | 4 | 4 |

The runner sets dust to 0 where it is above 1e10 or NaN. That leaves this file unchanged (checked with
`np.array_equal`), so fabm-tmm reads the file directly. The file's records are January to December in order, from
mixed years, and both models take them by position.

The fabm-tmm run configuration, `runs/uvic_compare.yaml` (not tracked; `runs/` is ignored):

```yaml
circulation: ../prepared/uvic_dt28800
fabm_yaml: /Users/vhf24tbu/fabm-planktom-fabmtmm/testcases/fabm_tmm_noriver.yaml
biology_substeps: 1          # 2 for the second comparison (runs/uvic_compare_sub2.yaml)
virtual_flux: forcing.nc:pe
initial_state: /Users/vhf24tbu/fabmos/UVicOSUpicdefault/BiogeochemData/PlankTOM_INIT_UVic.nc
inputs:
  temperature: forcing.nc:temperature
  practical_salinity: forcing.nc:salinity
  wind_speed: forcing.nc:wind_speed
  ice_area_fraction: forcing.nc:ice_area_fraction
  surface_downwelling_shortwave_flux: forcing.nc:shortwave
  surface_air_pressure: 101325.0
  dust/dust_deposition_flux: /Users/vhf24tbu/fabmos/UVicOSUpicdefault/BiogeochemData/MERRA2_DUST.MONTHLY_UVic.raw.nc:DEP
  iron/coastal_sediment_fraction: /Users/vhf24tbu/fabmos/UVicOSUpicdefault/BiogeochemData/PlankTOM_BATHY_UVic.nc:coastal_sediment_fraction
output_diagnostics: [total_chlorophyll, total_carbon, total_nitrogen, total_phosphorus, total_silicate, total_iron,
                     dia_growth_c, mix_growth_c, coc_growth_c, pic_growth_c, pha_growth_c, fix_growth_c,
                     pom_small_c_flux, pom_large_c_flux, pom_huge_c_flux]
```

## Commands

```sh
SCRATCH=...   # any scratch directory
cp -R ~/fabmos/src $SCRATCH/fabmos-src
ln -sf ~/fabm-tmm/src/fabmtmm/libfabm_tmm.dylib $SCRATCH/fabmos-src/fabmos/libfabm_tmm.dylib

# fabmos (fabmos env)
F=~/.local/share/mamba/envs/fabmos/bin
PYTHONPATH=$SCRATCH/fabmos-src $F/mpiexec -n 4 $F/python ~/fabm-planktom-fabmtmm/tools/run_tmm_uvic.py \
    ~/fabmos/UVicOSUpicdefault $SCRATCH/fabmos30.nc --years 0 --days 30 --bgc-timestep 28800 --interval-days 30 \
    --fabm-yaml ~/fabm-planktom-fabmtmm/testcases/fabm_tmm_noriver.yaml --save-restart $SCRATCH/fabmos30_restart.nc \
    > $SCRATCH/fabmos30.log 2>&1

# fabm-tmm (fabm-tmm env)
E=~/.local/share/mamba/envs/fabm-tmm/bin
$E/mpiexec -n 4 $E/python -m fabmtmm.cli run runs/uvic_compare.yaml $SCRATCH/fabmtmm30.nc --days 30 \
    --interval-days 30 --save-restart $SCRATCH/fabmtmm30_restart.nc > $SCRATCH/fabmtmm30.log 2>&1

# compare the 30-day means and the logged totals, then the final states (restarts)
$E/python scripts/compare_fabmos.py $SCRATCH/fabmtmm30.nc $SCRATCH/fabmos30.nc --logs $SCRATCH/fabmtmm30.log $SCRATCH/fabmos30.log
$E/python scripts/compare_fabmos.py $SCRATCH/fabmtmm30_restart.nc $SCRATCH/fabmos30_restart.nc
```

The 2-substep comparison uses `--bgc-timestep 14400` for fabmos and `biology_substeps: 2` for fabm-tmm.

Original run times, before the block-transport patch, on the Mac, 4 ranks, 30 days:

| | main loop | wall time |
|---|---:|---:|
| fabmos, 1 substep | 12.4 s | 16.6 s |
| fabm-tmm, 1 substep | 22.7 s | 24.5 s |
| fabmos, 2 substeps | 21.4 s | |
| fabm-tmm, 2 substeps | 32.7 s | 34.5 s |
| fabm-tmm, 1 rank | 67 s | 69 s |

### Performance after block transport and host changes

A fresh comparison on 2026-10-22 used the same setup above, with one numerical-library thread per MPI rank,
three runs of each implementation in alternating order, and no profiler. The baseline is `31de447`, which
already includes the TMM block-transport patch. These are medians; wall time includes launch, setup, output,
restart writing and shutdown.

| Implementation | Main loop | Wall time |
|---|---:|---:|
| fabm-tmm, block transport, before host changes | 13.7 s | 15.4 s |
| fabm-tmm, block transport, with host changes | 12.2 s | 13.9 s |
| fabmos | 10.6 s | 14.4 s |

The host changes reduce loop time by 11%. The loop is still about 15% slower than fabmos; the slightly shorter
total runtime in this 30-day test does not establish faster throughput for long simulations. Loop times ranged
from 13.2–13.8 s before the changes, 12.1–12.5 s afterwards, and 10.408–10.664 s for fabmos. Compare timings within
this table: the older measurements above were taken in a separate session.

Two changes account for the improvement:

- Select diagnostics before FABM starts, keeping requested outputs and every diagnostic marked `part_of_state`.
  This retains 513 arrays instead of 857, matching fabmos's selection. On rank 0 their storage falls from
  182.9 to 109.5 MB. An isolated source calculation was about 7% faster with identical tendencies and conserved
  quantities. Internal calculations needed by the biology remain enabled.
- Gather column totals as numerical buffers to rank 0, sum there, and broadcast only the totals. Previously,
  every rank received and summed all columns through Python object communication. The global column order
  and NumPy summation order are preserved, including with uneven MPI partitions.

For all three comparisons, the updated code's 68 mean fields, 53 restart fields and logged global totals were
identical to the baseline. Against fabmos, maximum relative differences remained 5.55e-8 for means, 7.02e-12
for the restart and 1.89e-15 for totals. All 34 targeted biology, column, conservation, output and run tests passed.

Separate profiles explain why another transport rewrite alone has limited scope: TMM's two matrix products
take about 2.0 s, versus 1.8 s for fabmos; FABM source calculations take about 5.3–5.5 s. TMM also loads its monthly
matrices inside the first timed step (about 0.7–0.8 s here), whereas fabmos starts its loop timer after setup.
Moving that load outside the timer would change the reported loop time without reducing total work.

tmm4py already exposes NumPy views of its native tracer vectors. These results motivated a redesign of
the whole timestep: reusable packed tracer buffers, fewer conversions between FABM's column layout and
transport's wet-point layout, and communication overlapped with biology. The C++ backend below implements
that design. A simple alternative using `np.take` for the state copy was measured and rejected because it
was slower.

One concrete advantage to retain from TMM/PETSc is exchanging only the remote points a matrix actually needs.
fabmos uses `Iallgatherv` to replicate the full tracer array on every rank. For `Ae_00` and TMM's four-rank UVic
partition, the remote points needed per rank are 3023, 5323, 4169 and 1889. With 43 float64 tracers, those are
0.65–1.83 MB per rank, compared with approximately 22.5 MB of remote tracer values for a full exchange using the
same partition. These are payload estimates from the matrix structure, not measured network timings.

### C++ backend

The new [C++ transport backend](../cpp-transport.md), selected with `transport: cpp`, replaces the TMM stepping
layer. It retains FABM and the prepared circulation inputs, batches all tracers, reuses buffers, overlaps
selective exchange with biology, and combines state transfers with source addition or conservation weighting.
FABM's column layout still requires conversion to the packed transport layout; the conversions now run in
C++. A complete profiled UVic run confirmed that `tmm4py`, `petsc4py` and `numba` were never imported.

After the last change, all three implementations were measured again in alternating order, three times each.
These runs use the same four-process, 43-tracer, 30-day setup and the same FABM library, with one numerical-library
thread per process and no profiler. Compare implementations within this table, since these are fresh timings.

| Implementation | Median main loop | Loop range | Median wall time |
|---|---:|---:|---:|
| fabm-tmm, C++ | 10.0 s | 9.6–10.4 s | 11.93 s |
| fabm-tmm, patched TMM with host changes | 12.8 s | 12.1–13.4 s | 14.62 s |
| fabmos | 10.642 s | 10.545–10.665 s | 14.73 s |

For this workload, C++ reduces median loop time by 6% relative to fabmos and 22% relative to patched TMM.
Total runtime is 19% lower than fabmos. Both C++ and fabmos load their matrices before the loop timer; TMM
loads them during its first step, so part of the C++/TMM loop difference is setup placement. The wall times
include that setup for every implementation. These short local runs do not establish long-run throughput
or scaling across multiple machines.

All three repeats gave the same numerical comparison:

| C++ compared with | 68 mean fields | 53 restart fields | Global totals |
|---|---:|---:|---:|
| patched TMM | identical | 5.93e-14 | 8.88e-16 |
| fabmos | 5.55e-8 | 7.00e-12 | 2.44e-15 |

The entries are maximum relative differences, using the definitions below. All pass the existing tolerances.
The means match fabmos at float32 resolution. Moving conservation repair's transfers and volume weighting into
C++ left means, restarts and totals identical to the earlier C++ version. The clipping rules and the order of
the NumPy column/global sums are unchanged; neither fast-math nor relaxed conservation is used.

All 47 targeted biology, column, conservation, output, run, matrix-file and C++ transport tests passed.
They cover one/three processes, generic and 43-tracer batches, monthly sparsity changes, remote implicit
entries, exact conservation repair, one/two biology substeps, and restart chains. The full-model timing above
uses one biology substep. The C++ backend implements fabm-tmm's transport needs, not the entire tmm4py API;
Linux builds and cluster scaling have not been tested.

## What `compare_fabmos.py` checks

For every variable in both files, the script computes `max|fabm-tmm − fabmos| / max|fabmos|` over the wet points. A
point is wet where fabm-tmm's value is finite, and the two files must agree on which points are wet. Dimensions are
matched by position: fabm-tmm writes `(time, z, lat, lon)`, fabmos writes `(time, z, y, x)`.

With `--logs`, the script also compares the first and the last `total <quantity>:` log lines of each run: day 0 and
day 30. fabmos logs every 10 days and fabm-tmm at each output interval.

The tolerance is 1e-8. Means of variables that either file stores as float32 get eps32 = 1.2e-7 instead. fabm-tmm
writes its means as float32, and rounding alone gives differences up to eps32/2 = 6e-8 of the maximum. Restarts are
float64 in both models, so the final state is checked at 1e-8.

## Differences per variable

`max|Δ|/max|x|` per variable.
- **Before:** fabm-tmm at `92092cd`.
- **After:** with the two fixes below.
- **Means:** the 30-day means file; float32 floor 6e-8.
- **Day 30:** the restart files, float64.
- **Last column:** fabm-tmm against a fabmos run whose interpolation times were made exact (cause 3).

The global totals of C, N, P, Si and Fe agree to ≤ 3.3e-16 at day 0, both before and after the fixes. At day 30, before
the fixes, C, N and Fe differed by about 1e-10 and P and Si by ≤ 7.8e-16. After the fixes all five agree to ≤ 1.1e-15,
with 1 or 2 substeps.

| variable | means, before | means, after | means, after, 2 substeps | day 30, before | day 30, after | day 30, after, 2 substeps | day 30, after, fabmos with exact times |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bacteria_bac` | 1.0e-02 | 5.2e-08 | 5.2e-08 | 5.2e-05 | 1.1e-13 | 1.3e-13 | 4.7e-14 |
| `coc_c` | 2.5e-02 | 4.1e-08 | 4.1e-08 | 1.5e-04 | 2.3e-13 | 1.5e-13 | 2.0e-13 |
| `coc_ch` | 2.1e-02 | 3.7e-08 | 3.6e-08 | 1.8e-04 | 1.4e-13 | 1.7e-13 | 1.0e-13 |
| `coc_fe` | 2.4e-02 | 3.2e-08 | 3.3e-08 | 1.3e-04 | 1.3e-13 | 1.0e-13 | 7.6e-14 |
| `coc_growth_c` | 1.8e-04 | 3.0e-08 | 5.7e-08 | – | – | – | – |
| `cru_c` | 1.7e-02 | 3.4e-08 | 3.4e-08 | 4.6e-05 | 3.7e-14 | 1.5e-13 | 2.6e-14 |
| `dia_c` | 2.4e-02 | 5.2e-08 | 2.7e-08 | 2.0e-04 | 4.6e-13 | 2.2e-13 | 6.0e-14 |
| `dia_ch` | 2.6e-02 | 3.0e-08 | 5.4e-08 | 1.6e-04 | 4.3e-13 | 1.6e-13 | 3.4e-14 |
| `dia_fe` | 2.4e-02 | 3.3e-08 | 3.2e-08 | 1.6e-04 | 4.3e-13 | 2.1e-13 | 5.6e-14 |
| `dia_growth_c` | 7.0e-05 | 3.6e-08 | 3.6e-08 | – | – | – | – |
| `dia_si` | 2.6e-02 | 4.1e-08 | 4.2e-08 | 2.4e-04 | 3.2e-13 | 1.6e-13 | 3.8e-14 |
| `dic_c` | 1.1e-03 | 4.7e-08 | 4.7e-08 | 3.7e-06 | 2.1e-14 | 3.8e-14 | 1.4e-14 |
| `din_n` | 5.1e-03 | 3.9e-08 | 3.9e-08 | 2.5e-05 | 7.4e-14 | 4.0e-14 | 1.3e-14 |
| `doc_c` | 2.1e-02 | 4.8e-08 | 4.5e-08 | 9.6e-05 | 1.8e-13 | 1.9e-13 | 4.5e-14 |
| `fer_fe` | 3.7e-03 | 4.4e-08 | 3.6e-08 | 1.4e-05 | 2.6e-13 | 1.1e-13 | 1.0e-14 |
| `fix_c` | 3.8e-02 | 4.9e-08 | 4.9e-08 | 1.4e-04 | 8.0e-14 | 1.9e-14 | 3.0e-14 |
| `fix_ch` | 3.2e-02 | 4.3e-08 | 4.1e-08 | 1.1e-04 | 1.2e-13 | 3.7e-14 | 2.9e-14 |
| `fix_fe` | 3.8e-02 | 3.4e-08 | 2.8e-08 | 8.6e-05 | 4.6e-14 | 1.8e-14 | 1.8e-14 |
| `fix_growth_c` | 1.5e-04 | 1.9e-08 | 3.3e-08 | – | – | – | – |
| `gel_c` | 9.0e-02 | 3.0e-08 | 3.2e-08 | 5.6e-04 | 3.6e-14 | 9.3e-14 | 4.6e-14 |
| `mes_c` | 2.6e-02 | 2.9e-08 | 3.0e-08 | 1.5e-04 | 1.2e-13 | 1.4e-13 | 1.9e-14 |
| `mix_c` | 1.7e-02 | 4.6e-08 | 5.1e-08 | 2.0e-04 | 1.6e-13 | 1.6e-13 | 1.1e-13 |
| `mix_ch` | 1.5e-02 | 3.7e-08 | 3.5e-08 | 2.3e-04 | 1.6e-13 | 1.5e-13 | 8.7e-14 |
| `mix_fe` | 1.1e-02 | 3.4e-08 | 3.0e-08 | 2.2e-04 | 1.3e-13 | 1.3e-13 | 1.1e-13 |
| `mix_growth_c` | 1.2e-04 | 3.4e-08 | 3.2e-08 | – | – | – | – |
| `oxy_oxy` | 4.2e-03 | 3.5e-08 | 3.5e-08 | 6.9e-05 | 1.1e-13 | 4.2e-14 | 4.7e-14 |
| `pha_c` | 1.5e-02 | 3.9e-08 | 4.3e-08 | 2.5e-04 | 1.7e-13 | 6.2e-14 | 6.4e-14 |
| `pha_ch` | 1.4e-02 | 3.0e-08 | 4.2e-08 | 2.0e-04 | 1.6e-13 | 5.4e-14 | 5.0e-14 |
| `pha_fe` | 1.2e-02 | 2.5e-08 | 3.1e-08 | 2.3e-04 | 1.7e-13 | 7.4e-14 | 6.0e-14 |
| `pha_growth_c` | 7.8e-05 | 3.0e-08 | 4.6e-08 | – | – | – | – |
| `pic_c` | 2.1e-02 | 3.3e-08 | 3.3e-08 | 9.6e-05 | 2.6e-12 | 9.4e-13 | 2.5e-13 |
| `pic_ch` | 2.3e-02 | 2.9e-08 | 3.0e-08 | 1.9e-04 | 2.7e-12 | 3.4e-13 | 2.0e-13 |
| `pic_fe` | 2.0e-02 | 4.4e-08 | 4.3e-08 | 7.6e-05 | 7.0e-12 | 2.8e-12 | 3.4e-13 |
| `pic_growth_c` | 2.1e-04 | 5.3e-08 | 5.3e-08 | – | – | – | – |
| `po4_p` | 3.5e-03 | 3.1e-08 | 3.1e-08 | 2.0e-05 | 5.8e-14 | 3.3e-14 | 1.5e-14 |
| `pom_huge_c` | 4.9e-02 | 3.9e-08 | 3.1e-08 | 5.4e-04 | 5.2e-14 | 8.1e-14 | 5.3e-14 |
| `pom_huge_c_flux` | 5.2e-04 | 4.6e-08 | 3.2e-08 | – | – | – | – |
| `pom_huge_fe` | 3.0e-02 | 3.1e-08 | 3.1e-08 | 6.1e-04 | 4.4e-14 | 9.4e-14 | 4.7e-14 |
| `pom_large_ara` | 1.6e-02 | 4.4e-08 | 4.4e-08 | 6.9e-05 | 1.2e-13 | 1.2e-13 | 8.3e-14 |
| `pom_large_c` | 1.8e-02 | 3.9e-08 | 3.7e-08 | 1.8e-04 | 6.8e-13 | 7.7e-13 | 6.4e-14 |
| `pom_large_c_flux` | 9.6e-05 | 3.3e-08 | 3.2e-08 | – | – | – | – |
| `pom_large_cal` | 3.5e-02 | 3.0e-08 | 3.5e-08 | 2.4e-04 | 2.2e-13 | 2.3e-13 | 8.5e-14 |
| `pom_large_fe` | 2.2e-02 | 5.5e-08 | 4.8e-08 | 1.4e-04 | 4.6e-13 | 5.2e-13 | 2.0e-14 |
| `pom_large_n` | 1.8e-02 | 3.9e-08 | 3.8e-08 | 1.7e-04 | 6.7e-13 | 7.7e-13 | 6.4e-14 |
| `pom_large_si` | 1.2e-02 | 3.0e-08 | 3.0e-08 | 2.1e-04 | 1.1e-12 | 1.0e-12 | 3.6e-14 |
| `pom_small_c` | 1.3e-02 | 5.5e-08 | 4.3e-08 | 1.4e-04 | 9.8e-14 | 1.1e-13 | 5.3e-14 |
| `pom_small_c_flux` | 7.8e-05 | 3.0e-08 | 3.7e-08 | – | – | – | – |
| `pom_small_fe` | 2.4e-02 | 4.6e-08 | 4.7e-08 | 4.0e-04 | 4.2e-13 | 5.5e-14 | 3.2e-14 |
| `pro_c` | 3.0e-02 | 4.9e-08 | 4.9e-08 | 8.2e-05 | 6.7e-14 | 4.2e-14 | 4.2e-14 |
| `pte_c` | 2.3e-02 | 4.2e-08 | 4.8e-08 | 2.4e-04 | 5.4e-14 | 5.5e-14 | 2.6e-14 |
| `sediment_sed_ara` | 3.0e-02 | 4.1e-08 | 4.1e-08 | 1.2e-05 | 4.0e-14 | 4.5e-14 | 4.2e-14 |
| `sediment_sed_bfe` | 1.4e-02 | 4.8e-08 | 2.4e-08 | 1.5e-04 | 2.0e-14 | 1.2e-14 | 1.0e-14 |
| `sediment_sed_cal` | 3.5e-02 | 3.0e-08 | 3.4e-08 | 1.9e-05 | 2.2e-14 | 2.3e-14 | 1.9e-14 |
| `sediment_sed_dsi` | 2.1e-02 | 4.4e-08 | 4.3e-08 | 1.6e-05 | 7.5e-14 | 6.0e-14 | 5.3e-15 |
| `sediment_sed_goc` | 3.8e-02 | 3.1e-08 | 3.1e-08 | 3.6e-04 | 5.2e-14 | 2.3e-14 | 2.6e-14 |
| `sediment_sed_gon` | 4.7e-02 | 2.6e-08 | 2.3e-08 | 3.3e-04 | 5.1e-14 | 2.0e-14 | 2.4e-14 |
| `sediment_sed_hoc` | 4.5e-03 | 3.0e-08 | 3.0e-08 | 1.7e-04 | 3.6e-14 | 8.1e-14 | 3.3e-14 |
| `sediment_sed_poc` | 5.1e-03 | 4.6e-08 | 3.1e-08 | 9.0e-05 | 2.1e-14 | 1.7e-14 | 1.9e-14 |
| `sediment_sed_sfe` | 1.3e-02 | 4.0e-08 | 4.2e-08 | 6.6e-06 | 1.9e-15 | 3.0e-15 | 1.7e-15 |
| `sediment_sed_ufe` | 1.2e-02 | 4.2e-08 | 4.5e-08 | 8.6e-06 | 9.2e-14 | 1.2e-14 | 1.9e-15 |
| `sil_si` | 2.5e-03 | 3.3e-08 | 3.3e-08 | 6.0e-06 | 1.1e-14 | 1.1e-14 | 7.9e-15 |
| `tal_tal` | 7.3e-04 | 4.3e-08 | 4.3e-08 | 6.1e-07 | 2.2e-14 | 3.4e-14 | 3.3e-14 |
| `total_carbon` | 1.3e-04 | 5.0e-08 | 5.0e-08 | – | – | – | – |
| `total_chlorophyll` | 2.4e-04 | 5.2e-08 | 4.8e-08 | – | – | – | – |
| `total_iron` | 6.6e-05 | 3.1e-08 | 3.1e-08 | – | – | – | – |
| `total_nitrogen` | 6.8e-05 | 4.0e-08 | 4.0e-08 | – | – | – | – |
| `total_phosphorus` | 6.2e-05 | 3.3e-08 | 3.3e-08 | – | – | – | – |
| `total_silicate` | 3.4e-05 | 3.5e-08 | 3.5e-08 | – | – | – | – |
| **max** | **9.0e-02** | **5.5e-08** | **5.7e-08** | **6.1e-04** | **7.0e-12** | **2.8e-12** | **3.4e-13** |

## Causes found

**1. Sources taken after the virtual flux (fixed in fabm-tmm).** This caused 6e-4 in the day-30 state, shown in the
"day 30, before" column.
- pygetm computes FABM's sources at the end of each step (`update_sources`, after transport and repair). In the next
  step, `advance_fabm` first dilutes the surface layer by the virtual freshwater flux and then adds `dt·sources`. So
  both tendencies come from the same, undiluted state.
- fabm-tmm applied the virtual flux first and then evaluated the sources on the diluted surface.
- The flux changes the surface layer by about `dt·pe/h` ≈ 1e-5 per step. Fast pools turn that into differences of
  1e-4 within 30 days.
- With the order changed, the day-30 difference fell from 6e-4 to 7e-12. The order is now: inputs, `check_state`,
  sources, virtual flux, Euler update. That keeps the virtual flux per biology substep, as the design asks.
- Test: `test_sources_come_from_the_state_before_the_virtual_flux`.

**2. Which states are averaged into the means (fixed in fabm-tmm).** This caused up to 9e-2 in the means.
- pygetm adds a step's values to the time averages at the start of the step (`prepare_save`). A 30-day mean is
  therefore the mean of the states at t₀ … t₈₉, with the initial state included and the final state left out.
- pygetm's diagnostics are the values from the sources computed for that same starting state.
- fabm-tmm averaged the states after each step, t₁ … t₉₀, but took its diagnostics from the sources of the step just
  taken, which belong to the step's starting state. Its tracer means and diagnostic means therefore described
  different times.
- fabm-tmm now samples inside the biology step, right after the sources: tracers, bottom and surface states and
  diagnostics all describe the state the step starts from.
- With biology substeps, pygetm marks transported tracers as `TimeVarying.MACRO` (`pygetm/tracer.py`). It therefore
  averages them only at transport-step starts, and averages everything else at every substep. fabm-tmm now does the
  same. Without this, the 2-substep means differed by up to 7.7e-2.
- Tests: `test_means_sample_the_state_at_the_start_of_each_step` and
  `test_substep_means_take_tracers_once_per_transport_step`.
- Restarts are unaffected: the day-30 state is bit-identical before and after this change. A chain of segments still
  averages each state exactly once.

**3. pygetm's time representation (explained; nothing to fix in fabm-tmm).** This accounts for the remaining 7e-12.
- pygetm interpolates its inputs and the transport matrices in time with `time.toordinal(fractional=True)`: float64
  days since year 0, about 720 000 for the year 2000. At that size float64 resolves only about 1e-10 days.
- After the first step (08:00 on 2000-01-01, between the records of 16 December and 16 January), pygetm's weight is
  0.5111111111124046. The exact weight is 46/90 = 0.5111111111111111, an error of 1.29e-12.
- The FABM inputs of both models were dumped and compared (scratch tools). At t₀ every input agrees to ≤ 1.7e-16. At
  t₁ the interpolated inputs differ by 1.5e-13 to 1.29e-12 of their maximum, and the ice fraction differs by exactly
  the weight error.
- fabm-tmm's weights come from the time in years since the run start, which is exact to about 1e-16 (1e-13 after
  200 years).
- Test: rerunning fabmos with those times computed relative to day 720 000 cut the day-30 difference from 7.0e-12 to
  3.4e-13 (last column). This was a monkeypatch in a scratch copy of the runner; neither pygetm nor fabmos was
  modified.
- The remaining 3.4e-13 was not traced further. It is consistent with per-step round-off from different summation
  orders and formulas in two independent codes: PETSc vs scipy matrix-vector products, global sums, pygetm's
  `next + slope·Δt` interpolation vs tmm4py's weighted sum, and the Euler update.
- For scale, fabm-tmm on 1 rank vs 4 ranks differs by 6e-14 at day 30. A 1-ulp random perturbation of the initial
  state spreads to 6e-16 after 1 day and 1.3e-14 after 30 days.

## Checked and found identical

- **Calendar and record times.** pygetm's climatology times are 2000-mm-16 00:00 in the 360_day calendar, which is
  t_m = (30m + 15)/360 years, the same as fabm-tmm's records and `periodic_times.bin`. Both models interpolate
  linearly and periodically, and evaluate inputs and matrices at the start of each step: pygetm updates them at the
  end of the previous step.
- **Inputs fabmos gets from pygetm automatically.**
  - `bottom_depth` is the column sum of `grid.mat` `dz`, which is zero below the sea floor.
  - `depth` and `pressure` are the layer centres, `cell_thickness` is `dz`, `latitude` is the grid's, and
    `maximum_time_step` is the biology step. All are equal at t₀.
  - pygetm also builds a `ShortWaveRadiation` from awex with a `surface_downwelling_shortwave_flux` standard name.
    FABM never sees it: the runner links `qsr` to that dependency first, and pygetm links only dependencies that are
    still unset.
  - `vertical_tracer_diffusivity` and `iron/iron_deposition_flux` are unset in both.
- **Inputs at substeps.** pygetm updates all FABM inputs at every biology substep (`TimeVarying.MICRO`), as fabm-tmm
  does.
- **Virtual flux.** Both models use `-EmPgcm` shifted by the same annual-mean offset (5.6e-17 m s⁻¹). fabm-tmm also
  re-centres each call on the instantaneous global mean. The monthly area-weighted means are ≤ 4.3e-17 m s⁻¹, so that
  changes the result by about 1e-19 per step.
- **Totals log lines.** Same format, and at day 0 equal to ≤ 3.3e-16.

## Conclusion

fabm-tmm reproduces fabmos on UVic.
- **Final state:** agrees to 7e-12, explained by the float64 resolution of pygetm's time axis. With that removed,
  3.4e-13 remains, consistent with round-off.
- **Means:** agree to float32 resolution.
- **Totals:** agree to 1e-15.

This holds with 1 and with 2 biology substeps.

Two behaviour changes in fabm-tmm came out of this, both now matching fabmos:
1. The virtual flux is applied after the biology sources are evaluated.
2. Means average the states each step starts from: tracers once per transport step, everything else at every
   biology substep.

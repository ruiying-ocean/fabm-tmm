# cGENIE age1 compared with FABM-TMM ideal age

Date: 2026-11-01. This report covers the fresh-matrix comparison in
`runs/genie_worjh2_age_validation`, started from the 10,000-year cGENIE
spin-up `muffin.forge/output/worjh2-idealage-10kyr`.

## Comparison protocol

Follow this order for a new cGENIE–FABM age comparison. The numerical
settings below are those used for this `worjh2` experiment. Commands and
scripts are under [Running the validation](#running-the-validation).

1. **Spin up cGENIE before extracting matrices.** Allow a long spin-up under
   the intended forcing and configuration. Check late-run changes in the
   circulation, temperature, salinity, and age, including the deep ocean and
   individual basins. Continue if the remaining changes would affect the
   accuracy needed for the comparison. Record the drift and the window used
   to measure it. The spin-up duration needs this evidence; the elapsed year
   count alone is insufficient.

2. **Save one common starting state.** Use the selected cGENIE restart to
   start both the matrix extraction and the online reference. Use its age
   field to initialize FABM. Keep the same seasonal starting point and check
   that restarting preserves temperature, salinity, and age without an
   unintended reset or rescaling. Give each experiment its own directory
   and retain the restart, settings, and executable version.

3. **Extract the monthly circulation.** Continue cGENIE from that restart
   for ten years and form twelve monthly matrix sets, as done here. Keep
   the physical settings unchanged and retain the raw extraction file.
   This extraction is a branch from the common start: its ten-year endpoint
   does not replace the starting age field in step 2.

4. **Prepare and check the matrices.** Package the extraction and convert
   it for FABM-TMM using the matching calendar and timestep: 365.25 days per
   year and 328,725 seconds per ocean step here. Confirm the wet-cell order,
   grid, volumes, and matrix conservation. Check native tracer responses and
   a short transport-only replay before interpreting age differences. The
   [transport checks below](#transport-checks) record the precision achieved
   in this experiment.

5. **Run the matched age experiments.** Use cGENIE `age1` and FABM `iow/age`
   with the [settings below](#what-was-matched). Convert the common initial
   age from years to FABM days using the same 365.25-day year. Run both models
   for matching elapsed times; here these were 10, 100, and 5,000 years.
   Save endpoint restarts and time series. When testing a matrix change,
   keep the initial age and age-update rules identical between FABM runs.
   When testing age-update rules, hold the matrices fixed.

   Explicitly check age-source timing, surface resetting, salinity and
   tracer-inventory normalization, and handling of negative ages. These
   operations differ between cGENIE and the standard FABM age run and were
   not matched here; see [why the calculations differ](#why-the-calculations-differ).

6. **Compare the same water cells at the same time.** Convert FABM output
   back to years and match endpoint states, native layers, and the common
   wet-cell mask. Calculate volume-weighted bias and RMS differences using
   cGENIE cell volumes, globally and by basin and depth. Include the deep
   Pacific below 2,000 m. Plot maps and a 1:1 scatter plot with equal axis
   scales, cGENIE on the horizontal axis, and FABM on the vertical axis.
   Retain surface cells, negative ages, and outliers in the reported comparison.

7. **Check drift and retain the evidence.** Measure each run's remaining
   age drift over a stated late-run window; the reports here use the final
   500 years. Assess this separately from the differences between models.
   Save the comparison fields, scores, figures, logs, scripts, settings,
   and input hashes. Record remaining discrepancies and the matrix extraction
   date in model years so the results can be traced to their circulation.

The sections below report what was completed and what was found. A transport
check, close agreement in global means, and a settled deep ocean each answer
a different part of the comparison.

## Main finding

**After a 10,000-year cGENIE spin-up and fresh matrix extraction, FABM-TMM
closely reproduces online cGENIE age.** From identical initial ages, FABM's
5,000-year global mean age is **801.3249 years**, compared with
**815.1793 years** in cGENIE: a young bias of **13.8544 years (1.70%)**. The
global RMS difference is **16.21 years**, and **24.16 years** below 2,000 m
in the Pacific. The transport checks pass. Differences in age updates and
monthly sampling remain relevant.

## Extracting matrices before spin-up settles is not good practice

The matrices repeat the circulation sampled during extraction. If that
circulation is still adjusting, a long offline FABM run keeps repeating that
earlier state while online cGENIE continues to evolve; running FABM for
longer cannot update the matrices. Matrices first extracted at model years
5,000–5,010, while cGENIE's global age was still drifting by about 1.2 years
per century, left a deep-Pacific RMS age error of about 360 years after a
5,000-year run. Re-extracting at 10,000–10,010 with the same method removed
most of it.

Spin up cGENIE, check that circulation and deep-ocean age change slowly over
the final part of the run, including basin and deep-ocean diagnostics, then
extract matrices and start the comparison from the same restart. The
10,000-year spin-up was enough here; this does not establish a universal
minimum duration or exact equilibrium in every cell.

## What was matched

| Item | Setup |
|---|---|
| Age definition | cGENIE `ctrl_force_ocn_age1=.true.`, `ctrl_force_ocn_age=.false.`; FABM `iow/age` with `track_surface_age: true` |
| Initial field | The cGENIE restart age after 10,000 model years, used by both models |
| Units | cGENIE age1 in years; FABM age in days, converted with 365.25 days/year |
| Calendar | Prepared circulation with `year_days=365.25`, Julian calendar |
| Ocean timestep | 328,725 seconds, exactly 1/96 year |
| Grid | `worjh2`, 36 × 36 × 16, 12,511 common wet cells |
| Spatial alignment | Native layer indices and matching latitude/longitude; no vertical interpolation between slightly different depth labels |
| Weights | cGENIE `phys_ocn_V`; basin masks from cgeniepy's `worjh2` files |
| Comparison times | End-of-run restart states, rather than comparing an endpoint with a time average |
| Offline circulation | Twelve monthly matrices from a ten-year extraction, repeated each year and interpolated in time by FABM-TMM |
| Online circulation | cGENIE continues its coupled physical model from the same restart used to initialize FABM |

Both models start from `muffin.forge/output/worjh2-idealage-10kyr`,
representing 10,000 total model years and a global mean age of 819.7961 years.
Matching initial conditions does not hold the online circulation fixed; the
long continuations test total model agreement.

The shared restart, units, calendar, grid, comparison times, and volume
weights are matched. Age-source timing, surface resetting, salinity/inventory
normalization, and negative-value handling remain different in the main
comparison. Restart rescaling is a separate issue: disabling it preserves
the starting physical state but does not remove cGENIE's salinity corrections
during subsequent tracer updates.

The weights reproduce cGENIE's saved global age diagnostic to its printed
precision. Normalized prepared-grid volumes and BIOGEM volumes differ by less
than 6.1 × 10⁻⁸, consistent with saved precision. Basin masks use cgeniepy's
orientation conversion. Production model code and the original runs were not
changed; the experiment used the existing working tree, including pre-existing
edits recorded in [provenance.json](../../runs/genie_worjh2_age_validation/provenance.json).

## Results with fresh matrices

Bias means FABM minus online cGENIE; negative values mean FABM is younger.
RMS differences are volume weighted and reported in years. The deep Pacific
means Pacific-mask cells with layer centres below 2,000 m. Elapsed time here
starts from the shared 10,000-year restart.

| Elapsed time | Global mean bias | Global RMS difference | Deep-Pacific RMS difference |
|---|---:|---:|---:|
| 10 years | −0.591 | 2.202 | 0.138 |
| 100 years | −2.161 | 3.639 | 1.514 |
| 5,000 years | −13.854 | 16.211 | 24.155 |

| Region, after 5,000 years | RMS difference (years) |
|---|---:|
| Atlantic | 7.52 |
| Pacific, all depths | 20.98 |
| Indian | 9.99 |
| Southern Ocean | 12.35 |
| All water below 2,000 m | 18.85 |

The largest deep-Pacific cell difference is 30.66 years. The largest
difference anywhere is 147.95 years near 76.5°N, 5°E and 2,304 m: FABM gives
380.65 years and cGENIE 528.60 years. That local residual has not been
investigated further.

Over the final 500 years, fitted global mean drift is −0.015 years per
century in FABM and −0.0058 in cGENIE, so both are nearly settled in their
global means. Drift uses each run's own output windows, separately from the
matching endpoint scores above. The native 5,000-year continuation completed
normally in 1,708.36 seconds. Scores, drift, and fields are saved locally in
`comparison.json`, `convergence.json`, and `comparison_fields.nc` in
`runs/genie_worjh2_age_validation`.

## Transport checks

The fresh ten-year extraction completed normally. Its reconstructed
matrices reproduce native random-probe responses to **2.11 × 10⁻¹⁵** relative
precision or better, and the prepared matrices conserve tracer content to
**8.31 × 10⁻¹⁶** or better. Its ten-year monthly transport-only replay differs
from the online free-tracer change by **0.0173%**. This remains a transport
check, not an error bound for ideal age.

The last annual global mean age before the fresh extraction restart is
819.828 years; the first annual mean afterwards is 819.824 years. Global
temperature and salinity change by only −0.000004 °C and +0.000002 between
those means. The extraction and three-tracer online runs have identical
overlapping ten-year saved age diagnostics. Ocean restart rescaling and
temperature reset options remain disabled, and additive ocean initialization
values are zero. See the fresh
[extraction checks](../../runs/genie_worjh2_age_validation/package_checks.log)
and [restart continuity](../../runs/genie_worjh2_age_validation/restart_continuity.json).

## Why the calculations differ

| Operation | This FABM-TMM run | cGENIE age1 |
|---|---|---|
| Add age | Every ocean step; one day of age per elapsed day | Every two ocean steps; age added to the interior |
| Reset surface | Set to zero before biology and after transport | Apply a correction based on the previous BIOGEM surface state after two transport steps |
| Salinity adjustment | No cGENIE-style normalization in this passive-age configuration | Normalize before transport, undo normalization, and adjust the tracer inventory during coupling |
| Negative values | FABM state checking clips them; the host compensates added clipping inventory | No corresponding clipping in the reconstructed age update |

Consequently, cGENIE's saved surface field need not be exactly zero at this
coupling phase. This follows the actual implementation and was checked with
the two-step reconstruction. The relevant source is
[FABM's age model](../../extern/fabm/src/models/iow/age/iow_age.F90),
[the host update](../../src/fabmtmm/biology.py),
[transport and repair](../../src/fabmtmm/cpp_transport.py), and local cGENIE
`src/components/biogem/biogem.f90` (age source near line 448; tracer coupling
near lines 2269–2396).

## Running the validation

`scripts/genie_age.py` and the `fabm-tmm` command cover the FABM side of the
protocol. Matrix extraction (`go_tm_extract`) and packaging
(`tools/package_tmm.py`) are on the muffin.forge branch `feature/tmm-export`,
not on its main branch. Below, `SPINUP` is the cGENIE run whose restart starts
everything. From that restart, `EXTRACT` is a ten-year cGENIE run with
`tm_extract=.true.` in `data_GOLD`, and `ONLINE` is the online continuation
with `tm_extract=.false.` for the comparison time. Paths in the run YAML are
relative to the YAML file.

```sh
# 3. Package the extraction (in muffin.forge, on feature/tmm-export).
uv run tools/package_tmm.py output/EXTRACT/goldstein/goldstein_tm.nc output/EXTRACT/tmm --petsc

# 4. Prepare the circulation with cGENIE's year and timestep. The link name
#    becomes the circulation's source, which restarts are checked against.
ln -s MUFFIN/output/EXTRACT/tmm prepared/packages/EXTRACT
fabm-tmm convert-khatiwala prepared/packages/EXTRACT prepared/NAME --dt 328725 --year-days 365.25

# 5. Start FABM from the cGENIE restart age; run as long as ONLINE, saving 100-year means.
python scripts/genie_age.py init SPINUP runs/NAME/initial_age.nc
cat > runs/NAME/age.yaml <<'EOF'
circulation: ../../prepared/NAME
fabm_yaml: ../../tests/data/age.yaml
transport: cpp
initial_state: initial_age.nc
EOF
fabm-tmm run runs/NAME/age.yaml runs/NAME/means.nc --years 5000 \
  --interval-days 36525 --save-restart runs/NAME/restart.nc

# 6. Compare matching endpoints by region; --plot needs Matplotlib.
python scripts/genie_age.py compare ONLINE runs/NAME/restart.nc \
  --masks CGENIEPY/src/cgeniepy/data/mask_worjh2_ --plot runs/NAME/age.png

# 7. Fit global mean drift over the final 500 years of both runs.
python scripts/genie_age.py drift ONLINE runs/NAME/means.nc
```

For this experiment, `SPINUP` is `muffin.forge/output/worjh2-idealage-10kyr`
(model years 5,000–10,000; the first 5,000 years and the old matrices
extracted from them were deleted on 2026-11-01). `EXTRACT` is
`worjh2-idealage-10kyr-tm-10yr` beside it, which is also the 10-year `ONLINE`
run; the 100- and 5,000-year `ONLINE` runs and the FABM outputs
(`fabm_fresh_*`) are in `runs/genie_worjh2_age_validation`, and the
circulation is `prepared/genie_worjh2_10kyr_dt328725`. All of this is local
and ignored by Git. Running `compare` and `drift` on these files reproduces
every score in [Results with fresh matrices](#results-with-fresh-matrices).
The fabm-tmm environment has no Matplotlib; plotting used the cgeniepy
environment. Matching cGENIE's age updates or testing finer transport sampling
remains separate work.

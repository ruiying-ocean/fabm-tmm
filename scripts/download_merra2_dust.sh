#!/bin/sh
# Download MERRA-2 M2TMNXADG monthly dust deposition (DUDP001-5, DUWT001-5) for 1991-2020 into OUTDIR,
# through NASA's Earthdata Cloud OPeNDAP (the old goldsmr4 OPeNDAP service returns 410 Gone).
# Needs Earthdata credentials in ~/.netrc. Re-runnable: existing files are skipped.
set -u
OUT=${1:?usage: download_merra2_dust.sh OUTDIR}
mkdir -p "$OUT"
BASE=https://opendap.earthdata.nasa.gov/collections/C1276812865-GES_DISC/granules
CE="/DUDP001;/DUDP002;/DUDP003;/DUDP004;/DUDP005;/DUWT001;/DUWT002;/DUWT003;/DUWT004;/DUWT005;/lat;/lon;/time"
COOKIES="$OUT/.cookies"
fail=0
for y in $(seq 1991 2020); do
  if [ "$y" -le 1991 ]; then s=100; elif [ "$y" -le 2000 ]; then s=200; elif [ "$y" -le 2010 ]; then s=300; else s=400; fi
  for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
    ls "$OUT"/MERRA2_*.tavgM_2d_adg_Nx.$y$m.nc4 >/dev/null 2>&1 && continue
    ok=0
    for st in $s 401; do  # a few months were reprocessed as stream 401
      name=MERRA2_$st.tavgM_2d_adg_Nx.$y$m.nc4
      if curl -sfn -L -b "$COOKIES" -c "$COOKIES" -o "$OUT/$name.part" \
           "$BASE/M2TMNXADG.5.12.4%3A$name.dap.nc4?dap4.ce=$CE"; then
        mv "$OUT/$name.part" "$OUT/$name"; echo "ok $name"; ok=1; break
      fi
      rm -f "$OUT/$name.part"
    done
    [ $ok = 1 ] || { echo "FAILED $y$m" >&2; fail=1; }
  done
done
exit $fail

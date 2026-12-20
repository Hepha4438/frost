#!/bin/bash
E=audit/envswap
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
for n in pynn sk sp nb np; do
  OVERLAY=$E/ovl_$n nice -n 19 $E/venv_a/bin/python -I $E/run_metrics.py a+$n 5 7 10 21 23 2>&1 | grep --line-buffered -v -i warn | cut -c1-300 | tail -60
  echo "=== finished $n"
done
echo BISECTDONE

#!/bin/bash
# sequential, 1 thread, nice 19: env a (Kaggle today), env b (PyPI latest before 2026-12-08), env c (existing Mac conda env fds_arm; scib 0.6.2 via SCIB_PATH)
E=audit/envswap
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1
nice -n 19 $E/venv_a/bin/python -I $E/run_metrics.py a 5 7 10 21 23 2>&1 | grep -v -i warn
nice -n 19 $E/venv_b/bin/python -I $E/run_metrics.py b 5 7 10 21 23 2>&1 | grep -v -i warn
SCIB_PATH=/tmp/scib0.6.2 nice -n 19 /usr/local/Caskroom/miniforge/base/envs/fds_arm/bin/python -I $E/run_metrics.py c 5 7 10 21 23 2>&1 | grep -v -i warn
echo ALLDONE

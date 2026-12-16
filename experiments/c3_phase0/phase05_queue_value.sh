#!/usr/bin/env bash
# Run on the same host as the existing C job. Does not open the simulator.
set -eu
cd /workspace/home/c3_phase0_partnr
E=experiments/c3_phase0
C="$E/outputs/phase05/control_v1"
PY=/workspace/home/miniconda3/envs/c3_phase0_habitat/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/$C/tmp" XDG_CACHE_HOME="$PWD/$C/cache" MPLCONFIGDIR="$PWD/$C/mpl"
export PYTHONPATH="$PWD:$PWD/$E:${PYTHONPATH:-}"
echo "Waiting for complete paired data $(date -Is)"
# Read existing completion markers. Never contend for the simulator lock.
until grep -qx 'CONTROL_ANALYSIS_COMPLETE 600' "$C/analysis.log"; do
    if ! kill -0 "$(cat "$C/analysis.pid")" 2>/dev/null; then
        grep -qx 'CONTROL_ANALYSIS_COMPLETE 600' "$C/analysis.log" && break
        echo 'Upstream analysis stopped before completion' >&2
        exit 1
    fi
    sleep 45
done
grep -qx CONTROL_COMPLETE "$C/control.log"
test "$(wc -l < "$C/controls.jsonl")" -eq 600
echo "Beginning grouped value evaluation $(date -Is)"
exec "$PY" -Bu "$E/phase05_value.py" --server

#!/usr/bin/env bash
set -Eeuo pipefail
cd /workspace/home/c3_phase0_partnr
PY=/workspace/home/miniconda3/envs/c3_phase0_habitat/bin/python
CFG=experiments/c3_phase0/config.yaml
OUT=experiments/c3_phase0/outputs/real/recovery_01
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="/workspace/home/c3_phase0_partnr:/workspace/home/c3_phase0_partnr/experiments/c3_phase0:${PYTHONPATH:-}"

echo "[$(date -Is)] === STAGE 4.1: 1_collect_trajectories.py ==="
if [ ! -f "$OUT/fork_points.jsonl" ]; then
    "$PY" experiments/c3_phase0/1_collect_trajectories.py --config "$CFG" --output-dir "$OUT"
else
    echo "[$(date -Is)] fork_points.jsonl already exists, skipping collection."
fi

echo "[$(date -Is)] === STAGE 4.2: 2_run_fork_experiment.py ==="
"$PY" experiments/c3_phase0/2_run_fork_experiment.py --config "$CFG" --output-dir "$OUT"

echo "[$(date -Is)] === STAGE 4.3: 3_analyze_results.py ==="
"$PY" experiments/c3_phase0/3_analyze_results.py --config "$CFG" --output-dir "$OUT"

echo "[$(date -Is)] === STAGE4_ALL_DONE ==="

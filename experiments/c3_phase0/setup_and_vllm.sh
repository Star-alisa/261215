#!/usr/bin/env bash
# C3 Phase 0 launcher: run from any directory.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${PHASE0_CONFIG:-${SCRIPT_DIR}/config.yaml}"
HABITAT_ENV="${PHASE0_HABITAT_ENV:-habitat-llm}"
VLLM_ENV="${PHASE0_VLLM_ENV:-c3-vllm}"
MOCK_ENV="${PHASE0_MOCK_ENV:-c3-mock}"
REAL_OUTPUT="${PHASE0_OUTPUT_DIR:-${SCRIPT_DIR}/outputs/real}"
MOCK_OUTPUT="${PHASE0_MOCK_OUTPUT_DIR:-${SCRIPT_DIR}/outputs/mock}"
SYNTHETIC_OUTPUT="${PHASE0_SYNTHETIC_OUTPUT_DIR:-${SCRIPT_DIR}/outputs/synthetic}"
export PYTHONUNBUFFERED=1 PYTHONHASHSEED=42 TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
cd "${REPO_ROOT}"
trap 'echo "[ERROR] Command failed at line ${LINENO}" >&2' ERR
log() { printf '[C3-Phase0] %s\n' "$*"; }
die() { printf '[C3-Phase0][ERROR] %s\n' "$*" >&2; exit 1; }
require_command() { command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1"; }
require_file() { [[ -f "$1" ]] || die "Required file not found: $1"; }
init_conda() { require_command conda; source "$(conda info --base)/etc/profile.d/conda.sh"; }
activate_env() { init_conda; conda activate "$1"; log "Activated $1: $(command -v python)"; python --version; }
ensure_env() {
    init_conda
    if ! conda env list --json | "$(conda info --base)/bin/python" -c 'import json,os,sys; sys.exit(0 if any(os.path.basename(os.path.normpath(p))==sys.argv[1] for p in json.load(sys.stdin)["envs"]) else 1)' "$1"; then
        conda create -n "$1" "python=$2" pip -y
    fi
    conda activate "$1"
}
config_get() {
    python - "${CONFIG}" "$1" <<'PY'
import sys,yaml
with open(sys.argv[1],encoding='utf-8') as f: value=yaml.safe_load(f)
for key in sys.argv[2].split('.'): value=value[key]
print('' if value is None else str(value).lower() if isinstance(value,bool) else value)
PY
}
check_gpu() {
    require_command nvidia-smi
    nvidia-smi -L
    nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv
    if nvidia-smi -L | grep -q H200; then log 'H200 detected'; else log 'WARNING: H200 not detected'; fi
}
check_torch_cuda() {
    python - <<'PY'
import torch
print('PyTorch:',torch.__version__,'CUDA runtime:',torch.version.cuda)
if not torch.cuda.is_available(): raise SystemExit('CUDA unavailable')
for i in range(torch.cuda.device_count()):
    p=torch.cuda.get_device_properties(i)
    print(i,p.name,(p.major,p.minor),round(p.total_memory/2**30,2),'GiB')
    if 'H200' in p.name and (p.major,p.minor)!=(9,0): raise SystemExit('Unexpected H200 compute capability')
PY
}
install_client_dependencies() {
    python -m pip install 'PyYAML>=6,<7' 'requests>=2.31,<3' 'numpy>=1.22,<2' 'pandas>=2,<3' 'scipy>=1.10,<1.14' 'scikit-learn>=1.3,<1.7' 'matplotlib>=3.7,<3.10'
    python -m pip check
}
install_client() {
    activate_env "$HABITAT_ENV"; install_client_dependencies
    python -c 'import habitat,habitat_sim,habitat_llm; print("PARTNR imports: PASS")'
}
install_mock() { ensure_env "$MOCK_ENV" 3.11; install_client_dependencies; }
install_vllm() {
    check_gpu; ensure_env "$VLLM_ENV" 3.11
    python -m pip install 'PyYAML>=6,<7'
    python -m pip install "vllm==$(config_get vllm.version)" 'requests>=2.31,<3'
    python -m pip check; check_torch_cuda
    python -c 'import vllm; print(vllm.__version__)'
}
serve_vllm() {
    check_gpu; activate_env "$VLLM_ENV"; require_file "$CONFIG"
    export CUDA_VISIBLE_DEVICES="${PHASE0_VLLM_GPU:-$(config_get vllm.cuda_visible_devices)}"
    check_torch_cuda; require_command vllm
    local profile model revision host port key_env key
    profile="$(config_get llm.profile)"; model="$(config_get "llm.profiles.${profile}.model")"
    revision="$(config_get "llm.profiles.${profile}.revision")"
    host="$(config_get vllm.host)"; port="$(config_get vllm.port)"
    key_env="$(config_get llm.api_key_env)"; key="${!key_env:-EMPTY}"
    if [[ "$host" != 127.0.0.1 && "$host" != localhost && "$key" == EMPTY ]]; then die 'Non-loopback server requires a non-default API key'; fi
    export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
    local args=(serve "$model" --served-model-name "$(config_get llm.served_model_name)" --host "$host" --port "$port" --dtype "$(config_get vllm.dtype)" --tensor-parallel-size "$(config_get vllm.tensor_parallel_size)" --max-model-len "$(config_get vllm.max_model_len)" --gpu-memory-utilization "$(config_get vllm.gpu_memory_utilization)" --max-num-seqs "$(config_get vllm.max_num_seqs)" --max-logprobs -1 --logprobs-mode raw_logprobs --generation-config vllm --seed "$(config_get experiment.seed)" --api-key "$key")
    if [[ -n "$revision" ]]; then args+=(--revision "$revision"); fi
    mkdir -p "${SCRIPT_DIR}/outputs"; python -m pip freeze > "${SCRIPT_DIR}/outputs/vllm_environment.txt"
    log "Serving $model at http://$host:$port/v1 (foreground)"
    exec vllm "${args[@]}"
}
smoke_test() {
    require_file "$CONFIG"
    # Use the exact same entropy implementation as the experiment.
    PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}" python - "$CONFIG" <<'PY'
import sys,time
from schemas import load_config, PolicyObservation
from vllm_client import make_llm_client
cfg=load_config(sys.argv[1]); client=make_llm_client(cfg)
try:
    deadline=time.monotonic()+cfg['vllm']['startup_timeout_seconds']
    while True:
        try:
            print('Model identity:',client.model_identity()); break
        except Exception as e:
            if time.monotonic()>=deadline: raise
            print('Waiting for vLLM:',e); time.sleep(5)
    obs=PolicyObservation('Move cup to table.','cup_0 is on counter_0.',{'Navigate':['cup_0','table_0'],'Pick':['cup_0'],'Wait':['']})
    result=client.fast(obs,seed=cfg['experiment']['seed'],compute_entropy=True)
    print('Full-vocabulary logprobs: PASS')
    print('Token IDs:',result.entropy_vocab_size,'Mass:',result.entropy_probability_mass,'Entropy (nats):',result.U_t)
    print('Action:',result.action.canonical(),'parse_ok:',result.parse_ok)
finally: client.close()
PY
}
check_experiment_files() {
    for name in schemas.py vllm_client.py partnr_adapter.py 1_collect_trajectories.py 2_run_fork_experiment.py 3_analyze_results.py; do require_file "${SCRIPT_DIR}/$name"; done
    require_file "$CONFIG"
}
configure_habitat_runtime() {
    export CUDA_VISIBLE_DEVICES="${PHASE0_HABITAT_GPU:-$(config_get partnr.cuda_visible_devices)}"
    export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
}
run_stage() { local script="$1" out="$2"; shift 2; python "${SCRIPT_DIR}/${script}" --config "$CONFIG" --output-dir "$out" "$@"; }
preflight_real() {
    activate_env "$HABITAT_ENV"; configure_habitat_runtime; smoke_test
    # Independent adapter preflight is usable before batch 3 is installed.
    python "${SCRIPT_DIR}/partnr_adapter.py" --config "$CONFIG"
}
run_real() {
    activate_env "$HABITAT_ENV"; check_experiment_files; configure_habitat_runtime; smoke_test; mkdir -p "$REAL_OUTPUT"
    run_stage 1_collect_trajectories.py "$REAL_OUTPUT"
    run_stage 2_run_fork_experiment.py "$REAL_OUTPUT"
    run_stage 3_analyze_results.py "$REAL_OUTPUT"
}
resume_real() {
    activate_env "$HABITAT_ENV"; check_experiment_files; configure_habitat_runtime; smoke_test
    require_file "$REAL_OUTPUT/fork_points.jsonl"; require_file "$REAL_OUTPUT/run_manifest.json"
    run_stage 2_run_fork_experiment.py "$REAL_OUTPUT"
    run_stage 3_analyze_results.py "$REAL_OUTPUT"
}
run_mock() {
    activate_env "$MOCK_ENV"; check_experiment_files; mkdir -p "$MOCK_OUTPUT"
    run_stage 1_collect_trajectories.py "$MOCK_OUTPUT" --mock_env --mock_llm
    run_stage 2_run_fork_experiment.py "$MOCK_OUTPUT" --mock_env --mock_llm
    run_stage 3_analyze_results.py "$MOCK_OUTPUT"
}
generate_synthetic() { activate_env "$MOCK_ENV"; require_file "${SCRIPT_DIR}/3_analyze_results.py"; mkdir -p "$SYNTHETIC_OUTPUT"; run_stage 3_analyze_results.py "$SYNTHETIC_OUTPUT" --generate_mock; }
show_help() { cat <<EOF
C3 Phase 0 launcher
Usage: bash setup_and_vllm.sh COMMAND
  gpu              Check NVIDIA GPUs
  install-client   Install client dependencies in Habitat environment
  install-vllm     Create vLLM environment and install dependencies
  install-mock     Create CPU mock environment
  serve            Start vLLM in foreground
  check            Verify exact entropy API support
  preflight        Verify real PARTNR adapter
  run              Run real experiment (requires batches 3 and 4)
  resume           Resume fork experiment and analyze
  run-mock         Run complete CPU mock experiment (requires batches 3 and 4)
  synthetic        Generate synthetic analysis test data (requires batch 4)
  help             Show this message
Overrides: PHASE0_CONFIG, PHASE0_OUTPUT_DIR, PHASE0_MOCK_OUTPUT_DIR,
PHASE0_SYNTHETIC_OUTPUT_DIR, PHASE0_HABITAT_ENV, PHASE0_VLLM_ENV,
PHASE0_MOCK_ENV, PHASE0_VLLM_GPU, PHASE0_HABITAT_GPU, HF_HOME, VLLM_API_KEY
Config: $CONFIG
Repository: $REPO_ROOT
EOF
}
case "${1:-help}" in
    gpu) check_gpu;; install-client) install_client;; install-vllm) install_vllm;; install-mock) install_mock;;
    serve) serve_vllm;; check) activate_env "$VLLM_ENV"; smoke_test;; preflight) preflight_real;;
    run) run_real;; resume) resume_real;; run-mock) run_mock;; synthetic) generate_synthetic;;
    help|-h|--help) show_help;; *) show_help; die "Unknown command: $1";;
esac

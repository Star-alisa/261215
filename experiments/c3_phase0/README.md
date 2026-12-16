# C3 Phase 0 — Counterfactual Value of Thinking

Research experiment for dynamic human–robot collaboration in official PARTNR / Habitat 3.0, with local vLLM on NVIDIA H200. The first two batches contain the six files listed below; the final three scripts are delivered in batches 3 and 4. This is a Phase 0 feasibility test, not a confirmatory benchmark.

```text
partnr-planner/
└── experiments/c3_phase0/
    ├── README.md
    ├── setup_and_vllm.sh
    ├── config.yaml
    ├── schemas.py
    ├── vllm_client.py
    ├── partnr_adapter.py
    ├── 1_collect_trajectories.py   # batch 3
    ├── 2_run_fork_experiment.py    # batch 3
    ├── 3_analyze_results.py        # batch 4
    └── outputs/
        ├── real/
        ├── mock/
        └── synthetic/
```

## 1. Experimental protocol

Collect 25 distinct episodes with the fast policy, sample 200 nonterminal decision states, and replay each from a seeded reset. Every selected state must pass exact exported-state and joint-action replay checks. Use episode-balanced sampling, minimum five environment ticks between selected points, and no more than 12 forks per episode. Do not duplicate states to satisfy the quota.

- A: fast action (zero explicit reasoning budget), no wait, then fast policy for H=30 additional environment ticks or termination.
- B: think using only the original fork observation, budget B=200 tokens, robot-only no-op while the autonomous humanoid continues joint steps, execute the previously generated action, then the same fast policy for H ticks or termination. If terminal during waiting, skip the initial action.
- Initial fast and think actions are reused across speeds, and continuation uses only current observations, not the CoT. H is an environment-tick limit, not the number of skill calls. The final skill may be cut short at that boundary.

| Speed | k ticks / 100 tokens | B waiting ticks |
|---|---:|---:|
| slow | 5 | 10 |
| medium | 15 | 30 |
| fast | 30 | 60 |

The 600 pairs comprise 1,200 branch evaluations. Speed changes deliberation opportunity cost, not the physics timestep or humanoid locomotion speed. Charge the fixed reasoning budget, not actual generated length. The 20-token fallback is logged but excluded from primary waiting cost. Qwen2.5 explicit CoT is not a separate model reasoning channel, and 200 is an upper bound on primary completion tokens, including any final action. This is not wall-clock latency measurement.

## 2. Metrics

`J = partial_success - alpha * steps - beta * collisions`, where partial success is the branch-end task fraction in [0,1], alpha=0.001, beta=0.01, and costs are fork-relative. Count actual waiting, initial skill ticks, continuation ticks, and at most one controlled-robot collision event per tick. Never silently substitute global collision counts or zero for unavailable metrics. `delta_v = J_B - J_A`. Also report delta partial success, delta steps and delta collisions separately.

- U_t: Shannon entropy in nats of the first generated token after the fast action prefix. Full-vocabulary raw logprobs, token-ID keys, no top-K renormalization, vocabulary and mass verification, and first-token ID agreement between probe and actual completion. This is not semantic-action entropy. Mock entropy is synthetic.
- E_t: ticks since last progress increase (epsilon=1e-6) plus explicit action failure events during the previous W=20 ticks. Attribute failures to their completion tick.
- D_t: 3-D Euclidean base distance in meters and same-room boolean from verified scene/world-graph data. Unknown room is null rather than false.

## 3. H200 installation

Linux, Conda, Git LFS, and a driver compatible with the selected inference wheel are prerequisites. Check the GPU and driver:

```bash
nvidia-smi
nvidia-smi -L
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
```

Clone official PARTNR unless a lab-specific repository is provided. Record the exact commit and submodule revisions; do not change them during a run.

```bash
git clone --recursive https://github.com/facebookresearch/partnr-planner.git
cd partnr-planner
git submodule sync --recursive
git submodule update --init --recursive
git rev-parse HEAD
git submodule status --recursive
```

Extract this package into the repository root. Keep Habitat and vLLM in distinct Python environments to avoid conflicting PyTorch/CUDA/Transformers dependencies. The following is the previously selected reference installation baseline; verify it against the checkout's official [INSTALLATION.md](https://github.com/facebookresearch/partnr-planner/blob/main/INSTALLATION.md) and the server driver. The H200 compute capability is 9.0. The CUDA version in nvidia-smi is a driver compatibility indicator, not necessarily the local toolkit version.

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -n habitat-llm python=3.9.2 cmake=3.14.0 -y
conda activate habitat-llm
conda install pytorch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 pytorch-cuda=12.4 -c pytorch -c nvidia -y
conda install habitat-sim=0.3.3 withbullet headless -c conda-forge -c aihabitat -y
python -m pip install -e ./third_party/habitat-lab/habitat-lab
python -m pip install -e ./third_party/habitat-lab/habitat-baselines
python -m pip install -e ./third_party/transformers-CFG
python -m pip install -r requirements.txt
python -m pip install -e .
```

If binary Habitat-Sim packages are unavailable, use its official source-build process. Headless rendering requires working graphics/EGL support.

### Assets and episodes

Follow the exact dataset instructions of the checked-out PARTNR version. Reference commands for a fresh checkout:

```bash
git lfs install
mkdir -p data/versioned_data data/datasets
python -m habitat_sim.utils.datasets_download --uids rearrange_task_assets hab_spot_arm hab3-episodes habitat_humanoids --data-path data/ --no-replace --no-prune
git clone --recursive https://huggingface.co/datasets/ai-habitat/OVMM_objects data/objects_ovmm
git clone -b partnr https://huggingface.co/datasets/hssd/hssd-hab data/versioned_data/hssd-hab
git -C data/versioned_data/hssd-hab lfs pull
git clone https://huggingface.co/datasets/ai-habitat/partnr_episodes data/versioned_data/partnr_episodes
git -C data/versioned_data/partnr_episodes lfs pull
[[ -e data/hssd-hab ]] || ln -s versioned_data/hssd-hab data/hssd-hab
[[ -e data/datasets/partnr_episodes ]] || ln -s ../versioned_data/partnr_episodes data/datasets/partnr_episodes
[[ -e data/models ]] || ln -s versioned_data/partnr_episodes/checkpoints data/models
```

Default episode path: `data/datasets/partnr_episodes/v0_0/val_mini.json.gz`. If the split has fewer than 25 usable episodes, select a larger split in config.yaml. Dataset paths and Hydra config must be verified against the actual checkout.

### Client and inference environment

```bash
bash experiments/c3_phase0/setup_and_vllm.sh install-client
bash experiments/c3_phase0/setup_and_vllm.sh install-vllm
```

Reference vLLM version: 0.15.0. Change only after compatibility validation. In config.yaml choose `llm.profile` from `qwen25_7b`, `qwen25_32b`, `qwen25_vl_7b`, `qwen25_vl_32b`. VL profiles use the same text observation protocol, not images. Pin checkpoint revisions for real runs, and verify actual vocabulary size against the checkpoint and API; a mismatch is fatal. A single H200 is a starting configuration, not a guarantee of memory capacity for every checkpoint and Habitat workload. Default BF16, TP=1, context 8192, GPU memory fraction .78, one sequence, raw full-vocabulary logprobs. Leave room for simulation; use separate GPUs where available.

Terminal A:

```bash
bash experiments/c3_phase0/setup_and_vllm.sh serve
```

Terminal B:

```bash
bash experiments/c3_phase0/setup_and_vllm.sh check
```

The check verifies the served model, full token-ID logprob coverage, probability mass, finite entropy and first-token consistency. Do not reduce logprobs to a truncated top-K just to pass the check. The server binds to 127.0.0.1:8000 by default. For remote use, use an authenticated SSH tunnel or secure deployment, not a publicly exposed endpoint. GPU overrides: `PHASE0_VLLM_GPU` and `PHASE0_HABITAT_GPU`.

## 4. Available now: local tests and real preflight

```bash
bash experiments/c3_phase0/setup_and_vllm.sh install-mock
conda activate c3-mock
cd experiments/c3_phase0
python schemas.py
bash -n setup_and_vllm.sh
python vllm_client.py --config config.yaml --mock_llm
python partnr_adapter.py --config config.yaml --mock_env
```

No GPU or model weights are required for the mock checks. The adapter has a deterministic simulated moving teammate, navigation, interaction, collision and progress logic. Mock results verify software only. The real adapter must be tested from the PARTNR root after installation and starting vLLM:

```bash
bash experiments/c3_phase0/setup_and_vllm.sh preflight
```

`SERVER_CHECK` comments in partnr_adapter.py identify version-sensitive real integration. Check dataset/episode selection, agent UIDs, action-space mapping, robot-only wait, autonomous humanoid movement, task and collision measures, graph and room data, skill/controller state, replay and seed handling. The teammate is a deterministic scripted task-helper/patrol policy, not the official learned or LLM teammate. Verify kinematic-mode collision semantics. Do not replace missing real measurements with mock data. The preflight requires movement of at least 0.10 m over 20 waiting ticks and robot drift at most 0.02 m. A legitimate stationary human at an individual fork is recorded rather than post hoc excluded.

Replay regenerates controller logic and checks actual joint actions and state hashes at every tick. Snapshot data include identity, step, agent/object transforms, velocities, articulated joints, grasps, task predicates, counters, controller states, exposed RNG state, observation and graph. No floating rounding is used in strict fingerprints. Hash equality cannot prove equality of hidden C++ physics or other unexported internal state. Audit exclusions before real claims. Fail closed on mismatches.

## 5. Full experiment commands (after batches 3 and 4)

```bash
bash experiments/c3_phase0/setup_and_vllm.sh run-mock
bash experiments/c3_phase0/setup_and_vllm.sh synthetic
bash experiments/c3_phase0/setup_and_vllm.sh run
```

The final command assumes vLLM is already serving and the Habitat environment is ready. Equivalent real stages, from repository root:

```bash
conda activate habitat-llm
python experiments/c3_phase0/1_collect_trajectories.py --config experiments/c3_phase0/config.yaml --output-dir experiments/c3_phase0/outputs/real
python experiments/c3_phase0/2_run_fork_experiment.py --config experiments/c3_phase0/config.yaml --output-dir experiments/c3_phase0/outputs/real
python experiments/c3_phase0/3_analyze_results.py --config experiments/c3_phase0/config.yaml --output-dir experiments/c3_phase0/outputs/real
```

Stage 1 writes `run_manifest.json`, `trajectories.jsonl`, `fork_points.jsonl`, `sanity_checks.jsonl`. Stage 2 writes `results.jsonl` and `errors.jsonl`. One completed result contains both branches; resume key `(fork_id, speed)`. Flush and fsync rows, repair truncated final rows, reject malformed interior rows or conflicting duplicates. One writer per output directory. Stage 3 writes `analysis/summary_statistics.csv`, `speed_significance.csv`, `feature_correlations.csv`, `feature_auroc.csv`, `delta_v_violin.png`, `delta_v_histogram.png`, `speed_sensitivity.png`, `predictor_comparison.png`, `go_no_go_report.md`.

Resume without changing the fork dataset or configuration:

```bash
bash experiments/c3_phase0/setup_and_vllm.sh resume
```

Compare manifest identities (config, model, dataset, seed, source and software), verify fork checksum, and use a new output directory if any identity changes. Example: `export PHASE0_OUTPUT_DIR="$PWD/experiments/c3_phase0/outputs/real_32b"`. Mock and synthetic records must never be mixed with real records. Synthetic generation is a separate statistical test (`--generate_mock`), not simulated trajectory evidence.

## 6. Statistics and decision report

RQ1: report mean, SD, variance, median, configured quantiles, positive/zero/negative shares, and episode-cluster bootstrap CIs, by speed. RQ2: use matched complete forks for slow–medium, medium–fast, slow–fast contrasts; Wilcoxon and paired t-tests, paired effect sizes, Holm adjustment. Treat fork-level p-values as exploratory; use episode-aggregated paired tests and cluster bootstrap for dependence-aware evidence. Show progress and cost components separately: a decline driven mechanically by alpha is not evidence of a humanoid-specific effect.

RQ3: Spearman correlations and grouped-CV AUROC for delta_v>0. Compare U, E, distance, same_room, D, E+D and U+E+D. Per-speed and pooled analyses; include speed as pooled covariate. No episode crosses training and test partitions; fit scaling and missing-value imputation inside each training fold. Undefined correlations and single-class AUROC are unavailable, not zero or 0.5.

Quality gate: >=180 complete forks, >=20 episodes, >=90% matched comparisons, strict replay and active humanoid preflight passed, required measurements available. Signal gate: at least one speed SD>=.03; at least one speed both positive and negative share>=10%; mean slow-to-fast decline>=.02; episode-level slow–fast Holm-adjusted Wilcoxon p<.05; at least one grouped-CV AUROC>=.60. GO if quality and all signal gates pass; NO-GO if quality passes and a signal gate fails; INCONCLUSIVE if quality fails or necessary estimates are undefined. Mock/synthetic reports always SOFTWARE TEST ONLY. Thresholds are exploratory design choices, not universal scientific standards.

## 7. Limits and reproducibility

The experiment measures net value of deliberation plus waiting, not pure reasoning quality. The branches end at potentially different simulated times, entropy is token-level, the teammate is simulated, and multiple states from the same episode are dependent. A future mechanistic control could use Wait+Fast and Think+No-Wait, neither part of this primary design. A negative result is not proof adaptive deliberation is impossible.

The first two batches are not an end-to-end experiment yet. The real adapter and live inference require server-side verification. This package reconstructs the earlier chat-only batch 1 while retaining configuration keys, schema version, dataclass fields and public interfaces; batch 2 source is unchanged. The shell smoke test now uses the actual batch 2 inference client, and its independent preflight is usable without batch 3.

References: [PARTNR](https://github.com/facebookresearch/partnr-planner), [Habitat-Lab](https://github.com/facebookresearch/habitat-lab), [vLLM reference version](https://docs.vllm.ai/en/v0.15.0/), [Qwen](https://huggingface.co/Qwen).

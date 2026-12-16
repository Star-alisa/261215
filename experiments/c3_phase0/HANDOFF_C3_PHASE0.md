# C3 Phase 0 真实 PARTNR 实验交接文档

> **交接时间**：2026-12-14 01:00（UTC+8）  
> **当前状态**：阶段 1–3 已全部验证通过；**阶段 4 全量真实实验正在 H200 服务器后台稳定运行中**（本地电脑无需挂机）。

---

## 一、服务器信息与严格权限边界

### 1. 服务器连接与硬件
- **SSH 连接**：`ssh -p 31367 root@10.24.1.200`（密码：`654321`，内部使用请妥善保管）
- **GPU**：`NVIDIA H200`（143,771 MiB 显存，驱动 `580.178.04`，CUDA `13.0`）
- **GPU 共存注意**：服务器上存在长期占用显存的进程 PID `630784`（约 10.9 GiB），**切勿杀死或干预该进程**，它会自动让行算力。
- **网络限制**：服务器无法直连 `github.com` 和 `huggingface.co`；可直连国内镜像 `mirrors.tuna.tsinghua.edu.cn`、`mirrors.aliyun.com/pypi/simple/`、`hf-mirror.com` 以及 `conda.anaconda.org/aihabitat`。

### 2. 已批准的目录访问范围（严格遵守，切勿越界）
- **读写权限（仅限以下两处）**：
  1. `/workspace/home/c3_phase0_partnr`（PARTNR 仓库、vLLM 独立环境、实验代码、数据集、日志及输出）
  2. `/workspace/home/miniconda3/envs/c3_phase0_habitat`（Habitat 3.0 / PARTNR 独立 Conda 环境）
- **仅只读权限**：
  1. `/workspace/home/.cache/huggingface`（离线读取模型权重）
  2. `/tmp`
- **禁止访问**：严禁访问、读取或修改 `/workspace/gaozihan`、`/workspace/XiongXiao_Project`、`/workspace/home/ZHANGYICHI` 或任何其他已有 Conda 环境与目录。如需访问新路径，必须先经负责人明确批准。

---

## 二、已完成的工作（阶段 1 – 阶段 3）

### 阶段 1：环境搭建与本地 vLLM 服务（已完成 ✅）
1. **PARTNR 仓库与分支**：
   - 从本地克隆 `facebookresearch/partnr-planner`（含 `third_party/habitat-lab` 与 `third_party/transformers-CFG` 子模块）上传至 `/workspace/home/c3_phase0_partnr`。
   - 已切换至独立分支 **`exp/c3-phase0`**，`git status -sb` 确认 **PARTNR 原始核心库零修改**；所有修改均限定在 `experiments/c3_phase0/` 内。
2. **独立 vLLM 环境**：
   - 位于 `/workspace/home/c3_phase0_partnr/envs/vllm`（Python 3.11 + `vllm==0.15.0` + `torch==2.9.1+cu128`）。
3. **本地 vLLM 服务已拉起并验证通过**：
   - **模型**：离线加载 `/workspace/home/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`（`Qwen/Qwen3-VL-8B-Instruct`，`vocab_size = 151936`）。
   - **端点**：`http://127.0.0.1:8000/v1`，`served_model_name = c3-phase0`，`--gpu-memory-utilization 0.45 --max-logprobs -1 --logprobs-mode raw_logprobs`。
   - **实测验证**：
     - 全词表首 token 精确香农熵 $U_t$：`151,936` 词表完整覆盖，概率质量 `1.000000136`（误差 $1.36 \times 10^{-7} \ll 10^{-3}$）。
     - `max_tokens` 预算截断 + Fallback 恢复：压测至 20 tokens 时触发 `finish_reason="length"` 与 `fallback_used=True`，成功恢复合法动作（`parse_ok=True`）。

### 阶段 2：真实 PARTNR 接口对齐与数据准备（已完成 ✅）
1. **Habitat 3.0 / PARTNR 独立环境**：
   - 安装于 `/workspace/home/miniconda3/envs/c3_phase0_habitat`（Python 3.9.2 + `habitat-sim=0.3.3 headless withbullet` + `torch==2.4.1+cu121` + `habitat-lab` + `habitat-baselines` + `transformers-CFG` + `habitat-llm` editable + `tensorboard==2.15.1` 适配 `protobuf==3.20.1`）。
2. **数据集准备（位于 `/workspace/home/c3_phase0_partnr/data/`）**：
   - 已下载：`hab_spot_arm`（Spot 机器人）、`habitat_humanoids`（`female_2` Humanoid）、`partnr_episodes`（含 `ci.json.gz` / `val_mini.json.gz` / `val.json.gz` / `metadata`）、`hssd-partnr-ci`（含场景 `102344049` 与 `102817140`，软链接至 `data/hssd-hab`）。
   - 已从 `val_mini.json.gz` 提取场景 `102817140` 的前 30 个真实 Episode 生成 `data/datasets/partnr_episodes/v0_0/val_mini_102817140.json.gz`，并精准补齐全部所需 OVMM 物体资产（`data/objects_ovmm/`）。
3. **代码关键修改（本地 `experiments/c3_phase0/` 与服务器已完全同步）**：
   - `vllm_client.py`：当 `entropy_logprobs <= 0` 时显式传入 `vocab_size`（适配 vLLM 0.15.0 请求校验，要求 `logprobs` 为正整数）。
   - `partnr_adapter.py`：
     - 修复 `raw_env` 解包逻辑，兼容 `GymHabitatEnv` 嵌套 `.env.env._env`；
     - 修复 `_magnum.Matrix4`、关节物体 `root_linear_velocity` / `root_angular_velocity`、`WorldGraph` `Entity` 属性的确定性快照序列化；
     - 保持严格的全新 `EnvironmentInterface` 重建重置（验证发现同 Episode 复用 `reset_environment` 会产生内部状态哈希偏移，已回退至 100% 确定性重建模式）。
   - `config.yaml`：
     - 启用 `qwen3_vl_8b` profile（`vocab_size: 151936`）、`vllm.gpu_memory_utilization: 0.45`；
     - 对齐双智能体配置 `examples/planner_multi_agent_demo_config.yaml` 与 `dataset_path: data/datasets/partnr_episodes/v0_0/val_mini_102817140.json.gz`；
     - 基于实测 Humanoid 转向与行进曲线（初始转向约 20–25 ticks，随后 ~0.06–0.07 m/tick），校准 `humanoid_preflight_wait_steps: 40`，三档世界速度 `slow=5 (10 ticks)`、`medium=15 (30 ticks)`、`fast=30 (60 ticks)`；
     - 全量参数：`num_episodes: 30`、`num_fork_points: 200`、`max_forks_per_episode: 12`、`max_episode_steps: 550`、`max_consecutive_parse_failures: 10`。
   - 新增启动脚本 `run_stage4_real.sh`（串行执行 Stage 4.1 → 4.2 → 4.3，支持断点续跑）。

### 阶段 3：极小规模真实冒烟测试（已完成 ✅，0 报错）
- 配置：1 Episode（`ci.json.gz`）、3 Fork Points、3 档速度（9 组反事实对比 / 18 次 Rollout）。
- 输出留档：`/workspace/home/c3_phase0_partnr/experiments/c3_phase0/outputs/smoke_real/`。
- 关键指标：
  - **确定性回放一致性**：`3/3 = 100%`（所有 Fork 点 SHA-256 精确一致，机器人 `Wait[]` 漂移 `0.0 m`，Humanoid 自主位移 `0.83–2.42 m`）。
  - **动作合法率**：Branch A `9/9 (100%)`，Branch B `9/9 (100%)`，Fallback 触发率 `0/9 (0%)`。
  - **实测信号**：已观测到明显的速度敏感性与正/负 $\Delta V$（如 `t=129` 处随速度加快 $\Delta V$ 为 `-0.011 → -0.140 → -0.330`；`t=294` 处 `slow` 档为 `+0.015`）。
  - **单次耗时基准**：单次 Branch Rollout 约 `51.3 秒`，单组 Fork-Speed（A+B）约 `102.6 秒`。

---

## 三、当前后台运行状态（阶段 4 进行中 ⏳）

截至 2026-12-14 01:00，服务器上共有两个后台常驻进程（均已用 `nohup ... < /dev/null &` 脱离 SSH，本地关机不受影响）：

| 进程 | PID | 作用 | 日志路径 |
| :--- | :--- | :--- | :--- |
| `vllm serve` | `648663` | 托管 `Qwen/Qwen3-VL-8B-Instruct`（`127.0.0.1:8000`） | `/workspace/home/c3_phase0_partnr/vllm_server.log` |
| `run_stage4_real.sh` | `732401` | 顺序执行 `1_collect` → `2_run_fork` → `3_analyze` | `/workspace/home/c3_phase0_partnr/experiments/c3_phase0/outputs/real/stage4.log` |

- **实时进展**：`1_collect_trajectories.py` 已通过 Preflight 并完成 `Episode 1/30`（`550 ticks; 18 decisions; 9 spaced candidates`）。
  - *注*：此前跑过一轮 `25 Episodes / max_episode_steps=450`，32 分钟零报错跑完但仅得 180 个间隔候选点（不足 200），已调整为 `30 Episodes / max_episode_steps=550` 重跑，预计产出 ~250–270 候选点，稳妥满足 200 个 Fork 点目标。
- **预计总耗时**：约 **18–22 小时**（采集 30 Episodes 约 45 分钟 + 200 Fork 确定性校验约 2 小时 + 600 组 Fork-Speed Rollout 约 17–19 小时 + 统计分析 1 分钟）。

### 常用巡检与续跑命令（登录服务器后执行）

1. **查看进程、进度与日志**：
```bash
ps -fp 648663 732401
curl -s -H "Authorization: Bearer EMPTY" http://127.0.0.1:8000/v1/models
OUT=/workspace/home/c3_phase0_partnr/experiments/c3_phase0/outputs/real
wc -l "$OUT"/*.jsonl 2>/dev/null
grep -E "\[collect\]|\[fork\]|STAGE4" "$OUT/stage4.log" | tail -n 20
```

2. **如果 vLLM 意外退出，如何重启 vLLM**：
```bash
MODEL=/workspace/home/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
ENV=/workspace/home/c3_phase0_partnr/envs/vllm
LOG=/workspace/home/c3_phase0_partnr/vllm_server.log
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
nohup "$ENV/bin/vllm" serve "$MODEL" \
  --served-model-name c3-phase0 --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --tensor-parallel-size 1 --max-model-len 8192 \
  --gpu-memory-utilization 0.45 --max-num-seqs 1 \
  --max-logprobs -1 --logprobs-mode raw_logprobs \
  --generation-config vllm --seed 42 --api-key EMPTY \
  > "$LOG" 2>&1 < /dev/null &
```

3. **如果 Stage 4 意外中断，如何断点续跑**：
- 若 `fork_points.jsonl` 已生成，`run_stage4_real.sh` 会自动跳过阶段 4.1，且 `2_run_fork_experiment.py` 会自动从 `results.jsonl` 已有记录处续跑（不要删除 `outputs/real`）：
```bash
cd /workspace/home/c3_phase0_partnr
nohup bash experiments/c3_phase0/run_stage4_real.sh \
  >> experiments/c3_phase0/outputs/real/stage4.log 2>&1 < /dev/null &
```

---

## 四、接下来需要继续完成的任务（To-Do）

### 1. 短期必做（本次 Phase 0 收尾）
1. **巡检阶段 4 直至完成**：确认 `stage4.log` 出现 `STAGE4_ALL_DONE`，且 `results.jsonl` 达到 `600` 行（`200 fork_points × 3 speeds`），`errors.jsonl` 为空或极低。
2. **检查并同步最终产物**：
   - 服务器输出目录：`/workspace/home/c3_phase0_partnr/experiments/c3_phase0/outputs/real/analysis/`
   - 核心文件：`go_no_go_report.md`、`summary_statistics.csv`、全部高清图表（`.png`）以及原始 `results.jsonl` / `sanity_checks.jsonl`。
   - 建议将 `outputs/real/analysis/` 打包拉回本地工作区备份（例如 `c3_phase0_real_analysis/`）。
3. **解读 Go/No-Go 结论并向教授汇报**：
   - 重点核对质量门控（完整 Fork 点 ≥ 180、唯一 Episode ≥ 20、有效对比例 ≥ 90%、确定性回放 100% 通过）与信号门控（$\text{SD}(\Delta V) \ge 0.03$、正/负比例各 ≥ 10%、`slow → fast` 下降 ≥ 0.02、Holm 校正 $p \le 0.05$、预测 AUROC ≥ 0.60）。

### 2. 中期可选扩展（视 Go/No-Go 结果与教授意见决定）
- **多场景泛化验证**：当前 30 个 Episode 均来自 `val_mini.json.gz` 中已下载的场景 `102817140`。若需覆盖 `val_mini.json.gz` 全部 6 个场景，可通过 `hf-mirror.com` 补齐其余 5 个 HSSD 场景（`102344529`、`102816756`、`103997895_171031182`、`106366386_174226770`、`106366410_174226806`）与对应 OVMM 物体后在独立输出目录重跑。
- **若判定为 Go**：按 `Multi_Agent_C3_Research_Proposal.md` 推进下一阶段（基于 $U_t, E_t, D_t$ 与世界速度设计动态思考触发/预算分配策略）。
- **若判定为 No-Go / 信号偏弱**：结合 `go_no_go_report.md` 诊断具体未通过的门控项（例如更换更强推理模型、拉大 `k_fast` 或 `reasoning_budget_tokens`、检验任务类型与协同耦合度）。

---

## 五、已知坑点与避坑备忘

1. **vLLM 0.15.0 `logprobs` 参数**：服务端需传 `--max-logprobs -1 --logprobs-mode raw_logprobs`，但 `/v1/completions` 请求体不能传 `logprobs: -1`，必须传正整数 `vocab_size`（`151936`）。已在 `vllm_client.py` 修复。
2. **`hf-mirror.com` 限流**：切勿高并发调 `list_repo_files` API；建议先 `GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --no-checkout` 获取文件清单，再用单会话 `requests.Session()` 带 429 指数退避下载所需文件，并设置 `HF_HUB_DISABLE_XET=1`。
3. **依赖兼容**：PARTNR 的 `requirements.txt` 锁定 `protobuf==3.20.1`，故 `c3_phase0_habitat` 环境必须使用 `tensorboard==2.15.1`（切勿升级 tensorboard）。
4. **不要启用同 Episode Sim 复用**：`EnvironmentInterface.reset_environment(move_to_next_episode=False)` 与首次构造存在细微状态差异，会触发 `ReplayMismatchError`，必须保持每次 `reset()` 全新重建以确保 100% 确定性。

---

## 六、交给下一位 AI Agent 的接手提示词（直接复制使用）

```markdown
你是一位精通 Embodied AI、Habitat 3.0 / PARTNR、vLLM 部署与科研实验分析的资深工程师。现在请你接手 **C3 Phase 0（反事实“思考价值 Value of Thinking”验证实验）** 的后续推进与收尾工作。

### 1. 环境与连接信息
- **远端 H200 服务器**：`ssh -p 31367 root@10.24.1.200`（密码：`654321`）
- **本地工作目录**：`c:\Users\12254\Desktop\任务\paper`（核心实验代码在 `experiments/c3_phase0/`，详细交接记录在 `HANDOFF_C3_PHASE0.md`）
- **服务器唯一允许操作目录（严格遵守，切勿越界）**：
  - 读写：`/workspace/home/c3_phase0_partnr`、`/workspace/home/miniconda3/envs/c3_phase0_habitat`
  - 只读：`/workspace/home/.cache/huggingface`、`/tmp`
  - 严禁触碰服务器上其他任何目录或 Conda 环境，严禁改动 PARTNR 原库文件（所有代码修改仅限 `experiments/c3_phase0/`），严禁杀死或干预 GPU 上的无关进程 PID `630784`。

### 2. 已完成进度（请勿重复从零搭建）
- **阶段 1–3 已全部通过**：
  - 本地 vLLM 0.15.0（环境 `/workspace/home/c3_phase0_partnr/envs/vllm`）已托管离线模型 `Qwen/Qwen3-VL-8B-Instruct`（`http://127.0.0.1:8000/v1`，`served_model_name=c3-phase0`，`vocab_size=151936`，全词表首 token 熵 $U_t$ 与 `max_tokens` 截断均已验证通过）。
  - Habitat 3.0 / PARTNR 独立环境 `/workspace/home/miniconda3/envs/c3_phase0_habitat` 与 30-Episode 数据集 `data/datasets/partnr_episodes/v0_0/val_mini_102817140.json.gz`（场景 `102817140` + 对应 OVMM 物体）已就绪。
  - 阶段 3（1 Episode × 3 Fork Points × 3 Speeds）真实冒烟测试 0 报错通过，确定性回放 100% 一致，Branch A/B 动作合法率 100%，已观测到真实速度敏感的 $\Delta V$ 信号。
- **阶段 4 已在服务器后台启动**：
  - 启动脚本：`/workspace/home/c3_phase0_partnr/experiments/c3_phase0/run_stage4_real.sh`（顺序执行 `1_collect_trajectories.py` → `2_run_fork_experiment.py` → `3_analyze_results.py`，内置断点续跑）。
  - 输出目录：`/workspace/home/c3_phase0_partnr/experiments/c3_phase0/outputs/real/`
  - 日志文件：`/workspace/home/c3_phase0_partnr/experiments/c3_phase0/outputs/real/stage4.log`

### 3. 你接手后的首要任务
1. 先阅读 `HANDOFF_C3_PHASE0.md`，然后通过 SSH 只读检查服务器上 vLLM 服务（端口 `8000`）和 `run_stage4_real.sh` 的运行状态、`stage4.log`、`trajectories.jsonl` / `fork_points.jsonl` / `sanity_checks.jsonl` / `results.jsonl` / `errors.jsonl` 行数以及 `analysis/` 目录。
2. 根据检查结果分情况处理：
   - **若仍在正常运行**：向我汇报当前所处阶段、已完成条目数与剩余耗时预估，不要中断进程。
   - **若中途意外中断**：先读取完整真实 traceback 定位根因（严禁伪造数据或绕过确定性校验）；确认 vLLM 在线后，向我汇报根因并利用内置断点续跑机制恢复运行（切勿删除已有 `outputs/real/` 中的已完成记录）。
   - **若已出现 `STAGE4_ALL_DONE` 并产出 `analysis/go_no_go_report.md`**：
     1. 检查质量门控（`sanity_checks.jsonl` 是否 100% 通过、有效 Fork 对数量、解析率、Fallback 触发率等）；
     2. 将服务器 `outputs/real/analysis/` 全部报告、CSV 与高清图表拉回本地 `c3_phase0_real_analysis/` 备份；
     3. 结合 `go_no_go_report.md` 与 `summary_statistics.csv`，向我系统总结全部核心定量指标、统计显著性、预测 AUROC 以及最终的 **Go / No-Go** 结论和下一步研究建议。

请先执行第 1 步状态巡检并向我汇报。
```

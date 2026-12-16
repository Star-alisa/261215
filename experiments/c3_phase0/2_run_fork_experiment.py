#!/usr/bin/env python3
"""Stage 2: strict replay, fixed-budget interventions, durable paired results.
Initial thought is cached before either branch and shared across all speeds.
No PARTNR/Habitat internals are accessed outside the adapter.
"""
from __future__ import annotations
import argparse
import importlib
import time
import traceback
from pathlib import Path

from partnr_adapter import make_adapter
from vllm_client import make_llm_client, build_prompt
from schemas import (BranchResult, ErrorRecord, LLMDecision, LLMResponseError,
    ReplayMismatchError, append_jsonl, build_result, canonical_json, compute_score,
    config_fingerprint, get_wait_steps, iter_jsonl, load_config, load_manifest,
    load_result_index, repair_truncated_jsonl, sha256_digest, stable_seed, storage_path)

# Share orchestration helpers without adding another required source file.
collect = importlib.import_module('1_collect_trajectories')
HERE = Path(__file__).resolve().parent
require = collect.require


def log(message):
    print('[fork] ' + message, flush=True)


def repair_if_enabled(cfg, path):
    if not path.exists():
        return
    if cfg['storage']['repair_truncated_final_line']:
        removed = repair_truncated_jsonl(path)
        if removed:
            log(f'Repaired {removed} interrupted bytes in {path.name}')
    else:
        with path.open('rb') as handle:
            handle.seek(0, 2)
            if handle.tell():
                handle.seek(-1, 2)
                require(handle.read(1) == b'\n', f'Unterminated final record: {path}')


def thought_seed(fork):
    return stable_seed(fork.episode_seed, fork.fork_id, 'think')


def validate_thought(cfg, fork, decision):
    require(decision.policy == 'think' and decision.seed == thought_seed(fork),
            f'Wrong thought policy/seed: {fork.fork_id}')
    require(decision.reasoning_budget_tokens == cfg['experiment']['reasoning_budget_tokens'] and
            decision.completion_tokens <= decision.reasoning_budget_tokens and
            decision.fallback_tokens <= cfg['llm']['fallback_max_tokens'], 'Thought budget mismatch')
    require(decision.prompt_hash == sha256_digest(build_prompt(fork.observation, cfg, 'think')),
            'Thought prompt mismatch')
    require(decision.action.argument in fork.observation.available_actions.get(decision.action.name, []),
            'Thought action not in original inventory')


def read_thought_cache(cfg, path, forks, manifest):
    decisions = {}
    for row in iter_jsonl(path):
        fid = row['fork_id']
        require(fid in forks and row['state_hash'] == forks[fid].state_hash and
                row['config_hash'] == manifest.config_hash and row['source'] == manifest.source and
                row['model_identity'] == manifest.model_identity, f'Thought cache mismatch: {fid}')
        decision = LLMDecision.from_dict(row['decision'])
        validate_thought(cfg, forks[fid], decision)
        require(fid not in decisions or canonical_json(decisions[fid].to_dict()) == canonical_json(decision.to_dict()),
                f'Conflicting cached thought: {fid}')
        decisions[fid] = decision
    return decisions


def get_thought(cfg, llm, fork, decisions, cache_path, manifest):
    if fork.fork_id not in decisions:
        # No new observation after waiting. The budget models elapsed ticks.
        decision = llm.think(fork.observation, seed=thought_seed(fork))
        validate_thought(cfg, fork, decision)
        append_jsonl(cache_path, dict(fork_id=fork.fork_id, state_hash=fork.state_hash,
                    config_hash=manifest.config_hash, source=manifest.source,
                    model_identity=manifest.model_identity, decision=decision.to_dict()), fsync=True)
        decisions[fork.fork_id] = decision
    return decisions[fork.fork_id]


def rollout_seed(fork, decision_index):
    # Common random numbers by continuation decision index; no branch/speed salt.
    return stable_seed(fork.episode_seed, fork.fork_id, 'continuation', decision_index)


def execute_branch(cfg, adapter, llm, fork, decision, branch, planned_wait):
    start = time.monotonic()
    restored_hash = collect.restore_fork(adapter, fork)
    initial_t, initial_collisions = adapter.t, adapter.collisions
    exp = cfg['experiment']
    horizon = exp['horizon_steps']
    actual_wait = initial_steps = rollout_steps = 0
    path = human_displacement = robot_displacement = max_drift = 0.0
    initial_executed = False
    failures = rollout_decisions = rollout_parse_failures = parse_streak = 0
    reason = 'horizon_reached'
    decision_log = []
    if planned_wait:
        wait = adapter.wait(planned_wait)
        actual_wait = wait.steps
        failures += wait.failures
        path, human_displacement = wait.humanoid_path_m, wait.humanoid_displacement_m
        robot_displacement, max_drift = wait.robot_displacement_m, wait.robot_max_drift_m
        require(adapter.done or actual_wait == planned_wait, 'Nonterminal wait ended early')
        if adapter.done:
            reason = 'episode_terminal_during_wait'
    if not adapter.done:
        # Execute the stale action from s_t, even if now infeasible.
        execution = adapter.execute_action(decision.action)
        initial_executed = True
        initial_steps = execution.steps
        failures += execution.failures
        require(initial_steps > 0 and (execution.completed or adapter.done), 'Initial skill incomplete')
        if adapter.done:
            reason = 'episode_terminal_during_initial_action'
    # H is an exact tick budget, not a count of high-level actions.
    while not adapter.done and rollout_steps < horizon:
        remaining = horizon - rollout_steps
        if adapter.decision_ready:
            obs = adapter.observation()
            before_hash = adapter.state_hash()
            seed = rollout_seed(fork, rollout_decisions)
            fast = llm.fast(obs, seed=seed, compute_entropy=False)
            require(adapter.state_hash() == before_hash, 'Continuation inference mutated state', ReplayMismatchError)
            rollout_decisions += 1
            rollout_parse_failures += int(not fast.parse_ok)
            parse_streak = 0 if fast.parse_ok else parse_streak + 1
            require(parse_streak < exp['max_consecutive_parse_failures'],
                    'Continuation exceeded parse-failure limit', LLMResponseError)
            decision_log.append(dict(t=adapter.t, seed=seed, action=fast.action.to_dict(),
                                     parse_ok=fast.parse_ok, prompt_hash=fast.prompt_hash,
                                     completion_tokens=fast.completion_tokens))
            execution = adapter.execute_action(fast.action, max_steps=remaining)
        else:
            execution = adapter.continue_action(max_steps=remaining)
        require(0 < execution.steps <= remaining, 'Continuation violated tick budget')
        rollout_steps += execution.steps
        failures += execution.failures
        if adapter.done:
            reason = 'episode_terminal_during_rollout'
    steps = adapter.t - initial_t
    collisions = adapter.collisions - initial_collisions
    records = adapter.history[initial_t:]
    require(len(records) == steps and collisions == sum(r.collision_event for r in records) and
            failures == sum(r.robot_action_failed for r in records), 'Branch-relative counters inconsistent')
    require(steps == actual_wait + initial_steps + rollout_steps, 'Unexpected environment advancement')
    final_hash = adapter.state_hash()
    if records:
        require(final_hash == records[-1].state_hash_after, 'Final state changed without a tick', ReplayMismatchError)
    alpha, beta = float(cfg['reward']['alpha']), float(cfg['reward']['beta'])
    result = BranchResult(branch=branch, initial_decision=decision, initial_action_executed=initial_executed,
        planned_wait_steps=planned_wait, wait_steps=actual_wait, initial_action_steps=initial_steps,
        rollout_steps=rollout_steps, partial_success=adapter.partial_success, steps=steps, collisions=collisions,
        J=compute_score(adapter.partial_success, steps, collisions, alpha, beta), terminal=adapter.done,
        termination_reason=reason, restored_state_hash=restored_hash, final_state_hash=final_hash,
        humanoid_wait_path_m=path, humanoid_wait_displacement_m=human_displacement,
        robot_wait_displacement_m=robot_displacement, action_failures=failures, rollout_decisions=rollout_decisions,
        rollout_parse_failures=rollout_parse_failures, wall_time_seconds=time.monotonic()-start,
        metadata=dict(robot_wait_max_drift_m=max_drift,
            rollout_truncated_active_skill=bool(not adapter.done and not adapter.decision_ready),
            continuation_decisions=decision_log, step_records_sha256=sha256_digest([r.to_dict() for r in records]),
            replay_scope='exported_state_and_joint_action_replay'))
    result.validate(alpha, beta)
    return result


def comparable_branch(branch):
    data = branch.to_dict()
    data.pop('wall_time_seconds', None)
    return canonical_json(data)


def validate_existing(cfg, index, forks, decisions):
    reference_a = {}
    for (fid, speed), result in index.items():
        require(fid in forks and speed in cfg['speed_order'], f'Unexpected resume key: {fid}, {speed}')
        fork = forks[fid]
        require(result.state_hash == fork.state_hash and result.episode_id == fork.episode_id and
                result.scene_id == fork.scene_id and result.episode_key == fork.episode_key and
                result.episode_seed == fork.episode_seed and result.t == fork.t and
                canonical_json(result.features.to_dict()) == canonical_json(fork.features.to_dict()) and
                result.initial_partial_success == fork.initial_partial_success, f'Result fork mismatch: {fid}')
        require(result.k == cfg['world_speeds'][speed]['k'] and result.planned_wait_steps == get_wait_steps(cfg, speed) and
                result.horizon_steps == cfg['experiment']['horizon_steps'] and
                result.reasoning_budget_tokens == cfg['experiment']['reasoning_budget_tokens'] and
                result.alpha == cfg['reward']['alpha'] and result.beta == cfg['reward']['beta'], 'Result design mismatch')
        require(canonical_json(result.branch_a.initial_decision.to_dict()) == canonical_json(fork.fast_decision.to_dict()),
                'Result fast action differs from original')
        require(fid in decisions and canonical_json(result.branch_b.initial_decision.to_dict()) ==
                canonical_json(decisions[fid].to_dict()), f'Missing or inconsistent thought cache: {fid}')
        a = comparable_branch(result.branch_a)
        require(fid not in reference_a or reference_a[fid] == a, 'Branch A varied across speeds', ReplayMismatchError)
        reference_a[fid] = a
    return reference_a


def run(cfg, args, directory):
    source = collect.source_for(args)
    manifest_path = storage_path(cfg, directory, 'manifest_file')
    require(manifest_path.is_file(), 'Run Stage 1 before Stage 2')
    manifest = load_manifest(manifest_path)
    require(manifest.source == source and manifest.config_hash == config_fingerprint(cfg), 'Configuration/source differs')
    adapter = make_adapter(cfg, mock_env=args.mock_env)
    llm = None
    current_fork = current_speed = None
    try:
        llm = make_llm_client(cfg, mock_llm=args.mock_llm)
        manifest.assert_compatible(collect.make_manifest(cfg, adapter, llm, source))
        forks = collect.validate_collection(cfg, directory, manifest)
        lookup = {f.fork_id: f for f in forks}
        results_path = storage_path(cfg, directory, 'results_file')
        cache_path = Path(directory) / 'think_decisions.jsonl'
        repair_if_enabled(cfg, results_path)
        repair_if_enabled(cfg, cache_path)
        index = load_result_index(results_path, manifest.config_hash, source)
        decisions = read_thought_cache(cfg, cache_path, lookup, manifest)
        reference_a = validate_existing(cfg, index, lookup, decisions)
        total = len(forks) * len(cfg['speed_order'])
        completed, added = len(index), 0
        log(f'Resuming with {completed}/{total} completed pairs; {len(decisions)} cached thoughts')
        for fork in forks:
            current_fork = fork
            if all((fork.fork_id, speed) in index for speed in cfg['speed_order']):
                continue
            if args.max_new_pairs is not None and added >= args.max_new_pairs:
                break
            current_speed = None
            thought = get_thought(cfg, llm, fork, decisions, cache_path, manifest)
            for speed in cfg['speed_order']:
                current_speed = speed
                key = (fork.fork_id, speed)
                if key in index:
                    continue
                if args.max_new_pairs is not None and added >= args.max_new_pairs:
                    break
                # Independently restore both branches at every speed.
                a = execute_branch(cfg, adapter, llm, fork, fork.fast_decision, 'A', 0)
                a_cmp = comparable_branch(a)
                require(fork.fork_id not in reference_a or reference_a[fork.fork_id] == a_cmp,
                        'Repeated Branch A differs across speeds', ReplayMismatchError)
                b = execute_branch(cfg, adapter, llm, fork, thought, 'B', get_wait_steps(cfg, speed))
                result = build_result(fork, speed, a, b, cfg)
                append_jsonl(results_path, result, fsync=cfg['storage']['fsync_each_result'])
                index[key] = result
                reference_a[fork.fork_id] = a_cmp
                completed += 1
                added += 1
                if completed % 10 == 0 or completed == total or added == 1:
                    log(f'{completed}/{total} {fork.fork_id} {speed}: J_A={a.J:.4f} J_B={b.J:.4f} delta={result.delta_v:+.4f}')
        log(f'{"Complete" if completed == total else "Checkpoint"}: {completed}/{total}; newly added={added}')
    except Exception as exc:
        append_jsonl(storage_path(cfg, directory, 'errors_file'), ErrorRecord(stage='fork',
            error_type=type(exc).__name__, message=str(exc), fork_id=current_fork.fork_id if current_fork else None,
            episode_key=current_fork.episode_key if current_fork else None, speed=current_speed,
            traceback_text=traceback.format_exc()))
        raise
    finally:
        if llm is not None:
            llm.close()
        adapter.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(HERE / 'config.yaml'))
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--mock_env', action='store_true')
    parser.add_argument('--mock_llm', action='store_true')
    parser.add_argument('--max-new-pairs', type=int, default=None, help='Stop cleanly after this many NEW pairs.')
    args = parser.parse_args()
    if args.max_new_pairs is not None and args.max_new_pairs < 0:
        parser.error('--max-new-pairs must be nonnegative')
    cfg = load_config(args.config)
    source = collect.source_for(args)
    directory = Path(args.output_dir or HERE / 'outputs' / source).resolve()
    with collect.output_lock(directory):
        run(cfg, args, directory)


if __name__ == '__main__':
    main()

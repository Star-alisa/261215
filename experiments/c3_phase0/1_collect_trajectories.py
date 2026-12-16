#!/usr/bin/env python3
"""Stage 1: deterministic fast-policy trajectories and replay-verified forks.

Run from the PARTNR root (real) or any directory (mock). No simulator-specific
imports or state manipulation outside partnr_adapter. Stage 2 imports the
shared run-identity and locking helpers from this module.
"""
from __future__ import annotations

import argparse
import copy
import importlib.metadata as metadata
import os
import platform
import random
import subprocess
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path

from partnr_adapter import make_adapter
from vllm_client import make_llm_client
from schemas import (
    DataIntegrityError, ReplayMismatchError, LLMResponseError, DecisionPoint,
    TrajectoryRecord, ForkPoint, SanityCheckRecord, RunManifest, ErrorRecord,
    append_jsonl, atomic_write_jsonl, assert_same_state, canonical_json,
    config_fingerprint, ensure_dir, file_sha256, iter_jsonl, load_config,
    load_fork_points, load_manifest, make_fork_id, save_manifest,
    selected_model_profile, sha256_digest, stable_seed, state_fingerprint,
    storage_path,
)

HERE = Path(__file__).resolve().parent


def log(message):
    print('[collect] ' + message, flush=True)


def require(condition, message, exc=DataIntegrityError):
    if not condition:
        raise exc(message)


@contextmanager
def output_lock(directory):
    """Exclusive process lock; kernel releases it on crash. Linux/H200 target."""
    import fcntl
    directory = ensure_dir(directory)
    with (directory / '.phase0.lock').open('a+') as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise DataIntegrityError(f'Another writer owns {directory}') from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def source_for(args):
    # Do not label mixed backend experiments as real scientific data.
    require(args.mock_env == args.mock_llm,
            'Use both --mock_env and --mock_llm, or neither.')
    return 'mock' if args.mock_env else 'real'


def _git(root, *args):
    try:
        return subprocess.check_output(['git', '-C', str(root), *args],
                                       stderr=subprocess.PIPE, text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise DataIntegrityError(f'Cannot identify PARTNR checkout at {root}: {exc}') from exc


def make_manifest(cfg, adapter, llm, source):
    """Immutable identity of code, dataset, configuration and inference endpoint.

    Endpoint identity does not authenticate model-weight contents: pin revisions
    or immutable local checkpoints for real runs. No hidden simulator imports.
    """
    versions = {'python': platform.python_version(), 'platform': platform.platform()}
    for package in ('numpy', 'PyYAML', 'requests', 'torch', 'habitat-sim',
                    'habitat-lab', 'habitat-llm', 'transformers', 'omegaconf'):
        if source == 'mock' and package not in ('numpy', 'PyYAML', 'requests'):
            continue
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = 'not-installed-as-distribution'
    for name in ('schemas.py', 'vllm_client.py', 'partnr_adapter.py',
                 '1_collect_trajectories.py', '2_run_fork_experiment.py'):
        versions['sha256:' + name] = file_sha256(HERE / name)
    episodes = sorted(adapter.list_episodes(), key=lambda e: e.episode_key)
    require(len({e.episode_key for e in episodes}) == len(episodes), 'Duplicate episode identity')
    inventory_hash = sha256_digest([[e.episode_key, e.instruction] for e in episodes])
    commit = submodules = dataset_hash = revision = None
    if source == 'real':
        root = Path(cfg['partnr']['repo_root']).resolve()
        dataset = Path(cfg['partnr']['dataset_path']).resolve()
        dataset_hash = file_sha256(dataset)
        commit = _git(root, 'rev-parse', 'HEAD')
        submodules = _git(root, 'submodule', 'status', '--recursive')
        # Capture tracked local modifications without prohibiting lab changes.
        versions['partnr_tracked_diff_sha256'] = sha256_digest(_git(root, 'diff', 'HEAD', '--binary'))
        dataset_identity = canonical_json({'path': str(dataset), 'inventory': inventory_hash})
        revision = selected_model_profile(cfg)['revision']
        versions['configured_vllm_version'] = str(cfg['vllm']['version'])
        versions['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        versions['PYTHONHASHSEED'] = os.environ.get('PYTHONHASHSEED', '')
    else:
        dataset_identity = 'mock:' + inventory_hash
    return RunManifest(experiment_name=cfg['experiment']['name'],
                       config_hash=config_fingerprint(cfg), source=source,
                       environment_mode='mock' if source == 'mock' else 'partnr',
                       llm_mode='mock' if source == 'mock' else 'vllm',
                       experiment_seed=cfg['experiment']['seed'],
                       dataset_identity=dataset_identity, model_identity=llm.model_identity(),
                       software_versions=versions, partnr_commit=commit,
                       submodule_revisions=submodules, dataset_sha256=dataset_hash,
                       model_revision=revision)


def restore_fork(adapter, fork):
    """Reconstruct controllers, joint actions, exported state and policy input."""
    actual = adapter.replay(fork.episode_id, fork.episode_seed, fork.action_history,
                            scene_id=fork.scene_id, expected_hash=fork.state_hash)
    assert_same_state(fork.state_payload, adapter.snapshot(), fork.fork_id)
    require(adapter.decision_ready and adapter.t == fork.t,
            'Replay is not at the original idle, nonterminal decision point', ReplayMismatchError)
    require(adapter.observation().fingerprint() == fork.observation.fingerprint(),
            'Replay observation mismatch', ReplayMismatchError)
    require(canonical_json(adapter.features(fork.features.U_t).to_dict()) ==
            canonical_json(fork.features.to_dict()), 'Replay features mismatch', ReplayMismatchError)
    return actual


def collect_episode(cfg, adapter, llm, episode, source):
    seed = stable_seed(cfg['experiment']['seed'], 'episode', episode.episode_key)
    adapter.reset(episode.episode_id, seed, scene_id=episode.scene_id)
    initial = adapter.state_hash()
    points = []
    parse_streak = 0
    while not adapter.done:
        require(adapter.decision_ready, 'Expected an idle robot during collection')
        t = adapter.t
        snapshot = adapter.snapshot()
        fingerprint = state_fingerprint(snapshot)
        observation = copy.deepcopy(adapter.observation())
        require(fingerprint == (adapter.history[-1].state_hash_after if t else initial),
                'State changed between decision boundaries', ReplayMismatchError)
        decision = llm.fast(observation, seed=stable_seed(seed, 'fast', t))
        require(adapter.state_hash() == fingerprint,
                'Inference changed the environment state or its RNG', ReplayMismatchError)
        points.append(DecisionPoint(t=t, state_hash=fingerprint,
                     partial_success=adapter.partial_success, terminal=False,
                     observation=observation, state_payload=snapshot, fast_decision=decision))
        parse_streak = 0 if decision.parse_ok else parse_streak + 1
        require(parse_streak < cfg['experiment']['max_consecutive_parse_failures'],
                'Consecutive fast-policy parse failure limit reached', LLMResponseError)
        execution = adapter.execute_action(decision.action)
        require(execution.steps > 0 and (execution.completed or adapter.done),
                'Initial action did not complete or terminate')
    record = TrajectoryRecord(episode_id=episode.episode_id, scene_id=episode.scene_id,
                              episode_key=episode.episode_key, episode_seed=seed,
                              instruction=episode.instruction, action_history=list(adapter.history),
                              decision_points=points, initial_state_hash=initial,
                              final_state_hash=adapter.state_hash(),
                              final_partial_success=adapter.partial_success,
                              terminal=adapter.done, source=source)
    record.validate()
    return record


def separated_candidates(points, gap):
    """Earliest-finish greedy gives maximum cardinality on a time line.

    This is a feasibility-first candidate filter; random selection happens
    afterward. It is not uniform sampling over all possible spaced subsets.
    """
    chosen = []
    for p in sorted(points, key=lambda x: x.t):
        if not p.terminal and (not chosen or p.t - chosen[-1] >= gap):
            chosen.append(p.t)
    return chosen


def sample_fork_times(cfg, candidates):
    """Randomized round robin across distinct episodes, then random within episode."""
    exp = cfg['experiment']
    rng = random.Random(stable_seed(exp['seed'], 'fork_sampling'))
    pools = {key: sorted(times) for key, times in sorted(candidates.items())}
    for times in pools.values():
        rng.shuffle(times)
        del times[exp['max_forks_per_episode']:]
    target = exp['num_fork_points']
    capacity = sum(map(len, pools.values()))
    require(capacity >= target, f'Only {capacity} eligible separated points for {target}; change sampling configuration in a NEW run.')
    selected = {key: set() for key in pools}
    count = 0
    while count < target:
        keys = sorted(key for key, times in pools.items() if times)
        rng.shuffle(keys)
        for key in keys:
            selected[key].add(pools[key].pop())
            count += 1
            if count == target:
                break
    return selected, capacity


def verify_point(cfg, adapter, llm, trajectory, point, sanity_path):
    fork_id = make_fork_id(trajectory.episode_key, trajectory.episode_seed, point.t)
    prefix = trajectory.action_history[:point.t]
    actual_hash = ''
    checks = {'replay': False, 'snapshot': False, 'decision_boundary': False,
              'observation': False, 'fast_action_consistency': False, 'inference_no_step': False}
    try:
        actual_hash = adapter.replay(trajectory.episode_id, trajectory.episode_seed, prefix,
                                     scene_id=trajectory.scene_id, expected_hash=point.state_hash)
        checks['replay'] = True
        assert_same_state(point.state_payload, adapter.snapshot(), fork_id)
        checks['snapshot'] = True
        require(adapter.decision_ready and adapter.t == point.t,
                'Replay did not reach a decision boundary', ReplayMismatchError)
        checks['decision_boundary'] = True
        require(adapter.observation().fingerprint() == point.observation.fingerprint(),
                'Policy observation changed on replay', ReplayMismatchError)
        checks['observation'] = True
        original = point.fast_decision
        decision = llm.fast(point.observation, seed=original.seed, compute_entropy=True)
        require(decision.U_t is not None and decision.action == original.action and
                decision.parse_ok == original.parse_ok and decision.prompt_hash == original.prompt_hash and
                decision.raw_response == original.raw_response and decision.completion_tokens == original.completion_tokens,
                'Entropy-annotated fast decision differs from collected decision', ReplayMismatchError)
        checks['fast_action_consistency'] = True
        require(adapter.state_hash() == point.state_hash, 'Entropy probe changed environment', ReplayMismatchError)
        checks['inference_no_step'] = True
        features = adapter.features(decision.U_t)
        fork = ForkPoint(fork_id=fork_id, episode_id=trajectory.episode_id, scene_id=trajectory.scene_id,
                         episode_key=trajectory.episode_key, episode_seed=trajectory.episode_seed,
                         t=point.t, instruction=trajectory.instruction, action_history=prefix,
                         state_payload=point.state_payload, state_hash=point.state_hash,
                         observation=point.observation, initial_partial_success=point.partial_success,
                         features=features, fast_decision=decision, source=trajectory.source,
                         replay_verified=True, config_hash=config_fingerprint(cfg))
        fork.validate()
    except Exception as exc:
        # Preserve the failure even if replay stopped before obtaining a final hash.
        if not actual_hash:
            try:
                actual_hash = adapter.state_hash()
            except Exception:
                actual_hash = ''
        if all(checks.values()):
            checks['fork_validation'] = False
        append_jsonl(sanity_path, SanityCheckRecord(fork_id, trajectory.episode_key, point.t,
                     point.state_hash, actual_hash, False, checks, {'error': str(exc)}))
        raise
    append_jsonl(sanity_path, SanityCheckRecord(fork_id, trajectory.episode_key, point.t,
                 point.state_hash, actual_hash, True, checks,
                 {'scope': 'exported_state_and_joint_action_replay'}))
    return fork


def validate_collection(cfg, directory, manifest):
    """Check complete and immutable collection before a run or resume."""
    path = storage_path(cfg, directory, 'fork_points_file')
    require(manifest.active_humanoid_preflight_passed is True and manifest.replay_sanity_passed is True,
            'Collection/preflight not complete; use a new output directory')
    require(path.is_file() and file_sha256(path) == manifest.fork_points_sha256,
            'Fork file missing or changed since collection')
    forks = load_fork_points(path, manifest.config_hash)
    require(len(forks) == manifest.num_collected_forks == cfg['experiment']['num_fork_points'],
            'Incorrect number of collected forks')
    require(manifest.num_collected_episodes == cfg['experiment']['num_episodes'], 'Episode count mismatch')
    require(all(f.source == manifest.source for f in forks), 'Fork source mismatch')
    sanity_path = storage_path(cfg, directory, 'sanity_checks_file')
    require(sanity_path.is_file() and file_sha256(sanity_path) == manifest.metadata.get('sanity_checks_sha256'),
            'Sanity-check file missing or changed')
    checks = [SanityCheckRecord.from_dict(row) for row in iter_jsonl(sanity_path)]
    require(len(checks) == len(forks) and all(r.passed for r in checks), 'Sanity checks incomplete or failed')
    lookup = {r.fork_id: r for r in checks}
    require(len(lookup) == len(forks) and all(f.fork_id in lookup and
            lookup[f.fork_id].expected_state_hash == f.state_hash and
            lookup[f.fork_id].episode_key == f.episode_key and lookup[f.fork_id].t == f.t for f in forks),
            'Sanity records do not match forks')
    return forks


def run(cfg, args, directory):
    source = source_for(args)
    adapter = make_adapter(cfg, mock_env=args.mock_env)
    llm = None
    try:
        llm = make_llm_client(cfg, mock_llm=args.mock_llm)
        manifest = make_manifest(cfg, adapter, llm, source)
        exp = cfg['experiment']
        episodes = sorted(adapter.list_episodes(), key=lambda e: e.episode_key)
        rng = random.Random(stable_seed(exp['seed'], 'episode_selection'))
        rng.shuffle(episodes)
        require(len(episodes) >= exp['num_episodes'], 'Dataset has too few distinct episodes')
        episodes = episodes[:exp['num_episodes']]
        manifest_path = storage_path(cfg, directory, 'manifest_file')
        paths = {key: storage_path(cfg, directory, key) for key in
                 ('trajectory_file', 'fork_points_file', 'sanity_checks_file', 'results_file')}
        if not args.preflight_only and manifest_path.exists():
            previous = load_manifest(manifest_path)
            previous.assert_compatible(manifest)
            validate_collection(cfg, directory, previous)
            log('Existing verified collection retained; no trajectories overwritten.')
            return
        if not args.preflight_only:
            require(not any(path.exists() for path in paths.values()),
                    'Existing experiment files without a complete manifest; use a new output directory')
        first = episodes[0]
        report = adapter.preflight(first.episode_id,
                     stable_seed(exp['seed'], 'episode', first.episode_key), scene_id=first.scene_id)
        require(report.get('passed') is True and report.get('replay_passed') is True,
                'Required environment preflight failed')
        log('Preflight: ' + canonical_json(report))
        if args.preflight_only:
            return
        manifest.active_humanoid_preflight_passed = True
        manifest.replay_sanity_passed = False
        manifest.metadata.update(preflight=report, episode_selection=[e.episode_key for e in episodes],
                                 sampling_method='max_cardinality_earliest_gap_then_random_episode_balanced')
        save_manifest(manifest_path, manifest)
        candidates = {}
        for i, episode in enumerate(episodes, 1):
            trajectory = collect_episode(cfg, adapter, llm, episode, source)
            append_jsonl(paths['trajectory_file'], trajectory)
            candidates[episode.episode_key] = separated_candidates(trajectory.decision_points, exp['min_fork_gap_steps'])
            log(f'Episode {i}/{len(episodes)}: {trajectory.total_steps} ticks; '
                f'{len(trajectory.decision_points)} decisions; {len(candidates[episode.episode_key])} spaced candidates')
            del trajectory
        selected, capacity = sample_fork_times(cfg, candidates)
        log(f'Sampling {exp["num_fork_points"]} of {capacity} capped candidates')
        # Stream one trajectory at a time; commit fork_points atomically only
        # after every selected point has passed its strict replay checks.
        def verified_forks():
            done = 0
            for row in iter_jsonl(paths['trajectory_file']):
                trajectory = TrajectoryRecord.from_dict(row)
                for point in trajectory.decision_points:
                    if point.t not in selected[trajectory.episode_key]:
                        continue
                    fork = verify_point(cfg, adapter, llm, trajectory, point, paths['sanity_checks_file'])
                    done += 1
                    if done % 10 == 0 or done == exp['num_fork_points']:
                        log(f'Verified forks {done}/{exp["num_fork_points"]}')
                    yield fork
            require(done == exp['num_fork_points'], 'Unexpected sampled fork count')
        atomic_write_jsonl(paths['fork_points_file'], verified_forks())
        manifest.num_collected_episodes = len(episodes)
        manifest.num_collected_forks = exp['num_fork_points']
        manifest.fork_points_sha256 = file_sha256(paths['fork_points_file'])
        manifest.replay_sanity_passed = True
        manifest.metadata.update(candidate_capacity=capacity,
            sampled_episodes=sum(bool(x) for x in selected.values()),
            sanity_checks_sha256=file_sha256(paths['sanity_checks_file']),
            trajectory_sha256=file_sha256(paths['trajectory_file']))
        validate_collection(cfg, directory, manifest)
        save_manifest(manifest_path, manifest)
        log(f'Complete: {manifest.num_collected_forks} verified forks in {directory}')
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
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    cfg = load_config(args.config)
    source = source_for(args)
    directory = Path(args.output_dir or HERE / 'outputs' / source).resolve()
    with output_lock(directory):
        try:
            run(cfg, args, directory)
        except Exception as exc:
            append_jsonl(storage_path(cfg, directory, 'errors_file'), ErrorRecord(
                stage='collect', error_type=type(exc).__name__, message=str(exc), traceback_text=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()

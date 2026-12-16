"""Phase 0.5: replay fast actions after exactly the planned B wait, using frozen inputs."""
import argparse
import importlib
import math
import time
from pathlib import Path

from schemas import (BranchResult, LLMDecision, ReplayMismatchError, LLMResponseError,
    append_jsonl, atomic_write_json, compute_score, file_sha256, iter_jsonl,
    load_config, load_manifest, load_result_index, read_json, sha256_digest,
    require_finite, require_nonnegative_int, require_unit_interval, utc_now)
from partnr_adapter import make_adapter
from vllm_client import make_llm_client

stage = importlib.import_module('2_run_fork_experiment')
collect = stage.collect
require = collect.require
rollout_seed = stage.rollout_seed
HERE = Path(__file__).resolve().parent
SOURCE = HERE/'outputs/real/recovery_01'
DEST = HERE/'outputs/phase05/control_v1'
RESULT_SHA = 'eb3531a1d9ffdfd6ee14866de85e33e09b5610c59f4b3a733cf736777af302cf'


class ControlResult(BranchResult):
    """Dedicated C contract. Phase 0 A and B retain their original strict contracts."""
    def validate(self, alpha=None, beta=None):
        require(self.branch == 'C' and self.initial_decision.policy == 'fast', 'Expected delayed fast action')
        for key in ('planned_wait_steps','wait_steps','initial_action_steps','rollout_steps','steps',
                    'collisions','action_failures','rollout_decisions','rollout_parse_failures'):
            require_nonnegative_int(getattr(self,key),key)
        require_unit_interval(self.partial_success,'partial_success')
        require(self.steps == self.wait_steps + self.initial_action_steps + self.rollout_steps,
                'Inconsistent step count')
        require(0 < self.wait_steps <= self.planned_wait_steps and
                (self.terminal or self.wait_steps == self.planned_wait_steps), 'Invalid delay')
        require(self.collisions <= self.steps and self.rollout_parse_failures <= self.rollout_decisions,
                'Invalid counters')
        require(self.initial_action_executed == (self.initial_action_steps > 0) and
                (self.initial_action_executed or (self.terminal and not self.rollout_steps)), 'Invalid execution')
        for k in ('humanoid_wait_path_m','humanoid_wait_displacement_m','robot_wait_displacement_m','wall_time_seconds'):
            require(require_finite(getattr(self,k),k) >= 0, 'Invalid '+k)
        require(self.humanoid_wait_displacement_m <= self.humanoid_wait_path_m + 1e-6, 'Invalid path')
        require_finite(self.J,'J')
        if alpha is not None and beta is not None:
            require(math.isclose(self.J,compute_score(self.partial_success,self.steps,self.collisions,alpha,beta),
                                 abs_tol=1e-9), 'Incorrect score')


# Frozen copy of Phase 0 execute_branch (sha256 887ee3d3...); only the record class differs.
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
    result = ControlResult(branch=branch, initial_decision=decision, initial_action_executed=initial_executed,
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


def compare(result, c):
    a,b = result.branch_a, result.branch_b
    c.validate(result.alpha, result.beta)
    require(c.restored_state_hash == result.state_hash and c.initial_decision == a.initial_decision,
            'Fast action or restore mismatch', ReplayMismatchError)
    for k in ('planned_wait_steps','wait_steps','humanoid_wait_path_m','humanoid_wait_displacement_m',
              'robot_wait_displacement_m','initial_action_executed'):
        require(getattr(c,k)==getattr(b,k), 'Different B/C wait: '+k, ReplayMismatchError)
    require(c.metadata['robot_wait_max_drift_m'] == b.metadata['robot_wait_max_drift_m'],
            'Different waiting drift', ReplayMismatchError)
    identical = a.initial_decision.action == b.initial_decision.action or not c.initial_action_executed
    if identical:
        # All tick records and terminal state must match, not just J.
        x,y = c.to_dict(), b.to_dict()
        for k in ('wall_time_seconds','branch','initial_decision'):
            del x[k],y[k]
        require(x==y, 'Identical intervention produced different trace', ReplayMismatchError)
    gain,delay = b.J-c.J, c.J-a.J
    require(math.isclose(gain+delay,result.delta_v,abs_tol=1e-10), 'Decomposition mismatch')
    return dict(identical_intervention=identical, choice_gain=gain, delay_effect=delay,
                choice_progress=b.partial_success-c.partial_success,
                delay_progress=c.partial_success-a.partial_success)


def run(limit):
    cfg = load_config(HERE/'config.yaml')
    m = load_manifest(SOURCE/'run_manifest.json')
    require(m.source=='real' and file_sha256(SOURCE/'results.jsonl')==RESULT_SHA, 'Wrong A/B input')
    ident = dict(source=RESULT_SHA, manifest=file_sha256(SOURCE/'run_manifest.json'),
                 runner=file_sha256(Path(__file__)), config=m.config_hash,
                 thoughts=file_sha256(SOURCE/'think_decisions.jsonl'))
    mp = DEST/'control_manifest.json'
    out = DEST/'controls.jsonl'
    if mp.exists():
        require(read_json(mp)==ident, 'Control version changed, use a new output')
    else:
        require(not out.exists(), 'Unidentified existing controls')
    adapter = make_adapter(cfg,mock_env=False)
    client = None
    try:
        client = make_llm_client(cfg,mock_llm=False)
        m.assert_compatible(collect.make_manifest(cfg,adapter,client,'real'))
        forks = {f.fork_id:f for f in collect.validate_collection(cfg,SOURCE,m)}
        ab = load_result_index(SOURCE/'results.jsonl',m.config_hash,'real')
        thoughts = stage.read_thought_cache(cfg,SOURCE/'think_decisions.jsonl',forks,m)
        stage.validate_existing(cfg,ab,forks,thoughts)
        require(len(forks)==200 and len(ab)==600, 'Incomplete source')
        if not mp.exists():
            atomic_write_json(mp,ident)
        done=set()
        for row in iter_jsonl(out):
            key=row['fork_id'],row['speed']
            require(key in ab and key not in done and row['identity']==sha256_digest(ident), 'Invalid resume key')
            c=ControlResult.from_dict(row['branch_c'])
            require(compare(ab[key],c)==row['effects'] and row['episode_key']==ab[key].episode_key,
                    'Resume validation failed')
            done.add(key)
        # Start with a positive replay control and a different-action case, without using rewards.
        pilot=[]
        for same in (True,False):
            pilot.append(next(k for k,r in ab.items() if r.speed=='slow' and
                              (r.branch_a.initial_decision.action==r.branch_b.initial_decision.action)==same))
        print(utc_now(), 'Validated inputs and resumed',len(done),'/600')
        added=0
        for key in pilot + [k for k in ab if k not in pilot]:
            if key in done:
                continue
            if limit is not None and added>=limit:
                break
            r=ab[key]
            f=forks[r.fork_id]
            print(utc_now(),'Starting',key)
            c=execute_branch(cfg,adapter,client,f,f.fast_decision,'C',r.planned_wait_steps)
            effects=compare(r,c)
            append_jsonl(out,dict(identity=sha256_digest(ident),created_at=utc_now(),
                                  fork_id=r.fork_id,episode_key=r.episode_key,speed=r.speed,
                                  branch_c=c.to_dict(),effects=effects))
            done.add(key)
            added+=1
            print(utc_now(),len(done),'/600',key,effects)
        print('CONTROL_COMPLETE' if len(done)==600 else 'CONTROL_CHECKPOINT')
    finally:
        if client is not None:
            client.close()
        adapter.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--max-new',type=int)
    args=p.parse_args()
    with collect.output_lock(DEST):
        run(args.max_new)

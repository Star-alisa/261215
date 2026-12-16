"""Shared Phase 0 data contracts (Python >=3.9). No simulator imports."""
from __future__ import annotations
import hashlib
import json
import math
import os
import random
import tempfile
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union
import yaml

SCHEMA_VERSION = '1.0.0'
PathLike = Union[str, Path]
JSONDict = Dict[str, Any]
Config = Dict[str, Any]
VALID_SPEEDS = ('slow', 'medium', 'fast')
VALID_SOURCES = ('real', 'mock', 'synthetic')

class Phase0Error(RuntimeError): pass
class ConfigurationError(Phase0Error): pass
class DataIntegrityError(Phase0Error): pass
class ReplayMismatchError(Phase0Error): pass
class AdapterValidationError(Phase0Error): pass
class LLMResponseError(Phase0Error): pass

def utc_now(): return datetime.now(timezone.utc).isoformat()
def ensure_dir(path):
    path = Path(path); path.mkdir(parents=True, exist_ok=True); return path

def require_finite(value, name):
    value = float(value)
    if not math.isfinite(value): raise DataIntegrityError(f'{name} must be finite')
    return value

def require_nonnegative_int(value, name):
    if type(value) is not int or value < 0: raise DataIntegrityError(f'{name} must be a nonnegative integer')

def require_unit_interval(value, name):
    if not 0 <= require_finite(value, name) <= 1: raise DataIntegrityError(f'{name} must be in [0,1]')

def canonical_json(obj):
    if is_dataclass(obj): obj = asdict(obj)
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)

def sha256_digest(obj): return hashlib.sha256(canonical_json(obj).encode('utf-8')).hexdigest()
def state_fingerprint(state):
    if not isinstance(state, dict): raise DataIntegrityError('State snapshot must be a dictionary')
    return sha256_digest(state)
def config_fingerprint(cfg): return sha256_digest(cfg)
def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()
def stable_seed(base_seed, *parts):
    return int.from_bytes(hashlib.sha256(canonical_json([int(base_seed), *parts]).encode()).digest()[:4], 'big')
def seed_python_numpy(seed):
    random.seed(seed)
    try: import numpy as np
    except ImportError: return
    np.random.seed(seed % 2**32)

def _positive_integer(value, name):
    if type(value) is not int or value <= 0: raise ConfigurationError(f'{name} must be a positive integer')
def _config_nonnegative(value, name):
    if not math.isfinite(float(value)) or float(value) < 0: raise ConfigurationError(f'{name} must be finite and nonnegative')
def get_wait_steps(cfg, speed):
    if speed not in cfg['world_speeds']: raise ConfigurationError(f'Unknown speed {speed}')
    b, unit, k = cfg['experiment']['reasoning_budget_tokens'], cfg['experiment']['tokens_per_time_unit'], cfg['world_speeds'][speed]['k']
    for n,v in [('budget',b),('token unit',unit),('k',k)]: _positive_integer(v,n)
    q,r = divmod(b*k,unit)
    if r: raise ConfigurationError('Fractional wait duration')
    return q

def selected_model_profile(cfg):
    try: return cfg['llm']['profiles'][cfg['llm']['profile']]
    except KeyError as e: raise ConfigurationError('Unknown model profile') from e

def _check(ok, message, exc=DataIntegrityError):
    if not ok: raise exc(message)

def _validate_config(c):
    def check(ok,msg): _check(ok,msg,ConfigurationError)
    for section in ('schema_version','experiment','world_speeds','speed_order','reward','features','llm','vllm','partnr','mock','analysis','go_no_go','storage'): check(section in c,f'Missing {section}')
    check(c['schema_version']==SCHEMA_VERSION,'Unsupported schema version')
    e=c['experiment']
    for key in ('num_episodes','num_fork_points','max_episode_steps','reasoning_budget_tokens','tokens_per_time_unit','horizon_steps','max_skill_steps','min_fork_gap_steps','max_forks_per_episode','max_consecutive_parse_failures'): _positive_integer(e[key],key)
    check(e['num_fork_points']<=e['num_episodes']*e['max_forks_per_episode'],'Fork sampling capacity exceeded')
    for key,value in dict(wait_mode='fixed_budget',continuation_policy='fast',carry_reasoning_into_rollout=False,charge_fallback_wait=False,stop_on_terminal=True,reuse_initial_fast_action=True,reuse_initial_think_action=True).items(): check(e[key]==value,f'Unsupported {key}')
    check(tuple(c['speed_order'])==VALID_SPEEDS,'Incorrect speed order')
    ks=[c['world_speeds'][s]['k'] for s in VALID_SPEEDS]
    check(ks[0]<ks[1]<ks[2],'Speeds must increase')
    for s in VALID_SPEEDS: get_wait_steps(c,s)
    r=c['reward']
    for key in ('alpha','beta','zero_tolerance'): _config_nonnegative(r[key],key)
    check(r['partial_success_min']==0 and r['partial_success_max']==1 and r['relative_cost_counters'],'Invalid reward normalization')
    p=c['features']['progress_error']; _positive_integer(p['failure_window_steps'],'failure window')
    for key in ('progress_epsilon','steps_since_gain_weight','failure_count_weight'): _config_nonnegative(p[key],key)
    u=c['features']['uncertainty']; check(u['entropy_mode']=='full_vocab' and not u['allow_truncated_entropy'] and u['probe_max_tokens']==1,'Exact entropy required')
    l=c['llm']; check(l['entropy_logprobs']==-1 and l['entropy_return_token_ids'],'Full token ID logprobs required')
    for key,value in dict(temperature=0.0,top_p=1.0,top_k=0,min_p=0.0,repetition_penalty=1.0).items(): check(l[key]==value,f'Unsupported decoding {key}')
    for key in ('fast_max_tokens','fallback_max_tokens','max_retries','max_observation_chars'): _positive_integer(l[key],key)
    check(0<l['entropy_mass_tolerance']<.01,'Invalid entropy tolerance')
    profile=selected_model_profile(c); _positive_integer(profile['vocab_size'],'vocab_size'); check(profile['observation_mode']=='text','Text-only protocol')
    v=c['vllm']; check(v['max_logprobs']==-1 and v['logprobs_mode']=='raw_logprobs' and 0<v['gpu_memory_utilization']<1,'Invalid vLLM configuration')
    p=c['partnr']; check(p['robot_agent_uid']!=p['humanoid_agent_uid'] and p['require_active_humanoid'],'Two active agents required')
    for key in ('strict_state_fingerprint','verify_every_fork','fail_on_mismatch'): check(p['deterministic'][key],f'{key} required')
    a=c['analysis']; check(0<a['significance_level']<1 and a['cross_validation']['num_folds']>=2 and a['cross_validation']['group_key']=='episode_key','Invalid analysis configuration')
    check(all(0<=float(q)<=1 for q in a['quantiles']),'Invalid quantiles')

def validate_config(cfg):
    if not isinstance(cfg,dict): raise ConfigurationError('Configuration must be a dictionary')
    try: _validate_config(cfg)
    except (KeyError,TypeError,ValueError,IndexError) as e: raise ConfigurationError(f'Invalid configuration: {e}') from e

def load_config(path):
    with Path(path).open(encoding='utf-8') as f: cfg=yaml.safe_load(f)
    validate_config(cfg); return cfg

def storage_path(cfg, output_dir, key):
    p=Path(cfg['storage'][key]); _check(not p.is_absolute() and '..' not in p.parts,'Unsafe storage path',ConfigurationError)
    return ensure_dir(output_dir)/p

class _Record:
    def to_dict(self):
        if hasattr(self,'validate'): self.validate()
        return asdict(self)
    @classmethod
    def from_dict(cls,data):
        result=cls(**data)
        if hasattr(result,'validate'): result.validate()
        return result

def _nested(data, fields, lists=()):
    values=dict(data)
    for key,cls in fields:
        if values.get(key) is not None: values[key]=cls.from_dict(values[key])
    for key,cls in lists: values[key]=[cls.from_dict(v) for v in values[key]]
    return values

@dataclass
class Action(_Record):
    name: str
    argument: str=''
    def __post_init__(self):
        _check(isinstance(self.name,str) and bool(self.name.strip()) and isinstance(self.argument,str),'Malformed action')
        self.name=self.name.strip(); self.argument=self.argument.strip()
    def canonical(self): return f'{self.name}[{self.argument}]'

@dataclass
class PolicyObservation(_Record):
    instruction: str
    world_description: str
    available_actions: Dict[str,List[str]]
    robot_state_description: str=''
    humanoid_state_description: str=''
    recent_action_feedback: List[str]=field(default_factory=list)
    metadata: JSONDict=field(default_factory=dict)
    def fingerprint(self): return sha256_digest(self.to_dict())

@dataclass
class LLMDecision(_Record):
    action: Action
    policy: str
    seed: int
    reasoning_budget_tokens: int
    completion_tokens: int
    fallback_tokens: int=0
    fallback_used: bool=False
    parse_ok: bool=True
    finish_reason: str=''
    raw_response: str=''
    fallback_response: str=''
    U_t: Optional[float]=None
    entropy_probability_mass: Optional[float]=None
    entropy_vocab_size: Optional[int]=None
    prompt_hash: str=''
    error_message: Optional[str]=None
    latency_seconds: Optional[float]=None
    def __post_init__(self):
        _check(self.policy in ('fast','think'),'Invalid policy')
        for key in ('reasoning_budget_tokens','completion_tokens','fallback_tokens'): require_nonnegative_int(getattr(self,key),key)
        _check(self.policy!='fast' or self.reasoning_budget_tokens==0,'Fast policy cannot reason')
        _check(not self.fallback_tokens or self.fallback_used,'Inconsistent fallback')
        if self.U_t is not None: _check(require_finite(self.U_t,'U_t')>=-1e-8,'Negative entropy')
        if self.entropy_probability_mass is not None: _check(require_finite(self.entropy_probability_mass,'mass')>0,'Invalid mass')
    @property
    def total_completion_tokens(self): return self.completion_tokens+self.fallback_tokens
    @classmethod
    def from_dict(cls,data): return cls(**_nested(data,[('action',Action)]))

@dataclass
class StateFeatures(_Record):
    U_t: float
    E_t: float
    steps_since_progress_gain: int
    failures_in_window: int
    failure_window_steps: int
    distance_m: float
    same_room: Optional[bool]
    robot_room: Optional[str]=None
    humanoid_room: Optional[str]=None
    def __post_init__(self):
        for key in ('steps_since_progress_gain','failures_in_window','failure_window_steps'): require_nonnegative_int(getattr(self,key),key)
        for key in ('U_t','E_t','distance_m'): _check(require_finite(getattr(self,key),key)>=-1e-8,f'Negative {key}')
        _check(self.same_room is None or type(self.same_room) is bool,'Invalid same_room')
        if None not in (self.robot_room,self.humanoid_room,self.same_room): _check(self.same_room==(self.robot_room==self.humanoid_room),'Inconsistent rooms')
    @property
    def D_t(self): return {'distance_m':self.distance_m,'same_room':self.same_room}

def compute_progress_error(steps_since_progress_gain, failures_in_window, cfg):
    require_nonnegative_int(steps_since_progress_gain,'steps_since_progress_gain'); require_nonnegative_int(failures_in_window,'failures_in_window')
    p=cfg['features']['progress_error']; return float(p['steps_since_gain_weight']*steps_since_progress_gain+p['failure_count_weight']*failures_in_window)

@dataclass
class StepRecord(_Record):
    t: int
    joint_action: JSONDict
    partial_success_after: float
    collision_event: int
    robot_action_failed: bool
    done_after: bool
    state_hash_after: str
    robot_action: Optional[Action]=None
    humanoid_action: Optional[Action]=None
    events: List[JSONDict]=field(default_factory=list)
    def __post_init__(self):
        require_nonnegative_int(self.t,'t'); require_unit_interval(self.partial_success_after,'partial_success_after')
        _check(self.collision_event in (0,1) and isinstance(self.joint_action,dict) and bool(self.state_hash_after),'Invalid step')
    @classmethod
    def from_dict(cls,data): return cls(**_nested(data,[('robot_action',Action),('humanoid_action',Action)]))

@dataclass
class DecisionPoint(_Record):
    t: int
    state_hash: str
    partial_success: float
    terminal: bool
    observation: PolicyObservation
    state_payload: JSONDict
    fast_decision: Optional[LLMDecision]=None
    @classmethod
    def from_dict(cls,data): return cls(**_nested(data,[('observation',PolicyObservation),('fast_decision',LLMDecision)]))

@dataclass
class TrajectoryRecord(_Record):
    episode_id: str
    scene_id: str
    episode_key: str
    episode_seed: int
    instruction: str
    action_history: List[StepRecord]
    decision_points: List[DecisionPoint]
    initial_state_hash: str
    final_state_hash: str
    final_partial_success: float
    terminal: bool
    source: str
    schema_version: str=SCHEMA_VERSION
    created_at: str=field(default_factory=utc_now)
    @property
    def total_steps(self): return len(self.action_history)
    def validate(self):
        _check(self.source in VALID_SOURCES and self.schema_version==SCHEMA_VERSION,'Invalid trajectory source/version')
        require_unit_interval(self.final_partial_success,'final_partial_success')
        for i,r in enumerate(self.action_history): _check(i==r.t,'Noncontiguous trajectory')
        for p in self.decision_points: _check(0<=p.t<=self.total_steps and not p.terminal,'Invalid decision point')
    @classmethod
    def from_dict(cls,data):
        r=cls(**_nested(data,[],[('action_history',StepRecord),('decision_points',DecisionPoint)])); r.validate(); return r

@dataclass
class ForkPoint(_Record):
    fork_id: str
    episode_id: str
    scene_id: str
    episode_key: str
    episode_seed: int
    t: int
    instruction: str
    action_history: List[StepRecord]
    state_payload: JSONDict
    state_hash: str
    observation: PolicyObservation
    initial_partial_success: float
    features: StateFeatures
    fast_decision: LLMDecision
    source: str
    replay_verified: bool
    config_hash: str
    schema_version: str=SCHEMA_VERSION
    created_at: str=field(default_factory=utc_now)
    def validate(self):
        _check(self.schema_version==SCHEMA_VERSION and self.source in VALID_SOURCES,'Invalid fork source/version')
        require_nonnegative_int(self.t,'fork.t'); require_unit_interval(self.initial_partial_success,'initial_partial_success')
        _check(len(self.action_history)==self.t,'Replay length differs from t')
        for i,r in enumerate(self.action_history): _check(i==r.t and not r.done_after,'Invalid replay history')
        _check(state_fingerprint(self.state_payload)==self.state_hash,'Snapshot hash mismatch')
        if self.t: _check(self.action_history[-1].state_hash_after==self.state_hash,'Replay ends at different state')
        _check(self.fast_decision.policy=='fast' and self.fast_decision.U_t is not None,'Missing fast entropy')
        _check(math.isclose(self.features.U_t,self.fast_decision.U_t,rel_tol=1e-9,abs_tol=1e-9),'Inconsistent U_t')
        _check(self.replay_verified,'Fork replay not verified',ReplayMismatchError)
    @classmethod
    def from_dict(cls,data):
        r=cls(**_nested(data,[('observation',PolicyObservation),('features',StateFeatures),('fast_decision',LLMDecision)],[('action_history',StepRecord)])); r.validate(); return r

def make_episode_key(episode_id,scene_id): return 'episode_'+sha256_digest({'episode_id':str(episode_id),'scene_id':str(scene_id)})[:24]
def make_fork_id(episode_key,episode_seed,t): return 'fork_'+sha256_digest({'episode_key':episode_key,'episode_seed':episode_seed,'t':t})[:24]

@dataclass
class SanityCheckRecord(_Record):
    fork_id: str
    episode_key: str
    t: int
    expected_state_hash: str
    actual_state_hash: str
    passed: bool
    checks: Dict[str,bool]=field(default_factory=dict)
    details: JSONDict=field(default_factory=dict)
    created_at: str=field(default_factory=utc_now)
    def validate(self): _check(self.passed==(self.expected_state_hash==self.actual_state_hash and all(self.checks.values())),'Inconsistent replay check')

def assert_same_state(expected_state,actual_state,context=''):
    a,b=state_fingerprint(expected_state),state_fingerprint(actual_state)
    if a!=b:
        keys=[k for k in sorted(set(expected_state)|set(actual_state)) if k not in expected_state or k not in actual_state or canonical_json(expected_state[k])!=canonical_json(actual_state[k])]
        raise ReplayMismatchError(f'{context}: {a} != {b}; different fields={keys}')

def compute_score(partial_success,steps,collisions,alpha,beta):
    require_unit_interval(partial_success,'partial_success'); require_nonnegative_int(steps,'steps'); require_nonnegative_int(collisions,'collisions')
    _check(require_finite(alpha,'alpha')>=0 and require_finite(beta,'beta')>=0,'Negative cost')
    return float(partial_success-alpha*steps-beta*collisions)

@dataclass
class BranchResult(_Record):
    branch: str
    initial_decision: LLMDecision
    initial_action_executed: bool
    planned_wait_steps: int
    wait_steps: int
    initial_action_steps: int
    rollout_steps: int
    partial_success: float
    steps: int
    collisions: int
    J: float
    terminal: bool
    termination_reason: str
    restored_state_hash: str
    final_state_hash: str
    humanoid_wait_path_m: float=0.0
    humanoid_wait_displacement_m: float=0.0
    robot_wait_displacement_m: float=0.0
    action_failures: int=0
    rollout_decisions: int=0
    rollout_parse_failures: int=0
    wall_time_seconds: float=0.0
    metadata: JSONDict=field(default_factory=dict)
    def validate(self,alpha=None,beta=None):
        _check(self.branch in ('A','B'),'Invalid branch')
        for key in ('planned_wait_steps','wait_steps','initial_action_steps','rollout_steps','steps','collisions','action_failures','rollout_decisions','rollout_parse_failures'): require_nonnegative_int(getattr(self,key),key)
        require_unit_interval(self.partial_success,'partial_success'); require_finite(self.J,'J')
        _check(self.steps==self.wait_steps+self.initial_action_steps+self.rollout_steps,'Inconsistent step count')
        _check(self.wait_steps<=self.planned_wait_steps and (self.terminal or self.wait_steps==self.planned_wait_steps),'Invalid waiting')
        _check(self.collisions<=self.steps and self.rollout_parse_failures<=self.rollout_decisions,'Invalid counters')
        _check(self.initial_action_executed or not(self.initial_action_steps or self.rollout_steps),'Unexpected execution')
        if self.branch=='A': _check(self.planned_wait_steps==self.wait_steps==0 and self.initial_decision.policy=='fast','Invalid A')
        else: _check(self.initial_decision.policy=='think','Invalid B')
        for key in ('humanoid_wait_path_m','humanoid_wait_displacement_m','robot_wait_displacement_m','wall_time_seconds'): _check(require_finite(getattr(self,key),key)>=0,f'Invalid {key}')
        _check(self.humanoid_wait_displacement_m<=self.humanoid_wait_path_m+1e-6,'Invalid displacement')
        if alpha is not None and beta is not None: _check(math.isclose(self.J,compute_score(self.partial_success,self.steps,self.collisions,alpha,beta),rel_tol=1e-9,abs_tol=1e-9),'Incorrect score')
    @classmethod
    def from_dict(cls,data):
        r=cls(**_nested(data,[('initial_decision',LLMDecision)])); r.validate(); return r

@dataclass
class ResultRecord(_Record):
    fork_id: str
    episode_id: str
    scene_id: str
    episode_key: str
    episode_seed: int
    t: int
    speed: str
    k: int
    reasoning_budget_tokens: int
    planned_wait_steps: int
    horizon_steps: int
    alpha: float
    beta: float
    features: StateFeatures
    initial_partial_success: float
    state_hash: str
    branch_a: BranchResult
    branch_b: BranchResult
    delta_v: float
    delta_partial_success: float
    delta_steps: int
    delta_collisions: int
    source: str
    config_hash: str
    replay_a_passed: bool
    replay_b_passed: bool
    schema_version: str=SCHEMA_VERSION
    created_at: str=field(default_factory=utc_now)
    @property
    def key(self): return self.fork_id,self.speed
    @property
    def J_A(self): return self.branch_a.J
    @property
    def J_B(self): return self.branch_b.J
    def validate(self):
        _check(self.schema_version==SCHEMA_VERSION and self.speed in VALID_SPEEDS and self.source in VALID_SOURCES,'Invalid result identity')
        require_unit_interval(self.initial_partial_success,'initial_partial_success')
        for key in ('t','k','reasoning_budget_tokens','planned_wait_steps','horizon_steps'): require_nonnegative_int(getattr(self,key),key)
        a,b=self.branch_a,self.branch_b
        a.validate(self.alpha,self.beta); b.validate(self.alpha,self.beta)
        _check(a.branch=='A' and b.branch=='B','Incorrect branch assignment')
        _check(b.planned_wait_steps==self.planned_wait_steps and b.initial_decision.reasoning_budget_tokens==self.reasoning_budget_tokens,'Inconsistent budget')
        for x in (a,b):
            _check(x.restored_state_hash==self.state_hash,'Branch state mismatch',ReplayMismatchError)
            _check(x.rollout_steps<=self.horizon_steps and (x.terminal or x.rollout_steps==self.horizon_steps),'Incorrect horizon')
        _check(self.replay_a_passed and self.replay_b_passed,'Replay failed',ReplayMismatchError)
        for observed,expected in [(self.delta_v,b.J-a.J),(self.delta_partial_success,b.partial_success-a.partial_success),(self.delta_v,self.delta_partial_success-self.alpha*self.delta_steps-self.beta*self.delta_collisions)]: _check(math.isclose(observed,expected,rel_tol=1e-9,abs_tol=1e-9),'Incorrect delta')
        _check(self.delta_steps==b.steps-a.steps and self.delta_collisions==b.collisions-a.collisions,'Incorrect delta counters')
    def flat_dict(self):
        self.validate(); a,b=self.branch_a,self.branch_b
        out={k:getattr(self,k) for k in ('fork_id','episode_id','scene_id','episode_key','episode_seed','t','speed','k','reasoning_budget_tokens','planned_wait_steps','horizon_steps','alpha','beta','initial_partial_success','delta_v','delta_partial_success','delta_steps','delta_collisions','replay_a_passed','replay_b_passed','source','config_hash')}
        out.update(self.features.to_dict())
        for suffix,x in [('A',a),('B',b)]:
            for k in ('J','partial_success','steps','collisions','wait_steps','initial_action_steps','rollout_steps','initial_action_executed','terminal','termination_reason'): out[f'{k}_{suffix}']=getattr(x,k)
            out[f'action_{suffix}']=x.initial_decision.action.canonical()
            for k in ('completion_tokens','parse_ok'): out[f'{k}_{suffix}']=getattr(x.initial_decision,k)
        out.update(fallback_used_B=b.initial_decision.fallback_used,fallback_tokens_B=b.initial_decision.fallback_tokens,humanoid_wait_path_m=b.humanoid_wait_path_m,humanoid_wait_displacement_m=b.humanoid_wait_displacement_m,robot_wait_displacement_m=b.robot_wait_displacement_m,delta_v_positive=int(self.delta_v>0))
        return out
    @classmethod
    def from_dict(cls,data):
        r=cls(**_nested(data,[('features',StateFeatures),('branch_a',BranchResult),('branch_b',BranchResult)])); r.validate(); return r

def build_result(fork,speed,branch_a,branch_b,cfg):
    fork.validate(); _check(fork.config_hash==config_fingerprint(cfg),'Config mismatch')
    a,b=branch_a,branch_b
    r=ResultRecord(fork_id=fork.fork_id,episode_id=fork.episode_id,scene_id=fork.scene_id,episode_key=fork.episode_key,episode_seed=fork.episode_seed,t=fork.t,speed=speed,k=cfg['world_speeds'][speed]['k'],reasoning_budget_tokens=cfg['experiment']['reasoning_budget_tokens'],planned_wait_steps=get_wait_steps(cfg,speed),horizon_steps=cfg['experiment']['horizon_steps'],alpha=float(cfg['reward']['alpha']),beta=float(cfg['reward']['beta']),features=fork.features,initial_partial_success=fork.initial_partial_success,state_hash=fork.state_hash,branch_a=a,branch_b=b,delta_v=b.J-a.J,delta_partial_success=b.partial_success-a.partial_success,delta_steps=b.steps-a.steps,delta_collisions=b.collisions-a.collisions,source=fork.source,config_hash=fork.config_hash,replay_a_passed=a.restored_state_hash==fork.state_hash,replay_b_passed=b.restored_state_hash==fork.state_hash)
    r.validate(); return r

@dataclass
class ErrorRecord(_Record):
    stage: str
    error_type: str
    message: str
    fork_id: Optional[str]=None
    episode_key: Optional[str]=None
    speed: Optional[str]=None
    traceback_text: Optional[str]=None
    created_at: str=field(default_factory=utc_now)

@dataclass
class RunManifest(_Record):
    experiment_name: str
    config_hash: str
    source: str
    environment_mode: str
    llm_mode: str
    experiment_seed: int
    dataset_identity: str
    model_identity: str
    software_versions: Dict[str,str]
    partnr_commit: Optional[str]=None
    submodule_revisions: Optional[str]=None
    dataset_sha256: Optional[str]=None
    fork_points_sha256: Optional[str]=None
    model_revision: Optional[str]=None
    active_humanoid_preflight_passed: Optional[bool]=None
    replay_sanity_passed: Optional[bool]=None
    num_collected_episodes: int=0
    num_collected_forks: int=0
    metadata: JSONDict=field(default_factory=dict)
    schema_version: str=SCHEMA_VERSION
    created_at: str=field(default_factory=utc_now)
    def identity_dict(self): return {k:getattr(self,k) for k in ('schema_version','experiment_name','config_hash','source','environment_mode','llm_mode','experiment_seed','dataset_identity','dataset_sha256','model_identity','model_revision','software_versions','partnr_commit','submodule_revisions')}
    def validate(self):
        _check(self.schema_version==SCHEMA_VERSION and self.source in VALID_SOURCES and bool(self.config_hash),'Invalid manifest')
        if self.source=='real': _check(self.environment_mode=='partnr' and self.llm_mode=='vllm','Invalid real mode')
        for key in ('num_collected_episodes','num_collected_forks'): require_nonnegative_int(getattr(self,key),key)
    def assert_compatible(self,other):
        self.validate(); other.validate(); a,b=self.identity_dict(),other.identity_dict()
        diff=[k for k in sorted(a) if canonical_json(a[k])!=canonical_json(b[k])]; _check(not diff,f'Run manifest mismatch: {diff}; use new output directory')

# Durable single-writer JSON and JSONL persistence.
def _payload(record):
    if hasattr(record,'to_dict'): return record.to_dict()
    return asdict(record) if is_dataclass(record) else record

def _atomic_lines(path,lines):
    path=Path(path); ensure_dir(path.parent); tmp=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=str(path.parent),prefix=f'.{path.name}.',suffix='.tmp',delete=False) as f:
            tmp=Path(f.name)
            for line in lines: f.write(line)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
        if hasattr(os,'O_DIRECTORY'):
            fd=os.open(str(path.parent),os.O_RDONLY|os.O_DIRECTORY)
            try: os.fsync(fd)
            finally: os.close(fd)
    finally:
        if tmp is not None and tmp.exists(): tmp.unlink()

def atomic_write_json(path,data): _atomic_lines(path,[json.dumps(_payload(data),ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n'])
def read_json(path):
    with Path(path).open(encoding='utf-8') as f: data=json.load(f)
    _check(isinstance(data,dict),'Expected JSON object'); return data

def save_manifest(path,manifest): atomic_write_json(path,manifest)
def load_manifest(path): return RunManifest.from_dict(read_json(path))
def _jsonl_line(record):
    data=_payload(record); _check(isinstance(data,dict),'Expected JSON object'); return canonical_json(data)+'\n'
def append_jsonl(path,record,fsync=True):
    path=Path(path); ensure_dir(path.parent); line=_jsonl_line(record).encode()
    with path.open('a+b') as f:
        f.seek(0,os.SEEK_END)
        if f.tell():
            f.seek(-1,os.SEEK_END); _check(f.read(1)==b'\n','Unterminated final line: repair before append')
        f.seek(0,os.SEEK_END); f.write(line); f.flush()
        if fsync: os.fsync(f.fileno())

def iter_jsonl(path):
    path=Path(path)
    if not path.exists(): return
    with path.open(encoding='utf-8') as f:
        for i,line in enumerate(f,1):
            if not line.strip(): continue
            try: data=json.loads(line)
            except (ValueError,UnicodeError) as e: raise DataIntegrityError(f'Malformed JSONL {path}:{i}') from e
            _check(isinstance(data,dict),f'Expected JSON object {path}:{i}'); yield data

def read_jsonl(path): return list(iter_jsonl(path))
def repair_truncated_jsonl(path):
    path=Path(path)
    if not path.exists(): return 0
    removed=0
    with path.open('r+b') as f:
        i=0
        while True:
            offset=f.tell(); raw=f.readline()
            if not raw: break
            i+=1; terminated=raw.endswith(b'\n')
            try:
                text=raw.decode('utf-8')
                if not text.strip():
                    if terminated: continue
                    raise ValueError('Empty trailing data')
                if not isinstance(json.loads(text),dict): raise ValueError('Expected object')
            except (ValueError,UnicodeError) as e:
                if terminated: raise DataIntegrityError(f'Malformed completed row {path}:{i}') from e
                removed=len(raw); f.seek(offset); f.truncate(); break
            if not terminated: f.seek(0,os.SEEK_END); f.write(b'\n'); break
        f.flush(); os.fsync(f.fileno())
    return removed

def atomic_write_jsonl(path,records): _atomic_lines(path,(_jsonl_line(r) for r in records))
def load_fork_points(path,expected_config_hash=None):
    forks=[]; seen=set()
    for row in iter_jsonl(path):
        r=ForkPoint.from_dict(row); _check(r.fork_id not in seen,'Duplicate fork ID'); seen.add(r.fork_id)
        _check(expected_config_hash is None or r.config_hash==expected_config_hash,'Fork configuration mismatch'); forks.append(r)
    return forks

def load_result_index(path,expected_config_hash=None,expected_source=None):
    index={}; raw={}; sources=set()
    for row in iter_jsonl(path):
        r=ResultRecord.from_dict(row); key=r.key; sources.add(r.source)
        _check(expected_config_hash is None or r.config_hash==expected_config_hash,'Result configuration mismatch')
        _check(expected_source is None or r.source==expected_source,'Result source mismatch')
        serial=canonical_json(row)
        if key in raw: _check(raw[key]==serial,f'Conflicting duplicate {key}'); continue
        raw[key]=serial; index[key]=r
    _check(len(sources)<=1,'Mixed result sources'); return index

def completed_result_keys(path,expected_config_hash=None,expected_source=None): return set(load_result_index(path,expected_config_hash,expected_source))
def load_results(path,expected_config_hash=None,expected_source=None): return list(load_result_index(path,expected_config_hash,expected_source).values())
def flatten_results(results): return [r.flat_dict() for r in results]
def classify_delta_v(delta_v,zero_tolerance=1e-8):
    v=require_finite(delta_v,'delta_v')
    if zero_tolerance<0: raise ValueError('Negative tolerance')
    return 'zero' if abs(v)<=zero_tolerance else ('positive' if v>0 else 'negative')

def _self_test():
    cfg=load_config(Path(__file__).with_name('config.yaml'))
    assert stable_seed(42,'episode',1)!=stable_seed(42,'episode',2)
    assert state_fingerprint({'t':10})!=state_fingerprint({'t':11})
    assert math.isclose(compute_score(.7,50,2,.001,.01),.63)
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'test.jsonl'; append_jsonl(p,{'id':1}); append_jsonl(p,{'id':2})
        with p.open('ab') as f: f.write(b'{"id":')
        assert repair_truncated_jsonl(p)>0 and read_jsonl(p)==[{'id':1},{'id':2}]
        append_jsonl(p,{'id':3}); assert len(read_jsonl(p))==3
    print('C3 Phase 0 schema self-test: PASS')
    print('Schema version:',SCHEMA_VERSION,'Config SHA-256:',config_fingerprint(cfg))
    print('Selected model:',selected_model_profile(cfg)['model'])
    for s in cfg['speed_order']: print(s,get_wait_steps(cfg,s))

if __name__=='__main__': _self_test()

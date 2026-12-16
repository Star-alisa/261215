"""C3 Phase 0 inference; uses batch-1 schemas.py, no Habitat imports.

Run `python vllm_client.py --config config.yaml` for a live API probe;
add --mock_llm for a CPU-only probe. Qwen text protocol for all profiles.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
import uuid
from typing import Any, Dict, Optional, Tuple

import requests

from schemas import (Action, Config, LLMDecision, LLMResponseError,
                     PolicyObservation, canonical_json, load_config,
                     selected_model_profile, sha256_digest, stable_seed)


def _unique_json(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise LLMResponseError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def first_token_entropy(response: Dict[str, Any], vocab_size: int,
                        tolerance: float = 1e-3) -> Tuple[float, float, int]:
    """Entropy in nats from raw full-vocab log probabilities, no renormalization."""
    try:
        choices = response['choices']
        if len(choices) != 1:
            raise ValueError('Expected one choice')
        rows = choices[0]['logprobs']['top_logprobs']
        if len(rows) != 1 or not isinstance(rows[0], dict):
            raise ValueError('Expected one logprob row')
        ids, ps, terms = set(), [], []
        for key, value in rows[0].items():
            if not re.fullmatch(r'token_id:[0-9]+', key):
                raise ValueError(f'Not a token ID: {key!r}')
            token_id = int(key.split(':')[1])
            if token_id in ids:
                raise ValueError('Duplicate token ID')
            ids.add(token_id)
            lp = float(value)
            if math.isnan(lp) or lp > 1e-6:
                raise ValueError(f'Invalid log probability {lp}')
            if lp == -math.inf:
                ps.append(0.0)
                terms.append(0.0)
            else:
                p = math.exp(lp)
                ps.append(p)
                terms.append(-p * lp)
        if ids != set(range(vocab_size)):
            raise ValueError(f'Vocabulary mismatch: {len(ids)} vs {vocab_size}')
        mass = math.fsum(ps)
        entropy = math.fsum(terms)
        if abs(mass - 1.0) > tolerance or not math.isfinite(entropy) or entropy < -1e-8:
            raise ValueError(f'Invalid mass/entropy: {mass}, {entropy}')
        return max(0.0, entropy), mass, len(ids)
    except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
        raise LLMResponseError(f'Full vocabulary entropy unavailable: {exc}') from exc


def _normalize_arg(value: str) -> str:
    return ','.join(x.strip() for x in value.strip().split(','))


def parse_action(text: str, observation: PolicyObservation, *,
                 require_marker: bool = False) -> Optional[Action]:
    """Accept exactly one inventory member; never extract an action from CoT.

    Canonical syntax Name[argument]. Also accepts Name(argument), a single
    surrounding Markdown code fence, and case-insensitive action names.
    The argument must be an exact allowed value (modulo comma spacing).
    """
    markers = list(re.finditer(r'(?im)^\s*(?:\*\*)?Final\s+Action\s*:\s*(?:\*\*)?', text))
    if markers:
        if not require_marker and text[:markers[-1].start()].strip():
            return None
        text = text[markers[-1].end():]
    elif require_marker:
        return None
    text = text.strip()
    text = re.sub(r'^```(?:\w+)?\s*|\s*```$', '', text).strip()
    text = text.strip('`').strip()
    # Only the first nonempty line may contain the final answer. Reject other
    # nonempty lines to avoid accepting ambiguous multiple actions.
    match = re.fullmatch(r'([A-Za-z][A-Za-z0-9_ ]*)\s*(?:\[([^\[\]\n]*)\]|\(([^()\n]*)\))\s*\.?', text)
    if not match:
        return None
    name = match.group(1).strip().casefold()
    arg = _normalize_arg(match.group(2) if match.group(2) is not None else match.group(3))
    for allowed_name, allowed_args in observation.available_actions.items():
        if allowed_name.casefold() != name:
            continue
        matches = [a for a in allowed_args if _normalize_arg(a) == arg]
        if len(matches) == 1:
            return Action(allowed_name, matches[0])
    return None


def _safe_wait(obs: PolicyObservation) -> Action:
    if '' not in obs.available_actions.get('Wait', []):
        raise LLMResponseError('No valid Wait[] recovery action in inventory')
    return Action('Wait', '')


def build_prompt(obs: PolicyObservation, cfg: Config, policy: str) -> str:
    """Identical task, observation and inventory; only response protocol differs."""
    if policy not in ('fast', 'think'):
        raise ValueError(policy)
    if not obs.available_actions or any(not isinstance(v, list) for v in obs.available_actions.values()):
        raise LLMResponseError('Invalid action inventory')
    common = (
        'You control only the robot in a collaborative household task. '
        'The humanoid acts autonomously. Select one currently listed robot '
        'action that helps the shared instruction. Do not invent entities. '
        'The required action syntax is Name[argument], including Wait[].'
    )
    data = {
        'instruction': obs.instruction,
        'world': obs.world_description[:int(cfg['llm']['max_observation_chars'])],
        'robot': obs.robot_state_description,
        'humanoid': obs.humanoid_state_description,
        'feedback': obs.recent_action_feedback,
        'allowed_actions': obs.available_actions,
    }
    directive = ('Output exactly one action immediately, without explanation.' if policy == 'fast'
                 else 'Briefly reason about progress, coordination and action feasibility. '
                 'Then finish with exactly one line: Final Action: Name[argument].')
    # Explicit Qwen ChatML format; no dependence on a chat-template endpoint.
    # JSON data is escaped so embedded special tokens cannot end a message.
    body = canonical_json(data).replace('<', '\\u003c').replace('>', '\\u003e')
    prefix = ('<|im_start|>system\n' + common + '<|im_end|>\n'
              '<|im_start|>user\n' + body + '\n' + directive + '<|im_end|>\n'
              '<|im_start|>assistant\n')
    return prefix + (cfg['llm']['fast_action_prefix'] if policy == 'fast' else 'Reasoning:\n')


class VLLMClient:
    def __init__(self, cfg: Config, session=None):
        self.cfg = cfg
        self.params = cfg['llm']
        self.profile = selected_model_profile(cfg)
        self.session = session or requests.Session()
        self.base_url = self.params['base_url'].rstrip('/')
        self.headers = {'Authorization': 'Bearer ' + os.environ.get(self.params['api_key_env'], 'EMPTY')}

    def close(self):
        self.session.close()

    def _request(self, method, path, payload=None):
        last = None
        for attempt in range(int(self.params['max_retries'])):
            try:
                res = self.session.request(method, self.base_url + path,
                                           json=payload, headers=self.headers,
                                           timeout=float(self.params['timeout_seconds']))
                if res.status_code >= 400:
                    message = f'vLLM HTTP {res.status_code}: {res.text[:1500]}'
                    if res.status_code not in (408, 429, 500, 502, 503, 504):
                        raise LLMResponseError(message)
                    last = message
                else:
                    value = json.loads(res.text, object_pairs_hook=_unique_json)
                    if not isinstance(value, dict):
                        raise LLMResponseError('Expected JSON object')
                    return value
            except (requests.Timeout, requests.ConnectionError) as exc:
                last = str(exc)
            except json.JSONDecodeError as exc:
                raise LLMResponseError('Invalid JSON response') from exc
            if attempt + 1 < self.params['max_retries']:
                time.sleep(float(self.params['retry_backoff_seconds']) * 2 ** attempt)
        raise LLMResponseError(f'vLLM retry limit: {last}')

    def model_identity(self) -> str:
        result = self._request('GET', '/models')
        matches = [m for m in result.get('data', []) if m.get('id') == self.params['served_model_name']]
        if len(matches) != 1:
            raise LLMResponseError('Configured served model is unavailable')
        return canonical_json({'served': matches[0]['id'], 'root': matches[0].get('root'),
                               'configured_checkpoint': self.profile['model'],
                               'revision': self.profile['revision']})

    def _complete(self, prompt: str, budget: int, seed: int, entropy=False):
        p = self.params
        # Isolate prefill from earlier requests for both entropy and action decoding.
        payload = dict(model=p['served_model_name'], prompt=prompt, max_tokens=budget,
                       temperature=p['temperature'], top_p=p['top_p'], top_k=p['top_k'],
                       min_p=p['min_p'], repetition_penalty=p['repetition_penalty'],
                       seed=int(seed), stream=False, n=1, return_token_ids=True,
                       add_special_tokens=False, cache_salt=uuid.uuid4().hex)
        if entropy:
            req_logprobs = int(p['entropy_logprobs'])
            if req_logprobs <= 0:
                req_logprobs = int(self.profile['vocab_size'])
            payload.update(logprobs=req_logprobs, return_tokens_as_token_ids=True)
        result = self._request('POST', '/completions', payload)
        try:
            if len(result['choices']) != 1:
                raise ValueError('Expected one choice')
            choice = result['choices'][0]
            text = choice['text']
            count = result['usage']['completion_tokens']
            if not isinstance(text, str) or type(count) is not int or not 0 <= count <= budget:
                raise ValueError('Invalid completion text or token count')
            if entropy and count != 1:
                raise ValueError('Entropy probe did not generate exactly one token')
            return text, count, str(choice.get('finish_reason') or ''), result
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise LLMResponseError(f'Malformed completion: {exc}') from exc

    def decide(self, obs: PolicyObservation, policy: str, seed: int,
               *, compute_entropy: bool = False) -> LLMDecision:
        if compute_entropy and policy != 'fast':
            raise ValueError('U_t must use the fast policy')
        start = time.monotonic()
        prompt = build_prompt(obs, self.cfg, policy)
        budget = (0 if policy == 'fast' else int(self.cfg['experiment']['reasoning_budget_tokens']))
        entropy = mass = vocab = None
        probe_id = None
        if compute_entropy:
            _, _, _, probe = self._complete(prompt, 1, seed, entropy=True)
            entropy, mass, vocab = first_token_entropy(probe, self.profile['vocab_size'],
                                                       self.params['entropy_mass_tolerance'])
            ids = probe['choices'][0].get('token_ids')
            if not isinstance(ids, list) or len(ids) != 1:
                raise LLMResponseError('Missing generated token ID in entropy probe')
            probe_id = ids[0]
        text, count, reason, primary = self._complete(prompt, budget or self.params['fast_max_tokens'], seed)
        if compute_entropy:
            ids = primary['choices'][0].get('token_ids')
            if not ids or ids[0] != probe_id:
                raise LLMResponseError('Probe and fast completion first token differ')
        action = parse_action(text, obs, require_marker=(policy == 'think'))
        fallback_used = False
        fallback = ''
        fallback_count = 0
        if policy == 'think' and action is None:
            fallback_used = True
            # Append to the original prompt and generated continuation. No new observation.
            suffix = self.params['fallback_prefix']
            fallback, fallback_count, _, _ = self._complete(
                prompt + text + suffix, int(self.params['fallback_max_tokens']), seed)
            action = parse_action(fallback, obs)
        ok = action is not None
        return LLMDecision(action=action if ok else _safe_wait(obs), policy=policy,
                           seed=int(seed), reasoning_budget_tokens=budget,
                           completion_tokens=count, fallback_tokens=fallback_count,
                           fallback_used=fallback_used, parse_ok=ok, finish_reason=reason,
                           raw_response=text if self.params['save_raw_responses'] else '',
                           fallback_response=fallback if self.params['save_raw_responses'] else '',
                           U_t=entropy, entropy_probability_mass=mass, entropy_vocab_size=vocab,
                           prompt_hash=sha256_digest(prompt),
                           error_message=None if ok else 'No unique allowed final action; explicit Wait recovery',
                           latency_seconds=time.monotonic()-start)

    def fast(self, obs, seed, compute_entropy=False):
        return self.decide(obs, 'fast', seed, compute_entropy=compute_entropy)

    def think(self, obs, seed):
        return self.decide(obs, 'think', seed)


class MockLLMClient:
    """Deterministic test policy, synthetic entropy; never scientific evidence."""
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def close(self):
        pass

    def model_identity(self):
        return 'mock_llm:c3_phase0_v1'

    def decide(self, obs, policy, seed, *, compute_entropy=False):
        prompt = build_prompt(obs, self.cfg, policy)
        if compute_entropy and policy != 'fast':
            raise ValueError('U_t must use fast policy')
        options = [Action(n, a) for n, args in sorted(obs.available_actions.items()) for a in sorted(args)]
        if not options:
            raise LLMResponseError('Empty mock inventory')
        rng = random.Random(stable_seed(seed, obs.fingerprint(), policy))
        hint = obs.metadata.get('mock_recommended_action')
        best = next((a for a in options if a.canonical() == hint), options[0])
        error = float(self.cfg['mock'][f'{policy}_policy_error_probability'])
        chosen = rng.choice(options) if rng.random() < error else best
        # Entropy of an explicit synthetic categorical distribution.
        # Its variation is deterministic and depends on the current state.
        u = None
        if compute_entropy:
            n = len(options)
            uncertainty = 0.05 + 0.85 * random.Random(stable_seed(seed, obs.fingerprint(), 'entropy')).random()
            probs = [uncertainty/n] * n
            probs[options.index(best)] += 1 - uncertainty
            u = -math.fsum(p * math.log(p) for p in probs if p)
        budget = int(self.cfg['experiment']['reasoning_budget_tokens']) if policy == 'think' else 0
        count = min(budget, 80) if budget else min(8, self.cfg['llm']['fast_max_tokens'])
        return LLMDecision(action=chosen, policy=policy, seed=int(seed),
                           reasoning_budget_tokens=budget, completion_tokens=count,
                           finish_reason='stop', raw_response=chosen.canonical(), U_t=u,
                           entropy_probability_mass=1.0 if compute_entropy else None,
                           entropy_vocab_size=len(options) if compute_entropy else None,
                           prompt_hash=sha256_digest(prompt), latency_seconds=0.0)

    def fast(self, obs, seed, compute_entropy=False):
        return self.decide(obs, 'fast', seed, compute_entropy=compute_entropy)

    def think(self, obs, seed):
        return self.decide(obs, 'think', seed)


def make_llm_client(cfg: Config, mock_llm: bool = False):
    return MockLLMClient(cfg) if mock_llm else VLLMClient(cfg)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--mock_llm', action='store_true')
    args = parser.parse_args()
    cfg = load_config(args.config)
    obs = PolicyObservation('Move cup to table.', 'cup_0 is on counter_0.',
                            {'Navigate': ['cup_0', 'table_0'], 'Pick': ['cup_0'], 'Wait': ['']})
    client = make_llm_client(cfg, args.mock_llm)
    try:
        print(client.model_identity())
        print(canonical_json(client.fast(obs, cfg['experiment']['seed'], True).to_dict()))
        print(canonical_json(client.think(obs, cfg['experiment']['seed']).to_dict()))
    finally:
        client.close()

#!/usr/bin/env python3
"""Stage 3: dependence-aware analysis of paired counterfactual rollouts.

Runs without Habitat, CUDA or a live LLM. All data use the Stage 1/2
schemas. Synthetic generation is a statistical smoke test, not simulation.
"""
from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path
import warnings
from contextlib import contextmanager

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from schemas import (Action, BranchResult, DataIntegrityError, LLMDecision,
                     ResultRecord, SanityCheckRecord, StateFeatures,
                     atomic_write_jsonl, canonical_json, classify_delta_v,
                     compute_progress_error, compute_score, config_fingerprint,
                     file_sha256, flatten_results, get_wait_steps, iter_jsonl,
                     load_config, load_fork_points, load_manifest, load_results,
                     make_episode_key, make_fork_id, sha256_digest, stable_seed,
                     storage_path)

HERE = Path(__file__).resolve().parent
FEATURES = ['U_t', 'E_t', 'distance_m', 'same_room']
OUTCOMES = ['delta_v', 'delta_partial_success', 'step_cost_delta', 'collision_cost_delta']
NA = float('nan')


def require(ok, message):
    if not ok:
        raise DataIntegrityError(message)


@contextmanager
def lock(directory):
    # Same lock as Stage 1/2, prevents analysis of a changing results file.
    import fcntl
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.phase0.lock').open('a+') as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def finite(x):
    return bool(np.isfinite(x))


def holm(values):
    """Holm step-down, retaining undefined comparisons as NaN.

    Undefined comparisons are counted in the planned family size.
    """
    p = np.asarray(values, dtype=float)
    out = np.full(len(p), np.nan)
    running = 0.0
    for rank, i in enumerate(sorted(np.flatnonzero(np.isfinite(p)), key=lambda j: p[j])):
        running = max(running, min(1.0, (len(p)-rank)*p[i]))
        out[i] = running
    return out


def check_records(cfg, directory, records):
    """Check design, across-speed invariants and available provenance.

    A results-only export is analyzable but cannot pass the provenance gate.
    Inconsistent supplied files fail loudly rather than being ignored.
    """
    require(bool(records), 'No valid results; run Stage 2 first.')
    source = records[0].source
    exp = cfg['experiment']
    ref = {}
    for r in records:
        require(r.source == source and r.config_hash == config_fingerprint(cfg), 'Mixed source/config')
        require(r.speed in cfg['speed_order'] and r.k == cfg['world_speeds'][r.speed]['k'] and
                r.planned_wait_steps == get_wait_steps(cfg, r.speed) and
                r.horizon_steps == exp['horizon_steps'] and r.reasoning_budget_tokens == exp['reasoning_budget_tokens'] and
                r.alpha == cfg['reward']['alpha'] and r.beta == cfg['reward']['beta'], 'Result design mismatch')
        require(r.episode_key == make_episode_key(r.episode_id, r.scene_id) and
                r.fork_id == make_fork_id(r.episode_key, r.episode_seed, r.t), 'Invalid fork identity')
        require(r.branch_a.initial_decision.U_t is not None and
                math.isclose(r.features.U_t, r.branch_a.initial_decision.U_t, abs_tol=1e-9), 'Entropy mismatch')
        a = r.branch_a.to_dict(); a.pop('wall_time_seconds', None)
        signature = canonical_json([r.episode_key, r.episode_seed, r.t, r.state_hash,
                                    r.initial_partial_success, r.features.to_dict(), a,
                                    r.branch_b.initial_decision.to_dict()])
        require(r.fork_id not in ref or ref[r.fork_id] == signature, 'Cross-speed fork/A/thought mismatch')
        ref[r.fork_id] = signature
    expected = exp['num_fork_points'] if source != 'synthetic' else cfg['analysis']['synthetic']['num_fork_points']
    require(len(ref) <= expected, 'More unique forks than configured')
    provenance = dict(manifest_available=False, fork_and_sanity_verified=False,
                      active_humanoid_preflight=False, provenance_note='Results-only input; no verified collection manifest.')
    manifest_path = storage_path(cfg, directory, 'manifest_file')
    if source == 'synthetic':
        provenance['provenance_note'] = 'Synthetic statistical fixture, no simulator replay or preflight.'
        return provenance, expected
    if not manifest_path.is_file():
        return provenance, expected
    manifest = load_manifest(manifest_path)
    require(manifest.source == source and manifest.config_hash == config_fingerprint(cfg), 'Manifest does not match results')
    provenance['manifest_available'] = True
    provenance['active_humanoid_preflight'] = manifest.active_humanoid_preflight_passed is True
    fp = storage_path(cfg, directory, 'fork_points_file')
    sp = storage_path(cfg, directory, 'sanity_checks_file')
    if not fp.is_file() or not sp.is_file():
        provenance['provenance_note'] = 'Manifest present but fork/sanity files unavailable.'
        return provenance, expected
    require(file_sha256(fp) == manifest.fork_points_sha256 and
            file_sha256(sp) == manifest.metadata.get('sanity_checks_sha256'), 'Collection checksum mismatch')
    forks = load_fork_points(fp, manifest.config_hash)
    checks = [SanityCheckRecord.from_dict(row) for row in iter_jsonl(sp)]
    lookup = {f.fork_id: f for f in forks}; sanity = {c.fork_id: c for c in checks}
    require(len(forks) == manifest.num_collected_forks == expected and
            len(checks) == len(sanity) == len(forks) and set(sanity) == set(lookup), 'Collection count/identity mismatch')
    for f in forks:
        c = sanity[f.fork_id]
        require(f.source == source and c.passed and c.expected_state_hash == f.state_hash and
                c.episode_key == f.episode_key and c.t == f.t, 'Sanity check does not match fork')
    for r in records:
        require(r.fork_id in lookup, 'Unknown result fork')
        f = lookup[r.fork_id]
        require(r.state_hash == f.state_hash and r.episode_key == f.episode_key and r.t == f.t and
                r.episode_seed == f.episode_seed and r.initial_partial_success == f.initial_partial_success and
                canonical_json(r.features.to_dict()) == canonical_json(f.features.to_dict()) and
                canonical_json(r.branch_a.initial_decision.to_dict()) == canonical_json(f.fast_decision.to_dict()),
                'Result does not match original fork')
    provenance['fork_and_sanity_verified'] = manifest.replay_sanity_passed is True
    provenance['provenance_note'] = 'Manifest, fork checksum, sanity checksum and result/fork identity checked.'
    return provenance, expected


def dataframe(records):
    df = pd.DataFrame(flatten_results(records))
    df['same_room'] = pd.to_numeric(df['same_room'], errors='coerce').astype(float)
    df['step_cost_delta'] = -df['alpha'] * df['delta_steps']
    df['collision_cost_delta'] = -df['beta'] * df['delta_collisions']
    df['delta_v_positive'] = (df.delta_v > 0).astype(int)
    return df


def cluster_ci(frame, value, cfg, seed_key):
    """Percentile CI for the fork-weighted mean; resample entire episodes."""
    clean = frame[['episode_key', value]].dropna()
    ag = clean.groupby('episode_key')[value].agg(['sum', 'count'])
    n = len(ag)
    if n < 2:
        return NA, NA
    params = cfg['analysis']['bootstrap']
    rng = np.random.default_rng(stable_seed(cfg['analysis']['random_seed'], seed_key))
    idx = rng.integers(0, n, size=(int(params['num_resamples']), n))
    sums = ag['sum'].to_numpy()[idx].sum(axis=1)
    counts = ag['count'].to_numpy()[idx].sum(axis=1)
    q = (1-float(params['confidence_level']))/2
    return tuple(float(x) for x in np.quantile(sums/counts, [q, 1-q]))


def summary(df, cfg):
    rows = []
    for speed in cfg['speed_order']:
        sub = df[df.speed == speed]
        x = sub.delta_v
        labels = x.map(lambda v: classify_delta_v(v, cfg['reward']['zero_tolerance']))
        lo, hi = cluster_ci(sub, 'delta_v', cfg, ['summary', speed])
        row = dict(speed=speed, k=cfg['world_speeds'][speed]['k'], n=len(x), n_episodes=sub.episode_key.nunique(),
                   mean=x.mean(), sd=x.std(ddof=1), variance=x.var(ddof=1), median=x.median(),
                   ci_low=lo, ci_high=hi, positive_fraction=(labels=='positive').mean(),
                   zero_fraction=(labels=='zero').mean(), negative_fraction=(labels=='negative').mean(),
                   mean_delta_partial_success=sub.delta_partial_success.mean(),
                   mean_delta_steps=sub.delta_steps.mean(), mean_delta_collisions=sub.delta_collisions.mean(),
                   mean_step_cost_delta=sub.step_cost_delta.mean(), mean_collision_cost_delta=sub.collision_cost_delta.mean(),
                   mean_wait_steps=sub.wait_steps_B.mean(), mean_humanoid_wait_path_m=sub.humanoid_wait_path_m.mean(),
                   fallback_fraction=sub.fallback_used_B.mean(), initial_parse_failure_fraction_A=(~sub.parse_ok_A).mean(),
                   initial_parse_failure_fraction_B=(~sub.parse_ok_B).mean(),
                   terminal_during_wait_fraction=(~sub.initial_action_executed_B).mean())
        row.update({f'q{q:g}': x.quantile(q) for q in cfg['analysis']['quantiles']})
        rows.append(row)
    return pd.DataFrame(rows)


def complete_frame(df, speeds):
    counts = df.groupby('fork_id').speed.nunique()
    return df[df.fork_id.isin(counts[counts == len(speeds)].index)].copy()


def paired_tests(d):
    d = np.asarray(d, dtype=float)
    if len(d) < 2:
        return NA, NA, NA, NA, NA
    # All zero differences are a defined null contrast, but the t statistic
    # and standardized effect size have a zero denominator.
    if np.all(d == 0):
        return 0.0, 1.0, NA, NA, NA
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        w = stats.wilcoxon(d, alternative='two-sided', zero_method='wilcox')
        sd = d.std(ddof=1)
        if sd > 0:
            t = stats.ttest_1samp(d, 0.0)
            return float(w.statistic), float(w.pvalue), float(t.statistic), float(t.pvalue), float(d.mean()/sd)
    return float(w.statistic), float(w.pvalue), NA, NA, NA


def significance(matched, cfg):
    rows = []
    speeds = cfg['speed_order']
    for outcome in OUTCOMES:
        wide = matched.pivot(index=['episode_key','fork_id'], columns='speed', values=outcome).reindex(columns=speeds)
        for low, high in itertools.combinations(speeds, 2):
            differences = (wide[low]-wide[high]).dropna().rename('difference').reset_index()
            lo, hi = cluster_ci(differences, 'difference', cfg, [outcome, low, high])
            for unit in ('fork_exploratory', 'episode_primary'):
                d = (differences.difference if unit == 'fork_exploratory' else
                     differences.groupby('episode_key').difference.mean())
                w, pw, t, pt, dz = paired_tests(d)
                rows.append(dict(outcome=outcome, slower=low, faster=high, unit=unit, n=len(d),
                                 n_forks=len(differences), n_episodes=differences.episode_key.nunique(),
                                 mean_difference=d.mean(), fork_weighted_mean=differences.difference.mean(),
                                 cluster_ci_low=lo, cluster_ci_high=hi, wilcoxon_stat=w,
                                 wilcoxon_p=pw, paired_t_stat=t, paired_t_p=pt, cohen_dz=dz))
    out = pd.DataFrame(rows)
    for _, indices in out.groupby(['outcome','unit']).groups.items():
        for test in ('wilcoxon','paired_t'):
            out.loc[indices, test+'_p_holm'] = holm(out.loc[indices, test+'_p'].to_numpy())
    return out


def scopes(df, cfg):
    for speed in cfg['speed_order']:
        yield speed, df[df.speed == speed].copy()
    yield 'pooled', df.copy()


def correlations(df, cfg):
    rows = []
    for scope, sub in scopes(df, cfg):
        for f in FEATURES:
            pair = sub[[f, 'delta_v']].dropna()
            rho = p = NA
            if len(pair) >= 3 and pair[f].nunique() > 1 and pair.delta_v.nunique() > 1:
                rho, p = stats.spearmanr(pair[f], pair.delta_v)
            rows.append(dict(scope=scope, feature=f, n=len(pair), spearman_rho=rho,
                             p_exploratory=p, note='Unadjusted marginal association; repeated forks/episodes dependent.'))
    out = pd.DataFrame(rows)
    for _, idx in out.groupby('scope').groups.items():
        out.loc[idx, 'p_holm_exploratory'] = holm(out.loc[idx, 'p_exploratory'])
    return out


def grouped_folds(df, cfg):
    """One deterministic episode assignment, shared by all models and speeds.

    Group sizes are balanced greedily; seed breaks ties without outcome use.
    This works on sklearn versions before GroupKFold supported shuffle.
    """
    cv = cfg['analysis']['cross_validation']
    counts = df.groupby('episode_key').size()
    n = min(int(cv['num_folds']), len(counts))
    if n < 2:
        return {}, n
    groups = sorted(counts.index.tolist())
    if cv['shuffle']:
        rng = np.random.default_rng(cv['random_seed']); rng.shuffle(groups)
    groups.sort(key=lambda g: -counts[g])
    loads = [0]*n; assignment = {}
    for group in groups:
        i = min(range(n), key=lambda j: loads[j])
        assignment[group] = i; loads[i] += int(counts[group])
    return assignment, n


def prediction(df, cfg):
    assignment, n_folds = grouped_folds(df, cfg)
    params = cfg['analysis']['prediction']
    rows, oof_rows, audit = [], [], []
    for scope, sub in scopes(df, cfg):
        sub = sub.reset_index(drop=True)
        sub['cv_fold'] = sub.episode_key.map(assignment)
        for name, features in params['predictor_sets'].items():
            cols = list(features) + (['k'] if scope == 'pooled' else [])
            X = sub[cols].astype(float); y = sub.delta_v_positive.to_numpy()
            pred = np.full(len(sub), np.nan); fold_scores = []
            for fold in range(n_folds if n_folds >= 2 else 0):
                train = sub.cv_fold.to_numpy() != fold; test = ~train
                trgroups = set(sub.loc[train, 'episode_key']); tegroups = set(sub.loc[test, 'episode_key'])
                require(not trgroups.intersection(tegroups), 'CV episode leakage')
                reason = 'ok'; auc = NA
                if not train.any() or not test.any(): reason = 'empty_partition'
                elif len(np.unique(y[train])) < 2: reason = 'single_class_train'
                else:
                    # Train-only imputation and scaling; all-missing columns
                    # retained as zero with missingness indicators.
                    model = make_pipeline(SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True),
                                          StandardScaler(), LogisticRegression(max_iter=int(params['max_iter']),
                                          C=float(params['regularization_c']), class_weight=params['class_weight'],
                                          random_state=cfg['analysis']['cross_validation']['random_seed']))
                    model.fit(X.loc[train], y[train]); pred[test] = model.predict_proba(X.loc[test])[:,1]
                    if len(np.unique(y[test])) > 1:
                        auc = roc_auc_score(y[test], pred[test]); fold_scores.append(auc)
                    else: reason = 'single_class_test'
                audit.append(dict(scope=scope, predictor=name, fold=fold, train_n=int(train.sum()), test_n=int(test.sum()),
                                  train_episodes=len(trgroups), test_episodes=len(tegroups), overlap=0,
                                  train_episode_keys=';'.join(sorted(trgroups)), test_episode_keys=';'.join(sorted(tegroups)),
                                  fold_auroc=auc, status=reason))
            coverage = np.isfinite(pred).mean() if len(pred) else 0.0
            auc = roc_auc_score(y, pred) if len(y) and coverage == 1 and len(np.unique(y)) > 1 else NA
            rows.append(dict(scope=scope, predictor=name, features='+'.join(cols), n=len(y),
                             positive_n=int(y.sum()), negative_n=int(len(y)-y.sum()), n_episodes=sub.episode_key.nunique(),
                             n_folds=n_folds, valid_test_auc_folds=len(fold_scores), oof_coverage=coverage,
                             auroc=auc, mean_fold_auroc=np.mean(fold_scores) if fold_scores else NA,
                             fold_auroc_sd=np.std(fold_scores, ddof=1) if len(fold_scores)>1 else NA))
            for i, p in enumerate(pred):
                oof_rows.append(dict(scope=scope, predictor=name, fork_id=sub.loc[i,'fork_id'], speed=sub.loc[i,'speed'],
                                     episode_key=sub.loc[i,'episode_key'], fold=sub.loc[i,'cv_fold'], target=int(y[i]), probability=p))
    return pd.DataFrame(rows), pd.DataFrame(oof_rows), pd.DataFrame(audit)


def generate_synthetic(cfg, directory):
    """Schema-valid artificial outcomes, explicitly not simulation evidence."""
    path = storage_path(cfg, directory, 'results_file')
    require(not storage_path(cfg,directory,'manifest_file').exists() and not storage_path(cfg,directory,'fork_points_file').exists(), 'Use a separate synthetic directory')
    if path.exists():
        require(bool(load_results(path,config_fingerprint(cfg),'synthetic')), 'Empty synthetic input')
        return
    params=cfg['analysis']['synthetic']; exp=cfg['experiment']; rng=np.random.default_rng(cfg['analysis']['random_seed'])
    n, ne=params['num_fork_points'],params['num_episodes']; noise=params['noise_sd']
    require(0<ne<=n,'Invalid synthetic counts'); effects=rng.normal(0,noise,ne)
    alpha,beta=cfg['reward']['alpha'],cfg['reward']['beta']; h,budget=exp['horizon_steps'],exp['reasoning_budget_tokens']; rows=[]
    for i in range(n):
        ep=i%ne; eid=str(ep); scene='synthetic_scene'; ek=make_episode_key(eid,scene); seed=stable_seed(exp['seed'],'synthetic',ep); t=(i//ne)*10
        fid=make_fork_id(ek,seed,t); state=sha256_digest(['synthetic',fid]); u=float(rng.uniform(.2,4)); since=int(rng.integers(0,65)); window=cfg['features']['progress_error']['failure_window_steps']; fails=int(rng.integers(0,min(window,6)+1)); dist=float(rng.uniform(.2,12)); same=None if rng.random()<.06 else bool(dist<4)
        e=compute_progress_error(since,fails,cfg); feat=StateFeatures(u,e,since,fails,window,dist,same)
        init=float(rng.uniform(.05,.25)); pa=float(rng.uniform(.25,.65)); ad=LLMDecision(Action('Wait'),'fast',seed,0,3,U_t=u); bd=LLMDecision(Action('Wait'),'think',seed,budget,budget)
        def branch(label,dec,wait,p):
            steps=wait+1+h
            return BranchResult(branch=label,initial_decision=dec,initial_action_executed=True,planned_wait_steps=wait,wait_steps=wait,initial_action_steps=1,rollout_steps=h,partial_success=p,steps=steps,collisions=0,J=compute_score(p,steps,0,alpha,beta),terminal=False,termination_reason='synthetic_fixture',restored_state_hash=state,final_state_hash=sha256_digest([fid,label,wait]),metadata={'synthetic':True})
        a=branch('A',ad,0,pa); shared=float(rng.normal(0,noise))+effects[ep]
        for speed in cfg['speed_order']:
            wait=get_wait_steps(cfg,speed); signal=.02+.025*(u-2)+.002*(e-30)+.025*(same is True)-.003*dist
            pb=float(np.clip(pa+signal+shared-.0008*wait+rng.normal(0,noise/2),0,1)); b=branch('B',bd,wait,pb)
            r=ResultRecord(fork_id=fid,episode_id=eid,scene_id=scene,episode_key=ek,episode_seed=seed,t=t,speed=speed,k=cfg['world_speeds'][speed]['k'],reasoning_budget_tokens=budget,planned_wait_steps=wait,horizon_steps=h,alpha=alpha,beta=beta,features=feat,initial_partial_success=init,state_hash=state,branch_a=a,branch_b=b,delta_v=b.J-a.J,delta_partial_success=pb-pa,delta_steps=b.steps-a.steps,delta_collisions=0,source='synthetic',config_hash=config_fingerprint(cfg),replay_a_passed=True,replay_b_passed=True)
            r.validate(); rows.append(r)
    atomic_write_jsonl(path,iter(rows))


def fmt(x):
    return f'{x:.5g}' if pd.notna(x) and finite(x) else 'NA'


def gates(df, matched, sig, auc, cfg, provenance, expected):
    q,s=cfg['go_no_go']['quality_gate'],cfg['go_no_go']['signal_gate']; speeds=cfg['speed_order']; n=matched.fork_id.nunique(); ne=matched.episode_key.nunique(); fraction=len(df)/(expected*len(speeds))
    measured=bool(np.isfinite(df[['U_t','E_t','distance_m','delta_v','delta_partial_success','delta_steps','delta_collisions']]).all().all())
    quality=[('Complete forks',n,q['min_complete_fork_points'],n>=q['min_complete_fork_points']),('Episodes among complete forks',ne,q['min_unique_episodes'],ne>=q['min_unique_episodes']),('Valid pair fraction',fraction,q['min_valid_pair_fraction'],fraction>=q['min_valid_pair_fraction']),('Finite required measurements',measured,True,measured)]
    if q['require_replay_pass']:
        v=provenance['fork_and_sanity_verified'] and bool(df.replay_a_passed.all() and df.replay_b_passed.all()); quality.append(('Verified collection and branch replay flags',v,True,v))
    if q['require_active_humanoid_preflight']:
        v=provenance['active_humanoid_preflight']; quality.append(('Active humanoid preflight',v,True,v))
    ms=summary(matched,cfg)
    ratio=np.minimum(ms.positive_fraction/s['min_positive_fraction'] if s['min_positive_fraction'] else 1.,ms.negative_fraction/s['min_negative_fraction'] if s['min_negative_fraction'] else 1.)
    both=float(np.nanmax(ratio)) if np.isfinite(ratio).any() else NA
    contrast=sig[(sig.outcome=='delta_v')&(sig.unit=='episode_primary')&(sig.slower==speeds[0])&(sig.faster==speeds[-1])].iloc[0]
    signals=[('Max SD (matched forks)',ms.sd.max(),s['min_delta_v_sd'],'>='),('Joint positive/negative threshold ratio',both,1.,'>='),('Slow-fast mean decline',contrast.fork_weighted_mean,s['min_slow_fast_decline'],'>='),('Episode slow-fast Holm Wilcoxon p',contrast.wilcoxon_p_holm,s['max_adjusted_p_value'],'<'),('Best grouped OOF AUROC',auc.auroc.max(),s['min_predictive_auroc'],'>=')]
    signals=[(name,v,thr,op,None if not finite(v) else bool(v>=thr if op=='>=' else v<thr)) for name,v,thr,op in signals]
    if not all(x[3] for x in quality) or any(x[4] is None for x in signals): decision='INCONCLUSIVE'
    else:
        flags=[x[4] for x in signals]; decision='GO' if (all(flags) if cfg['go_no_go']['require_all_signal_gates'] else any(flags)) else 'NO-GO'
    return decision if df.source.iloc[0]=='real' else 'SOFTWARE TEST ONLY',decision,quality,signals


def plots(df,matched,auc,directory,cfg):
    speeds=cfg['speed_order']; p=cfg['analysis']['plotting']; size=(p['figure_width'],p['figure_height']); suffix=' | '+str(df.source.iloc[0]).upper()+' DATA'
    def save(fig,name):
        fig.tight_layout(); fig.savefig(directory/name,dpi=p['dpi'],bbox_inches='tight'); plt.close(fig)
    values=[df.loc[df.speed==s,'delta_v'].to_numpy() for s in speeds]
    fig,ax=plt.subplots(figsize=size)
    for i,x in enumerate(values,1):
        if len(x)>1 and np.ptp(x)>0: ax.violinplot([x],positions=[i],showmeans=True,showmedians=True)
        elif len(x): ax.scatter([i]*len(x),x,s=18)
    ax.set_xticks(range(1,len(speeds)+1),speeds); ax.axhline(0,linestyle='--',linewidth=1); ax.set_ylabel('Delta V'); ax.set_title('Thinking value by speed'+suffix); save(fig,'delta_v_violin.png')
    fig,ax=plt.subplots(figsize=size); bins=np.histogram_bin_edges(df.delta_v,bins=p['histogram_bins'])
    for s,x in zip(speeds,values):
        if len(x): ax.hist(x,bins=bins,histtype='step',linewidth=1.8,label=f'{s} (n={len(x)})')
    ax.axvline(0,linestyle='--',linewidth=1); ax.set_xlabel('Delta V'); ax.set_ylabel('Count'); ax.legend(); ax.set_title('Thinking value distribution'+suffix); save(fig,'delta_v_histogram.png')
    fig,ax=plt.subplots(figsize=size); x=[cfg['world_speeds'][s]['k'] for s in speeds]; wide=matched.pivot(index='fork_id',columns='speed',values='delta_v').reindex(columns=speeds)
    for row in wide.to_numpy(): ax.plot(x,row,alpha=.12,linewidth=.7,color='0.6')
    ms=summary(matched,cfg); y=ms['mean'].to_numpy(float); lo=ms.ci_low.to_numpy(float); hi=ms.ci_high.to_numpy(float); ok=np.isfinite(y)&np.isfinite(lo)&np.isfinite(hi)
    ax.plot(x,y,marker='o',linewidth=2.7,label='Matched-fork mean')
    if ok.any(): ax.vlines(np.array(x)[ok],lo[ok],hi[ok],linewidth=2,label='Episode-cluster CI')
    ax.axhline(0,linestyle='--',linewidth=1); ax.set_xticks(x,[f'{s}\n(k={k})' for s,k in zip(speeds,x)]); ax.set_ylabel('Delta V'); ax.set_xlabel('Environment steps / 100 tokens'); ax.set_title('Matched speed sensitivity'+suffix); ax.legend(); save(fig,'speed_sensitivity.png')
    fig,ax=plt.subplots(figsize=size); names=list(cfg['analysis']['prediction']['predictor_sets']); pos=np.arange(len(names)); w=.8/(len(speeds)+1)
    for i,scope in enumerate(speeds+['pooled']):
        scores=auc[auc.scope==scope].set_index('predictor').reindex(names).auroc.to_numpy(float); xp=pos+(i-len(speeds)/2)*w; ax.bar(xp,scores,w,label=scope)
        for a,b in zip(xp,scores):
            if not np.isfinite(b): ax.text(a,.025,'NA',rotation=90,ha='center',fontsize=7)
    ax.axhline(.5,linestyle='--',linewidth=1); ax.set_ylim(0,1.03); ax.set_xticks(pos,names); ax.set_ylabel('Grouped out-of-fold AUROC'); ax.legend(); ax.set_title('Predictor comparison'+suffix); save(fig,'predictor_comparison.png')
    fig,ax=plt.subplots(figsize=size)
    for m,label in [('mean_delta_partial_success','Progress gain'),('mean_step_cost_delta','Step cost'),('mean_collision_cost_delta','Collision cost'),('mean','Net Delta V')]: ax.plot(x,ms[m],marker='o',label=label)
    ax.axhline(0,linestyle='--',linewidth=1); ax.set_xticks(x,speeds); ax.set_ylabel('Mean signed contribution'); ax.set_title('Matched score decomposition'+suffix); ax.legend(); save(fig,'score_decomposition.png')


def report(df,matched,sm,sig,corr,auc,cfg,provenance,expected,directory,input_hash):
    display,decision,quality,signals=gates(df,matched,sig,auc,cfg,provenance,expected); speeds=cfg['speed_order']; n=matched.fork_id.nunique()
    lines=['# C3 Phase 0 — Analysis report','',f'**Decision: {display}**','',f'Data source: `{df.source.iloc[0]}`.']
    if display=='SOFTWARE TEST ONLY': lines += [f'Numerical/quality gate outcome (software diagnostic only): **{decision}**.','Not scientific evidence for PARTNR or a real GO decision.']
    lines += ['',f'- Valid pairs: {len(df)} / {expected*len(speeds)}',f'- Complete forks: {n} / {expected}',f'- Episodes: {df.episode_key.nunique()}',f'- Results SHA-256: `{input_hash}`',f'- Config SHA-256: `{config_fingerprint(cfg)}`',f'- Provenance: {provenance["provenance_note"]}','','## RQ1: Heterogeneity','','| Speed | N | Mean | SD | Variance | Median | Cluster CI | Positive | Zero | Negative |','|---|---:|---:|---:|---:|---:|---|---:|---:|---:|']
    for r in sm.itertuples(): lines.append(f'| {r.speed} | {r.n} | {fmt(r.mean)} | {fmt(r.sd)} | {fmt(r.variance)} | {fmt(r.median)} | [{fmt(r.ci_low)}, {fmt(r.ci_high)}] | {r.positive_fraction:.1%} | {r.zero_fraction:.1%} | {r.negative_fraction:.1%} |')
    lines += ['',f'Mean CI: {cfg["analysis"]["bootstrap"]["confidence_level"]:.0%} episode-cluster percentile bootstrap, {cfg["analysis"]["bootstrap"]["num_resamples"]} replicates. Descriptive zero tolerance {cfg["reward"]["zero_tolerance"]}; prediction uses strict Delta V > 0. Quantiles in summary_statistics.csv.','','![Violin](delta_v_violin.png)','','![Histogram](delta_v_histogram.png)','','## RQ2: Speed sensitivity','','Only complete three-speed forks enter paired tests. Positive slower-minus-faster contrast means a decline. Episode-level tests use within-episode mean differences (equal episode weighting); bootstrap and fork-weighted contrast weight forks equally.','','| Contrast | Episode N | Fork-weighted decline | Episode mean decline | Cluster CI | Wilcoxon p (Holm) | Paired t p (Holm) | Cohen dz |','|---|---:|---:|---:|---|---:|---:|---:|']
    for r in sig[(sig.outcome=='delta_v')&(sig.unit=='episode_primary')].itertuples(): lines.append(f'| {r.slower} - {r.faster} | {r.n} | {fmt(r.fork_weighted_mean)} | {fmt(r.mean_difference)} | [{fmt(r.cluster_ci_low)}, {fmt(r.cluster_ci_high)}] | {fmt(r.wilcoxon_p_holm)} | {fmt(r.paired_t_p_holm)} | {fmt(r.cohen_dz)} |')
    lines += ['','Two-sided tests; Holm separately within three planned contrasts for each outcome, test and unit. Fork-level p-values are exploratory; component tests are secondary and not adjusted across outcomes. A mechanically increased waiting penalty can cause a decline without reduced progress; this protocol cannot isolate pure reasoning or humanoid-specific causality.','','![Speed](speed_sensitivity.png)','','![Components](score_decomposition.png)','','## RQ3: Predictive value','','| Scope | Feature | Spearman rho | N |','|---|---|---:|---:|']
    for r in corr.itertuples(): lines.append(f'| {r.scope} | {r.feature} | {fmt(r.spearman_rho)} | {r.n} |')
    lines += ['','Marginal Spearman p-values are exploratory, not cluster-adjusted. Unknown room is missing, not false.','','| Predictor | Slow | Medium | Fast | Pooled (+ k) |','|---|---:|---:|---:|---:|']
    for name in cfg['analysis']['prediction']['predictor_sets']:
        vals=auc[auc.predictor==name].set_index('scope').auroc; lines.append('| '+name+' | '+' | '.join(fmt(vals.get(s,NA)) for s in speeds+['pooled'])+' |')
    lines += ['','AUROC uses held-out episode-group probabilities; imputation and scaling fitted on training only. Single-class test-fold AUROC is NA, not 0.5. Overall OOF AUROC requires full prediction coverage and both classes. Pooled model includes k; it is not the feature-only incremental effect. Selecting the maximum AUROC is exploratory and optimistic; no independent test set or nested selection.','','![Predictors](predictor_comparison.png)','','## Quality gate','','| Criterion | Observed | Required | Status |','|---|---:|---:|---|']
    for name,v,thr,ok in quality: lines.append(f'| {name} | {v if isinstance(v,(bool,int)) else fmt(v)} | {thr} | {"PASS" if ok else "FAIL"} |')
    lines += ['','## Signal gate','','| Criterion | Observed | Threshold | Status |','|---|---:|---:|---|']
    for name,v,thr,op,ok in signals: lines.append(f'| {name} | {fmt(v)} | {op} {thr} | {"NA" if ok is None else "PASS" if ok else "FAIL"} |')
    lines += ['','Joint ratio >= 1 requires both sign proportions to meet thresholds at the same speed. Quality failure or undefined necessary statistics yields INCONCLUSIVE. These thresholds are exploratory.','','## Reproduction and limitations','','- Descriptions, correlations and CV use all valid rows; paired tests and heterogeneity gates use complete forks. No missing pairs are imputed.','- CV assignments and probabilities: cv_fold_audit.csv and oof_predictions.csv.','- Logged replay and exported state verification do not establish equality of all hidden physics state.','- No live H200/Habitat/vLLM verification.','- Synthetic fixtures use replay flags only for schema compatibility, never as replay evidence.','']
    (directory/'go_no_go_report.md').write_text('\n'.join(lines),encoding='utf-8'); print(f'[analysis] {display}; diagnostic={decision}; {len(df)} pairs; {n} complete forks')
    for name,v,thr,op,ok in signals: print(f'  {name}: {fmt(v)} ({op} {thr}) -> {"NA" if ok is None else "PASS" if ok else "FAIL"}')


def run(cfg,directory,synthetic=False):
    with lock(directory):
        if synthetic: generate_synthetic(cfg,directory)
        path=storage_path(cfg,directory,'results_file'); require(path.is_file(),'Missing results.jsonl'); digest=file_sha256(path)
        records=load_results(path,config_fingerprint(cfg),'synthetic' if synthetic else None); provenance,expected=check_records(cfg,directory,records)
        df=dataframe(records); matched=complete_frame(df,cfg['speed_order']); sm=summary(df,cfg); sig=significance(matched,cfg); corr=correlations(df,cfg); auc,oof,audit=prediction(df,cfg)
        out=storage_path(cfg,directory,'analysis_dir'); out.mkdir(parents=True,exist_ok=True)
        for name,table in {'summary_statistics':sm,'speed_significance':sig,'feature_correlations':corr,'feature_auroc':auc,'cv_fold_audit':audit,'oof_predictions':oof,'matched_summary_statistics':summary(matched,cfg)}.items(): table.to_csv(out/(name+'.csv'),index=False,na_rep='NA')
        plots(df,matched,auc,out,cfg); require(file_sha256(path)==digest,'Input changed during analysis'); report(df,matched,sm,sig,corr,auc,cfg,provenance,expected,out,digest); print(f'[analysis] Report: {out / "go_no_go_report.md"}')


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--config',default=str(HERE/'config.yaml')); parser.add_argument('--output-dir',default=None); parser.add_argument('--generate_mock',action='store_true',help='Synthetic statistical fixtures, not environment rollouts.')
    args=parser.parse_args(); cfg=load_config(args.config); directory=Path(args.output_dir) if args.output_dir else HERE/'outputs'/('synthetic' if args.generate_mock else 'real'); run(cfg,directory,args.generate_mock)


if __name__=='__main__': main()

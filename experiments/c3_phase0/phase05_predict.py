"""Exploratory grouped OOF evaluation, on frozen recovery_01. Run on the Habitat host."""
import csv
import json
import math
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from schemas import (file_sha256, config_fingerprint, load_config, iter_jsonl, make_fork_id,
                     load_manifest, load_result_index, atomic_write_json)

HERE = Path(__file__).resolve().parent
SRC = HERE/'outputs/real/recovery_01'
OUT = HERE/'outputs/phase05/prediction_v1'
BASE = ['U_t','E_t','distance_m','same_room','k']
HISTORY = ['t','budget_left_after_wait','failures_in_window','last_failed','prev_duration',
           'collision_20','collision_60','last_collision','prev_timeout','prev_nav',
           'human_moving','human_speed','closing_speed','history_available','repeats']
ACTION = ['nav','pick','wait','place','parse_ok','repeat_fast','same_as_human_target']
MODELS = [('original','lr',BASE), ('history','lr',BASE+HISTORY),
          ('history_fast','lr',BASE+HISTORY+ACTION), ('history_trees','trees',BASE+HISTORY),
          ('history_fast_trees','trees',BASE+HISTORY+ACTION),
          ('value_trees','value',BASE+HISTORY+ACTION)]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def prior_features(history, point, previous):
    # history contains only ticks [0,t); previous contains only prior decision boundaries.
    t = point['t']
    check(len(history)==t and (not t or history[-1]['state_hash_after']==point['state_hash']),
          'history boundary mismatch')
    obs = point['observation']
    human = json.loads(obs['humanoid_state_description'])
    robot = json.loads(obs['robot_state_description'])
    prev = previous[-1] if previous else None
    dt = t-prev['t'] if prev else 0
    hs=closing=0.
    if prev:
        h0=json.loads(prev['observation']['humanoid_state_description'])['position']
        r0=json.loads(prev['observation']['robot_state_description'])['position']
        hs=math.dist(human['position'],h0)/dt
        closing=(math.dist(h0,r0)-math.dist(human['position'],robot['position']))/dt
    def collision(n):
        return sum(s['collision_event'] for s in history[-n:])/max(1,min(n,t))
    past=[p['fast_decision']['action'] for p in previous[-3:]]
    act=point['fast_decision']['action']
    skill=human.get('skill') or ''
    return dict(t=t, last_failed=int(bool(t and history[-1]['robot_action_failed'])),
                prev_duration=dt, collision_20=collision(20),collision_60=collision(60),
                last_collision=collision(1), prev_timeout=int(bool(t and 'timeout' in
                    ' '.join(obs['recent_action_feedback'][-1:]).lower())),
                prev_nav=int(bool(past and past[-1]['name']=='Navigate')),
                human_moving=int(skill.startswith('Navigate[')),human_speed=hs,closing_speed=closing,
                history_available=int(bool(prev)), repeats=int(len(past)>1 and past[-1]==past[-2]),
                nav=int(act['name']=='Navigate'), pick=int(act['name']=='Pick'),
                wait=int(act['name']=='Wait'),place=int(act['name']=='Place'),
                parse_ok=int(point['fast_decision']['parse_ok']),repeat_fast=past.count(act),
                same_as_human_target=int(bool(act['argument'] and '['+act['argument']+']' in skill)))


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def inputs():
    cfg=load_config(HERE/'config.yaml')
    m=load_manifest(SRC/'run_manifest.json')
    check(m.config_hash==config_fingerprint(cfg) and m.source=='real','source mismatch')
    check(file_sha256(SRC/'trajectories.jsonl')==m.metadata['trajectory_sha256'],'trajectory mismatch')
    check(file_sha256(SRC/'results.jsonl')=='eb3531a1d9ffdfd6ee14866de85e33e09b5610c59f4b3a733cf736777af302cf','result mismatch')
    ab=load_result_index(SRC/'results.jsonl',m.config_hash,'real')
    folds={}
    for row in table(SRC/'analysis/oof_predictions.csv'):
        check(folds.setdefault(row['episode_key'],int(row['fold']))==int(row['fold']),'fold leak')
    check(len(folds)==30 and set(folds.values())==set(range(5)),'bad splits')
    features={}
    for tr in iter_jsonl(SRC/'trajectories.jsonl'):
        pts=tr['decision_points']
        for j,p in enumerate(pts):
            fid=make_fork_id(tr['episode_key'],tr['episode_seed'],p['t'])
            if (fid,'slow') not in ab:
                continue
            r=ab[fid,'slow']
            check(r.state_hash==p['state_hash'] and r.branch_a.initial_decision.action.to_dict()==
                  p['fast_decision']['action'] and fid not in features,'bad alignment')
            features[fid]=prior_features(tr['action_history'][:p['t']],p,pts[:j])
    check(len(features)==200 and len(ab)==600,'missing examples')
    rows=[]
    for (fid,sp),r in ab.items():
        x=features[fid].copy()
        x.update(U_t=r.features.U_t,E_t=r.features.E_t,distance_m=r.features.distance_m,
                 same_room=r.features.same_room,k=r.k,failures_in_window=r.features.failures_in_window,
                 budget_left_after_wait=max(0,cfg['experiment']['max_episode_steps']-r.t-r.planned_wait_steps))
        rows.append(dict(fork_id=fid,episode_key=r.episode_key,fold=folds[r.episode_key],
                         speed=sp,**x,delta_v=r.delta_v,delta_progress=r.delta_partial_success))
    return rows


def model(kind):
    opts=dict(n_estimators=240,min_samples_leaf=12,max_features=0.7,n_jobs=1,random_state=42)
    est={'lr':LogisticRegression(C=1.0,max_iter=2000,random_state=42),
         'trees':ExtraTreesClassifier(**opts),'value':ExtraTreesRegressor(**opts)}[kind]
    return make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),
                         StandardScaler(),est)


def run():
    rows=inputs()
    OUT.mkdir(parents=True,exist_ok=False)
    write('predictors_and_labels.csv',rows)
    y=np.array([r['delta_v'] for r in rows])
    groups=np.array([r['episode_key'] for r in rows])
    folds=np.array([r['fold'] for r in rows])
    episodes=np.unique(groups)
    speed=np.array([r['speed'] for r in rows])
    boot=np.random.default_rng(2026).integers(0,len(episodes),(2000,len(episodes)))
    scores=[]; oof=[]; audit=[]
    for name,kind,cols in MODELS:
        x=np.array([[r[k] for k in cols] for r in rows],float)
        pred=np.full(len(rows),np.nan)
        for f in range(5):
            te=folds==f
            tr=~te
            check(not set(groups[tr]).intersection(groups[te]),'training leakage')
            clf=model(kind)
            clf.fit(x[tr],y[tr] if kind=='value' else y[tr]>0)
            pred[te]=clf.predict(x[te]) if kind=='value' else clf.predict_proba(x[te])[:,1]
            audit.append(dict(model=name,fold=f,n_train=sum(tr),n_test=sum(te),
                              test_episodes=';'.join(sorted(set(groups[te]))),
                              auroc=roc_auc_score(y[te]>0,pred[te])))
        check(np.all(np.isfinite(pred)),'missing predictions')
        choose=pred>(0.0 if kind=='value' else 0.5)
        gain=y*choose
        for i,r in enumerate(rows):
            oof.append(dict(model=name,fork_id=r['fork_id'],speed=r['speed'],episode_key=r['episode_key'],
                            fold=r['fold'],score=pred[i],choose_think=int(choose[i]),net=gain[i]))
        for sp in ('pooled','slow','medium','fast'):
            take=np.ones(len(y),bool) if sp=='pooled' else speed==sp
            sums=np.array([gain[take & (groups==e)].sum() for e in episodes])
            counts=np.array([sum(take & (groups==e)) for e in episodes])
            ci=np.quantile(sums[boot].sum(axis=1)/counts[boot].sum(axis=1),[.025,.975])
            auc=roc_auc_score(y[take]>0,pred[take])
            scores.append(dict(model=name,scope=sp,n=sum(take),auroc=auc,
                               mean_fold_auc=np.mean([roc_auc_score(y[take&(folds==f)]>0,pred[take&(folds==f)])
                                                      for f in range(5)]),
                               think_n=sum(choose[take]),net_vs_fast=gain[take].mean(),
                               low=ci[0],high=ci[1],always_think=y[take].mean()))
            if sp=='pooled': print(scores[-1])
    check(abs(scores[0]['auroc']-0.4923897)<1e-5,'original OOF baseline failed to reproduce')
    write('scores.csv',scores)
    write('oof.csv',oof)
    write('folds.csv',audit)
    atomic_write_json(OUT/'manifest.json',dict(code=file_sha256(Path(__file__)),models=MODELS,
        sklearn=sklearn.__version__,split=file_sha256(SRC/'analysis/oof_predictions.csv'),
        data=file_sha256(SRC/'results.jsonl'),scope='exploratory, old episode folds, no new test set'))


if __name__=='__main__':
    run()

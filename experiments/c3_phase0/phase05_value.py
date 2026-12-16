"""Prospective value decomposition on frozen A/B pairs and independently replayed C.
Run --ab-only locally for baselines. The default requires every control and validates
all rows, even when the upstream summary is not present. No tuning on evaluation folds.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import phase05_control as c

ROOT = c.HERE.parents[1]
BASE = ROOT/'c3_phase05_analysis'
FEATURE_HASH = '147f2b299ba9801b50120bf1a8f285d68036c225426caaceecf97d34e09fc91f'
CONTROL_HASH = '5fffacd15872a2d717f8e5addc93a708aa89936629669ddb3ab3fbfa6da2768d'
# Explicit pre-intervention allowlists. Motion is only measured through the decision time.
COMMON = ['nav','pick','place','wait','prev_timeout','last_failed','collision_20',
          'same_as_human_target','distance_m','same_room','k','budget_left_after_wait']
CHOICE = COMMON + ['U_t','E_t','failures_in_window','prev_nav','prev_duration','parse_ok','repeats']
DELAY = COMMON + ['last_collision','collision_60','closing_speed','human_speed',
                  'human_moving','history_available','t']
FEATURES = list(dict.fromkeys(CHOICE+DELAY))
PENALTY = 0.25
require = c.require


def rows_from(folder, source):
    path = folder/'prediction_v1/predictors_and_labels.csv'
    require(c.file_sha256(path)==FEATURE_HASH and
            c.file_sha256(source/'results.jsonl')==c.RESULT_SHA, 'A/B or features changed')
    with path.open() as f:
        rows = list(csv.DictReader(f))
    meta = c.read_json(folder/'control_v1/control_manifest.json')
    require(c.file_sha256(folder/'control_v1/control_manifest.json')==CONTROL_HASH and
            meta['runner']==c.file_sha256(c.HERE/'phase05_control.py') and
            meta['manifest']==c.file_sha256(source/'run_manifest.json'), 'Source identity mismatch')
    index = c.load_result_index(source/'results.jsonl',meta['config'],'real')
    keys = [(r['fork_id'],r['speed']) for r in rows]
    require(len(rows)==len(set(keys))==600 and set(keys)==set(index),'Bad A/B coverage')
    for row,key in zip(rows,keys):
        r=index[key]
        require(r.episode_key==row['episode_key'] and r.delta_v==float(row['delta_v']) and
                r.t==int(row['t']) and r.k==int(row['k']) and r.alpha==.001 and
                r.planned_wait_steps==2*r.k and r.replay_a_passed and r.replay_b_passed,
                'Mismatched training row')
    return rows,keys,index,meta


def verify_controls(path, meta, index, partial=False):
    checked={}
    for row in c.iter_jsonl(path):
        k=row['fork_id'],row['speed']
        require(k in index and k not in checked and row['identity']==c.sha256_digest(meta)
                and row['episode_key']==index[k].episode_key,'Unknown/duplicate C')
        b=c.ControlResult.from_dict(row['branch_c'])
        effects=c.compare(index[k],b)
        require(effects==row['effects'],'Stored control effects changed')
        checked[k]=effects
    require(checked and (partial or set(checked)==set(index)), 'Incomplete controls')
    return checked


def ridge(x, y, tr, te):
    # Ridge on standardized training observations, unpenalized intercept.
    a=x[tr]
    mean=a.mean(0)
    scale=a.std(0)
    scale[scale<1e-10]=1
    a=(a-mean)/scale
    response=y[tr]
    center=response.mean()
    w=np.linalg.solve(a.T@a + PENALTY*len(a)*np.eye(a.shape[1]),a.T@(response-center))
    return center+((x[te]-mean)/scale)@w


def predict(parts, group, fold):
    estimates=np.zeros((len(group),len(parts)))
    se=np.zeros(len(group))
    for f in range(5):
        te=fold==f
        tr=~te
        episodes=np.unique(group[tr])
        require(len(episodes)>1 and te.any() and not set(episodes)&set(group[te]),'Fold leakage')
        def fit(mask):
            return np.column_stack([ridge(x,y,mask,te)-offset[te] for x,y,offset in parts])
        estimates[te]=fit(tr)
        # Sensitivity to leaving out each training Episode, not a formal prediction interval.
        jack=np.stack([fit(tr & (group!=e)).sum(1) for e in episodes])
        se[te]=jack.std(axis=0)*np.sqrt(len(episodes)-1)
    require(np.isfinite(estimates).all() and np.isfinite(se).all(),'Incomplete predictions')
    return estimates,se


def auc(y, score):
    d=score[y>0,None]-score[y<=0]
    return float((np.sum(d>0)+0.5*np.sum(d==0))/d.size) if d.size else None


def interval(values, groups):
    ids,idx=np.unique(groups,return_inverse=True)
    draw=np.random.default_rng(2026).integers(0,len(ids),(2000,len(ids)))
    num=np.bincount(idx,weights=values)[draw].sum(1)
    den=np.bincount(idx)[draw].sum(1)
    return np.quantile(num/den,[.025,.975])


def dump(folder,name,data):
    with (folder/name).open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def evaluate(rows,keys,controls,out):
    group=np.array([r['episode_key'] for r in rows])
    fold=np.array([int(r['fold']) for r in rows])
    speed=np.array([r['speed'] for r in rows])
    require(set(fold)==set(range(5)) and len(set(group))==30,'Fold coverage')
    y=np.array([float(r['delta_v']) for r in rows])
    def design(cols):
        def num(x):
            return float(x=='True') if x in ('True','False') else float(x)
        return np.array([[num(r[k]) for k in cols] for r in rows])
    # Only the nominal cost is known ex ante. Early termination and changes in
    # subsequent duration are in the residual, never leaked through realized waits.
    cost=np.array([min(2*int(r['k']),550-int(r['t']))*.001 for r in rows])
    zero=np.zeros_like(y)
    x=design(FEATURES)
    specs={'direct':[(x,y,zero)],'wait_offset':[(x,y+cost,cost)]}
    if controls is not None:
        choice=np.array([controls[k]['choice_gain'] for k in keys])
        delay=np.array([controls[k]['delay_effect'] for k in keys])
        require(np.allclose(choice+delay,y,atol=1e-10,rtol=0),'Bad decomposition')
        # Identical ridge matrices would make the two predictions add exactly
        # to the direct offset model. Use mechanism-specific covariates instead.
        specs['separate']=[(design(CHOICE),choice,zero),(design(DELAY),delay+cost,cost)]
    summary=[]; predictions=[]; sensitivity=[]; deltas=[]
    folds=[fold]
    _,gid=np.unique(group,return_inverse=True)
    folds.extend(np.random.default_rng(seed).permutation(30)[gid]%5 for seed in range(20))
    for split,assignment in enumerate(folds):
        for name,parts in specs.items():
            pred,se=predict(parts,group,assignment)
            score=pred.sum(1)
            if split==0:
                for i,k in enumerate(keys):
                    predictions.append(dict(model=name,fork_id=k[0],speed=k[1],episode_key=group[i],
                         fold=fold[i],expected_net=score[i],jackknife_se=se[i],actual_net=y[i],
                         predicted_choice=pred[i,0] if name=='separate' else '',
                         predicted_delay=pred[i,1] if name=='separate' else ''))
            for margin in (0,1):
                use=score>margin*se
                gain=use*y
                sensitivity.append(dict(split='original' if not split else split-1,model=name,
                      margin_se=margin,auroc=auc(y,score),triggered=use.sum(),net=gain.mean()))
                if split:
                    continue
                if name=='wait_offset' and margin==0:
                    reference=gain
                if name=='separate' and margin==0:
                    for label,v in [('against_fast',gain),('against_wait_offset',gain-reference),
                                    ('against_think',gain-y)]:
                        lo,hi=interval(v,group)
                        deltas.append(dict(comparison=label,mean=v.mean(),low=lo,high=hi))
                for sp in ('pooled','slow','medium','fast'):
                    mask=speed==sp if sp!='pooled' else np.ones(len(y),bool)
                    v=gain[mask]
                    lo,hi=interval(v,group[mask])
                    summary.append(dict(model=name,margin_se=margin,scope=sp,n=mask.sum(),
                         auroc=auc(y[mask],score[mask]),triggers=use[mask].sum(),net=v.mean(),
                         low=lo,high=hi,positive=(v>1e-8).sum(),negative=(v< -1e-8).sum(),
                         fast=0.,always_think=y[mask].mean()))
    out.mkdir(parents=True,exist_ok=False)
    dump(out,'metrics.csv',summary)
    dump(out,'oof.csv',predictions)
    dump(out,'resplits.csv',sensitivity)
    if deltas:
        dump(out,'contrasts.csv',deltas)
    for r in summary:
        if r['scope']=='pooled':
            print(r)


def main():
    ap=argparse.ArgumentParser()
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--ab-only',action='store_true')
    mode.add_argument('--check-snapshot',type=Path,help='Integrity check only; never train on partial C')
    ap.add_argument('--server',action='store_true')
    args=ap.parse_args()
    folder=c.DEST.parent if args.server else BASE
    src=c.SOURCE if args.server else ROOT/'c3_phase0_real_analysis/recovery_01'
    rows,keys,index,meta=rows_from(folder,src)
    if args.check_snapshot:
        snapshot=verify_controls(args.check_snapshot,meta,index,partial=True)
        print('VALIDATED',len(snapshot),'episodes',len({index[k].episode_key for k in snapshot}),
              'trace comparisons',sum(x['identical_intervention'] for x in snapshot.values()))
        return
    out=folder/('ab_value_v1' if args.ab_only else 'split_value_v1')
    ctrl_path=folder/'control_v1/controls.jsonl'
    controls=None if args.ab_only else verify_controls(ctrl_path,meta,index)
    evaluate(rows,keys,controls,out)
    c.atomic_write_json(out/'identity.json',dict(code=c.file_sha256(Path(__file__)),
        controls=c.file_sha256(ctrl_path) if controls else None,source=c.RESULT_SHA,
        features=FEATURE_HASH,choice=CHOICE,delay=DELAY,penalty=PENALTY,
        primary='separate margin=0 versus fast, pooled mean per pair, 95% episode bootstrap',
        limitation='Exploratory reuse of one scene. Intervals conditional on fitted OOF predictions.'))
    print('VALUE_COMPLETE',len(rows))


if __name__=='__main__':
    main()

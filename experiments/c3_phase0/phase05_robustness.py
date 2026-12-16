"""Fixed feature ablations and repeated episode splits, pooled exploratory analysis."""
import csv
import json
import numpy as np
from sklearn.metrics import roc_auc_score
import phase05_predict as p

OUT=p.OUT.parent/'audit_v1'


def evaluate(rows, columns, target, fold):
    x=np.array([[r[c] if r[c] else np.nan for c in columns] for r in rows],dtype=float)
    out=np.full(len(rows),np.nan)
    for f in range(5):
        te=fold==f
        est=p.model('lr')
        est.fit(x[~te],target[~te])
        out[te]=est.predict_proba(x[te])[:,1]
    return out


def episode_sample_splits(episodes, seeds):
    keys,ix=np.unique(episodes,return_inverse=True)
    for seed in seeds:
        yield np.random.default_rng(seed).permutation(len(keys))[ix]%5


def main():
    rows=p.table(p.OUT/'predictors_and_labels.csv')
    raw=np.array([float(r['delta_v']) for r in rows])
    target=raw>0
    for r in rows:
        if r['same_room'] in ('True','False'):
            r['same_room']=int(r['same_room']=='True')
    groups=np.array([r['episode_key'] for r in rows])
    ids=np.unique(groups)
    fold0=np.array([int(r['fold']) for r in rows])
    full=p.BASE+p.HISTORY+p.ACTION
    sets={'original':p.BASE, 'fast_only':['k']+p.ACTION, 'history':p.BASE+p.HISTORY,
          'full':full, 'no_candidate_repetition':[k for k in full if k!='repeat_fast'],
          'no_collision':[k for k in full if 'collision' not in k],
          'no_human_motion':[k for k in full if k not in ('human_speed','human_moving','closing_speed')],
          'no_candidate_type':[k for k in full if k not in ('nav','pick','wait','place')]}
    split_rows=[]
    original={}
    for i,split in enumerate([fold0]+list(episode_sample_splits(groups,range(20)))):
        for name,cols in sets.items():
            scores=evaluate(rows,cols,target,split)
            if not i:
                original[name]=scores
            split_rows.append(dict(model=name,split=('original' if not i else i-1),
                                   auroc=roc_auc_score(target,scores),net=np.mean(raw*(scores>.5))))
    p.check(abs(roc_auc_score(target,original['full'])-.6147992312087683)<1e-8,'reproduction failed')
    # Paired cluster bootstrap of fixed held-out scores. Not independent evaluation.
    rng=np.random.default_rng(2026)
    idx=[np.flatnonzero(groups==k) for k in ids]
    diffs=[]
    for draws in rng.integers(0,len(ids),(2000,len(ids))):
        keep=np.concatenate([idx[i] for i in draws])
        diffs.append(roc_auc_score(target[keep],original['full'][keep])-
                     roc_auc_score(target[keep],original['original'][keep]))
    summary=[]
    for model in sets:
        a=[r for r in split_rows if r['model']==model]
        auc=np.array([r['auroc'] for r in a[1:]])
        summary.append(dict(model=model,original_split=a[0]['auroc'],mean_auc=auc.mean(),
                      min_auc=auc.min(),max_auc=auc.max(),n_pass=int(sum(auc>=.60)),
                      average_net=np.mean([r['net'] for r in a[1:]])))
        print(summary[-1])
    print('paired_delta_interval',np.quantile(diffs,[.025,.975]))
    OUT.mkdir(exist_ok=False)
    for fname,records in [('splits.csv',split_rows),('summary.csv',summary)]:
        with (OUT/fname).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    p.atomic_write_json(OUT/'audit.json',dict(sets=sets,original_fold_auc_delta_ci=np.quantile(diffs,[.025,.975]).tolist(),
                        script=p.file_sha256(__file__),input=p.file_sha256(p.OUT/'predictors_and_labels.csv')))


if __name__=='__main__':
    main()

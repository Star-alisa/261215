"""Decision value diagnostics for predeclared 0.5 gate. No threshold search."""
import csv
import numpy as np
from sklearn.metrics import roc_auc_score
import phase05_predict as p
from phase05_robustness import episode_sample_splits


def main():
    rows=p.table(p.OUT/'predictors_and_labels.csv')
    cols=p.BASE+p.HISTORY+p.ACTION
    groups=np.array([r['episode_key'] for r in rows])
    fold0=np.array([int(r['fold']) for r in rows])
    y=np.array([float(r['delta_v']) for r in rows])
    for r in rows:
        if r['same_room'] in ('True','False'):
            r['same_room']=int(r['same_room']=='True')
    x=np.array([[r[k] if r[k]!='' else np.nan for k in cols] for r in rows],float)
    keys=np.unique(groups)
    samples=np.random.default_rng(2026).integers(0,len(keys),(2000,len(keys)))
    counts=np.array([sum(groups==e) for e in keys])
    scores=[]; preds=[]
    for i,fold in enumerate([fold0]+list(episode_sample_splits(groups,range(20)))):
        z=np.full(len(y),np.nan)
        for k in range(5):
            te=fold==k
            tr=~te
            p.check(not set(groups[te]).intersection(groups[tr]),'overlap')
            # Weighted target: E[max(delta,0)|X] / E[abs(delta)|X].
            # Crossing 0.5 approximates positive expected net value.
            w=np.abs(y[tr])
            clf=p.model('lr')
            clf.fit(x[tr],y[tr]>0,logisticregression__sample_weight=w/w.mean())
            z[te]=clf.predict_proba(x[te])[:,1]
        net=(z>.5)*y
        sums=np.array([net[groups==e].sum() for e in keys])
        lo,hi=np.quantile(sums[samples].sum(axis=1)/counts[samples].sum(axis=1),[.025,.975])
        scores.append(dict(split='original' if not i else i-1,auc=roc_auc_score(y>0,z),
                           think_n=sum(z>.5),net=net.mean(),low=lo,high=hi))
        if i==0:
            preds=[dict(fork_id=r['fork_id'],speed=r['speed'],episode_key=r['episode_key'],
                       fold=fold[j],score=z[j],trigger=int(z[j]>.5),net=net[j]) for j,r in enumerate(rows)]
    out=p.OUT.parent/'utility_v1'
    out.mkdir(exist_ok=False)
    for filename,data in [('scores.csv',scores),('oof.csv',preds)]:
        with (out/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(scores[0])
    print('repeats: mean AUROC, mean gain, positive splits',
          np.mean([s['auc'] for s in scores[1:]]),np.mean([s['net'] for s in scores[1:]]),
          sum(s['net']>0 for s in scores[1:]))


if __name__=='__main__':
    main()

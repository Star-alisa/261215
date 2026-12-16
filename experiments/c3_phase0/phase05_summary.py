"""Summarize only complete, validated C controls, paired with frozen A/B."""
import csv
import numpy as np
from phase05_control import (ControlResult, SOURCE, DEST, HERE, RESULT_SHA, compare,
                             collect, require, read_json, file_sha256, sha256_digest,
                             load_result_index, iter_jsonl)


def main():
    with collect.output_lock(DEST):
        meta=read_json(DEST/'control_manifest.json')
        require(meta['source']==RESULT_SHA==file_sha256(SOURCE/'results.jsonl') and
                meta['runner']==file_sha256(HERE/'phase05_control.py') and
                meta['manifest']==file_sha256(SOURCE/'run_manifest.json'), 'Changed source')
        index=load_result_index(SOURCE/'results.jsonl',meta['config'],'real')
        effects={}
        for row in iter_jsonl(DEST/'controls.jsonl'):
            key=row['fork_id'],row['speed']
            require(key in index and key not in effects and row['identity']==sha256_digest(meta),
                    'Wrong identity or repeated control')
            r=index[key]
            c=ControlResult.from_dict(row['branch_c'])
            d=compare(r,c)
            require(row['episode_key']==r.episode_key and row['effects']==d,'Effects mismatch')
            effects[key]=dict(fork_id=r.fork_id,episode_key=r.episode_key,speed=r.speed,
                              total=r.delta_v,executed=int(c.initial_action_executed),**d)
        require(effects.keys()==index.keys() and len(effects)==600,'Incomplete data')
        keys=sorted(set(r['episode_key'] for r in effects.values()))
        require(len(keys)==30,'Missing episodes')
        samples=np.random.default_rng(2026).integers(0,len(keys),(2000,len(keys)))
        summary=[]
        for speed in ('slow','medium','fast','pooled'):
            rows=[r for r in effects.values() if speed=='pooled' or r['speed']==speed]
            counts=np.array([sum(r['episode_key']==e for r in rows) for e in keys])
            for metric in ('choice_gain','delay_effect','total','choice_progress','delay_progress'):
                sums=np.array([sum(r[metric] for r in rows if r['episode_key']==e) for e in keys])
                low,high=np.quantile(sums[samples].sum(axis=1)/counts[samples].sum(axis=1),[.025,.975])
                summary.append(dict(speed=speed,metric=metric,n=len(rows),mean=sums.sum()/len(rows),
                                    low=low,high=high,positive=sum(r[metric]>1e-8 for r in rows),
                                    terminal_wait=sum(not r['executed'] for r in rows),
                                    same_trace_checks=sum(r['identical_intervention'] for r in rows)))
        for filename,records in [('decomposition.csv',list(effects.values())),('summary.csv',summary)]:
            with (DEST/filename).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(records[0]))
                w.writeheader()
                w.writerows(records)
        print('CONTROL_ANALYSIS_COMPLETE',len(effects))


if __name__=='__main__':
    main()

"""No main-session IO: only calibration can enter these predictions."""
from collections import defaultdict
import csv,hashlib, json, math, os,sys
from datetime import datetime,timezone
from statistics import mean,median
from pathlib import Path
from run import BASE,RUNS,Q,MODES,CAL_Q,CAL_R,GS,sha

def read(path):
    with Path(path).open(encoding='utf8',newline='') as f:yield from csv.DictReader(f)
def write(path,rows):
    with path.open('x',encoding='utf8',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]))
        c.writeheader()
        c.writerows(rows)
def stats(root):
    data=defaultdict(list)
    for row in read(root/'calibration/timing.csv'):
        k=row['kind']
        if k=='pipe' and row['group']!=row['release_every']:continue
        data[(row['mode'],k,int(row['runs']),int(row['queries']),int(row['group']),int(row['sweep']))].append(
            float(row['wall_us' if k=='pipe' else 'event_us']))
    tmp=defaultdict(list)
    for t,v in data.items():
        assert len(v)==7
        tmp[t[:-1]].append(median(v))
    assert all(len(v)==4 for v in tmp.values())
    return {x:median(v) for x,v in tmp.items()}

def interp(x,xs,func):
    if x in xs:return func(x)
    lo=max(i for i in xs if i<x)
    hi=min(i for i in xs if i>x)
    return (func(lo)*(hi-x)+func(hi)*(x-lo))/(hi-lo)

def choose(cost):
    return min(GS,key=lambda g:cost[g])

def predict(d):
    rows=[]
    for m in MODES:
        def wall(r,q,g):return d[(m,'pipe',r,q,g)]
        train=[(r,q) for r in CAL_R for q in CAL_Q]
        def loss(f):
            return mean(wall(r,q,f(r,q))/min(wall(r,q,g) for g in GS)-1 for r,q in train)
        best_fixed=min(GS,key=lambda g:loss(lambda r,q:g))
        def threshold(cut,r,q):return 8 if r/q>cut else 1
        cut=min([-1.0]+sorted({r/q for r,q in train}),key=lambda t:loss(lambda r,q:threshold(t,r,q)))
        for r in RUNS:
            for q in Q:
                ri,qi=min(train,key=lambda z:math.log2(r/z[0])**2+math.log2(q/z[1])**2)
                nearest=choose({g:wall(ri,qi,g) for g in GS})
                pipeline={}; table={};aux={}
                for g in GS:
                    x=interp(r,CAL_R,lambda rr:d[(m,'copy',rr,0,g)])
                    y=interp(q,CAL_Q,lambda qq:d[(m,'calc',CAL_R[0],qq,g)])
                    pipeline[g]=max(x,y)+min(x,y)*g/8
                    table[g]=interp(q,CAL_Q,lambda qq:interp(r,CAL_R,lambda rr:wall(rr,qq,g)))
                    aux.update({f'copy_{g}_us':round(x,5),f'calc_{g}_us':round(y,5),
                        f'pipe_{g}_us':round(pipeline[g],5),f'table_{g}_us':round(table[g],5)})
                rows.append(dict(mode=m,runs=r,queries=q,split="cal" if (r,q) in train else "holdout",
                    fixed=best_fixed,threshold=threshold(cut,r,q),threshold_R_over_Q=cut,
                    nearest=nearest,lookup=choose(table),pipeline=choose(pipeline),**aux))
    return rows
if __name__=='__main__':
    root=Path(sys.argv[1] if len(sys.argv)>1 else 'runs')
    if any((root/k).exists() for k in ('session-a','session-b','predictions.csv','forecast.json')):
        raise SystemExit("Prediction file must precede new sessions. Do not overwrite.")
    rows=predict(stats(root))
    write(root/'predictions.csv',rows)
    rec={'utc':datetime.now(timezone.utc).isoformat(),
         'inputs':{f:sha(f) for f in ['protocol/ROUND1.md','scripts/run.py','scripts/forecast.py']},
         'calibration':sha(root/'calibration/timing.csv'),'predictions':sha(root/'predictions.csv'),
         'n_per_mode':len(rows)//2,'n_held_out_per_mode':sum(t['split']=='holdout' for t in rows)//2}
    with (root/'forecast.json').open('x',encoding='utf8') as f:json.dump(rec,f,indent=2)
    print(json.dumps(rec,indent=2))

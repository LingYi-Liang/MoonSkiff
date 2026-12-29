"""Freeze with ONLY the calibration subset of A. Score against B separately."""
import json,sys,math,hashlib,argparse
from pathlib import Path
from statistics import median,mean
from collections import defaultdict
import analyze as a
from analyze import base,rs,qs,gx,vs,modes,rows,table,sha,load,MODE,roundit,pct
from datetime import datetime, timezone

RS=[1,4,8,16]
QS=[1,4,8,16,32,64,96]
keys=['G1','old_lookup','old_formula','v0_refresh','kernel_formula','kernel_lookup']

def interpolate(x,xs,fun):
    if x in xs: return fun(x)
    i=max(i for i in xs if i<x);j=min(j for j in xs if j>x)
    return (fun(i)*(j-x)+fun(j)*(x-i))/(j-i)
def argmin(f):return min(gx,key=f)

def calibration(root):
    # Explicitly ignore all non-calibration timings of A and all values of B.
    p=root/'a'
    assert sha(p/'timing.csv')==load(p/'done.json')['files']['timing.csv']
    raw=defaultdict(list)
    for t in rows(p/'timing.csv'):
        r,q,v,g,s,gr=map(int,(t[i] for i in ('r','q','v','g','sweep','graph')))
        k=t['kind']
        if (r not in RS) or (k!='copy' and q not in QS):continue
        measures='wall_us' if k=='pipe' else 'event_us'
        raw[(k,gr,v,r,q,g),s].append(float(t[measures]))
    agg=defaultdict(list)
    for (k,s),vals in raw.items():
        assert len(vals)==7
        agg[k].append(median(vals))
    assert all(len(x)==6 for x in agg.values())
    return {k:median(v) for k,v in agg.items()}

def offer(root):
    d=calibration(root)
    original=base/'runs/predictions.csv'
    assert sha(original)==load(base/'runs/forecast.json')['predictions']
    res=[]
    for t in rows(original):
        if t['split']!='holdout':continue
        gr=int(t['mode']=='graph');r,q=int(t['runs']),int(t['queries'])
        assert (r not in RS) or (q not in QS)
        def lookup(v,g):
            return interpolate(q,QS,lambda qq:interpolate(r,RS,lambda rr:d['pipe',gr,v,rr,qq,g]))
        def cost(v,g):
            x=interpolate(r,RS,lambda rr:d['copy',gr,-1,rr,0,g])
            y=interpolate(q,QS,lambda qq:d['calc',gr,v,1,qq,g])
            return max(x,y)+min(x,y)*g/8
        for v in vs:
            a0=dict(mode=t['mode'],r=r,q=q,v=v,G1=1,old_lookup=int(t['lookup']),old_formula=int(t['pipeline']),
                v0_refresh=argmin(lambda g:lookup(0,g)),kernel_formula=argmin(lambda g:cost(v,g)),
                kernel_lookup=argmin(lambda g:lookup(v,g)))
            res.append(a0)
    assert len(res)==680
    return res

def freeze(root):
    out=root/'transfer-predictions.csv'
    assert not out.exists() and not (root/'sealed.json').exists()
    pred=offer(root);table(out,pred)
    hashes={'time':datetime.now(timezone.utc).isoformat(),'predictions':sha(out),
        'calibration_session':sha(root/'a/timing.csv'),'forecast_script':sha(Path(__file__)),
        'spec':sha(base/'round2/TRANSFER-CHECK.md')}
    with (root/'sealed.json').open('x',encoding='utf8') as f:json.dump(hashes,f,indent=1)
    print(hashes)
def score(root,out):
    lock=load(root/'sealed.json')
    assert lock['forecast_script']==sha(Path(__file__)) and lock['spec']==sha(base/'round2/TRANSFER-CHECK.md')
    assert lock['predictions']==sha(root/'transfer-predictions.csv')
    assert lock['calibration_session']==sha(root/'a/timing.csv')
    p=offer(root)
    assert [{k:str(z)for k,z in t.items()}for t in p]==list(rows(root/'transfer-predictions.csv'))
    b,_=a.ingest(root,'b')
    scores=defaultdict(list);result=[]
    for t in p:
        m=MODE.index(t['mode']);r=t['r'];q=t['q'];v=t['v']
        y={g:median(vv)for g,vv in a.strategy_time(b,m,r,q,v).items()}
        for k in keys:
            s=100*(y[t[k]]/min(y.values())-1)
            scores[m,v,k].append(s)
    for (m,v,k),z in sorted(scores.items()):
        assert len(z)==68
        result.append(dict(mode=MODE[m],v=v,chooser=k,n=len(z),mean_pct=roundit(mean(z)),
                    median_pct=roundit(median(z)),p95_pct=roundit(pct(z,.95)),worst_pct=roundit(max(z))))
    out.mkdir(exist_ok=True,parents=True)
    table(out/'regret.csv',result)
    for m in modes:
        print(MODE[m],{k:round(mean(scores[m,4,k]),2) for k in keys})
if __name__=='__main__':
    assert __debug__
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['freeze','score']);ap.add_argument('--root',type=Path,default=base/'round2')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if args.stage=='freeze':freeze(args.root)
    else:score(args.root,args.out or args.root/'results')

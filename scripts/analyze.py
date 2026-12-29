"""Verify sealed source references and records. Produce compact tables. Standard library only."""
import csv,hashlib,itertools,json,math,statistics,sys
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median,mean
from run import CONFIG,RUNS,Q,MODES,GS,sha
from forecast import read,predict,stats
R=Path(sys.argv[1] if len(sys.argv)>1 else 'runs')
DEST=Path(sys.argv[2] if len(sys.argv)>2 else 'results')
data=defaultdict(list)
evidence={}
A,B="session-a","session-b"
def get(p): return json.loads(p.read_bytes())
def save(file,rows):
    with (DEST/file).open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def pct(arr,p):
    a=sorted(arr);k=(len(a)-1)*p;i=int(k)
    return a[i] if k==i else a[i]+(a[i+1]-a[i])*(k-i)
def med(a):return median(a)
def rnd(x):return round(x,5)
def manifest(tag):
    root=R/tag
    mn=get(root/'manifest.json');fin=get(root/'complete.json')
    for f,s in fin['files'].items():assert sha(root/f)==s,root/f
    for f,s in mn['sources'].items():
        if f.startswith('.build/'): continue  # the build itself is not distributed
        if f.endswith('forecast.json') or f.endswith('predictions.csv'):
            f=R/Path(f).name
        assert sha(f)==s,f
    cfg=CONFIG[tag]
    assert (mn['seed'],mn['sweeps'],mn['trials'],mn['runs'],mn['queries'])==cfg[1:]
    return mn,fin
def verify(tag):
    root=R/tag
    mn,fin=manifest(tag)
    device=get(root/'device.json')
    suite,seed,ns,nt,rs,qs=CONFIG[tag]
    seen,groups=set(),set()
    # All declared source runs must be disjoint and cover the dense logical range.
    layout=defaultdict(list)
    for z in read(root/'geometry.csv'):
        s,r,logical,phys,n=map(int,z.values())
        if s==999:continue
        layout[s,r].append((logical,phys,n))
    assert set(layout)==set(itertools.product(range(ns),rs))
    for (s,r),lst in layout.items():
        assert len(lst)==r
        seq=[];phys=[]
        for start,x,n in lst:
            assert n>0 and 0<=x<x+n<=32
            seq+=list(range(start,start+n)); phys.append((x,x+n))
        assert seq==list(range(16))
        f=sorted(phys)
        assert all(b<c for (a,b),(c,d) in zip(f,f[1:]))
    pairs=[(g,g) for g in GS]+([(1,8),(2,8),(4,8)] if suite=='control' else [])
    for s,r,q,m,(g,f) in itertools.product(range(ns),rs,qs,MODES,pairs):
        groups.add((s,r,q,m,g,f))
    if suite!='control':
        for s,r,m,g in itertools.product(range(ns),rs,MODES,GS):
            for t in range(nt):seen.add(('copy',s,r,0,m,g,g,t))
        for s,q,m,g in itertools.product(range(ns),qs,MODES,GS):
            for t in range(nt):seen.add(('calc',s,rs[0],q,m,g,g,t))
    for q in groups:
        for t in range(nt):seen.add(('pipe',*q,t))
    total=len(seen);count=0;ids=defaultdict(set);nreg=0
    for z in read(root/'timing.csv'):
        s,r,q,g,f,t,k,m=(
            int(z['sweep']),int(z['runs']),int(z['queries']),int(z['group']),int(z['release_every']),
            int(z['trial']),z['kind'],z['mode'])
        key=(k,s,r,q,m,g,f,t)
        assert key in seen,key
        seen.remove(key)
        assert int(z['id'])==count
        count+=1
        assert int(z['ops'])==(0 if k=='calc' else r*8//g)
        assert int(z['bytes'])==(0 if k=='calc' else 67108864)
        a,b,c=(float(z[j]) for j in ('wall_us','enqueue_us','event_us'))
        assert all(math.isfinite(x) and x>0 for x in (a,b,c)) and a>=b
        if k=='pipe':
            nreg+=1
            ids[(s,r,q,t)].add(int(z['order']))
        data[(tag,k,m,r,q,g,f,s)].append((a,b,c))
    assert count==total and not seen
    assert all(w==set(range(2*len(pairs))) for w in ids.values())
    all_checks=len(groups);nref=0;verified_bytes=0;worst=0
    for z in read(root/'checks.csv'):
        idx=(int(z['sweep']),int(z['runs']),int(z['queries']),z['mode'],int(z['group']),int(z['release_every']))
        assert idx in groups,idx
        groups.remove(idx)
        assert int(z['checked_floats'])==idx[2]*8*16*128
        assert int(z['checked_bytes'])==(67108864 if idx[2]==qs[0] else 0)
        verified_bytes+=int(z['checked_bytes'])
        if int(z['ref_floats']):
            err=float(z['max_abs_error'])
            assert 0<=err<2.e-5
            nref+=int(z['ref_floats']);worst=max(worst,err)
    assert not groups and nref==sum(1536 if q==1 else 3072 for q in qs)
    log=(root/'run.log').read_text(encoding='utf8')
    assert f'OK {count} measurements {all_checks} validations' in log
    tele=list(read(root/'host-gpu.csv'))
    def reads(k):
        return [float(t[k]) for t in tele if t.get(k) and t[k] not in ('N/A','[N/A]','[Not Supported]')]
    evidence[tag]=dict(timing_rows=count,pipeline_rows=nreg,checks=all_checks,reference_scalars=nref,
        checked_bytes=verified_bytes,fp64_worst=worst,telemetry_samples=len(tele),
        temp_max=max(reads("temperature.gpu"),default=None),free_min_mib=min(reads("memory.free"),default=None),
        compiler_binary=mn['sources']['.build/kvbench'],start=mn['utc'],finish=fin['utc'],
        device=device,host=mn["probe"])
    print(tag,count,'samples,',all_checks,'checks')
def samples(tags,m,r,q,g,kind='pipe',fence=None,col=0):
    if kind=='copy':q=0
    if kind=='calc':r=RUNS[0]
    v=[]
    for tag in tags:
        for s in range(CONFIG[tag][2]):
            rows=data[tag,kind,m,r,q,g,fence or g,s]
            assert len(rows)==CONFIG[tag][3]
            v.append(median(x[col] for x in rows))
    return v
def first(d):return min(GS,key=lambda g:d[g])
def summarize():
    pred={(t['mode'],int(t['runs']),int(t['queries'])):t for t in read(R/'predictions.csv')}
    assert len(pred)==192
    panels=[]; breakdown=[];scored=defaultdict(list)
    for m,r,q in itertools.product(MODES,RUNS,Q):
        c=pred[m,r,q]
        vectors={g:samples((A,B),m,r,q,g) for g in GS}
        sessions={'a':{g:med(v[:6]) for g,v in vectors.items()},'b':{g:med(v[6:]) for g,v in vectors.items()},
                  'pooled':{g:med(v) for g,v in vectors.items()}}
        vals=sessions['pooled'];best=first(vals);runner=sorted(GS,key=lambda g:vals[g])[1]
        ratio=vals[runner]/vals[best]
        votes=min(sum(a<b for a,b in zip(vectors[best],vectors[g])) for g in GS if g!=best)
        a,b=[first(sessions[t]) for t in ('a','b')]
        decisive=(a==b==best and votes>=10 and ratio>=1.03)
        row=dict(mode=m,runs=r,queries=q,split=c['split'],best=best,runner_up=runner,
                 decisive=int(decisive),margin_pct=rnd((ratio-1)*100),wins_min=votes,
                 a_best=a,b_best=b,vs_bulk_saved_pct=rnd(100*(1-vals[best]/vals[8])),
                 vs_layer_saved_pct=rnd(100*(1-vals[best]/vals[1])),
                 model_choice=int(c['pipeline']),lookup_choice=int(c['lookup']),
                 model_regret_pct=rnd(100*(vals[int(c['pipeline'])]/vals[best]-1)))
        for g,limit in vectors.items():
            r0=dict(mode=m,runs=r,queries=q,group=g)
            r0.update({f'sweep_{i+1}_us':rnd(t) for i,t in enumerate(limit)});breakdown.append(r0)
            row.update({f'g{g}_us':rnd(vals[g]),f'a{g}_us':rnd(sessions['a'][g]),
                    f'b{g}_us':rnd(sessions['b'][g]),f'event{g}_us':rnd(med(samples((A,B),m,r,q,g,col=2))),
                    f'enqueue{g}_us':rnd(med(samples((A,B),m,r,q,g,col=1))),
                    f'copy{g}_us':rnd(med(samples((A,B),m,r,q,g,'copy'))),
                    f'calc{g}_us':rnd(med(samples((A,B),m,r,q,g,'calc')))})
        panels.append(row)
        if c['split']=='holdout':
            policies={f'g{x}':x for x in GS}
            policies.update({k:int(c[k]) for k in ['fixed','threshold','nearest','lookup','pipeline']})
            for s,d in sessions.items():
                for name,g in policies.items():
                    scored[(m,s,name)].append(100*(d[g]/min(d.values())-1))
    save('map.csv',panels);save('sweeps.csv',breakdown)
    summary=[]
    for (m,s,k),v in scored.items():
        assert len(v)==68
        summary.append(dict(mode=m,session=s,method=k,n=len(v),mean_pct=rnd(mean(v)),
                     median_pct=rnd(med(v)),p95_pct=rnd(pct(v,.95)),worst_pct=rnd(max(v)),
                     within3=sum(x<=3 for x in v),within5=sum(x<=5 for x in v)))
    save('regret.csv',summary)
    for mode in MODES:
        w=[t for t in panels if t['mode']==mode]
        print(mode,'winner and clear',Counter(t['best'] for t in w),Counter(t['best'] for t in w if t['decisive']))
        print('Held-out mean/p95 choice losses %',[(r['method'],r['mean_pct'],r['p95_pct']) for r in summary if r['session']=='pooled' and r['mode']==mode])
    return panels,summary

def barrier():
    tag='barrier';rows=[]
    for m,r,q,g in itertools.product(MODES,CONFIG[tag][4],CONFIG[tag][5],GS):
        v=samples([tag],m,r,q,g);w=samples([tag],m,r,q,g,fence=8)
        diffs=[100*(1-x/y) for x,y in zip(v,w)]
        rows.append(dict(mode=m,runs=r,queries=q,group=g,early_us=rnd(med(v)),delayed_us=rnd(med(w)),
                 saved_pct=rnd(100*(1-med(v)/med(w))),wins=sum(x<y for x,y in zip(v,w)),
                 min_paired_pct=rnd(min(diffs)),max_paired_pct=rnd(max(diffs)),self_control=int(g==8)))
    save("barrier.csv",rows)
    return rows
def main():
    assert __debug__
    DEST.mkdir(parents=True,exist_ok=True)
    fc=get(R/'forecast.json')
    for f,h in fc['inputs'].items():assert sha(f)==h,f
    assert sha(R/'predictions.csv')==fc['predictions']
    assert sha(R/'calibration/timing.csv')==fc['calibration']
    stored=list(read(R/'predictions.csv'));rebuilt=predict(stats(R))
    assert len(stored)==len(rebuilt)
    for old,new in zip(stored,rebuilt):
        for k,v in new.items():assert str(v)==old[k],(k,v,old[k])
    print("Forecast reproduced from calibration",fc['predictions'])
    for tag in ('calibration',A,B,'barrier'):verify(tag)
    assert evidence['calibration']['finish']<fc['utc']<evidence[A]['start']<evidence[A]['finish']<evidence[B]['start']<evidence[B]['finish']<evidence['barrier']['start']
    full=get(R/'reference.json')
    assert full['elements']==2097152 and full['max_abs']<2.e-5
    assert all(v['compiler_binary']==full['binary_sha256'] for v in evidence.values())
    panels,goals=summarize()
    controls=barrier()
    doc=dict(samples=sum(d['timing_rows'] for d in evidence.values()),
        checks=sum(d['checks'] for d in evidence.values()),score_cells=len(panels),
        trial_cells_held_out=136,reference=full,predictions=fc,session=evidence)
    (DEST/'verified.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(doc['samples'],'total measurements and',doc['checks'],'validations OK')
if __name__=='__main__':main()

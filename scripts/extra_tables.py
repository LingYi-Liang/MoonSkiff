"""Post-hoc tables. Never used in predictions or the main stability labels."""
from collections import defaultdict, Counter
from statistics import mean,median
from pathlib import Path
from itertools import product
from analyze import sha,read,rnd,save,get,first,pct,R,DEST,MODES,GS
from forecast import stats,interp
names=['layer','delay2','pair_split','pair','wait_all','bulk']
desc=[(1,1,8),(1,2,8),(2,2,8),(2,2,4),(1,8,8),(8,8,1)]
def follow():
    d=R/'followup'
    end=get(d/'complete.json')
    m=get(d/'manifest.json')
    for f,h in m['sources'].items():
        if not f.startswith('.build/'):assert sha(f)==h
    for f,h in end['files'].items():assert sha(d/f)==h
    assert 'OK 8640 measurements 960 validations' in (d/'run.log').read_text(encoding='utf8')
    expected=set(product(range(8),(1,16),(1,8,12,24,32),MODES,names))
    def extract(t): return (int(t['sweep']),int(t['runs']),int(t['queries']),t['mode'],t['variant'])
    tests=expected.copy()
    for t in read(d/'checks.csv'):
        s,r,q,mode,v=k=extract(t)
        tests.remove(k)
        assert int(t['checked_floats'])==16384*q and int(t['checked_bytes'])==(67108864 if q==1 else 0)
        assert float(t['max_abs_error'])<2e-5
    assert not tests
    pending={(k,t)for k in expected for t in range(9)}
    vals=defaultdict(list)
    for i,t in enumerate(read(d/'ablation.csv')):
        k=extract(t);s,r,q,mode,v=k;trial=int(t['trial'])
        pending.remove((k,trial));assert i==int(t['id'])
        p,f,c=desc[names.index(v)]
        assert (int(t['pack']),int(t['release_every']),int(t['ops']),int(t['bytes']))==(p,f,r*c,67108864)
        for u in ['wall_us','event_us','enqueue_us']:
            val=float(t[u]);assert 0<val<float('inf')
            vals[mode,r,q,v,s,u].append(val)
    assert not pending
    out=[]
    for mode,r,q in product(MODES,(1,16),(1,8,12,24,32)):
        row=dict(mode=mode,runs=r,queries=q)
        for u in ['wall_us','event_us','enqueue_us']:
            samples={v:[median(vals[mode,r,q,v,s,u])for s in range(8)] for v in names}
            row.update({f'{v}_{u}':rnd(median(a))for v,a in samples.items()})
            if u!='wall_us':continue
            for prefix,before,after in [('pair_vs_layer','layer','pair'),('delay','layer','delay2'),
                       ('repack','delay2','pair_split'),('merge','pair_split','pair'),('early','wait_all','layer')]:
                a,b=samples[before],samples[after]
                row[prefix+'_save_pct']=rnd((1-median(b)/median(a))*100)
                row[prefix+'_wins']=sum(t<s for s,t in zip(a,b))
        out.append(row)
    save('followup.csv',out)
    return out
def sensitivity():
    # All 3x3 subgrids containing both axis endpoints in calibration.
    # No hyperparameter search on the final predictions, report all ten grids.
    cal=stats(R)
    panel=list(read(DEST/'map.csv'))
    out=[]
    for mode in MODES:
        held=[e for e in panel if e['mode']==mode and e['split']=='holdout']
        for rmid,qmid in product((4,8),(4,8,16,32,64)):
            rgrid=(1,rmid,16);qgrid=(1,qmid,96)
            losses=[]
            for e in held:
                r,q=int(e['runs']),int(e['queries'])
                cost={g:interp(q,qgrid,lambda qq:interp(r,rgrid,lambda rr:cal[mode,'pipe',rr,qq,g]))
                       for g in GS}
                actual={g:float(e[f'g{g}_us']) for g in GS}
                losses.append(100*(actual[first(cost)]/min(actual.values())-1))
            assert len(losses)==68
            out.append(dict(mode=mode,r_mid=rmid,q_mid=qmid,mean_pct=rnd(mean(losses)),
                median_pct=rnd(median(losses)),p95_pct=rnd(pct(losses,.95)),max_pct=rnd(max(losses))))
    save('sensitivity.csv',out)
    return out
if __name__=='__main__':
    assert __debug__
    small=sensitivity()
    for mode in MODES:
        v=[r['mean_pct'] for r in small if r['mode']==mode]
        print(mode,'3x3 loss range and median',min(v),max(v),median(v))
    for row in follow():
        if row["runs"]==16:
            print(row['mode'],row['queries'],[round(row[t+'_wall_us']) for t in names],
                'merge',row["merge_save_pct"],row["merge_wins"],'delay',row["delay_save_pct"])

"""Offline audit, summary & compact phase maps. stdlib only, Python 3.11+."""
from collections import defaultdict,Counter
from statistics import median
from pathlib import Path
from itertools import product,combinations
import argparse,hashlib,csv,math,json

base=Path(__file__).resolve().parents[1]
gx=(1,2,4,8)
vs=tuple(range(5))
modes=(0,1)
rs=(1,2,3,4,6,8,12,16)
qs=(1,2,4,6,8,12,16,24,32,48,64,96)
MODE=('eager','graph')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):return json.loads(path.read_bytes())
def rows(path):
    with path.open('r',encoding='utf-8',newline='')as f:yield from csv.DictReader(f)
def table(path,x):
    with path.open('w',encoding='utf-8',newline='')as f:
        w=csv.DictWriter(f,list(x[0]))
        w.writeheader();w.writerows(x)
def geo(path):
    out=defaultdict(list)
    for x in rows(path):
        s,r,a,b,n=map(int,x.values())
        if s!=999:out[s,r].append((a,b,n))
    for (s,r),v in out.items():
        assert len(v)==r
        assert [j for i,k,n in v for j in range(i,i+n)]==list(range(16))
        intervals=sorted((k,k+n)for i,k,n in v)
        assert all(0<=a<b<=32 for a,b in intervals)
        assert all(b<c for (a,b),(c,d) in zip(intervals,intervals[1:]))
    return dict(out)

def ingest(root,tag,partial=False):
    p=root/tag
    m=load(p/'manifest.json')
    assert m['tag']==tag
    if not partial:
        end=load(p/'done.json')
        for t,d in end['files'].items():assert sha(p/t)==d,(tag,t)
    for f,d in m['source'].items():
        if not f.startswith('.build/'):assert sha(base/f)==d,f
    assert sha(root/'reference.json')==m['fp64']
    ref=load(root/'reference.json')
    assert len(ref['versions'])==5 and ref['scalars_per_version']==2097152
    mx=max(a['fp64_abs_max'] for a in ref['versions'])
    assert mx<ref['atol'] and ref['atol']==2e-5
    assert ref['versions'][0]['sha256']==load(base/'runs/reference.json')['output_sha256']
    n,t,X,Y=m['sweeps'],m['trials'],m['r'],m['q']
    main=tag in ('a','b')
    if main:
        assert n==6 and t==7 and X==list(rs) and Y==list(qs)
        assert m['seed']=={'a':40903,'b':83077}[tag]
    else:
        assert m['plan']==sha(root/'confirm-plan.json')
        cm=load(root/'confirm-plan.json')
        assert [cm[z] for z in ('sweeps','trials','r','q','seed','order_seed')]==[n,t,X,Y,m['seed'],m['order_seed']]
    geom=geo(p/'geometry.csv')
    assert set(geom)==set(product(range(n),X))
    if main:assert geom==geo(base/'runs'/('session-'+tag)/'geometry.csv')
    checks=set(product(range(n),X,Y,vs,gx,modes))
    total_checks=len(checks);nbytes=0;maxdiff=0.
    for x in rows(p/'checks.csv'):
        a=tuple(int(x[k])for k in ('sweep','r','q','v','g','graph'))
        checks.remove(a)
        assert int(x['outputs'])==a[2]*8*16*128
        assert int(x['checked_bytes'])==(67108864 if a[2]==1 else 0)
        nbytes+=int(x['checked_bytes'])
        if a[-2:]==(1,0):
            err=float(x['max_abs_v0']);assert 0<=err<1e-5
            maxdiff=max(maxdiff,err)
        else:assert x['max_abs_v0']==''
    assert not checks
    expect=set(('pipe',r,q,v,g,gr)for r,q,v,g,gr in product(X,Y,vs,gx,modes))
    if main:
        expect.update(('copy',r,0,-1,g,gr) for r,g,gr in product(X,gx,modes))
        expect.update(('calc',1,q,v,g,gr) for q,v,g,gr in product(Y,vs,gx,modes))
    time=defaultdict(list)
    trial_masks=defaultdict(int);pos_masks=defaultdict(int)
    count=0
    for x in rows(p/'timing.csv'):
        assert int(x['id'])==count
        count+=1
        s,r,q,v,g,gr,j,ix=(int(x[k])for k in ('sweep','r','q','v','g','graph','trial','position'))
        kind=x['kind']; key=(kind,r,q,v,g,gr)
        assert key in expect and 0<=s<n and 0<=j<t
        k=key,s
        assert not trial_masks[k]&(1<<j)
        trial_masks[k]|=1<<j
        pk=(s,r,q,kind,g if kind=='calc' else 0,j)
        size=dict(pipe=40,calc=10,copy=8)[kind]
        assert 0<=ix<size and pos_masks[pk]&(1<<ix)==0
        pos_masks[pk]|=1<<ix
        assert int(x['bytes'])==(0 if kind=='calc' else 67108864)
        assert int(x['ops'])==(0 if kind=='calc' else 8*r//g)
        a,b,c=(float(x[j])for j in ('wall_us','event_us','submit_us'))
        assert all(math.isfinite(k) and k>0 for k in (a,b,c))and a>=c
        time[k].append((a,b,c))
    assert count==len(expect)*n*t
    assert all(mask==(1<<t)-1 for mask in trial_masks.values())
    assert len(time)==len(expect)*n
    assert all(mask==(1<<dict(pipe=40,calc=10,copy=8)[pk[3]])-1 for pk,mask in pos_masks.items())
    if not partial:
        assert f'PASS samples={count} checks={total_checks}' in (p/'log.txt').read_text(encoding='utf8')
    # Preserve order by process ID, then sweep. Use a median across paired trials.
    med={key:tuple(tuple(median(v) for v in zip(*time[key,s])) for s in range(n))for key in expect}
    out=dict(records=count,checks=total_checks,joint=n*t*len(X)*len(Y)*40,
             bytes_compared=nbytes,max_error_vs_v0=maxdiff,max_error_vs_fp64=mx,
             binary=m['source']['.build/r2-sweep'],seed=m['seed'])
    return med,out

def join(a,b):
    assert a.keys()==b.keys()
    return {k:a[k]+b[k]for k in a}

def vector(d,k,r,q,v,g,gr,col=0):
    return [z[col]for z in d[k,r,q,v,g,gr]]

def evidence(x,y,single=False):
    # y faster than x? Ratio positive in y's favor.
    n=len(x);a,b=median(x),median(y)
    assert n==len(y)
    wins=sum(i>j for i,j in zip(x,y))
    consistent=single or all(median(x[t:t+n//2])>median(y[t:t+n//2]) for t in [0,n//2])
    return a/b,wins,a/b>=1.03 and wins>=math.ceil(n*5/6)and consistent

def rank(arms,single=False):
    overall={g:median(t)for g,t in arms.items()}
    a,b=sorted(arms,key=overall.get)[:2]
    wins=[evidence(arms[x],arms[a],single)for x in arms if x!=a]
    return a,b,all(x[2] for x in wins),min(x[1]for x in wins),overall

def roundit(x):return round(x,5)
def pct(seq,p):
    a=sorted(seq)
    i=(len(a)-1)*p
    lo,hi=math.floor(i),math.ceil(i)
    return a[lo]+(a[hi]-a[lo])*(i-lo)
def strategy_time(d,gr,r,q,v,col=0):
    return {g:vector(d,'pipe',r,q,v,g,gr,col)for g in gx}

def make_maps(d,X=rs,Y=qs,single=False):
    cells=[];index={}
    for gr,r,q,v in product(modes,X,Y,vs):
        y=strategy_time(d,gr,r,q,v)
        a,b,ok,w,overall=rank(y,single)
        first=rank({k:z[:len(z)//2]for k,z in y.items()},True)[0]
        second=rank({k:z[len(z)//2:]for k,z in y.items()},True)[0]
        e1,e2,eok,_,_=rank(strategy_time(d,gr,r,q,v,1),single)
        row=dict(mode=MODE[gr],r=r,q=q,v=v,best=a,runner=b,clear=int(ok),wins_min=w,
                 second_gap_pct=roundit(100*(overall[b]/overall[a]-1)),
                 first_half=first,second_half=second,event_best=e1,event_clear=int(eok),
                 fixed1_regret_pct=roundit(100*(overall[1]/overall[a]-1)))
        for g in gx:
            row[f'g{g}_us']=roundit(overall[g])
            row[f'event{g}_us']=roundit(median(vector(d,'pipe',r,q,v,g,gr,1)))
            row[f'host{g}_us']=roundit(median(vector(d,'pipe',r,q,v,g,gr,2)))
        cells.append(row);index[gr,r,q,v]=row
    return cells,index

def compute(d):
    costs=[];ix={}
    for gr,q,g in product(modes,qs,gx):
        row=dict(mode=MODE[gr],q=q,g=g)
        y={v:vector(d,'calc',1,q,v,g,gr,1) for v in vs}
        for v in vs:
            row[f'v{v}_event_us']=roundit(median(y[v]))
            row[f'v{v}_wall_us']=roundit(median(vector(d,'calc',1,q,v,g,gr)))
            sp,win,ok=evidence(y[0],y[v])
            row[f'v{v}_gain']=roundit(sp);row[f'v{v}_clear_gain']=int(ok)
        costs.append(row);ix[gr,q,g]=row
    return costs,ix

pairs=[(0,1),(0,2),(0,3),(0,4),(1,2),(2,3),(3,4)]
def reversals(d,idx):
    stats=[];diffs=[]
    for gr,(i,j) in product(modes,pairs):
        totals=Counter()
        for r,q in product(rs,qs):
            a=idx[gr,r,q,i]
            b=idx[gr,r,q,j]
            v,w=a['best'],b['best']
            old=strategy_time(d,gr,r,q,i)
            new=strategy_time(d,gr,r,q,j)
            ratio,sw,fast=evidence(vector(d,'calc',1,q,i,1,gr,1),vector(d,'calc',1,q,j,1,gr,1))
            strict=a['clear'] and b['clear'] and v!=w
            moved=[]
            for x,y in combinations(gx,2):
                if evidence(old[y],old[x])[2] and evidence(new[x],new[y])[2]:
                    moved.append(f'{x}>{y}')
                elif evidence(old[x],old[y])[2] and evidence(new[y],new[x])[2]:
                    moved.append(f'{y}>{x}')
            totals['nominal']+=v!=w
            totals['strict']+=int(strict)
            totals['strict_faster']+=strict and fast
            totals['pair_faster_cells']+=bool(moved) and fast
            totals['fast']+=int(fast)
            if v!=w or moved:
                diffs.append(dict(mode=MODE[gr],v_from=i,v_to=j,r=r,q=q,old_g=v,new_g=w,
                    speed_g1=roundit(ratio),speed_clear=int(fast),old_clear=a['clear'],new_clear=b['clear'],
                    strict=int(strict),strict_faster=int(strict and fast),
                    old_loss_if_new_g_pct=roundit(100*(median(old[w])/median(old[v])-1)),
                    new_loss_if_old_g_pct=roundit(100*(median(new[v])/median(new[w])-1)),
                    reversed_pairs=' '.join(moved)))
        stats.append(dict(mode=MODE[gr],v_from=i,v_to=j,**totals))
    return stats,diffs

def phase_text(idx):
    lines=['R = source runs per layer group. Q = query rows. Digit = best group width.',
           "An asterisk indicates a clear four-way winner. Dot = inconclusive. Same sample grid for all versions."]
    for gr in modes:
        lines+=['',MODE[gr].upper(),'Q     '+' | '.join(f'V{v}'.center(23)for v in vs),
                'R ->  '+' | '.join(' '.join(f'{x:2d}' for x in rs)for v in vs)]
        for q in reversed(qs):
            def mark(v,r):
                t=idx[gr,r,q,v];return str(t['best'])+('*'if t['clear']else'.')
            lines.append(f'{q:2d}    '+' | '.join(' '.join(mark(v,r)for r in rs)for v in vs))
    return '\n'.join(lines)+'\n'
def render(idx,path):
    # Numeric cells remain readable without relying on colour. No interpolation.
    c={1:('#12675f','#daeee7'),2:('#2e60a2','#deeaf9'),4:('#a24b11','#fae5da'),8:('#754487','#f1e7f6')}
    z=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1360 944" width="1360" height="944">',
       '<rect width="100%" height="100%" fill="#f8fafb"/><g font-family="Segoe UI, Microsoft YaHei, sans-serif" text-anchor="middle">']
    def text(x,y,s,size=14,col='#16343b',w=500):
        z.append(f'<text x="{x}" y="{y}" fill="{col}" font-weight="{w}" font-size="{size}">{s}</text>')
    text(680,35,'RTX 5070 Ti · 相同 64 MiB 回载，换 GQA 内核后哪种分组最快？',24,w=700)
    text(680,64,'横轴 R 为每组主机连续段数，纵轴 Q 为查询行。格内数字为一组放行的层数 G。深色达标，浅色仅为名义最快。',15)
    for gr in modes:
        top=95+gr*403
        text(84,top+5,'Eager' if not gr else 'Graph',17,w=700)
        text(62,top+30,'Q',14,w=700);text(89,top+30,'R →',13)
        for v,label in enumerate(('V0 原核','V1 双头','V2 双头 × 两行','V3 MMA 八行','V4 共享页')):
            x0=121+v*247
            text(x0+114,top+6,label,16,w=700)
            for ix,r in enumerate(rs):text(x0+14+29*ix,top+30,r,13)
            for iy,q in enumerate(reversed(qs)):
                y=top+40+iy*26
                if v==0:text(65,y+16,q,14,w=700)
                for ix,r in enumerate(rs):
                    t=idx[gr,r,q,v];g=t['best'];clear=t['clear'];x=x0+29*ix
                    a,b=c[g];f=a if clear else b
                    z.append(f'<rect x="{x}" y="{y}" width="26" height="23" rx="4" fill="{f}"/>')
                    text(x+13,y+16,g,14,'white' if clear else a,650)
            count=sum(idx[gr,r,q,v]['clear']for r,q in product(rs,qs))
            text(x0+114,top+373,f'{count} / 96 格达标',13)
    text(680,911,'同一时段复跑 V0。每格每方案 2 个进程 × 6 轮 × 7 次。判据为两进程首选一致、次优至少慢 3%、相对每个对手至少赢 10 轮。',14)
    text(680,934,'WSL2 · CUDA 13 · 固定前缀 2048 token · BF16 输入，FP32 输出 · 主机同步墙钟 · 不包含主机预打包、建图或服务调度',13)
    path.write_text(''.join(z)+'</g></svg>\n',encoding='utf8')

def main():
    if not __debug__:raise RuntimeError('Assertions disabled')
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=base/'round2')
    ap.add_argument('--out',type=Path,default=None)
    args=ap.parse_args();out=args.out or args.root/'results';out.mkdir(parents=True,exist_ok=True)
    a,ma=ingest(args.root,'a')
    b,mb=ingest(args.root,'b')
    assert ma['binary']==mb['binary']
    d=join(a,b)
    cells,idx=make_maps(d)
    co,ci=compute(d)
    table(out/'phase.csv',cells);table(out/'kernel.csv',co)
    (out/'phase.txt').write_text(phase_text(idx),encoding='utf8')
    render(idx,out/'phase.svg')
    delta,flips=reversals(d,idx)
    table(out/'changes.csv',delta)
    if flips:table(out/'switches.csv',flips)
    copyrows=[dict(mode=MODE[m],r=r,g=g,
          wall_us=roundit(median(vector(d,'copy',r,0,-1,g,m))),
          event_us=roundit(median(vector(d,'copy',r,0,-1,g,m,1)))) for m,r,g in product(modes,rs,gx)]
    table(out/'copy.csv',copyrows)
    summary=dict(process_a=ma,process_b=mb,nominal_and_clear={})
    for m,v in product(MODE,vs):
        chosen=[r for r in cells if r['mode']==m and r['v']==v]
        assert len(chosen)==96
        summary['nominal_and_clear'][m+str(v)]=[dict(Counter(t['best']for t in chosen)),
               dict(Counter(t['best']for t in chosen if t['clear']))]
    (out/'verified.json').write_text(json.dumps(summary,indent=1)+'\n',encoding='utf8')
    print('Checks and data verified',ma['records']+mb['records'],'timings,',ma['checks']+mb['checks'],'checks')
    for t in delta:print(*t.values())
    if (args.root/'confirm'/'done.json').exists():
        verify_confirm(args.root,out,d,idx,ma)

def verify_confirm(root,out,d,idx,ma):
    u,mc=ingest(root,'confirm')
    assert mc['binary']==ma['binary']
    plan=load(root/'confirm-plan.json')
    X,Y=plan['r'],plan['q']; al,sub=make_maps(u,X,Y,True)
    table(out/'confirm_cells.csv',al)
    out_rows=[]
    for gr,(i,j) in product(modes,pairs):
        for r,q in product(X,Y):
            a=idx[gr,r,q,i];b=idx[gr,r,q,j]
            ca=sub[gr,r,q,i];cb=sub[gr,r,q,j]
            ok0=a['best']!=b['best'] and a['clear'] and b['clear']
            speed=evidence(vector(d,'calc',1,q,i,1,gr,1),vector(d,'calc',1,q,j,1,gr,1))[2]
            ok=(ca['clear'] and cb['clear'] and
                (a['best'],b['best'])==(ca['best'],cb['best']))
            if ok0:
                out_rows.append(dict(mode=MODE[gr],r=r,q=q,v_from=i,v_to=j,
                               comparison='all',old=a['best'],new=b['best'],isolated_gain=int(speed),replicated=int(ok)))
            for x,y in combinations(gx,2):
                for p,w in [(x,y),(y,x)]:
                    def wins(obs,v,a,b,single):return evidence(vector(obs,'pipe',r,q,v,b,gr),
                                                vector(obs,'pipe',r,q,v,a,gr),single)[2]
                    if wins(d,i,p,w,False) and wins(d,j,w,p,False):
                        rep=wins(u,i,p,w,True)and wins(u,j,w,p,True)
                        out_rows.append(dict(mode=MODE[gr],r=r,q=q,v_from=i,v_to=j,
                                comparison='pair',old=p,new=w,isolated_gain=int(speed),replicated=int(rep)))
    if out_rows:table(out/'confirm_switches.csv',out_rows)
    tip=[x for x in out_rows if x['v_from']==0 and x['v_to']==4 and x['isolated_gain']]
    print('Confirmation',mc['records'],mc['checks'],Counter((x['comparison'],x['replicated'])for x in tip))
if __name__=='__main__':main()

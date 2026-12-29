"""Post hoc review. Run from the repo root with Python 3.12, no GPU needed.
The rule FAMILY was chosen after inspecting the published map. Cutoffs use
only A calibration cells. Existing B shapes are NOT a new blind evaluation.
All per-shape losses assume free choice between already packed layouts.
"""
from pathlib import Path
import sys
from collections import Counter
from itertools import product
from statistics import median,mean
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"round2"))
import analyze as a
import transfer as b

root=a.base/'round2'
def main():
    assert __debug__
    A=b.calibration(root)
    B,_=a.ingest(root,'b')
    plans=b.offer(root)
    frozen=list(a.rows(root/'transfer-predictions.csv'))
    assert [{k:str(v) for k,v in r.items()}for r in plans]==frozen
    maps={(x['mode'],int(x['r']),int(x['q']),int(x['v'])):x for x in a.rows(root/'results/phase.csv')}
    assert len(maps)==960
    p=[(x,maps[m,r,q,4])for (m,r,q,v),x in maps.items() if v==0]
    print('old_clear,new_clear,nominal_switch -> count',Counter((x['clear'],y['clear'],x['best']!=y['best'])for x,y in p))
    print('V4 top gap <3%, disagreement across processes',sum(float(y['second_gap_pct'])<3 for x,y in p),
        sum(y['first_half']!=y['second_half']for x,y in p))
    print('Q1 V1/V2 duplicate GPU path, differing winners',sum(maps[m,r,1,1]['best']!=maps[m,r,1,2]['best'] for m,r in product(a.MODE,a.rs)),'/ 16')
    for mm,mode in enumerate(a.MODE):
        for v in a.vs:
            train=[(r,q,{g:A['pipe',mm,v,r,q,g]for g in a.gx})for r,q in product(b.RS,b.QS)]
            chosen=[t for t in plans if t['mode']==mode and t['v']==v]
            assert len(chosen)==68
            y=[{g:median(a.vector(B,'pipe',t['r'],t['q'],v,g,mm)) for g in a.gx} for t in chosen]
            fixed=min(a.gx,key=lambda g:mean(z[g]for _,_,z in train))
            best_on_B=min(a.gx,key=lambda g:mean(z[g]for z in y))
            print(mode,v,'static chosen on A, best fixed on B',fixed,best_on_B)
            if v!=4:continue
            cut=min([0,*b.RS],key=lambda r0:mean(z[1 if r<=r0 else 2] for r,q,z in train))
            print('G1 if R <=',cut,'else G2')
            oracle=[min(z.values()) for z in y]
            vals={'static':[z[fixed] for z in y],
                  'R_rule':[z[1 if t['r']<=cut else 2]for t,z in zip(chosen,y)],
                  **{k:[z[t[k]]for z,t in zip(y,chosen)]for k in ('old_lookup','kernel_formula','kernel_lookup')},
                  'oracle':oracle}
            print('method, mean us, mean regret %, P95 regret %, mean us above oracle')
            for k,vv in vals.items():
                regret=[100*(u/x-1)for u,x in zip(vv,oracle)]
                print(k,*(round(x,5)for x in (mean(vv),mean(regret),a.pct(regret,.95),mean(vv)-mean(oracle))))
            print('post hoc check on fixed confirm shapes, no new test set')
            sub=[z for z in a.rows(root/'results/confirm_cells.csv') if z['mode']==mode and z['v']=='4']
            def look(r,q):
                return min(a.gx,key=lambda g:b.interpolate(q,b.QS,lambda y:
                        b.interpolate(r,b.RS,lambda x:A['pipe',mm,4,x,y,g])))
            for label,fn in [('R_rule',lambda r,q:1 if r<=cut else 2),('kernel_lookup',look)]:
                rg=[100*(float(z[f"g{fn(int(z['r']),int(z['q']))}_us"])/min(float(z[f'g{g}_us'])for g in a.gx)-1)for z in sub]
                print(mode,label,len(rg),round(mean(rg),5))
if __name__=='__main__':main()

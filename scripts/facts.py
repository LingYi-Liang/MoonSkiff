"""Recalculate the headline contrasts and calibration work from source records."""
from pathlib import Path
from statistics import median
from collections import defaultdict
from itertools import product
import sys,json,csv
from forecast import read
root=Path(sys.argv[1] if len(sys.argv)>1 else 'runs')
out=Path(sys.argv[2] if len(sys.argv)>2 else 'results')
main=list(read(out/'map.csv'))
br=list(read(out/'barrier.csv'))
extra=list(read(out/'followup.csv'))
obs=defaultdict(list)
for t in ('session-a','session-b'):
    for z in read(root/t/'timing.csv'):
        if z['kind']=='calc':continue
        obs[z['mode'],int(z['runs']),z['kind'],int(z['queries']),t,int(z['sweep']),int(z['group'])].append(float(z['wall_us']))
cost=defaultdict(float)
for t in read(root/'calibration/timing.csv'):
    cost[t['mode']+'_'+t['kind']]+=float(t['wall_us'])/1e6
results={'calibration_measured_intervals_s':{k:round(v,5)for k,v in cost.items()}}
for m in ('eager','graph'):
    x=[z for z in main if z['mode']==m]
    copy_win=[]
    for r in sorted({int(z['runs']) for z in x}):
        a=[z for z in x if int(z['runs'])==r]
        assert len(set(z['copy8_us'] for z in a))==len(set(z['copy1_us'] for z in a))==1
        if float(a[0]['copy8_us'])<float(a[0]['copy1_us']):copy_win.append(r)
    z=next(u for u in x if u['queries']=='32' and u['runs']=='16')
    def wins(k,g,h):
        return sum(median(obs[m,16,k,0 if k=='copy' else 32,t,s,g])<
                   median(obs[m,16,k,0 if k=='copy' else 32,t,s,h])
                   for t,s in product(('session-a','session-b'),range(6)))
    results[m]=dict(copy8_faster_than_1_run_counts=copy_win,
        g1_faster_g8_cells=sum(float(t['g1_us'])<float(t['g8_us'])for t in x),
        disagree_across_processes=sum(t['a_best']!=t['b_best'] for t in x),
        high_q_g1_best=sum(int(t['queries'])>=32 and int(t['best'])==1 for t in x),
        high_q_g1_decisive=sum(int(t['queries'])>=32 and int(t['best'])==1 and int(t['decisive'])for t in x),
        r16_q32={'copy8_time_saved_vs1_pct':round(100*(1-float(z['copy8_us'])/float(z['copy1_us'])),5),
                 'pipe1_time_saved_vs8_pct':z['vs_bulk_saved_pct'],'copy8_wins_vs1':wins('copy',8,1),
                 'pipe1_wins_vs8':wins('pipe',1,8),'pipe1_wins_vs2':wins('pipe',1,2)},
        largest_sampled_g1_early_saving_q={r:int(max([t for t in br if t['mode']==m and int(t['runs'])==r and t['group']=='1'],
            key=lambda z:float(z['saved_pct']))['queries'])for r in (1,8,16)})
vals=[float(z['merge_save_pct']) for z in extra if z['runs']=='16']
results['supplemental_merge_r16_min_max_pct']=[min(vals),max(vals)]
tele=[z for path in [root/name/'host-gpu.csv' for name in ('calibration','session-a','session-b','barrier','followup')] for z in read(path)]
results['gpu_probes']=len(tele)
results['max_system_gpu_temp']=max(float(z['temperature.gpu']) for z in tele)
results['min_system_free_MiB']=min(float(z['memory.free']) for z in tele)
text=json.dumps(results,ensure_ascii=False,indent=2)
(out/'facts.json').write_text(text+'\n',encoding='utf8')
print(text)

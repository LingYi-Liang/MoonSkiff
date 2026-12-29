"""Run the paired benchmark without modifying Round 1 or any previous run."""
import sys,os,datetime,hashlib,json,subprocess,csv,threading,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'scripts'))
from run import smi,FIELDS,utc,sha,CONFIG
EVIDENCE=['src/gqa.cuh','src/kvbench.cu','round2/PROTOCOL.md','round2/grouped.cuh','round2/tiled.cuh',
          'round2/shared.cuh','round2/sweep.cu','round2/probe.cu','round2/launch.py',
          'round2/build.sh','round2/reference.py','scripts/run.py','.build/r2-sweep']
def telemetry(d,stop):
    hot=0
    with (d/'gpu.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['utc',*FIELDS.split(',')])
        while not stop.is_set():
            try:
                z=smi()
                w.writerow([utc(),*z]);f.flush()
                hot=(hot+1 if float(z[9])>80 or float(z[4])<1100 else 0)
                if hot>=3:(d/'STOP').touch()
            except Exception as e:print('telemetry gap',str(e)[:80],flush=True)
            stop.wait(1.5)
def main(name,root):
    root=Path(root)
    if name in ('a','b'):
        _,seed,n,t,r,q=CONFIG['session-'+name]
        mode='full'; rng={'a':87041,'b':24598}[name]
    else:
        s=json.loads((root/'confirm-plan.json').read_bytes())
        seed,n,t,r,q,rng=(s[k] for k in ['seed','sweeps','trials','r','q','order_seed'])
        mode='joint'
    assert not root.is_absolute() and '..' not in root.parts
    a=root/name
    if a.exists():raise FileExistsError(a)
    device=smi()
    assert float(device[4])>=2048 and float(device[9])<78,device
    ref=json.loads((root/'reference.json').read_bytes())
    assert len(ref['versions'])==5 and max(x['fp64_abs_max']for x in ref['versions'])<ref['atol']
    base=json.loads(Path('runs/session-a/manifest.json').read_bytes())
    assert all(sha(f)==base['sources'][f]for f in EVIDENCE[:2])
    cmd=['env','CUDA_VISIBLE_DEVICES=0','OMP_NUM_THREADS=1','.build/r2-sweep',a.as_posix(),
        str(seed),str(n),str(t),','.join(map(str,r)),','.join(map(str,q)),mode,str(rng)]
    if os.name=='nt':cmd=['wsl.exe','--distribution',os.getenv('KV_WSL','WSL_DISTRO'),'--exec',*cmd]
    m=dict(tag=name,utc=utc(),r=r,q=q,sweeps=n,trials=t,seed=seed,order_seed=rng,cmd=cmd,
          hardware=dict(zip(FIELDS.split(','),device)),source={k:sha(k)for k in EVIDENCE},
          fp64=sha(root/'reference.json'))
    if mode=='joint':m['plan']=sha(root/'confirm-plan.json')
    a.mkdir(parents=True)
    (a/'manifest.json').write_text(json.dumps(m,indent=1)+'\n',encoding='utf-8')
    shutil.copyfile('.build/r2-sweep.log',a/'ptxas.log')
    stop=threading.Event()
    monitor=threading.Thread(target=telemetry,args=(a,stop),daemon=True)
    monitor.start()
    try:
        with (a/'log.txt').open('x',encoding='utf8')as f:
            p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace')
            for line in p.stdout:
                f.write(line);f.flush(); print(line.strip(),flush=True)
            if p.wait()!=0:raise SystemExit(p.returncode)
    finally:
        stop.set();monitor.join(12)
    doc=dict(finished=utc(),files={f.name:sha(f)for f in sorted(a.iterdir()) if f.is_file()})
    (a/'done.json').write_text(json.dumps(doc,indent=1)+'\n',encoding='utf8')
if __name__=='__main__':
    assert __debug__ and sys.argv[1]in ('a','b','confirm')
    main(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'round2')

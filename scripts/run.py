"""Run one bounded study process, with passive host telemetry. No downloads."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,csv,hashlib,json,os,platform,subprocess,sys,threading,time
BASE=Path(__file__).resolve().parents[1]
os.chdir(BASE)
RUNS=[1,2,3,4,6,8,12,16]
Q=[1,2,4,6,8,12,16,24,32,48,64,96]
CAL_R=[1,4,8,16]
CAL_Q=[1,4,8,16,32,64,96]
GS=(1,2,4,8)
MODES=('eager','graph')
CONFIG={
    'calibration':('map',14073,4,7,CAL_R,CAL_Q),
    'session-a':('map',40903,6,7,RUNS,Q),
    'session-b':('map',83077,6,7,RUNS,Q),
    'barrier':('control',11443,8,7,[1,8,16],[1,8,32,64,96]),
    'smoke':('pilot',571,1,2,[1,16],[1,32])
}
FILES=['src/gqa.cuh','src/kvbench.cu','build.sh','protocol/ROUND1.md','scripts/run.py','.build/kvbench']
FIELDS="timestamp,driver_version,name,utilization.gpu,memory.free,pstate,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current"
def sha(s):return hashlib.sha256(Path(s).read_bytes()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def smi():
    fields=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu='+FIELDS,'--format=csv,noheader,nounits'],
        text=True,timeout=8).splitlines()
    return [v.strip() for v in next(csv.reader(fields))]
def record(dest,stop):
    with (dest/'host-gpu.csv').open('x',encoding='utf-8',newline='') as f:
        out=csv.writer(f);out.writerow(['utc',*FIELDS.split(',')])
        while not stop.is_set():
            try: out.writerow([utc(),*smi()]);f.flush()
            except Exception as e: print('Telemetry gap:',str(e)[:110],flush=True)
            stop.wait(1.0)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('tag',choices=CONFIG)
    ap.add_argument('--root',default='runs')
    ap.add_argument('--distro',default='WSL_DISTRO')
    a=ap.parse_args()
    tag=a.tag
    root=Path(a.root);dest=root/tag
    assert not root.is_absolute() and '..' not in root.parts
    if dest.exists():raise SystemExit(f'{dest} exists. Choose a fresh --root to protect the records.')
    suite,seed,ns,nt,rs,qs=CONFIG[tag]
    args=['.build/kvbench',dest.as_posix(),suite,str(seed),str(ns),str(nt),
          ','.join(map(str,rs)),','.join(map(str,qs))]
    if os.name=='nt':cmd=['wsl.exe','--distribution',a.distro,'--exec','env','CUDA_VISIBLE_DEVICES=0','OMP_NUM_THREADS=1',*args]
    else:cmd=['env','CUDA_VISIBLE_DEVICES=0','OMP_NUM_THREADS=1',*args]
    data=smi()
    if float(data[4])<2048 or float(data[9])>78:
        raise SystemExit('Insufficient headroom before run.')
    listing=FILES.copy()
    if tag in ('session-a','session-b'):
        listing+=[str(root/'predictions.csv'),str(root/'forecast.json'),'scripts/forecast.py']
    start=dict(machine_platform=platform.platform(),launcher_python=platform.python_version(),
        relative_command=cmd,utc=utc(),tag=tag,seed=seed,sweeps=ns,trials=nt,runs=rs,queries=qs,
        sources={f:sha(f) for f in listing},probe=dict(zip(FIELDS.split(','),data)))
    dest.mkdir(exist_ok=False,parents=True)
    (dest/'manifest.json').write_text(json.dumps(start,indent=2)+'\n',encoding='utf8')
    stop=threading.Event()
    monitor=threading.Thread(target=record,args=(dest,stop),daemon=True)
    monitor.start()
    try:
        with (dest/'run.log').open('x',encoding='utf8') as f:
            p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
            for line in p.stdout:
                print(line,end='',flush=True);f.write(line);f.flush()
            status=p.wait()
    finally:stop.set();monitor.join(timeout=10)
    if status:raise SystemExit(status)
    files={f.name:sha(f) for f in sorted(dest.iterdir()) if f.is_file()}
    (dest/'complete.json').write_text(json.dumps(dict(utc=utc(),files=files),indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()

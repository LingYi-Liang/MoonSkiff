"""Run the separate old-schedule bridge only after the fixed-layout processes."""
import subprocess,os,json,sys,hashlib,threading
from pathlib import Path
from datetime import datetime,timezone
from launch import smi,telemetry,ROOT
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def main():
    p=Path(sys.argv[1] if len(sys.argv)>1 else 'round3/raw')
    assert not p.is_absolute() and '..' not in p.parts and (p/'b/done.json').exists()
    out=p/'bridge';out.mkdir()
    z=smi()
    assert float(z[4])>2600 and float(z[9])<78
    cmd=['env','CUDA_VISIBLE_DEVICES=0','.build/r2-bridge',out.as_posix()]
    if os.name=='nt':cmd=['wsl.exe','--distribution',os.environ['KV_WSL'],'--exec',*cmd]
    src=['round3/bridge.cu','round3/bridge.py','round3/BRIDGE.md','src/kvbench.cu','src/gqa.cuh',
         'round2/shared.cuh','round2/grouped.cuh','round2/tiled.cuh','.build/r2-bridge']
    (out/'env.json').write_text(json.dumps(dict(gpu=z[2],driver=z[1],utc=utc(),
        sources={s:sha(s)for s in src}),indent=1)+'\n')
    stop=threading.Event()
    thread=threading.Thread(target=telemetry,args=(p,'bridge',stop),daemon=True);thread.start()
    try:
        with (p/'bridge.log').open('x',encoding='utf8')as f:
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8')
            for line in proc.stdout:f.write(line);f.flush();print(line.strip(),flush=True)
            if proc.wait()!=0:raise SystemExit(proc.returncode)
    finally:
        stop.set();thread.join(12)
    (out/'done.json').write_text(json.dumps(dict(utc=utc(),timings=12544,checks=1792,
        hashes={f:sha(out/f)for f in ('env.json','geometry.csv','timing.csv')}),indent=1)+'\n')
if __name__=='__main__':main()

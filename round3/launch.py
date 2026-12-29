"""Run one fixed-layout sweep on Linux or call an existing WSL environment."""
import os,sys,argparse,subprocess,threading,csv,json
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
FIELDS="timestamp,driver_version,name,utilization.gpu,memory.free,pstate,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu,pcie.link.gen.current,pcie.link.width.current"
def smi():
    x=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu='+FIELDS,
        '--format=csv,noheader,nounits'],text=True,timeout=9)
    return [t.strip()for t in next(csv.reader([x.splitlines()[0]]))]
def telemetry(d,tag,stop):
    hot=0
    with (d/(tag+'.gpu.csv')).open('x',encoding='utf8',newline='')as fp:
        w=csv.writer(fp);w.writerow(['utc',*FIELDS.split(',')])
        while not stop.is_set():
            try:
                t=smi();w.writerow([datetime.now(timezone.utc).isoformat(),*t]);fp.flush()
                hot=(hot+1 if float(t[9])>80 or float(t[4])<1100 else 0)
                if hot>=3 and (d/tag).is_dir():(d/tag/'STOP').touch()
            except (OSError,ValueError,subprocess.SubprocessError) as e:print(str(e)[:75])
            stop.wait(1.5)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("tag",choices=["a","b","smoke"])
    ap.add_argument("--root",type=Path,default=Path("round3/raw"))
    a=ap.parse_args();out=a.root;tag=a.tag
    if out.is_absolute() or '..' in out.parts or (out/tag).exists():raise ValueError('Choose a new, relative folder')
    device=smi()
    if float(device[4])<2600 or float(device[9])>78:raise RuntimeError('Insufficient headroom.')
    out.mkdir(parents=True,exist_ok=True)
    cmd=['bash','round3/env.sh',(out/tag).as_posix(),tag]
    if os.name=='nt':
        cmd=['wsl.exe','--distribution',os.environ['KV_WSL'],'--exec','env',
            *[key+'='+os.environ[key] for key in ['NVCC','KV_PY','NINJA_DIR'] if key in os.environ],*cmd]
    stop=threading.Event();t=threading.Thread(target=telemetry,args=(out,tag,stop),daemon=True)
    t.start()
    try:
        with (out/(tag+'.log')).open('x',encoding='utf8')as f:
            p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace')
            for line in p.stdout: print(line.strip(),flush=True);f.write(line);f.flush()
            if p.wait():raise SystemExit(p.returncode)
    finally:stop.set();t.join(10)
if __name__=='__main__':main()

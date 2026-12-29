"""Optional, separate measurement. Run after the main result has been produced."""
from run import BASE,utc,sha,record,smi,FIELDS
from pathlib import Path
import os,subprocess,threading,json,sys
root=Path(sys.argv[1] if len(sys.argv)>1 else 'runs')
dest=root/'followup'
assert not root.is_absolute() and '..' not in root.parts
if dest.exists():raise SystemExit(f'Refusing overwrite: {dest}')
tele=smi()
if float(tele[4])<2048 or float(tele[9])>78:raise RuntimeError('Insufficient headroom')
assert (root/'barrier/complete.json').is_file()
dest.mkdir()
c=['env','CUDA_VISIBLE_DEVICES=0','.build/ablation',dest.as_posix()]
if os.name=='nt':c=['wsl.exe','--distribution',os.getenv('KV_WSL','WSL_DISTRO'),'--exec',*c]
files=['src/kvbench.cu','src/ablation.cu','src/gqa.cuh','protocol/FOLLOWUP.md','scripts/followup.py','scripts/run.py','.build/ablation','build-extra.sh']
m=dict(utc=utc(),command=c,probe=dict(zip(FIELDS.split(','),tele)),sources={f:sha(f) for f in files})
(dest/'manifest.json').write_text(json.dumps(m,indent=2)+'\n', encoding='utf-8')
stop=threading.Event()
thread=threading.Thread(target=record,args=(dest,stop),daemon=True)
thread.start()
try:
    with (dest/'run.log').open('x',encoding='utf-8') as stream:
        p=subprocess.Popen(c,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace')
        for line in p.stdout:
            print(line,end='',flush=True);stream.write(line);stream.flush()
        if p.wait():raise SystemExit(p.returncode)
finally:
    stop.set();thread.join(10)
contents={p.name:sha(p)for p in sorted(dest.iterdir())if p.is_file()}
(dest/'complete.json').write_text(json.dumps(dict(utc=utc(),files=contents),indent=2)+'\n',encoding='utf8')

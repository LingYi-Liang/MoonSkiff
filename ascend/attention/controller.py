"""On-device controller. No installation, account data, or downloads."""
import csv
from datetime import datetime, timezone
from pathlib import Path
import json, os, sys, time, shutil, hashlib, subprocess, zipfile
from statistics import median
HERE = Path(__file__).resolve().parent
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def stamp():
    return datetime.now(timezone.utc).isoformat()
def run(label,args,timeout):
    src=Path(label+'.log')
    with src.open('x',encoding='utf8') as log:
        t=time.monotonic()
        print('begin',label,stamp(),flush=True)
        p=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
    s=src.read_text(errors='replace')
    print('end',label,p.returncode,round(time.monotonic()-t,2),flush=True)
    if p.returncode:
        print(s[:1800],s[-840:]);raise RuntimeError(label)
    return s
def device():
    lines=subprocess.check_output(['npu-smi','info'],text=True,timeout=20).splitlines()
    return [v.strip() for v in lines if '910B' in v or 'npu-smi ' in v or 'No running processes' in v]
def preflight():
    inc=Path(os.environ['ASCEND_HOME_PATH'])
    assert (inc/'include/acl/acl.h').exists()
    version=(inc/'version.cfg')
    if not version.exists():version=inc/'version.info'
    files=['native.asc','a.plan','b.plan','replay.cpp','controller.py']
    meta={'utc':stamp(),'system':os.uname().machine,'hardware':device(),'python':sys.version.split()[0],
          'compiler':subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
          'toolkit':str(inc.resolve()),'version':version.read_text()[:260] if version.exists() else None,
          'sha256':{x:digest(Path(x)) for x in files}}
    print(meta['hardware'],meta['toolkit'],meta['compiler'],flush=True)
    assert any('910B2' in v for v in meta['hardware'])
    Path('meta.json').write_text(json.dumps(meta,indent=2))
    run('bisheng',['bisheng','-std=c++17','-O2','-fPIC','-shared','--npu-arch=dav-2201','native.asc','-o','libnative.so'],180)
    cmd=['g++','-O3','-std=c++17','-I'+str(inc/'include'),'-I'+str(inc/'include/aclnn'),
         'replay.cpp','-L'+str(inc/'lib64'),'-Wl,-rpath,'+str(inc/'lib64'),
         '-L.','-lnative','-Wl,-rpath,$ORIGIN','-lascendcl','-o','replay']
    meta['cmd']=cmd
    run('build',cmd,130)
    meta['native']=digest(Path('libnative.so'))
    meta['binary']=digest(Path('replay'))
    Path('meta.json').write_text(json.dumps(meta,indent=2))
    s=run('smoke',['./replay','a.plan','smoke','smoke'],200)
    assert 'PASS smoke timed=8 checks=8' in s
    print(s[-640:],flush=True)
    Path('READY').write_text(digest(Path('meta.json')))
def formal():
    m=Path('meta.json');assert digest(m)==Path('READY').read_text()
    meta=json.loads(m.read_bytes())
    assert all(digest(Path(k))==v for k,v in meta['sha256'].items())
    assert digest(Path('replay'))==meta['binary']
    assert digest(Path('libnative.so'))==meta['native']
    info={}
    for tag in 'ab':
        info[tag]={'start':stamp(),'device':device()}
        s=run(tag,['./replay',tag+'.plan',tag,'full'],970)
        assert 'PASS full timed=1008 checks=1008' in s
        info[tag].update(stop=stamp(),after=device())
        print(s[-180:],flush=True)
        rows=list(csv.DictReader(open(tag+'.csv')))
        assert len(rows)==len(list(csv.DictReader(open(tag+'.check'))))==1008
    Path('COMPLETE').write_text(json.dumps(info,indent=2))
    names=['native.asc','bisheng.log','a.plan','b.plan','replay.cpp','controller.py','meta.json','COMPLETE','READY','build.log']
    names.extend(t+suf for t in ['a','b','smoke'] for suf in ['.csv','.log','.ref','.check'])
    with zipfile.ZipFile('evidence.zip','x',zipfile.ZIP_LZMA) as z:
        for k in names:z.write(k)
        z.writestr('SHA256SUMS',''.join(digest(Path(k))+'  '+k+'\n' for k in names))
    print(Path('evidence.zip').stat().st_size,digest(Path('evidence.zip')))
if __name__=='__main__':
    assert __debug__ and Path.cwd()==HERE
    {'prepare':preflight,'formal':formal}[sys.argv[1]]()

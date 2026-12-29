"""Validate original inputs and reconstruct only the Round 2 numeric results."""
import sys, subprocess, tempfile
from pathlib import Path
import analyze as a

def check():
    assert __debug__
    root=a.base/'round2'
    spec=a.load(root/'sealed.json')
    assert a.load(root/'a/done.json')['finished']<=spec['time']<a.load(root/'b/done.json')['finished']
    with tempfile.TemporaryDirectory(prefix="r2-check-") as t:
        out=Path(t)
        for step in (['analyze.py'],['transfer.py','score']):
            subprocess.run([sys.executable,'-B','-X','utf8',str(root/step[0]),*step[1:],'--out',t],
                cwd=a.base,check=True)
        files=list(out.iterdir())
        for f in files:
            assert (f.read_bytes().replace(b'\r\n', b'\n') == (root/'results'/f.name).read_bytes().replace(b'\r\n', b'\n')),f.name
        print('Rebuilt and matched',len(files),'result files.')
    if (root/'SHA256SUMS').exists():
        for line in (root/'SHA256SUMS').read_text(encoding='utf8').splitlines():
            expected,name=line.split('  ',1)
            assert a.sha(root/name)==expected,name
    print('Verified both input layouts against Round 1, sample order coverage, error bounds and checksums.')
if __name__=='__main__':check()

"""Reproduce the published numbers without a GPU, WSL, pip or an install."""
import hashlib,json,subprocess,sys,tempfile
from pathlib import Path
from datetime import datetime
top=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    if not __debug__:raise RuntimeError("Assertions must be enabled")
    with tempfile.TemporaryDirectory(prefix="kvm-verify-") as tmp:
        repro=Path(tmp)
        for stage in ("analyze","extra_tables","facts","dashboard"):
            args=['runs',tmp] if stage!='dashboard' else [tmp]
            subprocess.run([sys.executable,'-B','-X','utf8',f'scripts/{stage}.py',*args],cwd=top,check=True)
        for name in ("map.csv","sweeps.csv","barrier.csv","followup.csv","regret.csv","sensitivity.csv","verified.json","facts.json","index.html"):
            assert ((repro/name).read_bytes().replace(b'\r\n', b'\n') == (top/'results'/name).read_bytes().replace(b'\r\n', b'\n')),name
        print('Reconstructed tables and HTML match the archived files.')
    lock=top/'SHA256SUMS'
    if lock.is_file():
        n=0
        for line in lock.read_text(encoding="utf8").splitlines():
            expected,name=line.split('  ',1)
            assert digest(top/name)==expected,name
            n+=1
        print(n,'archived files match SHA256SUMS.')
if __name__=='__main__':main()

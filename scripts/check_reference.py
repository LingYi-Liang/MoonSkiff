"""Rerun the CUDA binary into a private temporary directory and independently
validate all 8 layers, 128 query rows, 16 query heads and 128 channels on CPU.
NumPy expands the exact bfloat16 inputs by placing their bits in float32.
"""
import hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

def bf(path, shape):
    u=np.fromfile(path,dtype="<u2")
    return (u.astype("<u4")<<16).view("<f4").reshape(shape)

def main():
    dst=Path(sys.argv[1])
    exe=Path('.build/kvbench').resolve()
    if dst.exists():
        raise FileExistsError(str(dst))
    with tempfile.TemporaryDirectory(prefix="kv-reference-") as tmp:
        subprocess.run([str(exe),tmp,"pilot","771","1","1","16","128"],
                       env={**os.environ,"KV_EXPORT_REFERENCE":"1"},check=True)
        root=Path(tmp)
        kv=bf(root/"kv.bf16",(8,16,2,128,8,128))
        queries=bf(root/"q.bf16",(8,128,16,128))
        out=np.fromfile(root/"y.f32",dtype="<f4").reshape(8,128,16,128)
        worst=0.; total=0.; elems=0
        for l in range(8):
            for h in range(8):
                k,v=[kv[l,:,j,:,h,:].reshape(2048,128).astype(np.float64) for j in (0,1)]
                x=queries[l,:,2*h:2*h+2,:].reshape(256,128).astype(np.float64)
                z=(x@k.T)/np.sqrt(128.)
                a=np.exp(z-z.max(axis=1,keepdims=True))
                ref=(a/a.sum(axis=1,keepdims=True))@v
                got=out[l,:,2*h:2*h+2,:].reshape(256,128)
                np.testing.assert_allclose(got,ref,atol=2.e-5,rtol=0.)
                err=np.abs(ref-got)
                worst=max(worst,float(err.max()))
                total+=float(err.sum())
                elems+=int(err.size)
        record=dict(reference="NumPy CPU FP64 matmul, full softmax; no page partition",
                    numpy=np.__version__,shape=list(out.shape),elements=elems,
                    max_abs=worst,mean_abs=total/elems,atol=2e-5,rtol=0,
                    kernel_layout=8,fragments=16,
                    binary_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                    output_sha256=hashlib.sha256(out.tobytes()).hexdigest())
        print(json.dumps(record,indent=2))
        with dst.open('x',encoding='utf-8') as f:json.dump(record,f,indent=2)
if __name__=="__main__": main()

"""All output elements, canonical CPU FP64 attention. No CUDA required here."""
from pathlib import Path
import hashlib,json,sys,numpy as np
def sha(b):return hashlib.sha256(b).hexdigest()
def bf(f,shape):
    w=np.fromfile(f,dtype='<u2')
    return (w.astype('<u4')<<16).view('<f4').reshape(shape)
def main():
    src=Path(sys.argv[1]);dest=Path(sys.argv[2])
    x=bf(src/'q.bf16',(8,128,16,128))
    kv=bf(src/'kv.bf16',(8,16,2,128,8,128))
    ys=[np.fromfile(src/f'v{v}.f32',dtype='<f4').reshape(x.shape) for v in range(5)]
    original=json.loads(Path('runs/reference.json').read_bytes())
    if sha(ys[0].tobytes())!=original['output_sha256']:
        raise RuntimeError("The baseline output changed relative to the original run.")
    ref=np.empty(x.shape,dtype=np.float64)
    for l in range(8):
        for h in range(8):
            a=x[l,:,2*h:2*h+2].reshape(-1,128).astype(np.float64)
            k,v=(kv[l,:,i,:,h].reshape(2048,128).astype(np.float64) for i in (0,1))
            z=a@k.T/np.sqrt(128.)
            w=np.exp(z-z.max(axis=1,keepdims=True))
            ref[l,:,2*h:2*h+2]=((w/w.sum(axis=1,keepdims=True))@v).reshape(128,2,128)
    rec={'numpy':np.__version__,'shape':list(ref.shape),'scalars_per_version':int(ref.size),
         'atol':2e-5,'rtol':0,'kv_sha256':sha((src/'kv.bf16').read_bytes()),
         'q_sha256':sha((src/'q.bf16').read_bytes()),'versions':[]}
    for i,y in enumerate(ys):
        np.testing.assert_allclose(y,ref,rtol=0.,atol=rec['atol'],equal_nan=False)
        diff=np.abs(y-ref)
        rec['versions'].append(dict(id=i,fp64_abs_max=diff.max().item(),fp64_abs_mean=diff.mean().item(),
                                    vs_v0_abs_max=np.abs(ys[0]-y).max().item(),sha256=sha(y.tobytes())))
    with dest.open('x',encoding='utf8')as f:json.dump(rec,f,indent=1)
    print('FP64 full, maximum absolute error per variant:',[r['fp64_abs_max'] for r in rec['versions']])
if __name__=='__main__':main()

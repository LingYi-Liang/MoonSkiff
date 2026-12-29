"""Fixed-layout H2D and attention. No model or downloads. See PROTOCOL.md."""
from pathlib import Path
from collections import defaultdict
import ctypes as ct,csv,datetime,hashlib,itertools,json,os,random,sys,time,platform,math
import numpy as np
import torch
import flashinfer
BASE=Path(__file__).resolve().parents[1]
os.chdir(BASE)
clock=time.perf_counter_ns
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
L,P,N,H,D=8,16,128,8,128
QH=16
byte_page=524288
total=L*P*byte_page
T=torch.bfloat16
R=[1,2,3,4,6,8,12,16];Q=[1,2,4,6,8,12,16,24,32,48,64,96]
F=[1,2,4,8];BACK=['v0','v4','v4bf','flashinfer']
def tensor(x):return torch.tensor(x,device='cuda',dtype=torch.int32)
def fp64(q,c):
    q=q.float().numpy()
    kv=c.float().numpy()
    ref=np.empty(q.shape,dtype=np.float64)
    for l in range(L):
        for h in range(H):
            x=q[l,:,2*h:2*h+2].reshape(-1,D).astype(np.float64)
            k,v=(kv[l,:,u,:,h].reshape(-1,D).astype(np.float64) for u in (0,1))
            z=x@k.T/math.sqrt(D)
            p=np.exp(z-z.max(axis=1,keepdims=True))
            ref[l,:,2*h:2*h+2]=((p/p.sum(axis=1,keepdims=True))@v).reshape(-1,2,D)
    return ref

class Engine:
    def __init__(self):
        self.c=ct.CDLL(str(BASE/'.build/kv-fixed.so'))
        V,I=ct.c_void_p,ct.c_int
        for f,types in [('init_data',[V,V]),('send_all',[V,V,I,V]),('attention',[V,I,V,V,V,V,I,I])]:
            op=getattr(self.c,f);op.argtypes=types;op.restype=I
        self.c.reason.argtypes=[I];self.c.reason.restype=ct.c_char_p
        self.host=torch.empty((L,P*2,2,N,H,D),dtype=T,pin_memory=True)
        self.dst=torch.empty((L,P,2,N,H,D),dtype=T,device='cuda')
        self.gold=torch.empty_like(self.dst,device='cpu')
        hq=torch.empty((L,128,QH,D),dtype=T)
        self.check(self.c.init_data(self.gold.data_ptr(),hq.data_ptr()))
        self.reference=fp64(hq,self.gold)
        self.q=hq.cuda()
        self.tmp=torch.empty(128*QH*P*132,device='cuda',dtype=torch.float32)
        self.out=torch.empty_like(self.q,dtype=torch.float32)
        self.low=torch.empty_like(self.q)
        self.ws=torch.empty(64*1024**2,device='cuda',dtype=torch.uint8)
        self.qptr=tensor([0,1]);self.pptr=tensor([0,P]);self.ids=tensor(list(range(P)));self.last=tensor([N])
        self.w=flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(self.ws,kv_layout='NHD',backend='fa2',
            use_cuda_graph=True,qo_indptr_buf=self.qptr.clone(),paged_kv_indptr_buf=self.pptr.clone(),
            paged_kv_indices_buf=self.ids.clone(),paged_kv_last_page_len_buf=self.last.clone())
        self.io=torch.cuda.Stream()
        self.sm=torch.cuda.Stream()
        self.events=[torch.cuda.Event(enable_timing=False) for _ in range(L)]
        for e in self.events:e.record(self.io)
        self.ev=np.array([e.cuda_event for e in self.events],dtype=np.uint64)
        self.join=torch.cuda.Event(enable_timing=False)
        self.start,self.end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self.native=dict(v0=0,v4=4,v4bf=5)
        self.kvl=list(self.dst.unbind(0))
        self.original=json.loads(Path('round2/reference.json').read_bytes())
        assert hashlib.sha256(self.gold.view(torch.int16).numpy().tobytes()).hexdigest()==self.original['kv_sha256']
        assert hashlib.sha256(hq.view(torch.int16).numpy().tobytes()).hexdigest()==self.original['q_sha256']
        assert self.host.is_pinned()
        torch.cuda.synchronize()

    def check(self,res):
        if res:raise RuntimeError(self.c.reason(res).decode())

    def layout(self,spans):
        self.host.fill_(float('nan'))
        self.r=len(spans)
        for start,phys,n in spans:
            self.host[:,phys:phys+n].copy_(self.gold[:,start:start+n])
        self.desc=np.asarray([(self.dst.data_ptr()+(l*P+s)*byte_page,
            self.host.data_ptr()+(l*2*P+p)*byte_page,n*byte_page)
            for l in range(L) for s,p,n in spans],dtype=np.uint64)
        assert self.desc.shape==(L*self.r,3)and self.desc[:,2].sum()==total

    def plan(self,q):
        # Capture cost, stable workspace, index construction and warmup excluded.
        self.n=q
        self.qptr=tensor([0,q])
        self.qs=[t[:q] for t in self.q.unbind(0)]
        self.ys=[t[:q] for t in self.low.unbind(0)]
        torch.cuda.synchronize()
        start=clock()
        self.w.plan(self.qptr,self.pptr,self.ids,self.last,QH,H,D,N,causal=False,q_data_type=T,
                    kv_data_type=T,o_data_type=T,non_blocking=False)
        torch.cuda.synchronize()
        assert self.w._backend=='fa2'
        return (clock()-start)/1e3

    def batch(self,tag,f,kind):
        # Producer order never changes, not even for F=8. Eight producer
        # markers and eight consumer waits. Only the waited-on marker changes.
        if kind!='calc':
            self.check(self.c.send_all(self.io.cuda_stream,self.desc.ctypes.data,self.r,self.ev.ctypes.data))
        if kind=='copy':return
        with torch.cuda.stream(self.sm):
            if kind=='calc':self.sm.wait_stream(self.io)
            for i in range(L):
                if kind=='pipe':self.sm.wait_event(self.events[((i//f)+1)*f-1])
                if tag=='flashinfer':
                    self.w.run(self.qs[i],self.kvl[i],out=self.ys[i])
                else:
                    self.check(self.c.attention(self.sm.cuda_stream,self.native[tag],self.dst.data_ptr(),
                        self.q.data_ptr(),self.tmp.data_ptr(),self.low.data_ptr() if tag=='v4bf'
                        else self.out.data_ptr(),i,self.n))
            self.join.record(self.sm)
        self.io.wait_event(self.join)

    def capture(self,tag,f,kind):
        # Caller is already on the non-default IO stream.
        stream_graph=torch.cuda.CUDAGraph()
        stream_graph.capture_begin(capture_error_mode='thread_local')
        self.batch(tag,f,kind)
        stream_graph.capture_end()
        return stream_graph

    def execute(self,tag,f,kind,graph):
        t=clock()
        self.start.record(self.io)
        if graph is None:self.batch(tag,f,kind)
        else:graph.replay()
        self.end.record(self.io);u=clock()
        self.end.synchronize()
        z=clock()
        return (z-t)*.001,self.start.elapsed_time(self.end)*1000.,(u-t)*.001,t

    def output(self,tag):return self.low if tag in ('v4bf','flashinfer') else self.out

    def validate(self,tag,f,kind,graph,ref,compare_bytes):
        if kind!='calc':self.dst.fill_(float("nan"))
        if kind!='copy':self.output(tag).fill_(float("nan"))
        self.execute(tag,f,kind,graph)
        if compare_bytes:
            assert torch.equal(self.dst.cpu().view(torch.int16),self.gold.view(torch.int16))
        if kind=='copy':return (0,0.,0.,0,0.)
        y=self.output(tag)[:,:self.n].cpu()
        if tag not in ref:
            ref[tag]=y
            val=y.float().numpy()
            baseline=self.reference[:,:self.n]
            diff=np.abs(baseline-val)
            err=float(diff.max())
            rel=float(np.linalg.norm(diff)/np.linalg.norm(baseline))
            assert np.isfinite(val).all()
            old_violations=int(np.sum(diff>=0.002))
            ratio=float(np.max(diff/(0.002+np.abs(baseline)/128.)))
            if y.dtype==T:
                # Report original abs-only failures. Use absolute+relative for BF16.
                assert ratio<=1. and rel<0.005,(tag,err,rel,ratio)
            else:
                assert err<2.e-5,(tag,err,rel)
            if self.n==128 and tag in ('v0','v4'):
                assert hashlib.sha256(val.tobytes()).hexdigest()==self.original['versions'][self.native[tag]]['sha256']
            if tag=='v4bf' and 'v4' in ref:
                assert torch.equal(ref['v4'].to(T),y),'rounding mismatch'
            return (y.numel(),err,rel,old_violations,ratio)
        assert torch.equal(y,ref[tag]),(tag,f,self.n,'result changed with gates or execution mode')
        return (y.numel(),None,None,None,None)

def read(path):
    with Path(path).open(encoding='utf8',newline='') as f:yield from csv.DictReader(f)
def run(dest,tag):
    assert __debug__
    torch.set_num_threads(1)
    assert torch.cuda.mem_get_info()[0]>2*1024**3
    smoke=tag=='smoke'
    ref='a' if tag in ('a','smoke') else 'b'
    src=Path('runs/session-'+ref+'/geometry.csv')
    assert sha(src)==json.loads((src.parent/'complete.json').read_bytes())['files']['geometry.csv']
    geo=defaultdict(list)
    for x in read(src):
        s,r,k,p,n=map(int,x.values())
        geo[s,r].append((k,p,n))
    rng=random.Random({'a':81041,'b':112358,'smoke':700}[tag])
    ns,nt,rs,qs=(1,2,[1,16],[1,8,13,32,96]) if smoke else (6,7,list(R),list(Q))
    dest.mkdir(parents=True,exist_ok=False)
    sources=['round3/'+x for x in ['bench.py','fixed.cu','build.sh']]+['src/gqa.cuh','round2/grouped.cuh',
            'round2/tiled.cuh','round2/reference.json','.build/kv-fixed.so',src.as_posix()]
    if not smoke:sources.extend(['round3/PROTOCOL.md','round3/launch.py'])
    meta=dict(utc=utc(),gpu=torch.cuda.get_device_name(),cc=torch.cuda.get_device_capability(),
        flashinfer=flashinfer.__version__,cuda=torch.version.cuda,torch=torch.__version__,numpy=np.__version__,
        python=platform.python_version(),backend='fa2',sweeps=ns,trials=nt,r=rs.copy(),q=qs.copy(),tag=tag,
        sources={p:sha(p)for p in sources},seed={'a':81041,'b':112358,'smoke':700}[tag])
    (dest/'env.json').write_text(json.dumps(meta,indent=1)+'\n')
    print(meta['gpu'],meta['torch'],meta['flashinfer'],tag,flush=True)
    t0=clock();e=Engine()
    with torch.cuda.stream(e.io),torch.inference_mode():
        e.layout(geo[0,16]);e.plan(128)
        for b in BACK:
            e.execute(b,1,'pipe',None)
        baseline={};numeric={}
        for b in BACK:
            info=e.validate(b,1,'pipe',None,baseline,True)
            numeric[b]=dict(zip(('numel','max_abs','rel_l2','old_violations','bound_ratio'),info))
            print('Q128 FP64',b,info,flush=True)
        (dest/'numeric.json').write_text(json.dumps(numeric,indent=1)+'\n')
        # Enable graph capture only after all dispatch paths have warmed.
        for b in BACK:
            g=e.capture(b,1,'pipe')
            e.validate(b,1,'pipe',g,baseline,True)
            del g
        with (dest/'timing.csv').open('x',newline='')as raw,(dest/'checks.csv').open('x',newline='')as c:
            out,log=csv.writer(raw),csv.writer(c)
            out.writerow(['id','sweep','r','q','kind','backend','f','graph','trial','order','copies','bytes','wall_us','event_us','host_us','t_us'])
            log.writerow(['sweep','r','q','kind','backend','f','graph','outputs','bytes','max_abs','rel_l2','old_violations','bound_ratio'])
            counter=checked=0
            for s in range(ns):
                rng.shuffle(rs)
                for r in rs:
                    e.layout(geo[s,r])
                    rng.shuffle(qs)
                    jobs=[(0,'copy')]+([(q,'calc')for q in qs]if r==1 else [])+[(q,'pipe')for q in qs]
                    for q,kind in jobs:
                        e.plan(q or 1)
                        tags=BACK if kind!='copy' else ['copy']
                        fs=F if kind=='pipe' else [1]
                        arms=[];refdata={}
                        if kind=='calc':e.execute('copy',1,'copy',None)
                        for b,f in itertools.product(tags,fs):
                            for g in (0,1):
                                graph=e.capture(b,f,kind) if g else None
                                allbytes=kind=='copy' or (kind=='pipe' and q==1)
                                ck=e.validate(b,f,kind,graph,refdata,allbytes)
                                log.writerow([s,r,q,kind,b,f,g,ck[0],total if allbytes else 0,*ck[1:]])
                                checked+=1
                                arms.append((b,f,g,graph))
                        for it in range(-2,nt):
                            rng.shuffle(arms)
                            for j,(b,f,g,graph) in enumerate(arms):
                                w,ev,h,t=e.execute(b,f,kind,graph)
                                if it>=0:
                                    out.writerow([counter,s,r,q,kind,b,f,g,it,j,8*r if kind!='calc' else 0,
                                        total if kind!='calc' else 0,round(w,3),round(ev,3),round(h,3),round((t-t0)/1e3,3)])
                                    counter+=1
                        del graph,arms,refdata
                        c.flush();raw.flush()
                        if (dest/'STOP').is_file():raise RuntimeError('host telemetry requested stop')
                    print('sweep',s,'R',r,'samples',counter,'checks',checked,'s',round((clock()-t0)*1e-9,2),flush=True)
    done=dict(utc=utc(),timings=counter,checks=checked,max_allocated=torch.cuda.max_memory_allocated(),
              hashes={s:sha(dest/s)for s in ['env.json','numeric.json','timing.csv','checks.csv']})
    (dest/'done.json').write_text(json.dumps(done,indent=1)+'\n')
    print('PASS',tag,counter,checked,flush=True)
if __name__=='__main__':
    assert sys.argv[2]in ['a','b','smoke']
    run(Path(sys.argv[1]),sys.argv[2])

#pragma once
#include <iomanip>
#include <map>
namespace overlap {
using namespace r6;
template<class T> vector<T> read_back(const T* ptr,size_t n) {
    vector<T> out(n);
    CU(cudaMemcpy(out.data(),ptr,sizeof(T)*n,cudaMemcpyDeviceToHost));
    return out;
}
uint64_t output_hash(const void* device,size_t n) {
    auto words=read_back(static_cast<const uint32_t*>(device),n/4);
    uint64_t h=14695981039346656037ULL;
    for(uint32_t v:words) h=(h^v)*1099511628211ULL;
    return h;
}

// Check a real query for all four heads and all 512 output components
// against double precision, using logical IDs and the original host rows.
// Use the actual BF16 operands of each layer to check the projection.
void numeric(System& sys,const Trace& tr,int work,int t,int r,ostream& checks) {
    Math& math=sys.compute;
    int depth=work==PIPELINE?Layers:1;
    for(int l=0;l<depth;l++) {
        double da=0,norm=0,sq=0,dm=0,ma=0;
        if(work!=GEMM) {
            auto q=read_back(math.query(l)+r*Qdim,Qdim);
            auto y=read_back(math.y.p+l*N*Model+r*Model,Model);
            const bf* host=reinterpret_cast<const bf*>(l?sys.kv[l-1]->host:sys.b.host);
            for(int h=0;h<Heads;h++) {
                vector<double> score(K),expect(Value);
                auto row=[&](int i){
                    return host+(P+r*H+tr.logical[(t*N+r)*K+i])*Key;
                };
                for(int i=0;i<K;i++) {
                    const bf* a=row(i);
                    double dot=0;
                    for(int j=0;j<Key;j++) dot+=double(float(a[j]))*float(q[h*Key+j]);
                    score[i]=dot/sqrt(double(Key));
                }
                double peak=*max_element(score.begin(),score.end()),z=0;
                for(int i=0;i<K;i++) {
                    double f=exp(score[i]-peak);
                    z+=f;
                    const bf* a=row(i);
                    for(int j=0;j<Value;j++) expect[j]+=f*float(a[j]);
                }
                for(int j=0;j<Value;j++) {
                    double v=expect[j]/z;
                    double delta=double(float(y[h*Value+j]))-v;
                    check(isfinite(delta),"non-finite attention");
                    da=max(da,abs(delta)); sq+=delta*delta;norm+=v*v;
                }
            }
            check(norm>0 && sqrt(sq/norm)<0.005 && da<0.0025,"FP64 attention comparison");
        }
        if(work!=ATTN) {
            auto input=read_back((work==GEMM ? math.hidden.p : math.y.p+l*N*Model)+r*Model,Model);
            auto got=read_back(math.proj.p+(l*N+r)*Out,Out);
            for(int c: {0,1,128,511,1024,2303,3072,4095,6143,8191}) {
                auto w=read_back(math.weights.p+(l*Out+c)*Model,Model);
                double sum=0;
                for(int k=0;k<Model;k++) sum+=double(float(input[k]))*float(w[k]);
                double expected=sum/32;
                double diff=abs(expected-got[c]);
                check(isfinite(diff)&&diff<=2e-4*(1+abs(expected)),"FP64 GEMM comparison");
                dm=max(dm,diff);
                ma=max(ma,abs(expected));
            }
            check(ma>0,"zero projection");
        }
        checks<<works[work]<<','<<t<<','<<r<<','<<l<<','<<setprecision(12)<<da<<','
              <<(norm>0?sqrt(sq/norm):0)<<','<<dm<<'\n';
    }
}

struct Outputs {
    uint64_t attn=0,gemm=0;
    bool operator==(const Outputs& x) const {return attn==x.attn && gemm==x.gemm;}
};
Outputs fingerprint(System& system,int work) {
    Outputs out;
    int depth=work==PIPELINE?Layers:1;
    if(work!=IDLE && work!=GEMM)
        out.attn=output_hash(system.compute.y.p,depth*N*Model*sizeof(bf));
    if(work!=IDLE && work!=ATTN)
        out.gemm=output_hash(system.compute.proj.p,depth*N*Out*sizeof(float));
    return out;
}

struct Time {
    double gpu,wall;
};

// All 28 timed replays run on the GPU without intermediate readback or
// host barriers. The launch stream joins the two branches at every step.
Time measure(System& sys,const Trace& tr,Pattern x) {
    sys.reset();
    for(int i=0;i<4;i++) sys.step(x,i);
    auto& b=sys.b;
    CU(cudaStreamSynchronize(b.io));
    auto t0=Timer::now();
    CU(cudaEventRecord(b.points[0],b.io));
    for(int t=4;t<Steps;t++) sys.step(x,t);
    CU(cudaEventRecord(b.points[1],b.io));
    CU(cudaEventSynchronize(b.points[1]));
    auto t1=Timer::now();
    float ms;
    CU(cudaEventElapsedTime(&ms,b.points[0],b.points[1]));
    sys.validate(x,tr);
    return {ms*1000./(Steps-4),elapsed(t0,t1)/(Steps-4)};
}

vector<Pattern> cases() {
    vector<Pattern> todo;
    for(int a=0;a<MOVERS;a++) {
        todo.push_back({a,IDLE,PARALLEL});
        for(int w=ATTN;w<WORKS;w++) {
            todo.push_back({a,w,PARALLEL});
            todo.push_back({a,w,SERIAL});
        }
    }
    for(int w=IDLE;w<PIPELINE;w++) todo.push_back({UPSTREAM,w,ALONE});
    return todo;
}

void sanity(System& sys,const Trace& tr,ostream& checks) {
    checks<<"work,step,request,layer,attn_max_abs,attn_rel_l2,gemm_max_abs\n";
    for(int w:{PIPELINE,GEMM}) {
        sys.reset();
        Pattern x{UPSTREAM,w,SERIAL};
        for(int t=0;t<Steps;t++) {
            sys.step(x,t);
            if(t==0 || t==Steps-1) {
                CU(cudaStreamSynchronize(sys.b.io));
                numeric(sys,tr,w,t,t==0?0:N-1,checks);
            }
        }
        sys.validate(x,tr);
    }
    // Separate untimed check of every linked step, not just the last one.
    array<Outputs,Steps> reference{};
    for(int variant=-1;variant<MOVERS;variant++) {
        Pattern x{max(0,variant),PIPELINE,variant<0?SERIAL:PARALLEL};
        sys.reset();
        for(int t=0;t<Steps;t++) {
            sys.step(x,t);
            sys.b.validate(t);
            CU(cudaStreamSynchronize(sys.b.io));
            auto got=fingerprint(sys,PIPELINE);
            if(variant<0) reference[t]=got;
            else check(got==reference[t],"divergence in full trajectory");
        }
        sys.validate(x,tr);
    }
    check(!(reference[0]==reference[Steps-1]),"unchanged attention/projection");
    cerr<<"linked_step_comparisons="<<Steps*MOVERS<<"\n";
    // Omit all follower fills, then ask the independent payload check
    // to detect the stale follower. Reset before timed trajectories.
    sys.reset();
    sys.step({UPSTREAM,IDLE,ALONE},0);
    sys.kv[0]->verify(sys.b);
    CU(cudaStreamSynchronize(sys.b.io));
    unsigned bad=read_back(sys.b.errors.p,1)[0];
    check(bad>0,"stale follower escaped audit");
    cerr<<"negative_stale_words="<<bad<<"\n";
}
} // namespace overlap

// One changing logical Top-K per decode step. No runtime model dependencies.
// Upstream device routines come from prepare.py, which checks their Git blobs.
#include "primitives.cuh"
#include <memory>
#include <sstream>
#include <utility>
namespace resident {
#include "resident.cuh"
}

namespace r6 {
using Map = array<int,M>;
constexpr int H = 8192, S = 4096, Stable = K-M, Ring = S-Stable;
constexpr int HRows = P + N*H, DRows = P + N*S, Steps = 32;
constexpr int Cap = 64, Flen = 2*Slots+N, Plen = (2*Cap+1)*N;
constexpr int Words = W/4;
static_assert(S == 2*K && S == 4096 && Steps*M < Ring && P == 64);
static_assert(sizeof(int)==4 && HRows*1LL*W < INT32_MAX);
const char* patterns[] = {"packed","perm","spread"};
enum Method { MAIN, LOADS, WIDE, FULL, SMALL, KNOWN, METHODS };
const char* methods[] = {"main","pr77386","wide","full","pack64","known"};
inline double elapsed(Timer::time_point a,Timer::time_point b) {
    return chrono::duration<double,micro>(b-a).count();
}
template<typename T> struct Device {
    T* p;
    size_t count;
    explicit Device(size_t n): count(n) { CU(cudaMalloc(&p,n*sizeof(T))); }
    ~Device() {cudaFree(p);}
    Device(const Device&)=delete;
    void upload(const T* a,cudaStream_t st) {
        CU(cudaMemcpyAsync(p,a,sizeof(T)*count,cudaMemcpyHostToDevice,st));
    }
    void copy(const Device<T>& x,cudaStream_t st) {
        check(x.count==count,"D2D size");
        CU(cudaMemcpyAsync(p,x.p,count*sizeof(T),cudaMemcpyDeviceToDevice,st));
    }
};

__host__ __device__ uint32_t word(int g,int j) {
    uint32_t x=uint32_t(g)*uint32_t(Words)+uint32_t(j)+12345u;
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu;
    return x^(x>>16);
}

// Dense slab: N*K sources, N*K destinations, N counts. Pack a bounded
// prefix per row on GPU; unseen excess triggers a full-plan fallback.
__global__ void pack64(const int* plan,int* out) {
    int r=blockIdx.x, j=threadIdx.x;
    int n=plan[2*Slots+r];
    if(j==0) out[2*Cap*N+r]=n;
    if(j<n) {
        out[r*Cap+j]=plan[r*K+j];
        out[N*Cap+r*Cap+j]=plan[Slots+r*K+j];
    }
}

// Validate the resolved physical indices and every changed word against the
// independently constructed request-level schedule, outside the timer.
__global__ void audit(const int* logical,const int* ref,const int* plan,const int* idx,
                      const int* attn,const int* valid,const int* tags,
                      const uint32_t* hot,unsigned* err) {
    int n=blockIdx.x*blockDim.x+threadIdx.x;
    if(n<Slots) {
        int r=n/K, k=n%K, tok=logical[n];
        int off=tok<S ? tok : ref[r*M+k/P];
        int dest=P+r*S+off, src=P+r*H+tok;
        if(idx[n]!=dest || attn[n]!=dest || tags[r*S+off]!=src) atomicAdd(err,1u);
        if(tok>=S) {
            int c=r*K+k/P;
            if(plan[c]!=src || plan[Slots+c]!=dest) atomicAdd(err,1u);
        }
        if(k==0 && (valid[r]!=K || plan[2*Slots+r]!=M)) atomicAdd(err,1u);
    }
    if(n<N*M*Words) {
        int i=n/Words,r=i/M,j=n%Words;
        int tok=logical[r*K+(i%M)*P];
        int d=P+r*S+ref[i];
        if(hot[d*Words+j]!=word(P+r*H+tok,j)) atomicAdd(err,1u);
    }
}
__global__ void audit_pool(const uint32_t* hot,const int* tags,unsigned* err) {
    int n=blockIdx.x*blockDim.x+threadIdx.x;
    if(n>=DRows*Words) return;
    int row=n/Words;
    uint32_t value=row<P ? 0xa5a5a5a5u : word(tags[row-P],n%Words);
    if(hot[n]!=value) atomicAdd(err,1u);
}

struct Descriptors {
    vector<const void*> from;
    vector<void*> to;
    vector<size_t> sizes;
    int used=0, total=0;
    cudaMemcpyAttributes attrs{};
    size_t offset=0;
    explicit Descriptors(int n):from(n),to(n),sizes(n) {
        attrs.srcAccessOrder=cudaMemcpySrcAccessOrderStream;
    }
    void make(const int* plan,int pitch,char* host,char* hot) {
        const int* dest=plan+N*pitch;
        const int* count=dest+N*pitch;
        used=total=0;
        for(int r=0;r<N;r++) {
            const int n=count[r];
            check(n>=0 && n<=pitch,"invalid count");
            total+=n;
            for(int j=0;j<n;j++) {
                int pos=r*pitch+j, x=plan[pos], y=dest[pos];
                check(x>=P && x<HRows && y>=P && y<DRows,"invalid mapped row");
                if(j && x==plan[pos-1]+1 && y==dest[pos-1]+1) {
                    sizes[used-1]+=W;
                } else {
                    from[used]=host+x*W;
                    to[used]=hot+y*W;
                    sizes[used++]=W;
                }
            }
        }
    }
    void issue(cudaStream_t st) {
        if(used) CU(cudaMemcpyBatchAsync(to.data(),from.data(),sizes.data(),used,&attrs,&offset,1,st));
    }
};

struct Trace {
    // The timed code sees logical[], never this CPU reference. Only the
    // explicitly marked clairvoyant control is allowed a prebuilt list.
    vector<int> logical, expected, rank, initial_lru, last_tags, view;
    vector<Descriptors> known;
    vector<int> joint;
    uint64_t source_hash, dest_hash;
    Trace(int seed,int sp,int dp,char* h,char* d):
        logical(Steps*Slots),expected(Steps*N*M),rank(N*S),initial_lru(N*S),
        last_tags(N*S),view(Plen),joint(Steps) {
        vector<int> cold;
        cold.reserve(Steps*N*M);
        for(int r=0;r<N;r++) {
            Rng a(uint64_t(seed)*123456791UL+r), b(uint64_t(seed)*7919011UL+r+17);
            auto start=initial_lru.begin()+r*S;
            iota(start,start+S,0);
            // Sort ranks are programs for 12 real all-hit priming steps.
            for(int group=0;group<K/M;group++) {
                Map dest;
                iota(dest.begin(),dest.end(),0);
                if(dp) shuffle_fixed(dest,b);
                for(int i=0;i<M;i++)
                    start[group*M+i]=dp==2 ? dest[i]*P+group : group*M+dest[i];
            }
            vector<int> used(S);
            for(int i=0;i<S;i++) {
                check(start[i]>=0 && start[i]<S && !used[start[i]]++,"slot permutation");
                rank[r*S+start[i]]=i;
                last_tags[r*S+i]=P+r*H+i;
            }
            int shift=a()%((H-S)/M);
            vector<int> seen(H);
            for(int t=0;t<Steps;t++) {
                Map ix; iota(ix.begin(),ix.end(),0);
                if(sp) shuffle_fixed(ix,a);
                // Same set in packed/perm. The spread arm touches M pages.
                int group=(t+shift)%((H-S)/M);
                for(int i=0;i<M;i++) {
                    int tok=S+(sp==2 ? ix[i]*P+(group%P) : M*group+ix[i]);
                    check(tok<H && !seen[tok]++,"new ids must miss");
                    int slot=start[t*M+i];
                    expected[(t*N+r)*M+i]=slot;
                    last_tags[r*S+slot]=P+r*H+tok;
                    cold.push_back(tok);
                    int off=(t*N+r)*K+P*i;
                    logical[off]=tok;
                    for(int j=1;j<P;j++) logical[off+j]=Ring+i*(P-1)+j-1;
                }
            }
        }
        source_hash=digest(cold); dest_hash=digest(expected);
        for(int t=0;t<Steps;t++) {
            for(int r=0;r<N;r++) {
                for(int i=0;i<M;i++) {
                    view[r*Cap+i]=P+r*H+logical[(t*N+r)*K+i*P];
                    view[N*Cap+r*Cap+i]=P+r*S+expected[(t*N+r)*M+i];
                }
                view[2*N*Cap+r]=M;
            }
            known.emplace_back(N*M);
            known.back().make(view.data(),Cap,h,d);
            joint[t]=known.back().used;
        }
    }
};

struct Sample {
    double wall=0, returned=0, built=0, submitted=0, tail=0;
    int ndesc=0, read_bytes=0;
};

struct Bench {
    cudaStream_t io,consumer;
    cudaEvent_t ready,points[6];
    cudaGraphExec_t exec[METHODS]{};
    cudaGraphExec_t ideal[Steps]{};
    char *host=nullptr,*mapped=nullptr;
    int *pinned=nullptr;
    Device<char> hot{DRows*W}, image{DRows*W};
    Device<int> table{N*S/P}, host_table{N*H/P}, req{N}, state{N}, nvalid{1};
    Device<int> logical{Slots}, inputs{Steps*Slots}, reference{Steps*N*M};
    Device<int> indices{Slots},attention{Slots},valid{N}, tags{N*S}, initial{N*S};
    Device<int16_t> lru{N*S}, saved{N*S};
    Device<int> plan{Flen},small{Plen};
    Device<unsigned> errors{1};
    Descriptors list{Slots};
    int hash_size,smem;
    Bench() {
        CU(cudaStreamCreateWithFlags(&io,cudaStreamNonBlocking));
        CU(cudaStreamCreateWithFlags(&consumer,cudaStreamNonBlocking));
        CU(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
        for(auto& e:points) CU(cudaEventCreate(&e));
        CU(cudaHostAlloc(&host,HRows*W,cudaHostAllocMapped));
        CU(cudaHostGetDevicePointer(&mapped,host,0));
        CU(cudaMallocHost(&pinned,Flen*sizeof(int)));
        for(int r=0;r<HRows;r++)
            for(int j=0;j<Words;j++) reinterpret_cast<uint32_t*>(host)[r*Words+j]=word(r,j);
        vector<int> ids(N),tbl(N*S/P),htbl(N*H/P);
        iota(ids.begin(),ids.end(),0); iota(tbl.begin(),tbl.end(),1);
        iota(htbl.begin(),htbl.end(),1);
        int n=N;
        req.upload(ids.data(),io); state.upload(ids.data(),io); nvalid.upload(&n,io);
        table.upload(tbl.data(),io); host_table.upload(htbl.data(),io);
        CU(cudaMemsetAsync(plan.p,0xff,Flen*4,io));
        CU(cudaMemsetAsync(small.p,0xff,Plen*4,io));
        CU(cudaStreamSynchronize(io));
        int limit;
        CU(cudaDeviceGetAttribute(&limit,cudaDevAttrMaxSharedMemoryPerBlockOptin,0));
        const int fixed=4*(3*(S/32)+2+resident::kResidencyCounters)+2*S;
        hash_size=min(resident::kHashLoadInverse*K+1,(limit-fixed)/8);
        smem=fixed+8*hash_size;
        check(hash_size>K,"insufficient shared memory");
        if(smem>48*1024) CU(cudaFuncSetAttribute(resident::hisparse_resolve_residency_kernel<P>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,smem));
        cerr<<"hash_size="<<hash_size<<" smem="<<smem<<"\n";
    }

    // Equivalent to the CUDA specialization in vLLM's Torch wrapper:
    // one decode query per request, optional resident device table absent.
    void resolve() {
        resident::hisparse_resolve_residency_kernel<P><<<N,1024,smem,io>>>(
            table.p,logical.p,req.p,host_table.p,nullptr,valid.p,
            plan.p,plan.p+Slots,plan.p+2*Slots,indices.p,attention.p,tags.p,
            lru.p,nullptr,state.p,N,HRows,S/P,P,K,S,hash_size,K,S,P,
            H/P,N,H/P,P,0,0,0,0,K,K,1,nvalid.p);
        CU(cudaGetLastError());
    }
    void gather(int which) {
        int *src=plan.p,*dst=plan.p+Slots,*counts=plan.p+2*Slots;
        dim3 grid(N,2);
        if(which==WIDE) {
            wide<<<dim3(N,8),512,0,io>>>(mapped,hot.p,src,dst,counts,K,W,HRows);
        } else {
            auto fn=which==MAIN ? base::hisparse_gather_compact_kernel :
                                   candidate::hisparse_gather_compact_kernel;
            fn<<<grid,512,0,io>>>(mapped,hot.p,src,dst,counts,HRows,DRows,W,P*W,P,K,N);
        }
        CU(cudaGetLastError());
    }
    void prepare(const Trace& tr) {
        CU(cudaMemsetAsync(hot.p,0xa5,DRows*W,io));
        CU(cudaMemsetAsync(tags.p,0xff,N*S*4,io));
        vector<int16_t> order(N*S);
        for(int r=0;r<N;r++) iota(order.begin()+r*S,order.begin()+(r+1)*S,int16_t(0));
        lru.upload(order.data(),io);
        vector<int> tmp(Slots);
        // Fill the initially empty hot cache via two ordinary all-miss steps.
        // Stable-partition it via all-hit Top-K requests on successive rank bits.
        for(int bit=-2;bit<12;bit++) {
            int n=0;
            for(int r=0;r<N;r++) {
                for(int j=0;j<S;j++) {
                    bool pick=bit<0 ? j/K==bit+2 : ((tr.rank[r*S+j]>>bit)&1);
                    if(pick) tmp[n++]=j;
                }
                check(n==(r+1)*K,"priming count");
            }
            logical.upload(tmp.data(),io);
            resolve(); gather(MAIN);
            CU(cudaStreamSynchronize(io));
        }
        vector<int> ids(N*S);
        CU(cudaMemcpy(ids.data(),tags.p,N*S*4,cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(order.data(),lru.p,N*S*2,cudaMemcpyDeviceToHost));
        for(int j=0;j<N*S;j++) {
            check(ids[j]==P+(j/S)*H+j%S,"initial residency");
            check(order[j]==tr.initial_lru[j],"initial LRU");
        }
        image.copy(hot,io); initial.copy(tags,io); saved.copy(lru,io);
        inputs.upload(tr.logical.data(),io); reference.upload(tr.expected.data(),io);
        CU(cudaStreamSynchronize(io));
    }
    void reset() {
        tags.copy(initial,io); lru.copy(saved,io); hot.copy(image,io);
        CU(cudaMemsetAsync(errors.p,0,4,io));
        CU(cudaStreamSynchronize(io));
    }
    void stage(int t) {
        // The logical top-k is the input to this experiment. Keep graph
        // pointers stable. No precomputed physical plan is copied here.
        CU(cudaMemcpyAsync(logical.p,inputs.p+t*Slots,Slots*4,cudaMemcpyDeviceToDevice,io));
        CU(cudaStreamSynchronize(io));
    }
    void pack() {
        pack64<<<N,Cap,0,io>>>(plan.p,small.p);
        CU(cudaGetLastError());
    }
    void download(bool packed) {
        CU(cudaMemcpyAsync(pinned,packed ? small.p : plan.p,(packed ? Plen : Flen)*4,
                           cudaMemcpyDeviceToHost,io));
    }
    bool overflow() const {
        for(int i=0;i<N;i++) if(pinned[2*N*Cap+i]>Cap) return true;
        return false;
    }
    void launch(int a,Descriptors* oracle) {
        resolve();
        if(a<=WIDE) gather(a);
        else if(a==KNOWN) oracle->issue(io);
        else {
            if(a==SMALL) pack();
            download(a==SMALL);
        }
    }
    void capture(cudaGraphExec_t& e,int a,Descriptors* oracle) {
        if(e) CU(cudaGraphExecDestroy(e));
        cudaGraph_t g;
        CU(cudaStreamBeginCapture(io,cudaStreamCaptureModeThreadLocal));
        launch(a,oracle);
        CU(cudaStreamEndCapture(io,&g));
        CU(cudaGraphInstantiate(&e,g,0));
        CU(cudaGraphUpload(e,io));
        CU(cudaGraphDestroy(g));
    }
    void graphs(Trace& tr) {
        if(!exec[0]) for(int a=0;a<KNOWN;a++) capture(exec[a],a,nullptr);
        // One impossible-in-production graph per step gives the known-list
        // control its best chance. The live paths each use one reusable graph.
        for(int t=0;t<Steps;t++) capture(ideal[t],KNOWN,&tr.known[t]);
        CU(cudaStreamSynchronize(io));
    }
    void wait_ready() {
        CU(cudaEventRecord(ready,io));
        CU(cudaStreamWaitEvent(consumer,ready));
        CU(cudaStreamSynchronize(consumer));
    }
    Sample step(int a,bool graph,int t,Trace& tr) {
        Sample out;
        auto t0=Timer::now();
        if(graph) CU(cudaGraphLaunch(a==KNOWN ? ideal[t] : exec[a],io));
        else launch(a,a==KNOWN ? &tr.known[t] : nullptr);
        if(a==FULL || a==SMALL) {
            CU(cudaStreamSynchronize(io));
            bool bounded=a==SMALL;
            out.read_bytes=4*(bounded ? Plen : Flen);
            if(bounded && overflow()) {
                download(false); CU(cudaStreamSynchronize(io));
                out.read_bytes+=4*Flen;
                bounded=false;
            }
            auto t1=Timer::now();
            list.make(pinned,bounded ? Cap : K,host,hot.p);
            auto t2=Timer::now();
            list.issue(io);
            auto t3=Timer::now();
            wait_ready();
            auto t4=Timer::now();
            out.wall=elapsed(t0,t4); out.returned=elapsed(t0,t1); out.built=elapsed(t1,t2);
            out.submitted=elapsed(t2,t3); out.tail=elapsed(t3,t4);
            out.ndesc=list.used;
            check(list.total==N*M && list.used==tr.joint[t],"wrong host list");
        } else {
            wait_ready();
            out.wall=elapsed(t0,Timer::now());
            if(a==KNOWN) out.ndesc=tr.joint[t];
        }
        return out;
    }
    void validate(int t) {
        audit<<<(N*M*Words+255)/256,256,0,io>>>(logical.p,reference.p+t*N*M,plan.p,
            indices.p,attention.p,valid.p,tags.p,reinterpret_cast<uint32_t*>(hot.p),errors.p);
        CU(cudaGetLastError());
    }
    void final_check(const Trace& tr) {
        audit_pool<<<(DRows*Words+255)/256,256,0,io>>>(reinterpret_cast<uint32_t*>(hot.p),tags.p,errors.p);
        CU(cudaGetLastError());
        CU(cudaStreamSynchronize(io));
        unsigned wrong=0;
        CU(cudaMemcpy(&wrong,errors.p,4,cudaMemcpyDeviceToHost));
        check(wrong==0,"incorrect output or mapping");
        vector<int> ids(N*S);
        vector<int16_t> order(N*S);
        CU(cudaMemcpy(ids.data(),tags.p,N*S*4,cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(order.data(),lru.p,N*S*2,cudaMemcpyDeviceToHost));
        check(ids==tr.last_tags,"incorrect final ownership");
        for(int r=0;r<N;r++) for(int i=0;i<S;i++) {
            int pos=i<Ring ? (i+Steps*M)%Ring : i;
            check(order[r*S+i]==tr.initial_lru[r*S+pos],"incorrect final LRU");
        }
    }
    // Event probes in a separate untimed rollout. No timestamp events
    // from this function occur inside the primary measurements.
    void probe(Trace& tr,int seed,int cell,int s,int d,ostream& diag) {
        reset();
        for(int t=0;t<Steps;t++) {
            stage(t);
            bool clipped=t%2;
            CU(cudaEventRecord(points[0],io));
            resolve();
            CU(cudaEventRecord(points[1],io));
            if(clipped) pack();
            CU(cudaEventRecord(points[2],io));
            download(clipped);
            CU(cudaEventRecord(points[3],io));
            CU(cudaStreamSynchronize(io));
            list.make(pinned,clipped?Cap:K,host,hot.p);
            check(list.used==tr.joint[t] && list.total==N*M,"probe list mismatch");
            CU(cudaEventRecord(points[4],io));
            list.issue(io);
            CU(cudaEventRecord(points[5],io));
            wait_ready();
            auto dt=[&](int i){float v=0;CU(cudaEventElapsedTime(&v,points[i],points[i+1]));return v*1000.;};
            diag<<seed<<','<<cell<<','<<patterns[s]<<','<<patterns[d]<<','<<t<<','
                <<methods[clipped?SMALL:FULL]<<','<<dt(0)<<','<<dt(1)<<','<<dt(2)<<','<<dt(4)<<'\n';
            validate(t);
        }
        final_check(tr);
    }

    // Edge checks for the bounded sidecar include overflow and a zero-copy step.
    void edge_checks() {
        vector<int> p(Flen,-1);
        for(int n:{0,1,31,32,64,65,K}) {
            for(int r=0;r<N;r++) {
                int active=(r==0 || r%2==0) ? n : n/2;
                p[2*Slots+r]=active;
                for(int j=0;j<active;j++) {
                    p[r*K+j]=P+r*H+j;
                    p[Slots+r*K+j]=P+r*S+j;
                }
            }
            plan.upload(p.data(),io);
            pack(); download(true); CU(cudaStreamSynchronize(io));
            check(overflow()==(n>Cap),"fallback flag");
            if(overflow()) {download(false); CU(cudaStreamSynchronize(io));}
            int pitch=n>Cap ? K:Cap;
            list.make(pinned,pitch,host,hot.p);
            check(list.total==(N/2)*(n+n/2),"fallback total");
            for(int r=0;r<N;r++) {
                check(pinned[2*N*pitch+r]==p[2*Slots+r],"fallback count");
                for(int j=0;j<p[2*Slots+r];j++) {
                    check(pinned[r*pitch+j]==p[r*K+j] &&
                          pinned[N*pitch+r*pitch+j]==p[Slots+r*K+j],"fallback ids");
                }
            }
            CU(cudaMemsetAsync(hot.p,0xa5,DRows*W,io));
            list.issue(io); wait_ready();
            for(int r=0;r<N;r++) {
                int m=p[2*Slots+r];
                for(int j:{0,max(0,m-1),m}) {
                    uint32_t v;
                    CU(cudaMemcpy(&v,hot.p+(P+r*S+j)*W,4,cudaMemcpyDeviceToHost));
                    check(v==(j<m ? word(P+r*H+j,0):0xa5a5a5a5u),"fallback write");
                }
            }
        }
        cerr<<"pack64 counts and sample payload checks passed: 0 1 31 32 64 65 2048\n";
    }
    ~Bench() {
        for(auto e:exec) if(e) cudaGraphExecDestroy(e);
        for(auto e:ideal) if(e) cudaGraphExecDestroy(e);
        cudaFreeHost(host); cudaFreeHost(pinned);
        for(auto e:points) cudaEventDestroy(e);
        cudaEventDestroy(ready); cudaStreamDestroy(consumer); cudaStreamDestroy(io);
    }
};

void campaign(int first,int amount,ostream& diag) {
    CU(cudaSetDevice(0));
    cudaDeviceProp dev{}; CU(cudaGetDeviceProperties(&dev,0));
    int driver,rt; CU(cudaDriverGetVersion(&driver)); CU(cudaRuntimeGetVersion(&rt));
    size_t free,total; CU(cudaMemGetInfo(&free,&total));
    check(free>size_t(1800)*1024*1024 && dev.canMapHostMemory && dev.unifiedAddressing,"need 1800 MiB headroom and UVA");
    cerr<<"device="<<dev.name<<" sm="<<dev.major<<dev.minor<<" driver_api="<<driver<<" runtime="<<rt<<"\n";
    Bench b;
    b.edge_checks();
    cout<<fixed<<setprecision(3);
    diag<<fixed<<setprecision(3);
    cout<<"seed,cell,src,dst,src_hash,dst_hash,mode,order,arm,step,warm,miss_rows,hits,payload_bytes,joint_runs,descriptors,return_bytes,wall_us,return_us,build_us,submit_us,tail_us\n";
    diag<<"seed,cell,src,dst,step,arm,resolve_us,pack_interval_us,readback_us,batch_us\n";
    int checks=0,records=0,rollouts=0;
    for(int seed=first;seed<first+amount;seed++) {
        Rng rng(0x6b5b136891a3ULL*seed);
        array<int,9> cells;
        iota(cells.begin(),cells.end(),0);
        shuffle_fixed(cells,rng);
        for(int c=0;c<9;c++) {
            int s=cells[c]/3,d=cells[c]%3;
            Trace tr(seed,s,d,b.host,b.hot.p);
            b.prepare(tr);
            b.graphs(tr);
            if(seed==first && c==0) {
                // Negative control: resolve step 0 but replay step 1's copy list.
                b.reset();
                b.stage(0);
                b.step(KNOWN,true,1,tr);
                b.validate(0);
                CU(cudaStreamSynchronize(b.io));
                unsigned mismatch=0;
                CU(cudaMemcpy(&mismatch,b.errors.p,4,cudaMemcpyDeviceToHost));
                check(mismatch>0,"stale graph went undetected");
                cerr<<"stale-list negative control detected "<<mismatch<<" mismatches\n";
            }
            array<int,2*METHODS> order;
            iota(order.begin(),order.end(),0);
            shuffle_fixed(order,rng);
            for(int i=0;i<2*METHODS;i++) {
                int a=order[i]%METHODS;
                bool g=order[i]>=METHODS;
                b.reset();
                array<Sample,Steps> samples{};
                for(int t=0;t<Steps;t++) {
                    b.stage(t);
                    samples[t]=b.step(a,g,t,tr);
                    b.validate(t);
                    checks++;
                }
                b.final_check(tr);
                rollouts++;
                for(int t=0;t<Steps;t++) {
                    const auto& x=samples[t];
                    cout<<seed<<','<<c<<','<<patterns[s]<<','<<patterns[d]<<','<<tr.source_hash
                        <<','<<tr.dest_hash<<','<<(g?"graph":"eager")<<','<<i<<','<<methods[a]
                        <<','<<t<<','<<(t<4)<<','<<N*M<<','<<N*Stable<<','<<N*M*W<<','<<tr.joint[t]
                        <<','<<x.ndesc<<','<<x.read_bytes<<','<<x.wall<<','<<x.returned<<','<<x.built
                        <<','<<x.submitted<<','<<x.tail<<'\n';
                    records++;
                }
            }
            b.probe(tr,seed,c,s,d,diag);
            cout.flush(); diag.flush(); check(bool(cout)&&bool(diag),"output failed");
        }
        cerr<<"seed="<<seed<<" step_checks="<<checks<<" final_state_checks="<<rollouts
            <<" records="<<records<<"\n";
    }
    cerr<<"complete\n";
}
}  // namespace r6

int main(int argc,char**argv) try {
    check(argc==4,"dynamic FIRST_SEED SEEDS DIAGNOSTICS_CSV");
    int start=stoi(argv[1]),n=stoi(argv[2]);
    check(start>0 && n>0 && n<=256,"seed range");
    ofstream diag(argv[3]);
    check(bool(diag),"diagnostic log");
    r6::campaign(start,n,diag);
    return 0;
} catch(const exception& e) {cerr<<"ERROR "<<e.what()<<"\n";return 1;}

// Round 5. Only the runner and Wide are local. The two includes are produced
// from pinned, independently verified vLLM source blobs by prepare.py.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace base {
#include "v_main.cuh"
}
namespace candidate {
#include "v_pr.cuh"
}

#define CU(x) do { auto err_ = (x); if (err_ != cudaSuccess) { \
  throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(err_)); } } while (0)

using namespace std;
using Timer = chrono::steady_clock;
using Rng = mt19937_64;
constexpr int N = 32, K = 2048, M = 32, W = 1152, P = 64, Slots = N*K;
constexpr size_t Bytes = size_t(Slots)*W;
constexpr int Arms = 4, Patterns = 5;
const char* kind[] = {"packed", "perm", "runs4", "pages", "random"};
const char* arm[] = {"main", "pr77386", "wide", "batch"};
static_assert(K == P*M && M%4 == 0 && W%16 == 0);
void check(bool ok, const char *what) { if (!ok) throw runtime_error(what); }
template<class T> void shuffle_fixed(T& a, Rng& rng) {
    for (size_t i = a.size(); i > 1; --i) swap(a[i-1], a[rng()%i]);
}
uint64_t digest(const vector<int>& ids) {
    uint64_t h = 14695981039346656037ULL;
    for (int v : ids) h = (h ^ uint32_t(v)) * 1099511628211ULL;
    return h;
}

// Four warps cooperate on one payload. Same device-resident compact plan as
// vLLM. Launch uses only the tensor shape, never the CPU value of a count.
__global__ void wide(const char* h, char* d, const int* src, const int* dst,
                     const int* counts, int k, int width, int slots) {
    const int r = blockIdx.x;
    const int lane = threadIdx.x % 128;
    for (int i = blockIdx.y*4 + threadIdx.x/128; i < min(k, counts[r]); i += gridDim.y*4) {
        const int a = src[r*k+i], b = dst[r*k+i];
        if (a < 0 || b < 0 || b >= slots) continue;
        for (int j = lane; j < width/16; j += 128) {
            uint4 val = a < slots ? __ldcg(reinterpret_cast<const uint4*>(h) + int64_t(a)*(width/16)+j)
                                  : make_uint4(0,0,0,0);
            __stcg(reinterpret_cast<uint4*>(d) + int64_t(b)*(width/16)+j, val);
        }
    }
}

// Each logical miss has a distinct payload. Every word in the destination
// pool must be correct, including poison in untouched rows.
__global__ void compare_all(const uint32_t* hot, const int* inverse, const uint32_t* oracle,
                            unsigned* errors) {
    int word = blockIdx.x*blockDim.x + threadIdx.x;
    if (word >= int(Bytes/4)) return;
    int r = inverse[word/(W/4)];
    uint32_t expected = r < 0 ? 0xa5a5a5a5u : oracle[r*(W/4)+word%(W/4)];
    if (hot[word] != expected) atomicAdd(errors,1u);
}

using Map = array<int,M>;
Map distribution(int p, uint64_t seed, int r, int side) {
    Rng rng(seed*0x9e3779b97f4a7c15ULL + r*317 + side*0x512431f929ULL);
    Map a;
    iota(a.begin(),a.end(),0);
    if (p==1) shuffle_fixed(a,rng);
    if (p==2) {
        // Eight separated four-row runs in eight different pages.
        Map pages = a;
        shuffle_fixed(pages,rng);
        for (int i=0;i<M;i+=4) {
            int s=pages[i/4]*P + 4*(1+rng()%14);
            for (int j=0;j<4;j++) a[i+j]=s+j;
        }
    }
    if (p>=3) {
        // 'pages' and 'random' touch exactly the same slots.
        for (int i=0;i<M;i++) a[i]=P*i+1+rng()%(P-2);
        if (p==4) shuffle_fixed(a,rng);
    }
    for (int &x : a) x += r*K;
    return a;
}

struct Batch {
    vector<void*> dst;
    vector<const void*> src;
    vector<size_t> sizes;
    cudaMemcpyAttributes attr{};
    size_t index = 0;
    Batch() {
        dst.reserve(N*M); src.reserve(N*M); sizes.reserve(N*M);
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    }
    void issue(cudaStream_t stream) {
        CU(cudaMemcpyBatchAsync(dst.data(),src.data(),sizes.data(),dst.size(),&attr,&index,1,stream));
    }
};

struct Run {
    cudaStream_t stream;
    cudaEvent_t start, stop;
    char *host=nullptr,*mapped=nullptr,*hot=nullptr;
    int *src=nullptr,*dst=nullptr,*counts=nullptr,*inv=nullptr;
    uint32_t *payload=nullptr;
    unsigned *errors=nullptr;
    int sruns=0,druns=0;
    uint64_t shash=0,dhash=0;
    Batch batch;
    cudaGraphExec_t exec[Arms]{};
    Run() {
        CU(cudaSetDevice(0));
        cudaDeviceProp prop{}; CU(cudaGetDeviceProperties(&prop,0));
        size_t free_bytes,total; CU(cudaMemGetInfo(&free_bytes,&total));
        check(free_bytes > 1024ULL*1024*1024,"less than 1 GiB free");
        check(prop.canMapHostMemory && prop.unifiedAddressing,"UVA required");
        int drv=0,rt=0; CU(cudaDriverGetVersion(&drv)); CU(cudaRuntimeGetVersion(&rt));
        cerr << "device="<<prop.name<<" sm="<<prop.major<<prop.minor<<" driver_api="<<drv
             <<" runtime="<<rt<<" free_bytes="<<free_bytes<<'\n';
        CU(cudaHostAlloc(&host, Bytes, cudaHostAllocMapped));
        CU(cudaHostGetDevicePointer(&mapped,host,0));
        memset(host,0x3b,Bytes);
        CU(cudaMalloc(&hot, Bytes)); CU(cudaMalloc(&src,Slots*4)); CU(cudaMalloc(&dst,Slots*4));
        CU(cudaMalloc(&counts,N*4)); CU(cudaMalloc(&inv,Slots*4));
        CU(cudaMalloc(&payload,N*M*W)); CU(cudaMalloc(&errors,4));
        CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        CU(cudaEventCreate(&start)); CU(cudaEventCreate(&stop));
    }
    void plan(int sp,int dp,uint64_t seed) {
        vector<int> s(Slots,-1),d(Slots,-1),a(Slots,-1),b(Slots,-1),n(N,M);
        vector<uint32_t> reference(N*M*(W/4));
        Rng data(seed ^ 0xb7accc8361ULL);
        for(auto &v:reference) v=uint32_t(data());
        sruns=druns=0;
        batch.dst.clear(); batch.src.clear(); batch.sizes.clear();
        for (int r=0;r<N;r++) {
            auto h=distribution(sp,seed,r,0),g=distribution(dp,seed,r,1);
            for (int i=0;i<M;i++) {
                int j=r*K+i,x=h[i],y=g[i];
                check(x>=r*K && x<(r+1)*K && y>=r*K && y<(r+1)*K,"row bounds");
                check(a[x]<0 && b[y]<0,"duplicate slot");
                s[j]=x;d[j]=y;a[x]=b[y]=r*M+i;
                memcpy(host+x*W,&reference[(r*M+i)*(W/4)],W);
                bool sc=i>0 && h[i-1]+1==x, dc=i>0 && g[i-1]+1==y;
                sruns += !sc; druns += !dc;
                if(sc && dc) batch.sizes.back()+=W;
                else {
                    batch.dst.push_back(hot+y*W);
                    batch.src.push_back(host+x*W);
                    batch.sizes.push_back(W);
                }
            }
        }
        shash=digest(s); dhash=digest(d);
        check(accumulate(batch.sizes.begin(),batch.sizes.end(),size_t(0))==N*M*W,"bytes");
        CU(cudaMemcpyAsync(src,s.data(),Slots*4,cudaMemcpyHostToDevice,stream));
        CU(cudaMemcpyAsync(dst,d.data(),Slots*4,cudaMemcpyHostToDevice,stream));
        CU(cudaMemcpyAsync(counts,n.data(),N*4,cudaMemcpyHostToDevice,stream));
        CU(cudaMemcpyAsync(inv,b.data(),Slots*4,cudaMemcpyHostToDevice,stream));
        CU(cudaMemcpyAsync(payload,reference.data(),N*M*W,cudaMemcpyHostToDevice,stream));
        CU(cudaStreamSynchronize(stream));
    }
    void submit(int a) {
        if (a==0) base::invoke(mapped,hot,src,dst,counts,Slots,W,K,N,stream);
        if (a==1) candidate::invoke(mapped,hot,src,dst,counts,Slots,W,K,N,stream);
        if (a==2) wide<<<dim3(N,8),512,0,stream>>>(mapped,hot,src,dst,counts,K,W,Slots);
        if (a==3) batch.issue(stream);
        CU(cudaGetLastError());
    }
    void capture() {
        for (int a=0;a<Arms;a++) {
            if (exec[a]) CU(cudaGraphExecDestroy(exec[a]));
            cudaGraph_t g;
            CU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            submit(a);
            CU(cudaStreamEndCapture(stream,&g));
            CU(cudaGraphInstantiate(&exec[a],g,0));
            CU(cudaGraphDestroy(g));
        }
    }
    void issue(int a,bool graph) {
        if (graph) CU(cudaGraphLaunch(exec[a],stream));
        else submit(a);
    }
    void validate(int a,bool graph) {
        CU(cudaMemsetAsync(hot,0xa5,Bytes,stream));
        issue(a,graph);
        CU(cudaMemsetAsync(errors,0,4,stream));
        compare_all<<<Bytes/(4*256),256,0,stream>>>(reinterpret_cast<uint32_t*>(hot),inv,payload,errors);
        CU(cudaGetLastError());
        unsigned n=0;
        CU(cudaMemcpyAsync(&n,errors,4,cudaMemcpyDeviceToHost,stream));
        CU(cudaStreamSynchronize(stream));
        if(n) throw runtime_error(string(arm[a])+" wrong words "+to_string(n));
    }
    array<double,2> time(int a,bool graph,int reps) {
        for(int k=0;k<3;k++) issue(a,graph);
        CU(cudaStreamSynchronize(stream));
        auto t=Timer::now();
        CU(cudaEventRecord(start,stream));
        for(int k=0;k<reps;k++) issue(a,graph);
        CU(cudaEventRecord(stop,stream));
        CU(cudaEventSynchronize(stop));
        auto t1=Timer::now();
        float ms=0;
        CU(cudaEventElapsedTime(&ms,start,stop));
        return {1000.*ms/reps,chrono::duration<double,micro>(t1-t).count()/reps};
    }
    ~Run() {
        for (auto x:exec) if(x) cudaGraphExecDestroy(x);
        cudaStreamDestroy(stream); cudaEventDestroy(start); cudaEventDestroy(stop);
        cudaFree(src); cudaFree(dst); cudaFree(counts); cudaFree(inv);
        cudaFree(hot); cudaFree(payload); cudaFree(errors); cudaFreeHost(host);
    }
};

int main(int argc,char**argv) try {
    check(argc==5,"locality FIRST_SEED SEEDS PASSES REPS");
    int first=stoi(argv[1]), seeds=stoi(argv[2]),passes=stoi(argv[3]),reps=stoi(argv[4]);
    check(first>0 && seeds>0 && passes>0 && reps>0,"arguments must be positive");
    Run run;
    unsigned checks=0, records=0;
    cout<<"seed,cell,src,dst,src_hash,dst_hash,src_runs,dst_runs,joint_runs,bytes,hits,total,mode,pass,order,arm,reps,event_us,wall_us\n";
    cout<<fixed<<setprecision(6);
    for (int seed=first;seed<first+seeds;seed++) {
        Rng rand(uint64_t(seed)*0x52cc1dfac2ULL);
        vector<int> cells(Patterns*Patterns);
        iota(cells.begin(),cells.end(),0);
        shuffle_fixed(cells,rand);
        for(int c=0;c<int(cells.size());c++) {
            int s=cells[c]/Patterns,d=cells[c]%Patterns;
            run.plan(s,d,seed);
            run.capture();
            for (int graph=0;graph<2;graph++) for(int a=0;a<Arms;a++) {
                run.validate(a,graph); ++checks;
            }
            for(int p=0;p<passes;p++) {
                array<int,8> order{0,1,2,3,4,5,6,7};
                shuffle_fixed(order,rand);
                for (int pos=0;pos<8;pos++) {
                    int a=order[pos]%Arms; bool g=order[pos]>=Arms;
                    auto t=run.time(a,g,reps);
                    cout<<seed<<','<<c<<','<<kind[s]<<','<<kind[d]<<','<<run.shash<<','<<run.dhash
                        <<','<<run.sruns<<','<<run.druns<<','<<run.batch.sizes.size()
                        <<','<<N*M*W<<','<<N*(K-M)<<','<<N*K<<','<<(g?"graph":"eager")
                        <<','<<p<<','<<pos<<','<<arm[a]<<','<<reps<<','<<t[0]<<','<<t[1]<<'\n';
                    ++records;
                }
            }
            cout.flush(); check(bool(cout),"output write failed");
        }
        cerr<<"seed="<<seed<<" cumulative_checks="<<checks<<" records="<<records<<"\n";
    }
    cerr<<"complete\n";
    return 0;
} catch (const exception& e) { cerr<<"ERROR "<<e.what()<<"\n"; return 1; }

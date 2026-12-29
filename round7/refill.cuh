#pragma once

namespace overlap {
using namespace r6;

enum Move { UPSTREAM, READ_FIRST, BOUND16, WIDE4, TILES, BUNDLE, BUNDLE16, MOVERS };
enum Load { IDLE, ATTN, GEMM, COMBINED, PIPELINE, WORKS };
enum Order { PARALLEL, SERIAL, ALONE };
const char* moves[]={"main","pr77386","bound16","wide","tiles","bundle","bundle16"};
const char* works[]={"idle","attn","gemm","combined","pipeline"};
const char* orders[]={"parallel","serial","alone"};

constexpr int TileRows=32, TiledStride=K/TileRows;

// A warp summarizes each group of up to 32 entries. Only jointly aligned
// ascending spans use flattened copying. A negative start means scatter.
// The owner builds the summaries once, directly from the compact device list.
__global__ void plan_tiles(const int* __restrict__ plan,int2* tiles) {
    int r=blockIdx.x, first=threadIdx.x/32, lane=threadIdx.x%32;
    int count=min(K,max(0,plan[2*Slots+r]));
    for(int t=first;t*TileRows<count;t+=blockDim.x/32) {
        int pos=r*K+t*TileRows+lane;
        int x=plan[pos], y=plan[Slots+pos];
        int x0=__shfl_sync(0xffffffff,x,0),y0=__shfl_sync(0xffffffff,y,0);
        int size=min(TileRows,count-t*TileRows);
        bool fits=x0>=0 && int64_t(x0)+size<=HRows && y0>=0 && int64_t(y0)+size<=DRows;
        bool span=__all_sync(0xffffffff,lane>=size||(fits && x==x0+lane && y==y0+lane));
        if(!lane) tiles[r*TiledStride+t]=span?make_int2(x0,y0):make_int2(-1,-1);
    }
}

__global__ void tile_copy(const char* __restrict__ src,char* __restrict__ dst,
                          const int* __restrict__ plan,const int2* __restrict__ tiles) {
    int r=blockIdx.x, tid=threadIdx.x;
    int count=min(K,max(0,plan[2*Slots+r]));
    for(int t=0;t*TileRows<count;t++) {
        int2 xy=tiles[r*TiledStride+t];
        int size=min(TileRows,count-t*TileRows);
        if(xy.x>=0) {
            const uint4* h=reinterpret_cast<const uint4*>(src+xy.x*W);
            uint4* d=reinterpret_cast<uint4*>(dst+xy.y*W);
            for(int i=tid;i<size*(W/16);i+=blockDim.x) __stcg(d+i,__ldcg(h+i));
        } else {
            for(int i=tid/32;i<size;i+=blockDim.x/32) {
                int j=r*K+t*TileRows+i;
                candidate::load_hot_row_warp(tid%32,src,dst,plan[j],plan[Slots+j],
                                            HRows,DRows,W,P*W,P);
            }
        }
    }
}

__global__ void check_plane(const uint32_t* hot,const int* tags,unsigned* errors,int layer) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=DRows*Words) return;
    int r=i/Words;
    uint32_t v=r<P?0xa5a5a5a5u:word(tags[r-P]+layer*HRows,i%Words);
    if(hot[i]!=v) atomicAdd(errors,1u);
}

struct Plane {
    char *host=nullptr,*mapped=nullptr;
    Device<char> data{DRows*W},initial{DRows*W};
    int layer;
    explicit Plane(int l):layer(l) {
        CU(cudaHostAlloc(&host,HRows*W,cudaHostAllocMapped));
        CU(cudaHostGetDevicePointer(&mapped,host,0));
        for(int g=0;g<HRows;g++) for(int j=0;j<Words;j++)
            reinterpret_cast<uint32_t*>(host)[g*Words+j]=word(g+l*HRows,j);
        // Corresponds to the leader's two fill steps. Radix priming moves
        // LRU entries only, leaving the follower payloads in this layout.
        CU(cudaMemset(initial.p,0xa5,P*W));
        CU(cudaMemcpy2D(initial.p+P*W,S*W,host+P*W,H*W,S*W,N,cudaMemcpyHostToDevice));
    }
    void fill(Bench& b,int which,int2* tiles) {
        int* plan=b.plan.p;
        if(which==TILES) {
            tile_copy<<<N,256,0,b.io>>>(mapped,data.p,plan,tiles);
        } else if(which==WIDE4) {
            wide<<<dim3(N,8),512,0,b.io>>>(mapped,data.p,plan,plan+Slots,plan+2*Slots,K,W,HRows);
        } else {
            // Same upstream grid-stride body with a smaller x dimension
            // for bound16. It limits blocks, not guaranteed SM occupancy.
            dim3 grid(which==BOUND16?8:N,2);
            auto fn=which==READ_FIRST?candidate::hisparse_gather_compact_kernel:
                                      base::hisparse_gather_compact_kernel;
            fn<<<grid,512,0,b.io>>>(mapped,data.p,plan,plan+Slots,plan+2*Slots,HRows,DRows,W,P*W,P,K,N);
        }
        CU(cudaGetLastError());
    }
    void verify(Bench& b) {
        check_plane<<<(DRows*Words+255)/256,256,0,b.io>>>(
             reinterpret_cast<uint32_t*>(data.p),b.tags.p,b.errors.p,layer);
        CU(cudaGetLastError());
    }
    ~Plane(){cudaFreeHost(host);}
};

// One residency map, three physically distinct KV planes. Like the upstream
// kernel, every warp grid-strides over misses. All follower readiness events
// must wait for the entire kernel, including follower 1.
struct Payloads {
    const char* host[Layers-1];
    char* hot[Layers-1];
};
__global__ void bundle_rows(Payloads planes,const int* __restrict__ plan) {
    const int lane=threadIdx.x%32;
    const int col=blockIdx.y*(blockDim.x/32)+threadIdx.x/32;
    const int stride=gridDim.y*(blockDim.x/32);
    for(int r=blockIdx.x;r<N;r+=gridDim.x) {
        const int count=min(K,max(0,plan[2*Slots+r]));
        for(int i=col;i<count;i+=stride) {
            int x=plan[r*K+i],y=plan[Slots+r*K+i];
            #pragma unroll
            for(int l=0;l<Layers-1;l++)
                base::load_hot_row_warp(lane,planes.host[l],planes.hot[l],
                                        x,y,HRows,DRows,W,P*W,P);
        }
    }
}

struct Pattern {
    int move,work,order;
};

struct System {
    Bench b;
    Math compute{b.consumer};
    Device<int2> tiles{N*TiledStride};
    array<unique_ptr<Plane>,Layers-1> kv;
    cudaEvent_t ready[Layers]{},joined=nullptr;
    cudaGraphExec_t graphs[WORKS][MOVERS][3]{};
    System(){
        for(int l=1;l<Layers;l++) kv[l-1]=make_unique<Plane>(l);
        for(auto& e:ready) CU(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&joined,cudaEventDisableTiming));
        // Initialize cuBLAS outside capture on the actual stream.
        compute.project(0,false);
        CU(cudaStreamSynchronize(b.consumer));
    }
    void reset(){
        b.reset();
        for(auto& f:kv) f->data.copy(f->initial,b.io);
        CU(cudaMemsetAsync(compute.proj.p,0xff,compute.proj.count*4,b.io));
        CU(cudaMemsetAsync(compute.y.p,0xff,compute.y.count*2,b.io));
        CU(cudaStreamSynchronize(b.io));
    }
    void execute(Pattern x) {
        b.resolve();
        b.gather(MAIN); // the same leader in every condition
        CU(cudaEventRecord(ready[0],b.io));
        if(x.order!=ALONE) {
            if(x.move==TILES) {
                plan_tiles<<<N,128,0,b.io>>>(b.plan.p,tiles.p);
                CU(cudaGetLastError());
            }
            if(x.move==BUNDLE || x.move==BUNDLE16) {
                Payloads planes{};
                for(int j=0;j<Layers-1;j++) {
                    planes.host[j]=kv[j]->mapped;
                    planes.hot[j]=kv[j]->data.p;
                }
                bundle_rows<<<dim3(x.move==BUNDLE?N:8,2),512,0,b.io>>>(planes,b.plan.p);
                CU(cudaGetLastError());
                for(int l=1;l<Layers;l++) CU(cudaEventRecord(ready[l],b.io));
            } else {
                for(int l=1;l<Layers;l++) {
                    kv[l-1]->fill(b,x.move,tiles.p);
                    CU(cudaEventRecord(ready[l],b.io));
                }
            }
        }
        if(x.work!=IDLE) {
            int depth=x.work==PIPELINE?Layers:1;
            for(int l=0;l<depth;l++) {
                CU(cudaStreamWaitEvent(b.consumer,ready[x.order==SERIAL?Layers-1:l]));
                if(x.work!=GEMM) compute.attention(b.consumer,l,l==0?b.hot.p:kv[l-1]->data.p,b.attention.p);
                if(x.work!=ATTN) compute.project(l,x.work!=GEMM);
                if(l+1<depth) compute.carry(b.consumer,l);
            }
            CU(cudaEventRecord(joined,b.consumer));
            CU(cudaStreamWaitEvent(b.io,joined));
        }
    }
    void capture(Pattern x) {
        check(!(x.order==ALONE && x.work==PIPELINE),"invalid control");
        auto &e=graphs[x.work][x.move][x.order];
        if(e) return;
        cudaGraph_t g;
        CU(cudaStreamBeginCapture(b.io,cudaStreamCaptureModeThreadLocal));
        execute(x);
        CU(cudaStreamEndCapture(b.io,&g));
        CU(cudaGraphInstantiate(&e,g,0));
        CU(cudaGraphUpload(e,b.io));
        CU(cudaGraphDestroy(g));
        CU(cudaStreamSynchronize(b.io));
    }
    void step(Pattern x,int t) {
        CU(cudaMemcpyAsync(b.logical.p,b.inputs.p+t*Slots,Slots*4,cudaMemcpyDeviceToDevice,b.io));
        CU(cudaGraphLaunch(graphs[x.work][x.move][x.order],b.io));
    }
    void validate(Pattern x,const Trace& tr) {
        b.validate(Steps-1);
        if(x.order!=ALONE) for(auto& f:kv) f->verify(b);
        b.final_check(tr);
    }
    ~System() {
        for(auto &w:graphs) for(auto &a:w) for(auto e:a) if(e) cudaGraphExecDestroy(e);
        for(auto e:ready) cudaEventDestroy(e);
        cudaEventDestroy(joined);
    }
};
}  // namespace overlap

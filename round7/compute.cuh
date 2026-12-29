#pragma once
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cmath>

namespace overlap {
using namespace r6;
using bf = __nv_bfloat16;
using pairbf = __nv_bfloat162;
constexpr int Heads=4, Key=576, Value=512, Tile=64, Parts=K/Tile;
constexpr int Qdim=Heads*Key, Model=Heads*Value, Out=8192, Layers=4;
static_assert(Key*sizeof(bf)==W && K%Tile==0 && Value==512);
constexpr float scale=1.0f/24.0f; // 1/sqrt(576)

inline void blas_ok(cublasStatus_t status) {
    if(status!=CUBLAS_STATUS_SUCCESS)
        throw runtime_error(string("cuBLAS ")+to_string(int(status)));
}
__device__ __forceinline__ float sum_warp(float x) {
    #pragma unroll
    for (int stride=16;stride>0;stride/=2) x+=__shfl_xor_sync(0xffffffff,x,stride);
    return x;
}
__device__ __forceinline__ float max_warp(float x) {
    #pragma unroll
    for (int stride=16;stride>0;stride/=2) x=fmaxf(x,__shfl_xor_sync(0xffffffff,x,stride));
    return x;
}

// Indexed latent attention. A 64-token tile shares its keys and values
// across four queries. Values are the first 512 components of each KV row.
// Scores and unnormalized partials are accumulated in FP32.
__global__ void sparse_partial(const pairbf* __restrict__ kv, const int* __restrict__ index,
                               const pairbf* __restrict__ q, float2* __restrict__ part,
                               float2* __restrict__ lse) {
    int r=blockIdx.y,tile=blockIdx.x,tid=threadIdx.x,warp=tid/32,lane=tid%32;
    int start=r*K+tile*Tile;
    __shared__ float weight[Heads][Tile];
    __shared__ int slots[Tile];
    if(tid<Tile) slots[tid]=index[start+tid];
    __syncthreads();
    #pragma unroll 2
    for(int tok=warp;tok<Tile;tok+=8) {
        float dot[Heads]={};
        const pairbf *k=kv+slots[tok]*(Key/2);
        #pragma unroll
        for(int j=lane;j<Key/2;j+=32) {
            float2 x=__bfloat1622float2(k[j]);
            #pragma unroll
            for(int h=0;h<Heads;h++) {
                float2 y=__bfloat1622float2(q[(r*Heads+h)*(Key/2)+j]);
                dot[h]=fmaf(x.x,y.x,fmaf(x.y,y.y,dot[h]));
            }
        }
        #pragma unroll
        for(int h=0;h<Heads;h++) {
            float v=sum_warp(dot[h]);
            if(lane==0) weight[h][tok]=v*scale;
        }
    }
    __syncthreads();
    if(warp<Heads) {
        float a=weight[warp][lane], b=weight[warp][lane+32];
        float peak=max_warp(fmaxf(a,b));
        a=expf(a-peak); b=expf(b-peak);
        float z=sum_warp(a+b);
        weight[warp][lane]=a; weight[warp][lane+32]=b;
        if(lane==0) lse[(r*Heads+warp)*Parts+tile]=make_float2(peak,z);
    }
    __syncthreads();
    float2 v[Heads]={};
    #pragma unroll 4
    for(int tok=0;tok<Tile;tok++) {
        float2 x=__bfloat1622float2(kv[slots[tok]*(Key/2)+tid]);
        #pragma unroll
        for(int h=0;h<Heads;h++) {
            float w=weight[h][tok];
            v[h].x=fmaf(w,x.x,v[h].x);
            v[h].y=fmaf(w,x.y,v[h].y);
        }
    }
    #pragma unroll
    for(int h=0;h<Heads;h++) part[((r*Heads+h)*Parts+tile)*(Value/2)+tid]=v[h];
}

__global__ void sparse_finish(const float2* part,const float2* lse,pairbf* y) {
    int t=threadIdx.x,h=blockIdx.x;
    __shared__ float f[Parts];
    if(t<Parts) {
        static_assert(Parts==32);
        float2 ms=lse[h*Parts+t];
        float e=expf(ms.x-max_warp(ms.x));
        f[t]=e/sum_warp(e*ms.y);
    }
    __syncthreads();
    float2 v={};
    #pragma unroll 4
    for(int j=0;j<Parts;j++) {
        float2 a=part[(h*Parts+j)*(Value/2)+t];
        v.x=fmaf(f[j],a.x,v.x); v.y=fmaf(f[j],a.y,v.y);
    }
    y[h*(Value/2)+t]=__floats2bfloat162_rn(v.x,v.y);
}

__global__ void next_q(const bf* base_q,const float* projected,bf* q) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<N*Qdim)
        q[i]=__float2bfloat16_rn(__bfloat162float(base_q[i])+projected[(i/Qdim)*Out+i%Qdim]);
}

// Distinct weights for each layer. Shapes are row-major [32,2048] x
// [8192,2048]^T. The projection consumes the actual attention output.
struct Math {
    cublasHandle_t handle{};
    Device<char> workspace{32*1024*1024};
    Device<bf> weights{Layers*Model*Out},q{N*Qdim},hidden{N*Model};
    Device<bf> next{(Layers-1)*N*Qdim},y{Layers*N*Model};
    Device<float2> partial{N*Heads*Parts*Value/2}, lse{N*Heads*Parts};
    Device<float> proj{Layers*N*Out};

    explicit Math(cudaStream_t stream) {
        blas_ok(cublasCreate(&handle));
        blas_ok(cublasSetStream(handle,stream));
        blas_ok(cublasSetWorkspace(handle,workspace.p,workspace.count));
        int version; blas_ok(cublasGetVersion(handle,&version));
        cerr<<"cuBLAS="<<version<<" M="<<N<<" K="<<Model<<" N="<<Out<<"\n";
        auto fill=[&](Device<bf>& dest,int seed) {
            vector<uint32_t> h(dest.count/2);
            for(size_t j=0;j<h.size();j++) h[j]=word(seed,int(j));
            CU(cudaMemcpy(dest.p,h.data(),dest.count*2,cudaMemcpyHostToDevice));
        };
        fill(weights,15239);fill(q,1301);fill(hidden,712);
    }
    bf* query(int l) { return l==0 ? q.p : next.p+(l-1)*N*Qdim; }
    void attention(cudaStream_t st,int l,char* hot,int* idx) {
        sparse_partial<<<dim3(Parts,N),256,0,st>>>(
            reinterpret_cast<const pairbf*>(hot),idx,reinterpret_cast<pairbf*>(query(l)),
            partial.p,lse.p);
        sparse_finish<<<N*Heads,256,0,st>>>(partial.p,lse.p,reinterpret_cast<pairbf*>(y.p+l*N*Model));
        CU(cudaGetLastError());
    }
    void project(int l,bool use_y) {
        const float alpha=1.f/32.f,beta=0;
        blas_ok(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,Out,N,Model,&alpha,
                             weights.p+l*Out*Model,CUDA_R_16BF,Model,
                             use_y ? y.p+l*N*Model:hidden.p,CUDA_R_16BF,Model,
                             &beta,proj.p+l*N*Out,CUDA_R_32F,Out,
                             CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    void carry(cudaStream_t st,int l) {
        next_q<<<(N*Qdim+255)/256,256,0,st>>>(q.p,proj.p+l*N*Out,query(l+1));
        CU(cudaGetLastError());
    }
    ~Math(){ cublasDestroy(handle); }
};
} // namespace overlap

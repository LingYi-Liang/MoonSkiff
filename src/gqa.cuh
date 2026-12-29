// A small, inspectable prefix-attention consumer. No synthetic delays.
// One CTA per (query row, query head, prefix page). Each warp computes an
// online softmax over a quarter page. All reductions use FP32.
#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace kv {
constexpr int layers=8, pages=16, page_tokens=128, kv_heads=8, q_heads=16, dim=128;
constexpr int plane=page_tokens*kv_heads*dim;
constexpr int page_elems=2*plane;
constexpr int layer_elems=pages*page_elems;
constexpr int data_elems=layers*layer_elems;
constexpr int row=q_heads*dim;
constexpr int maxq=128;
constexpr int part_stride=dim+4;
constexpr int max_out=layers*maxq*row;
constexpr int max_mid=maxq*q_heads*pages*part_stride;
using BF=__nv_bfloat16;
static_assert(q_heads%kv_heads==0 && dim==128 && pages==16);

__device__ __forceinline__ float4 load4(const BF *p) {
    auto b=reinterpret_cast<const __nv_bfloat162*>(p);
    const float2 x=__bfloat1622float2(b[0]),y=__bfloat1622float2(b[1]);
    return make_float4(x.x,x.y,y.x,y.y);
}

__global__ void partial_attn(const BF* __restrict__ kv, const BF* __restrict__ q,
                             float* __restrict__ partial, int group, int l) {
    int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
    int pg=blockIdx.x, h=blockIdx.y, u=blockIdx.z*q_heads+h;
    // Physical address = [layer-group, page, layer-in-group, K/V, token, kv-head, d].
    int phys=((l/group)*pages+pg)*group+l%group;
    const BF* base=kv+phys*page_elems+(h/(q_heads/kv_heads))*dim+4*lane;
    float4 qv=load4(q+u*dim+4*lane);
    float4 acc=make_float4(0,0,0,0);
    float mx=-CUDART_INF_F,den=0;
    #pragma unroll 4
    for(int t=0;t<page_tokens/4;t++) {
        const BF* key=base+(warp*(page_tokens/4)+t)*kv_heads*dim;
        float4 k=load4(key), v=load4(key+plane);
        float x=qv.x*k.x+qv.y*k.y+qv.z*k.z+qv.w*k.w;
        #pragma unroll
        for (int s=16;s;s>>=1) x+=__shfl_xor_sync(0xffffffffu,x,s);
        x*=0.08838834764831845f; // 1/sqrt(128)
        float new_mx=fmaxf(mx,x), a=__expf(mx-new_mx), b=__expf(x-new_mx);
        acc.x=acc.x*a+b*v.x; acc.y=acc.y*a+b*v.y;
        acc.z=acc.z*a+b*v.z; acc.w=acc.w*a+b*v.w;
        den=den*a+b; mx=new_mx;
    }
    __shared__ float4 tmp[4][32];
    __shared__ float ms[4],ds[4];
    tmp[warp][lane]=acc;
    if(lane==0){ ms[warp]=mx; ds[warp]=den; }
    __syncthreads();
    if(warp==0) {
        float m=fmaxf(fmaxf(ms[0],ms[1]),fmaxf(ms[2],ms[3]));
        float4 z=make_float4(0,0,0,0); float d=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            auto r=tmp[j][lane]; float scale=__expf(ms[j]-m);
            z.x+=scale*r.x; z.y+=scale*r.y; z.z+=scale*r.z; z.w+=scale*r.w;
            d+=scale*ds[j];
        }
        float *dst=partial+(u*pages+pg)*part_stride;
        reinterpret_cast<float4*>(dst)[lane]=z;
        if(lane==0) { dst[dim]=m; dst[dim+1]=d; }
    }
}

__global__ void merge_pages(const float* __restrict__ part,float* __restrict__ out) {
    int u=blockIdx.x; int d=threadIdx.x;
    auto base=part+u*pages*part_stride;
    float mx=-CUDART_INF_F;
    #pragma unroll
    for (int i=0;i<pages;i++) mx=fmaxf(mx,base[i*part_stride+dim]);
    float sum=0, ans=0;
    #pragma unroll
    for (int i=0;i<pages;i++) {
        auto z=base+i*part_stride; float a=__expf(z[dim]-mx);
        sum+=a*z[dim+1]; ans+=a*z[d];
    }
    out[u*dim+d]=ans/sum;
}

inline void consume(cudaStream_t s, const BF *kv,const BF *queries,float *part,float *outputs,int l,int g,int nq){
    partial_attn<<<dim3(pages,q_heads,nq),128,0,s>>>(kv,queries+l*maxq*row,part,g,l);
    merge_pages<<<nq*q_heads,128,0,s>>>(part,outputs+l*maxq*row);
}
} // namespace kv

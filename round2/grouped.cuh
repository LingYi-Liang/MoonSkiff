#pragma once
#include "../src/gqa.cuh"

namespace kv::opt {
// V1: two Query Heads sharing one KV head. V2: also reuse the loaded K/V
// across two neighboring query rows. Softmax order stays identical to V0.
template<int R>
__global__ void paired(const BF* __restrict__ kv,const BF* __restrict__ q,
                       float* __restrict__ part,int layer,int width,int n) {
    constexpr int M=2*R;
    int pg=blockIdx.x, h=blockIdx.y, first=blockIdx.z*R;
    int wi=threadIdx.x>>5,lane=threadIdx.x&31;
    int phys=((layer/width)*pages+pg)*width+layer%width;
    auto base=kv+phys*page_elems+h*dim+4*lane;
    float4 query[M], out[M];float mx[M],sum[M];
    #pragma unroll
    for(int i=0;i<M;i++){
        int r=min(n-1,first+i/2);
        query[i]=load4(q+(r*q_heads+2*h+(i&1))*dim+4*lane);
        out[i]=make_float4(0,0,0,0);
        mx[i]=-CUDART_INF_F;sum[i]=0;
    }
    #pragma unroll 4
    for(int t=0;t<page_tokens/4;t++){
        auto key=base+(wi*(page_tokens/4)+t)*kv_heads*dim;
        float4 k=load4(key),v=load4(key+plane); // one load for M accumulators
        #pragma unroll
        for(int i=0;i<M;i++){
            float4 qv=query[i];
            float x=qv.x*k.x+qv.y*k.y+qv.z*k.z+qv.w*k.w;
            #pragma unroll
            for(int s=16;s;s>>=1)x+=__shfl_xor_sync(0xffffffffu,x,s);
            x*=0.08838834764831845f;
            float m=fmaxf(mx[i],x),a=__expf(mx[i]-m),b=__expf(x-m);
            out[i].x=out[i].x*a+b*v.x;out[i].y=out[i].y*a+b*v.y;
            out[i].z=out[i].z*a+b*v.z;out[i].w=out[i].w*a+b*v.w;
            sum[i]=sum[i]*a+b;mx[i]=m;
        }
    }
    __shared__ float4 o[M][4][32];
    __shared__ float norms[M][4], maxima[M][4];
    #pragma unroll
    for(int i=0;i<M;i++){
        o[i][wi][lane]=out[i];
        if(!lane){norms[i][wi]=sum[i];maxima[i][wi]=mx[i];}
    }
    __syncthreads();
    // The final four-warp reductions for separate query heads are independent.
    for(int i=wi;i<M;i+=4){
        int r=first+i/2;
        if(r>=n)continue;
        auto p=maxima[i];
        float m=fmaxf(fmaxf(p[0],p[1]),fmaxf(p[2],p[3]));
        float4 z=make_float4(0,0,0,0);float d=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            float4 a=o[i][j][lane];float f=__expf(p[j]-m);
            z.x+=f*a.x;z.y+=f*a.y;z.z+=f*a.z;z.w+=f*a.w;
            d+=f*norms[i][j];
        }
        auto dst=part+((r*q_heads+2*h+(i&1))*pages+pg)*part_stride;
        reinterpret_cast<float4*>(dst)[lane]=z;
        if(!lane){dst[dim]=m;dst[dim+1]=d;}
    }
}
} // namespace kv::opt

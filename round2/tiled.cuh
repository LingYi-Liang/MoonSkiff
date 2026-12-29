#pragma once
#include "../src/gqa.cuh"

namespace kv::opt {
using U=unsigned;
__device__ __forceinline__ U bits(const BF *p){return *reinterpret_cast<const U*>(p);}
__device__ __forceinline__ U transpose8(U x){
    U y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;":"=r"(y):"r"(x));
    return y;
}
__device__ __forceinline__ void mma(uint4 a,U x,U y,float4& c){
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        :"+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w)
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y));
}
// Each FP32 probability is represented by two bfloat16 components for PV.
__device__ __forceinline__ void split2(float x,float y,U& hi,U& lo){
    auto a=__floats2bfloat162_rn(x,y);
    auto f=__bfloat1622float2(a);
    auto b=__floats2bfloat162_rn(x-f.x,y-f.y);
    hi=__bfloat16_as_ushort(a.x)|(U(__bfloat16_as_ushort(a.y))<<16);
    lo=__bfloat16_as_ushort(b.x)|(U(__bfloat16_as_ushort(b.y))<<16);
}
__device__ __forceinline__ float group_max(float a){
    a=fmaxf(a,__shfl_xor_sync(0xffffffffu,a,1));
    return fmaxf(a,__shfl_xor_sync(0xffffffffu,a,2));
}
__device__ __forceinline__ float group_sum(float a){
    a+=__shfl_xor_sync(0xffffffffu,a,1);
    return a+__shfl_xor_sync(0xffffffffu,a,2);
}
// V3: 1 warp = 8 Q rows times 2 heads times one 128-token KV page.
// Q and V are not copied to a different global layout. An incomplete Q tile
// repeats the last query in *unused* lanes so every warp participates in MMA.
__device__ __forceinline__ U shared_at(const BF* t, int r,int d) {
    return U(__cvta_generic_to_shared(t+r*dim+(d^((r&7)*8))));
}
template<bool Transpose>
__device__ __forceinline__ void load_mat(U ptr,U &x,U &y){
    if constexpr(Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
                    :"=r"(x),"=r"(y):"r"(ptr));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                    :"=r"(x),"=r"(y):"r"(ptr));
}
template<bool Cache>
__device__ __forceinline__ void tile(const BF* __restrict__ key,const BF* __restrict__ q,
                    float* __restrict__ part, int n,int tile_q){
    const int lane=threadIdx.x%32, a=lane/4, b=(lane%4)*2;
    const int h=blockIdx.y,pg=blockIdx.x,qr=tile_q*8+a;
    constexpr int pitch=kv_heads*dim;
    auto qp=q+(min(qr,n-1)*q_heads+2*h)*dim+b;
    uint4 qt[8];
    #pragma unroll
    for(int k=0;k<8;k++){
        auto x=qp+k*16;
        qt[k]=make_uint4(bits(x),bits(x+dim),bits(x+8),bits(x+dim+8));
    }
    float4 logits[16];float m0=-CUDART_INF_F,m1=-CUDART_INF_F;
    #pragma unroll
    for(int t=0;t<16;t++){
        float4 z=make_float4(0,0,0,0);
        #pragma unroll
        for(int k=0;k<8;k++){
            U k0,k1;
            if constexpr(Cache){
                load_mat<false>(shared_at(key,8*t+(lane&7),k*16+(lane&8)),k0,k1);
            }else{
                auto x=key+(8*t+a)*pitch+k*16+b;
                k0=bits(x);k1=bits(x+8);
            }
            mma(qt[k],k0,k1,z);
        }
        logits[t]=z;
        m0=fmaxf(m0,fmaxf(z.x,z.y));
        m1=fmaxf(m1,fmaxf(z.z,z.w));
    }
    m0=group_max(m0);m1=group_max(m1);
    float s0=0,s1=0;uint4 hi[8],lo[8];
    constexpr float scale=0.08838834764831845f;
    #pragma unroll
    for(int t=0;t<8;t++){
        auto v=logits[2*t], w=logits[2*t+1];
        float e0=__expf((v.x-m0)*scale),e1=__expf((v.y-m0)*scale);
        float e2=__expf((v.z-m1)*scale),e3=__expf((v.w-m1)*scale);
        float e4=__expf((w.x-m0)*scale),e5=__expf((w.y-m0)*scale);
        float e6=__expf((w.z-m1)*scale),e7=__expf((w.w-m1)*scale);
        s0+=e0+e1+e4+e5;s1+=e2+e3+e6+e7;
        split2(e0,e1,hi[t].x,lo[t].x);
        split2(e2,e3,hi[t].y,lo[t].y);
        split2(e4,e5,hi[t].z,lo[t].z);
        split2(e6,e7,hi[t].w,lo[t].w);
    }
    s0=group_sum(s0);s1=group_sum(s1);
    auto dest=part+((min(qr,n-1)*q_heads+2*h)*pages+pg)*part_stride;
    auto dest1=dest+pages*part_stride;
    #pragma unroll
    for(int d=0;d<16;d++){
        float4 z=make_float4(0,0,0,0);
        #pragma unroll
        for(int t=0;t<8;t++){
            U v0,v1;
            if constexpr(Cache){
                load_mat<true>(shared_at(key+page_tokens*dim,16*t+(lane&15),d*8),v0,v1);
            }else{
                auto v=key+plane+(16*t+a)*pitch+8*d+b;
                v0=transpose8(bits(v));v1=transpose8(bits(v+8*pitch));
            }
            mma(hi[t],v0,v1,z);mma(lo[t],v0,v1,z);
        }
        if(qr<n){
            *reinterpret_cast<float2*>(dest+8*d+b)=make_float2(z.x,z.y);
            *reinterpret_cast<float2*>(dest1+8*d+b)=make_float2(z.z,z.w);
        }
    }
    if(!b && qr<n){
        dest[dim]=m0*scale;dest[dim+1]=s0;dest1[dim]=m1*scale;dest1[dim+1]=s1;
    }
}

__global__ void tile8(const BF* __restrict__ kv,const BF* __restrict__ q,
                      float* __restrict__ part,int layer,int width,int n){
    int phys=((layer/width)*pages+int(blockIdx.x))*width+layer%width;
    tile<false>(kv+phys*page_elems+blockIdx.y*dim,q,part,n,blockIdx.z);
}

// V4: stage one K,V page per KV head and CTA. Each warp consumes a different
// group of queries. XOR the eight-row vector offset to spread shared banks.
constexpr int smem_bytes=2*page_tokens*dim*sizeof(BF);
__global__ void shared_page(const BF* __restrict__ kv,const BF* __restrict__ q,
                            float* __restrict__ part,int layer,int width,int n){
    extern __shared__ __align__(16) unsigned char storage[];
    auto buf=reinterpret_cast<BF*>(storage);
    int phys=((layer/width)*pages+int(blockIdx.x))*width+layer%width;
    auto key=kv+phys*page_elems+blockIdx.y*dim;
    for(int i=threadIdx.x;i<page_tokens*(dim/8);i+=blockDim.x){
        const int r=i/(dim/8),d=i%(dim/8)*8;
        auto x=key+r*kv_heads*dim+d;
        U dst=shared_at(buf,r,d);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst),"l"(x):"memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst+smem_bytes/2),"l"(x+plane):"memory");
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;":::"memory");
    __syncthreads();
    int t=blockIdx.z*(blockDim.x/32)+threadIdx.x/32;
    if(t*8<n)tile<true>(buf,q,part,n,t);
}
} // namespace kv::opt

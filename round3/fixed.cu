// C ABI for one fixed Layer-Page-[KV]-Token-Head-Channel layout.
// Reuse Round 2 kernels; no dependence on libtorch or GPU-side page packing.
#include "../round2/grouped.cuh"
#include "../round2/tiled.cuh"
#include <random>
#include <cstdint>
using namespace kv;
constexpr int numel=layers*maxq*row;
extern "C" const char* reason(int code){return cudaGetErrorString((cudaError_t)code);}
extern "C" int init_data(BF *canonical,BF *query){
    std::mt19937 rng(47291);
    auto draw=[&](){return __float2bfloat16_rn((int(rng()&4095)-2048)*(1.0f/1024));};
    for(int i=0;i<data_elems;i++)canonical[i]=draw();
    for(int i=0;i<numel;i++)query[i]=draw();
    return cudaFuncSetAttribute(opt::shared_page,cudaFuncAttributeMaxDynamicSharedMemorySize,opt::smem_bytes);
}
struct Descriptor { uint64_t dst,src,bytes; };
static_assert(sizeof(Descriptor)==24);
extern "C" int send_all(cudaStream_t stream, const Descriptor *desc,int r, cudaEvent_t const *events){
    for(int l=0;l<layers;++l){
        for(int j=0;j<r;++j){
            auto &x=desc[l*r+j];
            auto status=cudaMemcpyAsync((void*)x.dst,(const void*)x.src,x.bytes,cudaMemcpyHostToDevice,stream);
            if(status!=cudaSuccess)return status;
        }
        auto status=cudaEventRecord(events[l],stream);
        if(status!=cudaSuccess)return status;
    }
    return cudaSuccess;
}
// Same reduction as merge_pages. Only the final store rounds to BF16 for
// comparison with FlashInfer's supported output dtype in this installation.
__global__ void merge_bf(const float* __restrict__ part,BF* __restrict__ out){
    int u=blockIdx.x,d=threadIdx.x;
    auto base=part+u*pages*part_stride;
    float mx=-CUDART_INF_F;
    #pragma unroll
    for(int i=0;i<pages;++i)mx=fmaxf(mx,base[i*part_stride+dim]);
    float sum=0,ans=0;
    #pragma unroll
    for(int i=0;i<pages;++i){
        auto z=base+i*part_stride; float w=__expf(z[dim]-mx);
        sum+=w*z[dim+1];ans+=w*z[d];
    }
    out[u*dim+d]=__float2bfloat16_rn(ans/sum);
}
extern "C" int attention(cudaStream_t stream,int v,const BF* kv,const BF* query,
                         float* tmp,void* out,int l,int q){
    if(v==0)consume(stream,kv,query,tmp,(float*)out,l,1,q);
    else{
        int nt=(q+7)/8;
        int warps=nt>12?8:(nt<4?4:nt);
        opt::shared_page<<<dim3(pages,kv_heads,(nt+warps-1)/warps),32*warps,opt::smem_bytes,stream>>>
            (kv,query+l*maxq*row,tmp,l,1,q);
        if(v==4)merge_pages<<<q*q_heads,128,0,stream>>>(tmp,(float*)out+l*maxq*row);
        else if(v==5)merge_bf<<<q*q_heads,128,0,stream>>>(tmp,(BF*)out+l*maxq*row);
        else return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}

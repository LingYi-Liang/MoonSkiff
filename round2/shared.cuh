#pragma once
#include "grouped.cuh"
#include "tiled.cuh"
#include <stdexcept>
namespace kv {
inline int version=0;
constexpr int versions=5;
inline const char *labels[versions]={"baseline","head_pair","pair_row2","mma_row8","mma_shared"};
inline void opt_init(){
    auto x=cudaFuncSetAttribute(opt::shared_page,cudaFuncAttributeMaxDynamicSharedMemorySize,opt::smem_bytes);
    if(x!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(x));
}
inline void consume_opt(cudaStream_t s,const BF* k,const BF* x,float* t,float* y,int l,int g,int q){
    auto p=x+l*maxq*row;
    // V2 falls back to V1 for one row, not to a different transfer plan.
    if(!version){consume(s,k,x,t,y,l,g,q);return;}
    if(version==1 || (version==2 && q==1))
        opt::paired<1><<<dim3(pages,kv_heads,q),128,0,s>>>(k,p,t,l,g,q);
    else if(version==2)
        opt::paired<2><<<dim3(pages,kv_heads,(q+1)/2),128,0,s>>>(k,p,t,l,g,q);
    else if(version==3)
        opt::tile8<<<dim3(pages,kv_heads,(q+7)/8),32,0,s>>>(k,p,t,l,g,q);
    else if(version==4){
        int nt=(q+7)/8;
        int warps=nt>12?8:(nt<4?4:nt);
        opt::shared_page<<<dim3(pages,kv_heads,(nt+warps-1)/warps),32*warps,opt::smem_bytes,s>>>
          (k,p,t,l,g,q);
    }else throw std::invalid_argument("unknown version");
    merge_pages<<<q*q_heads,128,0,s>>>(t,y+l*maxq*row);
}
}
// Reuse Round 1 verbatim: only the call to consume inside Engine::enqueue is
// redirected. The layout planner, DMA, events and timing scopes are unchanged.
#define consume consume_opt
#define main archived_round_one_main
#include "../src/kvbench.cu"
#undef main
#undef consume

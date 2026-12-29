// CPU-only semantics for the subset of Ascend C used in this experiment.
// Runs the real kernel bodies. This is NOT the CANN simulator or a device compiler.
// No clocks, scheduling, queue concurrency or claims about hardware rounding.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#define __gm__
#define __aicore__
#define __global__
#define __cube__
#define GM_ADDR uint8_t*
#define KERNEL_TASK_TYPE_DEFAULT(x) ((void)0)
#define EVENT_ID0 0

namespace AscendC {
using bfloat16_t = uint16_t;
enum class TPosition {VECIN, VECOUT, VECCALC, A1, B1, A2, B2, CO1};
enum class HardEvent {MTE2_MTE1, MTE1_M, M_MTE2, M_FIX};
enum class QuantMode_t {NoQuant};
enum class RoundMode {CAST_NONE, CAST_RINT};
enum {PIPE_V};
struct DataCopyParams { int count, len, srcGap, dstGap; };
struct BinaryRepeatParams { int dst, a, b, dstep, astep, bstep; };
struct BrcbRepeatParams { int block, rep; };
struct Nd2NzParams { int nd, n, d, between, pitch, c0Stride, rowStride, matrixStride; };
struct LoadData2DParams { int start, repeats, stride, sid, gap; bool transpose; int mode; };
struct MmadParams { int m, n, k, unit; bool bias, init; };
struct FixpipeParamsV220 {
    int mSize=0, nSize=0, srcStride=0, dstStride=0, ndNum=1, srcNdStride=0, dstNdStride=0;
    uint64_t deqScalar=0;
    QuantMode_t quantPre = QuantMode_t::NoQuant;
};

inline void check(bool condition, const char* what) {
    if (!condition) throw std::runtime_error(what);
}
inline float fromBf(uint16_t x) {
    uint32_t bits=uint32_t(x)<<16; float f;
    std::memcpy(&f,&bits,4); return f;
}
inline uint16_t toBf(float x) {
    uint32_t b; std::memcpy(&b,&x,4); return uint16_t((b+0x7fff+((b>>16)&1))>>16);
}
inline int block=0, grid=0;
inline uint32_t GetBlockIdx(){return block;}
inline uint32_t GetBlockNum(){return grid;}
inline uint64_t kvRead=0;
inline uintptr_t kvBegin=0, kvEnd=0;
inline void loadBytes(const void* p,size_t bytes) {
    uintptr_t a=reinterpret_cast<uintptr_t>(p);
    if(a>=kvBegin && a<kvEnd) {
        check(a+bytes<=kvEnd,"KV overflow");kvRead+=bytes;
    }
}
inline unsigned flags=0;
template<HardEvent E> inline void SetFlag(int id) {
    unsigned mask=1u<<int(E);
    check(id==0 && !(flags&mask),"event reuse"); flags|=mask;
}
template<HardEvent E> inline void WaitFlag(int id) {
    unsigned mask=1u<<int(E);
    check(id==0 && (flags&mask),"unmatched wait"); flags&=~mask;
}
template<int P> inline void PipeBarrier() {static_assert(P==PIPE_V);}
inline void InitSocState(){check(!flags,"stale flag");}

template<class T>
struct GlobalTensor {
    T* p=nullptr;
    size_t n=0;
    void SetGlobalBuffer(T* base,size_t count){p=base;n=count;}
    GlobalTensor operator[](size_t i)const {
        check(i<n,"GM offset");return {p+i,n-i};
    }
};
inline uint16_t l1[256*1024],l0a[32768],l0b[32768];
inline float l0c[32768];
template<class T>
struct LocalTensor {
    T* p;
    size_t n;
    LocalTensor(T* base,size_t count):p(base),n(count){}
    LocalTensor(TPosition pos,int bytes,size_t count):p(nullptr),n(count){
        check(bytes>=0 && bytes%32==0,"local alignment");
        void* start=nullptr; size_t cap=0;
        switch(pos) {
        case TPosition::A1: case TPosition::B1:start=l1;cap=sizeof(l1);break;
        case TPosition::A2:start=l0a;cap=sizeof(l0a);break;
        case TPosition::B2:start=l0b;cap=sizeof(l0b);break;
        case TPosition::CO1:start=l0c;cap=sizeof(l0c);break;
        default:throw std::runtime_error("invalid TPosition");
        }
        check(bytes+n*sizeof(T)<=cap,"L1/L0 overflow");
        p=reinterpret_cast<T*>(static_cast<uint8_t*>(start)+bytes);
    }
    LocalTensor operator[](size_t i)const{check(i<n,"local offset");return {p+i,n-i};}
    template<class U> LocalTensor<U> ReinterpretCast()const{
        return {reinterpret_cast<U*>(p),n*sizeof(T)/sizeof(U)};
    }
};
struct LocalStorage {
    std::vector<uint32_t> mem;
    void allocate(size_t bytes){
        check(bytes%32==0,"UB allocation alignment");
        mem.assign(bytes/4,0xffffffff);
    }
    template<class T> LocalTensor<T> Get(){
        return {reinterpret_cast<T*>(mem.data()),mem.size()*4/sizeof(T)};
    }
};
template<TPosition P> using TBuf=LocalStorage;
struct Queue:LocalStorage {
    unsigned state=0;
    template<class T> LocalTensor<T> AllocTensor(){
        check(state==0,"double allocation");state=1;return Get<T>();
    }
    template<class T> void EnQue(LocalTensor<T> t) {
        check(state==1 && t.p==Get<T>().p,"queue order");state=2;
    }
    template<class T> LocalTensor<T> DeQue(){
        check(state==2,"unready tile");state=3;return Get<T>();
    }
    template<class T> void FreeTensor(LocalTensor<T> t){
        check(state==3 && t.p==Get<T>().p,"wrong queue release");state=0;
    }
};
template<TPosition P,int Depth> using TQue=Queue;
template<TPosition Src,TPosition Dst,int Depth> using TQueBind=Queue;
inline size_t maxUB=0;
struct TPipe {
    size_t bytes=0;
    void InitBuffer(LocalStorage& buf,size_t count,size_t size){
        bytes+=count*size;maxUB=std::max(bytes,maxUB);
        check(bytes<=192*1024,"UB budget"); buf.allocate(size);
    }
    void InitBuffer(LocalStorage& buf,size_t size){InitBuffer(buf,1,size);}
};

template<class T> void DataCopy(LocalTensor<T> x,GlobalTensor<T> y,size_t n) {
    check(n<=x.n && n<=y.n && n*sizeof(T)%32==0,"tile read");
    loadBytes(y.p,n*sizeof(T));std::memcpy(x.p,y.p,n*sizeof(T));
}
template<class T> void DataCopy(GlobalTensor<T> x,LocalTensor<T> y,size_t n) {
    check(n<=x.n && n<=y.n && n*sizeof(T)%32==0,"tile write");
    std::memcpy(x.p,y.p,n*sizeof(T));
}
template<class T> void DataCopy(LocalTensor<T> x,GlobalTensor<T> y,DataCopyParams a) {
    int blockLen=32/sizeof(T);
    for(int i=0;i<a.count;i++)
        DataCopy(x[i*blockLen*(a.len+a.dstGap)],y[i*blockLen*(a.len+a.srcGap)],a.len*blockLen);
}
using F=LocalTensor<float>;
using U=LocalTensor<uint16_t>;
inline void Cast(F d,U a,RoundMode mode,int count) {
    check(mode==RoundMode::CAST_NONE && size_t(count)<=std::min(d.n,a.n),"BF16 upcast");
    for(int i=0;i<count;i++)d.p[i]=fromBf(a.p[i]);
}
inline void Cast(U d,F a,RoundMode mode,int count) {
    check(mode==RoundMode::CAST_RINT && size_t(count)<=std::min(d.n,a.n),"BF16 rounding");
    for(int i=0;i<count;i++)d.p[i]=toBf(a.p[i]);
}
template<class Op> void binary(F d,F a,F b,int n,Op op){
    check(size_t(n)<=std::min({d.n,a.n,b.n}),"vector length");
    for(int i=0;i<n;i++)d.p[i]=op(a.p[i],b.p[i]);
}
template<class Op> void repeat(F d,F a,F b,int mask,int reps,BinaryRepeatParams p,Op op) {
    check(mask==64 && p.dst==1 && p.a==1 && (p.b==1||p.b==0),"vector repeat");
    check(size_t((reps-1)*p.dstep*8+64)<=d.n &&
          size_t((reps-1)*p.astep*8+64)<=a.n &&
          size_t((reps-1)*p.bstep*8+(p.b?64:8))<=b.n,"vector bounds");
    for(int r=0;r<reps;r++){
        float* out=d.p+r*p.dstep*8;
        const float* x=a.p+r*p.astep*8;
        const float* y=b.p+r*p.bstep*8;
        if (p.b) for(int i=0;i<64;i++)out[i]=op(x[i],y[i]);
        else for(int i=0;i<64;i++)out[i]=op(x[i],y[i%8]);
    }
}
inline void Add(F d,F a,F b,int n){binary(d,a,b,n,[](float x,float y){return x+y;});}
inline void Max(F d,F a,F b,int n){binary(d,a,b,n,[](float x,float y){return std::max(x,y);});}
inline void Sub(F d,F a,F b,int n){binary(d,a,b,n,[](float x,float y){return x-y;});}
inline void Add(F d,F a,F b,int m,int r,BinaryRepeatParams p){repeat(d,a,b,m,r,p,[](float x,float y){return x+y;});}
inline void Mul(F d,F a,F b,int m,int r,BinaryRepeatParams p){repeat(d,a,b,m,r,p,[](float x,float y){return x*y;});}
inline void Sub(F d,F a,F b,int m,int r,BinaryRepeatParams p){repeat(d,a,b,m,r,p,[](float x,float y){return x-y;});}
inline void Div(F d,F a,F b,int m,int r,BinaryRepeatParams p){repeat(d,a,b,m,r,p,[](float x,float y){return x/y;});}
inline void Muls(F d,F x,float c,int n) {
    check(size_t(n)<=std::min(d.n,x.n),"scale");for(int i=0;i<n;i++)d.p[i]=x.p[i]*c;
}
inline void Exp(F d,F x,int n) {
    check(size_t(n)<=std::min(d.n,x.n),"exp");for(int i=0;i<n;i++)d.p[i]=std::exp(x.p[i]);
}
inline void Duplicate(F d,float value,int n){
    check(size_t(n)<=d.n,"fill");std::fill_n(d.p,n,value);
}
inline void WholeReduceSum(F d,F x,int mask,int reps,int ds,int blk,int step) {
    check(blk==1 && ds==1 && size_t((reps-1)*step*8+mask)<=x.n && size_t(reps)<=d.n,"sum bounds");
    for(int r=0;r<reps;r++){
        float a[64];std::copy_n(x.p+r*step*8,mask,a);
        for(int j=mask/2;j>0;j/=2)for(int i=0;i<j;i++)a[i]+=a[i+j];
        d.p[r]=a[0];
    }
}
inline void WholeReduceMax(F d,F x,int mask,int reps,int ds,int blk,int step){
    check(mask==64&&reps==1&&ds==1&&blk==1&&step==8&&x.n>=64&&d.n>=1,"max bounds");
    d.p[0]=*std::max_element(x.p,x.p+mask);
}
inline void Brcb(F d,F a,int reps,BrcbRepeatParams p) {
    check(p.block==1&&p.rep==8&&size_t(reps*64)<=d.n&&size_t(reps*8)<=a.n,"broadcast");
    for(int i=0;i<reps*8;i++)std::fill_n(d.p+8*i,8,a.p[i]);
}

// Independently model ND -> NZ -> 16x16 fragments -> L0C -> strided ND.
// Every stride and offset is taken from the production call sites.
inline void DataCopy(U dst,GlobalTensor<uint16_t> src,Nd2NzParams p) {
    check(p.nd==1 && p.n%16==0 && p.d%16==0 && p.rowStride==1 && p.pitch>=p.d,"ND2NZ shape");
    check(size_t((p.n-1)*p.pitch+p.d)<=src.n &&
          size_t((p.d/16-1)*p.c0Stride+p.n)*16<=dst.n,"ND2NZ extent");
    loadBytes(src.p,size_t(p.n)*p.d*2);
    for(int i=0;i<p.n;i++)for(int j=0;j<p.d;j+=16)
        std::copy_n(src.p+i*p.pitch+j,16,dst.p+(j/16*p.c0Stride+i)*16);
}
inline void LoadData(U d,U a,LoadData2DParams p) {
    check(!p.sid&&!p.mode && p.gap==0 && p.repeats>0 &&
          size_t(p.start+(p.repeats-1)*p.stride+1)*256<=a.n &&
          size_t(p.repeats)*256<=d.n,"fragment read");
    for(int r=0;r<p.repeats;r++){
        auto src=a.p+(p.start+r*p.stride)*256;auto dst=d.p+r*256;
        if(!p.transpose)std::copy_n(src,256,dst);
        else for(int i=0;i<16;i++)for(int j=0;j<16;j++)dst[16*j+i]=src[16*i+j];
    }
}
inline void Mmad(F dst,U a,U b,MmadParams p) {
    check(!p.unit && !p.bias && !(p.m%16||p.n%16||p.k%16),"matrix shape");
    check(size_t(p.m*p.n)<=dst.n&&size_t(p.m*p.k)<=a.n&&size_t(p.n*p.k)<=b.n,"matrix extents");
    // L0B fragment stores B transposed; decode it to an independent K x N matrix.
    float right[128*128];
    check(p.n*p.k<=128*128,"RHS");
    for(int k=0;k<p.k;k++)for(int j=0;j<p.n;j++)
        right[k*p.n+j]=fromBf(b.p[((k/16)*(p.n/16)+j/16)*256+(j%16)*16+(k%16)]);
    for(int i=0;i<p.m;i++) {
        float line[128];
        for(int j=0;j<p.n;j++)line[j]=p.init?0.0f:dst.p[(j/16*p.m+i)*16+j%16];
        for(int k=0;k<p.k;k++){
            const float left=fromBf(a.p[((i/16)*(p.k/16)+k/16)*256+(i%16)*16+k%16]);
            for(int j=0;j<p.n;j++)line[j]+=left*right[k*p.n+j];
        }
        for(int j=0;j<p.n;j++)dst.p[(j/16*p.m+i)*16+j%16]=line[j];
    }
}
inline void Fixpipe(GlobalTensor<float> dst,F c,FixpipeParamsV220 p) {
    check(p.ndNum==1 && p.mSize%16==0 && p.nSize%16==0 && p.srcStride>=p.mSize &&
          size_t((p.nSize/16-1)*p.srcStride+p.mSize)*16<=c.n &&
          size_t((p.mSize-1)*p.dstStride+p.nSize)<=dst.n,"Fixpipe stride");
    for(int i=0;i<p.mSize;i++)for(int j=0;j<p.nSize;j+=16)
        std::copy_n(c.p+(j/16*p.srcStride+i)*16,16,dst.p+i*p.dstStride+j);
}
}  // namespace AscendC

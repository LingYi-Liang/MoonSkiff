// MoonSkiff / Ascend 02. Timing includes KV write, eviction, per-layer ready, and real GQA.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef HOST_ONLY
#include <acl/acl.h>
#endif
using namespace std;
using BF=uint16_t;
using Clock=chrono::steady_clock;
constexpr int L=8,P=16,T=128,N=P*T,H=8,A=16,D=128,Q=64,MQ=128,C=H*D;
constexpr int plane=T*C, pg=2*plane, layer=P*pg, n=L*layer, row=A*D, outdim=L*Q*row;
constexpr size_t bytes=n*sizeof(BF), page=pg*sizeof(BF);
static_assert(bytes==67108864 && page==524288);
void need(bool v,string s){if(!v)throw runtime_error(s);}
struct Plan{int s=0,r=0,j=0;array<int,4> arms{};array<int,P> slots{};};
struct Span{int start,slot,len;};
int ranges(const Plan& p,Span* a){
    int k=0;
    for(int j=0;j<P;){
        int end=j+1;
        while(end<P && p.slots[end]==p.slots[end-1]+1)++end;
        a[k++]={j,p.slots[j],end-j};
        j=end;
    }
    return k;
}
vector<Plan> plans(const char* path){
    vector<Plan> v;ifstream f(path);string s;
    while(getline(f,s)){
        Plan p;istringstream is(s);is>>p.s>>p.r>>p.j;
        for(int& a:p.arms)is>>a;
        for(int& x:p.slots)is>>x;
        need(bool(is),"plan incomplete");
        string extra;need(!(is>>extra),"plan extra field");
        auto order=p.arms;sort(order.begin(),order.end());need(order==array<int,4>{0,1,2,3},"arms");
        uint32_t used=0;for(int i:p.slots){need(i>=0&&i<32&&!(used&(1u<<i)),"slot");used|=(1u<<i);}
        Span b[P];need(ranges(p,b)==p.r,"wrong span count");v.push_back(p);
    }
    need(v.size()==340,"coverage");return v;
}
float fp(BF x){uint32_t b=uint32_t(x)<<16;float f;memcpy(&f,&b,4);return f;}
BF roundbf(float f){uint32_t b;memcpy(&b,&f,4);return BF((b+0x7fffu+((b>>16)&1u))>>16);}
uint64_t fnv(const BF* ptr,int len){uint64_t h=14695981039346656037ULL;for(int i=0;i<len;i++)h=(h^ptr[i])*1099511628211ULL;return h;}
struct Data{
    vector<BF> gold,source,query;
    Data():gold(n),source(n),query(L*MQ*row){
        mt19937 rng(47291);
        auto draw=[&](){return roundbf((int(rng()&4095)-2048)*(1.0f/1024));};
        for(auto& b:gold)b=draw();
        for(auto& b:query)b=draw();
        for(int l=0;l<L;l++)for(int p=0;p<P;p++)for(int v=0;v<2;v++)
            memcpy(&source[((l*2+v)*P+p)*plane],&gold[((l*P+p)*2+v)*plane],plane*2);
        cout<<"input "<<fnv(gold.data(),n)<<" query "<<fnv(query.data(),query.size())<<endl;
    }
    void reference(const vector<float>* result,const string& path){
        ofstream ref(path);ref<<"layer,head,q,d,fp64,fp32\n"<<setprecision(15);
        double err=0,ss=0,total=0;int count=0;
        for(int l:{0,3,7})for(int h:{0,1,6,15})for(int q:{0,63}){
            double logits[N],y[D]={},m=-INFINITY,den=0;
            int qb=(l*MQ+q)*row+h*D;
            for(int t=0;t<N;t++){
                int kb=(l*P+t/T)*pg+(t%T)*C+(h/2)*D;
                double dot=0;for(int d=0;d<D;d++)dot+=double(fp(query[qb+d]))*fp(gold[kb+d]);
                logits[t]=dot/sqrt(double(D));m=max(m,logits[t]);
            }
            for(int t=0;t<N;t++){
                int vb=(l*P+t/T)*pg+plane+(t%T)*C+(h/2)*D;
                double w=exp(logits[t]-m);den+=w;
                for(int d=0;d<D;d++)y[d]+=w*fp(gold[vb+d]);
            }
            for(int d=0;d<D;d++){
                double a=y[d]/den;ref<<l<<','<<h<<','<<q<<','<<d<<','<<a<<',';
                if(result){
                    double b=(*result)[(l*Q+q)*row+h*D+d];need(isfinite(b),"reference nonfinite");
                    err=max(err,abs(a-b));ss+=(a-b)*(a-b);total+=a*a;ref<<b;
                }
                ref<<'\n';++count;
            }
        }
        if(result){
            cout<<setprecision(10)<<"FP64 points="<<count<<" max="<<err<<" relative_l2="<<sqrt(ss/total)<<endl;
            need(count==3072&&err<2e-5&&sqrt(ss/total)<1e-4,"FP32 error");
        }
    }
};
#ifdef HOST_ONLY
int main(int argc,char** argv){
    need(argc==3,"host usage");Data x;
    auto v=plans(argv[1]);for(const auto& p:v)need(p.r<=16,"r");
    x.reference(nullptr,argv[2]);cout<<"PASS CPU plan and reference only"<<endl;
}
#else
void ck(int rc,const char* call){
    if(rc==0)return;
    const char* msg=aclGetRecentErrMsg();
    cerr<<call<<" status="<<rc<<" "<<(msg?msg:"")<<endl;throw runtime_error(call);
}
#define OKAY(x) ck((x),#x)
struct Buffer{
    void* p=nullptr;
    void allocate(uint64_t len){if(len)OKAY(aclrtMalloc(&p,len,ACL_MEM_MALLOC_HUGE_FIRST));}
    explicit Buffer(uint64_t len=0){allocate(len);}
    BF* at(int i=0)const{return static_cast<BF*>(p)+i;}
    ~Buffer(){if(p)aclrtFree(p);}
    Buffer(const Buffer&)=delete;
};
extern "C" void enqueue_write(uint8_t*,uint8_t*,void*);
extern "C" void enqueue_attn(uint8_t*,uint8_t*,uint8_t*,void*);
struct Ops {
    uint8_t *source,*packed,*dev,*query,*out;
    void setup(BF* x,BF* w,BF* k,BF* q,BF* o){
        source=(uint8_t*)x;packed=(uint8_t*)w;dev=(uint8_t*)k;query=(uint8_t*)q;out=(uint8_t*)o;
    }
    void write(aclrtStream s){enqueue_write(source,packed,s);}
    void compute(aclrtStream s){enqueue_attn(dev,query,out,s);}
};
struct Cycle{
    double save,reload,wall,post_save,post_reload;
};
struct Engine{
    Data data;
    Buffer input{bytes},packed{bytes},dev{bytes},query{L*MQ*row*2},out{outdim*4};
    void* host=nullptr;
    aclrtStream io=nullptr,sm=nullptr;aclrtEvent ready[L]{};
    aclrtMemcpyBatchAttr attr[2]{};
    Ops op[L];
    vector<BF> restored;
    vector<float> baseline,captured;
    uint64_t ref_hash=0;
    explicit Engine(const string& path):restored(n),baseline(outdim),captured(outdim){
        OKAY(aclrtCreateStream(&io));OKAY(aclrtCreateStream(&sm));
        OKAY(aclrtMallocHost(&host,bytes*2));
        attr[0].srcLoc.type=ACL_MEM_LOCATION_TYPE_HOST;attr[0].dstLoc.type=ACL_MEM_LOCATION_TYPE_DEVICE;
        attr[1].srcLoc=attr[0].dstLoc;attr[1].dstLoc=attr[0].srcLoc;
        auto push=[](Buffer& v,void* base,size_t len){OKAY(aclrtMemcpy(v.p,len,base,len,ACL_MEMCPY_HOST_TO_DEVICE));};
        push(input,data.source.data(),bytes);push(query,data.query.data(),data.query.size()*2);
        push(dev,data.gold.data(),bytes);
        for(int l=0;l<L;l++){
            OKAY(aclrtCreateEventWithFlag(&ready[l],ACL_EVENT_SYNC));
            op[l].setup(input.at(layer*l),packed.at(layer*l),dev.at(layer*l),query.at(l*MQ*row),out.at(2*l*Q*row));
        }
        cout<<"AscendC AIV 48 cores; BF16 in; FP32 accumulate and output"<<endl;
        // Independent from all reload and write paths.
        for(auto& o:op)o.compute(sm);
        OKAY(aclrtSynchronizeStream(sm));
        OKAY(aclrtMemcpy(baseline.data(),outdim*4,out.p,outdim*4,ACL_MEMCPY_DEVICE_TO_HOST));
        for(auto b:baseline)need(isfinite(b),"non-finite output");
        data.reference(&baseline,path+".ref");
        ref_hash=14695981039346656037ULL; for(float a:baseline){uint32_t b;memcpy(&b,&a,4);ref_hash=(ref_hash^b)*1099511628211ULL;}
        cout<<"output="<<ref_hash<<endl;
        // Missing KV has to change the consumer. Then validate the writer independently.
        OKAY(aclrtMemset(dev.at(3*layer),layer*2,0,layer*2));
        op[3].compute(sm);OKAY(aclrtSynchronizeStream(sm));
        const auto count=Q*row;const auto off=count*3;
        OKAY(aclrtMemcpy(captured.data(),4*count,out.at(2*off),4*count,ACL_MEMCPY_DEVICE_TO_HOST));
        need(!equal(captured.begin(),captured.begin()+count,baseline.begin()+off),"consumer insensitive to missing KV");
        for(int i=0;i<count;i++)need(captured[i]==0.0f,"nonzero output after zero KV");
        for(auto& o:op)o.write(io);
        OKAY(aclrtSynchronizeStream(io));
        OKAY(aclrtMemcpy(restored.data(),bytes,packed.p,bytes,ACL_MEMCPY_DEVICE_TO_HOST));
        need(restored==data.gold,"writer incorrect before timing");
        cout<<"PASS permute and missing KV sentinel"<<endl;
    }
    BF* h(int l,int p){return static_cast<BF*>(host)+(l*32+p)*pg;}
    void* src[L*P],*dst[L*P];size_t lens[L*P],capacity[L*P];
    // CUDA R4 enumeration and submission order. Batched descriptors stay on the host.
    template<bool Save,bool Batch>
    void issue(int begin,int end,const Span* spans,int nr){
        int num=0;
        for(int l=begin;l<end;l++)for(int j=0;j<nr;j++){
            auto b=spans[j]; BF* cpu=h(l,b.slot),*npu=(Save?packed:dev).at((l*P+b.start)*pg);
            void* to=Save?cpu:npu;void* from=Save?npu:cpu;size_t len=b.len*page;
            if constexpr(Batch) {
                dst[num]=to;src[num]=from;capacity[num]=lens[num]=len;++num;
            } else {
                OKAY(aclrtMemcpyAsync(to,len,from,len,Save?ACL_MEMCPY_DEVICE_TO_HOST:ACL_MEMCPY_HOST_TO_DEVICE,io));
            }
        }
        if constexpr(Batch){
            size_t pos=0,fail=SIZE_MAX;
            OKAY(aclrtMemcpyBatchAsync(dst,capacity,src,lens,num,&attr[Save?1:0],&pos,1,&fail,io));
        }
    }
    Cycle run(const Plan& p,int arm) {
        Span spans[P];auto a=Clock::now();int nr=ranges(p,spans);
        for(auto& o:op)o.write(io);
        if(arm&1)issue<true,true>(0,L,spans,nr);else issue<true,false>(0,L,spans,nr);
        auto b=Clock::now();OKAY(aclrtSynchronizeStream(io));auto c=Clock::now();
        for(int l=0;l<L;l++) {
            if(arm&2)issue<false,true>(l,l+1,spans,nr);else issue<false,false>(l,l+1,spans,nr);
            OKAY(aclrtRecordEvent(ready[l],io));OKAY(aclrtStreamWaitEvent(sm,ready[l]));
            OKAY(aclrtResetEvent(ready[l],sm));op[l].compute(sm);
        }
        auto d=Clock::now();OKAY(aclrtSynchronizeStream(sm));auto e=Clock::now();
        auto us=[](auto x,auto y){return chrono::duration<double,micro>(y-x).count();};
        return {us(a,c),us(c,e),us(a,e),us(a,b),us(c,d)};
    }
    void verify(const Plan& p,int a) {
        OKAY(aclrtMemset(packed.p,bytes,255,bytes));OKAY(aclrtMemset(dev.p,bytes,255,bytes));
        OKAY(aclrtMemset(out.p,outdim*4,255,outdim*4));memset(host,255,2*bytes);
        run(p,a);
        for(int l=0;l<L;l++)for(int j=0;j<P;j++)
            need(!memcmp(h(l,p.slots[j]),&data.gold[(l*P+j)*pg],page),"D2H mismatch");
        OKAY(aclrtMemcpy(restored.data(),bytes,dev.p,bytes,ACL_MEMCPY_DEVICE_TO_HOST));
        need(restored==data.gold,"H2D mismatch");
        OKAY(aclrtMemcpy(captured.data(),outdim*4,out.p,outdim*4,ACL_MEMCPY_DEVICE_TO_HOST));
        need(memcmp(captured.data(),baseline.data(),outdim*4)==0,"GQA output mismatch");
    }
    ~Engine(){
        if(io)aclrtSynchronizeStream(io);
        if(sm)aclrtSynchronizeStream(sm);
        for(auto ev:ready)if(ev)aclrtDestroyEvent(ev);
        if(io)aclrtDestroyStream(io);
        if(sm)aclrtDestroyStream(sm);
        if(host)aclrtFreeHost(host);
    }
};
int main(int argc,char** argv)try{
    need(argc==4,"plan prefix smoke|full|trace");
    string name=argv[2],mode=argv[3];auto v=plans(argv[1]);bool full=mode=="full";
    need(full||mode=="smoke"||mode=="trace","mode");need(!ifstream(name+".csv"),"exists");
    OKAY(aclInit(nullptr));OKAY(aclrtSetDevice(0));const char* soc=aclrtGetSocName();
    cout<<"soc="<<(soc?soc:"unknown")<<endl;need(soc&&string(soc).find("910B2")!=string::npos,"wrong SoC");
    int nt=0,ncheck=0;
    {
        Engine e(name);
        ofstream f(name+".csv"),g(name+".check");need(f.good()&&g.good(),"files");
        f<<"sweep,r,trial,slot,arm,save_us,reload_us,wall_us,save_submit_us,reload_submit_us\n"<<fixed<<setprecision(3);
        g<<"sweep,r,trial,arm,host_bytes,device_bytes,attention_elements,expected_output_fnv\n";
        for(int w=0;w<(full?16:4);w++)e.run(v[w],w%4);
        if(mode=="trace"){
            for(int r:{1,16}){
                auto i=find_if(v.begin(),v.end(),[&](const Plan& p){return p.s==0&&p.r==r&&p.j==0;});
                need(i!=v.end(),"trace plan");
                for(int a:{0,3}){e.verify(*i,a);++ncheck;}
                for(int a:{0,3}){
                    auto t=e.run(*i,a);f<<0<<','<<r<<",0,"<<a/3<<','<<a<<','<<t.save<<','<<t.reload<<','<<t.wall<<','<<t.post_save<<','<<t.post_reload<<'\n';++nt;
                }
            }
        }else for(size_t k=16;k<v.size();k+=9){
            int s=v[k].s,r=v[k].r;
            if(!full&&(s>0||(r!=1&&r!=16)))continue;
            int count=full?7:1;
            for(int j=-2;j<count;j++){
                auto& p=v[k+j+2];need(p.r==r&&p.s==s&&p.j==j,"sequence");
                int slot=0;
                for(int a:p.arms){
                    auto t=e.run(p,a);
                    if(j>=0){f<<s<<','<<r<<','<<j<<','<<slot<<','<<a<<','<<t.save<<','<<t.reload<<','<<t.wall<<','<<t.post_save<<','<<t.post_reload<<'\n';++nt;}
                    ++slot;
                }
            }
            for(int j=0;j<count;j++)for(int a=0;a<4;a++){
                e.verify(v[k+j+2],a);++ncheck;
                g<<s<<','<<r<<','<<j<<','<<a<<','<<bytes<<','<<bytes<<','<<outdim<<','<<e.ref_hash<<'\n';
            }
            f.flush();g.flush();need(f.good()&&g.good(),"IO");cout<<"checked "<<nt<<" s="<<s<<" r="<<r<<endl;
        }
        need(nt==ncheck&&nt==(full?1008:(mode=="trace"?4:8)),"incomplete");
    }
    OKAY(aclrtResetDevice(0));OKAY(aclFinalize());cout<<"PASS "<<mode<<" timed="<<nt<<" checks="<<ncheck<<endl;
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
#endif

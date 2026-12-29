#pragma once
#include <cupti.h>
#include <mutex>

namespace overlap {
namespace activity {
struct Record {
    uint64_t start,end;
    uint32_t stream,gx,gy,bx;
    string name;
};
static vector<Record> rows;
static mutex mu;
static size_t dropped=0;
static int callback_error=0;
inline void ok(CUptiResult code) {
    if(code!=CUPTI_SUCCESS) {
        const char* msg=nullptr;
        cuptiGetResultString(code,&msg);
        throw runtime_error(string("CUPTI: ")+(msg?msg:"unknown"));
    }
}
inline void CUPTIAPI request(uint8_t** buffer,size_t* size,size_t* max) {
    *size=2*1024*1024;
    *buffer=static_cast<uint8_t*>(malloc(*size));
    if(!*buffer) abort();
    *max=0;
}
inline void CUPTIAPI completed(CUcontext ctx,uint32_t stream,uint8_t* buffer,size_t,size_t n) {
    lock_guard<mutex> lock(mu);
    CUpti_Activity* raw=nullptr;
    while(n) {
        auto status=cuptiActivityGetNextRecord(buffer,n,&raw);
        if(status==CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        if(status!=CUPTI_SUCCESS) {callback_error=int(status);break;}
        if(raw->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto* k=reinterpret_cast<CUpti_ActivityKernel10*>(raw);
            rows.push_back({k->start,k->end,k->streamId,uint32_t(k->gridX),
                uint32_t(k->gridY),uint32_t(k->blockX),k->name?k->name:"?"});
        }
    }
    size_t count=0;
    auto status=cuptiActivityGetNumDroppedRecords(ctx,stream,&count);
    if(status==CUPTI_SUCCESS) dropped+=count;
    else callback_error=int(status);
    free(buffer);
}

struct Window {int s,d;Pattern x;};
__global__ void mark_open_window(int* tag) { *tag=1; }
__global__ void mark_close_window(int* tag) { *tag=0; }

inline void begin() {
    ok(cuptiActivityRegisterCallbacks(request,completed));
    ok(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
}
} // namespace activity

void profile(System& sys,const string& folder,int seed) {
    namespace act=activity;
    vector<act::Window> windows;
    Device<int> marker{1};
    // Register callbacks after allocating CUDA resources. Primary timing
    // uses a different executable with no tracing or profiling library.
    act::begin();
    for(auto [s,d]:array<pair<int,int>,2>{{{0,0},{2,2}}}) {
        Trace tr(seed,s,d,sys.b.host,sys.b.hot.p);
        sys.b.prepare(tr);
        for(auto x:cases()) {
            sys.reset();
            for(int t=0;t<4;t++) sys.step(x,t);
            CU(cudaStreamSynchronize(sys.b.io));
            act::mark_open_window<<<1,1,0,sys.b.io>>>(marker.p);
            for(int t=4;t<Steps;t++) sys.step(x,t);
            act::mark_close_window<<<1,1,0,sys.b.io>>>(marker.p);
            CU(cudaStreamSynchronize(sys.b.io));
            windows.push_back({s,d,x});
            sys.validate(x,tr);
        }
    }
    act::ok(cuptiActivityFlushAll(0));
    act::ok(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    lock_guard<mutex> lock(act::mu);
    cerr<<"records="<<act::rows.size()<<" dropped="<<act::dropped
        <<" callback_error="<<act::callback_error<<"\n";
    check(act::dropped==0 && act::callback_error==0,"CUPTI delivery");
    sort(act::rows.begin(),act::rows.end(),[](const auto& a,const auto& b){return a.start<b.start;});
    ofstream out(folder+"/trace.csv"),names(folder+"/kernels.txt");
    out<<"seed,src,dst,work,arm,schedule,kernel,stream,gx,gy,bx,start_ns,end_ns\n";
    size_t pos=0;
    map<string,int> ids;
    for(const auto& w:windows) {
        while(pos<act::rows.size() && act::rows[pos].name.find("mark_open_window")==string::npos)pos++;
        check(pos<act::rows.size(),"missing start");
        auto start=act::rows[pos++].start;
        int n=0;
        while(pos<act::rows.size() && act::rows[pos].name.find("mark_close_window")==string::npos) {
            auto& k=act::rows[pos++];
            check(k.end>k.start,"inconsistent kernel range");
            auto it=ids.emplace(k.name,int(ids.size())).first;
            out<<seed<<','<<patterns[w.s]<<','<<patterns[w.d]<<','<<works[w.x.work]<<','
               <<moves[w.x.move]<<','<<orders[w.x.order]<<','<<it->second<<','<<k.stream<<','
               <<k.gx<<','<<k.gy<<','<<k.bx<<','<<k.start-start<<','<<k.end-start<<'\n';
            n++;
        }
        check(n>0 && pos<act::rows.size(),"empty or unclosed kernel window");
        ++pos;
    }
    for(auto& id:ids) names<<id.second<<' '<<id.first<<'\n';
    check(out && names,"trace write");
    cerr<<"windows="<<windows.size()<<" complete\n";
}
} // namespace overlap

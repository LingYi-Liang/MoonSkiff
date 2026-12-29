// 64 MiB CPU/NPU transfer control. Compile with -DHOST_CHECK for geometry
// and byte validation only. That build never emits benchmark timings.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef HOST_CHECK
#include <acl/acl.h>
#endif

namespace bench {
using Byte = unsigned char;
using Slots = std::array<int,16>;
using Groups = std::map<std::pair<int,int>,std::vector<Slots>>;
using Clock = std::chrono::steady_clock;
constexpr size_t page=524288, bytes=8*16*page;
constexpr int layers=8, pages=16;
void check(bool ok,const std::string& msg) {
    if(!ok)throw std::runtime_error(msg);
}

Groups parse(const std::string& path) {
    std::ifstream f(path);
    std::string line;
    check(bool(std::getline(f,line))&&line.find("sweep,r,trial,p0,")==0,"invalid trace header");
    Groups groups;
    while(std::getline(f,line)){
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream row(line);
        int s,r,t;
        check(bool(row>>s>>r>>t),"invalid trial");
        if(s==999)continue; // one original baseline descriptor in span format
        check(s>=0 && s<6 && (r==1||r==2||r==4||r==8||r==12||r==16),"bad cell");
        auto& list=groups[{s,r}];
        check(t==int(list.size()) && t<7,"trial sequence");
        Slots ids{};
        uint32_t seen=0;
        int n=0;
        for(int i=0;i<pages;++i) {
            int j;
            check(bool(row>>j) && j>=0 && j<32,"slot range");
            check(!(seen & (uint32_t(1)<<j)),"non-unique host slot");
            seen |= uint32_t(1)<<j;
            if(i==0||j!=ids[i-1]+1)++n;
            ids[i]=j;
        }
        check(r==n && (list.empty() || list.back()!=ids),"wrong run count or duplicate");
        std::string extra;
        check(!(row>>extra),"unexpected trace fields");
        list.push_back(ids);
    }
    check(groups.size()==36,"incomplete grid");
    for(const auto& kv:groups)check(kv.second.size()==7,"incomplete cell");
    return groups;
}

struct Copies {
    void* dst[128];
    void* src[128];
    size_t len[128], cap[128];
    int count=0;
    void add(void* d,void* s,size_t n){
        dst[count]=d;src[count]=s;len[count]=cap[count]=n;++count;
    }
};

#ifndef HOST_CHECK
void aclcheck(aclError rc,const char* call) {
    if(rc!=ACL_SUCCESS)
        throw std::runtime_error(std::string(call)+" error="+std::to_string(rc));
}
#define ACL_CALL(x) aclcheck((x),#x)
#endif

struct Device {
    Byte *host=nullptr,*from=nullptr,*to=nullptr;
#ifdef HOST_CHECK
    std::vector<Byte> hp,dp,dr;
    Device():hp(bytes*2),dp(bytes),dr(bytes){
        host=hp.data();from=dp.data();to=dr.data();
    }
    void upload(const Byte* src){std::memcpy(from,src,bytes);}
    void poison(){std::memset(to,0xff,bytes);}
    void read(Byte* dst){std::memcpy(dst,to,bytes);}
    void finish(){}
    void submit(Copies& c,bool,bool batch){
        // Exercise the permitted out-of-order execution for the batch control.
        for(int n=0;n<c.count;++n){
            int k=batch?c.count-n-1:n;
            std::memcpy(c.dst[k],c.src[k],c.len[k]);
        }
    }
#else
    aclrtStream stream=nullptr;
    aclrtMemcpyBatchAttr attr[2]{};
    size_t first=0;
    Device(){
        ACL_CALL(aclInit(nullptr));
        ACL_CALL(aclrtSetDevice(0));
        ACL_CALL(aclrtCreateStream(&stream));
        int32_t id=0;
        ACL_CALL(aclrtGetDevice(&id));
        const char* soc=aclrtGetSocName();
        std::cout<<"soc="<<(soc?soc:"unknown")<<" logical_device="<<id<<std::endl;
        void* h=nullptr;void* x=nullptr;void* y=nullptr;
        ACL_CALL(aclrtMallocHost(&h,2*bytes));
        ACL_CALL(aclrtMalloc(&x,bytes,ACL_MEM_MALLOC_NORMAL_ONLY));
        ACL_CALL(aclrtMalloc(&y,bytes,ACL_MEM_MALLOC_NORMAL_ONLY));
        host=static_cast<Byte*>(h);from=static_cast<Byte*>(x);to=static_cast<Byte*>(y);
        aclrtMemLocation cpu{},npu{};
        cpu.type=ACL_MEM_LOCATION_TYPE_HOST;cpu.id=0;
        npu.type=ACL_MEM_LOCATION_TYPE_DEVICE;npu.id=id;
        attr[0].srcLoc=cpu;attr[0].dstLoc=npu;
        attr[1].srcLoc=npu;attr[1].dstLoc=cpu;
    }
    ~Device(){
        if(aclrtSynchronizeStream(stream)==ACL_SUCCESS){
            aclrtDestroyStream(stream);
            aclrtFree(to);aclrtFree(from);aclrtFreeHost(host);
            aclrtResetDevice(0);
            aclFinalize();
        }
    }
    void upload(const Byte* src){ACL_CALL(aclrtMemcpy(from,bytes,src,bytes,ACL_MEMCPY_HOST_TO_DEVICE));}
    void poison(){ACL_CALL(aclrtMemset(to,bytes,255,bytes));}
    void read(Byte* dst){ACL_CALL(aclrtMemcpy(dst,bytes,to,bytes,ACL_MEMCPY_DEVICE_TO_HOST));}
    void finish(){ACL_CALL(aclrtSynchronizeStream(stream));}
    void submit(Copies& c,bool save,bool batch) {
        if(batch) {
            size_t fail=SIZE_MAX;
            auto rc=aclrtMemcpyBatchAsync(c.dst,c.cap,c.src,c.len,c.count,
                                          &attr[save?1:0],&first,1,&fail,stream);
            if(rc!=ACL_SUCCESS){
                std::cerr<<"batch failed, descriptors="<<c.count<<" D2H="<<save
                         <<" failIndex="<<fail<<std::endl;
                aclcheck(rc,"aclrtMemcpyBatchAsync");
            }
        } else {
            auto kind=save?ACL_MEMCPY_DEVICE_TO_HOST:ACL_MEMCPY_HOST_TO_DEVICE;
            for(int i=0;i<c.count;++i)
                ACL_CALL(aclrtMemcpyAsync(c.dst[i],c.cap[i],c.src[i],c.len[i],kind,stream));
        }
    }
#endif
};
struct Schedule {
    Copies save, load[layers];
    std::vector<Byte> gold,checkbuf;
    Device d;
    int verified=0;
    Schedule():gold(bytes),checkbuf(bytes) {
        // Distinct content at every logical page. No model or external data.
        std::mt19937 rng(47291);
        for(size_t i=0;i<bytes;i+=4) {
            uint32_t u=rng();
            std::memcpy(gold.data()+i,&u,4);
        }
        d.upload(gold.data());
    }
    void prepare(const Slots& ids,int r) {
        save.count=0;
        for(int l=0;l<layers;++l) {
            load[l].count=0;
            for(int k=0;k<pages;){
                int end=k+1;
                while(end<pages && ids[end]==ids[end-1]+1)++end;
                auto* h=d.host+(l*32+ids[k])*page;
                size_t off=(l*pages+k)*page;
                size_t n=(end-k)*page;
                save.add(h,d.from+off,n);
                load[l].add(d.to+off,h,n);
                k=end;
            }
            check(load[l].count==r,"H2D descriptor count");
        }
        check(save.count==r*layers,"D2H descriptor count");
    }

    void validate(const Slots& ids,int r,int arm) {
        prepare(ids,r);
        d.poison();
        std::memset(d.host,255,2*bytes);
        d.submit(save,true,arm&1);
        d.finish();
        for(int l=0;l<layers;++l)for(int j=0;j<pages;++j) {
            auto h=d.host+(l*32+ids[j])*page;
            auto expected=gold.data()+(l*pages+j)*page;
            check(!std::memcmp(h,expected,page),"incorrect D2H");
        }
        for(auto& ops:load)d.submit(ops,false,arm&2);
        d.finish();
        d.read(checkbuf.data());
        check(gold==checkbuf,"incorrect H2D");
        ++verified;
    }
#ifndef HOST_CHECK
    void measure(const Slots& ids,int s,int r,int j,int arm,int slot,std::ostream& out) {
        auto t0=Clock::now();
        prepare(ids,r);
        auto t1=Clock::now();
        d.submit(save,true,arm&1);
        auto t2=Clock::now();
        d.finish();
        auto t3=Clock::now();
        for(auto& ops:load)d.submit(ops,false,arm&2);
        auto t4=Clock::now();
        d.finish();
        auto t5=Clock::now();
        auto us=[](auto a,auto b){return std::chrono::duration<double,std::micro>(b-a).count();};
        if(j>=0) out<<s<<','<<r<<','<<j<<','<<slot<<','<<arm<<','<<us(t0,t1)<<','
                      <<us(t1,t2)<<','<<us(t1,t3)<<','<<us(t3,t4)<<','<<us(t3,t5)<<','<<us(t0,t5)<<'\n';
    }
#endif
};

int run(int argc,char**argv){
    check(argc==5,"expected trace output_prefix seed host|smoke|full");
    auto groups=parse(argv[1]);
    std::string mode=argv[4],prefix=argv[2];
    std::mt19937 rng(std::stoul(argv[3]));
    std::array<int,4> arms{0,1,2,3};
    std::array<int,6> runs{1,2,4,8,12,16};
#ifdef HOST_CHECK
    check(mode=="host","CPU builds cannot run the timing sweep");
#else
    check(mode=="smoke"||mode=="full","mode");
    check(!std::ifstream(prefix+".csv").good(),"output exists");
    std::ofstream out;
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out.open(prefix+".csv");
    out<<"sweep,r,trial,slot,arm,descriptor_us,save_submit_us,save_us,load_submit_us,load_us,wall_us\n"
       <<std::fixed<<std::setprecision(3);
#endif
    Schedule job;
    int sweeps=mode=="full"?6:1;
    for(int s=0;s<sweeps;++s) {
        std::shuffle(runs.begin(),runs.end(),rng);
        for(int r:runs) {
            const auto& maps=groups.at({s,r});
            for(int arm:arms)job.validate(maps[(s+arm)%7],r,arm);
#ifndef HOST_CHECK
            for(int j=-2;j<(mode=="full"?7:1);++j){
                std::shuffle(arms.begin(),arms.end(),rng);
                int slot=0;
                for(int arm:arms)job.measure(maps[(j+7)%7],s,r,j,arm,slot++,out);
            }
            out.flush();
#endif
        }
    }
    check(job.verified==24*sweeps,"coverage");
#ifndef HOST_CHECK
    out.close();
#endif
    std::cout<<"PASS "<<mode<<" trace_rows="<<groups.size()*7
             <<" validations="<<job.verified<<std::endl;
    return 0;
}
} // namespace bench

int main(int argc,char** argv) try {
    return bench::run(argc,argv);
} catch(const std::exception& ex) {
    std::cerr<<ex.what()<<std::endl;
    return 1;
}

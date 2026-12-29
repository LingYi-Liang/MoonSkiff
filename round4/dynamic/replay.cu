// Last control. Addresses change every trial, while the native writer,
// consumer, pinned arena and device layout stay the same.
#include "../../.build/cycle_body.cuh"
#include <array>
namespace dynamic_map {
using Table=std::array<int,pages>;
constexpr int q=64;
constexpr size_t bytes=cycle::page_bytes;
constexpr int max_ops=layers*pages;
const char* names[]={"plain","save_batch","load_batch","both"};

Table draw(int r,std::mt19937& rng) {
    vector<int> cuts(pages-1),perm(r);
    std::iota(cuts.begin(),cuts.end(),1);
    std::shuffle(cuts.begin(),cuts.end(),rng);
    cuts.resize(r-1);
    cuts.push_back(0);
    cuts.push_back(pages);
    std::sort(cuts.begin(),cuts.end());
    std::iota(perm.begin(),perm.end(),0);
    std::shuffle(perm.begin(),perm.end(),rng);
    int off=std::uniform_int_distribution<int>(0,host_pages-pages-r+1)(rng);
    Table ids{};
    for (int i:perm) {
        for(int j=cuts[i];j<cuts[i+1];++j)ids[j]=off++;
        ++off;
    }
    require(off<=host_pages+1,"page map bounds");
    return ids;
}

struct Request {
    cycle::Context c;
    Span spans[pages];
    void* dst[max_ops];
    const void* src[max_ops];
    size_t sz[max_ops];
    int n=0;
    vector<float> reference;

    Request(){
        auto& e=c.e;
        e.pack_host(1,999,4242);
        auto plan=e.make(1,1);
        e.reset();
        e.run(plan,q,PIPE);
        e.check_kv(1);
        reference=e.fetch(q);
        int points=0;
        double err=e.cpu_ref(reference,q,points);
        cout<<"Reference FP64 "<<points<<' '<<err<<std::endl;
    }
    void map(const Table& ids){
        n=0;
        for(int i=0;i<pages;){
            int end=i+1;
            while(end<pages && ids[end]==ids[end-1]+1)++end;
            spans[n++]={i,ids[i],end-i};
            i=end;
        }
    }
    template<bool Save, bool Batch>
    inline void issue(int first,int stop){
        auto& e=c.e;
        int count=0;
        BF* device=Save?c.written:e.dev;
        for (int l=first;l<stop;l++) for(int j=0;j<n;++j) {
            Span b=spans[j];
            BF* h=e.host[1]+(l*host_pages+b.physical)*page_elems;
            BF* d=device+(l*pages+b.logical)*page_elems;
            size_t len=b.len*bytes;
            if constexpr(Batch) {
                src[count]=Save?d:h;
                dst[count]=Save?h:d;
                sz[count]=len;
                ++count;
            } else {
                CU(cudaMemcpyAsync(Save?h:d,Save?d:h,len,
                    Save?cudaMemcpyDeviceToHost:cudaMemcpyHostToDevice,e.io));
            }
        }
        if constexpr(Batch) {
            cudaMemcpyAttributes attr{};
            attr.srcAccessOrder=cudaMemcpySrcAccessOrderStream;
            size_t index=0;
            CU(cudaMemcpyBatchAsync(dst,src,sz,count,&attr,&index,1,e.io));
        }
    }
    struct Timing {
        double save,load,wall,save_submit,load_submit;
    };
    Timing run(const Table& ids,int arm){
        auto& e=c.e;
        auto input=reinterpret_cast<const uint4*>(c.inputs);
        auto output=reinterpret_cast<uint4*>(c.written);
        auto t0=Clock::now();
        map(ids);
        for(int l=0;l<layers;++l)
            cycle::write_kv<1><<<cycle::n_tokens,cycle::channels/8,0,e.io>>>
                (input,c.slots,output,l);
        CU(cudaPeekAtLastError());
        if(arm&1) issue<true,true>(0,layers);
        else issue<true,false>(0,layers);
        CU(cudaEventRecord(e.stop,e.io));
        auto sa=Clock::now();
        CU(cudaEventSynchronize(e.stop));
        auto t1=Clock::now();
        for (int l=0;l<layers;++l) {
            if(arm&2) issue<false,true>(l,l+1);
            else issue<false,false>(l,l+1);
            CU(cudaEventRecord(e.ready[l],e.io));
            CU(cudaStreamWaitEvent(e.sm,e.ready[l]));
            consume_opt(e.sm,e.dev,e.qdev,e.tmp,e.result,l,1,q);
        }
        CU(cudaPeekAtLastError());
        CU(cudaEventRecord(e.stop,e.sm));
        auto sb=Clock::now();
        CU(cudaEventSynchronize(e.stop));
        auto t2=Clock::now();
        return {us(t1)-us(t0),us(t2)-us(t1),us(t2)-us(t0),us(sa)-us(t0),us(sb)-us(t1)};
    }
    void check(const Table& ids,int arm) {
        auto& e=c.e;
        e.reset();
        CU(cudaMemsetAsync(c.written,0xff,payload,e.io));
        std::memset(e.host[1],0xff,2*payload);
        run(ids,arm);
        for(int l=0;l<layers;l++) for(int j=0;j<pages;j++) {
            auto x=e.host[1]+(l*host_pages+ids[j])*page_elems;
            auto y=e.canonical.data()+(l*pages+j)*page_elems;
            require(std::memcmp(x,y,bytes)==0,"host mismatch");
        }
        // The second unused pinned arena is verification scratch.
        CU(cudaMemcpy(e.host[2],e.dev,payload,cudaMemcpyDeviceToHost));
        require(std::memcmp(e.host[2],e.canonical.data(),payload)==0,"reload mismatch");
        auto out=e.fetch(q);
        require(std::memcmp(out.data(),reference.data(),out.size()*sizeof(float))==0,
                "consumer mismatch");
    }
};
void study(const string& root,int seed,bool pilot) {
    require(!std::ifstream(root+"timing.csv").good(),"output exists");
    for (auto x:{&raw,&geom,&valid}) x->exceptions(std::ios::badbit|std::ios::failbit);
    raw.open(root+"timing.csv"); geom.open(root+"geometry.csv");valid.open(root+"checks.csv");
    raw<<"sweep,r,trial,slot,arm,runs_per_layer,save_us,reload_us,wall_us,save_submit_us,reload_submit_us\n"
       <<std::fixed<<std::setprecision(3);
    valid<<"sweep,r,trial,arm,host_bytes,reload_bytes,consumer_elements\n";
    geom<<"sweep,r,trial";
    for(int i=0;i<pages;++i)geom<<",p"<<i;
    geom<<'\n';
    CU(cudaSetDevice(0));
    opt_init();kv::version=4;
    Request job;
    std::mt19937 rng(seed);
    vector<int> arms={0,1,2,3};
    vector<int> runs=pilot?vector<int>{1,16}:vector<int>{1,2,4,8,12,16};
    const int sweeps=pilot?1:6,nt=pilot?2:7;
    for(int w=0;w<16;++w)job.run(draw(8,rng),w%4);
    for(int s=0;s<sweeps;++s) {
        std::shuffle(runs.begin(),runs.end(),rng);
        for(int r:runs) {
            vector<Table> saved;
            Table prev{};
            for(int j=-2;j<nt;++j) {
                Table ids=draw(r,rng);
                while(ids==prev)ids=draw(r,rng);
                prev=ids;
                if(j>=0){
                    saved.push_back(ids);
                    geom<<s<<','<<r<<','<<j;
                    for(int i:ids)geom<<','<<i;
                    geom<<'\n';
                }
                std::shuffle(arms.begin(),arms.end(),rng);
                int slot=0;
                for(int arm:arms) {
                    auto x=job.run(ids,arm);
                    require(job.n==r,"span count");
                    if(j<0)continue;
                    raw<<s<<','<<r<<','<<j<<','<<slot++<<','<<names[arm]<<','<<job.n
                       <<','<<x.save<<','<<x.load<<','<<x.wall<<','<<x.save_submit
                       <<','<<x.load_submit<<'\n';
                    ++rows;
                }
            }
            for(int j=0;j<nt;++j)for(int arm:arms){
                job.check(saved[j],arm);
                valid<<s<<','<<r<<','<<j<<','<<names[arm]<<','<<payload<<','
                     <<payload<<','<<job.reference.size()<<'\n';
                ++checks;
            }
            raw.flush();valid.flush();geom.flush();
            if(std::ifstream(root+"STOP").good())throw std::runtime_error("host stop");
        }
        cout<<"sweep "<<s<<" trials "<<rows<<" checks "<<checks<<std::endl;
    }
    raw.close();valid.close();geom.close();
    require(rows==int(runs.size())*sweeps*nt*4 && checks==rows,"incomplete");
    cout<<"PASS "<<rows<<' '<<checks<<std::endl;
}
} // namespace dynamic_map

int main(int argc,char**argv) try {
    require(argc==4,"dynamic directory seed smoke|full");
    dynamic_map::study(string(argv[1])+"/",std::stoi(argv[2]),string(argv[3])=="smoke");
    return 0;
} catch(const std::exception& e) {
    cerr<<e.what()<<std::endl;
    return 1;
}

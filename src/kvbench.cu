// Single-GPU H2D and real prefix-attention microbenchmark; no model files.
#include "gqa.cuh"
#include <array>
#include <random>
#include <string>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <cmath>
#include <map>
#include <sstream>
#include <vector>
#include <stdexcept>

using namespace kv;
using Clock=std::chrono::steady_clock;
using std::string;
using std::vector;
using std::cerr;
using std::cout;
static const auto origin=Clock::now();
static const auto epoch=std::chrono::system_clock::now();
double us(Clock::time_point t=Clock::now()){
    return std::chrono::duration<double,std::micro>(t-origin).count();
}
#define CU(x) do{cudaError_t e_=(x); if(e_!=cudaSuccess) throw std::runtime_error( \
   string(__FILE__)+":"+std::to_string(__LINE__)+" "+#x+" / "+cudaGetErrorString(e_));}while(0)
void require(bool ok,const string& s){if(!ok) throw std::runtime_error(s);}
constexpr size_t payload=size_t(data_elems)*sizeof(BF);
constexpr int host_pages=2*pages;
static_assert(sizeof(BF)==2);
struct Span{int logical,physical,len;};
struct Op{BF* dst; const BF* src; size_t bytes;};
struct Plan{
    int pack, fence;
    vector<vector<Op>> waves;
    int nops=0;
};
struct Sample{double t,wall,submit,gpu;};
enum Kind {PIPE,COPY,CALC};
const char *kindname[]={"pipe","copy","calc"};
std::ofstream raw,valid,geom;
int rows=0,checks=0;

struct Engine {
    vector<BF> canonical,query;
    std::array<BF*,9> host{};
    BF *dev=nullptr,*qdev=nullptr;
    float *tmp=nullptr,*result=nullptr;
    cudaStream_t io{},sm{};
    cudaEvent_t start{},stop{},final{},ready[layers]{};
    vector<Span> spans;
    Engine():canonical(data_elems),query(max_out){
        size_t avail,total;
        CU(cudaMemGetInfo(&avail,&total));
        require(avail>size_t(1500)*1024*1024,"Less than 1500 MiB free after context creation. Stop.");
        std::mt19937 data(47291);
        auto draw=[&](){ return __float2bfloat16_rn((int(data()&4095)-2048)*(1.0f/1024)); };
        for(BF& b:canonical)b=draw();
        for(BF& b:query)b=draw();
        for(int g:{1,2,4,8}) CU(cudaMallocHost(&host[g],payload*2));
        CU(cudaMalloc(&dev,payload));
        CU(cudaMalloc(&qdev,max_out*sizeof(BF)));
        CU(cudaMalloc(&result,max_out*sizeof(float)));
        CU(cudaMalloc(&tmp,max_mid*sizeof(float)));
        CU(cudaMemcpy(qdev,query.data(),max_out*sizeof(BF),cudaMemcpyHostToDevice));
        CU(cudaStreamCreateWithFlags(&io,cudaStreamNonBlocking));
        CU(cudaStreamCreateWithFlags(&sm,cudaStreamNonBlocking));
        CU(cudaEventCreate(&start)); CU(cudaEventCreate(&stop));
        CU(cudaEventCreateWithFlags(&final,cudaEventDisableTiming));
        for(auto& r:ready)CU(cudaEventCreateWithFlags(&r,cudaEventDisableTiming));
    }
    ~Engine(){
        cudaDeviceSynchronize();
        for(auto e:ready)cudaEventDestroy(e);
        cudaEventDestroy(start);cudaEventDestroy(stop);cudaEventDestroy(final);
        cudaStreamDestroy(io);cudaStreamDestroy(sm);
        cudaFree(tmp);cudaFree(result);cudaFree(dev);cudaFree(qdev);
        for(int g:{1,2,4,8}) cudaFreeHost(host[g]);
    }
    // Choose r disjoint physical runs with one or more holes between them.
    // Across layouts, the logical page order and every source byte are the same.
    void pack_host(int r,int sweep,int seed){
        require(r>0 && r<=pages,"invalid number of runs");
        std::mt19937 rng(seed+10007*sweep+203*r);
        vector<int> lengths(r,pages/r);
        for(int i=0;i<pages%r;i++) lengths[i]++;
        std::shuffle(lengths.begin(),lengths.end(),rng);
        vector<int> phys(r),order(r);
        std::iota(order.begin(),order.end(),0);
        std::shuffle(order.begin(),order.end(),rng);
        int offset=0;
        for(int i:order){phys[i]=offset;offset+=lengths[i]+1;}
        require(offset<=host_pages,"pinned layout overflow");
        spans.clear();
        for(int i=0,p=0;i<r;i++){
            spans.push_back({p,phys[i],lengths[i]});
            p+=lengths[i];
        }
        for(int g:{1,2,4,8}){
            for(auto b:spans)for(int p=0;p<b.len;++p)for(int l=0;l<layers;l++){
                size_t ix=(((l/g)*host_pages+(b.physical+p))*g+(l%g))*size_t(page_elems);
                size_t src=(l*pages+b.logical+p)*size_t(page_elems);
                std::memcpy(host[g]+ix,canonical.data()+src,page_elems*sizeof(BF));
            }
        }
        for(auto b:spans)geom<<sweep<<','<<r<<','<<b.logical<<','<<b.physical<<','<<b.len<<'\n';
    }
    Plan make(int g,int fence){
        require(fence%g==0 && layers%fence==0 && g>=1 && g<=layers && host[g],"bad plan");
        Plan t{g,fence,{}};
        size_t count=0;
        for(int first=0;first<layers;first+=fence){
            t.waves.emplace_back();
            for(int l=first;l<first+fence;l+=g){
                for(auto b:spans) {
                    auto src=host[g]+((l/g)*host_pages+b.physical)*g*page_elems;
                    auto dst=dev+((l/g)*pages+b.logical)*g*page_elems;
                    size_t bytes=size_t(b.len)*g*page_elems*sizeof(BF);
                    t.waves.back().push_back({dst,src,bytes});
                    count+=bytes;t.nops++;
                }
            }
        }
        require(count==payload,"wrong transfer volume");
        return t;
    }
    void enqueue(const Plan& t,int nq,Kind kind){
        // Each event releases only the layers it owns. DMA for later groups is
        // independent. Terminal join makes start/stop capture both streams.
        int l=0;
        for(int j=0;j<int(t.waves.size());j++){
            if(kind!=CALC)for(const auto& op:t.waves[j])
                CU(cudaMemcpyAsync(op.dst,op.src,op.bytes,cudaMemcpyHostToDevice,io));
            if(kind!=COPY){
                if(kind==PIPE){
                    CU(cudaEventRecord(ready[j],io));CU(cudaStreamWaitEvent(sm,ready[j]));
                }
                for(int k=0;k<t.fence;k++,l++)consume(kind==PIPE?sm:io,dev,qdev,tmp,result,l,t.pack,nq);
            }
        }
        if(kind==PIPE){CU(cudaEventRecord(final,sm));CU(cudaStreamWaitEvent(io,final));}
        CU(cudaPeekAtLastError());
    }
    cudaGraphExec_t graph(const Plan& t,int nq,Kind k){
        cudaGraph_t cap;
        cudaGraphExec_t exec;
        CU(cudaStreamBeginCapture(io,cudaStreamCaptureModeThreadLocal));
        enqueue(t,nq,k);
        CU(cudaStreamEndCapture(io,&cap));
        CU(cudaGraphInstantiate(&exec,cap,0));
        CU(cudaGraphDestroy(cap));
        return exec;
    }
    Sample run(const Plan& t,int nq,Kind k,cudaGraphExec_t gr=nullptr){
        auto t0=Clock::now();
        CU(cudaEventRecord(start,io));
        if(gr)CU(cudaGraphLaunch(gr,io));else enqueue(t,nq,k);
        CU(cudaEventRecord(stop,io));
        auto t1=Clock::now();
        CU(cudaEventSynchronize(stop));
        auto t2=Clock::now();
        float ms;
        CU(cudaEventElapsedTime(&ms,start,stop));
        return {us(t0),us(t2)-us(t0),us(t1)-us(t0),ms*1.e3};
    }
    void reset(){
        CU(cudaMemsetAsync(dev,0xff,payload,io));
        CU(cudaMemsetAsync(result,0xff,sizeof(float)*max_out,io));
        CU(cudaStreamSynchronize(io));
    }
    void check_kv(int g) {
        vector<BF> out(data_elems);
        CU(cudaMemcpy(out.data(),dev,payload,cudaMemcpyDeviceToHost));
        for(int l=0;l<layers;l++) for(int p=0;p<pages;p++){
            int idx=((l/g)*pages+p)*g+l%g;
            require(!std::memcmp(out.data()+idx*page_elems,canonical.data()+(l*pages+p)*page_elems,
                              size_t(page_elems)*sizeof(BF)), "KV byte mismatch");
        }
    }
    vector<float> fetch(int nq){
        vector<float> out(layers*nq*row);
        CU(cudaMemcpy2D(out.data(),nq*row*sizeof(float),result,maxq*row*sizeof(float),
                        nq*row*sizeof(float),layers,cudaMemcpyDeviceToHost));
        for(auto x:out)require(std::isfinite(x),"nonfinite attention result");
        return out;
    }
    // Independent scalar FP64 softmax uses canonical [layer,page,k/v,token,head,d].
    // The denominator is computed after the full 2048-token maximum is known.
    double cpu_ref(const vector<float>& out,int nq,int& n){
        double err=0;
        vector<int> positions{0};
        if(nq>1)positions.push_back(nq-1);
        for(int l:{0,3,7})for(int h:{0,1,6,15})for(int qi:positions){
            double q[dim], y[dim]={}, logits[pages*page_tokens], m=-INFINITY,den=0;
            for(int j=0;j<dim;j++) q[j]=__bfloat162float(query[(l*maxq+qi)*row+h*dim+j]);
            for(int i=0;i<pages*page_tokens;i++){
                int k=(l*pages+i/page_tokens)*page_elems+(i%page_tokens*kv_heads+(h*kv_heads)/q_heads)*dim;
                double z=0;
                for(int j=0;j<dim;j++)z+=q[j]*__bfloat162float(canonical[k+j]);
                logits[i]=z/std::sqrt(double(dim));
                m=std::max(m,logits[i]);
            }
            for(int i=0;i<pages*page_tokens;i++){
                int v=(l*pages+i/page_tokens)*page_elems+plane+(i%page_tokens*kv_heads+h/2)*dim;
                double w=std::exp(logits[i]-m);den+=w;
                for(int j=0;j<dim;j++)y[j]+=w*__bfloat162float(canonical[j+v]);
            }
            for(int j=0;j<dim;j++){
                err=std::max(err,std::abs(y[j]/den-out[(l*nq+qi)*row+h*dim+j]));++n;
            }
        }
        require(err<0.00002,"CPU FP64 reference failed");
        return err;
    }
};
struct Case {
    Plan plan;
    bool graph;
    cudaGraphExec_t exec=nullptr;
};
void record(const Sample& x,int sweep,int r,int q,Kind k,int trial,int order,const Case &a){
    raw<<rows++<<','<<sweep<<','<<r<<','<<q<<','<<kindname[k]<<','<<trial<<','<<order<<','
       <<(a.graph?"graph":"eager")<<','<<a.plan.pack<<','<<a.plan.fence<<','
       <<(k==CALC?0:a.plan.nops)<<','<<(k==CALC?0:payload)<<','
       <<x.t<<','<<x.wall<<','<<x.submit<<','<<x.gpu<<'\n';
}
struct Config {
    string directory;
    string suite;
    int seed, rounds, trials;
    vector<int> runs,qs;
};
struct DestroyGraphs {
    vector<Case> &cs;
    ~DestroyGraphs(){for(auto &a:cs)if(a.exec)cudaGraphExecDestroy(a.exec);}
};
void cell(Engine &e,const Config& cfg,Kind k,int sweep,int r,int q,std::mt19937& rng,bool do_ref){
    vector<Case> cs;
    bool ctrl=cfg.suite=="control";
    for(bool graph:{false,true}) for(int g:{1,2,4,8}){
        cs.push_back({e.make(g,g),graph});
        if(ctrl && k==PIPE && g<8)cs.push_back({e.make(g,8),graph});
    }
    DestroyGraphs cleanup{cs};
    vector<float> ref;
    for(auto &a:cs){
        if(a.graph)a.exec=e.graph(a.plan,q,k);
        // Every candidate reads a fully initialized buffer. Check each pipeline
        // configuration outside timing. Rounds >0 also test new source orders.
        if(k==PIPE){
            e.reset();
            e.run(a.plan,q,k,a.exec);
            auto data=e.fetch(q);
            if(ref.empty())ref=data;
            require(!std::memcmp(ref.data(),data.data(),data.size()*sizeof(float)),"strategy result mismatch");
            double err=0;
            int nref=0;
            if(do_ref && !a.graph && a.plan.pack==1 && a.plan.fence==1)
                err=e.cpu_ref(data,q,nref);
            bool bytes=(q==cfg.qs[0]);
            if(bytes)e.check_kv(a.plan.pack);
            valid<<sweep<<','<<r<<','<<q<<','<<(a.graph?"graph":"eager")<<','<<a.plan.pack<<','
                 <<a.plan.fence<<','<<data.size()<<','<<(bytes?payload:0)<<','<<nref<<',';
            if(nref)valid<<std::scientific<<std::setprecision(12)<<err;
            valid<<'\n';++checks;
        }
    }
    vector<int> order(cs.size());std::iota(order.begin(),order.end(),0);
    if(k==CALC){
        // Refill once before each independent compute-only series.
        std::shuffle(order.begin(),order.end(),rng);
        for(int j:order){
            auto& a=cs[j];e.run(a.plan,q,COPY);
            for(int n=0;n<3;n++)e.run(a.plan,q,k,a.exec);
            for(int b=0;b<cfg.trials;b++)record(e.run(a.plan,q,k,a.exec),sweep,r,q,k,b,j,a);
        }
    } else {
        for(int b=-2;b<cfg.trials;b++){
            std::shuffle(order.begin(),order.end(),rng);
            int pos=0;
            for(int j:order){
                auto& a=cs[j];
                auto data=e.run(a.plan,q,k,a.exec);
                if(b>=0)record(data,sweep,r,q,k,b,pos,a);
                pos++;
            }
        }
    }
    raw.flush();valid.flush();
}
void run_all(Engine& e,const Config &cfg){
    std::mt19937 rng(cfg.seed);
    auto rs=cfg.runs,qs=cfg.qs;
    e.pack_host(1,999,cfg.seed);
    auto t=e.make(1,1);
    for(int i=0;i<24;i++)e.run(t,8,PIPE);
    for(int s=0;s<cfg.rounds;s++){
        std::shuffle(rs.begin(),rs.end(),rng);
        for(int r:rs){
            e.pack_host(r,s,cfg.seed);
            geom.flush();
            std::shuffle(qs.begin(),qs.end(),rng);
            if(cfg.suite!="control"){
                cell(e,cfg,COPY,s,r,0,rng,false);
                if(r==cfg.runs[0])
                    for(auto q:qs)cell(e,cfg,CALC,s,r,q,rng,false);
            }
            for(int q:qs)cell(e,cfg,PIPE,s,r,q,rng,s==0 && r==cfg.runs[0]);
            size_t avail,total;CU(cudaMemGetInfo(&avail,&total));
            cout<<"sweep "<<s<<" runs "<<r<<" samples "<<rows<<" checks "<<checks
                <<" s "<<us()/1.e6<<" freeMiB "<<avail/1048576<<std::endl;
            require(avail>size_t(700)*1048576,"Low GPU memory. Stopped after a full block.");
        }
    }
}
vector<int> parse(const string& arg,int limit){
    std::stringstream stream(arg);string v;vector<int> a;
    while(std::getline(stream,v,',')){
        int n=std::stoi(v);
        require(n>=1&&n<=limit&&std::find(a.begin(),a.end(),n)==a.end(),"invalid axis");
        a.push_back(n);
    }
    require(a.size()>0,"empty axis");return a;
}
int main(int argc,char** argv){
    try{
        require(argc==8,"Usage: kvbench existing_empty_dir suite seed sweeps trials runs_csv queries_csv");
        Config cfg{argv[1],argv[2],std::stoi(argv[3]),std::stoi(argv[4]),std::stoi(argv[5]),
                   parse(argv[6],pages),parse(argv[7],maxq)};
        require(cfg.rounds>0&&cfg.rounds<=20&&cfg.trials>0&&cfg.trials<=120,"range error");
        require(cfg.suite=="control"||cfg.suite=="pilot"||cfg.suite=="map","unknown suite");
        auto path=cfg.directory+"/";
        require(!std::ifstream(path+"timing.csv").good(),"refuse overwrite");
        raw.exceptions(std::ofstream::badbit|std::ofstream::failbit);
        valid.exceptions(std::ofstream::badbit|std::ofstream::failbit);
        geom.exceptions(std::ofstream::badbit|std::ofstream::failbit);
        raw.open(path+"timing.csv");valid.open(path+"checks.csv");geom.open(path+"geometry.csv");
        raw<<"id,sweep,runs,queries,kind,trial,order,mode,group,release_every,ops,bytes,elapsed_us,wall_us,enqueue_us,event_us\n";
        raw<<std::fixed<<std::setprecision(3);
        valid<<"sweep,runs,queries,mode,group,release_every,checked_floats,checked_bytes,ref_floats,max_abs_error\n";
        geom<<"sweep,runs,logical_start,host_start,npages\n";
        CU(cudaSetDevice(0));cudaDeviceProp p;CU(cudaGetDeviceProperties(&p,0));
        int vr,vd;CU(cudaRuntimeGetVersion(&vr));CU(cudaDriverGetVersion(&vd));
        std::ofstream info(path+"device.json");
        info<<"{\n  \"gpu\":\""<<p.name<<"\", \"cc\":\""<<p.major<<"."<<p.minor<<"\", "
            <<"\"sm\":"<<p.multiProcessorCount<<", \"copy_engines\":"<<p.asyncEngineCount
            <<", \"total_bytes\":"<<p.totalGlobalMem<<", \"l2_bytes\":"<<p.l2CacheSize
            <<", \"runtime\":"<<vr<<", \"driver_api\":"<<vd
            <<", \"epoch_start_ms\":"<<std::chrono::duration_cast<std::chrono::milliseconds>(epoch.time_since_epoch()).count()
            <<", \"pinned_bytes\":"<<8*payload<<", \"device_buffer_bytes\":"
            <<payload+max_out*(sizeof(float)+sizeof(BF))+max_mid*sizeof(float)<<"\n}\n";
        info.close();
        cout<<"GPU "<<p.name<<" SM"<<p.major<<p.minor<<" CUDA "<<vr<<"\n"<<std::flush;
        Engine e;
        // Optional, untimed export for the independent CPU reference.
        if (std::getenv("KV_EXPORT_REFERENCE")) {
            e.pack_host(16,0,cfg.seed);
            auto p=e.make(8,8);
            e.reset();e.run(p,maxq,PIPE);e.check_kv(8);
            auto y=e.fetch(maxq);
            auto dump=[&](const string &name, const auto &data){
                std::ofstream dst(path+name,std::ios::binary);
                dst.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(data[0]));
                require(dst.good(),"reference export failed");
            };
            dump("kv.bf16",e.canonical); dump("q.bf16",e.query); dump("y.f32",y);
        }
        run_all(e,cfg);
        raw.close();valid.close();geom.close();
        cout<<"OK "<<rows<<" measurements "<<checks<<" validations"<<std::endl;
        return 0;
    }catch(const std::exception &err){cerr<<"FAIL "<<err.what()<<std::endl;return 1;}
}

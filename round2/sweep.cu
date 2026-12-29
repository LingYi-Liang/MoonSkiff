#include "shared.cuh"
#include <sstream>

struct Arm {
    int v, g;
    bool graph;
    const Plan* p;
    cudaGraphExec_t ex=nullptr;
};
using Arms=vector<Arm>;
struct Clean {
    Arms &c;
    ~Clean(){for(auto &a:c)if(a.ex)cudaGraphExecDestroy(a.ex);}
};

void race(Engine &e,const vector<Plan> &plans,Kind kind,int s,int r,int q,int trials,
          std::mt19937& rng,int only_g=0) {
    Arms arms;Clean cleanup{arms};
    for(const auto& p:plans){
        if(only_g && p.pack!=only_g)continue;
        for(int v=(kind==COPY?-1:0);v<(kind==COPY?0:versions);++v)
            for(bool capture:{false,true})
                arms.push_back(Arm{v,p.pack,capture,&p});
    }
    // Compare EVERY arm with V0, including incomplete tiles at low Q.
    // Keep results for G=1 and compare the other layouts bit-for-bit.
    vector<float> control[versions];
    if(kind==CALC)e.run(*arms[0].p,1,COPY);
    for(auto &a:arms){
        kv::version=a.v;
        if(a.graph)a.ex=e.graph(*a.p,q,kind);
        if(kind==PIPE){
            e.reset();
            e.run(*a.p,q,kind,a.ex);
            auto o=e.fetch(q);
            double err=0;
            auto &first=control[a.v];
            if(first.empty()){
                if(a.v){
                    const auto &b=control[0];
                    for(size_t i=0;i<b.size();++i)err=std::max(err,std::abs(double(b[i])-o[i]));
                    require(err<1.e-5,"V0 relative validation (absolute bound) failed");
                }
                first=std::move(o);
            }else{
                require(!std::memcmp(o.data(),first.data(),o.size()*sizeof(float)),"bitwise layout mismatch");
            }
            if(q==1)e.check_kv(a.g);
            valid<<s<<','<<r<<','<<q<<','<<a.v<<','<<a.g<<','<<int(a.graph)<<','
                 <<first.size()<<','<<(q==1?payload:0)<<',';
            if(a.g==1&&!a.graph)valid<<std::scientific<<std::setprecision(9)<<err;
            valid<<'\n';++checks;
        }
    }
    vector<int> order(arms.size());std::iota(order.begin(),order.end(),0);
    for(int t=-2;t<trials;++t){
        std::shuffle(order.begin(),order.end(),rng);
        int idx=0;
        for(int aidx:order){
            auto &a=arms[aidx];kv::version=a.v;
            auto x=e.run(*a.p,q,kind,a.ex);
            if(t>=0)raw<<rows++<<','<<s<<','<<r<<','<<q<<','<<kindname[kind]<<','<<t<<','<<idx++
               <<','<<a.v<<','<<a.g<<','<<int(a.graph)<<','<<(kind==CALC?0:a.p->nops)<<','
               <<(kind==CALC?0:payload)<<','<<x.wall<<','<<x.submit<<','<<x.gpu<<','<<x.t<<'\n';
        }
    }
    raw.flush();valid.flush();
}

int main(int argc,char** argv) try {
    require(argc==9,"sweep dir seed sweeps trials R_csv Q_csv mask warm_order");
    string path=string(argv[1])+"/";
    require(!std::ifstream(path+"timing.csv").good(),"refusing to overwrite result");
    int seed=std::stoi(argv[2]),n=std::stoi(argv[3]),t=std::stoi(argv[4]);
    auto rs=parse(argv[5],pages),qs=parse(argv[6],maxq);
    string mask=argv[7];
    require(mask=="full" || mask=="joint","invalid mask");
    require(n>0&&n<=24&&t>0&&t<=40,"repetition cap");
    std::mt19937 rng(std::stoi(argv[8]));
    CU(cudaSetDevice(0));opt_init();
    cudaDeviceProp p;CU(cudaGetDeviceProperties(&p,0));
    int api=0,driver=0;CU(cudaRuntimeGetVersion(&api));CU(cudaDriverGetVersion(&driver));
    cout<<p.name<<" cc "<<p.major<<"."<<p.minor<<" runtime "<<api<<" driver "<<driver<<std::endl;
    raw.exceptions(std::ofstream::badbit|std::ofstream::failbit);
    geom.exceptions(std::ofstream::badbit|std::ofstream::failbit);
    valid.exceptions(std::ofstream::badbit|std::ofstream::failbit);
    raw.open(path+"timing.csv");geom.open(path+"geometry.csv");valid.open(path+"checks.csv");
    raw<<"id,sweep,r,q,kind,trial,position,v,g,graph,ops,bytes,wall_us,submit_us,event_us,time_us\n";
    raw<<std::fixed<<std::setprecision(3);
    valid<<"sweep,r,q,v,g,graph,outputs,checked_bytes,max_abs_v0\n";
    geom<<"sweep,runs,logical_start,host_start,npages\n";
    Engine e;
    e.pack_host(1,999,seed);auto test=e.make(1,1);
    for(int i=0;i<25;i++){kv::version=i%versions;e.run(test,8,PIPE);}
    for(int s=0;s<n;s++){
        std::shuffle(rs.begin(),rs.end(),rng);
        for(int r:rs){
            e.pack_host(r,s,seed);geom.flush();
            vector<Plan> plans;
            for(int g:{1,2,4,8}){
                auto pp=e.make(g,g);
                require(pp.nops==8*r/g,"copy count mismatch");
                plans.push_back(std::move(pp));
            }
            std::shuffle(qs.begin(),qs.end(),rng);
            if(mask=="full"){
                race(e,plans,COPY,s,r,0,t,rng);
                if(r==1){
                    vector<int> gs={1,2,4,8};
                    for(int q:qs){
                        std::shuffle(gs.begin(),gs.end(),rng);
                        for(int g:gs)race(e,plans,CALC,s,r,q,t,rng,g);
                    }
                }
            }
            for(int q:qs)race(e,plans,PIPE,s,r,q,t,rng);
            size_t free,total;CU(cudaMemGetInfo(&free,&total));
            cout<<"sweep="<<s<<" R="<<r<<" samples="<<rows<<" checks="<<checks<<" s="<<us()/1.e6<<std::endl;
            require(free>size_t(768)*1024*1024,"low device memory");
            if(std::ifstream(path+"STOP").good())throw std::runtime_error("Host telemetry stop requested");
        }
    }
    valid.close();geom.close();raw.close();
    cout<<"PASS samples="<<rows<<" checks="<<checks<<std::endl;
    return 0;
}catch(const std::exception &e){cerr<<"FAIL "<<e.what()<<'\n';return 1;}

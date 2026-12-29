#include "../round2/shared.cuh"
struct BridgeCase{
    Plan p;
    int v;
    bool graph;
    cudaGraphExec_t ex;
};
int main(int argc,char**argv)try{
    require(argc==2,"bridge out-dir");
    string root=string(argv[1])+"/";
    require(!std::ifstream(root+"timing.csv").good(),"refuse overwrite");
    CU(cudaSetDevice(0));opt_init();
    cudaDeviceProp d;CU(cudaGetDeviceProperties(&d,0));cout<<d.name<<std::endl;
    Engine e;
    geom.exceptions(std::ios::badbit|std::ios::failbit);
    raw.exceptions(std::ios::badbit|std::ios::failbit);
    geom.open(root+"geometry.csv");raw.open(root+"timing.csv");
    geom<<"sweep,runs,logical_start,host_start,npages\n";
    raw<<"sweep,r,q,v,graph,pack,f,trial,slot,ops,wall_us,event_us\n"<<std::fixed<<std::setprecision(3);
    std::mt19937 rnd(901617);
    vector<int> rs={8,16},qs={1,32,64,96};
    e.pack_host(8,999,15119);
    auto start=e.make(1,1);
    for(int z=0;z<20;++z){kv::version=z%2?0:4;e.run(start,32,PIPE);}
    for(int s=0;s<8;++s){
        std::shuffle(rs.begin(),rs.end(),rnd);
        for(int r:rs){
            e.pack_host(r,s,15119);
            std::shuffle(qs.begin(),qs.end(),rnd);
            for(int q:qs){
                vector<BridgeCase> cases;
                vector<float> reference;
                for(int v:{0,4}){
                    kv::version=v;
                    vector<float> exact;
                    for(bool graph:{false,true})for(int f:{1,2,4,8})for(int g=1;g<=f;g+=(f==1?1:f-1)){
                        Plan p=e.make(g,f);
                        require(p.nops==8*r/g,"unexpected geometry");
                        auto ex=graph?e.graph(p,q,PIPE):nullptr;
                        e.reset();e.run(p,q,PIPE,ex);
                        if(q==1)e.check_kv(g);
                        auto out=e.fetch(q);
                        if(exact.empty()){
                            if(v==0)reference=out;
                            else for(size_t j=0;j<out.size();j++)require(std::abs(reference[j]-out[j])<1.e-5,"numerical mismatch");
                            exact=out;
                        } else require(!std::memcmp(exact.data(),out.data(),out.size()*sizeof(float)),"layout mismatch");
                        cases.push_back({std::move(p),v,graph,ex});
                        checks++;
                    }
                }
                require(cases.size()==28,"bridge conditions");
                vector<int> perm(cases.size());std::iota(perm.begin(),perm.end(),0);
                for(int j=-2;j<7;j++){
                    std::shuffle(perm.begin(),perm.end(),rnd);
                    int pos=0;
                    for(int i:perm){
                        auto &c=cases[i];kv::version=c.v;
                        auto x=e.run(c.p,q,PIPE,c.ex);
                        if(j>=0){
                            raw<<s<<','<<r<<','<<q<<','<<c.v<<','<<c.graph<<','<<c.p.pack<<','<<c.p.fence
                              <<','<<j<<','<<pos++<<','<<c.p.nops<<','<<x.wall<<','<<x.gpu<<'\n';
                            rows++;
                        }
                    }
                }
                for(auto &c:cases)if(c.ex)CU(cudaGraphExecDestroy(c.ex));
                if(std::ifstream(root+"STOP").good())throw std::runtime_error("host telemetry stop");
            }
            raw.flush();geom.flush();
        }
        cout<<"sweep "<<s<<" trials "<<rows<<std::endl;
    }
    require(rows==12544&&checks==1792,"coverage");
    raw.close();geom.close();
    cout<<"PASS bridge "<<rows<<" "<<checks<<std::endl;
    return 0;
}catch(const std::exception& ex){cerr<<ex.what()<<std::endl;return 1;}

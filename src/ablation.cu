// Keep the already sealed benchmark source byte-for-byte identical.
// This translation unit reuses its buffers, stream/event code and CUDA kernels.
#define main round1_original_main
#include "kvbench.cu"
#undef main

Plan split_pair(Engine &e){
    Plan p=e.make(2,2);
    for(auto& jobs:p.waves){
        vector<Op> v;
        for(auto a:jobs){
            size_t bytes=a.bytes/2;
            require(bytes*2==a.bytes && bytes%sizeof(BF)==0,"bad split");
            v.push_back({a.dst,a.src,bytes});
            v.push_back({a.dst+bytes/sizeof(BF),a.src+bytes/sizeof(BF),bytes});
        }
        jobs=std::move(v);
    }
    p.nops*=2;
    return p;
}
int main(int argc,char** argv){
    try{
        require(argc==2,"ablation existing_empty_dir");
        string path=string(argv[1])+"/";
        require(!std::ifstream(path+"ablation.csv").good(),"output exists");
        raw.exceptions(std::ofstream::badbit|std::ofstream::failbit);
        geom.exceptions(std::ofstream::badbit|std::ofstream::failbit);
        valid.exceptions(std::ofstream::badbit|std::ofstream::failbit);
        raw.open(path+"ablation.csv"); geom.open(path+"geometry.csv");valid.open(path+"checks.csv");
        geom<<"sweep,runs,logical_start,host_start,npages\n";
        valid<<"sweep,runs,queries,mode,variant,checked_floats,checked_bytes,ref_floats,max_abs_error\n";
        raw<<"id,sweep,runs,queries,trial,order,mode,variant,pack,release_every,ops,bytes,elapsed_us,wall_us,enqueue_us,event_us\n";
        raw<<std::fixed<<std::setprecision(3);
        std::mt19937 rng(31299);
        CU(cudaSetDevice(0));
        cudaDeviceProp p;CU(cudaGetDeviceProperties(&p,0));
        cout<<"GPU "<<p.name<<"; CC "<<p.major<<"."<<p.minor<<std::endl;
        Engine e;
        e.pack_host(1,999,31299);
        auto start=e.make(1,1);
        for(int n=0;n<24;n++)e.run(start,8,PIPE);
        vector<int> rs={1,16},qs={1,8,12,24,32};
        const char* tags[]={"layer","delay2","pair_split","pair","wait_all","bulk"};
        for(int s=0;s<8;s++){
            std::shuffle(rs.begin(),rs.end(),rng);
            for(int r:rs){
                e.pack_host(r,s,31299);
                std::shuffle(qs.begin(),qs.end(),rng);
                for(int q:qs){
                    vector<Case> arms;DestroyGraphs cleanup{arms};
                    for(bool graph:{false,true})for(auto plan:{e.make(1,1),e.make(1,2),split_pair(e),
                                                                e.make(2,2),e.make(1,8),e.make(8,8)})
                        arms.push_back({plan,graph});
                    vector<float> ref;
                    for(int i=0;i<int(arms.size());i++){
                        auto &a=arms[i];
                        size_t bytes=0;
                        for(const auto& wave:a.plan.waves)for(auto &op:wave)bytes+=op.bytes;
                        require(bytes==payload,"differential byte error");
                        if(a.graph)a.exec=e.graph(a.plan,q,PIPE);
                        e.reset();
                        e.run(a.plan,q,PIPE,a.exec);
                        if(q==1)e.check_kv(a.plan.pack);
                        auto out=e.fetch(q);
                        if(ref.empty())ref=out;
                        require(!std::memcmp(ref.data(),out.data(),ref.size()*sizeof(float)),"arm mismatch");
                        double err=0;int nref=0;
                        if(s==0&&r==1&&i==0)err=e.cpu_ref(out,q,nref);
                        valid<<s<<','<<r<<','<<q<<','<<(a.graph?"graph":"eager")<<','<<tags[i%6]<<','
                             <<out.size()<<','<<(q==1?payload:0)<<','<<nref<<','<<err<<'\n';checks++;
                    }
                    vector<int> perm(arms.size());std::iota(perm.begin(),perm.end(),0);
                    for(int b=-2;b<9;b++){
                        std::shuffle(perm.begin(),perm.end(),rng);
                        int pos=0;
                        for(int i:perm){
                            auto& a=arms[i];
                            auto x=e.run(a.plan,q,PIPE,a.exec);
                            if(b>=0)raw<<rows++<<','<<s<<','<<r<<','<<q<<','<<b<<','<<pos++<<','
                              <<(a.graph?"graph":"eager")<<','<<tags[i%6]<<','<<a.plan.pack<<','<<a.plan.fence
                              <<','<<a.plan.nops<<','<<payload<<','<<x.t<<','<<x.wall<<','<<x.submit<<','<<x.gpu<<'\n';
                        }
                    }
                }
                raw.flush();valid.flush();geom.flush();
                cout<<"sweep "<<s<<" runs "<<r<<" samples "<<rows<<" s "<<us()/1e6<<std::endl;
            }
        }
        raw.close();geom.close();valid.close();
        require(rows==8640 && checks==960,"incomplete");
        cout<<"OK "<<rows<<" measurements "<<checks<<" validations"<<std::endl;
        return 0;
    }catch(const std::exception& e){cerr<<"FAIL "<<e.what()<<std::endl;return 1;}
}

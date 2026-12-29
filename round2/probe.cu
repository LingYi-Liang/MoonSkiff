#include "shared.cuh"
#include <cstdlib>
template<class T> void write_array(const string &p,const vector<T>& x) {
    std::ofstream f(p,std::ios::binary);
    f.write(reinterpret_cast<const char*>(x.data()),sizeof(T)*x.size());
    require(f.good(),"could not write "+p);
}
int main(int argc,char **argv) try{
    require(argc==2,"probe temp_directory");
    CU(cudaSetDevice(0));
    opt_init();
    Engine e;
    geom.open(string(argv[1])+"/geometry.csv");
    e.pack_host(16,0,40903);
    const string path=string(argv[1])+"/";
    write_array(path+"q.bf16",e.query);write_array(path+"kv.bf16",e.canonical);
    auto p=e.make(1,1);
    e.run(p,1,COPY);e.check_kv(1);
    for(int n:{1,8,32,96,128,13}){
        vector<float> ref;
        for(int v=0;v<versions;v++){
            kv::version=v;
            auto ex=e.graph(p,n,CALC);
            e.run(p,n,CALC,ex);
            auto data=e.fetch(n);
            if(!v)ref=data;
            double mx=0;
            for(size_t i=0;i<ref.size();i++)
                mx=std::max(mx,std::abs(double(data[i])-ref[i]));
            if(n==128)write_array(path+"v"+std::to_string(v)+".f32",data);
            if(n==128 || n==13){
                for(int g:{1,2,4,8}){
                    auto alt=e.make(g,g);
                    e.reset();
                    e.run(alt,n,PIPE);
                    e.check_kv(g);
                    auto other=e.fetch(n);
                    require(other==data,"layout mismatch");
                }
                e.run(p,1,COPY);
            }
            vector<double> times;
            for(int j=0;j<13;j++){
                auto a=e.run(p,n,CALC,ex);
                if(j>=2)times.push_back(a.gpu);
            }
            CU(cudaGraphExecDestroy(ex));
            std::sort(times.begin(),times.end());
            cout<<"Q="<<n<<" v"<<v<<" maxdiff="<<mx<<" event_us="<<times[times.size()/2]<<std::endl;
        }
    }
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}

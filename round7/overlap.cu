#include "runner.cuh"
#include "compute.cuh"
#include "refill.cuh"
#include "validation.cuh"
#ifdef TRACE_KERNELS
#include "profile.cuh"
#endif

namespace overlap {
void run(int start, int count, const string& directory) {
    using namespace r6;
    CU(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CU(cudaGetDeviceProperties(&prop,0));
    size_t free,total;
    CU(cudaMemGetInfo(&free,&total));
    check(free>size_t(2800)*1024*1024 && prop.canMapHostMemory &&
          prop.unifiedAddressing && prop.concurrentKernels,"insufficient resources for concurrent kernels");
    int driver,rt;CU(cudaDriverGetVersion(&driver));CU(cudaRuntimeGetVersion(&rt));
    cerr<<"gpu="<<prop.name<<" CUDA="<<driver<<" runtime="<<rt<<" SMs="<<prop.multiProcessorCount
        <<" free_bytes="<<free<<"\n";
    System sys;
    const auto variants=cases();
    for(auto x:variants) sys.capture(x);
#ifdef TRACE_KERNELS
    profile(sys,directory,start);
#else
    ofstream checks(directory+"/numeric.csv"),out(directory+"/samples.csv");
    check(checks && out,"missing results directory");
    out<<"seed,cell,src,dst,source_hash,target_hash,order,work,arm,schedule,steps,event_us,wall_us,attention_hash,projection_hash\n";
    out<<fixed<<setprecision(6);
    int runs=0;
    for(int seed=start;seed<start+count;seed++) {
        Rng rng(uint64_t(seed)*0xfba1b0b137ULL);
        array<pair<int,int>,4> cells={{{0,0},{1,0},{0,1},{2,2}}};
        shuffle_fixed(cells,rng);
        int c=0;
        for(auto [s,d]:cells) {
            Trace tr(seed,s,d,sys.b.host,sys.b.hot.p);
            sys.b.prepare(tr);
            if(seed==start && c==0) sanity(sys,tr,checks);
            auto methods_order=variants;
            shuffle_fixed(methods_order,rng);
            map<int,Outputs> refs;
            int pos=0;
            for(auto x:methods_order) {
                Time time=measure(sys,tr,x);
                auto result=fingerprint(sys,x.work);
                const auto& base=refs.emplace(x.work,result).first->second;
                check(base==result,"divergence in attention or GEMM output");
                out<<seed<<','<<c<<','<<patterns[s]<<','<<patterns[d]<<','<<tr.source_hash
                   <<','<<tr.dest_hash<<','<<pos++<<','<<works[x.work]<<','<<moves[x.move]
                   <<','<<orders[x.order]<<','<<Steps-4<<','<<time.gpu<<','<<time.wall
                   <<','<<result.attn<<','<<result.gemm<<'\n';
                runs++;
            }
            c++;
            out.flush();check(bool(out),"output write failure");
        }
        cerr<<"seed="<<seed<<" trajectories="<<runs<<"\n";
    }
    checks.flush();check(bool(checks),"checks write failure");
    cerr<<"complete\n";
#endif
}
} // namespace overlap

int main(int argc,char** argv) try {
    check(argc==4,"overlap FIRST_SEED NUM_SEEDS EXISTING_FRESH_DIRECTORY");
    int seed=stoi(argv[1]),n=stoi(argv[2]);
    check(seed>0 && n>0 && n<=128,"positive seeds required");
    overlap::run(seed,n,argv[3]);
    return 0;
} catch(const exception& e) { cerr<<"ERROR "<<e.what()<<"\n";return 1; }

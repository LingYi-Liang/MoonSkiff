// Independent robustness test using the same GPU code and the same copy volumes.
// Rows are scheduled in different orders without moving any physical KV data.
#include "runner.cuh"
#include "compute.cuh"
#include "refill.cuh"
#include "validation.cuh"

namespace skew {
using namespace overlap;
using namespace r6;
constexpr int Count=16;
constexpr int Active=128;
static_assert(Count*Active<S-K+Active);
const char* match[]={"uniform","balanced","concentrated"};

struct Stimulus {
    vector<int> sequence,phys,miss;
    uint64_t canonical;
    explicit Stimulus(Bench& b,Math& math,int seed,int config):
        sequence(Steps*Slots,-1),phys(N),miss(N) {
        vector<int> h(N*H/P),d(N*S/P),ordered(Count*Slots);
        vector<bf> q(N*Qdim),hidden(N*Model);
        for(int r=0;r<N;r++) {
            int id=config!=2?r:(r/8)*4+r%4+(r%8<4?0:16);
            phys[r]=id;
            int m=config==0 ? 64 : (id<16 ? Active:0);
            miss[r]=m;
            for(int j=0;j<Qdim/2;j++) {
                uint32_t bits=word(1301,(id*Qdim)/2+j);
                memcpy(q.data()+r*Qdim+2*j,&bits,4);
            }
            for(int j=0;j<Model/2;j++) {
                uint32_t bits=word(712,(id*Model)/2+j);
                memcpy(hidden.data()+r*Model+2*j,&bits,4);
            }
            iota(h.begin()+r*(H/P),h.begin()+(r+1)*(H/P),1+id*(H/P));
            iota(d.begin()+r*(S/P),d.begin()+(r+1)*(S/P),1+id*(S/P));
            Rng random(uint64_t(seed)*123456791UL+id);
            int shift=m?random()%((H-S)/m):0;
            vector<int> ids(m);
            for(int t=0;t<Count;t++) {
                iota(ids.begin(),ids.end(),0);shuffle_fixed(ids,random);
                int gap=m?K/m:K,hit=K+m;
                for(int j=0;j<K;j++) {
                    int tok=m && j%gap==0 ? S+((shift+t)%((H-S)/m))*m+ids[j/gap] : hit++;
                    sequence[(t*N+r)*K+j]=tok;
                    ordered[(t*N+id)*K+j]=tok;
                }
                check(hit==S,"wrong warm set");
            }
        }
        check(accumulate(miss.begin(),miss.end(),0)==2048,"wrong volume");
        canonical=digest(ordered);
        b.state.upload(phys.data(),b.io);
        b.host_table.upload(h.data(),b.io);
        b.table.upload(d.data(),b.io);
        b.inputs.upload(sequence.data(),b.io);
        math.q.upload(q.data(),b.io);
        math.hidden.upload(hidden.data(),b.io);
        CU(cudaStreamSynchronize(b.io));
    }
    void validate(System& sys) {
        auto& b=sys.b;
        audit_pool<<<(DRows*Words+255)/256,256,0,b.io>>>(reinterpret_cast<uint32_t*>(b.hot.p),b.tags.p,b.errors.p);
        CU(cudaGetLastError());
        for(auto& f:sys.kv) f->verify(b);
        CU(cudaStreamSynchronize(b.io));
        check(read_back(b.errors.p,1)[0]==0,"hot buffer mismatch");
        auto tags=read_back(b.tags.p,N*S), plan=read_back(b.plan.p,Flen);
        auto idx=read_back(b.indices.p,Slots), att=read_back(b.attention.p,Slots);
        auto valid=read_back(b.valid.p,N);
        auto order=read_back(b.lru.p,N*S);
        for(int r=0;r<N;r++) {
            int id=phys[r],m=miss[r],ring=K+m,gap=m?K/m:K;
            check(plan[2*Slots+r]==m && valid[r]==K,"invalid final counts");
            for(int j=0;j<S;j++) {
                int tok=j<Count*m?sequence[((j/m)*N+r)*K+(j%m)*gap]:j;
                check(tags[id*S+j]==P+id*H+tok,"invalid tag");
                int pos=j<ring?(j+Count*m)%ring:j;
                check(order[id*S+j]==pos,"invalid LRU");
            }
            for(int k=0;k<K;k++) {
                int tok=sequence[((Count-1)*N+r)*K+k];
                int row=P+id*S+(tok<S ? tok : (Count-1)*m+k/gap);
                check(idx[r*K+k]==row && att[r*K+k]==row,"wrong consumer index");
                if(tok>=S) {
                    int j=r*K+k/gap;
                    check(plan[j]==P+id*H+tok && plan[Slots+j]==row,"bad compact map");
                }
            }
        }
    }
    template<class T> uint64_t canonical_hash(T* p,int size,int layers) {
        auto host=read_back(p,N*size*layers);
        vector<int> values(host.size()*sizeof(T)/sizeof(int));
        for(int l=0;l<layers;l++) for(int r=0;r<N;r++) {
            size_t bytes=size*sizeof(T);
            memcpy(reinterpret_cast<char*>(values.data())+(l*N+phys[r])*bytes,host.data()+(l*N+r)*size,bytes);
        }
        return digest(values);
    }
    pair<uint64_t,uint64_t> results(Math& math,int w) {
        int layers=w==PIPELINE?Layers:1;
        uint64_t a=w==IDLE || w==GEMM ? 0:canonical_hash(math.y.p,Model,layers);
        uint64_t p=w==IDLE || w==ATTN ? 0:canonical_hash(math.proj.p,Out,layers);
        return {a,p};
    }
};

void run(int first,int num,const string& dir) {
    CU(cudaSetDevice(0));
    System sys;
    Trace initial(13,0,0,sys.b.host,sys.b.hot.p);
    sys.b.prepare(initial);
    vector<Pattern> cases;
    for(int a:{UPSTREAM,BOUND16,BUNDLE,BUNDLE16}) for(int w=0;w<WORKS;w++) {
        cases.push_back({a,w,PARALLEL});
        sys.capture(cases.back());
    }
    ofstream out(dir+"/samples.csv");
    check(bool(out),"output directory");
    out<<fixed<<setprecision(6);
    out<<"seed,config,input_hash,pass,order,work,arm,steps,wall_us,event_us,attn_hash,projection_hash\n";
    int count=0;
    for(int seed=first;seed<first+num;seed++) {
        Rng rng(414141ULL*seed);
        array<int,3> configs{0,1,2};
        shuffle_fixed(configs,rng);
        map<pair<bool,int>,pair<uint64_t,uint64_t>> hashes;
        uint64_t mixed=0;
        for(int c:configs) {
            auto& b=sys.b;
            Stimulus trial(b,sys.compute,seed,c);
            if(c) {
                if(!mixed) mixed=trial.canonical;
                check(mixed==trial.canonical,"changed requests");
            }
            for(int pass=0;pass<3;pass++) {
                shuffle_fixed(cases,rng);
                int pos=0;
                for(auto x:cases) {
                    sys.reset();
                    for(int t=0;t<4;t++)sys.step(x,t);
                    CU(cudaStreamSynchronize(b.io));
                    auto t0=Timer::now();
                    CU(cudaEventRecord(b.points[0],b.io));
                    for(int t=4;t<Count;t++)sys.step(x,t);
                    CU(cudaEventRecord(b.points[1],b.io));
                    CU(cudaEventSynchronize(b.points[1]));
                    auto t1=Timer::now();
                    float ms;
                    CU(cudaEventElapsedTime(&ms,b.points[0],b.points[1]));
                    trial.validate(sys);
                    auto h=trial.results(sys.compute,x.work);
                    auto key=make_pair(c!=0,x.work);
                    check(hashes.emplace(key,h).first->second==h,"output changed on reorder");
                    out<<seed<<','<<match[c]<<','<<trial.canonical<<','<<pass<<','<<pos++<<','
                       <<works[x.work]<<','<<moves[x.move]<<','<<Count-4<<','
                       <<elapsed(t0,t1)/(Count-4)<<','<<ms*1000./(Count-4)<<','<<h.first<<','<<h.second<<'\n';
                    count++;
                }
            }
        }
        out.flush();
        check(bool(out),"output error");
        cerr<<"seed="<<seed<<" checks="<<count<<"\n";
    }
    cerr<<"complete\n";
}
}
int main(int argc,char** argv) try {
    check(argc==4,"skew FIRST_SEED SEEDS DIRECTORY");
    skew::run(stoi(argv[1]),stoi(argv[2]),argv[3]);return 0;
} catch(const exception& e) { cerr<<"ERROR "<<e.what()<<"\n";return 1;}

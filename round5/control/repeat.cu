// Same runner as the primary grid. This include ends before its main().
#include "runner.cuh"

struct Control : Run {
    Batch other;
    cudaGraphExec_t other_graph = nullptr;
    bool split = false;

    void select(bool rows) {
        if (rows != split) {
            swap(other, batch);
            swap(other_graph, exec[3]);
            split = rows;
        }
    }

    void configure(int s, int d, int seed) {
        select(false);
        plan(s,d,seed);
        capture();
        other.src.clear();
        other.dst.clear();
        other.sizes.clear();
        for (int r=0; r<N; ++r) {
            auto a = distribution(s,seed,r,0);
            auto b = distribution(d,seed,r,1);
            for (int i=0; i<M; ++i) {
                other.src.push_back(host + a[i]*W);
                other.dst.push_back(hot + b[i]*W);
                other.sizes.push_back(W);
            }
        }
        check(other.sizes.size()==N*M, "split descriptor count");
        if (other_graph) CU(cudaGraphExecDestroy(other_graph));
        cudaGraph_t g;
        CU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        other.issue(stream);
        CU(cudaStreamEndCapture(stream,&g));
        CU(cudaGraphInstantiate(&other_graph,g,0));
        CU(cudaGraphDestroy(g));
    }
    ~Control() { if (other_graph) cudaGraphExecDestroy(other_graph); }
};

int main(int argc, char** argv) try {
    check(argc==3,"repeat FIRST_SEED SEEDS");
    int first=stoi(argv[1]), seeds=stoi(argv[2]);
    check(first>0 && seeds>0,"invalid arguments");
    Control run;
    int checks=0,records=0;
    cout<<"seed,cell,src,dst,src_hash,dst_hash,src_runs,dst_runs,joint_runs,bytes,hits,total,mode,pass,order,arm,reps,event_us,wall_us\n";
    cout<<fixed<<setprecision(6);
    for (int seed=first; seed<first+seeds; seed++) {
        Rng rng(uint64_t(seed)*0x52cc1dfac2ULL);
        array<int,4> cells{0,1,2,3};
        shuffle_fixed(cells,rng);
        for (int c=0; c<4; ++c) {
            int s=cells[c]/2,d=cells[c]%2;
            run.configure(s,d,seed);
            int nranges=int(run.batch.sizes.size());
            for(int g=0;g<2;g++) for(int a=0;a<5;a++) {
                run.select(a==4);
                run.validate(min(a,3),g);
                checks++;
            }
            for(int p=0;p<15;p++) {
                array<int,10> order{0,1,2,3,4,5,6,7,8,9};
                shuffle_fixed(order,rng);
                for(int pos=0; pos<10; pos++) {
                    int a=order[pos]%5;
                    bool g=order[pos]>=5;
                    run.select(a==4);
                    auto t=run.time(min(a,3),g,16);
                    cout<<seed<<','<<c<<','<<kind[s]<<','<<kind[d]<<','<<run.shash<<','<<run.dhash
                        <<','<<run.sruns<<','<<run.druns<<','<<nranges<<','<<N*M*W<<','<<N*(K-M)<<','<<N*K
                        <<','<<(g?"graph":"eager")<<','<<p<<','<<pos<<','<<(a==4?"rows":arm[a])
                        <<",16,"<<t[0]<<','<<t[1]<<'\n';
                    records++;
                }
            }
            cout.flush(); check(bool(cout),"output write failed");
        }
        cerr<<"seed="<<seed<<" cumulative_checks="<<checks<<" records="<<records<<"\n";
    }
    cerr<<"complete\n"; return 0;
} catch(const exception& e) { cerr<<"ERROR "<<e.what()<<"\n"; return 1; }

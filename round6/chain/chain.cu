#include "engine.cuh"
namespace r6 {
constexpr int SPLIT=6, MIRROR=7;
const int off[]={MAIN,LOADS,FULL,SMALL,KNOWN,SPLIT,MIRROR};
constexpr int L=sizeof(off)/sizeof(int);

void run_chain(int first,int n) {
    CU(cudaSetDevice(0));
    Bench b;
    cudaGraph_t g;
    cudaGraphExec_t front;
    CU(cudaStreamBeginCapture(b.io,cudaStreamCaptureModeThreadLocal));
    b.resolve();
    CU(cudaStreamEndCapture(b.io,&g));
    CU(cudaGraphInstantiate(&front,g,0));
    CU(cudaGraphUpload(front,b.io));
    CU(cudaGraphDestroy(g));
    CU(cudaStreamSynchronize(b.io));
    cout<<"seed,cell,src,dst,src_hash,dst_hash,order,mode,arm,steps,wall_us,event_us\n";
    cout<<fixed<<setprecision(6);
    int audits=0;
    for(int seed=first;seed<first+n;seed++) {
        Rng rng(0xbcddfeaULL*seed);
        array<int,3> cases={0,1,2};
        shuffle_fixed(cases,rng);
        for(int c=0;c<3;c++) {
            int s=cases[c]/2,d=cases[c]%2;
            Trace tr(seed,s,d,b.host,b.hot.p);
            b.prepare(tr); b.graphs(tr);
            array<int,L*2> seq;
            iota(seq.begin(),seq.end(),0);
            shuffle_fixed(seq,rng);
            for(int pos=0;pos<2*L;pos++) {
                const int a=off[seq[pos]%L];
                const bool graph=seq[pos]>=L;
                b.reset();
                auto enqueue=[&](int t) {
                    CU(cudaMemcpyAsync(b.logical.p,b.inputs.p+t*Slots,Slots*4,cudaMemcpyDeviceToDevice,b.io));
                    int front_arm = a==MIRROR ? SMALL:a;
                    if(a==SPLIT) {
                        if(graph) CU(cudaGraphLaunch(front,b.io));
                        else b.resolve();
                    } else if(graph) {
                        CU(cudaGraphLaunch(a==KNOWN ? b.ideal[t] : b.exec[front_arm],b.io));
                    } else b.launch(front_arm,a==KNOWN ? &tr.known[t]:nullptr);
                    if(a==FULL || a==SMALL || a==SPLIT || a==MIRROR) {
                        CU(cudaStreamSynchronize(b.io));
                        if(a==SPLIT || a==MIRROR) {
                            b.gather(MAIN);
                        } else {
                            bool slim=a==SMALL;
                            if(slim && b.overflow()) {
                                b.download(false); CU(cudaStreamSynchronize(b.io));
                                slim=false;
                            }
                            b.list.make(b.pinned,slim ? Cap:K,b.host,b.hot.p);
                            check(b.list.used==tr.joint[t] && b.list.total==N*M,"chain list");
                            b.list.issue(b.io);
                        }
                    }
                    CU(cudaEventRecord(b.ready,b.io));
                    CU(cudaStreamWaitEvent(b.consumer,b.ready));
                };
                for(int t=0;t<4;t++) enqueue(t);
                CU(cudaStreamSynchronize(b.consumer));
                auto t0=Timer::now();
                CU(cudaEventRecord(b.points[0],b.io));
                for(int t=4;t<Steps;t++) enqueue(t);
                CU(cudaEventRecord(b.points[1],b.consumer));
                CU(cudaEventSynchronize(b.points[1]));
                auto t1=Timer::now();
                float gpu;
                CU(cudaEventElapsedTime(&gpu,b.points[0],b.points[1]));
                b.validate(Steps-1); b.final_check(tr); audits++;
                cout<<seed<<','<<c<<','<<patterns[s]<<','<<patterns[d]<<','<<tr.source_hash<<','
                    <<tr.dest_hash<<','<<pos<<','<<(graph?"graph":"eager")<<','
                    <<(a==SPLIT?"split":a==MIRROR?"mirror":methods[a])<<','<<Steps-4<<','
                    <<elapsed(t0,t1)/(Steps-4)<<','<<gpu*1000./(Steps-4)<<'\n';
            }
        }
        cout.flush(); check(bool(cout),"write failed");
        cerr<<"seed="<<seed<<" final_state_checks="<<audits<<"\n";
    }
    CU(cudaGraphExecDestroy(front));
    cerr<<"complete\n";
}
}
int main(int argc,char** argv) try {
    check(argc==3,"chain FIRST_SEED SEEDS");
    r6::run_chain(stoi(argv[1]),stoi(argv[2]));
    return 0;
} catch (const exception& e) {cerr<<"ERROR "<<e.what()<<"\n";return 1;}

// Compile in a scratch directory with host_check.py. No NPU I/O or timers.
#include "kernel_operator.h"
#include "baseline.inc"
#define SKIFF_HOST_MODEL
#include "../pair.asc"
#include "../cube.asc"
#define HOST_ONLY
#include "data.inc"
#include "../validation.hpp"

namespace model {
using Bytes=uint8_t*;
using validation::Error;
using AscendC::kvRead;
constexpr int ne=validation::layerOutput;
constexpr uint64_t MiB=1024u*1024u;

template<class F> void launch(int nblocks,F fn){
    AscendC::grid=nblocks;
    for (int i=0;i<nblocks;i++) {
        AscendC::block=i;
        fn();
        need(AscendC::flags==0,"unpaired cube event");
    }
}

struct Model {
    vector<BF> cache=vector<BF>(layer);
    vector<float> single=vector<float>(ne),paired=vector<float>(ne),hybrid=vector<float>(ne);
    vector<float> logits=vector<float>(skiff::scores);
    vector<BF> prob=vector<BF>(2*skiff::scores);
    vector<double> ref=vector<double>(ne);
    Error errors[3];
    double row_error=0;
    bool rejected=false;
    void run(BF* source,BF* q,const BF* gold,bool check_low=false) {
        Bytes kv=(Bytes)cache.data(),query=(Bytes)q,s=(Bytes)logits.data(),p=(Bytes)prob.data();
        AscendC::kvBegin=AscendC::kvEnd=0;
        fill(cache.begin(),cache.end(),0xffff);
        launch(48,[&]{kv_write((Bytes)source,kv);});
        need(equal(cache.begin(),cache.end(),gold),"writer vs canonical");
        validation::dense(source,q,ref.data());
        AscendC::kvBegin=(uintptr_t)kv;
        AscendC::kvEnd=AscendC::kvBegin+cache.size()*2;
        fill(single.begin(),single.end(),NAN);
        fill(paired.begin(),paired.end(),NAN);
        fill(hybrid.begin(),hybrid.end(),NAN);
        fill(logits.begin(),logits.end(),NAN);
        fill(prob.begin(),prob.end(),0xffff);
        kvRead=0;
        launch(48,[&]{attention(kv,query,(Bytes)single.data());});
        need(kvRead==1024*MiB,"single read volume");
        kvRead=0;AscendC::maxUB=0;
        launch(48,[&]{attention_pair(kv,query,(Bytes)paired.data());});
        need(AscendC::maxUB==180*1024,"pair UB bytes");
        need(kvRead==512*MiB,"paired read volume");
        need(!memcmp(single.data(),paired.data(),ne*4),"reuse is not bitwise equal");
        kvRead=0;
        launch(skiff::cubeTiles*skiff::pages,[&]{cube_qk(kv,query,s);});
        need(kvRead==16*MiB,"K tile read volume");
        launch(skiff::vecBlocks,[&]{vector_prob(s,p);});
        for(int i=0;i<skiff::rows;i++){
            double sum=0;
            for(int j=0;j<N;j++){
                int k=i*2*N+j;
                double pr=validation::decode(prob[k])+validation::decode(prob[k+N]);
                need(isfinite(pr)&&pr>=0&&pr<=1.00002,"probability");
                sum+=pr;
            }
            row_error=max(row_error,abs(sum-1.0));
        }
        need(row_error<2e-5,"softmax normalization");
        launch(skiff::cubeTiles,[&]{cube_pv(p,kv,(Bytes)hybrid.data());});
        need(kvRead==32*MiB,"KV cube read volume");
        errors[0].add(single.data(),ref.data(),ne);
        errors[1].add(paired.data(),ref.data(),ne);
        errors[2].add(hybrid.data(),ref.data(),ne);
        if(check_low) {
            for(int r=0;r<skiff::rows;r++)fill_n(prob.data()+r*2*N+N,N,0);
            launch(skiff::cubeTiles,[&]{cube_pv(p,kv,(Bytes)hybrid.data());});
            Error missing;
            missing.add(hybrid.data(),ref.data(),ne);
            cout<<"negative,omit_lo,"<<missing.count<<','<<missing.maximum<<','<<missing.relative()<<endl;
            need(!missing.ok(),"weak numerical control");
            rejected=true;
        }
    }
    void report(const string& label)const{
        const char* names[]={"single","pair","cube"};
        for(int i=0;i<3;i++){
            const auto& e=errors[i];
            cout<<label<<','<<names[i]<<','<<e.count<<','<<e.maximum<<','<<e.relative()<<endl;
            need(e.ok(),"numerical gate");
        }
        cout<<"normalization,"<<label<<','<<errors[2].count/128<<','<<row_error<<",0"<<endl;
    }
};

// Cases that expose head swaps, page flips, incorrect max subtraction and missing tail tiles.
void special(const string& name) {
    Model x;
    vector<BF> source(layer),gold(layer),query(ne);
    for (int t=0;t<N;t++)for(int h=0;h<H;h++)for(int d=0;d<D;d++){
        int pos=t*C+h*D+d;
        int pageStart=t/T*pg+t%T*C+h*D+d;
        const bool spike=(t==0||t==127||t==128||t==N-1);
        // Four distinct very large logits. The chosen position cycles by query and head.
        int lane=t==0?0:t==127?1:t==128?2:3;
        BF key=roundbf(name=="boundary"&&spike&&d==lane?128.0f:0.0f);
        BF value=roundbf(name=="zero"?0.0f:float(((t*17+h*97+d*3+t/128)%511)-255)/128);
        source[pos]=gold[pageStart]=key;
        source[pos+layer/2]=gold[pageStart+plane]=value;
    }
    for(int u=0;u<1024;u++)query[u*D+((u+u/16)%4)]=roundbf(128.0f);
    x.run(source.data(),query.data(),gold.data());x.report(name);
}
}  // namespace model

int main(int argc,char** argv) try {
    need(argc==1|| (argc==2&&string(argv[1])=="--quick"),"usage");
    const int count=argc==1?L:1;
    Data data;
    need(fnv(data.gold.data(),n)==216883482842259863ULL &&
         fnv(data.query.data(),data.query.size())==14456844803813706350ULL,"input drift");
    cout<<setprecision(12);
    model::Model test;
    for(int l=0;l<count;l++)
        test.run(&data.source[l*layer],&data.query[l*MQ*row],&data.gold[l*layer],l==0);
    test.report("matched");
    need(test.rejected && test.errors[2].count==size_t(count)*model::ne,"coverage");
    if(count==L){
        for(auto name:{"zero","uniform","boundary"})model::special(name);
    }
    cout<<"PASS host operator model only; no device measurements"<<endl;return 0;
} catch(const exception& e){cerr<<"FAIL "<<e.what()<<endl;return 1;}

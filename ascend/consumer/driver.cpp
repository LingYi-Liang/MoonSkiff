// v0.2 changes the attention consumer only. Keep the v0.1 writer, allocation,
// plan parser, byte checks, copy loops, events, and timed Engine::run as compiled code.
#define main archived_main
#define enqueue_attn dispatch_consumer
#include "../attention/replay.cpp"
#undef enqueue_attn
#undef main
#include "shape.h"
#include "validation.hpp"

extern "C" void enqueue_attn(uint8_t*, uint8_t*, uint8_t*, void*);
extern "C" void enqueue_pair(uint8_t*, uint8_t*, uint8_t*, void*);
extern "C" void enqueue_cube(uint8_t*, uint8_t*, uint8_t*, uint8_t*, void*);

namespace {
constexpr int single = 0, pairId = 1, cube = 2;
constexpr const char* names[] = {"single", "pair", "cube"};
using Order = array<int,3>;
constexpr Order permutations[] = {
    {0,1,2}, {1,2,0}, {2,0,1}, {0,2,1}, {2,1,0}, {1,0,2}
};
static_assert(L==8 && P==16 && T==128 && H==8 && A==16 && D==128 && Q==64);
static_assert(layer==skiff::layerWords && outdim==L*validation::layerOutput);
uint8_t* scratch = nullptr;
// Only the host thread dispatches kernels. This is a per-process experiment,
// not a thread-safe inference library. All three variants share one consumer stream.
int selected = single;
}

extern "C" void dispatch_consumer(uint8_t* mem,uint8_t* q,uint8_t* y,void* stream) {
    if(selected==single)enqueue_attn(mem,q,y,stream);
    else if(selected==pairId)enqueue_pair(mem,q,y,stream);
    else enqueue_cube(mem,q,y,scratch,stream);
}

namespace {
Order orderFor(int sweep, int r, int campaign) {
    // Each R sees every permutation once per campaign. B reverses the position order.
    const int ri = r==1?0:r==2?1:r==4?2:r==8?3:r==12?4:5;
    Order o=permutations[(sweep+ri)%6];
    if(campaign)reverse(o.begin(),o.end());
    return o;
}

uint64_t signature(const vector<float>& x) {
    uint64_t h=14695981039346656037ULL;
    for(float a:x) {
        uint32_t b;
        memcpy(&b,&a,4);
        h=(h^b)*1099511628211ULL;
    }
    return h;
}

class Study {
    Engine e;
    array<vector<float>,3> reference;
    array<uint64_t,3> hash{};
    ofstream raw,checks,compute,accuracy;
    int timed=0, verified=0, solos=0;

    void poisonOutput() {
        OKAY(aclrtMemset(e.out.p,outdim*4,255,outdim*4));
        OKAY(aclrtMemset(scratch,skiff::scratchBytes,255,skiff::scratchBytes));
    }

    void select(int id) {
        selected=id;
        e.baseline=reference[id];
        e.ref_hash=hash[id];
    }

    void fullReference() {
        // All 1,048,576 outputs from unpaged projection inputs. Outside all timers.
        need(fnv(e.data.gold.data(),n)==216883482842259863ULL &&
             fnv(e.data.query.data(),e.data.query.size())==14456844803813706350ULL,"inputs");
        vector<double> oracle(outdim);
        for(int l=0;l<L;l++)
            validation::dense(&e.data.source[l*layer], &e.data.query[l*MQ*row],
                              &oracle[l*validation::layerOutput]);
        for(int id=0;id<3;id++) {
            selected=id;
            OKAY(aclrtMemcpy(e.dev.p,bytes,e.data.gold.data(),bytes,ACL_MEMCPY_HOST_TO_DEVICE));
            poisonOutput();
            for(auto& op:e.op)op.compute(e.sm);
            OKAY(aclrtSynchronizeStream(e.sm));
            auto& ref=reference[id];
            ref.resize(outdim);
            OKAY(aclrtMemcpy(ref.data(),outdim*4,e.out.p,outdim*4,ACL_MEMCPY_DEVICE_TO_HOST));
            validation::Error err;
            err.add(ref.data(),oracle.data(),outdim);
            need(err.ok(),"full FP64 mismatch: "+string(names[id]));
            hash[id]=signature(ref);
            if(id==single)need(hash[id]==e.ref_hash,"initial baseline not deterministic");
            if(id==pairId)need(!memcmp(ref.data(),reference[single].data(),outdim*4),"head reuse changed bits");
            // Every variant must actually read the selected layer of restored KV.
            OKAY(aclrtMemset(e.dev.at(3*layer),layer*2,0,layer*2));
            poisonOutput();
            e.op[3].compute(e.sm);
            OKAY(aclrtSynchronizeStream(e.sm));
            constexpr int length=validation::layerOutput;
            vector<float> missing(length);
            OKAY(aclrtMemcpy(missing.data(),length*4,e.out.at(2*3*length),length*4,ACL_MEMCPY_DEVICE_TO_HOST));
            need(all_of(missing.begin(),missing.end(),[](float v){return v==0;}) &&
                 !equal(missing.begin(),missing.end(),ref.begin()+3*length),"absent KV undetected");
            accuracy<<names[id]<<','<<err.count<<','<<err.maximum<<','<<err.relative()
                    <<','<<hash[id]<<",1"<<endl;
            cout<<"validated "<<names[id]<<" max_abs="<<err.maximum<<" rel_l2="<<err.relative()<<endl;
        }
        OKAY(aclrtMemcpy(e.dev.p,bytes,e.data.gold.data(),bytes,ACL_MEMCPY_HOST_TO_DEVICE));
        select(single);
    }

    void direct(int sweep,int campaign,int trials) {
        // No host transfers or writer on this clock. Same output, scratch, kernels, and stream.
        OKAY(aclrtMemcpy(e.dev.p,bytes,e.data.gold.data(),bytes,ACL_MEMCPY_HOST_TO_DEVICE));
        int pos=0;
        for(int id:orderFor(sweep,1,campaign)){
            select(id);
            for(int rep=-2;rep<trials;rep++){
                auto begin=Clock::now();
                for(auto& op:e.op)op.compute(e.sm);
                OKAY(aclrtSynchronizeStream(e.sm));
                double t=chrono::duration<double,micro>(Clock::now()-begin).count();
                if(rep>=0){compute<<sweep<<','<<pos<<','<<names[id]<<','<<rep<<','<<t<<'\n';++solos;}
            }
            OKAY(aclrtMemcpy(e.captured.data(),outdim*4,e.out.p,outdim*4,ACL_MEMCPY_DEVICE_TO_HOST));
            need(!memcmp(e.captured.data(),e.baseline.data(),outdim*4),"compute-only output");
            ++pos;
        }
        compute.flush();
    }

    void measure(const Plan& p,int slot,int arm,int pos) {
        auto t=e.run(p,arm);
        if(p.j<0)return;
        raw<<p.s<<','<<p.r<<','<<p.j<<','<<pos<<','<<slot<<','<<names[selected]<<','<<arm
           <<','<<t.save<<','<<t.reload<<','<<t.wall<<','<<t.post_save<<','<<t.post_reload<<'\n';
        ++timed;
    }

    void verifyOne(const Plan& p,int arm) {
        // Poison scratch as well as the original driver’s buffers outside the timed run.
        OKAY(aclrtMemset(scratch,skiff::scratchBytes,255,skiff::scratchBytes));
        e.verify(p,arm);
        checks<<p.s<<','<<p.r<<','<<p.j<<','<<names[selected]<<','<<arm<<','<<bytes
              <<','<<bytes<<','<<outdim<<','<<e.ref_hash<<'\n';
        ++verified;
    }
public:
    explicit Study(const string& tag):e(tag) {  // Engine appends ".ref" to the prefix.
        for(auto* f:{&raw,&compute,&checks,&accuracy}) {
            f->exceptions(ios::badbit|ios::failbit);
            *f<<fixed<<setprecision(3);
        }
        raw.open(tag+".csv");checks.open(tag+".check");
        accuracy.open(tag+".accuracy");compute.open(tag+".direct");
        accuracy<<scientific<<setprecision(12);
        raw<<"sweep,r,trial,consumer_slot,slot,consumer,arm,save_us,reload_us,wall_us,save_submit_us,reload_submit_us\n";
        checks<<"sweep,r,trial,consumer,arm,host_bytes,device_bytes,attention_elements,expected_output_fnv\n";
        accuracy<<"consumer,elements,max_abs,relative_l2,output_fnv,zero_control\n";
        compute<<"sweep,consumer_slot,consumer,trial,wall_us\n";
        fullReference();
    }

    void run(const vector<Plan>& v,int campaign,const string& mode) {
        bool full=mode=="full",trace=mode=="trace";
        int trials=full?7:1;
        // v0.1 warmup sequence per variant. Blocks do not share measured output.
        for(int id:orderFor(0,8,campaign)){
            select(id);
            for(int w=0;w<(full?16:4);w++)e.run(v[w],w%4);
        }
        int previous=-1;
        for(size_t start=16;start<v.size();start+=9) {
            const auto& cell=v[start];
            if(!full && (cell.s!=0 || (cell.r!=1&&cell.r!=16))) continue;
            if(cell.s!=previous){
                if(!trace)direct(cell.s,campaign,trials);
                previous=cell.s;
            }
            int pos=0;
            auto order=orderFor(cell.s,cell.r,campaign);
            for(int id:order){
                select(id);
                if(trace) {
                    const auto& p=v[start+2];
                    for(int arm:{0,3})verifyOne(p,arm);
                    for(int arm:{0,3})measure(p,arm/3,arm,pos);
                } else {
                    for(int j=-2;j<trials;j++){
                        const auto& p=v[start+2+j];
                        need(p.r==cell.r && p.s==cell.s && p.j==j,"plan order");
                        int slot=0;
                        for(int arm:p.arms)measure(p,slot++,arm,pos);
                    }
                    for(int j=0;j<trials;j++)for(int arm=0;arm<4;arm++)verifyOne(v[start+2+j],arm);
                }
                raw.flush();checks.flush();++pos;
                cout<<"done "<<names[id]<<" s="<<cell.s<<" r="<<cell.r<<" checked="<<verified<<endl;
            }
            need(!ifstream("STOP"),"stop requested");
        }
        raw.close();checks.close();accuracy.close();compute.close();
        need(verified==timed && timed==(full?3024:trace?12:24) &&
             solos==(full?126:trace?0:3),"coverage");
        cout<<"PASS "<<mode<<" timed="<<timed<<" checks="<<verified<<" direct="<<solos<<endl;
    }
};
}  // namespace

int main(int argc,char** argv)try {
    need(argc==4,"expected plan, prefix and smoke|full|trace");
    string tag=argv[2],mode=argv[3];
    need(mode=="full"||mode=="smoke"||mode=="trace","bad mode");
    need(tag=="a"||tag=="b"||tag=="smoke"||tag=="diagnostic","bad prefix");
    for(auto suffix:{".ref",".check",".accuracy",".direct",".csv"})need(!ifstream(tag+suffix),"output exists");
    auto v=plans(argv[1]);
    OKAY(aclInit(nullptr));OKAY(aclrtSetDevice(0));
    const char* soc=aclrtGetSocName();
    cout<<"soc="<<(soc?soc:"unknown")<<endl;
    need(soc && string(soc).find("910B2")!=string::npos,"wrong SoC");
    {
        Buffer shared(skiff::scratchBytes);
        scratch=(uint8_t*)shared.p;
        cout<<"v0.1 reference setup follows. v0.2 consumers: single, pair, cube."<<endl;
        Study job(tag);
        job.run(v,tag=="b",mode);
    }
    OKAY(aclrtResetDevice(0));OKAY(aclFinalize());
    return 0;
}catch(const exception& err){cerr<<"FAILED "<<err.what()<<endl;return 1;}

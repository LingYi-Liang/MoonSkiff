// Follow-up to the original interleaved CPU submission schedule.
#include "../round2/shared.cuh"

namespace {
constexpr int r = 8, q = 64;
constexpr size_t mib = 1u << 20;

// Same equal-halves control as src/ablation.cu, specialized to R=8.
Plan split_pair(Engine& e) {
    Plan p = e.make(2, 2);
    for (auto& wave : p.waves) {
        vector<Op> split;
        for (auto op : wave) {
            require(op.bytes == 2*mib, "pair must be 2 MiB");
            split.push_back({op.dst, op.src, mib});
            split.push_back({op.dst+mib/sizeof(BF), op.src+mib/sizeof(BF), mib});
        }
        wave = std::move(split);
    }
    p.nops *= 2;
    return p;
}

struct Arm {
    const char* name;
    int v;
    Plan p;
    cudaGraphExec_t graph;
    Kind kind() const { return v < 0 ? COPY : PIPE; }
};

void sweep(Engine& e, int seed, int s, std::mt19937& order) {
    e.pack_host(r, s, seed);
    vector<Arm> arms;
    vector<float> reference;
    const char* names[] = {"layer", "delay", "split", "pair"};
    vector<Plan> plans = {e.make(1,1), e.make(1,2), split_pair(e), e.make(2,2)};
    for (int v : {0,4,-1}) {
        kv::version = v;
        vector<float> exact;
        for (bool graph : {false,true}) for (int i=v<0?2:0; i<4; ++i) {
            Arm a{names[i], v, plans[i], nullptr};
            size_t bytes = 0;
            int count = 0;
            for (const auto& wave : a.p.waves) for (auto op : wave) {
                require(op.bytes == (i==3?2:1)*mib, "call size");
                bytes += op.bytes;
                ++count;
            }
            require(count==a.p.nops && bytes==payload, "plan");
            if (graph) a.graph = e.graph(a.p, q, a.kind());
            e.reset();
            e.run(a.p, q, a.kind(), a.graph);
            e.check_kv(a.p.pack);
            double err = 0;
            if (v >= 0) {
                auto y = e.fetch(q);
                if (exact.empty()) {
                    exact = y;
                    if (v==0) reference = y;
                }
                require(!std::memcmp(exact.data(),y.data(),y.size()*sizeof(float)), "arm mismatch");
                for (size_t j=0; j<y.size(); ++j)
                    err = std::max(err, std::abs(double(y[j])-reference[j]));
                require(err < 1e-5, "consumer mismatch");
            }
            valid << s << ',' << v << ',' << graph << ',' << a.name << ',' << bytes
                  << ',' << exact.size() << ',' << err << '\n';
            ++checks;
            arms.push_back(std::move(a));
        }
    }
    require(arms.size()==20, "arm count");
    vector<int> idx(arms.size());
    std::iota(idx.begin(),idx.end(),0);
    for (int trial=-2; trial<7; ++trial) {
        std::shuffle(idx.begin(),idx.end(),order);
        int slot=0;
        for (int i : idx) {
            auto& a = arms[i];
            kv::version = a.v;
            auto t = e.run(a.p, q, a.kind(), a.graph);
            if (trial<0) continue;
            raw << s << ',' << trial << ',' << slot++ << ',' << a.v << ',' << bool(a.graph)
                << ',' << a.name << ',' << a.p.pack << ',' << a.p.fence << ',' << a.p.nops
                << ',' << t.wall << ',' << t.submit << ',' << t.gpu << '\n';
            ++rows;
        }
    }
    for (auto& a : arms) if (a.graph) CU(cudaGraphExecDestroy(a.graph));
}
} // namespace

int main(int argc,char** argv) try {
    require(argc==3, "split directory seed");
    string root = string(argv[1])+"/";
    int seed = std::stoi(argv[2]);
    require(!std::ifstream(root+"timing.csv").good(), "output exists");
    CU(cudaSetDevice(0));
    opt_init();
    Engine e;
    for (auto p : {&raw,&valid,&geom}) p->exceptions(std::ios::badbit|std::ios::failbit);
    geom.open(root+"geometry.csv");
    valid.open(root+"checks.csv");
    raw.open(root+"timing.csv");
    geom << "sweep,runs,logical_start,host_start,npages\n";
    valid << "sweep,v,graph,arm,checked_bytes,checked_floats,max_error_vs_v0\n";
    raw << "sweep,trial,slot,v,graph,arm,pack,f,ops,wall_us,host_us,event_us\n"
        << std::fixed << std::setprecision(3);
    std::mt19937 order(seed+1031);
    e.pack_host(r,999,seed);
    auto start=e.make(1,1);
    for (int j=0; j<24; ++j) {
        kv::version=j%2?0:4;
        e.run(start,q,PIPE);
    }
    for (int s=0; s<6; ++s) {
        sweep(e,seed,s,order);
        if (std::ifstream(root+"STOP").good()) throw std::runtime_error("host stop");
    }
    raw.close(); valid.close(); geom.close();
    require(rows==840 && checks==120, "incomplete");
    cout << "PASS split " << seed << ' ' << rows << ' ' << checks << std::endl;
    return 0;
} catch (const std::exception& e) {
    cerr << e.what() << std::endl;
    return 1;
}

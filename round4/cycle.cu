// Synthetic scatter writer, real eviction, reload and V4 prefix attention.
#include "../round2/shared.cuh"

namespace cycle {
constexpr int n_tokens = pages * page_tokens;
constexpr int channels = kv_heads * dim;
constexpr int page_bytes = page_elems * sizeof(BF);
static_assert(page_bytes == 524288 && channels == 1024 && layers == 8);

enum Path { LAYER, CPU, PITCHED, GPU, NATIVE };
const char* labels[] = {"layer","cpu","pitched","gpu","native"};

// One CTA per incoming token. Each lane transfers aligned 16 B K and V.
// The source is two separate, compact token-major K and V arrays per layer.
template<int G>
__global__ void write_kv(const uint4* __restrict__ input, const long long* __restrict__ slots,
                         uint4* __restrict__ cache, int layer) {
    int t = blockIdx.x;
    int slot = int(slots[t]);
    constexpr int width = channels / 8;
    int src = (layer * 2 * n_tokens + t) * width + threadIdx.x;
    int page = (layer / G * pages + slot / page_tokens) * G + layer % G;
    int dst = (page * 2 * page_tokens + slot % page_tokens) * width + threadIdx.x;
    cache[dst] = input[src];
    cache[dst + plane/8] = input[src + layer_elems/16];
}

__global__ void repack(const uint4* __restrict__ input, uint4* __restrict__ output) {
    constexpr int vecs = page_elems/8;
    int l = blockIdx.z, p = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int out = ((l/2 * pages + p)*2 + l%2) * vecs + i;
    output[out] = input[(l*pages+p)*vecs+i];
}

struct Work { int r,q,hits; };
struct Arm {
    Path path;
    bool graph;
    Plan reload;
    cudaGraphExec_t save_ex = nullptr, load_ex = nullptr;
    int host_g() const { return path == LAYER ? 1 : 2; }
    int d2h() const { return path == GPU || path == NATIVE ? 2 : 1; }
};
struct Times {
    double store, pack, load, first, wall;
};

struct Context {
    Engine e;
    BF *inputs = nullptr, *written = nullptr, *transposed = nullptr;
    long long* slots = nullptr;

    Context() {
        CU(cudaMalloc(&inputs,payload));
        CU(cudaMalloc(&written,payload));
        CU(cudaMalloc(&transposed,payload));
        CU(cudaMalloc(&slots,n_tokens*sizeof(long long)));
        // Use separate producer and consumer pools, as in eviction followed
        // by a later admission. The reload has no pointer to the old cache.
        vector<BF> x(data_elems);
        for (int l=0; l<layers; ++l)
            for (int p=0; p<pages; ++p)
                for (int v=0; v<2; ++v)
                    std::memcpy(x.data()+((l*2+v)*pages+p)*plane,
                                e.canonical.data()+((l*pages+p)*2+v)*plane,
                                plane*sizeof(BF));
        vector<long long> order(n_tokens);
        std::iota(order.begin(),order.end(),0LL);
        CU(cudaMemcpy(inputs,x.data(),payload,cudaMemcpyHostToDevice));
        CU(cudaMemcpy(slots,order.data(),n_tokens*sizeof(long long),cudaMemcpyHostToDevice));
    }

    ~Context() {
        cudaDeviceSynchronize();
        cudaFree(inputs); cudaFree(written); cudaFree(transposed); cudaFree(slots);
    }

    void enqueue_save(Path route) {
        auto input = reinterpret_cast<const uint4*>(inputs);
        auto output = reinterpret_cast<uint4*>(written);
        for (int l=0; l<layers; ++l) {
            if (route==NATIVE)
                write_kv<2><<<n_tokens,channels/8,0,e.io>>>(input,slots,output,l);
            else
                write_kv<1><<<n_tokens,channels/8,0,e.io>>>(input,slots,output,l);
        }
        if (route==GPU) {
            constexpr int nt = 256;
            static_assert(page_elems % (8*nt)==0);
            repack<<<dim3(page_elems/(8*nt),pages,layers),nt,0,e.io>>>
                (output,reinterpret_cast<uint4*>(transposed));
        }
        CU(cudaPeekAtLastError());
        if (route==PITCHED) {
            for (int l=0; l<layers; ++l) for (auto b : e.spans) {
                auto* src = written + (l*pages+b.logical)*page_elems;
                auto* dst = e.host[2] + ((l/2*host_pages+b.physical)*2+l%2)*page_elems;
                CU(cudaMemcpy2DAsync(dst,2*page_bytes,src,page_bytes,page_bytes,b.len,
                                     cudaMemcpyDeviceToHost,e.io));
            }
            return;
        }
        int g = (route==GPU || route==NATIVE) ? 2 : 1;
        auto* data = route==GPU ? transposed : written;
        for (int group=0; group<layers/g; ++group) for (auto b : e.spans) {
            auto* src = data + (group*pages+b.logical)*g*page_elems;
            auto* dst = e.host[g] + (group*host_pages+b.physical)*g*page_elems;
            CU(cudaMemcpyAsync(dst,src,b.len*g*page_bytes,cudaMemcpyDeviceToHost,e.io));
        }
    }

    void cpu_pack() {
        for (int group=0; group<layers/2; ++group)
            for (auto b : e.spans)
                for (int j=b.physical; j<b.physical+b.len; ++j)
                    for (int lane=0; lane<2; ++lane) {
                        auto* src = e.host[1]+((2*group+lane)*host_pages+j)*page_elems;
                        auto* dst = e.host[2]+((group*host_pages+j)*2+lane)*page_elems;
                        std::memcpy(dst,src,page_bytes);
                    }
    }

    void capture(Arm& arm,int q) {
        cudaGraph_t cap;
        CU(cudaStreamBeginCapture(e.io,cudaStreamCaptureModeThreadLocal));
        enqueue_save(arm.path);
        CU(cudaStreamEndCapture(e.io,&cap));
        CU(cudaGraphInstantiate(&arm.save_ex,cap,0));
        CU(cudaGraphDestroy(cap));
        arm.load_ex = e.graph(arm.reload,q,PIPE);
    }

    void sync() {
        CU(cudaEventRecord(e.stop,e.io));
        CU(cudaEventSynchronize(e.stop));
    }
    void save(const Arm& a) {
        if (a.graph) { CU(cudaGraphLaunch(a.save_ex,e.io)); }
        else enqueue_save(a.path);
        sync();
    }
    void load(const Arm& a,int q) {
        if (a.graph) { CU(cudaGraphLaunch(a.load_ex,e.io)); }
        else e.enqueue(a.reload,q,PIPE);
        sync();
    }
    Times run(const Arm& a, Work x) {
        auto start = Clock::now();
        save(a);
        auto saved = Clock::now();
        auto packed = saved;
        if (a.path==CPU) { cpu_pack(); packed=Clock::now(); }
        load(a,x.q);
        auto first = Clock::now();
        for (int j=1; j<x.hits; ++j) load(a,x.q);
        auto end = x.hits==1 ? first : Clock::now();
        return {us(saved)-us(start),us(packed)-us(saved),us(end)-us(packed),
                us(first)-us(packed),us(end)-us(start)};
    }
    void check_device(const BF* buf,int g) {
        vector<BF> v(data_elems);
        CU(cudaMemcpy(v.data(),buf,payload,cudaMemcpyDeviceToHost));
        for (int l=0; l<layers; ++l) for (int p=0; p<pages; ++p) {
            size_t off = ((l/g*pages+p)*g+l%g)*page_elems;
            auto* expected = e.canonical.data()+(l*pages+p)*page_elems;
            require(std::memcmp(v.data()+off,expected,page_bytes)==0,"writer layout mismatch");
        }
    }
    void check_host(int g) {
        size_t count=0;
        for (int l=0; l<layers; ++l) for (auto b : e.spans) for (int i=0; i<b.len; ++i) {
            size_t off = ((l/g*host_pages+b.physical+i)*g+l%g)*page_elems;
            auto* expected = e.canonical.data()+(l*pages+b.logical+i)*page_elems;
            require(std::memcmp(e.host[g]+off,expected,page_bytes)==0,"host layout mismatch");
            count += page_bytes;
        }
        require(count==payload,"host coverage");
    }
    void validate(const Arm& a,Work x,const vector<float>& reference) {
        e.reset();
        CU(cudaMemsetAsync(written,0xff,payload,e.io));
        if (a.path==GPU) CU(cudaMemsetAsync(transposed,0xff,payload,e.io));
        // Only active pages are subsequently read. Clear whole arenas here
        // to catch omissions even when a previous arm used the same data.
        std::memset(e.host[a.host_g()],0xff,2*payload);
        if (a.path==CPU) std::memset(e.host[1],0xff,2*payload);
        save(a);
        check_device(written,a.path==NATIVE?2:1);
        if (a.path==GPU) check_device(transposed,2);
        if (a.path==CPU) { check_host(1); cpu_pack(); }
        check_host(a.host_g());
        for (int i=0; i<x.hits; ++i) {
            e.reset();
            load(a,x.q);
            e.check_kv(a.host_g());
            auto out = e.fetch(x.q);
            require(reference==out,"consumer output mismatch");
            require(!std::memcmp(reference.data(),out.data(),reference.size()*sizeof(float)),
                    "non-identical output");
        }
    }
};

void cell(Context& c, Work x, int sweep_id, int nt, std::mt19937& order) {
    auto& e = c.e;
    auto base_plan = e.make(1,1);
    // Rebuild the reference directly from canonical CPU input. This operation
    // is independent of producer, offload, and repacking implementations.
    for (auto b:e.spans) for (int l=0; l<layers; ++l)
        std::memcpy(e.host[1]+(l*host_pages+b.physical)*page_elems,
                    e.canonical.data()+(l*pages+b.logical)*page_elems,b.len*page_bytes);
    e.reset();
    e.run(base_plan,x.q,PIPE);
    e.check_kv(1);
    auto ref = e.fetch(x.q);
    int count = 0;
    double err = e.cpu_ref(ref,x.q,count);
    vector<Arm> arms;
    for (auto route : {LAYER,CPU,PITCHED,GPU,NATIVE}) for (bool graph : {false,true}) {
        int g = route==LAYER?1:2;
        Arm a{route,graph,e.make(g,g)};
        if (graph) c.capture(a,x.q);
        c.validate(a,x,ref);
        valid << sweep_id << ',' << x.r << ',' << x.q << ',' << x.hits << ',' << graph << ','
              << labels[route] << ',' << payload << ',' << payload << ',' << x.hits*payload << ','
              << x.hits*ref.size() << ',' << count << ',' << err << '\n';
        ++checks;
        arms.push_back(std::move(a));
    }
    vector<int> ix(arms.size());
    std::iota(ix.begin(),ix.end(),0);
    for (int j=-2; j<nt; ++j) {
        std::shuffle(ix.begin(),ix.end(),order);
        int slot=0;
        for (int id:ix) {
            auto& a=arms[id];
            auto t=c.run(a,x);
            if (j<0) continue;
            raw << rows++ << ',' << sweep_id << ',' << x.r << ',' << x.q << ',' << x.hits << ','
                << j << ',' << slot++ << ',' << a.graph << ',' << labels[a.path] << ','
                << layers*x.r/a.d2h() << ',' << a.reload.nops*x.hits << ','
                << t.store << ',' << t.pack << ',' << t.load << ',' << t.first << ',' << t.wall << '\n';
        }
    }
    for (auto& a:arms) if (a.graph) {
        CU(cudaGraphExecDestroy(a.load_ex));
        CU(cudaGraphExecDestroy(a.save_ex));
    }
    geom.flush(); raw.flush(); valid.flush();
}

void study(string root,int seed,bool smoke) {
    int ns = smoke ? 1 : 6, nt = smoke ? 2 : 7;
    for (auto p : {&raw,&valid,&geom}) p->exceptions(std::ios::badbit|std::ios::failbit);
    require(!std::ifstream(root+"timing.csv").good(),"output exists");
    raw.open(root+"timing.csv"); valid.open(root+"checks.csv"); geom.open(root+"geometry.csv");
    geom << "sweep,runs,logical_start,host_start,npages\n";
    valid << "sweep,r,q,hits,graph,route,device_bytes,host_bytes,reload_bytes,outputs,fp64_points,baseline_max_abs\n"
          << std::setprecision(10);
    raw << "id,sweep,r,q,hits,trial,slot,graph,route,d2h_calls,h2d_calls,save_us,cpu_us,reload_us,first_us,wall_us\n"
        << std::fixed << std::setprecision(3);
    CU(cudaSetDevice(0));
    cudaDeviceProp prop;
    CU(cudaGetDeviceProperties(&prop,0));
    cout << prop.name << " seed " << seed << std::endl;
    opt_init();
    kv::version = 4;
    Context c;
    c.e.pack_host(8,999,seed);
    for (int i=0;i<15;++i) {
        auto p=Path(i%5);
        Arm a{p,false,c.e.make(p==LAYER?1:2,p==LAYER?1:2)};
        c.run(a,{8,64,1});
    }
    std::mt19937 order(seed+997);
    vector<int> runs = smoke ? vector<int>{8,16} : vector<int>{1,4,8,16};
    for (int s=0;s<ns;++s) {
        std::shuffle(runs.begin(),runs.end(),order);
        for (int r:runs) {
            c.e.pack_host(r,s,seed);
            vector<Work> jobs{{r,64,1}};
            if (r!=4) jobs.push_back({r,64,4});
            if (r==8 && !smoke) for (int q : {1,32,96}) jobs.push_back({r,q,1});
            std::shuffle(jobs.begin(),jobs.end(),order);
            for (auto x:jobs) {
                cell(c,x,s,nt,order);
                if (std::ifstream(root+"STOP").good()) throw std::runtime_error("telemetry stop");
            }
            cout << "sweep " << s << " R " << r << " records " << rows
                 << " checks " << checks << " seconds " << us()/1e6 << std::endl;
        }
    }
    require(rows==ns*nt*10*(smoke?4:10) && checks*nt==rows,"coverage");
    geom.close(); raw.close(); valid.close();
    cout << "PASS " << rows << ' ' << checks << std::endl;
}
} // namespace cycle

int main(int argc,char** argv) try {
    require(argc==4,"cycle directory seed smoke|full");
    cycle::study(string(argv[1])+"/",std::stoi(argv[2]),string(argv[3])=="smoke");
    return 0;
} catch (const std::exception& e) {
    cerr << e.what() << std::endl;
    return 1;
}

// Same writer and buffers as the native study. Expose prepared, stream-ordered
// copies for both a compiled CUDA consumer and a directly strided FA2 consumer.
#include "../cycle.cu"
#include <memory>

namespace paired {
constexpr size_t bytes_per_page = cycle::page_bytes;
enum Route { LAYER, PAIR, HALVE_SAVE, HALVE_LOAD, BATCH_1, BATCH_2, NUM_ROUTES };
struct Copies {
    vector<void*> dst;
    vector<const void*> src;
    vector<size_t> sizes;
    cudaMemcpyAttributes attr{};
    size_t first = 0;
    void add(void* d,const void* s,size_t n,bool split) {
        int parts = split?2:1;
        require(n % parts==0,"invalid length");
        for (int i=0; i<parts; ++i) {
            dst.push_back(static_cast<unsigned char*>(d)+i*(n/parts));
            src.push_back(static_cast<const unsigned char*>(s)+i*(n/parts));
            sizes.push_back(n/parts);
        }
    }
    void send(bool batched,cudaMemcpyKind kind,cudaStream_t stream) {
        if (batched) {
            attr.srcAccessOrder=cudaMemcpySrcAccessOrderStream;
            CU(cudaMemcpyBatchAsync(dst.data(),src.data(),sizes.data(),dst.size(),
                                    &attr,&first,1,stream));
        } else {
            for (size_t i=0;i<dst.size();++i) {
                CU(cudaMemcpyAsync(dst[i],src[i],sizes[i],kind,stream));
            }
        }
    }
};
struct Prepared {
    Copies save;
    Copies load[layers];
    int g = 1;
    bool batch = false;
};
struct Harness {
    cycle::Context c;
    Prepared plans[NUM_ROUTES];
    BF* reload = nullptr;
    void configure(int r,int sweep_id,int seed,BF* dst) {
        auto& e=c.e;
        reload=dst;
        e.pack_host(r,sweep_id,seed);
        for (int route=0;route<NUM_ROUTES;++route) {
            auto& p=plans[route];
            p=Prepared{};
            p.g=(route==LAYER || route==BATCH_1)?1:2;
            p.batch=(route==BATCH_1 || route==BATCH_2);
            size_t total=0;
            for (int wave=0;wave<layers/p.g;++wave) for (auto b:e.spans) {
                size_t off=(wave*pages+b.logical)*p.g*page_elems;
                // All paths reuse the very same pinned allocation.
                BF* host=e.host[1]+(wave*host_pages+b.physical)*p.g*page_elems;
                size_t bytes=b.len*p.g*bytes_per_page;
                p.save.add(host,c.written+off,bytes,route==HALVE_SAVE);
                p.load[wave*p.g].add(reload+off,host,bytes,route==HALVE_LOAD);
                total+=bytes;
            }
            require(total==payload,"invalid transfer volume");
        }
    }
    void save(int route,cudaStream_t stream) {
        auto& p=plans[route];
        auto in=reinterpret_cast<const uint4*>(c.inputs);
        auto out=reinterpret_cast<uint4*>(c.written);
        for (int l=0;l<layers;++l) {
            if (p.g==2)
                cycle::write_kv<2><<<cycle::n_tokens,cycle::channels/8,0,stream>>>(in,c.slots,out,l);
            else
                cycle::write_kv<1><<<cycle::n_tokens,cycle::channels/8,0,stream>>>(in,c.slots,out,l);
        }
        CU(cudaPeekAtLastError());
        p.save.send(p.batch,cudaMemcpyDeviceToHost,stream);
    }
};
static std::unique_ptr<Harness> handle;
static string why;
template<class Method>
int guard(Method op) {
    try { op(); return 0; }
    catch (const std::exception& e) { why=e.what(); return 1; }
}
extern "C" const char* last_error() { return why.c_str(); }

extern "C" int init(BF* cpu_kv,BF* cpu_q) {
    return guard([&]{
        CU(cudaSetDevice(0)); opt_init(); kv::version=4;
        handle.reset(new Harness());
        auto& e=handle->c.e;
        std::memcpy(cpu_kv,e.canonical.data(),payload);
        std::memcpy(cpu_q,e.query.data(),e.query.size()*sizeof(BF));
    });
}
extern "C" int prepare(int r,int s,int seed,BF* dst,int* table) {
    return guard([&]{
        handle->configure(r,s,seed,dst);
        for (auto b:handle->c.e.spans) {
            *table++=b.logical; *table++=b.physical; *table++=b.len;
        }
    });
}
extern "C" int poison(cudaStream_t stream) {
    return guard([&]{
        std::memset(handle->c.e.host[1],0xff,2*payload);
        CU(cudaMemsetAsync(handle->c.written,0xff,payload,stream));
    });
}
extern "C" int store_kv(int route,cudaStream_t stream) {
    return guard([&]{handle->save(route,stream);});
}
extern "C" int get_kv(int route,int l,cudaStream_t stream) {
    return guard([&]{
        auto& p=handle->plans[route];
        if (l%p.g==0) p.load[l].send(p.batch,cudaMemcpyHostToDevice,stream);
    });
}
extern "C" int v4(int route,int l,cudaStream_t stream,float* out) {
    return guard([&]{
        auto& e=handle->c.e;
        consume_opt(stream,handle->reload,e.qdev,e.tmp,out,l,handle->plans[route].g,64);
        CU(cudaPeekAtLastError());
    });
}
extern "C" int verify_store(int route) {
    return guard([&]{
        auto& p=handle->plans[route];
        auto& e=handle->c.e;
        handle->c.check_device(handle->c.written,p.g);
        for (int l=0;l<layers;++l) for (auto b:e.spans) for (int j=0;j<b.len;++j) {
            int off=((l/p.g*host_pages+b.physical+j)*p.g+l%p.g)*page_elems;
            auto expected=e.canonical.data()+(l*pages+b.logical+j)*page_elems;
            require(!std::memcmp(e.host[1]+off,expected,bytes_per_page),"host byte mismatch");
        }
    });
}
extern "C" int release_ctx() {
    return guard([&]{handle.reset();});
}
} // namespace paired

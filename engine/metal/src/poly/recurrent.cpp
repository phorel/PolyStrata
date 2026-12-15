#include "strata/poly/kernels.hpp"
#include "launch.hpp"
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>
namespace strata::poly {
namespace {
bool gdn_is_apple10() {
    static const bool a10 = [] {
        gpu::DeviceProp p{};
        return gpu::get_device_properties(&p, 0) == gpu::kSuccess && std::string_view(p.gcnArchName) == "apple10";
    }();
    return a10;
}
const std::string& gdn_mpp_source() {
    static const std::string src = []() -> std::string {
        try {
            std::filesystem::path p(STRATA_POLY_RECURRENT_SOURCE);
            p.replace_filename("gdn_mpp.metal");
            return metal_detail::read_source(p.string().c_str());
        } catch (...) {
            return {};
        }
    }();
    return src;
}
bool gdn_mpp_ready() {
    static const bool ok = [] {
        const std::string& src = gdn_mpp_source();
        if (src.empty()) return false;
        std::string err;
        return gpu::metal::pipeline("poly_gdn_mpp", src.c_str(), "poly_gdn_wy_norm_pack", err) != nullptr &&
               gpu::metal::pipeline("poly_gdn_mpp", src.c_str(), "poly_gdn_wy_prepare", err) != nullptr &&
               gpu::metal::pipeline("poly_gdn_mpp", src.c_str(), "poly_gdn_wy_state_scan", err) != nullptr &&
               gpu::metal::pipeline("poly_gdn_mpp", src.c_str(), "poly_gdn_wy_out_fused", err) != nullptr;
    }();
    return ok;
}
bool gdn_mpp_enabled() {
    const char* v = std::getenv("STRATA_METAL_GDN_MPP");
    if (v && *v) return std::string_view(v) != "0";
    return gdn_is_apple10();
}
struct GdnMppStore {
    std::mutex mu;
    void* buf = nullptr;
    size_t bytes = 0;
    std::vector<void*> retired;
    ~GdnMppStore() {
        if (buf || !retired.empty()) {
            gpu::device_synchronize();
            if (buf) gpu::free_device(buf);
            for (void* p : retired) gpu::free_device(p);
        }
    }
    void* ensure(size_t need) {
        std::lock_guard<std::mutex> lk(mu);
        if (need > bytes) {
            void* next = nullptr;
            if (gpu::malloc_device_raw(&next, need) != gpu::kSuccess) return nullptr;
            if (buf) retired.push_back(buf);
            buf = next;
            bytes = need;
        }
        return buf;
    }
};
GdnMppStore& gdn_mpp_store() {
    static GdnMppStore s;
    return s;
}
inline size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }
struct GdnMppArgs {
    const void* p[17];
    int heads, keys, rows, num_chunks;
    float eps;
    int sigmoid_gate, pad0, pad1;
};
static_assert(sizeof(GdnMppArgs) == 168);

void gdn_step_impl(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,const float* z,
                   const float* norm,float* out,int dim,int heads,int keys,int rows,float eps,void* s,
                   void* snap,size_t stride,unsigned snaps,bool sigmoid_gate,int snap_fmt,uint32_t* snap_ovf) {
    if(dim<=0 || dim>256 || dim%32 || keys<=0 || heads%keys) throw std::invalid_argument("Metal GDN shape");
    if(rows<=0) return;
    void* ovf = (snap && snaps && snap_fmt == 1) ? static_cast<void*>(snap_ovf) : nullptr;
    struct Args { const void* p[11]; uint64_t stride; int dim,heads,keys,rows; float eps; unsigned snaps; int snap_fmt, pad; }
        args{{qkv,alpha,beta,dt,a,state,z,norm,out,snap,ovf},stride,dim,heads,keys,rows,eps,snaps,snap_fmt,0};
    static_assert(sizeof(Args)==128);
    static const auto source=metal_detail::read_source(STRATA_POLY_RECURRENT_SOURCE);
    static const std::string dev_name=[] {
        gpu::DeviceProp prop{};
        if(gpu::get_device_properties(&prop,0)==gpu::kSuccess) return std::string(prop.name);
        return std::string();
    }();
    static const char* scan_128=[] {
        if(const char* e=std::getenv("STRATA_METAL_POLY_GDN_TB")) {
            const int tb=std::atoi(e);
            if(tb==8) return "poly_gdn_scan_128_tb8";
            if(tb==4) return "poly_gdn_scan_128_tb4";
            if(tb==16) return "poly_gdn_scan_128";
        }
        if(dev_name=="Apple M5 Ultra") return "poly_gdn_scan_128_tb8";
        return "poly_gdn_scan_128";
    }();
    const size_t qkv_b=4ULL*size_t(rows)*size_t(2*keys+heads)*size_t(dim);
    const size_t gate_b=4ULL*size_t(rows)*size_t(heads);
    const size_t head_b=4ULL*size_t(heads);
    const size_t state_b=4ULL*size_t(heads)*size_t(dim)*size_t(dim);
    const size_t out_b=4ULL*size_t(rows)*size_t(heads)*size_t(dim);
    const size_t norm_b=4ULL*size_t(dim);
    auto run=[&](const char* kernel,uint32_t groups,uint32_t threads,const gpu::metal::Resources& res) {
        metal_detail::dispatch("poly_recurrent",source,kernel,args,s,{groups,1,1},threads,res);
    };
    const bool prof=__builtin_expect(gpu::metal::prof_level()>0,0);
    // Chunked WY-representation Metal 4 matmul2d GDN prefill scan (dim==128, chunk=64, no snapshots).
    // Fuses Q/K L2-norm + FP16 pack, direct log-decay/beta gates, 2-matmul sequential state scan,
    // and parallel output + RMSNorm + sigmoid/silu gate (replaces all 4 legacy GDN kernels).
    bool did_mpp = false;
    if (rows >= 64 && dim == 128 && snaps == 0 && !snap && gpu::metal::optimize() &&
        gdn_mpp_enabled() && gdn_mpp_ready()) {
        const int num_chunks = (rows + 63) / 64;
        const size_t qk_b = align256(size_t(num_chunks) * size_t(keys) * 8192ULL * 2ULL);
        const size_t vuw_b = align256(size_t(num_chunks) * size_t(heads) * 8192ULL * 2ULL);
        const size_t mqk_b = align256(size_t(num_chunks) * size_t(heads) * 4096ULL * 2ULL);
        const size_t meta_b = align256(size_t(num_chunks) * size_t(heads) * 132ULL * 4ULL);
        const size_t schunk_b = align256(size_t(num_chunks) * size_t(heads) * 16384ULL * 2ULL);
        const size_t total_ws = 2ULL * qk_b + 3ULL * vuw_b + mqk_b + meta_b + schunk_b;
        if (auto* base = static_cast<uint8_t*>(gdn_mpp_store().ensure(total_ws))) {
            void* qh = base;
            void* kh = base + qk_b;
            void* vh = base + 2ULL * qk_b;
            void* wh = base + 2ULL * qk_b + vuw_b;
            void* uh = base + 2ULL * qk_b + 2ULL * vuw_b;
            void* m_qk = base + 2ULL * qk_b + 3ULL * vuw_b;
            void* meta = base + 2ULL * qk_b + 3ULL * vuw_b + mqk_b;
            void* s_chunks = base + 2ULL * qk_b + 3ULL * vuw_b + mqk_b + meta_b;
            GdnMppArgs ma{{qkv, alpha, beta, dt, a, state, out, z, norm, qh, kh, vh, wh, uh, m_qk, meta, s_chunks},
                          heads, keys, rows, num_chunks, eps, sigmoid_gate ? 1 : 0, 0, 0};
            if (prof) {
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther, qkv_b + 2ULL * qk_b + vuw_b,
                                            4ULL * uint64_t(rows) * keys * dim});
            }
            {
                const void* r0[2] = {qkv, base};
                const gpu::metal::Access m0[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t s0[2] = {qkv_b, total_ws};
                metal_detail::dispatch("poly_gdn_mpp", gdn_mpp_source(), "poly_gdn_wy_norm_pack", ma, s,
                                       {uint32_t(num_chunks), uint32_t(heads), 1u}, 256u,
                                       {r0, 2, true, nullptr, m0, s0});
            }
            if (prof) {
                const uint64_t prep_fl = 8ULL * uint64_t(num_chunks) * uint64_t(heads) * 64ULL * 64ULL * 128ULL;
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, total_ws - schunk_b, prep_fl});
            }
            {
                const void* rp[5] = {alpha, beta, dt, a, base};
                const gpu::metal::Access mp[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                  gpu::metal::Access::R, gpu::metal::Access::R,
                                                  gpu::metal::Access::RW};
                const size_t sp[5] = {gate_b, gate_b, head_b, head_b, total_ws};
                metal_detail::dispatch("poly_gdn_mpp", gdn_mpp_source(), "poly_gdn_wy_prepare", ma, s,
                                       {uint32_t(num_chunks), uint32_t(heads), 1u}, 256u,
                                       {rp, 5, true, nullptr, mp, sp});
            }
            if (prof) {
                const uint64_t fl = 4ULL * uint64_t(rows) * heads * dim * dim;
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, total_ws + state_b, fl});
            }
            {
                const void* rs[2] = {base, state};
                const gpu::metal::Access ms[2] = {gpu::metal::Access::RW, gpu::metal::Access::RW};
                const size_t ss[2] = {total_ws, state_b};
                metal_detail::dispatch("poly_gdn_mpp", gdn_mpp_source(), "poly_gdn_wy_state_scan", ma, s,
                                       {uint32_t(heads * 2), 1u, 1u}, 256u,
                                       {rs, 2, true, nullptr, ms, ss});
            }
            if (prof) {
                const uint64_t fl = 3ULL * uint64_t(rows) * heads * dim * dim;
                gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan, qk_b + schunk_b + mqk_b + vuw_b + 2ULL * out_b, fl});
            }
            {
                const void* ro[4] = {base, z, norm, out};
                const gpu::metal::Access mo[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                                  gpu::metal::Access::R, gpu::metal::Access::W};
                const size_t so[4] = {total_ws, out_b, norm_b, out_b};
                metal_detail::dispatch("poly_gdn_mpp", gdn_mpp_source(), "poly_gdn_wy_out_fused", ma, s,
                                       {uint32_t(num_chunks * 2), uint32_t(heads), 1u}, 128u,
                                       {ro, 4, true, nullptr, mo, so});
            }
            did_mpp = true;
        }
    }
    if (!did_mpp) {
        if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,4ULL*uint64_t(rows)*keys*dim*3ULL,4ULL*uint64_t(rows)*keys*dim});
        {
            const void* r[1]={qkv};
            const gpu::metal::Access m[1]={gpu::metal::Access::RW};
            const size_t sz[1]={qkv_b};
            run("poly_gdn_norm",rows*keys,32,{r,1,true,nullptr,m,sz});
        }
        if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,16ULL*uint64_t(rows)*heads,8ULL*uint64_t(rows)*heads});
        {
            const void* r[4]={alpha,beta,dt,a};
            const gpu::metal::Access m[4]={gpu::metal::Access::RW,gpu::metal::Access::RW,gpu::metal::Access::R,gpu::metal::Access::R};
            const size_t sz[4]={gate_b,gate_b,head_b,head_b};
            run("poly_gdn_gates",(rows*heads+31)/32,32,{r,4,true,nullptr,m,sz});
        }
        // a prompt batch: a lane to each state column and SIMD groups to its rows (poly_gdn_scan); a few rows: a SIMD
        // group to each column
        if(prof) {
            const uint64_t b=4ULL*(uint64_t(heads)*dim*dim*2ULL+uint64_t(rows)*(2ULL*keys*dim+2ULL*heads*dim));
            const uint64_t fl=6ULL*uint64_t(rows)*heads*dim*dim;
            gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnScan,b,fl});
        }
        {
            const void* r[7]={qkv,alpha,beta,state,out,snap,ovf};
            const gpu::metal::Access m[7]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::R,
                                           gpu::metal::Access::RW,gpu::metal::Access::W,gpu::metal::Access::W,
                                           gpu::metal::Access::RW};
            const size_t sz[7]={qkv_b,gate_b,gate_b,state_b,out_b,0,ovf?4ULL:0ULL};
            const gpu::metal::Resources scan_res{r,ovf?7u:(snap?6u:5u),true,nullptr,m,sz};
            if(rows>=8 && dim==128) run(scan_128,heads*dim/32,128,scan_res);
            else if(rows>=8 && dim==64) run("poly_gdn_scan_64",heads*dim/32,64,scan_res);
            else run("poly_gdn_state",heads*dim,32,scan_res);
        }
        if(prof) gpu::metal::prof_push_hint({gpu::metal::ProfCat::GdnOther,12ULL*uint64_t(rows)*heads*dim,4ULL*uint64_t(rows)*heads*dim});
        {
            const void* r[3]={z,norm,out};
            const gpu::metal::Access m[3]={gpu::metal::Access::R,gpu::metal::Access::R,gpu::metal::Access::RW};
            const size_t sz[3]={out_b,norm_b,out_b};
            run(sigmoid_gate?"poly_gdn_out_sigmoid":"poly_gdn_out",rows*heads,32,{r,3,true,nullptr,m,sz});
        }
    }
}
}
namespace metal_detail {
void prewarm_gdn_mpp() {
    if (gpu::metal::optimize() && gdn_mpp_enabled()) (void) gdn_mpp_ready();
}
}
void gdn_step(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,const float* z,
              const float* norm,float* out,int dim,int heads,int keys,int rows,float eps,void* s,
              void* snap,size_t stride,unsigned snaps,int snap_fmt,uint32_t* snap_ovf) {
    gdn_step_impl(qkv,alpha,beta,dt,a,state,z,norm,out,dim,heads,keys,rows,eps,s,snap,stride,snaps,false,snap_fmt,snap_ovf);
}
void gdn_step_sigmoid(float* qkv,float* alpha,float* beta,const float* dt,const float* a,float* state,const float* z,
                      const float* norm,float* out,int dim,int heads,int keys,int rows,float eps,void* s,
                      void* snap,size_t stride,unsigned snaps,int snap_fmt,uint32_t* snap_ovf) {
    gdn_step_impl(qkv,alpha,beta,dt,a,state,z,norm,out,dim,heads,keys,rows,eps,s,snap,stride,snaps,true,snap_fmt,snap_ovf);
}
void gdn_step_seqs_sigmoid(float* qkv,float* alpha,float* beta,const float* dt,const float* a,const SeqStates& seqs,
                           const float* z,const float* norm,float* out,int dim,int heads,int keys,int rows,
                           float eps,void* s) {
    if(seqs.n<1 || seqs.n>SeqStates::kMax) throw std::invalid_argument("gdn_step_seqs_sigmoid: 1 to 32 sequences");
    if(rows<=0) return;
    const size_t row_n=size_t(2*keys+heads)*size_t(dim),inner=size_t(heads)*size_t(dim);
    for(int k=0;k<seqs.n;++k) {
        const size_t f=size_t(seqs.first[k]);
        gdn_step_impl(qkv+f*row_n,alpha+f*size_t(heads),beta+f*size_t(heads),dt,a,seqs.state[k],z+f*inner,norm,
                      out+f*inner,dim,heads,keys,seqs.rows[k],eps,s,seqs.snap[k],0,seqs.snap[k]?1u:0u,true,
                      seqs.snap_fmt,seqs.snap_ovf);
    }
}
}

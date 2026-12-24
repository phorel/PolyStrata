// Load-first GEMVs for the RTX 20 cards (sm_75).  A thread of the kernels in native_mmvq.cu has one block of weights on its
// way at a time; on a TU106 (14.2 Gbps, 454 GB/s) they read a dense matrix at 200-300 GB/s for 2-4 columns.  Here a block
// takes 8 rows (4 above 4 columns), a thread asks for its weights of all of them before the first product, a row's codes
// are decoded once for all columns, and every warp sums rows of its own (s26_tsum.cuh).  The per-row order of the products,
// the warp order and the xor tree are native_mmvq_multi_kernel's EXACT layout's, so every output has the same bits.
// Included by native_mmvq.cu (its anonymous namespace: the blocks and traits are that file's).
#pragma once

__device__ __forceinline__ float la_i2f(int p) { return __int_as_float(p + 0x4B400000) - 12582912.0f; }   // exact for |p| < 2^22
template<typename F> struct La {   // a format without one of its own below: its traits as they are
    using L = typename F::W;
    using D = L;
    struct X { const Q81Block* b; int iqs; };
    __device__ __forceinline__ static D dec(const L& r) { return r; }
    __device__ __forceinline__ static X xl(const Q81Block* b, int iqs) { return {b, iqs}; }
    __device__ __forceinline__ static float dot(const D& w, const X& x) { return F::apply(w, x.b, x.iqs); }
};
template<> struct La<Q5KTraits> {
    using L = Q5KTraits::W;
    struct D { int v[4]; int sc[2], m[2]; float dx, dy; };
    struct X { int u[4], s[2]; float d[2]; };
    __device__ __forceinline__ static D dec(const L& r) {
        D o; const uint8_t* a = reinterpret_cast<const uint8_t*>(r.aux);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            o.v[2 * i] = ((r.vl[0] >> (4 * i)) & 0x0f0f0f0f) | (((r.vh[0] >> i) << 4) & 0x10101010);
            o.v[2 * i + 1] = ((r.vl[1] >> (4 * i)) & 0x0f0f0f0f) | (((r.vh[1] >> i) << 4) & 0x10101010);
            o.sc[i] = a[i]; o.m[i] = a[2 + i];
        }
        const float2 dm = __half22float2(r.dm); o.dx = dm.x; o.dy = dm.y;
        return o;
    }
    __device__ __forceinline__ static X xl(const Q81Block* b, int iqs) {
        X r; const int off = 2 * ((iqs / 2) / 4), q = (iqs / 2) % 4;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int* p = reinterpret_cast<const int*>(b[off + i].qs) + q;
            r.u[2 * i] = p[0]; r.u[2 * i + 1] = p[4]; r.d[i] = __low2float(b[off + i].ds);
            r.s[i] = STRATA_DP4A(0x01010101, r.u[2 * i], STRATA_DP4A(0x01010101, r.u[2 * i + 1], 0));
        }
        return r;
    }
    __device__ __forceinline__ static float dot(const D& w, const X& x) {
        float a = 0.0f, b = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            a += x.d[i] * la_i2f(STRATA_DP4A(w.v[2 * i], x.u[2 * i], STRATA_DP4A(w.v[2 * i + 1], x.u[2 * i + 1], 0)) * w.sc[i]);
            b += x.d[i] * la_i2f(x.s[i] * w.m[i]);
        }
        return w.dx * a - w.dy * b;
    }
};
template<> struct La<Q4KTraits> {
    using L = Q4KTraits::W;
    struct D { int v[4]; int sc[2], m[2]; float dx, dy; };
    struct X { int u[4], s[2]; float d[2]; };
    __device__ __forceinline__ static D dec(const L& r) {
        D o; const uint8_t* a = reinterpret_cast<const uint8_t*>(r.aux);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            o.v[2 * i] = (r.v[0] >> (4 * i)) & 0x0f0f0f0f;
            o.v[2 * i + 1] = (r.v[1] >> (4 * i)) & 0x0f0f0f0f;
            o.sc[i] = a[i]; o.m[i] = a[2 + i];
        }
        const float2 dm = __half22float2(r.dm); o.dx = dm.x; o.dy = dm.y;
        return o;
    }
    __device__ __forceinline__ static X xl(const Q81Block* b, int iqs) {
        X r; const int off = 2 * ((iqs / 2) / 4), q = (iqs / 2) % 4;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int* p = reinterpret_cast<const int*>(b[off + i].qs) + q;
            r.u[2 * i] = p[0]; r.u[2 * i + 1] = p[4]; r.d[i] = __low2float(b[off + i].ds);
            r.s[i] = STRATA_DP4A(0x01010101, r.u[2 * i], STRATA_DP4A(0x01010101, r.u[2 * i + 1], 0));
        }
        return r;
    }
    __device__ __forceinline__ static float dot(const D& w, const X& x) {
        float a = 0.0f, b = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            a += x.d[i] * la_i2f(STRATA_DP4A(w.v[2 * i], x.u[2 * i], STRATA_DP4A(w.v[2 * i + 1], x.u[2 * i + 1], 0)) * w.sc[i]);
            b += x.d[i] * la_i2f(x.s[i] * w.m[i]);
        }
        return w.dx * a - w.dy * b;
    }
};
template<> struct La<Q6KTraits> {
    using L = Q6KTraits::W;
    struct D { int v[2], sc[2]; float d; };
    struct X { int u[2]; float d[2]; };
    __device__ __forceinline__ static D dec(const L& r) {
        D o;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v = ((r.vl >> (4 * i)) & 0x0f0f0f0f) | (((r.vh >> (4 * i)) << 4) & 0x30303030);
            o.v[i] = (v + 0x60606060) ^ 0x80808080;
        }
        o.sc[0] = r.sc0; o.sc[1] = r.sc1; o.d = r.d;
        return o;
    }
    __device__ __forceinline__ static X xl(const Q81Block* b, int iqs) {
        X r; const int off = 4 * (iqs / 16) + (iqs % 16) / 8;
#pragma unroll
        for (int i = 0; i < 2; ++i) { r.u[i] = reinterpret_cast<const int*>(b[off + 2 * i].qs)[iqs % 8]; r.d[i] = __low2float(b[off + 2 * i].ds); }
        return r;
    }
    __device__ __forceinline__ static float dot(const D& w, const X& x) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) s += x.d[i] * la_i2f(STRATA_DP4A(w.v[i], x.u[i], 0) * w.sc[i]);
        return w.d * s;
    }
};
template<> struct La<SmallTraits<Q80Block, 8>> {
    using L = SmallTraits<Q80Block, 8>::W;
    using D = L;
    struct X { int u[2]; float d; };
    __device__ __forceinline__ static D dec(const L& r) { return r; }
    __device__ __forceinline__ static X xl(const Q81Block* b, int iqs) {
        X r; r.u[0] = reinterpret_cast<const int*>(b->qs)[iqs]; r.u[1] = reinterpret_cast<const int*>(b->qs)[iqs + 1]; r.d = __low2float(b->ds); return r;
    }
    __device__ __forceinline__ static float dot(const D& w, const X& x) {
        return w.d0 * x.d * la_i2f(STRATA_DP4A(w.v[1], x.u[1], STRATA_DP4A(w.v[0], x.u[0], 0)));
    }
};
// `rows` rows of one matrix from row0 on, for a block of 4 warps
template<typename F, int NCOLS, int ROWS>
__device__ __forceinline__ void la_rows(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y,
                                        int row0, int n_in, int n_out, float (&part)[WARPS][NCOLS][ROWS][WARP]) {
    using A = La<F>;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int bpr = n_in / F::DIV, xs = n_in / Q8K, kqs = F::kqs(tid);
    float tmp[NCOLS][ROWS] = {};
    for (int kbx = tid / F::T; kbx < bpr; kbx += F::BPI) {
        typename A::L wv[ROWS];
#pragma unroll
        for (int i = 0; i < ROWS; ++i) wv[i] = F::load(w + std::size_t(row0 + i) * bpr + kbx, kqs);
        const Q81Block* xk = x + kbx * F::KBY;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            const typename A::D d = A::dec(wv[i]);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) tmp[j][i] += A::dot(d, A::xl(xk + std::size_t(j) * xs, kqs));
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < ROWS; ++i) part[threadIdx.y][j][i][threadIdx.x] = tmp[j][i];
    __syncthreads();
    {   // warp k: rows k and, of eight, k + 4
        constexpr int RW = ROWS / WARPS, V = NCOLS * RW, P = s26ts::pow2_ceil(V);
        const int lane = threadIdx.x, warp = threadIdx.y;
        float v[P];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int i = warp + WARPS * r;
                float s = part[0][j][i][lane];
#pragma unroll
                for (int l = 1; l < WARPS; ++l) s += part[l][j][i][lane];
                v[j * RW + r] = s;
            }
#pragma unroll
        for (int j = V; j < P; ++j) v[j] = 0.0f;
        const float s = s26ts::tsum<P>(v, lane);
        const int k = s26ts::tsum_token<P>(lane);
        if (lane == s26ts::tsum_lane<P>(k) && k < V) y[std::size_t(k / RW) * n_out + row0 + warp + WARPS * (k % RW)] = s;
    }
}

template<typename F, int NCOLS, int ROWS>
__launch_bounds__(WARPS * WARP, 1)
__global__ void la_mmvq_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y,
                               int n_in, int n_out) {
    __shared__ float part[WARPS][NCOLS][ROWS][WARP];
    la_rows<F, NCOLS, ROWS>(w, x, y, ROWS * int(blockIdx.x), n_in, n_out, part);
}
// STRATA_LOAD_AHEAD: unset or 1 = on sm_75, 0 = off
bool la_on() {
    static const bool env = [] { const char* v = std::getenv("STRATA_LOAD_AHEAD"); return v == nullptr || v[0] != '0'; }();
    if (!env) return false;
    static int per_dev[16];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && maj == 7 && mnr == 5 ? 2 : 1;
    }
    return per_dev[dev] == 2;
}
template<typename F, int NCOLS>
bool la_launch(const typename F::Block* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    constexpr int ROWS = NCOLS <= 4 ? 8 : 4;
    if (!g_multi_exact || n_out % ROWS != 0 || n_in / F::DIV < F::BPI || !la_on()) return false;
    la_mmvq_kernel<F, NCOLS, ROWS><<<unsigned(n_out / ROWS), dim3(WARP, WARPS), 0, s>>>(w, x, y, n_in, n_out);
    return true;
}

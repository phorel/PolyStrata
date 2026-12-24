// The GR read's kernels for the RTX 20 cards (sm_75), at the shapes of Qwen4 35B (n_embd 2048, 4 streams, hc_lr 256): a
// thread asks for all its weights before the first product, where the kernels in qwen4.cu have one load on its way at a
// time (their launches wait on latency there: 1.7 MB took 13-20 us at 454 GB/s), and sums and maxima of several values
// share their cross-lane moves (s26_tsum.cuh).  Every output has the bits of the kernel it stands in for.
// Included by qwen4.cu (its anonymous namespace: the blocks and helpers are that file's).  STRATA_LOAD_AHEAD=0: off.
#pragma once

namespace s26ts = strata::kernels::s26ts;
__device__ __forceinline__ float gr_la_i2f(int p) { return __int_as_float(p + 0x4B400000) - 12582912.0f; }   // exact for |p| < 2^22
template <int T, int NB>
__global__ void __launch_bounds__(128)
q4_gr_down_q8_la_kernel(const Q80B* __restrict__ w, const QB* __restrict__ xn_xq, float* __restrict__ lo, float* __restrict__ inject, int hc_lr, int hc) {
    constexpr int IT = NB / 32;
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const Q80B* wrow = w + (size_t) r * NB + (tid >> 2);
    const int iqs = (tid & 3) << 1;
    int v0[IT], v1[IT]; float dw[IT];
#pragma unroll
    for (int i = 0; i < IT; ++i) {
        const Q80B* wb = wrow + 32 * i;
        v0[i] = load_int_b2(wb->qs, iqs); v1[i] = load_int_b2(wb->qs, iqs + 1); dw[i] = __half2float(wb->d);
    }
    float acc[T] = {};
#pragma unroll
    for (int i = 0; i < IT; ++i)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const QB* xb = xn_xq + (size_t) t * NB + (tid >> 2) + 32 * i;
            const int* xqs = reinterpret_cast<const int*>(xb->qs);
            const int s = STRATA_DP4A(v1[i], xqs[iqs + 1], STRATA_DP4A(v0[i], xqs[iqs], 0));
            acc[t] += dw[i] * __low2float(xb->ds) * gr_la_i2f(s);
        }
    __shared__ float part[3][T][32];
    if (warp > 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) part[warp - 1][t][lane] = acc[t];
    }
    __syncthreads();
    if (warp > 0) return;
    constexpr int P = s26ts::pow2_ceil(T);
    float v[P];
#pragma unroll
    for (int t = 0; t < P; ++t) v[t] = t < T ? ((acc[t < T ? t : 0] + part[0][t < T ? t : 0][lane]) + part[1][t < T ? t : 0][lane]) + part[2][t < T ? t : 0][lane] : 0.0f;
    const float s = s26ts::tsum<P>(v, lane);
    const int t = s26ts::tsum_token<P>(lane);
    if (t >= T || lane != s26ts::tsum_lane<P>(t)) return;
    if (r >= hc_lr) { if (inject) inject[(size_t) t * hc + (r - hc_lr)] = s; return; }
    const float y = s * (1.0f / float(hc));
    lo[(size_t) t * hc_lr + r] = y * q4_sigmoid(y);
}
// 4 streams, hc_lr = 256; NQ columns a warp
template <int T, bool QUANT, int WP>
__global__ void __launch_bounds__(WP * 32)
q4_gr_up_q6k_la_kernel(const Q6KB* __restrict__ w_up, const QB* __restrict__ lo_xq, const float* __restrict__ xn, float* __restrict__ mixed, QB* __restrict__ mixed_xq, int n_embd) {
    constexpr int NQ = 32 / WP, HC = 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, d0 = int(blockIdx.x) * 32;
    const int so = 8 * (lane >> 4) + ((lane & 15) >> 2), sh = 2 * ((lane & 15) >> 3), ql = lane & 7, qh_i = 8 * (lane >> 4) + ql;
    const int b0 = 4 * (lane >> 4) + ((lane & 15) >> 3);
    constexpr int P = s26ts::pow2_ceil(T);
    const int tok = s26ts::tsum_token<P>(lane);
    const bool own = tok < T && lane == s26ts::tsum_lane<P>(tok);
    int vl[NQ][HC], vh[NQ][HC], s0[NQ][HC], s1[NQ][HC]; float dw[NQ][HC], xv[NQ][HC];
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const Q6KB* wb = w_up + (size_t) (c * n_embd + d0 + warp * NQ + q);
            vl[q][c] = load_int_b2(wb->ql, lane); vh[q][c] = load_int_b2(wb->qh, qh_i);
            s0[q][c] = wb->scales[so]; s1[q][c] = wb->scales[so + 4]; dw[q][c] = __half2float(wb->d);
        }
    int u0[T], u1[T]; float e0[T], e1[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const QB* xb = lo_xq + (size_t) t * 8 + b0;
        u0[t] = reinterpret_cast<const int*>(xb[0].qs)[ql]; u1[t] = reinterpret_cast<const int*>(xb[2].qs)[ql];
        e0[t] = __low2float(xb[0].ds); e1[t] = __low2float(xb[2].ds);
    }
    if (own) {
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int c = 0; c < HC; ++c) xv[q][c] = xn[((size_t) tok * HC + c) * n_embd + d0 + warp * NQ + q];
    }
    __shared__ float s_mix[T][32];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float mix = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const int l = vl[q][c], h = vh[q][c] >> sh;
            const int vi0 = (((l & 0x0f0f0f0f) | ((h << 4) & 0x30303030)) + 0x60606060) ^ 0x80808080;
            const int vi1 = ((((l >> 4) & 0x0f0f0f0f) | (h & 0x30303030)) + 0x60606060) ^ 0x80808080;
            float v[P];
#pragma unroll
            for (int t = 0; t < P; ++t) {
                if (t < T) {
                    const int k = t < T ? t : 0;
                    const float p0 = e0[k] * gr_la_i2f(STRATA_DP4A(vi0, u0[k], 0) * s0[q][c]);
                    v[t] = dw[q][c] * fmaf(e1[k], gr_la_i2f(STRATA_DP4A(vi1, u1[k], 0) * s1[q][c]), p0) + 0.0f;
                } else v[t] = 0.0f;
            }
            const float g = s26ts::tsum<P>(v, lane);
            if (own) mix = fmaf(xv[q][c], q4_sigmoid(g), mix);
        }
        if (own) {
            const float mv = mix * (1.0f / float(HC));
            mixed[(size_t) tok * n_embd + d0 + warp * NQ + q] = mv;
            if constexpr (QUANT) s_mix[tok][warp * NQ + q] = mv;
        }
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < T) q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
    }
}
// n_embd = 2048: the same values and order as q4_gr_norm_kernel<WRITE_PREV, true>; max and sum of the 8 blocks at once
template <bool WRITE_PREV>
__global__ void __launch_bounds__(256)
q4_gr_norm_la_kernel(float* __restrict__ r, const float* __restrict__ block_out, const float* __restrict__ prev_inject, const float* __restrict__ w_norm,
                     float* __restrict__ xn, QB* __restrict__ xq, int hc, float eps) {
    __shared__ float part[8];
    const int b = blockIdx.x, t = b / hc, c = b - t * hc, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const size_t off = (size_t) b * 2048;
    float v[8], wn[8], bo[8]; float gw = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) { v[k] = r[off + tid + 256 * k]; wn[k] = w_norm[(size_t) c * 2048 + tid + 256 * k]; if constexpr (WRITE_PREV) bo[k] = block_out[(size_t) t * 2048 + tid + 256 * k]; }
    if constexpr (WRITE_PREV) gw = 2.0f * q4_sigmoid(prev_inject[b] / float(hc));
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) { if constexpr (WRITE_PREV) { v[k] = fmaf(bo[k], gw, v[k]); r[off + tid + 256 * k] = v[k]; } ss = fmaf(v[k], v[k], ss); }
    const float inv = rsqrtf(block_sum_256(ss, part) / 2048.0f + eps);
    float mx[8], sm[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { v[k] = v[k] * inv * wn[k]; xn[off + tid + 256 * k] = v[k]; mx[k] = fabsf(v[k]); sm[k] = v[k]; }
    // the transposed butterfly of tsum(), for the maxima too; then every lane needs all eight scales
#pragma unroll
    for (int o = 16, n = 4; n > 0; o >>= 1, n >>= 1) {
        const bool hi = (lane & o) != 0;
#pragma unroll
        for (int j = 0; j < n; ++j) {
            const float a = hi ? mx[j] : mx[j + n], ka = hi ? mx[j + n] : mx[j]; mx[j] = fmaxf(ka, __shfl_xor_sync(~0u, a, o));
            const float s = hi ? sm[j] : sm[j + n], ks = hi ? sm[j + n] : sm[j]; sm[j] = ks + __shfl_xor_sync(~0u, s, o);
        }
    }
    float m = mx[0], s = sm[0];
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2)); m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    s += __shfl_xor_sync(~0u, s, 2); s += __shfl_xor_sync(~0u, s, 1);
    QB* q = xq + (size_t) b * 64 + warp;
    const int kk = lane >> 2;   // bits 4, 3, 2 of the lane spell the block
    if ((lane & 3) == 0) q[8 * kk].ds = strata::kernels::q8_1_ds(strata::kernels::q8_1_finite(m / 127.0f), s);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float amax = __shfl_sync(~0u, m, 4 * k);
        q[8 * k].qs[lane] = strata::kernels::q8_1_quant(v[k], strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f)), amax);
    }
}

bool gr_la_on() {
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
template <int T>
void gr_la_down(const void* w, const void* xn_xq, float* lo, float* inject, int n_out, int hc_lr, int hc, cudaStream_t s) {
    q4_gr_down_q8_la_kernel<T, 256><<<n_out, 128, 0, s>>>((const Q80B*) w, (const QB*) xn_xq, lo, inject, hc_lr, hc);
}
template <int T>
void gr_la_up(const void* w, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq, int n_embd, cudaStream_t s) {
    constexpr int WP = T >= 3 && T <= 5 ? 8 : 16;   // the faster on a TU106
    if (mixed_xq)
        q4_gr_up_q6k_la_kernel<T, true, WP><<<n_embd / 32, WP * 32, 0, s>>>((const Q6KB*) w, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd);
    else
        q4_gr_up_q6k_la_kernel<T, false, WP><<<n_embd / 32, WP * 32, 0, s>>>((const Q6KB*) w, (const QB*) lo_xq, xn, mixed, nullptr, n_embd);
}
// f<rows>() for rows 1..8
template <typename Fn>
void gr_la_rows(int rows, Fn f) {
    switch (rows) {
    case 1: f(std::integral_constant<int, 1>{}); break;
    case 2: f(std::integral_constant<int, 2>{}); break;
    case 3: f(std::integral_constant<int, 3>{}); break;
    case 4: f(std::integral_constant<int, 4>{}); break;
    case 5: f(std::integral_constant<int, 5>{}); break;
    case 6: f(std::integral_constant<int, 6>{}); break;
    case 7: f(std::integral_constant<int, 7>{}); break;
    default: f(std::integral_constant<int, 8>{}); break;
    }
}

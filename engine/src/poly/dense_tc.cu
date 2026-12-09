// src/poly/dense_tc.cu - Opt-in BF16 Tensor Core GEMM for large dense prefill projections.
#include "dense_tc.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int kTypeBF16_Id = 30;
constexpr size_t kVramHeadroomBytes = size_t(96) << 20;   // keep >= 96 MiB free on 8 GB cards
constexpr size_t kWTileTightBytes   = size_t(16) << 20;   // 16 MiB tile when free VRAM < 4 GiB
constexpr size_t kWTileWideBytes    = size_t(32) << 20;   // 32 MiB tile when free VRAM >= 4 GiB

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

int type_block_vals(int t) noexcept {
    switch (t) {
        case 2:   // Q4_0
        case 6:   // Q5_0
        case 8:   // Q8_0
        case 20:  // IQ4_NL
        case 42:  // Q2_0
            return 32;
        case 11:  // Q3_K
        case 12:  // Q4_K
        case 13:  // Q5_K
        case 14:  // Q6_K
        case 23:  // IQ4_XS
            return 256;
        case kTypeBF16_Id:
            return 8;
        default:
            return 0;
    }
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float v) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
#else
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
    }
    const uint32_t bias = 0x00007fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
#endif
}

__global__ void __launch_bounds__(256)
f32_to_bf16_vec4_kernel(const float4* __restrict__ src, uint2* __restrict__ dst, size_t n4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = src[i];
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    dst[i] = out;
#else
    const uint32_t w0 = static_cast<uint32_t>(f32_to_bf16_rne(v.x)) |
                        (static_cast<uint32_t>(f32_to_bf16_rne(v.y)) << 16);
    const uint32_t w1 = static_cast<uint32_t>(f32_to_bf16_rne(v.z)) |
                        (static_cast<uint32_t>(f32_to_bf16_rne(v.w)) << 16);
    dst[i] = make_uint2(w0, w1);
#endif
}

__global__ void __launch_bounds__(256)
f32_to_bf16_scalar_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = f32_to_bf16_rne(src[i]);
}

void launch_f32_to_bf16(const float* src, uint16_t* dst, size_t count, void* stream) {
    if (count == 0) return;
    const bool aligned = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) &&
                         ((count & 3u) == 0u);
    if (aligned) {
        const size_t n4 = count >> 2;
        const unsigned blocks = static_cast<unsigned>((n4 + 255u) >> 8);
        f32_to_bf16_vec4_kernel<<<blocks, 256, 0, cs(stream)>>>(
            reinterpret_cast<const float4*>(src), reinterpret_cast<uint2*>(dst), n4);
    } else {
        const unsigned blocks = static_cast<unsigned>((count + 255u) >> 8);
        f32_to_bf16_scalar_kernel<<<blocks, 256, 0, cs(stream)>>>(src, dst, count);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("dense_tc f32_to_bf16: ") + cudaGetErrorString(e));
}

bool gemm_bf16_f32(void* blas, const uint16_t* w_bf16, const uint16_t* x_bf16, float* y_f32,
                   int m, int n, int k, int ldc, float alpha) {
    const float beta = 0.0f;
#if defined(STRATA_USE_HIP)
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N,
        m, n, k, &alpha,
        w_bf16, CUDA_R_16BF, k,
        x_bf16, CUDA_R_16BF, k,
        &beta,
        y_f32, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
#else
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N,
        m, n, k, &alpha,
        w_bf16, CUDA_R_16BF, k,
        x_bf16, CUDA_R_16BF, k,
        &beta,
        y_f32, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#endif
    return st == CUBLAS_STATUS_SUCCESS;
}

}  // namespace

DenseTc::DenseTc() noexcept {
#if !defined(STRATA_USE_HIP)
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        major >= 8) {
        sm80_ = true;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= (size_t(16) << 30)) {
            w_cap_bytes_ = kWTileWideBytes;
        } else {
            (void) cudaGetLastError();
            w_cap_bytes_ = kWTileTightBytes;
        }
    } else {
        (void) cudaGetLastError();
    }
#else
    sm80_ = false;
#endif
}

DenseTc::~DenseTc() { release(); }

bool DenseTc::enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_DENSE_TC");
        return !(v && v[0] == '0');
    }();
    return on;
}

int DenseTc::min_rows() noexcept {
    static const int v = [] {
        const char* s = std::getenv("STRATA_POLY_DENSE_TC_MIN_N");
        if (!s || !*s) return 128;
        const int n = std::atoi(s);
        return n >= 16 ? n : 128;
    }();
    return v;
}

bool DenseTc::supported(int ggml_type, int n_in, int n_out, int n) const noexcept {
    if (!sm80_ || !enabled()) return false;
    if (n < min_rows()) return false;
    if (ggml_type == kTypeBF16_Id) {
        return n_in >= 256 && n_out >= 32 && (n_in % 8) == 0;
    }
    // Keep Strata's INT8 Tensor Core kernel (i8m_kernel) for quantized types it already handles;
    // only accelerate quantized dense projections that would otherwise fall back to slower paths.
    if (strata::kernels::gemm_iq_i8_takes(ggml_type, n_in)) return false;
    if (n_in < 256 || n_out < 256) return false;
    const int bv = type_block_vals(ggml_type);
    if (bv <= 0 || (n_in % bv) != 0) return false;
    return strata::kernels::dequant_bf16_supported(ggml_type);
}

bool DenseTc::ensure_x(size_t bytes, void* stream) noexcept {
    if (bytes <= x_bytes_ && x_bf16_) return true;
    if (x_bf16_) {
        if (stream) cudaStreamSynchronize(cs(stream));
        cudaFree(x_bf16_);
        x_bf16_ = nullptr;
        x_bytes_ = 0;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < bytes + kVramHeadroomBytes) {
        (void) cudaGetLastError();
        return false;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    x_bf16_ = static_cast<uint16_t*>(p);
    x_bytes_ = bytes;
    return true;
}

bool DenseTc::ensure_w(size_t bytes, void* stream) noexcept {
    if (bytes <= w_bytes_ && w_bf16_) return true;
    if (w_bf16_) {
        if (stream) cudaStreamSynchronize(cs(stream));
        cudaFree(w_bf16_);
        w_bf16_ = nullptr;
        w_bytes_ = 0;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < bytes + kVramHeadroomBytes) {
        (void) cudaGetLastError();
        return false;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    w_bf16_ = static_cast<uint16_t*>(p);
    w_bytes_ = bytes;
    return true;
}

void DenseTc::release() noexcept {
    if (x_bf16_) {
        cudaFree(x_bf16_);
        x_bf16_ = nullptr;
        x_bytes_ = 0;
    }
    if (w_bf16_) {
        cudaFree(w_bf16_);
        w_bf16_ = nullptr;
        w_bytes_ = 0;
    }
}

bool DenseTc::mul_prepared(void* blas, int ggml_type, const void* w, float scale,
                           int n_in, int n_out, float* y, int n, void* stream) {
    if (!blas || !w || !y || !x_bf16_) return false;
    if (ggml_type == kTypeBF16_Id) {
        return gemm_bf16_f32(blas, static_cast<const uint16_t*>(w), x_bf16_, y, n_out, n, n_in, n_out, scale);
    }

    const size_t full_w_bytes = static_cast<size_t>(n_out) * static_cast<size_t>(n_in) * sizeof(uint16_t);
    const size_t target_bytes = std::min(full_w_bytes, std::max(w_bytes_, w_cap_bytes_));
    int tile_rows = static_cast<int>(target_bytes / (static_cast<size_t>(n_in) * sizeof(uint16_t)));
    tile_rows = std::min(n_out, std::max(64, (tile_rows / 64) * 64));
    if (tile_rows <= 0) tile_rows = std::min(n_out, 64);
    size_t need_w = static_cast<size_t>(tile_rows) * static_cast<size_t>(n_in) * sizeof(uint16_t);
    if (!ensure_w(need_w, stream)) {
        if (tile_rows > 64) {
            tile_rows = std::min(n_out, 64);
            need_w = static_cast<size_t>(tile_rows) * static_cast<size_t>(n_in) * sizeof(uint16_t);
            if (!ensure_w(need_w, stream)) return false;
        } else {
            return false;
        }
    }

    for (int row0 = 0; row0 < n_out; row0 += tile_rows) {
        const int m = std::min(tile_rows, n_out - row0);
        strata::kernels::dequant_bf16(ggml_type, w, row0, m, n_in, w_bf16_, stream);
        if (!gemm_bf16_f32(blas, w_bf16_, x_bf16_, y + row0, m, n, n_in, n_out, scale)) return false;
    }
    return true;
}

bool DenseTc::mul(void* blas, int ggml_type, const void* w, int n_in, int n_out,
                  const float* x, float* y, int n, void* stream) {
    if (!supported(ggml_type, n_in, n_out, n) || !blas || !w || !x || !y) return false;
    const size_t need_x = static_cast<size_t>(n) * static_cast<size_t>(n_in) * sizeof(uint16_t);
    if (!ensure_x(need_x, stream)) return false;
    launch_f32_to_bf16(x, x_bf16_, static_cast<size_t>(n) * static_cast<size_t>(n_in), stream);
    return mul_prepared(blas, ggml_type, w, 1.0f, n_in, n_out, y, n, stream);
}

bool DenseTc::mul_pair(void* blas,
                       int type1, const void* w1, float scale1, int n_out1,
                       int type2, const void* w2, float scale2, int n_out2,
                       int n_in, const float* x, float* y1, float* y2, int n, void* stream) {
    if (!supported(type1, n_in, n_out1, n) || !supported(type2, n_in, n_out2, n)) return false;
    if (!blas || !w1 || !w2 || !x || !y1 || !y2) return false;
    const size_t need_x = static_cast<size_t>(n) * static_cast<size_t>(n_in) * sizeof(uint16_t);
    if (!ensure_x(need_x, stream)) return false;
    launch_f32_to_bf16(x, x_bf16_, static_cast<size_t>(n) * static_cast<size_t>(n_in), stream);
    if (!mul_prepared(blas, type1, w1, scale1, n_in, n_out1, y1, n, stream)) return false;
    return mul_prepared(blas, type2, w2, scale2, n_in, n_out2, y2, n, stream);
}

}  // namespace strata::poly

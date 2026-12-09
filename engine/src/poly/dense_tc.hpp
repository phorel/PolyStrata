// src/poly/dense_tc.hpp - Opt-in BF16 Tensor Core GEMM for large dense prefill projections.
//
// Gated by STRATA_POLY_DENSE_TC=1 (default OFF).
// Dequantizes quantized dense weights (Q4_0/Q5_0/Q8_0/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/Q2_0)
// into a bounded row-tiled BF16 scratch buffer via strata::kernels::dequant_bf16 (or reads
// native BF16 weights directly), converts FP32 activations to BF16 once, and dispatches
// cublasGemmEx(CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F) on SM80+ GPUs.
// Scratch is allocated lazily with VRAM headroom checks and freed in end_read() so decode
// pays zero VRAM overhead.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

class DenseTc {
public:
    DenseTc() noexcept;
    ~DenseTc();
    DenseTc(const DenseTc&) = delete;
    DenseTc& operator=(const DenseTc&) = delete;

    /// True when STRATA_POLY_DENSE_TC=1 is set in the environment (default OFF).
    static bool enabled() noexcept;

    /// Minimum batch size `n` routed through DenseTc (STRATA_POLY_DENSE_TC_MIN_N, default 128).
    static int min_rows() noexcept;

    /// True when this device (SM80+ CUDA) and matrix geometry/type are eligible for DenseTc.
    bool supported(int ggml_type, int n_in, int n_out, int n) const noexcept;

    /// Computes y[n, n_out] = x[n, n_in] * W[n_out, n_in]^T (alpha = 1.0f; caller applies Dev::scale).
    /// Returns false without modifying `y` if unsupported or VRAM headroom is insufficient.
    bool mul(void* blas, int ggml_type, const void* w, int n_in, int n_out,
             const float* x, float* y, int n, void* stream);

    /// Computes y1 = s1 * (x * W1^T) and y2 = s2 * (x * W2^T), converting `x` to BF16 once.
    /// Returns false without modifying `y1`/`y2` if either matrix is ineligible or VRAM headroom is insufficient.
    bool mul_pair(void* blas,
                  int type1, const void* w1, float scale1, int n_out1,
                  int type2, const void* w2, float scale2, int n_out2,
                  int n_in, const float* x, float* y1, float* y2, int n, void* stream);

    /// True when either BF16 scratch buffer is currently allocated.
    bool has_scratch() const noexcept { return x_bf16_ != nullptr || w_bf16_ != nullptr; }

    /// Frees lazy BF16 scratch buffers (called from Engine::end_read() so decode keeps 100% VRAM).
    void release() noexcept;

private:
    bool ensure_x(size_t bytes, void* stream) noexcept;
    bool ensure_w(size_t bytes, void* stream) noexcept;
    bool mul_prepared(void* blas, int ggml_type, const void* w, float scale,
                      int n_in, int n_out, float* y, int n, void* stream);

    bool sm80_ = false;
    size_t w_cap_bytes_ = size_t(16) << 20;
    uint16_t* x_bf16_ = nullptr;
    size_t x_bytes_ = 0;
    uint16_t* w_bf16_ = nullptr;
    size_t w_bytes_ = 0;
};

}  // namespace strata::poly

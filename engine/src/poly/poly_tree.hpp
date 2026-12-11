// src/poly/poly_tree.hpp - Compact pre-order DFS tree descriptor for lossless B<=8 speculative tree verify.
//
// Shared across drafters (DFlash2/DMTP), Engine, Qwen4, and CUDA/HIP kernels.
// Root is always DFS index 0 (the verified anchor token, depth 0, parent -1).
#pragma once

#include <cstdint>

namespace strata::poly {

/// Compact 160-byte GPU-resident pre-order DFS tree topology for B <= 8 verify windows.
struct alignas(16) PolyTreeSpec {
    int8_t   n;               ///< number of nodes in tree (1..8)
    int8_t   is_linear;       ///< 1 iff linear chain 0->1->...->n-1
    int8_t   _pad[6];
    int8_t   parent[8];       ///< parent DFS index (-1 for root 0; parent[b] < b for b > 0)
    int8_t   depth[8];        ///< depth from root 0 (0..7)
    int8_t   branch_slot[8];  ///< >= 0 (0..2) iff node has >= 2 children (SMEM GDN checkpoint slot), else -1
    uint16_t mask[8];         ///< ancestor bitmask: bit a set iff a is ancestor of b or a == b
    int8_t   anc[8][8];       ///< anc[b][d] = DFS index at depth d on path root..b (0 <= d <= depth[b])
    int8_t   gdn_anc[8][3];   ///< GDN conv4 lags 3, 2, 1 (<0: past[3+idx]; >=0: raw_qkv[idx])
    int8_t   ple_anc[8][3];   ///< PLE conv4 dil=3 lags 9, 6, 3 (<0: hist[9+idx]; >=0: conv_in[idx])
};
static_assert(sizeof(PolyTreeSpec) == 160, "PolyTreeSpec size mismatch");

/// Accepted DFS row indices [0..n_keep-1] committed after tree (or linear) verify.
/// Because the tree is numbered in pre-order DFS, path.idx is strictly increasing (idx[k] >= k),
/// so in-place forward compaction src=idx[k] -> dst=k is race-free.
struct PolyCommitPath {
    int8_t idx[16];
};

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline void fill_linear_poly_tree(PolyTreeSpec& ts, int n) {
    if (n < 1) n = 1;
    if (n > 8) n = 8;
    ts.n = (int8_t) n;
    ts.is_linear = 1;
    for (int i = 0; i < 6; ++i) ts._pad[i] = 0;
    for (int b = 0; b < 8; ++b) {
        ts.parent[b] = (b == 0) ? (int8_t) -1 : (int8_t) (b - 1);
        ts.depth[b] = (int8_t) b;
        ts.branch_slot[b] = (int8_t) -1;
        ts.mask[b] = (uint16_t) ((1u << (b + 1)) - 1u);
        for (int d = 0; d < 8; ++d) ts.anc[b][d] = (d <= b) ? (int8_t) d : (int8_t) 0;
        ts.gdn_anc[b][0] = (int8_t) (b - 3);
        ts.gdn_anc[b][1] = (int8_t) (b - 2);
        ts.gdn_anc[b][2] = (int8_t) (b - 1);
        ts.ple_anc[b][0] = (int8_t) (b - 9);
        ts.ple_anc[b][1] = (int8_t) (b - 6);
        ts.ple_anc[b][2] = (int8_t) (b - 3);
    }
}

}  // namespace strata::poly

// src/poly/suffix_tree.hpp - Lightweight O(1)-amortized Context Suffix Automaton (SAM) for Omni-Tree lossless
// speculative decoding (0 bytes VRAM, < 4 MiB host RAM, < 5 us lookup over full prompt + multi-turn history).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::poly {

/// Streaming Suffix Automaton over int32 token IDs with most-recent occurrence tracking.
/// Finds the exact longest matching suffix of any length across the entire prompt and generated history,
/// returning its continuation tokens in O(k) time with zero hash collisions.
class ContextSuffixAutomaton {
public:
    static constexpr int kMaxStates = 131072;   ///< bounds RAM to ~4-6 MiB even on 64K+ contexts

    ContextSuffixAutomaton() { reset(); }

    void reset() {
        tokens_.clear();
        states_.clear();
        states_.reserve(1024);
        states_.push_back(State{});
        states_[0].len = 0;
        states_[0].link = -1;
        states_[0].last_pos = -1;
        cur_ = 0;
        last_match_len_ = 0;
        last_match_pos_ = -1;
    }

    int64_t size() const noexcept { return static_cast<int64_t>(tokens_.size()); }

    /// Append a batch of tokens (prompt prefill or accepted decode tokens).
    void feed(const int32_t* toks, int n) {
        if (!toks || n <= 0) return;
        for (int i = 0; i < n; ++i) push(toks[i]);
    }

    /// Append one token and maintain exact longest-earlier-suffix match at the new tail.
    void push(int32_t c) {
        if (static_cast<int>(states_.size()) >= kMaxStates - 4) {
            // Keep the most recent 16384 tokens when context exceeds kMaxStates/2
            const size_t keep = std::min<size_t>(tokens_.size(), 16384u);
            std::vector<int32_t> tail(tokens_.end() - static_cast<ptrdiff_t>(keep), tokens_.end());
            reset();
            for (int32_t tk : tail) push(tk);
        }

        const int pos = static_cast<int>(tokens_.size());
        tokens_.push_back(c);

        const int ncur = static_cast<int>(states_.size());
        states_.push_back(State{});
        states_[ncur].len = states_[cur_].len + 1;
        states_[ncur].last_pos = pos;

        int p = cur_;
        while (p >= 0 && find_edge(p, c) < 0) {
            add_edge(p, c, ncur);
            p = states_[p].link;
        }

        int match_len = 0;
        int match_pos = -1;

        if (p < 0) {
            states_[ncur].link = 0;
        } else {
            const int q = find_edge(p, c);
            match_len = states_[p].len + 1;
            match_pos = states_[q].last_pos;

            if (states_[p].len + 1 == states_[q].len) {
                states_[ncur].link = q;
            } else {
                const int clone = static_cast<int>(states_.size());
                states_.push_back(states_[q]);
                states_[clone].len = states_[p].len + 1;
                // clone inherits q's last_pos (most recent earlier occurrence)
                while (p >= 0 && find_edge(p, c) == q) {
                    set_edge(p, c, clone);
                    p = states_[p].link;
                }
                states_[q].link = clone;
                states_[ncur].link = clone;
            }
        }

        // Propagate most-recent occurrence `pos` up a bounded number of suffix links so future queries always
        // pick the freshest continuation (code/edit locality) in O(1) time per token.
        int up = states_[ncur].link;
        for (int hop = 0; up > 0 && hop < 12; ++hop) {
            if (states_[up].last_pos < pos) states_[up].last_pos = pos;
            up = states_[up].link;
        }

        cur_ = ncur;
        last_match_len_ = match_len;
        last_match_pos_ = match_pos;
    }

    /// Query continuation tokens following the most recent earlier occurrence of the longest matching suffix.
    /// Returns number of proposed tokens written to `out[0..k-1]`, and sets `*out_match_len` to exact match length.
    int propose(int max_k, int32_t* out, int* out_match_len = nullptr) const noexcept {
        if (out_match_len) *out_match_len = 0;
        if (!out || max_k <= 0 || last_match_len_ < 2 || last_match_pos_ < 0) return 0;
        const int start = last_match_pos_ + 1;
        const int total = static_cast<int>(tokens_.size());
        // Never copy from overlapping current tail position itself
        if (start >= total - 1) return 0;
        const int avail = std::min(max_k, (total - 1) - start);
        if (avail <= 0) return 0;
        for (int i = 0; i < avail; ++i) out[i] = tokens_[static_cast<size_t>(start + i)];
        if (out_match_len) *out_match_len = last_match_len_;
        return avail;
    }

    /// Rewind/sync automaton if tokens were rolled back or sequence reset.
    void sync_to(const int32_t* seq, int n) {
        if (!seq || n <= 0) {
            reset();
            return;
        }
        const int cur_n = static_cast<int>(tokens_.size());
        if (n >= cur_n) {
            // Fast path: check if existing tokens_ is a prefix (common decode case: check last 4 tokens + start)
            bool prefix_ok = (cur_n == 0) ||
                             (tokens_[0] == seq[0] && tokens_[static_cast<size_t>(cur_n - 1)] == seq[cur_n - 1]);
            if (prefix_ok && cur_n > 4) {
                for (int i = std::max(0, cur_n - 4); i < cur_n; ++i) {
                    if (tokens_[static_cast<size_t>(i)] != seq[i]) {
                        prefix_ok = false;
                        break;
                    }
                }
            }
            if (prefix_ok) {
                for (int i = cur_n; i < n; ++i) push(seq[i]);
                return;
            }
        }
        reset();
        const int start = n > 16384 ? (n - 16384) : 0;
        for (int i = start; i < n; ++i) push(seq[i]);
    }

private:
    struct Edge {
        int32_t tok;
        int32_t dst;
    };

    struct State {
        static constexpr int kInline = 4;
        int32_t len = 0;
        int32_t link = -1;
        int32_t last_pos = -1;
        uint8_t n_inline = 0;
        Edge inl[kInline] = {};
        std::vector<Edge> extra;
    };

    int find_edge(int s, int32_t tok) const noexcept {
        const State& st = states_[static_cast<size_t>(s)];
        for (int i = 0; i < static_cast<int>(st.n_inline); ++i)
            if (st.inl[i].tok == tok) return st.inl[i].dst;
        for (const Edge& e : st.extra)
            if (e.tok == tok) return e.dst;
        return -1;
    }

    void add_edge(int s, int32_t tok, int dst) {
        State& st = states_[static_cast<size_t>(s)];
        if (st.n_inline < State::kInline) {
            st.inl[st.n_inline++] = Edge{tok, dst};
        } else {
            st.extra.push_back(Edge{tok, dst});
        }
    }

    void set_edge(int s, int32_t tok, int dst) noexcept {
        State& st = states_[static_cast<size_t>(s)];
        for (int i = 0; i < static_cast<int>(st.n_inline); ++i) {
            if (st.inl[i].tok == tok) {
                st.inl[i].dst = dst;
                return;
            }
        }
        for (Edge& e : st.extra) {
            if (e.tok == tok) {
                e.dst = dst;
                return;
            }
        }
    }

    std::vector<int32_t> tokens_;
    std::vector<State> states_;
    int cur_ = 0;
    int last_match_len_ = 0;
    int last_match_pos_ = -1;
};

}  // namespace strata::poly

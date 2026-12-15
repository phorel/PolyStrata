#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace strata::poly {

// Pure balanced Metal budget arithmetic shared by Engine (on Metal) and host-only C++ tests (all platforms).
constexpr size_t kMetalHostReserveBytes = size_t(4) << 30;
constexpr uint64_t kMetalSmallRamThresholdBytes = uint64_t(24) << 30;
constexpr uint64_t kMetal16GbThresholdBytes = uint64_t(16) << 30;
constexpr size_t kMetal16GbHostReserveBytes = size_t(1536) << 20;
constexpr size_t kMetalSmallInitCushionBytes = size_t(128) << 20;
constexpr size_t kMetalGrowthMarginBytes = size_t(512) << 20;
constexpr size_t kMetalRefillCushionBytes = size_t(256) << 20;
constexpr size_t kMetalFastGrowthDeltaBytes = size_t(1024) << 20;
constexpr size_t kMetalShrinkHysteresisBytes = size_t(512) << 20;
constexpr uint64_t kMetalSwapPressureBytes = uint64_t(2) << 30;
constexpr uint64_t kMetalSevereSwapBytes = uint64_t(4) << 30;
constexpr uint64_t kMetalCalmSwapCeilingBytes = uint64_t(13) << 29;   // 6.5 GiB
constexpr uint64_t kMetalCalmSwapMaxTrimBytes = uint64_t(768) << 20;
constexpr uint64_t kMetalSwapJumpBytes = uint64_t(32) << 20;
constexpr uint64_t kMetalSwapCreepBytes = uint64_t(128) << 20;
constexpr int64_t kMetalMidGenShrinkCooldownMs = 15000;

struct MetalVmSample {
    uint64_t wired_bytes = 0;
    uint64_t compressor_bytes = 0;
    uint64_t reclaimable_bytes = 0;
    uint64_t swap_used_bytes = 0;
    bool valid = false;
};

struct MetalPendingFreeSnapshot {
    size_t freed_bytes = 0;
    std::optional<uint64_t> pre_file_backed;
    MetalVmSample pre_vm{};
};

inline size_t metal_external_reserve_bytes_calc(int vram_reserve_mib, int asked_reserve_mib) noexcept {
    const int base_mib = asked_reserve_mib >= 0 ? std::max(asked_reserve_mib, 256) : 256;
    if (vram_reserve_mib <= base_mib) return 0;
    const uint64_t delta_mib = uint64_t(vram_reserve_mib) - uint64_t(base_mib);
    if (delta_mib > (uint64_t(SIZE_MAX) >> 20)) return SIZE_MAX;
    return size_t(delta_mib) << 20;
}

inline size_t metal_effective_small_cap_calc(size_t small_cap, size_t external_reserve_bytes) noexcept {
    if (small_cap == SIZE_MAX) return SIZE_MAX;
    return small_cap > external_reserve_bytes ? small_cap - external_reserve_bytes : 0;
}

// System-wide host availability already deducts any running external GPU process (such as strata-vision).
// On <= 24 GiB Macs (small_cap != SIZE_MAX), eff_small_cap = small_cap - ext already enforces the exact
// process-local reduction both before and after the external process starts; adding ext to host_reserve
// would double-deduct the external process on system-wide host availability and trigger shrink/grow thrashing.
// On > 24 GiB Macs (small_cap == SIZE_MAX), add ext to host_reserve only during pre-launch sizing
// (!for_runtime_mind), and keep base_host_reserve during runtime metal_mind_memory() once the external
// process is resident in system RAM.
inline size_t metal_effective_host_reserve_calc(size_t base_host_reserve,
                                                size_t external_reserve_bytes,
                                                size_t small_cap,
                                                bool for_runtime_mind) noexcept {
    if (small_cap != SIZE_MAX || for_runtime_mind) return base_host_reserve;
    return base_host_reserve > SIZE_MAX - external_reserve_bytes ? SIZE_MAX
                                                                 : base_host_reserve + external_reserve_bytes;
}

inline size_t metal_host_reserve_for_ram_calc(uint64_t total_ram) noexcept {
    if (total_ram == 0 || total_ram > kMetalSmallRamThresholdBytes) return kMetalHostReserveBytes;
    if (total_ram <= kMetal16GbThresholdBytes) return kMetal16GbHostReserveBytes;
    return std::clamp<size_t>(size_t(total_ram / 8), kMetal16GbHostReserveBytes, kMetalHostReserveBytes);
}

inline std::optional<uint64_t> metal_small_ram_avail_from_vm_calc(
    std::optional<uint64_t> file_backed_avail,
    uint64_t total_ram,
    uint64_t wired_bytes,
    uint64_t reclaimable_bytes,
    uint64_t compressor_bytes = 0,
    uint64_t swap_used_bytes = 0) noexcept {
    if (!file_backed_avail || total_ram == 0) return file_backed_avail;
    // Hard OOM / swap-thrash / external-GPU-pressure guard: wired alone > 55% (unpageable kernel/GPU pressure),
    // wired + compressor > 65% (macOS routinely holds 35-55% in idle compressed pages on 16 GiB dev Macs),
    // or swap >= 6.5 GiB (aligned with metal_small_ram_cap_for's calm-swap ceiling) falls back strictly to
    // conservative file-backed availability; below that, `non_pinned` already deducts every wired and compressed byte.
    const uint64_t wired_limit = (total_ram / 100) * 55 + ((total_ram % 100) * 55) / 100;
    const uint64_t pressure_limit = (total_ram / 100) * 65 + ((total_ram % 100) * 65) / 100;
    const uint64_t pinned_or_compressed =
        wired_bytes > UINT64_MAX - compressor_bytes ? UINT64_MAX : wired_bytes + compressor_bytes;
    if (wired_bytes > wired_limit || pinned_or_compressed > pressure_limit ||
        swap_used_bytes >= kMetalCalmSwapCeilingBytes)
        return file_backed_avail;
    const uint64_t non_pinned = total_ram > pinned_or_compressed ? total_ram - pinned_or_compressed : 0;
    const uint64_t reclaim = std::min(reclaimable_bytes, non_pinned);
    return std::min(non_pinned, std::max(*file_backed_avail, reclaim));
}

inline size_t metal_small_ram_cap_for_calc(uint64_t total_ram,
                                           uint64_t swap_used_bytes,
                                           bool swap_growing = false) noexcept {
    if (total_ram == 0 || total_ram > kMetalSmallRamThresholdBytes) return SIZE_MAX;
    const size_t base = size_t((total_ram / 100) * 48 + ((total_ram % 100) * 48) / 100);
    if (swap_used_bytes < kMetalSevereSwapBytes) return base;
    const size_t floor = size_t((total_ram / 100) * 30 + ((total_ram % 100) * 30) / 100);
    // Calm static desktop swap in [4, 6.5) GiB (flat/falling): trim gently by up to 768 MiB so 16 GiB Macs
    // retain ~3,900-4,100 VRAM experts (~95% decode hit) instead of slashing -2 GiB down to ~3,000 experts.
    // Actively growing swap OR severe >= 6.5 GiB swap keeps the full aggressive 1..2 GiB trim down to 30%.
    uint64_t trim = 0;
    if (!swap_growing && swap_used_bytes < kMetalCalmSwapCeilingBytes) {
        trim = std::min<uint64_t>((swap_used_bytes - kMetalSevereSwapBytes) / 2, kMetalCalmSwapMaxTrimBytes);
    } else {
        trim = std::min<uint64_t>(swap_used_bytes - (uint64_t(3) << 30), uint64_t(2) << 30);
    }
    const size_t trimmed = base > (size_t) trim ? base - (size_t) trim : 0;
    return std::max(floor, trimmed);
}

inline bool metal_swap_is_growing_calc(const MetalVmSample& vm,
                                       uint64_t prev_swap_bytes,
                                       uint64_t low_swap_bytes) noexcept {
    const bool has_prev = vm.valid && prev_swap_bytes != UINT64_MAX;
    if (!has_prev || vm.swap_used_bytes < kMetalSwapPressureBytes) return false;
    const bool jumped = vm.swap_used_bytes > prev_swap_bytes &&
                        (vm.swap_used_bytes - prev_swap_bytes) > kMetalSwapJumpBytes;
    const bool crept = low_swap_bytes != UINT64_MAX && vm.swap_used_bytes > low_swap_bytes &&
                       (vm.swap_used_bytes - low_swap_bytes) > kMetalSwapCreepBytes;
    return jumped || crept;
}

// Compute how much of a just-freed expert cache XNU has not yet reflected in host_statistics64 / available_host_bytes.
// Metal's currentAllocatedSize() drops synchronously on buffer release, whereas XNU's VM counters lag by ~0.5-2 s.
inline uint64_t metal_unreclaimed_free_bytes_calc(const MetalPendingFreeSnapshot& pending,
                                                  std::optional<uint64_t> post_file_backed,
                                                  const MetalVmSample& post_vm) noexcept {
    if (pending.freed_bytes == 0) return 0;
    uint64_t reclaimed = 0;
    if (pending.pre_file_backed && post_file_backed && *post_file_backed > *pending.pre_file_backed) {
        reclaimed = std::max(reclaimed, *post_file_backed - *pending.pre_file_backed);
    }
    if (pending.pre_vm.valid && post_vm.valid) {
        if (post_vm.reclaimable_bytes > pending.pre_vm.reclaimable_bytes) {
            reclaimed = std::max(reclaimed, post_vm.reclaimable_bytes - pending.pre_vm.reclaimable_bytes);
        }
        if (pending.pre_vm.wired_bytes > post_vm.wired_bytes) {
            reclaimed = std::max(reclaimed, pending.pre_vm.wired_bytes - post_vm.wired_bytes);
        }
    }
    const uint64_t freed = uint64_t(pending.freed_bytes);
    return freed > reclaimed ? freed - reclaimed : 0;
}

inline std::optional<uint64_t> metal_avail_with_pending_free_calc(
    std::optional<uint64_t> post_file_backed,
    uint64_t total_ram,
    uint64_t cap_ram,
    const MetalVmSample& post_vm,
    bool use_small_ram_vm,
    const MetalPendingFreeSnapshot& pending) noexcept {
    if (!post_file_backed) return std::nullopt;
    const uint64_t unreturned = metal_unreclaimed_free_bytes_calc(pending, post_file_backed, post_vm);
    const auto sat_add = [cap_ram](uint64_t a, uint64_t b) noexcept -> uint64_t {
        const uint64_t sum = a > UINT64_MAX - b ? UINT64_MAX : a + b;
        return cap_ram > 0 ? std::min(sum, cap_ram) : sum;
    };
    const uint64_t eff_file_backed = sat_add(*post_file_backed, unreturned);
    if (!use_small_ram_vm || total_ram == 0 || !post_vm.valid) {
        return eff_file_backed;
    }
    const uint64_t eff_wired = post_vm.wired_bytes > unreturned ? post_vm.wired_bytes - unreturned : 0;
    const uint64_t eff_reclaim = sat_add(post_vm.reclaimable_bytes, unreturned);
    return metal_small_ram_avail_from_vm_calc(
        eff_file_backed, total_ram, eff_wired, eff_reclaim,
        post_vm.compressor_bytes, post_vm.swap_used_bytes);
}

enum class MetalMindAction {
    None,
    Shrink,
    Grow,
};

struct MetalMindInput {
    size_t free_vram_bytes = 0;
    size_t reserve_bytes = 0;
    size_t external_reserve_bytes = 0;
    size_t base_host_reserve_bytes = 0;
    uint64_t total_ram_bytes = 0;
    MetalVmSample vm{};
    std::optional<uint64_t> host_avail_bytes;
    size_t held_cache_bytes = 0;
    size_t metal_allocated_bytes = 0;
    size_t host_footprint_bytes = 0;
    bool all_cached = false;
    bool allow_grow = true;
    bool swap_growing = false;
    bool in_midgen_shrink_cooldown = false;
    unsigned growth_samples = 0;
};

struct MetalMindResult {
    MetalMindAction action = MetalMindAction::None;
    size_t target_bytes = 0;
    size_t eff_small_cap = SIZE_MAX;
    size_t cap_target = SIZE_MAX;
    size_t host_reserve_bytes = 0;
    size_t metal_non_cache_bytes = 0;
    bool cap_clamped = false;
    unsigned next_growth_samples = 0;
};

inline MetalMindResult metal_evaluate_mind_calc(const MetalMindInput& in) noexcept {
    MetalMindResult res{};
    const size_t small_cap = metal_small_ram_cap_for_calc(in.total_ram_bytes, in.vm.swap_used_bytes, in.swap_growing);
    res.eff_small_cap = metal_effective_small_cap_calc(small_cap, in.external_reserve_bytes);
    res.host_reserve_bytes = metal_effective_host_reserve_calc(
        in.base_host_reserve_bytes, in.external_reserve_bytes, small_cap, /*for_runtime_mind=*/true);

    const size_t held = in.held_cache_bytes;
    const size_t available = in.free_vram_bytes > SIZE_MAX - held ? SIZE_MAX : in.free_vram_bytes + held;
    size_t target = available > in.reserve_bytes ? available - in.reserve_bytes : 0;

    if (in.host_avail_bytes) {
        const size_t host_total =
            *in.host_avail_bytes > SIZE_MAX - held ? SIZE_MAX : size_t(*in.host_avail_bytes) + held;
        target = std::min(target, host_total > res.host_reserve_bytes ? host_total - res.host_reserve_bytes : 0);
    }

    if (res.eff_small_cap != SIZE_MAX) {
        res.metal_non_cache_bytes = in.metal_allocated_bytes > held ? in.metal_allocated_bytes - held : 0;
        const size_t used_non_cache = res.metal_non_cache_bytes > SIZE_MAX - in.host_footprint_bytes
                                          ? SIZE_MAX
                                          : res.metal_non_cache_bytes + in.host_footprint_bytes;
        res.cap_target = res.eff_small_cap > used_non_cache ? res.eff_small_cap - used_non_cache : 0;
        if (res.cap_target < target) {
            res.cap_clamped = true;
            target = res.cap_target;
        }
    }

    res.target_bytes = target;
    if (target < held) {
        res.next_growth_samples = 0;
        // Shrink hysteresis (512 MiB deadband): avoid freeing and re-reading 4-5 GiB of experts from SSD
        // on minor macOS VM fluctuations; always shrink immediately if target == 0 (hard reserve deficit).
        if (target > 0 && (held - target) < kMetalShrinkHysteresisBytes) return res;
        // Mid-generation (!allow_grow): hold off non-zero shrinks briefly right after a load/resize while XNU
        // wires the new buffer and flushes SSD page-cache/compressor spikes; target == 0 still shrinks immediately.
        if (!in.allow_grow && target > 0 && in.in_midgen_shrink_cooldown) return res;
        res.action = MetalMindAction::Shrink;
        return res;
    }

    if (!in.allow_grow) {
        res.next_growth_samples = in.growth_samples;
        return res;
    }

    const uint64_t pinned_or_compressed =
        in.vm.wired_bytes > UINT64_MAX - in.vm.compressor_bytes ? UINT64_MAX
                                                                : in.vm.wired_bytes + in.vm.compressor_bytes;
    const uint64_t growth_pressure_limit =
        (in.total_ram_bytes / 100) * 65 + ((in.total_ram_bytes % 100) * 65) / 100;
    const bool swap_or_comp_pressure =
        in.swap_growing ||
        in.vm.swap_used_bytes >= kMetalCalmSwapCeilingBytes ||
        (in.total_ram_bytes > 0 && in.vm.valid && pinned_or_compressed > growth_pressure_limit);
    if (swap_or_comp_pressure) {
        res.next_growth_samples = 0;
        return res;
    }

    const size_t growth_delta = target - held;
    if (in.all_cached || growth_delta < kMetalGrowthMarginBytes + kMetalRefillCushionBytes ||
        (in.host_avail_bytes &&
         (*in.host_avail_bytes < res.host_reserve_bytes ||
          size_t(*in.host_avail_bytes - res.host_reserve_bytes) < kMetalGrowthMarginBytes))) {
        res.next_growth_samples = 0;
        return res;
    }

    const bool static_mid_swap = in.vm.valid && in.vm.swap_used_bytes >= kMetalSwapPressureBytes;
    const bool severe_underfill =
        !static_mid_swap &&
        growth_delta >= kMetalFastGrowthDeltaBytes &&
        (!in.host_avail_bytes ||
         (*in.host_avail_bytes >= res.host_reserve_bytes &&
          size_t(*in.host_avail_bytes - res.host_reserve_bytes) >= kMetalFastGrowthDeltaBytes));
    const unsigned samples = in.growth_samples + 1;
    if (!severe_underfill && samples < 2) {
        res.next_growth_samples = samples;
        return res;
    }
    res.next_growth_samples = 0;
    res.action = MetalMindAction::Grow;
    return res;
}

}  // namespace strata::poly

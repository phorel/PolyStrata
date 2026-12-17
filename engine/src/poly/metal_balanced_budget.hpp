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
constexpr uint64_t kMetalNormalPressureSwapCeilingBytes = uint64_t(12) << 30;
constexpr uint64_t kMetalNormalCalmSwapMaxTrimBytes = uint64_t(1024) << 20;     // 1 GiB gentle trim in [6.5, 12) GiB under non-critical pressure
constexpr uint64_t kMetalPressureCriticalMinTrimBytes = uint64_t(1024) << 20;   // 1 GiB min trim under XNU CRITICAL pressure
constexpr uint32_t kMetalVmPressureNormal = 1;
constexpr uint32_t kMetalVmPressureWarn = 2;
constexpr uint32_t kMetalVmPressureCritical = 4;

// On 16 GiB Macs with a ~7 GiB Metal working set, XNU routinely reports WARN (2) as normal steady-state
// immediately after model load; only CRITICAL (4) (or active swapout/wired/compressor growth) is an emergency.
constexpr bool metal_pressure_is_non_critical(uint32_t pressure_level) noexcept {
    return pressure_level == kMetalVmPressureNormal || pressure_level == kMetalVmPressureWarn;
}

constexpr uint64_t metal_calm_swap_ceiling(uint32_t pressure_level) noexcept {
    if (pressure_level >= kMetalVmPressureCritical) return 0;
    if (metal_pressure_is_non_critical(pressure_level)) return kMetalNormalPressureSwapCeilingBytes;
    return kMetalCalmSwapCeilingBytes;
}

constexpr uint32_t metal_effective_pressure(uint32_t pressure_level, bool valid) noexcept {
    if (pressure_level >= kMetalVmPressureCritical) return pressure_level;
    return valid ? pressure_level : 0u;
}

struct MetalVmSample {
    uint64_t wired_bytes = 0;
    uint64_t compressor_bytes = 0;
    uint64_t reclaimable_bytes = 0;
    uint64_t swap_used_bytes = 0;
    bool valid = false;
    uint32_t pressure_level = 0;   // macOS kern.memorystatus_vm_pressure_level: 0=unknown, 1=normal, 2=warn, 4=critical
    uint64_t swapout_bytes = 0;    // cumulative vm_statistics64.swapouts * page_size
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
    uint64_t swap_used_bytes = 0,
    uint32_t pressure_level = 0) noexcept {
    if (!file_backed_avail || total_ram == 0) return file_backed_avail;
    // Hard OOM / swap-thrash / external-GPU-pressure guard: XNU CRITICAL memory pressure (4),
    // wired alone > 55% (unpageable kernel/GPU pressure), wired + compressor > 65% (macOS routinely holds
    // 35-55% in idle compressed pages on 16 GiB dev Macs), or swap >= pressure-aware calm ceiling (12 GiB
    // under non-critical XNU NORMAL/WARN pressure, 6.5 GiB when pressure level is unknown) falls back strictly
    // to conservative file-backed availability; below that, `non_pinned` already deducts every wired and compressed byte.
    const uint64_t wired_limit = (total_ram / 100) * 55 + ((total_ram % 100) * 55) / 100;
    const uint64_t pressure_limit = (total_ram / 100) * 65 + ((total_ram % 100) * 65) / 100;
    const uint64_t pinned_or_compressed =
        wired_bytes > UINT64_MAX - compressor_bytes ? UINT64_MAX : wired_bytes + compressor_bytes;
    if (pressure_level >= kMetalVmPressureCritical || wired_bytes > wired_limit ||
        pinned_or_compressed > pressure_limit ||
        swap_used_bytes >= metal_calm_swap_ceiling(pressure_level))
        return file_backed_avail;
    const uint64_t non_pinned = total_ram > pinned_or_compressed ? total_ram - pinned_or_compressed : 0;
    const uint64_t reclaim = std::min(reclaimable_bytes, non_pinned);
    return std::min(non_pinned, std::max(*file_backed_avail, reclaim));
}

inline size_t metal_small_ram_cap_for_calc(uint64_t total_ram, uint64_t swap_used_bytes,
                                           bool swap_growing = false, uint32_t pressure_level = 0) noexcept {
    if (total_ram == 0 || total_ram > kMetalSmallRamThresholdBytes) return SIZE_MAX;
    const size_t base = size_t((total_ram / 100) * 48 + ((total_ram % 100) * 48) / 100);
    const size_t floor = size_t((total_ram / 100) * 30 + ((total_ram % 100) * 30) / 100);
    // Under XNU CRITICAL pressure (4), immediately trim >= 1 GiB (up to 2 GiB with high swap).
    // Calm static desktop swap in [4, 6.5) GiB trims gently by up to 768 MiB; in [6.5, 12) GiB under non-critical
    // XNU NORMAL/WARN pressure trims gently by 1 GiB so 16 GiB Macs with idle background swap retain VRAM experts.
    // Actively growing swap/swapout OR swap at/above the calm ceiling keeps the aggressive 1..2 GiB trim.
    uint64_t trim = 0;
    if (pressure_level >= kMetalVmPressureCritical) {
        const uint64_t swap_trim = swap_used_bytes > (uint64_t(3) << 30)
                                       ? std::min<uint64_t>(swap_used_bytes - (uint64_t(3) << 30), uint64_t(2) << 30)
                                       : 0;
        trim = std::max(kMetalPressureCriticalMinTrimBytes, swap_trim);
    } else if (swap_used_bytes < kMetalSevereSwapBytes) {
        return base;
    } else if (!swap_growing && swap_used_bytes < kMetalCalmSwapCeilingBytes) {
        trim = std::min<uint64_t>((swap_used_bytes - kMetalSevereSwapBytes) / 2, kMetalCalmSwapMaxTrimBytes);
    } else if (!swap_growing && metal_pressure_is_non_critical(pressure_level) &&
               swap_used_bytes < kMetalNormalPressureSwapCeilingBytes) {
        trim = kMetalNormalCalmSwapMaxTrimBytes;
    } else {
        trim = std::min<uint64_t>(swap_used_bytes - (uint64_t(3) << 30), uint64_t(2) << 30);
    }
    const size_t trimmed = base > (size_t) trim ? base - (size_t) trim : 0;
    return std::max(floor, trimmed);
}

inline bool metal_swap_is_growing_calc(const MetalVmSample& vm,
                                       uint64_t prev_swap_bytes,
                                       uint64_t low_swap_bytes, uint64_t prev_swapout_bytes = UINT64_MAX) noexcept {
    if (!vm.valid) return false;
    bool jumped = false;
    bool crept = false;
    if (prev_swap_bytes != UINT64_MAX && vm.swap_used_bytes >= kMetalSwapPressureBytes) {
        jumped = vm.swap_used_bytes > prev_swap_bytes &&
                 (vm.swap_used_bytes - prev_swap_bytes) > kMetalSwapJumpBytes;
        crept = low_swap_bytes != UINT64_MAX && vm.swap_used_bytes > low_swap_bytes &&
                (vm.swap_used_bytes - low_swap_bytes) > kMetalSwapCreepBytes;
    }
    const bool thrashing = prev_swapout_bytes != UINT64_MAX && vm.swapout_bytes > prev_swapout_bytes &&
                           (vm.swapout_bytes - prev_swapout_bytes) > kMetalSwapJumpBytes;
    return jumped || crept || thrashing;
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
        post_vm.compressor_bytes, post_vm.swap_used_bytes, post_vm.pressure_level);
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
    bool growth_cooldown = false;
    bool growth_sample_due = true;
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
    const uint32_t pressure = metal_effective_pressure(in.vm.pressure_level, in.vm.valid);
    const size_t small_cap = metal_small_ram_cap_for_calc(
        in.total_ram_bytes, in.vm.swap_used_bytes, in.swap_growing, pressure);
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
        // Only a hard reserve deficit or CRITICAL pressure warrants rebuilding during a request.
        if (!in.allow_grow && target > 0 && pressure < kMetalVmPressureCritical) return res;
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
    const uint64_t wired_limit = (in.total_ram_bytes / 100) * 55 + ((in.total_ram_bytes % 100) * 55) / 100;
    const bool swap_or_comp_pressure =
        in.growth_cooldown || !in.vm.valid || in.swap_growing ||
        in.vm.swap_used_bytes >= metal_calm_swap_ceiling(pressure) ||
        (in.total_ram_bytes > 0 &&
         (in.vm.wired_bytes > wired_limit || pinned_or_compressed > growth_pressure_limit));
    if (swap_or_comp_pressure) {
        res.next_growth_samples = 0;
        return res;
    }

    const size_t growth_delta = target - held;
    if (in.all_cached || growth_delta < kMetalGrowthMarginBytes ||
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
    if (!severe_underfill && (!in.growth_samples || !in.growth_sample_due)) {
        res.next_growth_samples = 1;
        return res;
    }
    res.next_growth_samples = 0;
    res.action = MetalMindAction::Grow;
    return res;
}

}  // namespace strata::poly

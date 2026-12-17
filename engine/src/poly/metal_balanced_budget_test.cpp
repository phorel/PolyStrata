#include "metal_balanced_budget.hpp"

#include <cstdio>
#include <limits>
#include <optional>

using namespace strata::poly;

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(expr)                                                                     \
    do {                                                                                \
        ++g_checks;                                                                     \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);        \
            ++g_failed;                                                                 \
        }                                                                               \
    } while (0)

constexpr uint64_t MiB = uint64_t(1) << 20;
constexpr uint64_t GiB = uint64_t(1) << 30;

// Reproduces the exact 24 GiB balanced Metal lifecycle observed on hardware:
//   1. Initial load under --vram-reserve-mib 512 (calm swap ~6.0 GiB -> 11028 MiB working-set cap)
//   2. Elastic vision up: VRAM 1536 (+1024 MiB) + post-cache audit (+144 MiB -> 1680 MiB reserve)
//      immediately after cudaFree(exp_) while XNU VM counters still lag (wired+comp = 72.4% > 65%)
//   3. Steady-state multi-image generation while the external vision encoder holds ~782 MiB
//   4. Idle vision teardown: bare VRAM / VRAM 512 restoring the expert cache back toward baseline
void test_24gib_elastic_vision_full_lifecycle() {
    constexpr uint64_t total_24g = 24 * GiB;
    constexpr size_t metal_rec_max = size_t(18) * GiB;      // 75% of 24 GiB unified memory
    constexpr size_t load_non_cache = size_t(2733 + 76) * MiB;
    constexpr size_t steady_metal_non_cache = size_t(3306) * MiB;
    constexpr size_t steady_host_own = size_t(76) * MiB;
    constexpr size_t steady_non_cache = steady_metal_non_cache + steady_host_own; // 3382 MiB
    constexpr int startup_reserve_mib = 512;
    constexpr int elastic_vram_mib = 1536;
    constexpr size_t post_cache_audit = size_t(144) * MiB;

    // 1. Initial load (--vram-reserve-mib 512, calm swap ~5.95 GiB): cap = 11028 MiB, host reserve = 3072 MiB.
    const size_t base_host_res = metal_host_reserve_for_ram_calc(total_24g);
    CHECK(base_host_res == size_t(3072) * MiB);
    const size_t ext_load = metal_external_reserve_bytes_calc(startup_reserve_mib, startup_reserve_mib);
    CHECK(ext_load == 0);
    const size_t cap_load = metal_small_ram_cap_for_calc(total_24g, 6094 * MiB, /*swap_growing=*/false);
    CHECK((cap_load >> 20) == 11028);
    const size_t eff_cap_load = metal_effective_small_cap_calc(cap_load, ext_load);
    CHECK(eff_cap_load == cap_load);
    const size_t load_headroom = eff_cap_load - load_non_cache;
    CHECK((load_headroom >> 20) == 8219 || (load_headroom >> 20) == 8218);

    // 2a. VRAM 1536 (Cycle 1: 6000 MiB cache freed, XNU VM lags completely with wired=11915, comp=5887 -> w+c=72.4%).
    // Previously: host_reserve inflated to 4096 MiB and freed cache was forgotten -> 2974 - 4096 = 0 MiB (0 experts!).
    const size_t ext_up = metal_external_reserve_bytes_calc(elastic_vram_mib, startup_reserve_mib);
    CHECK(ext_up == size_t(1024) * MiB);
    const MetalVmSample stale_c1_vm{11915 * MiB, 5887 * MiB, 2974 * MiB, 4462 * MiB, true};
    const MetalPendingFreeSnapshot pending_c1{size_t(6000) * MiB, 2974 * MiB, stale_c1_vm};
    const auto avail_c1 = metal_avail_with_pending_free_calc(
        2974 * MiB, total_24g, total_24g, stale_c1_vm, /*use_small_ram_vm=*/true, pending_c1);
    CHECK(avail_c1.has_value());
    const size_t cap_c1 = metal_small_ram_cap_for_calc(total_24g, stale_c1_vm.swap_used_bytes, false);
    const size_t eff_cap_c1 = metal_effective_small_cap_calc(cap_c1, ext_up);
    const size_t hres_c1 = metal_effective_host_reserve_calc(base_host_res, ext_up, cap_c1, /*for_runtime_mind=*/false);
    CHECK(hres_c1 == size_t(3072) * MiB); // <= 24 GiB must NOT double-deduct ext on host_reserve
    const size_t host_room_c1 = *avail_c1 > hres_c1 ? size_t(*avail_c1 - hres_c1) : 0;
    const size_t cap_room_c1 = eff_cap_c1 - steady_non_cache;
    const size_t metal_free_after_free = metal_rec_max - steady_metal_non_cache; // 15126 MiB
    const size_t vram_room_c1 = metal_free_after_free - ((size_t(elastic_vram_mib) << 20) + post_cache_audit);
    const size_t arena_c1 = std::min({vram_room_c1, host_room_c1, cap_room_c1});
    CHECK(arena_c1 >= size_t(5800) * MiB); // keeps ~5,000+ experts instead of dropping to 0!

    // 2b. VRAM 1536 (Cycle 2: full 7460 MiB / 6141 experts freed, XNU VM lags completely with wired=12127, comp=5299).
    // Shrinks by ONLY ~1024 MiB (keeping ~6.4-6.6 GiB resident), NEVER 0!
    const MetalVmSample stale_c2_vm{12127 * MiB, 5299 * MiB, 2974 * MiB, 5149 * MiB, true};
    const MetalPendingFreeSnapshot pending_c2{size_t(7460) * MiB, 2974 * MiB, stale_c2_vm};
    const auto avail_c2 = metal_avail_with_pending_free_calc(
        2974 * MiB, total_24g, total_24g, stale_c2_vm, /*use_small_ram_vm=*/true, pending_c2);
    CHECK(avail_c2.has_value());
    const size_t cap_c2 = metal_small_ram_cap_for_calc(total_24g, stale_c2_vm.swap_used_bytes, false);
    const size_t eff_cap_c2 = metal_effective_small_cap_calc(cap_c2, ext_up);
    const size_t host_room_c2 = *avail_c2 > hres_c1 ? size_t(*avail_c2 - hres_c1) : 0;
    const size_t cap_room_c2 = eff_cap_c2 - steady_non_cache;
    const size_t arena_c2 = std::min({vram_room_c1, host_room_c2, cap_room_c2});
    CHECK(arena_c2 == cap_room_c2);
    CHECK(arena_c2 >= size_t(6500) * MiB && arena_c2 <= size_t(7100) * MiB);

    // 3. Steady-state continuous vision workload while external vision encoder holds ~782 MiB.
    // Even after refill cushion (-256 MiB) and with wired+comp temporarily > 65% (file-backed fallback ~2750 MiB),
    // metal_evaluate_mind_calc MUST NOT shrink or grow-oscillate!
    const size_t held_steady = arena_c2 - kMetalRefillCushionBytes;
    const MetalVmSample steady_wired_vm{12600 * MiB, 4200 * MiB, 2800 * MiB, 5149 * MiB, true};
    const auto steady_host = metal_small_ram_avail_from_vm_calc(
        2750 * MiB, total_24g, steady_wired_vm.wired_bytes, steady_wired_vm.reclaimable_bytes,
        steady_wired_vm.compressor_bytes, steady_wired_vm.swap_used_bytes);
    CHECK(steady_host.has_value() && *steady_host == 2750 * MiB);

    MetalMindInput steady_in{};
    steady_in.free_vram_bytes = metal_rec_max - (steady_metal_non_cache + held_steady);
    steady_in.reserve_bytes = size_t(elastic_vram_mib) << 20;
    steady_in.external_reserve_bytes = ext_up;
    steady_in.base_host_reserve_bytes = base_host_res;
    steady_in.total_ram_bytes = total_24g;
    steady_in.vm = steady_wired_vm;
    steady_in.host_avail_bytes = steady_host;
    steady_in.held_cache_bytes = held_steady;
    steady_in.metal_allocated_bytes = steady_metal_non_cache + held_steady;
    steady_in.host_footprint_bytes = steady_host_own;
    steady_in.allow_grow = true;
    steady_in.swap_growing = false;

    const MetalMindResult steady_between = metal_evaluate_mind_calc(steady_in);
    CHECK(steady_between.host_reserve_bytes == size_t(3072) * MiB);
    CHECK(steady_between.action == MetalMindAction::None);

    // Mid-generation check (allow_grow=false):
    //   a) Must NEVER grow mid-generation even if cache is severely underfilled and RAM is plentiful.
    MetalMindInput midgen_under = steady_in;
    midgen_under.allow_grow = false;
    midgen_under.held_cache_bytes = size_t(3000) * MiB;
    midgen_under.metal_allocated_bytes = steady_metal_non_cache + midgen_under.held_cache_bytes;
    midgen_under.free_vram_bytes = metal_rec_max - midgen_under.metal_allocated_bytes;
    midgen_under.vm = {3200 * MiB, 3000 * MiB, 9000 * MiB, 1000 * MiB, true};
    midgen_under.host_avail_bytes = 9000 * MiB;
    midgen_under.growth_samples = 1;
    const MetalMindResult midgen_no_grow = metal_evaluate_mind_calc(midgen_under);
    CHECK(midgen_no_grow.action == MetalMindAction::None);
    CHECK(midgen_no_grow.next_growth_samples == 1);

    // Missing VM counters or excessive wired memory must block growth even with ample host headroom.
    MetalMindInput unsafe = midgen_under;
    unsafe.allow_grow = true;
    unsafe.vm.pressure_level = 1;
    unsafe.vm.valid = false;
    CHECK(metal_evaluate_mind_calc(unsafe).action == MetalMindAction::None);
    unsafe.vm.valid = true;
    unsafe.vm.wired_bytes = 14 * GiB;
    unsafe.vm.compressor_bytes = 0;
    CHECK(metal_evaluate_mind_calc(unsafe).action == MetalMindAction::None);

    //   b) Defer a nonzero trim until the request boundary unless XNU reports CRITICAL pressure.
    MetalMindInput midgen_spike = steady_in;
    midgen_spike.allow_grow = false;
    midgen_spike.host_avail_bytes = 2000 * MiB; // 1072 MiB below reserve
    for (uint32_t pressure : {0u, 1u, 2u}) {
        midgen_spike.vm.pressure_level = pressure;
        CHECK(metal_evaluate_mind_calc(midgen_spike).action == MetalMindAction::None);
    }
    midgen_spike.vm.pressure_level = 4;
    CHECK(metal_evaluate_mind_calc(midgen_spike).action == MetalMindAction::Shrink);
    midgen_spike.vm.pressure_level = 2;
    midgen_spike.allow_grow = true;
    const MetalMindResult at_boundary = metal_evaluate_mind_calc(midgen_spike);
    CHECK(at_boundary.action == MetalMindAction::Shrink);
    CHECK(at_boundary.target_bytes == held_steady - size_t(1072) * MiB);

    // Hard target == 0 shrinks immediately even during generation.
    MetalMindInput midgen_zero = midgen_spike;
    midgen_zero.allow_grow = false;
    midgen_zero.held_cache_bytes = size_t(400) * MiB;
    midgen_zero.metal_allocated_bytes = steady_metal_non_cache + midgen_zero.held_cache_bytes;
    midgen_zero.host_avail_bytes = 0;
    const MetalMindResult midgen_emerg = metal_evaluate_mind_calc(midgen_zero);
    CHECK(midgen_emerg.action == MetalMindAction::Shrink && midgen_emerg.target_bytes == 0);

    // 4. Idle vision teardown (bare VRAM / VRAM 512): ext returns to 0 and lagging XNU VM credits freed 6.35 GiB cache,
    //    restoring cleanly back toward ~7.5+ GiB baseline in ONE resize (never crippled at 2.68 GiB!).
    const size_t ext_down = metal_external_reserve_bytes_calc(startup_reserve_mib, startup_reserve_mib);
    CHECK(ext_down == 0);
    const MetalVmSample stale_down_vm{11200 * MiB, 4600 * MiB, 5200 * MiB, 4446 * MiB, true};
    const MetalPendingFreeSnapshot pending_down{held_steady, 2800 * MiB, stale_down_vm};
    const auto avail_down = metal_avail_with_pending_free_calc(
        2800 * MiB, total_24g, total_24g, stale_down_vm, /*use_small_ram_vm=*/true, pending_down);
    CHECK(avail_down.has_value());
    const size_t cap_down = metal_small_ram_cap_for_calc(total_24g, stale_down_vm.swap_used_bytes, false);
    const size_t eff_cap_down = metal_effective_small_cap_calc(cap_down, ext_down);
    const size_t host_room_down = *avail_down > base_host_res ? size_t(*avail_down - base_host_res) : 0;
    const size_t cap_room_down = eff_cap_down - steady_non_cache;
    const size_t restored_arena = std::min(host_room_down, cap_room_down);
    CHECK(restored_arena >= size_t(7500) * MiB); // restores full baseline instead of crippling to 2741 MiB!
}

void test_pending_free_partial_and_full_reclaim() {
    constexpr uint64_t total_24g = 24 * GiB;
    const MetalVmSample pre_vm{12000 * MiB, 5000 * MiB, 3000 * MiB, 4500 * MiB, true};
    const MetalPendingFreeSnapshot pending{size_t(6000) * MiB, 3000 * MiB, pre_vm};

    // No reclaim yet -> full 6000 MiB credited.
    CHECK(metal_unreclaimed_free_bytes_calc(pending, 3000 * MiB, pre_vm) == 6000 * MiB);

    // XNU already reclaimed 3500 MiB (wired dropped 3500 MiB, reclaimable rose 3500 MiB) -> only 2500 MiB credited.
    const MetalVmSample half_vm{8500 * MiB, 5000 * MiB, 6500 * MiB, 4500 * MiB, true};
    CHECK(metal_unreclaimed_free_bytes_calc(pending, 4000 * MiB, half_vm) == 2500 * MiB);

    // XNU already reclaimed all 6000+ MiB -> 0 credited (never double-counts!).
    const MetalVmSample full_vm{5500 * MiB, 5000 * MiB, 9200 * MiB, 4500 * MiB, true};
    CHECK(metal_unreclaimed_free_bytes_calc(pending, 9000 * MiB, full_vm) == 0);

    // Result never exceeds cap_ram (cgroup or total_ram).
    const MetalPendingFreeSnapshot pending_high{size_t(6000) * MiB, 20 * GiB, pre_vm};
    const auto capped = metal_avail_with_pending_free_calc(
        20 * GiB, total_24g, total_24g, pre_vm, /*use_small_ram_vm=*/false, pending_high);
    CHECK(capped.has_value() && *capped == total_24g);
}

void test_16gib_and_above_24gib_host_reserve_rules() {
    constexpr uint64_t total_16g = 16 * GiB;
    constexpr uint64_t total_36g = 36 * GiB;
    const size_t ext = size_t(1024) * MiB;

    // 16 GiB: small_cap != SIZE_MAX -> small_cap shrinks by 1024 MiB, host_reserve stays 1536 MiB everywhere.
    const size_t cap16 = metal_small_ram_cap_for_calc(total_16g, 0, false);
    const size_t hres16 = metal_host_reserve_for_ram_calc(total_16g);
    CHECK(hres16 == size_t(1536) * MiB);
    CHECK(metal_effective_small_cap_calc(cap16, ext) == cap16 - ext);
    CHECK(metal_effective_host_reserve_calc(hres16, ext, cap16, /*for_runtime_mind=*/false) == hres16);
    CHECK(metal_effective_host_reserve_calc(hres16, ext, cap16, /*for_runtime_mind=*/true) == hres16);

    // 36 GiB (> 24 GiB): small_cap == SIZE_MAX -> pre-launch sizing reserves base + ext (5 GiB),
    // runtime metal_mind_memory keeps base (4 GiB) so resident vision encoder is not double-deducted.
    const size_t cap36 = metal_small_ram_cap_for_calc(total_36g, 0, false);
    const size_t hres36 = metal_host_reserve_for_ram_calc(total_36g);
    CHECK(cap36 == SIZE_MAX && hres36 == size_t(4) * GiB);
    CHECK(metal_effective_small_cap_calc(cap36, ext) == SIZE_MAX);
    CHECK(metal_effective_host_reserve_calc(hres36, ext, cap36, /*for_runtime_mind=*/false) == hres36 + ext);
    CHECK(metal_effective_host_reserve_calc(hres36, ext, cap36, /*for_runtime_mind=*/true) == hres36);
}

}  // namespace

int main() {
    test_24gib_elastic_vision_full_lifecycle();
    test_pending_free_partial_and_full_reclaim();
    test_16gib_and_above_24gib_host_reserve_rules();
    std::printf("poly_metal_balanced_budget_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}

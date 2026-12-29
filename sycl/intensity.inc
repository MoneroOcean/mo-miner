#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif
#include "hiprtc-api.h"
#endif

#include "pow-intensity.h"
#include "nvidia-features.h"

// Return an aligned explicit batch, or zero when no usable override was supplied.
static unsigned parse_pow_intensity_override(const unsigned local, const char* const env_name) {
  unsigned long parsed = 0;
  if (!mom_parse_env_ulong(env_name, parsed) || parsed < local || parsed > std::numeric_limits<unsigned>::max())
    return 0;
  return round_down_to_multiple(static_cast<unsigned>(parsed), local);
}

// Normalize optional compute-unit reporting before capacity heuristics divide by it.
static PowDeviceProfile pow_device_profile(const sycl::device& dev) {
  return {std::max(1u, dev.get_info<sycl::info::device::max_compute_units>()),
          dev.get_info<sycl::info::device::global_mem_size>(), dev.get_info<sycl::info::device::max_mem_alloc_size>()};
}

// Admit dataset memory plus runtime headroom, accounting for backends with conservative max_alloc.
static bool pow_has_dataset_memory(const sycl::device& dev, const uint64_t dataset_bytes,
                                   const uint64_t min_global_mem) {
  // DPC++'s HIP adapter reports a 4 GiB max allocation on this Windows/Linux ROCm stack even though
  // hipMalloc and SYCL USM successfully allocate the 4.3--5 GiB datasets on a 16 GiB card. Trust the
  // physical-memory check for HIP; explicit etchash/KawPow vector and benchmark runs exercise it.
  return pow_memory_admits(pow_device_profile(dev), mom_is_hip(dev) || sycl_is_level_zero_gpu(dev), dataset_bytes,
                           min_global_mem);
}

// Resolve launch size and explicit batch overrides before applying the shared capacity heuristic. `allowed` must be the
// set the search kernel accepts for `workgroup_env`, or an override only one side admits would scale the batch by a
// workgroup the kernel never launches. The kernels' extra local-memory budgets need not be repeated here: at the
// largest override, 512, KawPow reserves 18,688 bytes and FishHash at most 6,144, both below the 32 KiB local_mem_size
// SYCL 2020 guarantees for non-custom devices, so only the device work-group limits, which both sides check, can reject
// a listed size. FishHash's scalar fallback has a fixed launch size, like Etchash. `limit` bounds only the heuristic
// batch, never an accepted override, and must be a multiple of every allowed workgroup to keep the batch aligned.
static unsigned pow_intensity(const sycl::device& dev, const char* const workgroup_env,
                              const std::initializer_list<unsigned> allowed, const char* const intensity_env,
                              const PowIntensityHeuristic& heuristic, const unsigned max_work_items_per_gib = 0,
                              const unsigned limit = std::numeric_limits<unsigned>::max()) {
  const PowDeviceProfile profile = pow_device_profile(dev);
  const PowIntensityScale scale = select_pow_intensity_scale(profile, heuristic);
  // The batch scales with this alignment unit, which need not be the search kernel's launch size.
  const unsigned local = sycl_env_workgroup(dev, workgroup_env, allowed, scale.fallback_workgroup);
  const unsigned override = parse_pow_intensity_override(local, intensity_env);
  if (override) return override;
  return std::min(pow_intensity(profile, heuristic, local, max_work_items_per_gib), limit);
}

// Bound the shared ProgPoW path: KawPoW, FiroPoW, EvrProgPoW and MeowPoW all use this depth, scaled by `depth`.
static unsigned progpow_intensity(const sycl::device& dev, const unsigned depth) {
  PowIntensityHeuristic heuristic = progpow_intensity_heuristic;
  heuristic.compact.base_work_items *= depth;
  heuristic.balanced.base_work_items *= depth;
  heuristic.wide.base_work_items *= depth;
  const unsigned limit =
      sycl_is_level_zero_gpu(dev) && !is_integrated_gpu(dev) ? (1u << 24) : std::numeric_limits<unsigned>::max();
  return pow_intensity(dev, "MOM_KAWPOW_WORKGROUP", {64, 128, 256, 512}, "MOM_KAWPOW_INTENSITY", heuristic, 0, limit);
}
static unsigned kawpow_intensity(const sycl::device& dev) { return progpow_intensity(dev, 1); }

// A batch in flight is not cut short by a new job, so a new block wastes half a batch on average, and a deeper batch
// pays only where its bench gain exceeds that. WDDM adds a fixed cost per submitted batch: on the RTX 5060 Ti (150 W)
// 6,291,456 -> 12,582,912 items (0.24 -> 0.48 s per batch) gain 0.13-0.17 % on Windows, against 0.08 % more stale
// work at FiroPoW's 150-s blocks and 0.20 % at the 60-s blocks of the other three, which keep the shared depth.
static unsigned firopow_intensity(const sycl::device& dev) {
#if defined(_WIN32)
  return progpow_intensity(dev, mom_is_cuda(dev) ? 2 : 1);
#else
  return progpow_intensity(dev, 1);
#endif
}

// The device heuristic (four Mi work-items/GiB at most) finds the bench plateau, and the live job rate then bounds it.
// The Etchash and Octopus search kernels use fixed launch sizes, so MOM_ETCHASH_WORKGROUP only changes this batch's
// alignment unit and scale.
static unsigned etchash_intensity(const sycl::device& dev) {
  return pow_intensity(dev, "MOM_ETCHASH_WORKGROUP", {32, 64, 128, 256, 512}, "MOM_ETCHASH_INTENSITY",
                       {{64, 32768, 36}, {64, 65536, 36}, {64, 131072, 40}}, 4, etchash_batch_limit);
}

// Octopus batch per reported compute unit on CUDA and HIP; RDNA reports a WGP (two CUs) as one. Windows adds a longer
// fixed turnaround per batch (CUDA about 0.6 ms and HIP about 1.7 ms, against 0.13-0.35 ms on Linux), which moves the
// optimum to longer batches. Modelled live rates under Windows: RTX 5060 Ti 47.8 MH/s at 1,474,560 items against
// 47.0 at 589,824 and 45.6 at 4,194,304; RX 9060 XT 34.1 at 1,048,576 against 31.6 at 524,288 and 31.9 at 4,194,304.
static constexpr unsigned octopus_batch_per_unit(const bool hip) {
#if defined(_WIN32)
  return hip ? 65536u : 40960u;
#else
  return hip ? 32768u : 16384u;
#endif
}

// Keep Etchash's tuning overrides on each Octopus backend.
static unsigned octopus_intensity(const sycl::device& dev) {
  const unsigned local = sycl_env_workgroup(dev, "MOM_ETCHASH_WORKGROUP", {32, 64, 128, 256, 512}, 64);
  if (const unsigned override = parse_pow_intensity_override(local, "MOM_ETCHASH_INTENSITY")) return override;
  if (mom_is_cuda(dev) || mom_is_hip(dev)) {
    // Hits are read when a batch ends, and a new Conflux height (about one a second) drops every hit of the batch in
    // flight, so live mining loses heights/s x batch seconds while a short batch costs only its fixed per-call
    // turnaround. Aim near the optimum sqrt(turnaround / heights per second), about 10-30 ms: on a recorded live job
    // stream the Tesla V100 went from 27.6 to 47.2 MH/s of valid shares for 1.6% less bench.
    const unsigned compute_units = std::clamp(dev.get_info<sycl::info::device::max_compute_units>(), 4u, 256u);
    return round_down_to_multiple(compute_units * octopus_batch_per_unit(mom_is_hip(dev)), local);
  }
  // Intel matrix engines: whole search passes, bounded in time like CUDA and HIP (pow-intensity.h); A770 0.21 s,
  // B580 0.09 s.
#if defined(OCTOPUS_ESIMD)
  if (sycl_is_level_zero_gpu(dev) && dev.has(sycl::aspect::ext_intel_matrix))
    return round_down_to_multiple(octopus_intel_walk_passes * octopus_intel_walk_pass, local);
#endif
  return etchash_intensity(dev);
}

// Match launch depth to backend overhead while leaving the shared Autolykos2 kernels unchanged.
static unsigned autolykos2_intensity(const sycl::device& dev) {
  PowIntensityHeuristic heuristic = {{64, 4096, 12}, {64, 8192, 16}, {64, 8192, 10}};
  if (mom_is_cuda(dev)) {
    // NVIDIA: larger batches amortize per-iteration host/sync overhead; throughput
    // climbs to a ~70 MH/s plateau on an L4 around these intensities.
#if defined(_WIN32)
    // WDDM adds a fixed cost per submitted batch, so Windows takes four times the depth. RTX 5060 Ti (150 W):
    // 4,718,592 -> 9,437,184 items read 114.92-115.05 -> 115.60-115.70 MH/s in three brackets, 9,437,184 ->
    // 18,874,368 read 115.50-115.57 -> 115.97-116.05 in two.
    heuristic = {{64, 65536, 12}, {64, 131072, 16}, {64, 131072, 10}};
#else
    heuristic = {{64, 16384, 12}, {64, 32768, 16}, {64, 32768, 10}};
#endif
  } else if (mom_is_hip(dev)) {
#if defined(_WIN32)
    // Windows AdaptiveCpp/HIP has materially higher per-batch submission overhead. On RX 9060 XT,
    // 2.1M -> 8.4M raised the cooperative kernel from 26.49 to 30.97 MH/s; 16.8M added only 0.02.
    // Scale every device-profile tier by four so other cards keep the same memory/CU heuristic.
    heuristic = {{128, 32768, 12}, {128, 65536, 16}, {128, 65536, 10}};
#else
    // DPC++ HIP is fastest with wave32-friendly local 128 and enough work to amortize UR submits.
    heuristic = {{128, 8192, 12}, {128, 16384, 16}, {128, 16384, 10}};
#endif
  }
  return pow_intensity(dev, "MOM_AUTOLYKOS2_WORKGROUP", {32, 64, 128, 256}, "MOM_AUTOLYKOS2_INTENSITY", heuristic);
}

// Discovery probes the same native architecture boundary as the worker. This optional probe is
// deliberately fail-closed: a queue/interop/property failure leaves the ordinary profile usable.
static bool amd_gfx12_int8_wmma_supported(const sycl::device& dev) {
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
  try {
    if (!mom_is_hip(dev)) return false;
    sycl::queue queue(dev);
    return mom::hip_gfx12_int8_wmma_supported(queue);
  } catch (...) { return false; }
#else
  (void)dev;
  return false;
#endif
}

// Same fail-closed probe for the targets whose PearlHash rate gains from the native shapes.
static bool amd_pearlhash_native_shape(const sycl::device& dev) {
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
  try {
    if (!mom_is_hip(dev)) return false;
    sycl::queue queue(dev);
    std::string architecture;
    return mom::hip_queue_architecture(queue, architecture, nullptr) &&
           mom::amd::prefers_pearlhash_native_shape(architecture);
  } catch (...) { return false; }
#else
  (void)dev;
  return false;
#endif
}

// Rank changes proof work, so automatic tuning selects complete measured profiles rather than
// varying M alone. Intel's wider native DPAS path has a separate measured K; NVIDIA profiles must
// also fit required allocations and runtime headroom.
static pearlhash_profile_t pearlhash_profile(const sycl::device& dev) {
  std::string vendor = dev.get_info<sycl::info::device::vendor>();
  std::transform(vendor.begin(), vendor.end(), vendor.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  pearlhash_profile_t profile = {131072, 131072, 2048, 128};
  const bool nvidia = vendor.find("nvidia") != std::string::npos;
  if (nvidia) {
    const uint64_t memory = dev.get_info<sycl::info::device::global_mem_size>();
    const bool wide = memory >= 8 * GiB;
    profile = wide ? pearlhash_profile_t{131072, 524288, 8192, 128} : pearlhash_profile_t{65536, 65536, 4096, 256};
#if defined(__linux__) && (defined(MOM_SYCL_ADAPTIVECPP_CUDA) || defined(MOM_SYCL_HAS_CUDA))
    const int sm = mom::nvidia::compute_capability(dev);
    // Some 8 GiB cards report slightly less. Ada reuses B within a header, so halving A and doubling B
    // saves preparation at the same work per attempt. Turing keeps its measured 65536-square batch.
    if ((sm == 75 || sm == 89) && !wide && pow_card_class_admits(memory, 8 * GiB))
      profile = {sm == 75 ? 65536u : 16384u, 65536, 8192, 128};
#endif
#if defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    if (sm == 61) {
      profile = pearlhash_sm61_profile(0, 0);
      try {
        profile = pearlhash_sm61_profile(dev.get_info<sycl::info::device::max_compute_units>(),
                                         dev.get_info<sycl::info::device::max_clock_frequency>());
      } catch (...) {} // Incomplete metadata retains the shorter seed.
    }
    if (sm == 75 && mom::nvidia::is_gtx_1660_ti_or_super(dev.get_info<sycl::info::device::name>()))
      profile = {16384, 16384, 8192, 128};
    if (sm == 60) profile = {8192, 8192, 4096, 128};
#endif
  } else if (vendor.find("intel") != std::string::npos) {
    // Keep width and backend probing optional: failed or unsupported queries retain the ordinary
    // profile instead of making discovery reject an otherwise usable Intel/portable device.
    try {
      const bool level_zero_discrete = sycl_is_level_zero_gpu(dev) && !is_integrated_gpu(dev);
      if (level_zero_discrete) {
        unsigned execution_units = 0;
        // Large DG2 searches are qualified on Linux only (WDDM dispatches stay conservative there); Battlemage runs its
        // larger shape on Windows too (B580: 87.0 -> 88.4 TH/s, search 1.5 s per dispatch).
#if defined(__linux__)
        execution_units = dev.get_info<sycl::info::device::max_compute_units>();
#else
        if (mom_intel_eu_simd_width(dev) == 16) execution_units = dev.get_info<sycl::info::device::max_compute_units>();
#endif
        const auto capacity = pow_device_profile(dev);
        const auto candidate =
            pearlhash_intel_capability_profile(capacity, mom_intel_eu_simd_width(dev), true, true, execution_units);
        if (pearlhash_required_memory_fits(capacity, candidate)) profile = candidate;
      }
    } catch (...) {
      // Keep the conservative K2048/rank128 profile on incomplete device metadata.
    }
  }
  if (amd_pearlhash_native_shape(dev)) {
    try {
      profile = pearlhash_amd_native_profile_for(pow_device_profile(dev), true);
    } catch (...) {
      // Optional capacity metadata must not make discovery reject the portable profile.
    }
  }
  // MOM_PEARLHASH_INTENSITY sets M = N directly (at least 256, rounded down to a multiple of 64).
  unsigned long parsed = 0;
  if (mom_parse_env_ulong("MOM_PEARLHASH_INTENSITY", parsed) && parsed >= 256 &&
      parsed <= std::numeric_limits<unsigned>::max()) {
    profile.m = round_down_to_multiple(static_cast<unsigned>(parsed), 64);
    profile.n = profile.m;
    return profile;
  }
  if (nvidia) {
    try {
      auto capacity = pow_device_profile(dev);
      // The generic heuristic substitutes one CU for unknown reports; complete
      // SM-wave admission needs the actual nonzero count instead.
      capacity.compute_units = dev.get_info<sycl::info::device::max_compute_units>();
#if defined(__linux__) && defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_ADAPTIVECPP)
      if (mom_is_cuda(dev)) {
        const auto pair = pearlhash_sycl_pair_profile(mom::nvidia::compute_capability(dev), capacity);
        if (pair.m) return pair;
      }
#endif
      const auto candidate = pearlhash_nvidia_compact_profile_for(capacity, mom_pearlhash::compact_available(dev));
      if (candidate.m) return candidate;
    } catch (...) {
      // Preserve ordinary discovery on missing optional runtime/device metadata.
    }
    return pearlhash_capacity_profile(pow_device_profile(dev), profile);
  }
  return profile;
}

// FishHash: memory-gather over the 4.6 GiB DAG (bandwidth-bound like etchash). etchash-class intensities.
// `limit` bounds the heuristic batch only (pow_intensity).
template <bool FishHash> static unsigned fishhash_family_intensity(const sycl::device& dev, const unsigned limit) {
#if defined(_WIN32)
  if (mom_is_hip(dev)) {
    // The Windows HIP cooperative path reaches its throughput knee at 7.46M (11.43/11.41 MH/s)
    // versus 10.71/10.67 at the old 1.86M default. 14.9M gains under 1%, so retain the lower-latency
    // 4x point. Local 128 matches the FishHash state's AMD workgroup and keeps all profile tiers.
    return pow_intensity(dev, "MOM_FISHHASH_WORKGROUP", {64, 128, 256, 512}, "MOM_FISHHASH_INTENSITY",
                         {{128, 65536, 36}, {128, 131072, 36}, {128, 262144, 40}}, 0, limit);
  }
#endif
  unsigned fallback_workgroup = 64;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  if (mom_is_cuda(dev) && dev.get_info<sycl::info::device::max_compute_units>() >= 64) fallback_workgroup = 256;
#endif
#if defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // FishHash's state takes 64-thread groups on these devices; KarlsenHashV2 keeps its own.
  if (FishHash && mom_is_cuda(dev) && mom::nvidia::fishhash_workgroup_64(mom::nvidia::compute_capability(dev)))
    fallback_workgroup = 64;
#endif
  return pow_intensity(
      dev, "MOM_FISHHASH_WORKGROUP", {64, 128, 256, 512}, "MOM_FISHHASH_INTENSITY",
      {{fallback_workgroup, 32768, 36}, {fallback_workgroup, 65536, 36}, {fallback_workgroup, 131072, 40}}, 0, limit);
}
static unsigned fishhash_intensity(const sycl::device& dev) {
  const unsigned limit =
      sycl_is_level_zero_gpu(dev) && !is_integrated_gpu(dev) ? (1u << 23) : std::numeric_limits<unsigned>::max();
  return fishhash_family_intensity<true>(dev, limit);
}

// KarlsenHashV2 takes FishHash's batch up to 2^22 items. Its pools send a template about once a second but keep a
// connection's earlier templates, and pool.js submits a late hit of the last three, so a template change no longer
// drops the batch in flight: RTX 5060 Ti Linux 2^19 -> 2^22 items, 34.45 -> 34.75 MH/s. The cap keeps a batch at
// 0.1-0.3 s at 13-35 MH/s, well inside three templates even in a burst; the wide tier alone would give a B580 2^25
// (about 1.9 s). The A770's queued cooperative kernel keeps half batches. 2^18 and 2^22 are multiples of every listed
// workgroup, so the capped batch stays aligned; pow_intensity caps the heuristic batch only, so an accepted explicit
// batch is kept as given and a rejected one still gets the cap.
static unsigned karlsenhashv2_intensity(const sycl::device& dev) {
  return fishhash_family_intensity<false>(dev, mom_karlsen_queue_halves(dev) ? 1u << 18 : 1u << 22);
}

// Bound HooHash dispatch latency while amortizing Windows submission overhead. Linux Alchemist lacks FP64 here, in the
// control process; its HooHash worker starts the runtime's FP64 emulation (compiler-policy.js).
static unsigned hoohash_intensity(const sycl::device& dev) {
  if (!(dev.has(sycl::aspect::fp64) || mom_is_linux_alchemist(dev)) || !mom_has_usm_device(dev)) return 0;
  const unsigned override = parse_pow_intensity_override(1, "MOM_HOOHASH_INTENSITY");
  if (override) return override;
  // Hoosat pools send about five templates a second but keep earlier ones, and pool.js submits their hits, so the batch
  // only amortizes the launch's fixed cost: 2^20 -> 2^22 lifts 5060 Ti (+0.69%), 9060 XT (+0.84%), and B580 (+0.67%);
  // Alchemist keeps 2^21 (~280 ms) to stay well inside the retained template window.
  return mom_is_linux_alchemist(dev) ? (1u << 21) : (1u << 22);
}

// Fit independent 531-KiB scratchpads within max_alloc and at most forty percent of device memory.
static uint64_t xelishashv3_scratch_capacity(const sycl::device& dev) {
  constexpr uint64_t scratch_bytes = 531ULL * 1024;
  const uint64_t global_mem = dev.get_info<sycl::info::device::global_mem_size>();
  const uint64_t global_limit = (global_mem / 5) * 2 + (global_mem % 5) * 2 / 5;
  return std::min<uint64_t>(dev.get_info<sycl::info::device::max_mem_alloc_size>(), global_limit) / scratch_bytes;
}

// Cap both explicit and automatic Xelis batches by scratch capacity; zero means unsupported.
static unsigned xelishashv3_intensity(const sycl::device& dev) {
  if (!mom_has_usm_device(dev)) return 0;
  const uint64_t memory_limit = xelishashv3_scratch_capacity(dev);
  if (!memory_limit) return 0;
  const unsigned override = parse_pow_intensity_override(1, "MOM_XELISHASHV3_INTENSITY");
  if (override) return static_cast<unsigned>(std::min<uint64_t>(override, memory_limit));
  if (mom_is_linux_alchemist(dev)) return static_cast<unsigned>(std::min<uint64_t>(memory_limit, 7680));
  const uint64_t compute_units = dev.get_info<sycl::info::device::max_compute_units>();
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // NVIDIA architectures with a measured per-SM batch (sycl/nvidia-features.h) take it, unrounded like an override.
  const int sm = mom::nvidia::compute_capability(dev);
#if defined(__linux__)
  const unsigned per_sm = mom::nvidia::xelishashv3_nonces_per_sm(sm);
#else
  const unsigned per_sm = sm == 120 ? mom::nvidia::xelishashv3_nonces_per_sm(sm) : 0u; // the one measured on Windows
#endif
  if (per_sm) return static_cast<unsigned>(std::min<uint64_t>(memory_limit, compute_units * per_sm));
#endif
#if defined(_WIN32)
  // Windows WDDM TDR resets long HIP stage-3 launches: RX 9060 XT wedged HIP at 4,096 and 6,144 nonces (1.6-2.4 s
  // per launch), while 2,048 and 3,072 held 2.61 KH/s cleanly at 0.78-1.18 s per launch with less live stale work.
  const uint64_t nonces_per_unit = mom_is_hip(dev) ? 128u : 384u;
#else
  constexpr uint64_t nonces_per_unit = 384u;
#endif
  const uint64_t compute_limit = compute_units * nonces_per_unit;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // NVIDIA below SM 8.0 slows down past about 14K scratchpads (7.3 GiB) however many SMs it has.
  // Tesla V100S, 80 SMs: 10240 7.72, 14336 7.58, 20480 7.09 and its memory limit 24832 6.79
  // KH/s; limited by CUDA MPS to 40 SMs: 14336 6.87, 15360 (384 per SM) 6.89, 16384 6.83 KH/s.
  constexpr uint64_t batch_limit = 14336;
#else
  constexpr uint64_t batch_limit = std::numeric_limits<unsigned>::max();
#endif
  const uint64_t automatic_limit = std::min({memory_limit, compute_limit, batch_limit});
  return static_cast<unsigned>(automatic_limit & ~255ULL);
}

// QPoW is pure integer work with a few hundred bytes of state, so only launch time matters: Intel counts Xe cores at
// 2^18 (B580 slows down past 5.24M), CUDA uses 2^19 (+0.46% on 5060 Ti at ~50 ms), and HIP uses 2^20 (+3.04% on
// 9060 XT at ~108 ms), both capped at 2^25 (~100-150 ms on wide cards) to keep stale work well under 1% on 12s blocks.
static unsigned qpow_intensity(const sycl::device& dev) {
  if (!mom_has_usm_device(dev)) return 0;
  if (const unsigned override = parse_pow_intensity_override(64, "MOM_QPOW_INTENSITY")) return override;
  const unsigned eus_per_core = mom_intel_eus_per_core(dev);
  const uint64_t units = std::max(1u, dev.get_info<sycl::info::device::max_compute_units>() / eus_per_core);
  const unsigned shift = mom_is_hip(dev) ? 20u : (mom_is_cuda(dev) ? 19u : 18u);
  const uint64_t limit = shift > 18u ? (1u << 25) : (1u << 30);
  return static_cast<unsigned>(std::min<uint64_t>(units << shift, limit));
}

// Keep the measured Level Zero occupancy knee; size other defaults by available device memory.
static unsigned nexapow_intensity(const sycl::device& dev) {
  const uint64_t memory = mom_planned_memory(dev, "MOM_NEXAPOW_MEMORY_MIB");
  // Below the 5-GiB class the staged route's gate (sycl/nexapow/sycl-pipeline.inc) leaves only the monolithic
  // fallback, about 200 KH/s on an RTX 3050 Ti Laptop 4 GB: not offered automatically; an explicit device runs it.
  if (!mom_has_usm_device(dev) || !pow_card_class_admits(memory, 5 * GiB)) return 0;
  const unsigned override = parse_pow_intensity_override(1, "MOM_NEXAPOW_INTENSITY");
  if (override) return override;
  // The portable Level Zero path is compute-bound in its two fixed-base curve kernels. On the
  // 12-GiB B580, 2^21 is fully occupied and slightly faster than 2^22 through 2^24 while also
  // reducing transient allocations. Keep the larger batches for the separately measured backends.
  // Linux Alchemist (Arc A770, 16 GiB) keeps gaining to 2^22: 28.12 MH/s at 2^21, 28.45 at 2^22 and 2^23.
  if (mom_is_linux_alchemist(dev) && memory >= 10 * GiB) return 1u << 22;
  if (sycl_is_level_zero_gpu(dev) && memory >= 10 * GiB) return 1u << 21;
  // A batch in flight is not cut short by a new job, so a deeper batch pays only where its gain exceeds the extra stale
  // work, (new - old batch time) / 2 / block time. Windows CUDA, RTX 5060 Ti 16 GB at 150 W: 8,388,608 -> 16,777,216
  // items (98 -> 196 ms) read 85.37 -> 85.68 MH/s warm (+0.37 %) against 0.04 % at NEXA's 120-s blocks. On Linux the
  // same card reads 86.27 MH/s at 2^23, 86.32 at 2^24 (+0.06 %, about the stale-work cost) and 85.95 at 2^22.
#if defined(_WIN32)
  if (memory >= 15 * GiB) return mom_is_cuda(dev) ? 1u << 24 : 1u << 23;
#else
  if (memory >= 15 * GiB) return 1u << 23;
#endif
  if (memory >= 10 * GiB) return 1u << 22;
  // Every GPU on the staged route (sycl/nexapow/sycl-pipeline.inc admits the same 5-GiB class), so an 8 GiB
  // card of any backend does not fall to 64 nonces per compute unit, a few thousand per batch and less than one
  // 16,384-nonce inversion block (GTX 1060 6 GiB: 0.277 MH/s at 640, 3.45 at 2^18). 2^20 over 2^18: GTX 1060 3.51 vs
  // 3.45 MH/s, RTX 2060 SUPER +2.2-2.3% twice, RTX 4060 Ti 8 GB 43.08 -> 44.66 MH/s (+3.7%). At 45 MH/s that is 23 ms
  // instead of 6 ms per batch, about 0.007% more stale work at NEXA's 120-s blocks. The small table plus 2^20 nonces of
  // staging (about 0.3 GiB) fit the 5-GiB class.
  // Ada (SM 8.9) 8 GB, mixed table: 2^21 over 2^20 on two Linux RTX 4060 Ti 8 GB, 69.88 -> 70.50 MH/s at 160 W (+0.89%)
  // and 58.64 -> 59.35 clock-locked at 2205 MHz (+1.21%), against about 0.006% more stale work (30 instead of 15 ms per
  // batch at NEXA's 120-s blocks).
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) || defined(MOM_SYCL_HAS_CUDA)
  if (mom_is_cuda(dev) && memory >= 5 * GiB && mom::nvidia::compute_capability(dev) == 89) return 1u << 21;
#endif
  // The admission check above is the staged route's own gate, so every card offered here takes that route.
  return 1u << 20;
}

// Choose backend matrix-batch plateaus, guarding larger HIP/Level Zero defaults by memory.
static unsigned walahash_intensity(const sycl::device& dev) {
  if (!dev.is_gpu() || !mom_has_usm_device(dev) || !sycl_workgroup_fits(dev, 32)) return 0;
  const unsigned override = parse_pow_intensity_override(1, "MOM_WALAHASH_INTENSITY");
  if (override) return override;
  const uint64_t global_mem = dev.get_info<sycl::info::device::global_mem_size>();
  const uint64_t max_alloc = dev.get_info<sycl::info::device::max_mem_alloc_size>();
  if (mom_is_cuda(dev)) return 67108864;
  // The 33,554,432-nonce accelerated layout allocates two 1-GiB buffers. High-memory HIP
  // devices sustain this batch on both operating systems; select by backend/capacity rather than
  // a GPU model so future compatible devices inherit the measured default.
  if (mom_is_hip(dev) && global_mem >= 8ULL * GiB) return 33554432;
  if (sycl_is_level_zero_gpu(dev) && global_mem >= 8ULL * GiB && max_alloc >= 2ULL * GiB)
    return walahash_level_zero_batch; // Memory-guarded Intel matrix batch, bounded in time (pow-intensity.h).
#ifdef _WIN32
  return 16777216; // smaller fallback for constrained Windows devices.
#else
  return sycl_is_level_zero_gpu(dev) ? 2097152 : 524288;
#endif
}

// Amortize Verthash dispatch on discrete Intel GPUs without imposing that depth on shared-memory GPUs.
static unsigned verthash_intensity(const sycl::device& dev) {
  const unsigned override = parse_pow_intensity_override(16, "MOM_VERTHASH_INTENSITY");
  if (override) return override;
  if (sycl_is_level_zero_gpu(dev) && !is_integrated_gpu(dev)) {
    return 1u << 18; // 0.07% below 524K on Linux B580 while halving 150s-block stale work and WDDM dispatch depth.
  }
  return 1u << 16;
}

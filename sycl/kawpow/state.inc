class KawpowSgKernel;
#if defined(MOM_KAWPOW_INTEL_LARGE_GRF)
class KawpowSgLargeGrfKernel;
#endif

// Admit shuffles only when selected subgroup widths can hold complete 16-lane teams.
static bool kawpow_subgroup_exchange_supported(const sycl::device& device) {
  if (!device.is_gpu() || mom_sycl_portable_opencl) return false;
  try {
    if (!sycl_reqd_subgroup_16_supported(device)) return false;
    if (!mom_sycl_adaptivecpp || mom_is_cuda(device)) return true;
    // AdaptiveCpp drops the required-width attribute. Every possible native width must hold a
    // complete ProgPoW team; knowing that some wider subgroup exists does not force its selection.
    const auto sizes = device.get_info<sycl::info::device::sub_group_sizes>();
    return !sizes.empty() && std::all_of(sizes.begin(), sizes.end(), [](const size_t size) {
      return mom_subgroup_supports_team(size, KAWPOW_LANES);
    });
  } catch (...) { return false; }
}

// Choose exchange policy while retaining driver-correctness and EU-width workarounds.
static bool kawpow_default_subgroup_exchange(const sycl::device& device) {
  if (!kawpow_subgroup_exchange_supported(device)) return false;
  if (!sycl_is_level_zero_gpu(device)) return true;
  const uint32_t build = mom_driver_build(device);
  // Keep the affected NEO driver family's local-memory correctness workaround. Native Level Zero
  // EU width 8 also benefits from local-memory exchange (+4.5--5.4% in matched runs); unknown and
  // other widths retain the subgroup default. MOM_KAWPOW_EXCHANGE=sg|slm remains an override.
  return (build < 30000u || build >= 35000u) && mom_intel_eu_simd_width(device) != 8;
}

// Linux Alchemist (SIMD8 EUs, 32-byte GRFs) spills 288-352 B and stalls SLM cache reads in the
// 128-GRF SIMD16 subgroup kernel, while the SIMD8 SLM fallback pays 1,073 work-group barriers per
// thread and caps Xe-core residency via >16 KiB SLM per 256-item group. With a 256-entry GRF file,
// the 16 KiB cache-only subgroup kernel fits 4 work-groups (64 SIMD16 threads, full 256-GRF EU
// capacity) per Xe-core with zero spills. Restrict to ProgPoW 0.9.2 (progpow, progpowz) so the
// other ProgPoW variants keep their measured paths unchanged.
static bool kawpow_alchemist_progpow_large_grf([[maybe_unused]] const sycl::device& device) {
#if defined(MOM_KAWPOW_INTEL_LARGE_GRF)
  if (!kawpow_subgroup_exchange_supported(device) || !mom_is_linux_alchemist(device)) return false;
  const uint32_t build = mom_driver_build(device);
  return build < 30000u || build >= 35000u;
#else
  return false;
#endif
}

#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
// MOM_KAWPOW_FORM=<bits> (test knob, wins over the defaults and MOM_KAWPOW_ACPP_OVERLAP) sets the form of every
// program on every NVIDIA card, so one card runs and dumps another architecture's form or any other combination:
// 1 unrolled fill and lane hash, 2 guarded DAG loads, 4 cold seed and digest words, 8 evict-first DAG loads. A value
// outside 0-15 fails the search.
static std::optional<unsigned> kawpow_form_override() {
  const char* const value = std::getenv("MOM_KAWPOW_FORM");
  if (!value || !*value) return std::nullopt;
  unsigned long bits = 0;
  if (!mom_parse_env_ulong("MOM_KAWPOW_FORM", bits) || bits > 15)
    throw std::string("MOM_KAWPOW_FORM must be a number from 0 to 15");
  return static_cast<unsigned>(bits);
}

// On older NVIDIA GPUs the stock search can put mix on the stack and delay the DAG load until its first use.
// Unroll the 32-register programs and choose load scheduling and seed storage by architecture. MeowPoW's shorter
// program lost 1.6-12.3% with the guarded form and keeps the stock search. MOM_KAWPOW_ACPP_OVERLAP=0 forces stock.
static unsigned kawpow_form(const sycl::device& device, const unsigned regs) {
  if (!mom_is_cuda(device)) return 0;
  if (const std::optional<unsigned> form = kawpow_form_override()) return *form;
  const int sm = mom::nvidia::compute_capability(device);
  if (regs != KAWPOW_REGS || !mom::nvidia::kawpow_overlap_form(sm) ||
      !mom_env_flag("MOM_KAWPOW_ACPP_OVERLAP").value_or(true))
    return 0;
  return KAWPOW_FORM_UNROLL | (mom::nvidia::kawpow_guarded_dag(sm) ? KAWPOW_FORM_GUARD : 0) |
         (mom::nvidia::kawpow_overlap_cold_words(sm) ? KAWPOW_FORM_COLD : 0) |
         (mom::nvidia::kawpow_stream_dag(sm) ? KAWPOW_FORM_STREAM : 0);
}

// Stream the DAG except for a prefix sized to three quarters of L2. Compared with streaming every page,
// KawPoW gained 0.3% on RTX 4060 Ti (32 MiB L2) and was unchanged on RTX 3060 (3 MiB).
static uint32_t kawpow_l2_keep_pages(const sycl::device& device) {
  uint32_t mib = 0;
  const uint64_t bytes = mom_parse_env_u32("MOM_KAWPOW_L2_KEEP_MIB", mib)
                             ? static_cast<uint64_t>(mib) << 20
                             : device.get_info<sycl::info::device::global_mem_cache_size>() / 4 * 3;
  // Each page has 16 lane entries. The device compares their 32-bit offsets against pages * KAWPOW_LANES.
  return static_cast<uint32_t>(std::min<uint64_t>(bytes / 256, UINT32_MAX / KAWPOW_LANES));
}
#endif

// Linux CUDA uses 256 threads on compact GPUs (36-CU RTX 5060 Ti gained 5-6%) and 128 on wider GPUs (60-CU L4).
// Below SM 8.0, 128 won at every width. A V100S limited to 80/40/20 SMs ran 42.44/32.23/18.48 MH/s at 128 against
// 39.32/25.94/14.08 at 256. MeowPoW keeps its measured 256-thread groups on SM 7.0 and 8.6 regardless of width.
static unsigned kawpow_default_workgroup(const sycl::device& dev, [[maybe_unused]] const unsigned regs) {
  if (dev.is_cpu()) return 128;
#if !defined(_WIN32)
  if (!mom_is_cuda(dev)) return 256;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  const int sm = mom::nvidia::compute_capability(dev);
  if (regs == MEOWPOW_REGS && mom::nvidia::meowpow_workgroup_256(sm)) return 256;
  if (sm < 80) return 128;
#endif
  if (dev.get_info<sycl::info::device::max_compute_units>() >= 48) return 128;
#endif
  return 256;
}

struct State : EthashState<KawpowResult> {
  UsmPtr<uint8_t> input;
  uint32_t dataset_parents = 0;
  // Search work-groups for the 32-register programs and MeowPoW's 16-register program.
  unsigned workgroup, meowpow_workgroup;
  bool default_subgroup_exchange, alchemist_progpow_large_grf;

  // Prefetch the next subgroup bundle while the current period mines. AdaptiveCpp specializes at launch,
  // and portable OpenCL uses only local-memory exchange.
#if !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL)
  std::unique_ptr<MomExecutableKernelBundle> period_bundle, next_bundle;
  KawpowBundleKey period_bundle_key{}, next_bundle_key{};
  std::thread prefetch_thread;
#endif

  // MOM_LOOP_STATS launch times of the current period.
  uint64_t stats_period = UINT64_MAX, stats_launches = 0, stats_us = 0, stats_wall_start_us = 0;
  const KawpowVariant* stats_variant = nullptr;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  uint32_t l2_keep_pages = 0;
#endif

  // Bind allocations and launch policy to one device shared by all variants.
  explicit State(const std::string& dev_str)
      : EthashState(dev_str), workgroup(kawpow_workgroup(device, KAWPOW_REGS)),
        meowpow_workgroup(kawpow_workgroup(device, MEOWPOW_REGS)),
        default_subgroup_exchange(kawpow_default_subgroup_exchange(device)),
        alchemist_progpow_large_grf(kawpow_alchemist_progpow_large_grf(device)) {
    if (!mom_has_usm_shared(device)) { throw std::string("kawpow SYCL device does not support required allocations"); }
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    if (mom_is_cuda(device)) l2_keep_pages = kawpow_l2_keep_pages(device);
#endif

    if (device.is_gpu() && sycl_is_level_zero_gpu(device) && !default_subgroup_exchange &&
        !alchemist_progpow_large_grf) {
      std::fprintf(stderr, "kawpow: Intel driver build %u uses stable local-memory exchange\n",
                   mom_driver_build(device));
    }
  }

  // Join background compilation and drain kernels before releasing their state.
  ~State() {
#if !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL)
    if (prefetch_thread.joinable()) prefetch_thread.join();
#endif
    drainForCleanup("kawpow wait");
  }

  // Choose the backend search default, then apply its validated override.
  static unsigned kawpow_workgroup(const sycl::device& dev, const unsigned regs) {
    // Both exchanges use the cache; reserve the exact share[WG] and offsets[WG/16 * KAWPOW_OFFSET_SLOTS] footprint
    // so changing to the SLM fallback never inherits a workgroup that only fits the subgroup path.
    // intensity.inc admits the same override set when it sizes the batch.
    return sycl_env_workgroup(dev, "MOM_KAWPOW_WORKGROUP", {64, 128, 256, 512}, kawpow_default_workgroup(dev, regs),
                              KAWPOW_CACHE_WORDS * sizeof(uint32_t), sizeof(uint32_t),
                              KAWPOW_OFFSET_SLOTS * sizeof(uint32_t), KAWPOW_LANES);
  }

  // DAG nodes per dispatch, or 0 for one dispatch; MOM_KAWPOW_DAG_CHUNK_NODES overrides.
  static uint32_t kawpow_dag_chunk_nodes(const sycl::device& dev) {
#if defined(_WIN32)
    // Bound WDDM dispatch time for CUDA/HIP drivers.
    const uint32_t gpu_default = (mom_is_cuda(dev) || mom_is_hip(dev)) ? (1u << 18) : 0;
#else
    constexpr uint32_t gpu_default = 0;
#endif
    // Other discrete GPUs use one full-DAG dispatch unless the operator overrides this default.
    return ethash_dag_chunk_nodes(dev, "MOM_KAWPOW_DAG_CHUNK_NODES", gpu_default);
  }

  // MOM_LOOP_STATS: at the first launch of each period (or variant), print its time from entry to the end of its wait
  // beside the mean of the previous period's later launches; the difference is the flip's stall. `wall` is the time
  // from the end of the previous period's first launch to this entry: above `over` times the mean, time was lost
  // outside the launches (host work between them, a background build competing for the CPU).
  void record_launch(const uint64_t period, const KawpowVariant& variant, const uint64_t enter_us,
                     const uint64_t submit_us, const uint64_t end_us) {
    if (period == stats_period && &variant == stats_variant) {
      ++stats_launches;
      stats_us += end_us - enter_us;
      return;
    }
    if (stats_variant && stats_launches)
      std::fprintf(stderr,
                   "KAWFLIP t=%llu period=%llu first=%.1fms (to submit %.1f) previous=%.1fms over %llu wall=%.1fms\n",
                   static_cast<unsigned long long>(time(nullptr)), static_cast<unsigned long long>(period),
                   (end_us - enter_us) / 1e3, (submit_us - enter_us) / 1e3, stats_us / 1e3 / stats_launches,
                   static_cast<unsigned long long>(stats_launches), (enter_us - stats_wall_start_us) / 1e3);
    stats_period = period;
    stats_variant = &variant;
    stats_launches = stats_us = 0;
    stats_wall_start_us = end_us;
  }

  // Variants may change buffer sizes or dataset parents at the same epoch. Even when MeowPow scales
  // the sizes, the seed uses the unscaled epoch.
  void ensure_epoch(const uint32_t new_epoch, const uint64_t new_cache_bytes, const uint64_t new_dag_bytes,
                    const uint32_t new_parents, const bool should_log) {
    if (ethash_epoch_ready(*this, new_epoch, dataset_parents == new_parents, new_cache_bytes, new_dag_bytes,
                           ETHASH_HASH_BYTES, "Bad kawpow epoch", "KawPow DAG exceeds 32-bit word addressing"))
      return;

    // Invalidate the old key before an in-place rebuild can fail; it must not remain reusable.
    epoch = UINT32_MAX;
    const uint64_t elapsed_ms = rebuild_ethash_epoch(
        *this, new_cache_bytes, new_dag_bytes, new_epoch, ethash_dag_workgroup(device, "MOM_KAWPOW_DAG_WORKGROUP"),
        kawpow_dag_chunk_nodes(device), "Can't calculate kawpow light cache", "Can't allocate kawpow DAG buffers",
        "kawpow cache upload",
        new_parents == PROGPOW_DATASET_PARENTS ? generate_ethash_dag<PROGPOW_DATASET_PARENTS>
                                               : generate_ethash_dag<KAWPOW_DATASET_PARENTS>,
        [](bool, uint64_t) {});

    epoch = new_epoch;
    dataset_parents = new_parents;
    if (should_log) {
      char elapsed[32];
      mom_format_duration_ms(elapsed, sizeof(elapsed), elapsed_ms);
      std::fprintf(stderr, "KawPow DAG for epoch %u calculated (%s)\n", new_epoch, elapsed);
    }
  }

#if !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL)
  // The key holds everything the bundle bakes in. The prefetch thread calls this off the state mutex
  // with its own copy of the key.
  std::unique_ptr<MomExecutableKernelBundle> build_period_bundle(const KawpowBundleKey& key) {
    const sycl::kernel_id kernel_id =
#if defined(MOM_KAWPOW_INTEL_LARGE_GRF)
        (alchemist_progpow_large_grf && key.seal == SealMode::PROGPOW) ? sycl::get_kernel_id<KawpowSgLargeGrfKernel>() :
#endif
                                                                       sycl::get_kernel_id<KawpowSgKernel>();
    auto input = sycl::get_kernel_bundle<sycl::bundle_state::input>(queue.get_context(), {device}, {kernel_id});
    input.set_specialization_constant<kawpow_program_id>(key.program);
    input.set_specialization_constant<kawpow_dag_mod_id>(key.dag_mod);
    return std::make_unique<MomExecutableKernelBundle>(sycl::build(input));
  }

  // Reuse or await the matching executable, then prefetch the following period. A device's State is shared by every
  // ProgPoW variant, so an algorithm switch at an unchanged period must rebuild: the content key guarantees it.
  void ensure_period_bundle(const uint64_t period, const KawpowVariant& variant, const KawpowBundleKey& key,
                            const bool prefetch_next) {
    if (period_bundle && period_bundle_key == key) {
      // A mining job following a benchmark may reuse the benchmark's current bundle. Start the
      // normal next-period prefetch then, without rebuilding the current period.
      if (!prefetch_next || prefetch_thread.joinable() || next_bundle) return;
    } else {
      if (prefetch_thread.joinable()) prefetch_thread.join();
      period_bundle = next_bundle && next_bundle_key == key ? std::move(next_bundle) : build_period_bundle(key);
      period_bundle_key = key;
      next_bundle.reset();
    }

    if (!prefetch_next) return;

    next_bundle_key = make_bundle_key(period + 1, variant, key.dag_mod);
    prefetch_thread = std::thread([this, next_key = next_bundle_key] {
      try {
        next_bundle = build_period_bundle(next_key);
      } catch (...) { next_bundle.reset(); }
    });
  }
#endif
};

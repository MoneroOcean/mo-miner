static std::string gpu_tuning_entry(const std::string& dev_str, const char* const field, const unsigned value) {
  return dev_str + "*[" + field + "=" + std::to_string(value) + "]";
}

template <typename Fn> static void for_each_default_gpu(Fn&& fn) {
  for (const auto& dev_pair : str2dev) {
    if (dev_pair.first.starts_with("gpu")) fn(dev_pair.first, dev_pair.second);
  }
}

// Clamp an explicit CN batch to the supplied bound; zero/malformed input keeps the default.
static unsigned cn_gpu_env_intensity(const unsigned default_batch, const unsigned max_batch) {
  unsigned long requested = 0;
  if (!mom_parse_env_ulong("MOM_CN_GPU_INTENSITY", requested) || requested == 0) return default_batch;
  if (requested > max_batch) return max_batch;
  return static_cast<unsigned>(requested);
}

// Admit CN-capable devices and partition scratch batches, retaining backend-specific pacing hints.
static void add_gpu_cn_algo_dev(std::string& result_dev, std::string& backend_hint) {
  constexpr unsigned hip_cn_workers = 3, hip_cn_worker_per_cu = 40;
  // gfx12 takes larger workers: RX 9060 XT Linux 3 x 768 against 3 x 640 hashes (16 reported CUs) +0.8 % in two
  // brackets; other HIP targets keep the measured forty per CU.
  constexpr unsigned hip_gfx12_cn_worker_per_cu = 48;
  bool saw_intel_level_zero = false, needs_intel_opencl = false, all_intel_native_width8 = true;
  const auto eligible_device = [](const sycl::device& dev) {
    if constexpr (!mom_sycl_portable_opencl) {
      if (!mom_has_usm_shared(dev) || !mom_has_usm_device(dev) || !sycl_reqd_subgroup_16_supported(dev)) return false;
    }
    return true;
  };
  const auto intel_level_zero = [](const sycl::device& dev) {
    return sycl_is_level_zero_gpu(dev) && dev.get_info<sycl::info::device::vendor>().find("Intel") != std::string::npos;
  };
  const auto prefers_level_zero = [&](const sycl::device& dev, const unsigned compute_units) {
    // Older NEO builds and whole 64-EU slice groups prefer Level Zero. Other Intel geometry
    // requires OpenCL to avoid long-dispatch scheduler resets; no product-name table is needed.
    const uint32_t build = sycl_is_level_zero_gpu(dev) ? mom_driver_build(dev) : 0;
    return (build >= 30000u && build < 35000u) || (intel_level_zero(dev) && compute_units % 64u == 0u);
  };
  // The transport hint is shared: qualify every eligible Intel device before emitting batches.
  for_each_default_gpu([&](const std::string&, const sycl::device& dev) {
    if (!eligible_device(dev) || !intel_level_zero(dev)) return;
    const unsigned compute_units = dev.get_info<sycl::info::device::max_compute_units>();
    if (!compute_units) return;
    saw_intel_level_zero = true;
    needs_intel_opencl = needs_intel_opencl || !prefers_level_zero(dev, compute_units);
    all_intel_native_width8 = all_intel_native_width8 && mom_intel_eu_simd_width(dev) == 8;
  });
  if (saw_intel_level_zero) backend_hint = cn_gpu_intel_backend(needs_intel_opencl, all_intel_native_width8);
  const bool native_intel_batches = backend_hint == "sycl-native";
  for_each_default_gpu([&](const std::string& dev_str, const sycl::device& dev) {
    if (!eligible_device(dev)) return;
    const unsigned max_compute_units = dev.get_info<sycl::info::device::max_compute_units>();
    if (!max_compute_units) return;
    const bool prefer_intel_level_zero = prefers_level_zero(dev, max_compute_units);
    const unsigned score = pow_device_score(pow_device_profile(dev));
    const unsigned hip_worker_per_cu =
        mom_is_hip(dev) && amd_gfx12_int8_wmma_supported(dev) ? hip_gfx12_cn_worker_per_cu : hip_cn_worker_per_cu;
    unsigned batch_multiplier = score >= 5 ? 8 : (score >= 3 ? 6 : 4);
    if (mom_is_cuda(dev)) {
      // NVIDIA: the FP recurrence needs far more in-flight hashes than the Intel heuristic to fill the SMs. An L4
      // (sm_89) sweep plateaued near compute_units*64; the RTX 5060 Ti (sm_120, 36 SMs) still gains to 128:
      // 2304 / 3456 / 4608 hashes measured 3.55 / 3.60 / 3.63 KH/s. MOM_CN_GPU_INTENSITY still overrides this.
      batch_multiplier = 128;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      // The pre-sm80 SSCP path peaks at 40 hashes/SM (V100S: 2.89 vs 2.27 KH/s at 64).
      batch_multiplier = 40;
#endif
    }
    if (mom_is_hip(dev)) {
      // HIP reaches its broad knee through independent queues: three workers of forty hashes per reported CU on
      // both operating systems (RX 9060 XT Windows 3.24 KH/s against 2.73 for one worker of ninety-six). On Windows
      // both shapes occasionally stop reporting (one of nine one-worker and one of six three-worker benchmark runs),
      // so the single worker did not avoid that. Scale both dimensions from execution geometry so the rule extends
      // to unlisted devices rather than a product ID.
      batch_multiplier = hip_cn_workers * hip_worker_per_cu;
    }
    if (prefer_intel_level_zero) {
      const uint64_t global_mem = dev.get_info<sycl::info::device::global_mem_size>();
      const uint64_t max_alloc = dev.get_info<sycl::info::device::max_mem_alloc_size>();
      // Matched native width-8 runs favor eight hashes/EU; wider and unknown widths retain three.
      const bool native_width8 = native_intel_batches && intel_level_zero(dev);
      const unsigned default_batch =
          cn_gpu_intel_level_zero_batch(max_compute_units, native_width8, global_mem, max_alloc);
      const unsigned requested_batch = cn_gpu_env_intensity(default_batch, std::numeric_limits<unsigned>::max());
      const unsigned best_batch =
          cn_gpu_intel_level_zero_batch(max_compute_units, native_width8, global_mem, max_alloc, requested_batch);
      if (best_batch) add_result_dev(result_dev, gpu_tuning_entry(dev_str, "intensity", best_batch));
      return;
    }
    // Keep each allocation batch a multiple of eight hashes.
    const unsigned max_alloc_batch =
        (dev.get_info<sycl::info::device::max_mem_alloc_size>() / cn_gpu_scratchpad_bytes) & 0xFFFFFFF8;
    const unsigned max_batch = dev.get_info<sycl::info::device::global_mem_size>() / cn_gpu_scratchpad_bytes;
    // HIP's long recurrence scales through independent queues/processes, not a single deeper queue. Keep the platform's
    // geometry-scaled worker count inside the total heuristic; an allocation-only split collapses it to one worker.
    const unsigned transport_batch =
        mom_is_hip(dev) ? std::max(8u, max_compute_units * hip_worker_per_cu) : max_alloc_batch;
    const unsigned max_thread_batch = std::min(std::min(max_alloc_batch, transport_batch), max_batch);
    // A default batch leaves a quarter of device memory free (an 8 GB card with many SMs would otherwise claim all of
    // it), in whole AES groups; an explicit MOM_CN_GPU_INTENSITY may still use up to max_batch.
    const unsigned default_batch =
        std::min(max_compute_units * batch_multiplier, cn_gpu_whole_aes_groups(max_batch / 4 * 3));
    const unsigned best_batch = cn_gpu_env_intensity(default_batch, max_batch);
    if (!max_thread_batch) return;
    unsigned used_batch = 0;
    while (used_batch < best_batch) {
      const unsigned current_batch = std::min(best_batch - used_batch, max_thread_batch);
      add_result_dev(result_dev, gpu_tuning_entry(dev_str, "intensity", current_batch));
      used_batch += current_batch;
    }
  });
}

// Advertise full C29 solves only when fixed arenas and the largest workgroup fit.
static void add_gpu_c29_algo_dev(std::string& result_dev) {
  for_each_default_gpu([&](const std::string& dev_str, const sycl::device& dev) {
    // The fixed C29 arenas, 1024-work-item stages, and largest trim counter all have to fit.
    if (!pow_has_dataset_memory(dev, 4 * GiB, 8 * GiB) || !sycl_workgroup_fits(dev, 1024) ||
        !sycl_local_memory_fits(dev, 32 * KiB))
      return;
    add_result_dev(result_dev, dev_str + "*[seed_workgroup=" + std::to_string(c29_seed_local_size()) +
                                   ";seed_blocks=" + std::to_string(c29_seed_blocks_per_item()) + "]");
  });
}

// USM allocation kinds an algorithm implementation requires from the device.
enum class GpuUsm { none, shared, device, both };

#if defined(MOM_SYCL_HAS_HIP)
constexpr uint64_t c30_minimum_local_memory = 64 * KiB;
#else
constexpr uint64_t c30_minimum_local_memory = 32 * KiB;
#endif

// Check the allocation model required by the selected implementation, not just GPU vendor.
static bool gpu_usm_supported(const sycl::device& dev, const GpuUsm required) {
  switch (required) {
  case GpuUsm::none: return true;
  case GpuUsm::shared: return mom_has_usm_shared(dev);
  case GpuUsm::device: return mom_has_usm_device(dev);
  case GpuUsm::both: return mom_has_usm_shared(dev) && mom_has_usm_device(dev);
  }
  return false;
}

// Apply shared dataset/launch admission, then expose the algorithm's own primary tuning dimension.
// Secondary launch controls stay algorithm-specific and are overridden in the same tuning model.
static void add_gpu_dataset_algo_dev(std::string& result_dev, const uint64_t dataset_bytes,
                                     const uint64_t min_global_mem, unsigned (*intensity)(const sycl::device&),
                                     const char* const field, const GpuUsm required_usm = GpuUsm::both,
                                     const unsigned minimum_workgroup = 0, const uint64_t minimum_local_memory = 0,
                                     const bool requires_subgroup_16 = false, const bool emit_tuning = true) {
  for_each_default_gpu([&](const std::string& dev_str, const sycl::device& dev) {
    if (!pow_has_dataset_memory(dev, dataset_bytes, min_global_mem) || !gpu_usm_supported(dev, required_usm) ||
        (minimum_workgroup && !sycl_workgroup_fits(dev, minimum_workgroup)) ||
        !sycl_local_memory_fits(dev, minimum_local_memory) ||
        (requires_subgroup_16 && !sycl_reqd_subgroup_16_supported(dev)))
      return;
    const unsigned value = intensity(dev);
    if (!value) return;
    add_result_dev(result_dev, emit_tuning ? gpu_tuning_entry(dev_str, field, value) : dev_str);
  });
}

// Expose the complete Pearl shape so benchmarking and mining use the same memory-safe profile.
static void add_gpu_pearlhash_algo_dev(std::string& result_dev) {
  for_each_default_gpu([&](const std::string& dev_str, const sycl::device& dev) {
    if (!pow_has_dataset_memory(dev, 512 * MiB, 2 * GiB) || !gpu_usm_supported(dev, GpuUsm::both) ||
        !sycl_workgroup_fits(dev, 256))
      return;
    const auto profile = pearlhash_profile(dev);
    if (!profile.m) return;
    add_result_dev(result_dev, dev_str + "*[m=" + std::to_string(profile.m) + ";n=" + std::to_string(profile.n) +
                                   ";k=" + std::to_string(profile.k) + ";rank=" + std::to_string(profile.rank) + "]");
  });
}

// Resolve a filtered public device name; never silently substitute another device after failure.
sycl::device get_dev(const std::string& dev_str) {
  if (str2dev.empty()) update_str2dev();
  const auto device = str2dev.find(dev_str);
  if (device == str2dev.end()) {
    throw std::string("Unknown compute platform " + dev_str + ". Available compute platforms: " + available_dev_str());
  }
  return device->second;
}

// Arc A770 (Alchemist, Linux): C30, ZHash and C29 run faster with the 256-entry register file (1.42 -> 1.64 g/s, 63.9
// -> 66.4 Sol/s and a median of 4.87 -> 5.17 g/s in alternating runs). A worker process serves one algorithm and none
// of these algorithms' images carries build options of its own, so the process-wide program option acts as a per-kernel
// property would. Etchash showed no gain beyond that card's run-to-run spread; Octopus, FishHash and NexaPoW lose 5-15%
// with it; BMG-G21 loses on ZHash and C29 and gains about 1% on C30. None of those is routed here. An explicit
// SYCL_PROGRAM_COMPILE_OPTIONS wins.
static const char* alchemist_large_grf_options(const sycl::device& device) {
  return mom_is_linux_alchemist(device) && !std::getenv("SYCL_PROGRAM_COMPILE_OPTIONS") ? "-ze-opt-large-register-file"
                                                                                        : nullptr;
}

// RTX 50 (SM 12.0): the ProgPoW source-JIT search kernel takes 56 registers, so an SM holds four 256-thread groups
// (32 of 48 warps) although its shared memory fits five 16 KiB DAG caches. A 48-register cap admits the fifth group
// (40 warps) without spills, so more DAG pages are in flight: RTX 5060 Ti KawPoW 26.01 -> 26.04 MH/s, MeowPoW 26.05
// -> 26.08. Tighter caps (40 registers with 512-thread groups for 48 warps) spill and lose, and an explicit
// --maxrregcount=255 is no neutral setting (KawPoW 21.6 MH/s). MOM_KAWPOW_COMPILE_OPTIONS replaces the default (empty:
// no option at all) and an explicit SYCL_PROGRAM_COMPILE_OPTIONS wins.
static const char* progpow_compile_options(const sycl::device& device) {
  if (const char* const options = std::getenv("MOM_KAWPOW_COMPILE_OPTIONS")) return options;
#if defined(MOM_SYCL_HAS_CUDA)
  if (mom::nvidia::compute_capability(device) == 120 && !std::getenv("SYCL_PROGRAM_COMPILE_OPTIONS"))
    return "--maxrregcount=48";
#else
  (void)device;
#endif
  return nullptr;
}

// HooHash's register cap by architecture (nvidia-features.h). An explicit SYCL_PROGRAM_COMPILE_OPTIONS wins, and
// the AdaptiveCpp worker passes the driver no options.
static const char* hoohash_compile_options(const sycl::device& device) {
#if defined(MOM_SYCL_HAS_CUDA)
  if (!std::getenv("SYCL_PROGRAM_COMPILE_OPTIONS"))
    return mom::nvidia::hoohash_tuning(mom::nvidia::compute_capability(device)).jit_options;
#else
  (void)device;
#endif
  return nullptr;
}

// Publish the program build options of the algorithm a worker is about to run. DPC++ reads them
// once, at the process's first program build, so the worker's first job decides. The native core
// calls this on the loop thread before the compute thread starts; compute threads never write the
// environment. A device the job cannot use is left for the job itself to report.
void sycl_set_compile_options(const std::string& algo, const std::string& dev_str) {
  try {
    const char* options = nullptr;
    // Keep default JIT flags unset for these overrides. Process-wide -O3 can break ESIMD images.
    switch (sycl_compile_options_for(algo)) {
    case SyclCompileOptions::etchash: options = std::getenv("MOM_ETCHASH_COMPILE_OPTIONS"); break;
    case SyclCompileOptions::progpow: options = progpow_compile_options(get_dev(dev_str)); break;
    case SyclCompileOptions::autolykos2: options = std::getenv("MOM_AUTOLYKOS2_COMPILE_OPTIONS"); break;
    case SyclCompileOptions::cnGpu: options = cn_gpu_compile_options(get_dev(dev_str)); break;
    case SyclCompileOptions::alchemistLargeGrf: options = alchemist_large_grf_options(get_dev(dev_str)); break;
    case SyclCompileOptions::hoohash: options = hoohash_compile_options(get_dev(dev_str)); break;
    case SyclCompileOptions::none: return;
    }
    mom_set_compile_options_env(options);
  } catch (...) {}
}

// Append resource-based defaults for the same families the worker can dispatch. They are
// starting heuristics; measured tuning is applied later by the controller.
void algo_params(const std::map<std::string, DEV>& gpu_algos, std::map<std::string, std::string>& result) {
  if (!gpu_algos.empty() && str2dev.empty()) update_str2dev(true);
  for (const auto& [algo, dev] : gpu_algos) {
    std::string result_dev;
    // Dataset bytes (largest single allocation) and minimum global memory per GPU algo.
    if (dev == DEV::CN_GPU) {
      std::string backend_hint;
      add_gpu_cn_algo_dev(result_dev, backend_hint);
      if (!backend_hint.empty()) result["@backend:" + algo] = backend_hint;
    } else if (dev == DEV::C29_GPU || dev == DEV::C30_GPU) {
      if (dev == DEV::C30_GPU)
        add_gpu_dataset_algo_dev(result_dev, 6240 * MiB, 11 * GiB, [](const sycl::device&) { return 1u; }, "intensity",
                                 GpuUsm::both, 512, c30_minimum_local_memory);
      else add_gpu_c29_algo_dev(result_dev);
    } else if (dev == DEV::PROGPOW_GPU)
      // KawPoW's DAG is 5.6 GiB at epoch 590 (December 2026) and grows 8 MiB per five-day epoch, so it needs more than
      // a 6 GB card reports. The 5 GiB allowance for the other variants is a discovery estimate. FiroPoW's
      // benchmark DAG already exceeds it, and live MeowPoW can require over 10 GiB.
      add_gpu_dataset_algo_dev(result_dev, algo == "kawpow" ? 5888 * MiB : 5 * GiB, 6 * GiB,
                               algo == "firopow" ? firopow_intensity : kawpow_intensity, "intensity", GpuUsm::shared,
                               64, 20 * KiB, true);
    else if (dev == DEV::ETHASH_FAMILY_GPU) {
      // Octopus's DAG is 4 GiB + 16 MiB per 2^19-block epoch: 8.5 GiB at epoch 290 (the bench height 152521905,
      // December 2026). A card that cannot hold it runs the light-cache route, of which an RTX 2060 6 GB could not
      // finish one ten-second sample; offer the algorithm only where the DAG fits, with a few months of growth.
      if (algo == "octopus")
        add_gpu_dataset_algo_dev(result_dev, 8960 * MiB, 6 * GiB, octopus_intensity, "intensity", GpuUsm::both, 128);
      else
        add_gpu_dataset_algo_dev(result_dev, 4300 * MiB, 5 * GiB, etchash_intensity, "intensity", GpuUsm::both, 128,
                                 9 * KiB, true);
    } else if (dev == DEV::AUTOLYKOS2_GPU)
      add_gpu_dataset_algo_dev(result_dev, 1 * GiB, 3 * GiB, autolykos2_intensity, "intensity",
                               mom_sycl_portable_opencl ? GpuUsm::none : GpuUsm::both, 32);
    else if (dev == DEV::PEARLHASH_GPU) add_gpu_pearlhash_algo_dev(result_dev);
    else if (dev == DEV::FISHHASH_GPU || dev == DEV::KARLSENHASHV2_GPU) {
      // Both share the DAG and can use the 128-lane scalar kernel when cooperative search is unavailable.
      add_gpu_dataset_algo_dev(result_dev, 4608 * MiB, 6 * GiB,
                               dev == DEV::FISHHASH_GPU ? fishhash_intensity<true> : karlsenhashv2_intensity,
                               "intensity", GpuUsm::both, 128);
    } else if (dev == DEV::MISC_GPU) {
      // These algorithms return a zero intensity when their device requirements are unmet.
      unsigned (*intensity)(const sycl::device&) = nullptr;
      if (algo == "hoohash") intensity = hoohash_intensity;
      else if (algo == "walahash") intensity = walahash_intensity;
      else if (algo == "xelishashv3") intensity = xelishashv3_intensity;
      else if (algo == "nexapow") intensity = nexapow_intensity;
      if (intensity)
        for_each_default_gpu([&](const std::string& dev_str, const sycl::device& dev) {
          if (const unsigned value = intensity(dev))
            add_result_dev(result_dev, gpu_tuning_entry(dev_str, "intensity", value));
        });
    } else if (dev == DEV::VERTHASH_GPU)
      add_gpu_dataset_algo_dev(result_dev, 1224 * MiB, 2 * GiB, verthash_intensity, "intensity", GpuUsm::both, 64,
                               8 * KiB);
    else if (dev == DEV::ZCASH_EQUIHASH_GPU) {
      // These solvers' admissions reuse the session layouts' local-memory requirement.
      if (algo == "equihash192_7")
        add_gpu_dataset_algo_dev(result_dev, 1152 * MiB, 8 * GiB, mom_equihash192_7::equihash192_7_intensity,
                                 "intensity", GpuUsm::device, 1024);
      else if (algo == "zhash")
        add_gpu_dataset_algo_dev(result_dev, 906 * MiB, 4 * GiB, mom_zhash::zhash_intensity, "intensity",
                                 GpuUsm::device, 1024);
      else {
        // Validate that the solver has usable capacity, but let each workload process derive its
        // own aligned slot count. A discovery process may see a different allocation limit.
        add_gpu_dataset_algo_dev(result_dev, 1856 * MiB, 8 * GiB, mom_zelhash::zelhash_slot_capacity, "slots",
                                 GpuUsm::both, 1024, 0, true, false);
      }
    } else if (dev == DEV::BEAMHASH3_GPU) {
      // The reported workgroup and solver share one device/compiler heuristic, including its
      // local-memory admission (0 skips the device).
      add_gpu_dataset_algo_dev(result_dev, 3000 * MiB, 8 * GiB, mom_beamhash3::beamhash3_workgroup, "workgroup",
                               GpuUsm::both, 128);
    }
    if (!result_dev.empty()) add_result_dev(result[algo], result_dev);
  }
}

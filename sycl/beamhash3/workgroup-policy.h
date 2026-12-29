// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

// Keep arena selection consistent with compiled backend kernels and the compact-layout opt-out.
inline bool beam_compact_enabled(const sycl::device& device) {
#if defined(MOM_SYCL_PORTABLE_OPENCL)
  // The portable worker does not compile the compact kernels, so its arena selection must also
  // remain on the full solver. Otherwise it allocates compact-only state and enters the full path.
  (void)device;
  return false;
#else
  if (!mom_is_cuda(device) && !mom_is_hip(device) && !sycl_is_level_zero_gpu(device)) return false;
  // gpu-tuning.js layout writes MOM_BEAMHASH3_COMPACT; compact is the default where compiled.
  return mom_env_flag("MOM_BEAMHASH3_COMPACT").value_or(true);
#endif
}

#ifndef MOM_BEAMHASH3_COMPACT_ONLY
// A gpu-tuning.js workgroup override: any width from 16 up to `cap` replaces `fallback` when it still
// fits the kernel's per-item local memory.
inline unsigned beam_env_workgroup(const sycl::device& device, const char* const name, const unsigned fallback,
                                   const unsigned cap, const size_t per_item_local) {
  unsigned long parsed = 0;
  if (!mom_parse_env_ulong(name, parsed) || parsed < 16) return fallback;
  const unsigned override = static_cast<unsigned>(std::min<unsigned long>(parsed, cap));
  return sycl_workgroup_fits(device, override, 0, per_item_local) ? override : fallback;
}

// Choose a supported launch width bounded by fixed collision and per-item scatter local-memory costs.
// Discovery and the solver share this admission: 0 means the device cannot host either kernel.
unsigned beamhash3_workgroup(const sycl::device& device) {
  const bool compact = beam_compact_enabled(device);
  const size_t fixed_local = compact ? COMPACT_COLLISION_LOCAL_BYTES : GENERIC_COLLISION_LOCAL_BYTES;
  const size_t per_item_local = compact ? COMPACT_SEED_LOCAL_BYTES_PER_ITEM : GENERIC_SCATTER_LOCAL_BYTES_PER_ITEM;
  // 128 is the smallest width in both candidate lists below, so they cannot run out of choices.
  if (!sycl_local_memory_fits(device, fixed_local) || !sycl_workgroup_fits(device, 128, 0, per_item_local)) return 0;

  if (compact) {
    unsigned preferred = (mom_is_hip(device) || sycl_is_level_zero_gpu(device)) ? 512 : 256;
#if defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    // On V100, 128 lanes gave 24.84 Sol/s against 24.18 at 256 and 24.50 at 512 in matched runs. Pascal SM 6.1 gains
    // too (GTX 1070 10.40 -> 10.61, GTX 1080 Ti +3.3%); the RTX 2080 Ti (SM 7.5) lost 4.2% at 128.
    const int sm = mom::nvidia::compute_capability(device);
    if (sm == 70 || sm == 61) preferred = 128;
#endif
    // gpu-tuning.js compact_workgroup (or workgroup).
    return beam_env_workgroup(device, "MOM_BEAMHASH3_COMPACT_WG",
                              sycl_default_workgroup(device, {128, 256, 512}, preferred, 0, per_item_local), 512,
                              per_item_local);
  }

  // With SLM-staged collision keys, a larger WG hides the wide-record latency. Packed/fused whole-
  // solve A/Bs on Arc B580 repeated at 11.94 H/s for WG1024 versus 11.39--11.40 for WG640 (+4.8%).
  // On RTX 5060 Ti, DPC++ CUDA's 150-solve stage mean improves 172.7 -> 161.8 ms at WG768, while
  // AdaptiveCpp peaks at WG640 (151.6 ms); HIP remains flat around its WG640 default.
  unsigned preferred = sycl_is_level_zero_gpu(device) ? 1024 : 640;
#if !defined(MOM_SYCL_ADAPTIVECPP)
  if (mom_is_cuda(device)) preferred = 768;
#endif
  // gpu-tuning.js workgroup.
  return beam_env_workgroup(
      device, "MOM_BEAMHASH3_WORKGROUP",
      sycl_default_workgroup(device, {128, 256, 384, 512, 640, 768, 1024}, preferred, 0, per_item_local), 1024,
      per_item_local);
}
#endif

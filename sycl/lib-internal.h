// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

#pragma once

// Common implementation header for the workers and their .inc files. Keep the
// standard dependencies shared by those fragments here. Include backend SDKs,
// algorithm-specific dependencies and test-only headers at their use sites.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(__linux__)
#include <sys/prctl.h>
#endif

#include "device-state.h"
#include "lib.h"
#include "siphash.h"
#include "workgroup-limits.h"

// Keep the build-system define at this boundary. Algorithm code should prefer this compile-time
// policy value and `if constexpr` over scattering preprocessor branches through kernels.
#if defined(MOM_SYCL_PORTABLE_OPENCL)
inline constexpr bool mom_sycl_portable_opencl = true;
#else
inline constexpr bool mom_sycl_portable_opencl = false;
#endif

#if defined(MOM_SYCL_ADAPTIVECPP)
inline constexpr bool mom_sycl_adaptivecpp = true;
#else
inline constexpr bool mom_sycl_adaptivecpp = false;
#endif

inline constexpr uint64_t KiB = 1024ULL;
inline constexpr uint64_t MiB = 1024ULL * KiB;
inline constexpr uint64_t GiB = 1024ULL * MiB;

// This is an unchecked promise that every accessor and USM kernel argument addresses non-overlapping storage for the
// kernel lifetime. Apply it only after tracing the complete allocation and call-site provenance.
#if __has_cpp_attribute(intel::kernel_args_restrict)
#define MOM_SYCL_KERNEL_ARGS_RESTRICT [[intel::kernel_args_restrict]]
#else
#define MOM_SYCL_KERNEL_ARGS_RESTRICT
#endif

// Device storage used by the standards-only OpenCL profile. Native compiler artifacts retain USM pointers and their
// measured hot paths; the portable artifact specializes the same kernel source with buffer accessors because OpenCL
// implementations are not required to expose Intel's USM extension. Algorithms opt in one allocation at a time by
// asking for a device_view() inside the existing queue submission. This keeps allocation policy at compile time and
// adds no native hot- kernel branch.
template <typename T> class MomBufferAllocation {
  std::unique_ptr<sycl::buffer<T, 1>> buffer_;
  size_t count_ = 0;

public:
  MomBufferAllocation() = default;
  MomBufferAllocation(const MomBufferAllocation&) = delete;
  MomBufferAllocation& operator=(const MomBufferAllocation&) = delete;

  // Reuse sufficient capacity; growth replaces storage only after the caller retires its work.
  void allocate(const size_t count) {
    if (!count) throw std::string("SYCL buffer allocation size must be nonzero");
    if (count_ >= count) return;
    release();
    buffer_ = std::make_unique<sycl::buffer<T, 1>>(sycl::range<1>{count});
    count_ = count;
  }

  void release() {
    buffer_.reset();
    count_ = 0;
  }

  size_t capacity() const noexcept { return count_; }

  template <sycl::access_mode Mode> auto device_view(sycl::handler& handler) {
    if (!buffer_) throw std::string("SYCL buffer is not allocated");
    return sycl::accessor<T, 1, Mode, sycl::target::device>{*buffer_, handler};
  }

  // Enqueue an upload; source storage must outlive the returned event, including error unwind.
  sycl::event write(sycl::queue& queue, const T* const source, const size_t count) {
    if (!buffer_ || count > count_ || (!source && count)) throw std::string("Invalid SYCL buffer write");
    return queue.submit([&](sycl::handler& handler) {
      auto view = sycl::accessor<T, 1, sycl::access_mode::write, sycl::target::device>{*buffer_, handler,
                                                                                       sycl::range<1>{count}};
      handler.copy(source, view);
    });
  }

  sycl::event fill(sycl::queue& queue, const T& value) {
    if (!buffer_) throw std::string("SYCL buffer is not allocated");
    return queue.submit([&](sycl::handler& handler) {
      auto view = device_view<sycl::access_mode::write>(handler);
      handler.fill(view, value);
    });
  }

  // A host accessor waits for pending buffer users before exposing completed values.
  void read(T* const destination, const size_t count) {
    if (!buffer_ || count > count_ || (!destination && count)) throw std::string("Invalid SYCL buffer read");
    sycl::host_accessor view{*buffer_, sycl::read_only};
    std::copy_n(view.begin(), count, destination);
  }
};

// DPC++ and AdaptiveCpp share these helpers. Keep device-compilation guards (such as __NVPTX__), host build
// capabilities (MOM_SYCL_HAS_CUDA / MOM_SYCL_HAS_HIP), and runtime device checks (mom_is_cuda / mom_is_hip) distinct: a
// multi-backend build's capabilities do not identify the device selected for a particular job.

// The cooperative ProgPoW / Ethash / cn-gpu kernels run on 16-wide sub-groups on Intel GPUs, requested via
// reqd_sub_group_size(16). NVIDIA warps are fixed at 32 lanes (no 16-wide sub-group), so the nvptx device pass drops
// the attribute and lets the native 32-wide warp stand; those kernels address each cooperative team relative to its
// base lane within the sub-group, correct at both 16 and 32 lanes. Gating on the per-pass __NVPTX__ (not a build macro)
// lets the combined build emit sg16 in its spir64 image and no requirement in its nvptx image, so each device loads the
// image that fits it.
#if defined(__NVPTX__) || defined(MOM_SYCL_ADAPTIVECPP) || defined(MOM_SYCL_PORTABLE_OPENCL)
#define MOM_REQD_SG(width)
#else
#define MOM_REQD_SG(width) [[sycl::reqd_sub_group_size(width)]]
#endif
#define MOM_REQD_SG_16 MOM_REQD_SG(16)

#if !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL)
using MomExecutableKernelBundle = sycl::kernel_bundle<sycl::bundle_state::executable>;
#endif

// Thin wrappers kept for call-site readability. Clang's rotate builtins are available in every
// compiler used here and lower to the native funnel-shift/rotate instruction. The portable profile
// deliberately keeps its volatile expression so the SPIR-V translator cannot recreate llvm.fshl.
template <typename T> inline T mom_rotate(const T x, const T n) {
  if constexpr (mom_sycl_portable_opencl) {
    constexpr T bits = sizeof(T) * 8;
    const T shift = n & (bits - 1);
    // A volatile intermediate prevents LLVM from recreating llvm.fshl, which is not part of the
    // portable OpenCL SPIR-V environment and is left unresolved by some DPC++ translator paths.
    volatile T left = static_cast<T>(x << shift);
    return shift ? static_cast<T>(left | (x >> (bits - shift))) : x;
  } else if constexpr (sizeof(T) == sizeof(uint32_t))
    return static_cast<T>(__builtin_rotateleft32(static_cast<uint32_t>(x), static_cast<uint32_t>(n)));
  else return static_cast<T>(__builtin_rotateleft64(static_cast<uint64_t>(x), static_cast<uint64_t>(n)));
}
using DeviceSipHash = mom::SipHash<mom_rotate<uint64_t>>;

template <typename T> inline T mom_bitselect(const T a, const T b, const T c) { return (a & ~c) | (b & c); }

// offset is in units of N elements (matching the SYCL vec load/store contract).
template <typename VecT, typename T> inline void mom_vec_load(VecT& v, const size_t offset, const T* const p) {
  if constexpr (mom_sycl_adaptivecpp)
    for (size_t i = 0; i < v.size(); ++i) { v[i] = p[offset * v.size() + i]; }
  else v.load(offset, p);
}

// Mirror mom_vec_load's vector-sized offset on runtimes without compatible vec::store support.
template <typename VecT, typename T> inline void mom_vec_store(const VecT& v, const size_t offset, T* const p) {
  if constexpr (mom_sycl_adaptivecpp)
    for (size_t i = 0; i < v.size(); ++i) { p[offset * v.size() + i] = v[i]; }
  else v.store(offset, p);
}

// Publish an algorithm's DPC++ program build options. DPC++ reads SYCL_PROGRAM_COMPILE_OPTIONS once, at the process's
// first program build, and an empty value would override every image's own options (large GRF, ESIMD), so an empty
// request leaves the variable alone. Call only from sycl_set_compile_options() on the worker's loop thread before its
// compute thread exists: setenv may reallocate the environment under concurrent readers.
inline void mom_set_compile_options_env(const char* const value) {
  if (!value || !*value) return;
  const char* const current = std::getenv("SYCL_PROGRAM_COMPILE_OPTIONS");
  if (current && std::strcmp(current, value) == 0) return;
#ifdef _WIN32
  _putenv_s("SYCL_PROGRAM_COMPILE_OPTIONS", value);
#else
  setenv("SYCL_PROGRAM_COMPILE_OPTIONS", value, 1);
#endif
}

// True while the worker runs a test or benchmark (sycl_set_strict_device_checks() in lib.h).
bool mom_strict_device_checks();

// Parse a base-10 unsigned long, requiring the variable to be present, non-empty, and fully numeric.
inline bool mom_parse_env_ulong(const char* const name, unsigned long& out) {
  const char* const value = std::getenv(name);
  if (!value || !*value) return false;
  unsigned long parsed = 0;
  for (const char* cursor = value; *cursor; ++cursor) {
    if (*cursor < '0' || *cursor > '9') return false;
    const unsigned long digit = static_cast<unsigned long>(*cursor - '0');
    if (parsed > (std::numeric_limits<unsigned long>::max() - digit) / 10) return false;
    parsed = parsed * 10 + digit;
  }
  out = parsed;
  return true;
}

// Keep the caller's fallback intact if the decimal override does not fit the device's u32 range.
inline bool mom_parse_env_u32(const char* name, uint32_t& out) {
  unsigned long parsed = 0;
  if (!mom_parse_env_ulong(name, parsed) || parsed > std::numeric_limits<uint32_t>::max()) return false;
  out = static_cast<uint32_t>(parsed);
  return true;
}

// The device memory an algorithm plans its tables and batches for: global_mem_size, or less when the diagnostic `env`
// gives MiB, so that a large card takes a smaller card's choices.
inline uint64_t mom_planned_memory(const sycl::device& dev, const char* const env) {
  const uint64_t memory = dev.get_info<sycl::info::device::global_mem_size>();
  uint32_t mib = 0;
  return mom_parse_env_u32(env, mib) && mib ? std::min(memory, uint64_t{mib} << 20) : memory;
}

// The single parser for on/off MOM_* switches; the controller writes "1" or "0". Unset or empty yields nullopt so the
// caller keeps its own default; "0", "false" and "off" turn the switch off and any other value turns it on.
inline std::optional<bool> mom_env_flag(const char* const name) {
  const char* const value = std::getenv(name);
  if (!value || !*value) return std::nullopt;
  return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 && std::strcmp(value, "off") != 0;
}

// Optional Intel geometry for host-side performance policy, not a requested subgroup size.
// Unavailable/failed queries retain each caller's existing unknown-device default.
inline unsigned mom_intel_eu_simd_width(const sycl::device& device) {
#if !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_SYCL_PORTABLE_OPENCL)
  try {
    if (device.is_gpu() && device.get_info<sycl::info::device::vendor>().find("Intel") != std::string::npos &&
        device.has(sycl::aspect::ext_intel_gpu_eu_simd_width))
      return device.get_info<sycl::ext::intel::info::device::gpu_eu_simd_width>();
  } catch (const sycl::exception&) {
    // Optional performance information must not make an otherwise usable device fail.
  }
#else
  (void)device;
#endif
  return 0;
}

// Intel GPUs count EUs as compute units, several to an Xe core (sub-slice); 1 when unknown or not Intel.
// Unlike the SIMD width, Intel's OpenCL runtime answers this too (cl_intel_device_attribute_query), and the portable
// worker is the only one integrated GPUs get.
inline unsigned mom_intel_eus_per_core(const sycl::device& device) {
#if !defined(MOM_SYCL_ADAPTIVECPP)
  try {
    if (device.is_gpu() && device.get_info<sycl::info::device::vendor>().find("Intel") != std::string::npos &&
        device.has(sycl::aspect::ext_intel_gpu_eu_count_per_subslice))
      return std::max(1u, device.get_info<sycl::ext::intel::info::device::gpu_eu_count_per_subslice>());
  } catch (const sycl::exception&) {
    // Optional performance information must not make an otherwise usable device fail.
  }
#else
  (void)device;
#endif
  return 1;
}

inline bool sycl_is_level_zero_gpu(const sycl::device& device) {
  return device.is_gpu() &&
         device.get_platform().get_info<sycl::info::platform::name>().find("Level-Zero") != std::string::npos;
}

inline bool sycl_supports_subgroup_size(const sycl::device& device, unsigned width) {
  const auto sizes = device.get_info<sycl::info::device::sub_group_sizes>();
  return std::find(sizes.begin(), sizes.end(), width) != sizes.end();
}

// Arc B580 class (Battlemage G21) on the oneAPI worker. Its tuning is measured on Linux and Windows.
inline bool mom_is_bmg_g21([[maybe_unused]] const sycl::device& device) {
#if defined(PEARLHASH_ESIMD) && defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
  namespace exp = sycl::ext::oneapi::experimental;
  try {
    return sycl_is_level_zero_gpu(device) &&
           device.get_info<exp::info::device::architecture>() == exp::architecture::intel_gpu_bmg_g21;
  } catch (const sycl::exception&) {
    // Older drivers can lack architecture information.
  }
#endif
  return false;
}

// Any Battlemage card on the oneAPI worker: the G21 die above or G31. For choices that follow from the cards' memory
// system (cache-set aliasing, shared cache lines) and not from rates measured on the one die. Lunar Lake shares the
// Xe2 cores but not the memory system and stays out.
inline bool mom_is_bmg([[maybe_unused]] const sycl::device& device) {
#if defined(PEARLHASH_ESIMD) && defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
  namespace exp = sycl::ext::oneapi::experimental;
  try {
    return mom_is_bmg_g21(device) ||
           (sycl_is_level_zero_gpu(device) &&
            device.get_info<exp::info::device::architecture>() == exp::architecture::intel_gpu_bmg_g31);
  } catch (const sycl::exception&) {
    // Older drivers can lack architecture information.
  }
#endif
  return false;
}

// Linux Alchemist uses SIMD8 EUs and lacks native FP64.
inline bool mom_is_linux_alchemist(const sycl::device& device, bool allow_emulated_fp64 = false) {
#if defined(__linux__) && defined(PEARLHASH_ESIMD) && !defined(MOM_SYCL_ADAPTIVECPP)
  return sycl_is_level_zero_gpu(device) && device.has(sycl::aspect::ext_intel_matrix) &&
         (allow_emulated_fp64 || !device.has(sycl::aspect::fp64)) && mom_intel_eu_simd_width(device) == 8 &&
         sycl_supports_subgroup_size(device, 8);
#else
  (void)device;
  (void)allow_emulated_fp64;
  return false;
#endif
}

// Linux Alchemist keeps one half-batch (2^18 items, ~16.5 ms) queued ahead so per-batch host turnaround
// (~0.4 ms) overlaps with GPU execution while keeping live job latency at ~33 ms. MOM_KARLSEN_QUEUE_HALVES=0
// disables it for A/B comparison or diagnostics.
inline bool mom_karlsen_queue_halves(const sycl::device& device) {
  return mom_env_flag("MOM_KARLSEN_QUEUE_HALVES").value_or(true) && mom_is_linux_alchemist(device) &&
         device.has(sycl::aspect::usm_host_allocations) && sycl_supports_subgroup_size(device, 16) &&
         mom_env_flag("MOM_FISHHASH_COOP").value_or(true);
}

// Identify physically shared GPU memory, not the separate capability to allocate shared USM.
inline bool is_integrated_gpu(const sycl::device& device) {
  if (!device.is_gpu()) return false;
  // SYCL 2020 deprecated this query in favor of USM aspects, but those describe allocation
  // support rather than whether GPU memory is physically shared with the host. Device discovery
  // needs the latter distinction and every supported runtime still implements this SYCL 1.2.1
  // property. Keep the unavoidable warning local instead of hiding unrelated deprecations.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
  const bool integrated = device.get_info<sycl::info::device::host_unified_memory>();
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
  return integrated;
}

// MOM_SYCL_PORTABLE_TEST opts into bounded correctness fixtures. Each algorithm still gates its
// fixture on test mode and its own device policy.
inline bool mom_portable_test_requested() { return mom_env_flag("MOM_SYCL_PORTABLE_TEST").value_or(false); }

// Admit synthetic compact datasets only for explicit correctness tests on CPUs or integrated GPUs.
// The mining and benchmark paths keep their consensus-sized datasets even if the flag is inherited.
inline bool mom_compact_correctness_test(const bool is_test, const bool is_benchmark, const sycl::device& device) {
  return is_test && !is_benchmark && mom_portable_test_requested() && (device.is_cpu() || is_integrated_gpu(device));
}

// Intel exposes versions such as 1.6.32224 (Level Zero) or 24.52.032224 (OpenCL). Return the
// largest numeric component, which is their common NEO build number; this also stays harmless for
// other vendors whose display-version fields are much smaller.
inline uint32_t mom_driver_build(const sycl::device& device) {
  const std::string version = device.get_info<sycl::info::device::driver_version>();
  uint32_t component = 0, largest = 0;
  for (const char c : version) {
    if (c >= '0' && c <= '9') {
      component = component > (UINT32_MAX - 9u) / 10u ? UINT32_MAX : component * 10u + static_cast<uint32_t>(c - '0');
    } else {
      largest = std::max(largest, component);
      component = 0;
    }
  }
  return std::max(largest, component);
}

// Runtime test for the DPC++ CUDA backend. The enum exists in every DPC++ sycl header, so this
// compiles in the Intel-only build too (where it simply never matches). Use this for host-side
// per-device decisions in the combined build.
inline bool mom_is_cuda(const sycl::device& device) {
#if defined(MOM_SYCL_ADAPTIVECPP)
  return device.get_backend() == sycl::backend::cuda;
#else
  return device.get_backend() == sycl::backend::ext_oneapi_cuda;
#endif
}

inline bool mom_is_hip(const sycl::device& device) {
#if defined(MOM_SYCL_ADAPTIVECPP)
  return device.get_backend() == sycl::backend::hip;
#else
  (void)device;
  return false;
#endif
}

// The current Unified Runtime HIP adapter on Windows implements HIP device/managed allocations but
// does not advertise the corresponding SYCL USM aspects. Trust the backend capability there; Linux
// HIP already reports these aspects normally. Actual allocation failures still propagate from SYCL.
inline bool mom_has_usm_device(const sycl::device& device) {
  return mom_is_hip(device) || device.has(sycl::aspect::usm_device_allocations);
}

inline bool mom_has_usm_shared(const sycl::device& device) {
  return mom_is_hip(device) || device.has(sycl::aspect::usm_shared_allocations);
}

// Job I/O buffers live in shared USM on CPUs and on devices without device USM, else in device USM.
inline bool mom_io_usm_shared(const sycl::device& device) { return device.is_cpu() || !mom_has_usm_device(device); }

// The single-blob searches need shared USM everywhere and device USM on GPUs; throw `failure` otherwise.
inline void mom_require_io_usm(const sycl::device& device, const char* const failure) {
  if (!mom_has_usm_shared(device) || (!device.is_cpu() && !mom_has_usm_device(device))) throw std::string(failure);
}

inline uint32_t mom_select_from_group(const sycl::sub_group& group, uint32_t value, uint32_t lane) {
  return sycl::select_from_group(group, value, lane);
}

// Shuffle both halves so runtimes need only the universally supported 32-bit subgroup operation.
inline uint64_t mom_select_from_group(const sycl::sub_group& group, uint64_t value, uint32_t lane) {
  const uint32_t lo = mom_select_from_group(group, static_cast<uint32_t>(value), lane);
  const uint32_t hi = mom_select_from_group(group, static_cast<uint32_t>(value >> 32), lane);
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

inline uint32_t mom_shift_group_left(const sycl::sub_group& group, uint32_t value, uint32_t delta) {
  return sycl::shift_group_left(group, value, delta);
}

// Apply lane selection component-wise; all participating lanes must execute the same operation.
inline sycl::uint4 mom_select_from_group(const sycl::sub_group& group, const sycl::uint4 value, uint32_t lane) {
  return sycl::uint4(mom_select_from_group(group, value.x(), lane), mom_select_from_group(group, value.y(), lane),
                     mom_select_from_group(group, value.z(), lane), mom_select_from_group(group, value.w(), lane));
}

// Shift each component identically; callers must not consume lanes beyond the subgroup boundary.
inline sycl::uint4 mom_shift_group_left(const sycl::sub_group& group, const sycl::uint4 value, uint32_t delta) {
  return sycl::uint4(mom_shift_group_left(group, value.x(), delta), mom_shift_group_left(group, value.y(), delta),
                     mom_shift_group_left(group, value.z(), delta), mom_shift_group_left(group, value.w(), delta));
}

inline bool mom_is_opencl(const sycl::device& device) {
#if defined(MOM_SYCL_ADAPTIVECPP)
  return device.get_backend() == sycl::backend::ocl;
#else
  return device.get_backend() == sycl::backend::opencl;
#endif
}

// Keep portable/nightly ESIMD products in supported widths: LLVM's high-product
// recognition can otherwise form unsupported i128 SPIR-V. Intel's frontend must
// retain its original wide product; the narrowed ESIMD form miscomputes on DG2.
inline uint64_t mom_mul_wide_u32(const uint32_t a, const uint32_t b) {
#if defined(MOM_SYCL_PORTABLE_OPENCL) || (defined(MOM_XELISHASHV3_ESIMD) && !defined(__INTEL_LLVM_COMPILER))
  const uint32_t a0 = static_cast<uint16_t>(a), a1 = a >> 16, b0 = static_cast<uint16_t>(b), b1 = b >> 16;
  const uint64_t p0 = a0 * b0, p1 = a0 * b1, p2 = a1 * b0, p3 = a1 * b1;
  return p0 + ((p1 + p2) << 16) + (p3 << 32);
#else
  return static_cast<uint64_t>(a) * b;
#endif
}

// Return the upper product half, retaining carries on runtimes without a usable 64-bit mul_hi.
inline uint64_t mom_mul_hi_u64(const uint64_t a, const uint64_t b) {
#if defined(MOM_SYCL_ADAPTIVECPP) || defined(MOM_SYCL_PORTABLE_OPENCL)
  const uint32_t a0 = static_cast<uint32_t>(a), a1 = a >> 32, b0 = static_cast<uint32_t>(b), b1 = b >> 32;
  const uint64_t p0 = mom_mul_wide_u32(a0, b0), p1 = mom_mul_wide_u32(a0, b1), p2 = mom_mul_wide_u32(a1, b0),
                 p3 = mom_mul_wide_u32(a1, b1);
  const uint64_t carry = (p0 >> 32) + static_cast<uint32_t>(p1) + static_cast<uint32_t>(p2);
  return p3 + (p1 >> 32) + (p2 >> 32) + (carry >> 32);
#else
  return sycl::mul_hi(a, b);
#endif
}

inline bool sycl_local_memory_fits(const sycl::device& device, const size_t bytes) {
  return bytes <= device.get_info<sycl::info::device::local_mem_size>();
}

// Validate one-dimensional launch and scratch requirements against the selected device's limits.
inline bool sycl_workgroup_fits(const sycl::device& device, const unsigned workgroup,
                                const size_t fixed_local_bytes = 0, const size_t local_bytes_per_item = 0,
                                const size_t local_bytes_per_team = 0, const unsigned team_size = 1) {
  return mom_workgroup_fits(workgroup, device.get_info<sycl::info::device::max_work_group_size>(),
                            device.get_info<sycl::info::device::max_work_item_sizes<1>>()[0],
                            device.get_info<sycl::info::device::local_mem_size>(), fixed_local_bytes,
                            local_bytes_per_item, local_bytes_per_team, team_size);
}

// The DPC++ SPIR image requests subgroup 16. CUDA and AdaptiveCpp deliberately omit that attribute
// and use their native subgroup, while the standards-only OpenCL image uses local-memory fallbacks.
inline bool sycl_reqd_subgroup_16_supported(const sycl::device& device) {
  if constexpr (mom_sycl_adaptivecpp || mom_sycl_portable_opencl) return true;
  if (mom_is_cuda(device) || mom_is_hip(device)) return true;
  return sycl_supports_subgroup_size(device, 16);
}

// Prefer the largest admissible size at or below the request, then the smallest legal fallback.
inline unsigned sycl_default_workgroup(const sycl::device& device, const std::initializer_list<unsigned> allowed,
                                       const unsigned preferred, const size_t fixed_local_bytes = 0,
                                       const size_t local_bytes_per_item = 0, const size_t local_bytes_per_team = 0,
                                       const unsigned team_size = 1) {
  unsigned selected = 0;
  for (const unsigned candidate : allowed) {
    if (candidate <= preferred && sycl_workgroup_fits(device, candidate, fixed_local_bytes, local_bytes_per_item,
                                                      local_bytes_per_team, team_size)) {
      selected = std::max(selected, candidate);
    }
  }
  if (selected) return selected;

  unsigned smallest = 0;
  for (const unsigned candidate : allowed) {
    if (sycl_workgroup_fits(device, candidate, fixed_local_bytes, local_bytes_per_item, local_bytes_per_team,
                            team_size) &&
        (!smallest || candidate < smallest))
      smallest = candidate;
  }
  if (!smallest) throw std::string("No valid SYCL workgroup size");
  return smallest;
}

// Resolve a workgroup tuning override: `name` wins only when it is one of `allowed` and fits the
// same local-memory budget; an unset, malformed or unsupported value keeps the default above.
inline unsigned sycl_env_workgroup(const sycl::device& device, const char* const name,
                                   const std::initializer_list<unsigned> allowed, const unsigned preferred,
                                   const size_t fixed_local_bytes = 0, const size_t local_bytes_per_item = 0,
                                   const size_t local_bytes_per_team = 0, const unsigned team_size = 1) {
  const unsigned fallback = sycl_default_workgroup(device, allowed, preferred, fixed_local_bytes, local_bytes_per_item,
                                                   local_bytes_per_team, team_size);
  uint32_t parsed = 0;
  if (!mom_parse_env_u32(name, parsed)) return fallback;
  for (const unsigned candidate : allowed)
    if (candidate == parsed && sycl_workgroup_fits(device, candidate, fixed_local_bytes, local_bytes_per_item,
                                                   local_bytes_per_team, team_size))
      return candidate;
  return fallback;
}

// Branch-free modulo by a runtime divisor via multiply-shift (Granlund-Montgomery). Shared by the
// kawpow/etchash/autolykos2 kernels.
struct FastModData {
  uint32_t reciprocal, increment, shift, divisor;
};

// Count leading zeroes for a nonzero host value; zero is excluded by make_fast_mod_data.
inline uint32_t mom_clz32(const uint32_t value) {
#if defined(_MSC_VER)
  unsigned long index;
  _BitScanReverse(&index, value);
  return 31U - static_cast<uint32_t>(index);
#else
  return static_cast<uint32_t>(__builtin_clz(value));
#endif
}

// Precompute the exact reciprocal/shift representation for a positive 32-bit modulus.
inline FastModData make_fast_mod_data(const uint32_t divisor) {
  if (!divisor) throw std::string("Fast modulus divisor must be positive");
  FastModData data{}; // increment defaults to 0
  data.divisor = divisor;
  if ((divisor & (divisor - 1U)) == 0) { // power of two: exact shift, reciprocal 1
    data.reciprocal = 1;
    data.shift = 31U - mom_clz32(divisor);
  } else {
    data.shift = 63U - mom_clz32(divisor);
    const uint64_t n = 1ULL << data.shift;
    const uint64_t q = n / divisor;
    const uint64_t r = n - q * divisor;
    // Round the reciprocal up unless the remainder lets us round down with increment=1.
    if (r * 2 < divisor) {
      data.reciprocal = static_cast<uint32_t>(q);
      data.increment = 1;
    } else {
      data.reciprocal = static_cast<uint32_t>(q + 1);
    }
  }
  return data;
}

// Align a range upward without wrapping either uint64_t arithmetic or the host's size_t.
inline size_t mom_round_up_size(const uint64_t value, const uint64_t step) {
  const uint64_t maximum = std::numeric_limits<size_t>::max();
  if (!step || step > maximum || value > maximum) throw std::string("SYCL range is too large");
  const uint64_t remainder = value % step;
  const uint64_t padding = remainder ? step - remainder : 0;
  if (padding > maximum - value) throw std::string("SYCL range is too large");
  return static_cast<size_t>(value + padding);
}

// Reduce using an unchanged descriptor from make_fast_mod_data; divisor zero is never valid.
inline uint32_t fast_mod_dev(const uint32_t a, const FastModData d) {
  const uint64_t t = a;
  const uint32_t q = static_cast<uint32_t>(((t + d.increment) * d.reciprocal) >> d.shift);
  return a - q * d.divisor;
}

#if defined(_WIN32)
void mom_sycl_poll_pause();
#endif

// Sleep briefly between native completion polls without busy-spinning a host core.
inline void mom_poll_pause([[maybe_unused]] const unsigned linux_us = 100) {
#if defined(_WIN32)
  mom_sycl_poll_pause();
#else
#if defined(__linux__)
  // Linux stretches each sleep by the thread's timer slack, 50 us by default: a 20-us poll would take 70. Set it to
  // 1 us once per polling thread (only this thread's timers change).
  static thread_local const bool slack_set = prctl(PR_SET_TIMERSLACK, 1000UL, 0UL, 0UL, 0UL) == 0;
  (void)slack_set;
#endif
  std::this_thread::sleep_for(std::chrono::microseconds(linux_us));
#endif
}

// Retire one event and propagate asynchronous faults, using low-CPU polling only where safe.
inline void sycl_wait_and_throw(sycl::event event, const sycl::device& device) {
#if defined(MOM_SYCL_ADAPTIVECPP)
  // AdaptiveCpp records a failed backend operation (CUDA 719 after a faulting kernel, for example) in its runtime error
  // list and keeps reporting the command as running, so status polling alone would wait forever. A command still
  // incomplete after a second while new errors were recorded is a device failure: raise it so the miner restarts the
  // worker. Raised here rather than through the event's handler, whose AdaptiveCpp default terminates the process.
  bool device_failed = false;
#endif
  try {
    // The OpenCL specification permits implementations to publish coarse event status updates. Rusticl can leave a
    // completed command reported as submitted until a blocking wait flushes the queue, so status polling would wait
    // forever with an idle GPU. Restrict the standardized wait to actual OpenCL devices: this portable artifact can
    // also run on Level Zero, whose native wait busy-spins a host core and should use the low-CPU polling path below.
    // Several GPU backends busy-spin a host core inside native event waits. Polling the event status with a short sleep
    // keeps GPU mining from pinning one CPU thread while preserving exact completion. CPU devices keep the native wait
    // because their "kernel" work is host work and should not be hidden.
    const bool poll_wait = (!mom_sycl_portable_opencl || !mom_is_opencl(device)) && device.is_gpu();
    if (poll_wait) {
#if defined(MOM_SYCL_ADAPTIVECPP)
      auto& errors = hipsycl::rt::application::errors();
      const std::size_t errors_before = errors.num_errors();
      const auto stalled_after = std::chrono::steady_clock::now() + std::chrono::seconds(1);
#endif
      // A short command, such as the result copy behind a finished kernel, completes within tens of microseconds:
      // poll every 20 us for the first 200 us, then every 100 us.
      for (unsigned polls = 0; event.get_info<sycl::info::event::command_execution_status>() !=
                               sycl::info::event_command_status::complete;
           polls += polls < 10) {
#if defined(MOM_SYCL_ADAPTIVECPP)
        if (std::chrono::steady_clock::now() >= stalled_after && errors.num_errors() > errors_before) {
          device_failed = true;
          break;
        }
#endif
        // Windows: std::this_thread::sleep_for(100us) can round up to the default 15.6-ms timer quantum, which
        // dominated short GPU dispatches; mom_poll_pause waits on a high-resolution timer there instead, without a
        // busy-spin or a process-wide timeBeginPeriod() side effect.
        mom_poll_pause(polls < 10 ? 20 : 100);
      }
    }
  } catch (...) {
    // A failed device/backend/status query can leave accepted work using caller-owned host buffers.
    try {
      event.wait_and_throw();
    } catch (...) {}
    throw;
  }
#if defined(MOM_SYCL_ADAPTIVECPP)
  if (device_failed) {
    // A failed command's wait returns at once; any other is retired before caller-owned buffers can die.
    event.wait();
    std::string message;
    hipsycl::rt::application::errors().pop_each_error([&](const auto& error) { message = error.what(); });
    throw sycl::exception(sycl::make_error_code(sycl::errc::runtime), "AdaptiveCpp device error: " + message);
  }
#endif
  event.wait_and_throw();
}

// Make suppressed teardown failures opt-in diagnostics without replacing the original failure.
inline void sycl_log_cleanup_exception(const char* const scope, const char* const message) noexcept {
  if (!mom_env_flag("MOM_SYCL_CLEANUP_DEBUG").value_or(false)) return;
  std::fprintf(stderr, "MOM_SYCL_CLEANUP_DEBUG %s ignored cleanup exception: %s\n", scope,
               message ? message : "unknown");
  std::fflush(stderr);
}

// Attempt cleanup once, preserving the active exception even for non-standard runtime failures.
template <typename Fn> inline void sycl_cleanup_noexcept(const char* const scope, Fn&& fn) noexcept {
  try {
    fn();
  } catch (const std::exception& e) { sycl_log_cleanup_exception(scope, e.what()); } catch (...) {
    sycl_log_cleanup_exception(scope, "non-standard exception");
  }
}

// Declare after the host buffers it protects and before their first asynchronous transfer. On
// unwind, retire accepted commands before those buffers die; success keeps its existing waits.
class MomSyclHostTransferGuard {
  sycl::queue& queue_;
  const char* scope_;
  int exceptions_;

public:
  MomSyclHostTransferGuard(sycl::queue& queue, const char* scope) noexcept
      : queue_(queue), scope_(scope), exceptions_(std::uncaught_exceptions()) {}
  MomSyclHostTransferGuard(const MomSyclHostTransferGuard&) = delete;
  MomSyclHostTransferGuard& operator=(const MomSyclHostTransferGuard&) = delete;

  ~MomSyclHostTransferGuard() noexcept {
    if (std::uncaught_exceptions() > exceptions_) sycl_cleanup_noexcept(scope_, [&] { queue_.wait_and_throw(); });
  }
};

sycl::device get_dev(const std::string& dev_str);

// Rethrow the first asynchronous failure of any type to the waiting call. Omit the algorithm
// when the entrypoint already reports SYCL failures.
inline sycl::async_handler mom_sycl_async_rethrow(const char* const algorithm = nullptr) {
  return [algorithm](sycl::exception_list errors) {
    for (const std::exception_ptr& error : errors) {
      try {
        std::rethrow_exception(error);
      } catch (const sycl::exception& exception) {
        if (algorithm) std::fprintf(stderr, "%s asynchronous SYCL error: %s\n", algorithm, exception.what());
        throw;
      }
    }
  };
}

// In-order queue properties. Event timestamps cost submission time, so only diagnostic profilers enable them.
inline sycl::property_list mom_in_order_properties(const bool profile) {
  if (profile) return sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}};
  return sycl::property_list{sycl::property::queue::in_order{}};
}

// Each persistent state serializes jobs on its own queue. The queue must outlive every derived USM owner.
struct MomInOrderState {
  sycl::device device;
  sycl::queue queue;
  std::mutex mutex;

protected:
  explicit MomInOrderState(const std::string& dev)
      : device(get_dev(dev)), queue(device, mom_in_order_properties(false)) {}
  template <typename Handler>
  MomInOrderState(const std::string& dev, Handler&& handler)
      : device(get_dev(dev)), queue(device, std::forward<Handler>(handler), mom_in_order_properties(false)) {}
  ~MomInOrderState() = default;

  // Call from the derived destructor. Waiting in the base destructor would be too late for member storage.
  void drainForCleanup(const char* scope) noexcept {
    sycl_cleanup_noexcept(scope, [&] { queue.wait_and_throw(); });
  }
};

// Device execution time of a completed event on a profiling queue, in milliseconds.
inline double mom_event_ms(const sycl::event& event) {
  const uint64_t start = event.get_profiling_info<sycl::info::event_profiling::command_start>();
  const uint64_t end = event.get_profiling_info<sycl::info::event_profiling::command_end>();
  return static_cast<double>(end - start) / 1.0e6;
}

#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
// HIP tables of 4 GiB and more: see hip-split-table.inc. The margin keeps a request that the
// runtime rounds up from reaching the slow single-allocation size.
constexpr size_t MOM_HIP_SPLIT_MIN_BYTES = (size_t{4} << 30) - (size_t{64} << 20);
void* mom_hip_alloc_split(sycl::queue& queue, size_t bytes);
bool mom_hip_free_split(void* pointer) noexcept;
#endif
#if !defined(MOM_SYCL_ADAPTIVECPP)
// Intel device USM without device-memory compression when the worker asks for it (intel-uncompressed.inc).
void* mom_intel_alloc_uncompressed(sycl::queue& queue, size_t bytes);
bool mom_intel_free_uncompressed(void* pointer) noexcept;
#endif

// Own one USM allocation and free it on the queue that made it. The owner must keep that queue
// alive for longer (declare UsmPtr members after the queue) and retire kernels using the storage
// first. Teardown never throws: a failed free is reported only under MOM_SYCL_CLEANUP_DEBUG.
// Converts implicitly to the raw pointer that kernels capture and runtime calls take.
template <typename T> class UsmPtr {
  T* pointer_ = nullptr;
  sycl::queue* queue_ = nullptr;

public:
  UsmPtr() = default;
  UsmPtr(T* const pointer, sycl::queue& queue) noexcept : pointer_(pointer), queue_(&queue) {}
  UsmPtr(UsmPtr&& other) noexcept : pointer_(std::exchange(other.pointer_, nullptr)), queue_(other.queue_) {}
  UsmPtr& operator=(UsmPtr&& other) noexcept {
    if (this != &other) {
      reset();
      pointer_ = std::exchange(other.pointer_, nullptr);
      queue_ = other.queue_;
    }
    return *this;
  }
  UsmPtr(const UsmPtr&) = delete;
  UsmPtr& operator=(const UsmPtr&) = delete;
  ~UsmPtr() { reset(); }

  void reset() noexcept {
    if (!pointer_) return;
    T* const pointer = std::exchange(pointer_, nullptr);
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
    if (mom_hip_free_split(pointer)) return;
#elif !defined(MOM_SYCL_ADAPTIVECPP)
    if (mom_intel_free_uncompressed(pointer)) return;
#endif
    sycl_cleanup_noexcept("USM free", [&] { sycl::free(pointer, *queue_); });
  }

  T* get() const noexcept { return pointer_; }
  T* operator->() const noexcept { return pointer_; }
  operator T*() const noexcept { return pointer_; }
};

// Pinned staging may be optional. Preserve a null allocation for the caller's
// fallback and always attach a successful one to the queue that allocated it.
template <typename T> UsmPtr<T> mom_usm_host(sycl::queue& queue, const size_t count) {
  return {sycl::malloc_host<T>(count, queue), queue};
}

// Allocate `count` elements of shared or device USM on `queue`; a null result throws `failure`.
template <typename T>
UsmPtr<T> mom_usm_alloc(sycl::queue& queue, const size_t count, const bool shared, const char* const failure) {
  T* pointer = nullptr;
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
  if (!shared && count >= MOM_HIP_SPLIT_MIN_BYTES / sizeof(T) &&
      count <= std::numeric_limits<size_t>::max() / sizeof(T))
    pointer = static_cast<T*>(mom_hip_alloc_split(queue, count * sizeof(T)));
#elif !defined(MOM_SYCL_ADAPTIVECPP)
  if (!shared && count <= std::numeric_limits<size_t>::max() / sizeof(T))
    pointer = static_cast<T*>(mom_intel_alloc_uncompressed(queue, count * sizeof(T)));
#endif
  if (!pointer) pointer = shared ? sycl::malloc_shared<T>(count, queue) : sycl::malloc_device<T>(count, queue);
  if (!pointer) throw std::string(failure);
  return UsmPtr<T>(pointer, queue);
}

// Allocation placement (Linux Alchemist: the Etchash and FishHash DAGs): two device allocations of one
// size can run one kernel at rates that differ by several percent, each fixed for the allocation's lifetime. With
// `fits` (the caller's device gate and room for two buffers) and `env_flag` not set to 0, keep `buffer`, try `extra`
// more allocations one at a time while the best so far is held, and keep whichever `rate` scores highest; at most two
// such buffers exist at once and an extra allocation that fails ends the search. With `log`, one stderr line lists
// every candidate's rate and the kept one: "<label>: r0 r1 ... <unit>, kept rk" at `precision` decimals.
template <typename T, typename Rate>
void mom_place_allocation(sycl::queue& queue, UsmPtr<T>& buffer, const size_t count, const bool shared,
                          const char* failure, const bool fits, const char* env_flag, const int extra, Rate&& rate,
                          const bool log, const char* label, const int precision, const char* unit) {
  if (!fits || !mom_env_flag(env_flag).value_or(true)) return;
  double best = rate(buffer.get());
  if (log) std::fprintf(stderr, "%s: %.*f", label, precision, best);
  for (int attempt = 0; attempt < extra; ++attempt) {
    UsmPtr<T> other;
    try {
      other = mom_usm_alloc<T>(queue, count, shared, failure);
    } catch (...) { break; }
    const double candidate = rate(other.get());
    if (log) std::fprintf(stderr, " %.*f", precision, candidate);
    if (candidate > best) {
      best = candidate;
      buffer = std::move(other);
    }
  }
  if (log) std::fprintf(stderr, " %s, kept %.*f\n", unit, precision, best);
}

// The caller retires the previous uses first. Release the old allocation before replacing it
// to avoid doubling peak device memory. A failed replacement leaves the count at zero.
template <typename T>
void mom_resize_usm(sycl::queue& queue, UsmPtr<T>& buffer, uint64_t& count, const uint64_t requested, const bool shared,
                    const char* failure) {
  if (buffer && count == requested) return;
  if (requested > std::numeric_limits<size_t>::max() / sizeof(T)) throw std::string(failure);
  buffer.reset();
  count = 0;
  buffer = mom_usm_alloc<T>(queue, static_cast<size_t>(requested), shared, failure);
  count = requested;
}

// Copy job bytes into I/O USM: a host copy for shared USM, else an in-order queue copy. A device copy
// reads `src` later, so the caller holds a MomSyclHostTransferGuard until the queue has finished.
inline void mom_usm_upload(sycl::queue& queue, void* const dst, const void* const src, const size_t bytes,
                           const bool shared) {
  if (shared) std::memcpy(dst, src, bytes);
  else queue.memcpy(dst, src, bytes);
}

// Monotonic milliseconds for host-side progress and profiling logs.
inline uint64_t mom_now_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Monotonic microseconds for host-side phase profiling and timed route selection.
inline uint64_t mom_now_us() {
  return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Record throughput over a two-second window. Keep one window under each device's state lock.
class MomSyclRateWindow {
  uint64_t start = 0, total = 0, samples = 0;

public:
  template <class Report> void record(uint64_t count, const Report& report) {
    const uint64_t now = mom_now_ms();
    if (!start) start = now;
    total += count;
    ++samples;
    if (now - start < 2000) return;
    const double seconds = static_cast<double>(now - start) / 1000.0;
    report(static_cast<double>(total) / seconds, static_cast<double>(samples) / seconds);
    start = now;
    total = 0;
    samples = 0;
  }
};

// Format a log duration in ms, seconds or minutes, whichever reads best.
inline void mom_format_duration_ms(char* const out, const size_t out_size, const uint64_t ms) {
  if (ms < 1000) std::snprintf(out, out_size, "%llums", static_cast<unsigned long long>(ms));
  else if (ms < 60000) std::snprintf(out, out_size, "%.2f s", static_cast<double>(ms) / 1000.0);
  else std::snprintf(out, out_size, "%.2f min", static_cast<double>(ms) / 60000.0);
}

// Drain recorded AdaptiveCpp asynchronous runtime errors after a caught recoverable failure so
// subsequent SYCL operations on the runtime do not re-raise stale allocation errors.
inline void mom_clear_async_errors() noexcept {
#if defined(MOM_SYCL_ADAPTIVECPP) && (defined(__ACPP__) || defined(__HIPSYCL__) || defined(MOM_TEST_HIPSYCL))
  hipsycl::rt::application::errors().pop_each_error([](const auto&) {});
#endif
}

// Best-effort USM allocation for optional/fallback buffers: swallows null-return OOM strings and
// SYCL exceptions, clears AdaptiveCpp async runtime errors, and returns an empty UsmPtr on failure.
template <typename T> UsmPtr<T> mom_usm_try_alloc(sycl::queue& queue, const size_t count, const bool shared) noexcept {
  try {
    return mom_usm_alloc<T>(queue, count, shared, "");
  } catch (const std::string&) {
  } catch (const sycl::exception&) {}
  mom_clear_async_errors();
  return {};
}

// Grow a buffer when capacity shrinks below `requested`, draining queued consumers first.
template <typename T>
void mom_grow_usm(sycl::queue& queue, UsmPtr<T>& buffer, unsigned& capacity, const unsigned requested,
                  const size_t stride, const bool shared, const char* const failure) {
  if (buffer && requested <= capacity) return;
  queue.wait_and_throw();
  buffer.reset();
  capacity = 0;
  buffer = mom_usm_alloc<T>(queue, static_cast<size_t>(requested) * stride, shared, failure);
  capacity = requested;
}

// Two-slot speculative execution pair shared by queued solvers: owns two device/host slots, finds
// a predicted header, drains busy slots in queue order, and rolls back partial slot allocation.
template <typename Slot, size_t HeaderBytes> struct MomQueuedSlotPair {
  Slot slots[2];

  int find(const uint8_t* const header) const {
    for (int slot = 0; slot < 2; ++slot)
      if (slots[slot].busy && std::memcmp(slots[slot].header, header, HeaderBytes) == 0) return slot;
    return -1;
  }

  bool busy(const int slot) const { return slots[slot].busy; }

  void drop(const int slot, const sycl::device& device) {
    if (!slots[slot].busy) return;
    slots[slot].busy = false;
    sycl_wait_and_throw(slots[slot].done, device);
  }

  void drain(const sycl::device& device) {
    for (int slot = 0; slot < 2; ++slot) drop(slot, device);
  }

  template <typename Init> bool ensure(Init&& init) {
    if (slots[1].ready()) return true;
    try {
      for (Slot& slot : slots)
        if (!init(slot)) {
          for (Slot& reset : slots) reset = Slot{};
          return false;
        }
      return true;
    } catch (...) {
      for (Slot& reset : slots) reset = Slot{};
      return false;
    }
  }
};

// Each speculative solve owns pinned staging until its final packet copy retires.
// MomQueuedSlotPair rolls back both slots if either allocation fails.
template <typename Packet, typename Input, size_t HeaderBytes> struct MomQueuedSolve {
  UsmPtr<Packet> packet;
  UsmPtr<Input> input;
  uint8_t header[HeaderBytes]{};
  sycl::event done;
  bool busy = false;

  bool ready() const noexcept { return static_cast<bool>(packet); }

  bool allocate(sycl::queue& queue, const size_t count) {
    packet = mom_usm_host<Packet>(queue, 1);
    input = mom_usm_host<Input>(queue, count);
    return packet && input;
  }
};

// Grow per-batch input/target/result USM storage after draining queued consumers; failed growth
// resets capacity to zero. Returns true when buffers were reallocated.
template <typename State>
bool mom_ensure_pow_io(State& state, const uint32_t requested_cap, UsmPtr<uint8_t>* const target,
                       const char* const failure) {
  if (state.input && requested_cap <= state.input_cap && (!target || *target) && state.result) return false;
  state.queue.wait_and_throw();
  state.input.reset();
  if (target) target->reset();
  state.result.reset();
  state.input_cap = 0;
  using Result = std::remove_pointer_t<decltype(state.result.get())>;
  state.input = mom_usm_alloc<uint8_t>(state.queue, requested_cap, state.shared_io, failure);
  if (target) *target = mom_usm_alloc<uint8_t>(state.queue, 32, state.shared_io, failure);
  state.result = mom_usm_alloc<Result>(state.queue, 1, true, failure);
  state.input_cap = requested_cap;
  return true;
}

// Run the bounded 4-edge SipHash endpoint smoke test on `dev_str` and copy the resulting pairs.
template <typename ComputeEdge>
inline int mom_cuckaroo_edge_test(const std::string& dev_str, uint8_t* const output, const char* const alloc_failure,
                                  ComputeEdge&& compute_edge) {
  sycl::queue queue(get_dev(dev_str), sycl::property::queue::in_order{});
  const sycl::device device = queue.get_device();
  const UsmPtr<sycl::uint2> owner = mom_usm_alloc<sycl::uint2>(queue, 4, true, alloc_failure);
  sycl::uint2* const endpoints = owner;
  const sycl::event event = queue.submit([&](sycl::handler& handler) {
    handler.parallel_for(sycl::range<1>{4}, [=](sycl::id<1> item) {
      const uint32_t edge = item[0] == 3 ? 63u : item[0] == 2 ? 62u : static_cast<uint32_t>(item[0]);
      endpoints[item] = compute_edge(edge);
    });
  });
  sycl_wait_and_throw(event, device);
  for (unsigned i = 0; i < 4; ++i) {
    const uint32_t pair[2] = {endpoints[i].x(), endpoints[i].y()};
    std::memcpy(output + i * sizeof(pair), pair, sizeof(pair));
  }
  return 1;
}

// Whether an epoch's DAG and light cache fit in `memory` bytes of device memory together.
inline bool mom_ethash_epoch_fits(const uint64_t dag_bytes, const uint64_t cache_bytes, const uint64_t memory) {
  return dag_bytes <= memory && cache_bytes <= memory - dag_bytes;
}

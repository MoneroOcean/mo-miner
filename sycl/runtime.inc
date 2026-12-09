#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

// Yield between GPU event queries without changing Windows' process-wide timer resolution.
void mom_sycl_poll_pause() {
  struct PollTimer {
    HANDLE handle = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                           TIMER_MODIFY_STATE | SYNCHRONIZE);
    ~PollTimer() {
      if (handle) { CloseHandle(handle); }
    }
  };
  // Release the waitable timer when the worker thread exits.
  static thread_local PollTimer timer;
  LARGE_INTEGER due{};
  due.QuadPart = -1000; // relative 100 microseconds, expressed in 100-ns units
  if (timer.handle && SetWaitableTimer(timer.handle, &due, 0, nullptr, nullptr, FALSE)) {
    // This timer only paces polling: bound a lost signal, then recheck the GPU event.
    if (WaitForSingleObject(timer.handle, 10) == WAIT_FAILED) Sleep(1);
  } else {
    Sleep(1);
  }
}
#endif

namespace mom_pearlhash { bool compact_available(const sycl::device&) noexcept; }

namespace mom_autolykos2 { void autolykos2_cleanup_states() noexcept; }
namespace mom_beamhash3 {
void beamhash3_cleanup_states() noexcept;
unsigned beamhash3_workgroup(const sycl::device&);
} // namespace mom_beamhash3
namespace mom_zelhash {
void zelhash_cleanup_states() noexcept;
unsigned zelhash_slot_capacity(const sycl::device&);
} // namespace mom_zelhash
namespace mom_etchash { void etchash_cleanup_states() noexcept; }
namespace mom_fishhash { void fishhash_cleanup_states() noexcept; }
namespace mom_kawpow { void kawpow_cleanup_states() noexcept; }
namespace mom_hoohash { void hoohash_cleanup_states() noexcept; }
namespace mom_walahash { void walahash_cleanup_states() noexcept; }
namespace mom_xelishashv3 { void xelishashv3_cleanup_states() noexcept; }
namespace mom_nexapow {
void nexapow_cleanup_states() noexcept;
const char* nexapow_compile_options(const sycl::device&);
} // namespace mom_nexapow
namespace mom_octopus { void octopus_cleanup_states() noexcept; }
namespace mom_verthash { void verthash_cleanup_states() noexcept; }
namespace mom_zhash {
void zhash_cleanup_states() noexcept;
unsigned zhash_intensity(const sycl::device&);
} // namespace mom_zhash
namespace mom_equihash192_7 {
void equihash192_7_cleanup_states() noexcept;
unsigned equihash192_7_intensity(const sycl::device&);
} // namespace mom_equihash192_7
void cn_gpu_cleanup_states() noexcept;
const char* cn_gpu_compile_options(const sycl::device&);
void c29_cleanup_states() noexcept;
void c30_cleanup_states() noexcept;
uint32_t c29_seed_local_size();
uint32_t c29_seed_blocks_per_item();
void pearlhash_cleanup_states() noexcept;

// Whether this worker runs a test or benchmark rather than mining (see lib.h). Written on the
// worker's loop thread before its compute thread exists.
static bool strict_device_checks = false;

void sycl_set_strict_device_checks(const bool strict) { strict_device_checks = strict; }

bool mom_strict_device_checks() { return strict_device_checks; }

// The registry values are cleared explicitly on runtimes that support ordered destruction. The
// heap-owned shell itself has no process-exit destructor, matching the per-algorithm registries.
static std::map<std::string, sycl::device>& str2dev = *new std::map<std::string, sycl::device>;
static std::string available_dev_str();

// Retire registered algorithm state before unloading compiler runtimes; invoke after workers stop.
void sycl_cleanup() noexcept {
  // Release algorithm-owned runtime state before Node unloads the compiler runtime DLL. This
  // prevents AdaptiveCpp/CUDA error 4 (cudaErrorCudartUnloading) from late C++ static destruction.
  // PearlHash deliberately retains Windows CPU state whose OpenCL ICD faults during teardown.
  mom_autolykos2::autolykos2_cleanup_states();
  mom_beamhash3::beamhash3_cleanup_states();
  c29_cleanup_states();
  c30_cleanup_states();
  cn_gpu_cleanup_states();
  mom_zelhash::zelhash_cleanup_states();
  mom_etchash::etchash_cleanup_states();
  mom_fishhash::fishhash_cleanup_states();
  mom_kawpow::kawpow_cleanup_states();
  mom_hoohash::hoohash_cleanup_states();
  mom_walahash::walahash_cleanup_states();
  mom_xelishashv3::xelishashv3_cleanup_states();
  mom_nexapow::nexapow_cleanup_states();
  mom_octopus::octopus_cleanup_states();
  mom_verthash::verthash_cleanup_states();
  mom_zhash::zhash_cleanup_states();
  mom_equihash192_7::equihash192_7_cleanup_states();
  pearlhash_cleanup_states();
  str2dev.clear();
}

// Key that recognises one physical GPU across backends: vendor, name and its index on the platform.
static std::string gpu_identity_key(const sycl::device& device, const unsigned platform_gpu_num) {
  return device.get_info<sycl::info::device::vendor>() + "|" + device.get_info<sycl::info::device::name>() + "|" +
         std::to_string(platform_gpu_num);
}

// Parse positive gpuN names, rejecting suffixes and integer overflow.
static unsigned gpu_number(const std::string& name) {
  if (!name.starts_with("gpu") || name.size() < 4) return 0;
  size_t pos = 3;
  unsigned number = 0;
  while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
    const unsigned digit = static_cast<unsigned>(name[pos++] - '0');
    if (number > (std::numeric_limits<unsigned>::max() - digit) / 10u) return 0;
    number = number * 10u + digit;
  }
  if (number == 0 || pos != name.size()) return 0;
  return number;
}

// Normalize the launcher's ASCII backend selector without locale-dependent vendor matching.
static std::string selected_gpu_backend() {
  const char* const backend = std::getenv("MOM_GPU_BACKEND");
  std::string selected = backend ? backend : "";
  for (char& c : selected) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
  }
  return selected;
}

// Convert the launcher's zero-based index only for backends whose public numbering we control.
static unsigned selected_stable_gpu_number(const std::string& backend) {
  if (backend != "intel" && backend != "intel_igpu" && backend != "opencl") return 0;
  unsigned long index = 0;
  if (!mom_parse_env_ulong("MOM_GPU_INDEX", index)) return 0;
  if (index >= std::numeric_limits<unsigned>::max()) return std::numeric_limits<unsigned>::max();
  return static_cast<unsigned>(index) + 1u; // MOM_GPU_INDEX is zero-based; mom names start at gpu1.
}

// Assign API-independent public names before filtering, retaining CPU device names unchanged.
// GPUs are renumbered in device-name order; equal names keep their previous gpuN order.
static void sort_gpus_by_name() {
  std::vector<std::pair<std::string, unsigned>> physical_gpus;
  for (const auto& pair : str2dev) {
    const unsigned number = gpu_number(pair.first);
    if (number != 0 && pair.first == "gpu" + std::to_string(number)) {
      physical_gpus.emplace_back(pair.second.get_info<sycl::info::device::name>(), number);
    }
  }
  std::sort(physical_gpus.begin(), physical_gpus.end());

  std::map<std::string, sycl::device> sorted;
  for (const auto& pair : str2dev) {
    if (!gpu_number(pair.first)) sorted.emplace(pair.first, pair.second);
  }
  for (size_t pos = 0; pos < physical_gpus.size(); ++pos) {
    sorted.emplace("gpu" + std::to_string(static_cast<unsigned>(pos) + 1u),
                   str2dev.at("gpu" + std::to_string(physical_gpus[pos].second)));
  }
  str2dev.swap(sorted);
}

// Rebuild device discovery atomically from the caller's perspective; a failed query leaves it empty.
static void update_str2dev(const bool verbose = false) try {
  str2dev.clear();
  unsigned cpu_num = 0, next_gpu_num = 0;
  std::map<std::string, std::string> gpu2base;
  for (auto platform : sycl::platform::get_platforms()) {
    unsigned platform_gpu_num = 0;
    const std::string& platform_name = platform.get_info<sycl::info::platform::name>();
    for (auto device : platform.get_devices()) {
      if (device.is_cpu()) {
        str2dev.emplace("cpu" + std::to_string(++cpu_num), device);
      } else if (device.is_gpu()) {
        ++platform_gpu_num;
        const std::string identity_key = gpu_identity_key(device, platform_gpu_num);
        const auto [identity, inserted] = gpu2base.try_emplace(identity_key);
        if (inserted) identity->second = "gpu" + std::to_string(++next_gpu_num);
        const bool supported =
            mom_is_cuda(device) || mom_is_hip(device) || mom_is_opencl(device) || sycl_is_level_zero_gpu(device);
        if (!supported) {
          if (verbose) { std::cout << "Found unsupported " << platform_name << " GPU platform device" << std::endl; }
          continue;
        }
        // The process selects one execution API before loading this addon. Keep the public device identity API-neutral;
        // if a caller exposes duplicate APIs anyway, prefer Level Zero over OpenCL for the canonical entry.
        const auto [entry, added] = str2dev.try_emplace(identity->second, device);
        if (!added && sycl_is_level_zero_gpu(device)) entry->second = device;
      }
    }
  }
  const std::string backend = selected_gpu_backend();
  if (backend == "amd" || backend == "nvidia") {
    // Static AdaptiveCpp may enumerate both vendors before its visibility mask is applied.
    // Filter first so discovery and the vendor-only algorithm worker assign the same gpuN names.
    std::erase_if(str2dev, [&backend](const auto& pair) {
      if (!pair.second.is_gpu()) return false;
      const auto id = pair.second.template get_info<sycl::info::device::vendor_id>();
      const auto name = pair.second.template get_info<sycl::info::device::vendor>();
      // AdaptiveCpp's HIP runtime reports vendor_id 1022 rather than AMD's PCI 0x1002.
      // Accept its explicit vendor name as well as the standard PCI ID; unknowns fail closed.
      return backend == "amd" ? id != 0x1002u && name != "AMD" && name != "Advanced Micro Devices" &&
                                    name != "Advanced Micro Devices, Inc."
                              : id != 0x10deu && name != "NVIDIA" && name != "NVIDIA Corporation";
    });
  }
  // Backend enumeration order can change with runtime/driver versions. Assign mom's public gpuN
  // names by the full hardware-name string so a mixed iGPU/dGPU system remains deterministic.
  sort_gpus_by_name();
  if (backend == "intel" || backend == "intel_igpu") {
    // Filter after naming: an excluded device must not shift another physical GPU's public index.
    // Metadata errors propagate; an unknown memory class must never be treated as discrete.
    std::erase_if(str2dev, [&backend](const auto& pair) {
      if (!pair.second.is_gpu()) return false;
      return pair.second.template get_info<sycl::info::device::vendor>().find("Intel") == std::string::npos ||
             is_integrated_gpu(pair.second) != (backend == "intel_igpu");
    });
  }
  // A multi-vendor runtime does not promise stable device order. Sort first, then apply
  // MOM_GPU_INDEX to mom's stable physical gpuN names.
  const unsigned selected_gpu = selected_stable_gpu_number(backend);
  if (selected_gpu) {
    const std::string selected_name = "gpu" + std::to_string(selected_gpu);
    if (!str2dev.contains(selected_name)) {
      throw std::string("MOM_GPU_INDEX selects " + selected_name + ", but available GPUs are: " + available_dev_str());
    }
    std::erase_if(str2dev, [selected_gpu](const auto& pair) {
      const unsigned number = gpu_number(pair.first);
      return number != 0 && number != selected_gpu;
    });
  }
  // A selected vendor without a usable GPU would otherwise look like a CPU-only host. That includes a GPU newer than
  // the bundled runtime (ROCr skips an ISA it does not know), so name what to check instead of staying silent.
  if (verbose && (backend == "amd" || backend == "nvidia" || backend == "intel" || backend == "intel_igpu") &&
      std::none_of(str2dev.begin(), str2dev.end(), [](const auto& pair) { return pair.second.is_gpu(); }))
    std::cout << "No " << backend << " GPU found: check its driver, or update MoM if the GPU is newer than this release"
              << std::endl;
  if (verbose)
    for (const auto& pair : str2dev) {
      std::cout << pair.first << ": " << pair.second.get_info<sycl::info::device::name>() << " via "
                << pair.second.get_platform().get_info<sycl::info::platform::name>();
      // host_unified_memory is the backend-independent SYCL distinction between an integrated GPU
      // sharing system memory and a discrete GPU with its own memory. Test discovery consumes this
      // marker instead of maintaining a product-name or PCI-ID allow/deny list.
      if (is_integrated_gpu(pair.second)) { std::cout << " [integrated]"; }
      std::cout << std::endl;
    }
} catch (...) {
  // A retry must repeat discovery, never consume a partially validated device registry.
  str2dev.clear();
  throw;
}

// Include both hardware and runtime identity in device-selection errors.
static std::string available_dev_str() {
  std::ostringstream devices;
  bool first = true;
  for (const auto& pair : str2dev) {
    if (!first) devices << ", ";
    first = false;
    devices << pair.first << " (" << pair.second.get_info<sycl::info::device::name>() << " via "
            << pair.second.get_platform().get_info<sycl::info::platform::name>() << ")";
  }
  return first ? "none" : devices.str();
}

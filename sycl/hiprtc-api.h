// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include "amd-features.h"
#include "jit-cache.h"
#include "rtc-program.h"

#include <hip/hip_runtime_api.h>
#include <hip/hiprtc.h>
#include <sycl/sycl.hpp>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace mom {

// Resolve the queue's actual native device/stream and propagate any submitted interop failure.
inline void hip_queue_identity(sycl::queue& queue, hipDevice_t& device, hipStream_t& stream) {
  hipError_t status = hipErrorUnknown;
  hipDevice_t candidate_device = -1;
  hipStream_t candidate_stream = nullptr;
  // Submitted interop and native identity faults are not optional-backend unavailability.
  sycl::event event = queue.AdaptiveCpp_enqueue_custom_operation([&](sycl::interop_handle& handle) {
    candidate_stream = handle.get_native_queue<sycl::backend::hip>();
    status = hipStreamGetDevice(candidate_stream, &candidate_device);
  });
  event.wait_and_throw();
  if (status != hipSuccess) throw std::string("hipStreamGetDevice: ") + hipGetErrorString(status);
  device = candidate_device;
  stream = candidate_stream;
}

inline void hip_queue_device(sycl::queue& queue, hipDevice_t& device) {
  hipStream_t stream = nullptr;
  hip_queue_identity(queue, device, stream);
}

// hip_int8_kernel's result for an unlisted architecture: its caller compiles the packed-dot variants to find one.
inline constexpr int hip_int8_kernel_probe = -2;

// Native int8 kernel for a HIP architecture: 0 gfx12 WMMA, 1 or 2 packed dot products (amd::int8_dot4_kind), 3 gfx11
// WMMA, -1 none, or hip_int8_kernel_probe. MOM_AMD_INT8_DOT4=1 selects the dot4 kernels on WMMA GPUs too (validation
// and comparison).
inline int hip_int8_kernel(const char* const architecture) {
  const char* const force_dot4 = std::getenv("MOM_AMD_INT8_DOT4");
  const bool wmma = !(force_dot4 && !std::strcmp(force_dot4, "1"));
  if (wmma && mom::amd::has_gfx12_int8_wmma(architecture)) return 0;
  if (wmma && mom::amd::has_gfx11_int8_wmma(architecture)) return 3;
  const int dot4 = mom::amd::int8_dot4_kind(architecture);
  return dot4 > 0 ? dot4 : dot4 == 0 ? -1 : hip_int8_kernel_probe;
}

// Cache file of an unlisted architecture's probe outcome (the packed-dot kind HIPRTC accepted), keyed by the HIP
// version the compiler belongs to so a newer HIPRTC probes again. Refusals are not recorded: a failed compile proves
// nothing durable, and an unlisted target without any dot instructions only costs two failed compiles per start.
inline std::filesystem::path hip_int8_probe_file(std::string architecture) {
  architecture = std::string(mom::amd::base_architecture(architecture));
  return jit_cache::file("hip-int8-probe-" + architecture + "-" + std::to_string(HIP_VERSION) + ".txt");
}

// Kernel kinds a caller tries in order: the selected one, or for an unlisted architecture the cached probe outcome,
// else dot8 then dot1 (newest instruction first). WMMA is never probed: compiling says nothing about its speed.
inline std::vector<int> hip_int8_kernel_candidates(const int kind, const char* const architecture) {
  if (kind != hip_int8_kernel_probe) return {kind};
  const std::vector<char> cached = jit_cache::read(hip_int8_probe_file(architecture));
  if (cached.size() == 1 && (cached[0] == '1' || cached[0] == '2')) return {cached[0] - '0'};
  return {2, 1};
}

// Record the packed-dot kind HIPRTC accepted for an unlisted architecture.
inline void hip_int8_probe_store(const char* const architecture, const int kind) {
  jit_cache::write(hip_int8_probe_file(architecture), {static_cast<char>('0' + kind)});
}

// Query the actual HIP architecture after the caller has established that the queue is HIP; false, with the reason,
// when the device properties are unavailable. Queue-interop errors intentionally propagate to mining callers; optional
// discovery callers may catch them and retain the ordinary profile. Keep this query shared with the worker route so
// the native/default capability boundary cannot drift.
inline bool hip_queue_architecture(sycl::queue& queue, std::string& architecture, std::string* const reason) {
  hipDevice_t device = -1;
  hipStream_t stream = nullptr;
  hipDeviceProp_t properties{};
  hip_queue_identity(queue, device, stream);
  const hipError_t properties_status = hipGetDeviceProperties(&properties, device);
  if (properties_status != hipSuccess) {
    if (reason) *reason = std::string("hipGetDeviceProperties: ") + hipGetErrorString(properties_status);
    return false;
  }
  architecture = properties.gcnArchName;
  return true;
}

// Only for optional tuning. Keep even the device query inside the fallback boundary.
template <typename IsHip, typename Predicate>
inline bool hip_tuning_enabled(sycl::queue& queue, IsHip is_hip, Predicate matches) noexcept {
  try {
    std::string architecture;
    return is_hip() && hip_queue_architecture(queue, architecture, nullptr) && matches(architecture);
  } catch (...) { return false; }
}

inline bool hip_gfx12_int8_wmma_supported(sycl::queue& queue, std::string* const reason = nullptr) {
  std::string architecture;
  if (!hip_queue_architecture(queue, architecture, reason)) return false;
  if (mom::amd::has_gfx12_int8_wmma(architecture.c_str())) return true;
  if (reason)
    *reason = "gfx12 WMMA is unavailable on " + (architecture.empty() ? "an unknown architecture" : architecture);
  return false;
}

// Whether the queue's device runs a native int8 kernel (hip_int8_kernel): WMMA or packed dot products.
inline bool hip_int8_kernel_supported(sycl::queue& queue, std::string* const reason = nullptr) {
  std::string architecture;
  if (!hip_queue_architecture(queue, architecture, reason)) return false;
  if (hip_int8_kernel(architecture.c_str()) != -1) return true;
  if (reason)
    *reason = "neither gfx12 WMMA nor packed int8 dot products are available on " +
              (architecture.empty() ? "an unknown architecture" : architecture);
  return false;
}

// Unlike HipModule::load, keep the old handles intact if device activation fails.
inline bool hip_load_module(const hipDevice_t device, hipModule_t& module, hipFunction_t& kernel,
                            const void* const image, const char* const name) {
  if (hipSetDevice(device) != hipSuccess) return false;
  if (module) (void)hipModuleUnload(module);
  module = nullptr;
  kernel = nullptr;
  if (!image || hipModuleLoadData(&module, image) != hipSuccess) {
    module = nullptr;
    return false;
  }
  if (hipModuleGetFunction(&kernel, module, name) != hipSuccess) {
    (void)hipModuleUnload(module);
    module = nullptr;
    kernel = nullptr;
    return false;
  }
  return true;
}

// Own a loaded HIP module and resolved kernel entry point on its queue's device; unloads
// partial module state if lookup fails so module handles cannot leak across failed probes.
class HipModule {
  hipModule_t module_ = nullptr;
  hipFunction_t kernel_ = nullptr;
  hipDevice_t device_ = -1;

public:
  HipModule() = default;
  HipModule(const HipModule&) = delete;
  HipModule& operator=(const HipModule&) = delete;

  ~HipModule() { reset(); }

  void reset() noexcept {
    if (device_ >= 0) (void)hipSetDevice(device_);
    if (module_) (void)hipModuleUnload(module_);
    module_ = nullptr;
    kernel_ = nullptr;
  }

  hipDevice_t device() const noexcept { return device_; }
  hipFunction_t kernel() const noexcept { return kernel_; }
  explicit operator bool() const noexcept { return kernel_ != nullptr; }

  void set_device(const hipDevice_t device) noexcept { device_ = device; }

  bool activate() const noexcept { return hipSetDevice(device_) == hipSuccess; }

  // Load a compiled code object into `device_` and resolve `kernel_name`; unload on lookup failure.
  bool load(const void* const image, const char* const kernel_name) noexcept {
    reset();
    if (!image || !activate()) return false;
    if (hipModuleLoadData(&module_, image) != hipSuccess) {
      module_ = nullptr;
      return false;
    }
    if (hipModuleGetFunction(&kernel_, module_, kernel_name) != hipSuccess) {
      reset();
      return false;
    }
    return true;
  }

  bool launch(const unsigned blocks, const unsigned threads, hipStream_t stream, void** args) const noexcept {
    return activate() &&
           hipModuleLaunchKernel(kernel_, blocks, 1, 1, threads, 1, 1, 0, stream, args, nullptr) == hipSuccess;
  }
};

// HIPRTC is optional in Engineering Mode; one compiler contract preserves each algorithm's
// portable fallback. Native builds bind the same entry points statically in every host TU.
class HiprtcApi {
#if !defined(MOM_STATIC_HIPRTC)
#if defined(_WIN32)
  HMODULE library_ = nullptr;
#else
  void* library_ = nullptr;
#endif

  template <typename T> bool load_symbol(T& output, const char* const name) {
#if defined(_WIN32)
    output = reinterpret_cast<T>(GetProcAddress(library_, name));
#else
    output = reinterpret_cast<T>(dlsym(library_, name));
#endif
    if (output) return true;
    error = std::string("missing HIPRTC symbol ") + name;
    return false;
  }
#endif

  // Bind once per process; incomplete Engineering installations stay unavailable to all callers.
  HiprtcApi() {
#if defined(MOM_STATIC_HIPRTC)
    // Native releases bind the same compiler contract to archives, including HIPRTC's built-in
    // header and static COMGR. Never search for or extract an application library in this mode.
    create_program = &hiprtcCreateProgram;
    compile_program = &hiprtcCompileProgram;
    get_log_size = &hiprtcGetProgramLogSize;
    get_log = &hiprtcGetProgramLog;
    get_code_size = &hiprtcGetCodeSize;
    get_code = &hiprtcGetCode;
    destroy_program = &hiprtcDestroyProgram;
    error_string = &hiprtcGetErrorString;
#else
#if defined(_WIN32)
    const char* const names[] = {"hiprtc.dll",     "hiprtc0701.dll", "hiprtc0700.dll",
                                 "hiprtc0604.dll", "hiprtc0603.dll", "hiprtc0507.dll"};
    for (const char* const name : names)
      if ((library_ = LoadLibraryA(name))) break;
#else
    const char* const names[] = {"libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6"};
    for (const char* const name : names)
      if ((library_ = dlopen(name, RTLD_NOW | RTLD_LOCAL))) break;
#endif
    if (!library_) {
      error = "HIPRTC library is not installed";
      return;
    }
    (void)(load_symbol(create_program, "hiprtcCreateProgram") && load_symbol(compile_program, "hiprtcCompileProgram") &&
           load_symbol(get_log_size, "hiprtcGetProgramLogSize") && load_symbol(get_log, "hiprtcGetProgramLog") &&
           load_symbol(get_code_size, "hiprtcGetCodeSize") && load_symbol(get_code, "hiprtcGetCode") &&
           load_symbol(destroy_program, "hiprtcDestroyProgram") && load_symbol(error_string, "hiprtcGetErrorString"));
#endif
  }

public:
  HiprtcApi(const HiprtcApi&) = delete;
  HiprtcApi& operator=(const HiprtcApi&) = delete;

  decltype(&hiprtcCreateProgram) create_program = nullptr;
  decltype(&hiprtcCompileProgram) compile_program = nullptr;
  decltype(&hiprtcGetProgramLogSize) get_log_size = nullptr;
  decltype(&hiprtcGetProgramLog) get_log = nullptr;
  decltype(&hiprtcGetCodeSize) get_code_size = nullptr;
  decltype(&hiprtcGetCode) get_code = nullptr;
  decltype(&hiprtcDestroyProgram) destroy_program = nullptr;
  decltype(&hiprtcGetErrorString) error_string = nullptr;
  std::string error;

  bool available() const {
    return create_program && compile_program && get_log_size && get_log && get_code_size && get_code &&
           destroy_program && error_string;
  }

  static HiprtcApi& instance() {
    static HiprtcApi api;
    return api;
  }
};

using HiprtcProgram = RtcProgram<HiprtcApi, hiprtcProgram>;

// Compile a native int8 kernel source and destroy its HIPRTC program before the caller loads the module. A probe
// compile that may be refused (report_failure false) stays quiet.
inline std::vector<char> compileHipKernel(HiprtcApi& api, const char* source, const char* programName,
                                          const char* architecture, const char* algorithm,
                                          const bool report_failure = true,
                                          const std::vector<std::string>& extra_options = std::vector<std::string>()) {
  std::string arch = architecture;
  if (const size_t colon = arch.find(':'); colon != std::string::npos) arch.resize(colon);
  const std::string arch_option = "--offload-arch=" + arch;
  std::vector<const char*> options{"-O3", "--std=c++17", arch_option.c_str()};
  for (const auto& option : extra_options) options.push_back(option.c_str());

  return compile_rtc_binary<HiprtcApi, hiprtcProgram>(
      api, HIPRTC_SUCCESS, source, programName, 0, nullptr, nullptr, static_cast<int>(options.size()), options.data(),
      api.get_code_size, api.get_code, std::numeric_limits<size_t>::max(), nullptr, "compile", nullptr, nullptr,
      nullptr, [&](const char* const operation, const hiprtcResult, const hiprtcProgram program) {
    if (operation && report_failure)
      std::fprintf(stderr, "%s HIP kernel compile failed: %s\n", algorithm, rtc_program_log(api, program).c_str());
  });
}

} // namespace mom

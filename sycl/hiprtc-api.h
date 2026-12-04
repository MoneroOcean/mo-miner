// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include "../runtime/system-driver.h"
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
// WMMA, -1 none, or hip_int8_kernel_probe. Test-only: MOM_AMD_INT8_DOT4=1 selects the dot4 kernels on WMMA GPUs too, and
// =0 forces the portable routes, so RDNA4 validates the routes earlier GPUs take.
inline int hip_int8_kernel(const char* const architecture) {
  const char* const force_dot4 = std::getenv("MOM_AMD_INT8_DOT4");
  if (force_dot4 && !std::strcmp(force_dot4, "0")) return -1;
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

// Why a HIP device needs the known-answer self-check before mining (miner/self-check.js), or "" when its runtime and
// architecture combination was validated on hardware: a Windows fallback or untested HIP driver, an architecture
// missing from MoM's table (admitted by compile probes), or a GCN architecture.
inline std::string hip_self_check_reason(sycl::queue& queue) {
  std::string architecture;
  if (!hip_queue_architecture(queue, architecture, nullptr)) return {};
  const std::string base(mom::amd::base_architecture(architecture));
  std::string why;
#if defined(_WIN32)
  // The release's loader names the DLL it chose (runtime/system-driver.h). Engineering builds import the HIP 7 SDK's
  // amdhip64_7.dll directly and set no name, so they never run a fallback driver.
  const char* const driver = mom::runtime::windowsHipDriverName ? mom::runtime::windowsHipDriverName : "amdhip64_7.dll";
  if (std::strcmp(driver, "amdhip64_7.dll")) why = "fallback HIP driver";
#else
  const char* const driver = "bundled ROCm";
#endif
  if (mom::amd::int8_dot4_kind(base) == -1 && !mom::amd::has_gfx12_int8_wmma(base))
    why += why.empty() ? "architecture not in MoM's table" : ", architecture not in MoM's table";
  else if (base.size() == 6 && (base[3] == '7' || base[3] == '8' || base[3] == '9'))
    why += why.empty() ? "GCN architecture" : ", GCN architecture";
  if (why.empty()) return {};
  int version = 0;
  if (hipDriverGetVersion(&version) != hipSuccess) version = 0;
  return base + " on " + driver + " (HIP " + std::to_string(version / 10000000) + "." +
         std::to_string(version / 100000 % 100) + "): " + why;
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

// MOM_HIP_CODE_OBJECT_VERSION=4|5|6 sets the code object version of every HIP kernel MoM compiles for drivers older
// than the compilers' default (V6). Internal: only the Windows HIP 5 adapter sets it, to 4 (runtime/windows-hip-
// driver.h), and tests use it to build V4 on newer drivers. Unset (HIP 6/7), the option is empty.
inline std::string hip_code_object_option() {
  const char* const version = std::getenv("MOM_HIP_CODE_OBJECT_VERSION");
  if (!version || version[0] < '4' || version[0] > '6' || version[1]) return {};
  return std::string("-mcode-object-version=") + version[0];
}

// Compile a native int8 kernel source and destroy its HIPRTC program before the caller loads the module. A probe
// compile that may be refused (report_failure false) stays quiet.
inline std::vector<char> compileHipKernel(HiprtcApi& api, const char* source, const char* programName,
                                          const char* architecture, const char* algorithm,
                                          const bool report_failure = true,
                                          const std::vector<std::string>& extra_options = std::vector<std::string>()) {
  std::string arch = architecture;
  if (const size_t colon = arch.find(':'); colon != std::string::npos) arch.resize(colon);
  const std::string arch_option = "--offload-arch=" + arch, object_option = hip_code_object_option();
  std::vector<const char*> options{"-O3", "--std=c++17", arch_option.c_str()};
  for (const auto& option : extra_options) options.push_back(option.c_str());
  if (!object_option.empty()) options.push_back(object_option.c_str());

  HiprtcProgram program(api);
  if (api.create_program(program.address(), source, programName, 0, nullptr, nullptr) != HIPRTC_SUCCESS) return {};
  if (api.compile_program(program.get(), static_cast<int>(options.size()), options.data()) != HIPRTC_SUCCESS) {
    size_t size = 0;
    api.get_log_size(program.get(), &size);
    std::string log(size, '\0');
    if (size) api.get_log(program.get(), log.data());
    if (report_failure) std::fprintf(stderr, "%s HIP kernel compile failed: %s\n", algorithm, log.c_str());
    return {};
  }
  size_t size = 0;
  if (api.get_code_size(program.get(), &size) != HIPRTC_SUCCESS || !size) return {};
  std::vector<char> code(size);
  if (api.get_code(program.get(), code.data()) != HIPRTC_SUCCESS) return {};
  return code;
}

} // namespace mom

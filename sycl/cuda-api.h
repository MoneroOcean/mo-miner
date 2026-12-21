// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#if (defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)) && !defined(__SYCL_DEVICE_ONLY__)

#include <cuda.h>
#if defined(MOM_EMBEDDED_CUDA_IMAGES)
#include "cuda-images.h"
#else
#include "nvrtc-api.h"
#endif

#include "../runtime/system-driver.h"
#include <cstdio>
#include <stdexcept>
#include <string>

namespace mom {

// Process-lifetime driver entrypoints; optional acceleration must check availability before use.
class CudaDriverApi {
  template <typename T> bool load_symbol(T& output, const char* const name) {
    output = runtime::systemDriverSymbol<runtime::SystemDriver::cuda, T>(name);
    if (output) return true;
    error = std::string("missing CUDA driver symbol ") + name;
    return false;
  }

  // Load required calls first, then optional extended calls without losing basic driver support.
  CudaDriverApi() {
    // The shared loader pins the process-lifetime driver (System32 only on Windows).
    if (!runtime::systemDriverLibrary<runtime::SystemDriver::cuda>()) {
      error = "the CUDA driver library is not installed";
      return;
    }
    const bool basic = load_symbol(init, "cuInit") && load_symbol(driver_version, "cuDriverGetVersion") &&
                       load_symbol(device_attribute, "cuDeviceGetAttribute") &&
                       load_symbol(retain_primary, "cuDevicePrimaryCtxRetain") &&
                       load_symbol(release_primary, "cuDevicePrimaryCtxRelease") &&
                       load_symbol(set_current, "cuCtxSetCurrent") && load_symbol(module_load, "cuModuleLoadData") &&
                       load_symbol(module_unload, "cuModuleUnload") &&
                       load_symbol(module_function, "cuModuleGetFunction") && load_symbol(launch, "cuLaunchKernel") &&
                       load_symbol(event_create, "cuEventCreate") && load_symbol(event_destroy, "cuEventDestroy") &&
                       load_symbol(event_record, "cuEventRecord") && load_symbol(event_query, "cuEventQuery") &&
                       load_symbol(error_string, "cuGetErrorString");
    if (basic) {
      (void)(load_symbol(synchronize, "cuCtxSynchronize") && load_symbol(function_attribute, "cuFuncSetAttribute") &&
             load_symbol(event_elapsed, "cuEventElapsedTime"));
      // The _v2 entry points: the unversioned cuMemGetInfo reports 32-bit sizes.
      (void)(load_symbol(memory_info, "cuMemGetInfo_v2") && load_symbol(push_current, "cuCtxPushCurrent_v2") &&
             load_symbol(pop_current, "cuCtxPopCurrent_v2"));
    }
  }

public:
  CudaDriverApi(const CudaDriverApi&) = delete;
  CudaDriverApi& operator=(const CudaDriverApi&) = delete;

  decltype(&cuInit) init = nullptr;
  decltype(&cuDriverGetVersion) driver_version = nullptr;
  decltype(&cuDeviceGetAttribute) device_attribute = nullptr;
  decltype(&cuDevicePrimaryCtxRetain) retain_primary = nullptr;
  decltype(&cuDevicePrimaryCtxRelease) release_primary = nullptr;
  decltype(&cuCtxSetCurrent) set_current = nullptr;
  decltype(&cuCtxSynchronize) synchronize = nullptr;
  decltype(&cuModuleLoadData) module_load = nullptr;
  decltype(&cuModuleUnload) module_unload = nullptr;
  decltype(&cuModuleGetFunction) module_function = nullptr;
  decltype(&cuFuncSetAttribute) function_attribute = nullptr;
  decltype(&cuLaunchKernel) launch = nullptr;
  decltype(&cuEventCreate) event_create = nullptr;
  decltype(&cuEventDestroy) event_destroy = nullptr;
  decltype(&cuEventRecord) event_record = nullptr;
  decltype(&cuEventQuery) event_query = nullptr;
  decltype(&cuEventElapsedTime) event_elapsed = nullptr;
  decltype(&cuGetErrorString) error_string = nullptr;
  decltype(&cuMemGetInfo) memory_info = nullptr;
  decltype(&cuCtxPushCurrent) push_current = nullptr;
  decltype(&cuCtxPopCurrent) pop_current = nullptr;
  std::string error;

  bool basic_available() const {
    return init && driver_version && device_attribute && retain_primary && release_primary && set_current &&
           module_load && module_unload && module_function && launch && event_create && event_destroy && event_record &&
           event_query && error_string;
  }

  bool extended_available() const { return basic_available() && synchronize && function_attribute && event_elapsed; }

  bool memory_info_available() const { return basic_available() && memory_info && push_current && pop_current; }

  static CudaDriverApi& instance() {
    // The process owns the compiler/driver libraries. Do not unload them underneath live SYCL state.
    static CudaDriverApi api;
    return api;
  }
};

// Preserve the failing native operation in a recoverable host exception.
inline void cuda_check(CudaDriverApi& api, const CUresult status, const char* const operation) {
  if (status == CUDA_SUCCESS) return;
  const char* detail = nullptr;
  if (api.error_string) (void)api.error_string(status, &detail);
  throw std::string(operation) + ": " + (detail ? detail : "CUDA driver error");
}

// CUDA 13 compilers emit CUBINs with ELF OS/ABI 0x41 and ABI version 8. An older driver can crash on one in
// cuModuleLoadData instead of returning an error: driver 550 (CUDA 12.4) took SIGSEGV on NVRTC 13.2 and nvcc 13.2
// sm_86 CUBINs on an RTX 3060, while CUDA 12 CUBINs (0x33, version 7) loaded and CUDA 13 PTX failed cleanly.
// Returns the CUDA major release a driver needs for the image, or 0 when nothing in it says so.
inline int cuda_image_major(const void* const image, const size_t size) {
  // Anything short of a whole ELF identification keeps the previous behavior (load it): the images come from the
  // build or from NVRTC, the driver reports malformed ones as errors, and only a recognised CUDA 13 header crashed.
  const auto* const bytes = static_cast<const unsigned char*>(image);
  if (!bytes || size < 16 || bytes[0] != 0x7f || bytes[1] != 'E' || bytes[2] != 'L' || bytes[3] != 'F') return 0;
  return bytes[7] == 0x41 || bytes[8] >= 8 ? 13 : 0;
}

// Whether a driver, as cuDriverGetVersion reports it (12040 for CUDA 12.4), can load an image needing CUDA `major`.
inline bool cuda_driver_loads(const int driver_version, const int major) { return driver_version / 1000 >= major; }

#if !defined(MOM_EMBEDDED_CUDA_IMAGES)
// A compiler's images carry its major release, so refuse it before compiling or loading a cached image.
inline void require_nvrtc_driver(NvrtcApi& api, const int driver_version, const char* const algorithm) {
  int major = 0, minor = 0;
  if (!api.version || api.version(&major, &minor) != NVRTC_SUCCESS || major <= 0)
    throw std::runtime_error(std::string(algorithm) + " cannot match an unversioned NVRTC to the CUDA driver");
  if (!cuda_driver_loads(driver_version, major))
    throw std::runtime_error(std::string(algorithm) + " NVRTC " + std::to_string(major) + "." + std::to_string(minor) +
                             " is newer than the CUDA " + std::to_string(driver_version / 1000) + "." +
                             std::to_string(driver_version % 1000 / 10) + " driver");
}
#else
// Retry only image/target compatibility failures. Resource, context, argument, and driver-JIT
// failures are operational errors and must not be hidden by trying a different PTX image.
inline bool cuda_image_retryable(const CUresult status) {
  return status == CUDA_ERROR_INVALID_IMAGE || status == CUDA_ERROR_NO_BINARY_FOR_GPU ||
         status == CUDA_ERROR_INVALID_PTX || status == CUDA_ERROR_UNSUPPORTED_PTX_VERSION;
}

// Skip an image the driver cannot load (a CUDA 13 CUBIN on an older driver) for the next candidate, the NVRTC 12.6
// compute_80 PTX, with one notice.
template <typename Loader>
CUresult cuda_load_image_candidates(const cuda_images::Candidates& candidates, CUmodule* module, Loader&& loader,
                                    const int driver_version, const char* const algorithm) {
  if (!module) return CUDA_ERROR_INVALID_VALUE;
  *module = nullptr;
  const cuda_images::Blob* const images[] = {&candidates.primary, &candidates.compatibility};
  CUresult last_status = CUDA_ERROR_INVALID_IMAGE;
  bool attempted = false;
  for (const cuda_images::Blob* const image : images) {
    if (!image->data || !image->size) continue;
    if (const int major = cuda_image_major(image->data, image->size); !cuda_driver_loads(driver_version, major)) {
      std::fprintf(stderr, "%s: skipping its CUDA %d sm_%d image on the CUDA %d.%d driver\n", algorithm, major,
                   image->arch, driver_version / 1000, driver_version % 1000 / 10);
      continue;
    }
    attempted = true;
    last_status = loader(module, image->data);
    if (last_status == CUDA_SUCCESS) return last_status;
    *module = nullptr;
    if (!cuda_image_retryable(last_status)) return last_status;
  }
  return attempted ? last_status : CUDA_ERROR_INVALID_IMAGE;
}
#endif

// Manually launched work is invisible to SYCL queue drains. Retire it on an error before callers
// can reuse/free its buffers; the cleanup status must not replace the original driver failure.
// Native callers require synchronize before submitting work. Successful calls never synchronize.
inline void cuda_check_submitted(CudaDriverApi& api, const CUresult status, const char* const operation) {
  if (status != CUDA_SUCCESS) (void)api.synchronize();
  cuda_check(api, status, operation);
}

} // namespace mom

#endif

// Native Windows binds HIP to the installed AMD display driver, never a bundled runtime.
#pragma once
#ifndef _WIN32
#error The HIP system-driver bridge is Windows-only; Linux HIP remains statically linked.
#endif
#include "system-driver.h"
#include <hip/hip_runtime_api.h>
#include <hip/hip_deprecated.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <tuple>
#include <type_traits>

// Every HIP export the release imports, generated with its bindings (scripts/native-windows-driver.js).
extern "C" const char* const mom_hip_import_names[];
extern "C" const unsigned mom_hip_import_count;

namespace mom::runtime {
// HIP 5 (amdhip64.dll, the newest HIP of the Polaris/Vega driver) differs from HIP 6/7 in two of MoM's imports: it has
// hipGetDeviceProperties with the HIP 5 structure (the SDK's hipDeviceProp_tR0000, layout identical to HIP 5.7.1's)
// instead of hipGetDevicePropertiesR0600, and it numbers hipMemoryType differently. Every other import keeps its
// signature, structure layouts and enum/flag values (header comparison of HIP 5.7.1 against 7.1.1). Its runtime
// knows code object metadata up to V5 but not V5's hidden_dynamic_lds_size argument (its metadata reader skips unknown
// kinds, leaving that argument unset), so every kernel for it is V4, whose arguments it knows: admitting it sets
// MOM_HIP_CODE_OBJECT_VERSION=4, which MoM's HIPRTC and AdaptiveCpp compiles read. That variable
// is internal (tests also use it to build V4 on newer drivers); HIP 6/7 never set it and keep the default version.

// Fill the HIP 6 structure from HIP 5's: every field the two share (all of HIP 5's but gcnArch); the rest stay zero.
inline void windowsHip5Properties(const hipDeviceProp_tR0000& legacy, hipDeviceProp_t& properties) {
  properties = hipDeviceProp_t{};
  const auto copy = [](auto& to, const auto& from) {
    static_assert(sizeof to == sizeof from, "a HIP 5 device property changed size");
    std::memcpy(&to, &from, sizeof from);
  };
  copy(properties.name, legacy.name);
  copy(properties.totalGlobalMem, legacy.totalGlobalMem);
  copy(properties.sharedMemPerBlock, legacy.sharedMemPerBlock);
  copy(properties.regsPerBlock, legacy.regsPerBlock);
  copy(properties.warpSize, legacy.warpSize);
  copy(properties.maxThreadsPerBlock, legacy.maxThreadsPerBlock);
  copy(properties.maxThreadsDim, legacy.maxThreadsDim);
  copy(properties.maxGridSize, legacy.maxGridSize);
  copy(properties.clockRate, legacy.clockRate);
  copy(properties.memoryClockRate, legacy.memoryClockRate);
  copy(properties.memoryBusWidth, legacy.memoryBusWidth);
  copy(properties.totalConstMem, legacy.totalConstMem);
  copy(properties.major, legacy.major);
  copy(properties.minor, legacy.minor);
  copy(properties.multiProcessorCount, legacy.multiProcessorCount);
  copy(properties.l2CacheSize, legacy.l2CacheSize);
  copy(properties.maxThreadsPerMultiProcessor, legacy.maxThreadsPerMultiProcessor);
  copy(properties.computeMode, legacy.computeMode);
  copy(properties.clockInstructionRate, legacy.clockInstructionRate);
  copy(properties.arch, legacy.arch);
  copy(properties.concurrentKernels, legacy.concurrentKernels);
  copy(properties.pciDomainID, legacy.pciDomainID);
  copy(properties.pciBusID, legacy.pciBusID);
  copy(properties.pciDeviceID, legacy.pciDeviceID);
  copy(properties.maxSharedMemoryPerMultiProcessor, legacy.maxSharedMemoryPerMultiProcessor);
  copy(properties.isMultiGpuBoard, legacy.isMultiGpuBoard);
  copy(properties.canMapHostMemory, legacy.canMapHostMemory);
  copy(properties.gcnArchName, legacy.gcnArchName);
  copy(properties.integrated, legacy.integrated);
  copy(properties.cooperativeLaunch, legacy.cooperativeLaunch);
  copy(properties.cooperativeMultiDeviceLaunch, legacy.cooperativeMultiDeviceLaunch);
  copy(properties.maxTexture1DLinear, legacy.maxTexture1DLinear);
  copy(properties.maxTexture1D, legacy.maxTexture1D);
  copy(properties.maxTexture2D, legacy.maxTexture2D);
  copy(properties.maxTexture3D, legacy.maxTexture3D);
  copy(properties.hdpMemFlushCntl, legacy.hdpMemFlushCntl);
  copy(properties.hdpRegFlushCntl, legacy.hdpRegFlushCntl);
  copy(properties.memPitch, legacy.memPitch);
  copy(properties.textureAlignment, legacy.textureAlignment);
  copy(properties.texturePitchAlignment, legacy.texturePitchAlignment);
  copy(properties.kernelExecTimeoutEnabled, legacy.kernelExecTimeoutEnabled);
  copy(properties.ECCEnabled, legacy.ECCEnabled);
  copy(properties.tccDriver, legacy.tccDriver);
  copy(properties.cooperativeMultiDeviceUnmatchedFunc, legacy.cooperativeMultiDeviceUnmatchedFunc);
  copy(properties.cooperativeMultiDeviceUnmatchedGridDim, legacy.cooperativeMultiDeviceUnmatchedGridDim);
  copy(properties.cooperativeMultiDeviceUnmatchedBlockDim, legacy.cooperativeMultiDeviceUnmatchedBlockDim);
  copy(properties.cooperativeMultiDeviceUnmatchedSharedMem, legacy.cooperativeMultiDeviceUnmatchedSharedMem);
  copy(properties.isLargeBar, legacy.isLargeBar);
  copy(properties.asicRevision, legacy.asicRevision);
  copy(properties.managedMemory, legacy.managedMemory);
  copy(properties.directManagedMemAccessFromHost, legacy.directManagedMemAccessFromHost);
  copy(properties.concurrentManagedAccess, legacy.concurrentManagedAccess);
  copy(properties.pageableMemoryAccess, legacy.pageableMemoryAccess);
  copy(properties.pageableMemoryAccessUsesHostPageTables, legacy.pageableMemoryAccessUsesHostPageTables);
}

// HIP 5 numbers memory types Host 0, Device 1, Array 2, Unified 3, Managed 4; HIP 6 follows CUDA's numbering.
inline hipMemoryType windowsHip5MemoryType(const int legacy) {
  constexpr hipMemoryType types[] = {hipMemoryTypeHost, hipMemoryTypeDevice, hipMemoryTypeArray, hipMemoryTypeUnified,
                                     hipMemoryTypeManaged};
  return legacy >= 0 && legacy < static_cast<int>(std::size(types)) ? types[legacy] : hipMemoryTypeUnregistered;
}

// HIP 5 and an untested newer major must export every import (HIP 5: its own device query instead of
// hipGetDevicePropertiesR0600), report their versions (HIP 5: major 5) and answer one device query and a memory round
// trip plausibly before MoM uses them; then they are named once. A driver rejected before any call is unloaded; once a
// call has run, its runtime may own threads, so a driver failing the self-check stays loaded but unused.
inline bool windowsHipAdmit(const HMODULE library, const char* const name, const bool legacy) {
  bool called = false;
  const char* const kind = legacy ? "HIP 5" : "untested HIP";
  const auto reject = [library, name, kind, &called](const char* const reason, const char* const detail) {
    std::fprintf(stderr, "MoM: ignoring %s driver %s: %s%s\n", kind, name, reason, detail);
    if (!called) FreeLibrary(library);
    return false;
  };
  for (unsigned index = 0; index < mom_hip_import_count; ++index)
    if (!(legacy && !std::strcmp(mom_hip_import_names[index], "hipGetDevicePropertiesR0600")) &&
        !GetProcAddress(library, mom_hip_import_names[index]))
      return reject("missing export ", mom_hip_import_names[index]);
  const auto bind = [library](auto& function, const char* const export_name) {
    function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(GetProcAddress(library, export_name));
    return function != nullptr;
  };
  decltype(&::hipRuntimeGetVersion) runtime_version = nullptr;
  decltype(&::hipDriverGetVersion) driver_version = nullptr;
  decltype(&::hipGetDeviceCount) device_count = nullptr;
  decltype(&::hipGetDeviceProperties) device_properties = nullptr;
  hipError_t (*legacy_properties)(hipDeviceProp_tR0000*, int) = nullptr;
  decltype(&::hipSetDevice) set_device = nullptr;
  decltype(&::hipMalloc) allocate = nullptr;
  decltype(&::hipMemcpy) copy = nullptr;
  decltype(&::hipFree) release = nullptr;
  if (!bind(runtime_version, "hipRuntimeGetVersion") || !bind(driver_version, "hipDriverGetVersion") ||
      !bind(device_count, "hipGetDeviceCount") ||
      !(legacy ? bind(legacy_properties, "hipGetDeviceProperties")
               : bind(device_properties, "hipGetDevicePropertiesR0600")) ||
      !bind(set_device, "hipSetDevice") || !bind(allocate, "hipMalloc") || !bind(copy, "hipMemcpy") ||
      !bind(release, "hipFree"))
    return reject("missing self-check export", "");
  int runtime = 0, driver = 0, devices = 0;
  called = true;
  if (runtime_version(&runtime) != hipSuccess || driver_version(&driver) != hipSuccess || runtime <= 0)
    return reject("no runtime/driver version", "");
  if (legacy && runtime / 10000000 != 5) return reject("not a HIP 5 runtime", "");
  hipDeviceProp_t properties{};
  hipError_t queried = hipErrorNoDevice;
  if (device_count(&devices) == hipSuccess && devices >= 1) {
    if (legacy) {
      hipDeviceProp_tR0000 legacy_device{};
      if ((queried = legacy_properties(&legacy_device, 0)) == hipSuccess)
        windowsHip5Properties(legacy_device, properties);
    } else {
      queried = device_properties(&properties, 0);
    }
  }
  if (queried != hipSuccess || std::strncmp(properties.gcnArchName, "gfx", 3) ||
      (properties.warpSize != 32 && properties.warpSize != 64) || !properties.totalGlobalMem)
    return reject("implausible device query", "");
  unsigned sent[256], received[256] = {};
  for (unsigned index = 0; index < 256; ++index) sent[index] = index * 2654435761u + 1u;
  void* buffer = nullptr;
  const bool copied = set_device(0) == hipSuccess && allocate(&buffer, sizeof sent) == hipSuccess && buffer &&
                      copy(buffer, sent, sizeof sent, hipMemcpyHostToDevice) == hipSuccess &&
                      copy(received, buffer, sizeof received, hipMemcpyDeviceToHost) == hipSuccess;
  if (buffer) (void)release(buffer);
  if (!copied || std::memcmp(sent, received, sizeof sent)) return reject("device memory round trip failed", "");
  if (legacy) {
    windowsHipLegacy = true;
    _putenv_s("MOM_HIP_CODE_OBJECT_VERSION", "4"); // HIP 5 loads nothing newer (see above)
    std::fprintf(stderr, "MoM: using HIP 5 driver %s (v%d.%d) through MoM's HIP 5 adapter\n", name, runtime / 10000000,
                 runtime / 100000 % 100);
  } else {
    std::fprintf(stderr, "MoM: using untested HIP driver %s (v%d.%d); report problems\n", name, runtime / 10000000,
                 runtime / 100000 % 100);
  }
  return true;
}

template <class Signature> struct WindowsHipCall;

// Generated __imp_ bindings retain the official SDK signature. Nothing loads during static initialization: the first
// actual HIP call resolves only System32 (HIP 7, HIP 6.4, HIP 5 through its adapters, then an admitted newer major) and
// caches success/failure for process lifetime. Absent drivers/exports must never fabricate successful GPU operations.
template <class Result, class... Args> struct WindowsHipCall<Result (*)(Args...)> {
  template <const char* Name> static Result call(Args... args) {
    static const auto function = systemDriverSymbol<SystemDriver::hip, Result (*)(Args...)>(Name);
    using Function = Result (*)(Args...);
    if constexpr (std::is_same_v<Function, decltype(&::hipGetDeviceProperties)>) {
      if (windowsHipLegacy) {
        static const auto query =
            systemDriverSymbol<SystemDriver::hip, hipError_t (*)(hipDeviceProp_tR0000*, int)>("hipGetDeviceProperties");
        const auto [properties, device] = std::tuple<Args...>(args...);
        hipDeviceProp_tR0000 legacy{};
        const hipError_t status = properties ? query(&legacy, device) : hipErrorInvalidValue;
        if (status == hipSuccess) windowsHip5Properties(legacy, *properties);
        return status;
      }
    } else if constexpr (std::is_same_v<Function, decltype(&::hipPointerGetAttributes)>) {
      if (windowsHipLegacy && function) {
        const hipError_t status = function(args...);
        const auto [attributes, pointer] = std::tuple<Args...>(args...);
        (void)pointer;
        if (status == hipSuccess && attributes)
          attributes->type = windowsHip5MemoryType(static_cast<int>(attributes->type));
        return status;
      }
    }
    if (function) return function(args...);
    if constexpr (std::is_same_v<Result, hipError_t>) return hipErrorNoDevice;
    else if constexpr (std::is_same_v<Result, const char*>) return windowsHipDriverMissing;
    else
      static_assert(std::is_same_v<Result, hipError_t>, "Review the missing-driver fallback for this HIP result type");
  }
};
} // namespace mom::runtime

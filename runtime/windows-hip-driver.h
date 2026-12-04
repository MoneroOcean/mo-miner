// Native Windows binds HIP to the installed AMD display driver, never a bundled runtime.
#pragma once
#ifndef _WIN32
#error The HIP system-driver bridge is Windows-only; Linux HIP remains statically linked.
#endif
#include "system-driver.h"
#include <hip/hip_runtime_api.h>
#include <cstdio>
#include <cstring>
#include <type_traits>

// Every HIP export the release imports, generated with its bindings (scripts/native-windows-driver.js).
extern "C" const char* const mom_hip_import_names[];
extern "C" const unsigned mom_hip_import_count;

namespace mom::runtime {
// An untested newer HIP major must export every import, report its versions and answer one device query and a memory
// round trip plausibly before MoM uses it, and then it is named once. A driver rejected before any call is unloaded;
// once a call has run, its runtime may own threads, so a driver failing the self-check stays loaded but unused.
inline bool windowsHipAdmitUntested(const HMODULE library, const char* const name) {
  bool called = false;
  const auto reject = [library, name, &called](const char* const reason, const char* const detail) {
    std::fprintf(stderr, "MoM: ignoring untested HIP driver %s: %s%s\n", name, reason, detail);
    if (!called) FreeLibrary(library);
    return false;
  };
  for (unsigned index = 0; index < mom_hip_import_count; ++index)
    if (!GetProcAddress(library, mom_hip_import_names[index]))
      return reject("missing export ", mom_hip_import_names[index]);
  const auto bind = [library](auto& function, const char* const export_name) {
    function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(GetProcAddress(library, export_name));
    return function != nullptr;
  };
  decltype(&::hipRuntimeGetVersion) runtime_version = nullptr;
  decltype(&::hipDriverGetVersion) driver_version = nullptr;
  decltype(&::hipGetDeviceCount) device_count = nullptr;
  decltype(&::hipGetDeviceProperties) device_properties = nullptr;
  decltype(&::hipSetDevice) set_device = nullptr;
  decltype(&::hipMalloc) allocate = nullptr;
  decltype(&::hipMemcpy) copy = nullptr;
  decltype(&::hipFree) release = nullptr;
  if (!bind(runtime_version, "hipRuntimeGetVersion") || !bind(driver_version, "hipDriverGetVersion") ||
      !bind(device_count, "hipGetDeviceCount") || !bind(device_properties, "hipGetDevicePropertiesR0600") ||
      !bind(set_device, "hipSetDevice") || !bind(allocate, "hipMalloc") || !bind(copy, "hipMemcpy") ||
      !bind(release, "hipFree"))
    return reject("missing self-check export", "");
  int runtime = 0, driver = 0, devices = 0;
  called = true;
  if (runtime_version(&runtime) != hipSuccess || driver_version(&driver) != hipSuccess || runtime <= 0)
    return reject("no runtime/driver version", "");
  hipDeviceProp_t properties{};
  if (device_count(&devices) != hipSuccess || devices < 1 || device_properties(&properties, 0) != hipSuccess ||
      std::strncmp(properties.gcnArchName, "gfx", 3) || (properties.warpSize != 32 && properties.warpSize != 64) ||
      !properties.totalGlobalMem)
    return reject("implausible device query", "");
  unsigned sent[256], received[256] = {};
  for (unsigned index = 0; index < 256; ++index) sent[index] = index * 2654435761u + 1u;
  void* buffer = nullptr;
  const bool copied = set_device(0) == hipSuccess && allocate(&buffer, sizeof sent) == hipSuccess && buffer &&
                      copy(buffer, sent, sizeof sent, hipMemcpyHostToDevice) == hipSuccess &&
                      copy(received, buffer, sizeof received, hipMemcpyDeviceToHost) == hipSuccess;
  if (buffer) (void)release(buffer);
  if (!copied || std::memcmp(sent, received, sizeof sent)) return reject("device memory round trip failed", "");
  std::fprintf(stderr, "MoM: using untested HIP driver %s (v%d.%d); report problems\n", name, runtime / 10000000,
               runtime / 100000 % 100);
  return true;
}

template <class Signature> struct WindowsHipCall;

// Generated __imp_ bindings retain the official SDK signature. Nothing loads during static initialization: the first
// actual HIP call resolves only System32 (HIP 7, HIP 6.4, then an admitted newer major) and caches success/failure for
// process lifetime. Absent drivers/exports must never fabricate successful GPU operations.
template <class Result, class... Args> struct WindowsHipCall<Result (*)(Args...)> {
  template <const char* Name> static Result call(Args... args) {
    static const auto function = systemDriverSymbol<SystemDriver::hip, Result (*)(Args...)>(Name);
    if (function) return function(args...);
    if constexpr (std::is_same_v<Result, hipError_t>) return hipErrorNoDevice;
    else if constexpr (std::is_same_v<Result, const char*>) return windowsHipDriverMissing;
    else
      static_assert(std::is_same_v<Result, hipError_t>, "Review the missing-driver fallback for this HIP result type");
  }
};
} // namespace mom::runtime

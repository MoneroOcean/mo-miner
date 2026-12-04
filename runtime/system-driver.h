// Fixed system-driver identities only. Never admit an application runtime or user-supplied path.
#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <cstdio>
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace mom::runtime {
enum class SystemDriver {
  cuda,
  nvml
#ifdef _WIN32
  // Windows ships this API with the display driver. Linux's HIP runtime is an application
  // component and must stay static; do not add a corresponding Linux loader exception.
  ,
  hip
#endif
};

#ifdef _WIN32
// Printed when no HIP system driver loads: name the driver branch each Radeon generation needs.
inline constexpr char windowsHipDriverMissing[] =
    "AMD HIP system driver is unavailable: MoM needs amdhip64_7.dll (HIP 7, AMD driver for RDNA3/RDNA4), "
    "amdhip64_6.dll (HIP 6.4, current AMD driver for RDNA1/RDNA2) or amdhip64.dll (HIP 5.7, Polaris/Vega driver)";
// Gate for HIP 5 (legacy) and untested newer majors, defined with the HIP bridge (windows-hip-driver.h), its only
// user. Admitting HIP 5 sets windowsHipLegacy, which routes the imports HIP 6 changed through adapters.
inline bool windowsHipAdmit(HMODULE library, const char* name, bool legacy);
// True when the controller's isolated probe refused the fallback driver (defined with the HIP bridge).
inline bool windowsHipRefused();
inline bool windowsHipLegacy = false;
// The HIP driver DLL in use, for the known-answer self-check's reasons (sycl/hiprtc-api.h).
inline const char* windowsHipDriverName = nullptr;
#endif

// Keep modules alive through all queue/allocator/compiler shutdown. Failed lookups remain failed
// for this process; neither a stale pointer nor an unrelated globally exported shim is callable.
template <SystemDriver Driver> auto systemDriverLibrary() {
#ifdef _WIN32
  static const HMODULE library = [] {
    const auto load = [](const char* name) { return LoadLibraryExA(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32); };
    if constexpr (Driver == SystemDriver::cuda) return load("nvcuda.dll");
    else if constexpr (Driver == SystemDriver::nvml) return load("nvml.dll");
    else {
      // HIP 7 (RDNA3/RDNA4 driver) first, then HIP 6.4 (the RDNA1/RDNA2 driver ships only that; its exports,
      // signatures, structure layouts and enum values equal HIP 7.1's for every call MoM imports), then HIP 5.7 (the
      // Polaris/Vega driver), whose differences the bridge adapts. A newer major is likely an ABI break, so
      // amdhip64_8..15.dll are a last resort; HIP 5 and those must pass windowsHipAdmit.
      if (windowsHipRefused()) return HMODULE{};
      for (const char* const name : {"amdhip64_7.dll", "amdhip64_6.dll"})
        if (const HMODULE hip = load(name)) return windowsHipDriverName = name, hip;
      if (const HMODULE hip = load("amdhip64.dll"); hip && windowsHipAdmit(hip, "amdhip64.dll", true))
        return windowsHipDriverName = "amdhip64.dll", hip;
      for (int major = 8; major <= 15; ++major) {
        static char name[sizeof "amdhip64_15.dll"];
        std::snprintf(name, sizeof name, "amdhip64_%d.dll", major);
        if (const HMODULE hip = load(name); hip && windowsHipAdmit(hip, name, false))
          return windowsHipDriverName = name, hip;
      }
      // Without a driver HIP device discovery just finds no GPU; say once which driver is missing.
      std::fprintf(stderr, "%s\n", windowsHipDriverMissing);
      return HMODULE{};
    }
  }();
#else
  static void* const library =
      dlopen(Driver == SystemDriver::cuda ? "libcuda.so.1" : "libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
  return library;
}

// Exact typed wrappers cache the result, so this lookup never enters a hot dispatch loop.
template <SystemDriver Driver, class Function> Function systemDriverSymbol(const char* name) {
  const auto library = systemDriverLibrary<Driver>();
#ifdef _WIN32
  return library ? reinterpret_cast<Function>(GetProcAddress(library, name)) : nullptr;
#else
  return library ? reinterpret_cast<Function>(dlsym(library, name)) : nullptr;
#endif
}
} // namespace mom::runtime

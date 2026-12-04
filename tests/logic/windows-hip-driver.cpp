#include "runtime/windows-hip-driver.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

namespace {
int loads = 0, lookups = 0, calls = 0, frees = 0;
// System32 HIP drivers by major (bit N: amdhip64_N.dll). Both Adrenalin drivers ship 6; the RDNA3/RDNA4 one also 7.
unsigned installed = 1u << 7 | 1u << 6;
bool exported = true, plausible = true; // all exports resolve; the device query answers plausibly
const char* missing = nullptr;          // one export an incomplete newer driver lacks
std::string order;                      // HIP majors in load order, comma-terminated
constexpr char every_major[] = "7,6,8,9,10,11,12,13,14,15,";
hipError_t count(int* result) {
  ++calls;
  *result = 42;
  return static_cast<hipError_t>(17);
}
const char* error(int) {
  ++calls;
  return "real driver error";
}
// The untested-major self-check's calls: one gfx1200 device with working memory, HIP 8.0.
hipError_t device_count(int* result) {
  *result = 1;
  return hipSuccess;
}
hipError_t version(int* result) { return *result = 80012345, hipSuccess; }
hipError_t properties(hipDeviceProp_t* result, int) {
  std::strcpy(result->gcnArchName, plausible ? "gfx1200" : "");
  result->warpSize = 32;
  result->totalGlobalMem = size_t{1} << 30;
  return hipSuccess;
}
hipError_t set_device(int) { return hipSuccess; }
unsigned char device_memory[4096];
hipError_t allocate(void** result, size_t bytes) {
  *result = bytes <= sizeof device_memory ? device_memory : nullptr;
  return hipSuccess;
}
hipError_t copy(void* destination, const void* source, size_t bytes, hipMemcpyKind) {
  std::memcpy(destination, source, bytes);
  return hipSuccess;
}
hipError_t release(void*) { return hipSuccess; }
constexpr char countName[] = "hipGetDeviceCount", errorName[] = "hipGetErrorString";
using Count = mom::runtime::WindowsHipCall<hipError_t (*)(int*)>;
using Error = mom::runtime::WindowsHipCall<const char* (*)(int)>;
} // namespace

extern "C" const char* const mom_hip_import_names[] = {countName, errorName};
extern "C" const unsigned mom_hip_import_count = 2;

HMODULE LoadLibraryExA(const char* name, void* file, unsigned flags) {
  int major = 0, end = 0;
  const bool hip = std::sscanf(name, "amdhip64_%d.dll%n", &major, &end) == 1 && !name[end] && major >= 0 && major < 32;
  if (file || flags != LOAD_LIBRARY_SEARCH_SYSTEM32 ||
      (!hip && std::strcmp(name, "nvcuda.dll") && std::strcmp(name, "nvml.dll")))
    std::abort();
  ++loads;
  if (!hip) return reinterpret_cast<HMODULE>(1);
  order += std::to_string(major) + ",";
  return installed >> major & 1u ? reinterpret_cast<HMODULE>(static_cast<uintptr_t>(major)) : nullptr;
}
int FreeLibrary(HMODULE module) {
  if (!module) std::abort();
  return ++frees;
}
FARPROC GetProcAddress(HMODULE module, const char* name) {
  if (!module) std::abort();
  ++lookups;
  if (!exported || (missing && !std::strcmp(name, missing))) return nullptr;
  // The newer major (amdhip64_8.dll) reports one plausible device so its self-check can pass.
  if (module == reinterpret_cast<HMODULE>(8) && !std::strcmp(name, countName))
    return reinterpret_cast<FARPROC>(&device_count);
  const std::pair<const char*, FARPROC> exports[] = {
      {countName, reinterpret_cast<FARPROC>(&count)},
      {errorName, reinterpret_cast<FARPROC>(&error)},
      {"hipRuntimeGetVersion", reinterpret_cast<FARPROC>(&version)},
      {"hipDriverGetVersion", reinterpret_cast<FARPROC>(&version)},
      {"hipGetDevicePropertiesR0600", reinterpret_cast<FARPROC>(&properties)},
      {"hipSetDevice", reinterpret_cast<FARPROC>(&set_device)},
      {"hipMalloc", reinterpret_cast<FARPROC>(&allocate)},
      {"hipMemcpy", reinterpret_cast<FARPROC>(&copy)},
      {"hipFree", reinterpret_cast<FARPROC>(&release)}};
  for (const auto& [export_name, function] : exports)
    if (!std::strcmp(name, export_name)) return function;
  std::abort();
}

int main(int argc, char** argv) {
#ifdef MOM_TEST_UNSUPPORTED_RESULT
  return mom::runtime::WindowsHipCall<int (*)(int)>::call<errorName>(0);
#else
  if (argc != 2 || loads || lookups || calls) return 1;
  const int mode = std::atoi(argv[1]);
  int value = -1;
  switch (mode) {
  case 0: return 0; // Including/binding the bridge must not load a driver at startup.
  case 1:
    installed = 0;
    return Count::call<countName>(&value) != hipErrorNoDevice || value != -1 || calls || order != every_major ||
           lookups;
  case 2:
    installed = 0;
    return std::strcmp(Error::call<errorName>(0), mom::runtime::windowsHipDriverMissing) || calls || lookups ||
           !std::strstr(mom::runtime::windowsHipDriverMissing, "amdhip64_7.dll") ||
           !std::strstr(mom::runtime::windowsHipDriverMissing, "amdhip64_6.dll");
  case 3: exported = false; return Count::call<countName>(&value) != hipErrorNoDevice || calls || lookups != 1;
  case 4: return Count::call<countName>(&value) != static_cast<hipError_t>(17) || value != 42 || calls != 1;
  case 5: return std::strcmp(Error::call<errorName>(0), "real driver error") || calls != 1;
  case 6:
    Count::call<countName>(&value);
    Error::call<errorName>(0);
    return order != "7," || loads != 1 || lookups != 2;
  case 7:
    Count::call<countName>(&value);
    Count::call<countName>(&value);
    return loads != 1 || lookups != 1 || calls != 2;
  case 8:
    installed = 0;
    Count::call<countName>(&value);
    installed = 1u << 7;
    return Count::call<countName>(&value) != hipErrorNoDevice || calls || order != every_major || lookups;
  case 9:
    mom::runtime::systemDriverSymbol<mom::runtime::SystemDriver::cuda, hipError_t (*)(int*)>(countName);
    mom::runtime::systemDriverSymbol<mom::runtime::SystemDriver::nvml, const char* (*)(int)>(errorName);
    return loads != 2 || lookups != 2 || !order.empty();
  case 10:
    installed = 1u << 6;
    return Count::call<countName>(&value) != static_cast<hipError_t>(17) || value != 42 || calls != 1 ||
           order != "7,6,";
  case 11:
    installed = 1u << 6;
    Count::call<countName>(&value);
    return std::strcmp(Error::call<errorName>(0), "real driver error") || order != "7,6," || loads != 2 || lookups != 2;
  case 12: // Only a newer major that serves every import and passes the self-check: used, and named once.
    installed = 1u << 8;
    return Count::call<countName>(&value) != hipSuccess || value != 1 ||
           std::strcmp(Error::call<errorName>(0), "real driver error") || order != "7,6,8," || frees;
  case 13: // A newer major missing an import is rejected and unloaded; nothing pretends to work.
    installed = 1u << 8;
    missing = errorName;
    return Count::call<countName>(&value) != hipErrorNoDevice || value != -1 || calls || order != every_major ||
           frees != 1 || std::strcmp(Error::call<errorName>(0), mom::runtime::windowsHipDriverMissing);
  case 14: // A newer major whose device query is implausible (an ABI break) is rejected; it ran, so it stays loaded.
    installed = 1u << 8;
    plausible = false;
    return Count::call<countName>(&value) != hipErrorNoDevice || calls || order != every_major || frees;
  case 15: // HIP 7 wins over any newer major.
    installed = 1u << 7 | 1u << 8;
    return Count::call<countName>(&value) != static_cast<hipError_t>(17) || order != "7," || frees;
  default: return 2;
  }
#endif
}

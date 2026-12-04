#include <cstdlib>
// The bridge sets the HIP 5 code object version with the Windows CRT call.
int _putenv_s(const char* name, const char* value) { return setenv(name, value, 1); }
#include "runtime/windows-hip-driver.h"
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>

namespace {
int loads = 0, lookups = 0, calls = 0, frees = 0;
// System32 HIP drivers by major (bit N: amdhip64_N.dll; bit 5: amdhip64.dll, HIP 5.7 of the Polaris/Vega driver).
// Both current Adrenalin drivers ship 6; the RDNA3/RDNA4 one also 7.
unsigned installed = 1u << 7 | 1u << 6;
int legacy_major = 5;                   // what amdhip64.dll reports as its runtime major
bool exported = true, versioned = true; // all exports resolve; the runtime reports its version
const char* missing = nullptr;          // one export an incomplete newer driver lacks
std::string order;                      // HIP majors in load order, comma-terminated
constexpr char every_major[] = "7,6,5,8,9,10,11,12,13,14,15,";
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
hipError_t version(int* result) { return versioned ? (*result = 80012345, hipSuccess) : hipErrorNoDevice; }
hipError_t legacy_version(int* result) { return *result = legacy_major * 10000000 + 731921, hipSuccess; }
hipError_t properties(hipDeviceProp_t* result, int) {
  std::strcpy(result->gcnArchName, "gfx1200");
  result->warpSize = 32;
  result->totalGlobalMem = size_t{1} << 30;
  return hipSuccess;
}
// HIP 5's device query: its own structure, a Polaris card.
hipError_t legacy_properties(hipDeviceProp_tR0000* result, int device) {
  if (device) return hipErrorInvalidValue;
  std::strcpy(result->name, "Radeon RX 580");
  std::strcpy(result->gcnArchName, "gfx803:xnack-");
  result->warpSize = 64;
  result->totalGlobalMem = size_t{8} << 30;
  result->multiProcessorCount = 36;
  result->maxGridSize[2] = 65535;
  result->pageableMemoryAccessUsesHostPageTables = 7;
  result->gcnArch = 803;
  return hipSuccess;
}
// A device pointer: HIP 5 calls it type 1, HIP 6 type 2 (hipMemoryTypeDevice).
hipError_t pointer_attributes(hipPointerAttribute_t* result, const void*) {
  *result = {};
  result->type = static_cast<hipMemoryType>(installed >> 7 & 1u || installed >> 6 & 1u ? 2 : 1);
  result->device = 0;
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
constexpr char countName[] = "hipGetDeviceCount", errorName[] = "hipGetErrorString",
               propertiesName[] = "hipGetDevicePropertiesR0600", pointerName[] = "hipPointerGetAttributes";
using Count = mom::runtime::WindowsHipCall<hipError_t (*)(int*)>;
using Error = mom::runtime::WindowsHipCall<const char* (*)(int)>;
using Properties = mom::runtime::WindowsHipCall<decltype(&::hipGetDeviceProperties)>;
using Pointer = mom::runtime::WindowsHipCall<decltype(&::hipPointerGetAttributes)>;
} // namespace

extern "C" const char* const mom_hip_import_names[] = {countName, errorName, propertiesName, pointerName};
extern "C" const unsigned mom_hip_import_count = 4;

HMODULE LoadLibraryExA(const char* name, void* file, unsigned flags) {
  int major = 0, end = 0;
  const bool legacy = !std::strcmp(name, "amdhip64.dll");
  const bool hip =
      legacy || (std::sscanf(name, "amdhip64_%d.dll%n", &major, &end) == 1 && !name[end] && major >= 6 && major < 32);
  if (legacy) major = 5;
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
  // The newer major (amdhip64_8.dll) and HIP 5 report one device.
  const bool legacy = module == reinterpret_cast<HMODULE>(5);
  if ((legacy || module == reinterpret_cast<HMODULE>(8)) && !std::strcmp(name, countName))
    return reinterpret_cast<FARPROC>(&device_count);
  // HIP 5 has its own device query and version, and no hipGetDevicePropertiesR0600.
  if (legacy && !std::strcmp(name, propertiesName)) return nullptr;
  if (legacy && !std::strcmp(name, "hipGetDeviceProperties")) return reinterpret_cast<FARPROC>(&legacy_properties);
  if (legacy && (!std::strcmp(name, "hipRuntimeGetVersion") || !std::strcmp(name, "hipDriverGetVersion")))
    return reinterpret_cast<FARPROC>(&legacy_version);
  const std::pair<const char*, FARPROC> exports[] = {{countName, reinterpret_cast<FARPROC>(&count)},
                                                     {errorName, reinterpret_cast<FARPROC>(&error)},
                                                     {"hipRuntimeGetVersion", reinterpret_cast<FARPROC>(&version)},
                                                     {"hipDriverGetVersion", reinterpret_cast<FARPROC>(&version)},
                                                     {propertiesName, reinterpret_cast<FARPROC>(&properties)},
                                                     {pointerName, reinterpret_cast<FARPROC>(&pointer_attributes)},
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
           order != "7,6," || std::strcmp(mom::runtime::windowsHipDriverName, "amdhip64_6.dll");
  case 11:
    installed = 1u << 6;
    Count::call<countName>(&value);
    return std::strcmp(Error::call<errorName>(0), "real driver error") || order != "7,6," || loads != 2 || lookups != 2;
  case 12: // Only a newer major that serves every import and passes the self-check: used, and named once.
    installed = 1u << 8;
    return Count::call<countName>(&value) != hipSuccess || value != 1 ||
           std::strcmp(Error::call<errorName>(0), "real driver error") || order != "7,6,5,8," || frees ||
           std::strcmp(mom::runtime::windowsHipDriverName, "amdhip64_8.dll");
  case 13: // A newer major missing an import is rejected and unloaded; nothing pretends to work.
    installed = 1u << 8;
    missing = errorName;
    return Count::call<countName>(&value) != hipErrorNoDevice || value != -1 || calls || order != every_major ||
           frees != 1 || std::strcmp(Error::call<errorName>(0), mom::runtime::windowsHipDriverMissing);
  case 14: // A newer major that reports no runtime version is rejected; it ran, so it stays loaded.
    installed = 1u << 8;
    versioned = false;
    return Count::call<countName>(&value) != hipErrorNoDevice || calls || order != every_major || frees;
  case 15: // HIP 7 wins over any newer major.
    installed = 1u << 7 | 1u << 8;
    return Count::call<countName>(&value) != static_cast<hipError_t>(17) || order != "7," || frees;
  case 16: { // Only the Polaris/Vega driver's HIP 5: admitted, its device query adapted to HIP 6's structure.
    installed = 1u << 5;
    unsetenv("MOM_HIP_CODE_OBJECT_VERSION");
    hipDeviceProp_t device{};
    std::memset(&device, 0x5a, sizeof device);
    const char* const version = (Count::call<countName>(&value), std::getenv("MOM_HIP_CODE_OBJECT_VERSION"));
    return value != 1 || order != "7,6,5," || frees || Properties::call<propertiesName>(&device, 0) != hipSuccess ||
           std::strcmp(device.name, "Radeon RX 580") || std::strcmp(device.gcnArchName, "gfx803:xnack-") ||
           device.warpSize != 64 || device.totalGlobalMem != size_t{8} << 30 || device.multiProcessorCount != 36 ||
           device.maxGridSize[2] != 65535 || device.pageableMemoryAccessUsesHostPageTables != 7 || device.uuid[0] ||
           device.hipReserved[0] || Properties::call<propertiesName>(&device, 1) != hipErrorInvalidValue ||
           Properties::call<propertiesName>(nullptr, 0) != hipErrorInvalidValue || !version ||
           std::strcmp(version, "4") || std::strcmp(mom::runtime::windowsHipDriverName, "amdhip64.dll");
  }
  case 17: { // HIP 5 pointer attributes come back in HIP 6 numbering; HIP 7's pass through unchanged.
    hipPointerAttribute_t attributes{};
    installed = 1u << 5;
    if (Pointer::call<pointerName>(&attributes, &value) != hipSuccess || attributes.type != hipMemoryTypeDevice)
      return 1;
    return mom::runtime::windowsHip5MemoryType(0) != hipMemoryTypeHost ||
           mom::runtime::windowsHip5MemoryType(2) != hipMemoryTypeArray ||
           mom::runtime::windowsHip5MemoryType(3) != hipMemoryTypeUnified ||
           mom::runtime::windowsHip5MemoryType(4) != hipMemoryTypeManaged ||
           mom::runtime::windowsHip5MemoryType(5) != hipMemoryTypeUnregistered ||
           mom::runtime::windowsHip5MemoryType(-1) != hipMemoryTypeUnregistered;
  }
  case 18: { // HIP 7 present: the HIP 5 adapters stay out of the way.
    installed = 1u << 7 | 1u << 5;
    hipPointerAttribute_t attributes{};
    return Pointer::call<pointerName>(&attributes, &value) != hipSuccess || attributes.type != hipMemoryTypeDevice ||
           order != "7," || mom::runtime::windowsHipLegacy;
  }
  case 19: // An amdhip64.dll that is not HIP 5 is rejected after its version call; nothing pretends to work.
    installed = 1u << 5;
    legacy_major = 6;
    return Count::call<countName>(&value) != hipErrorNoDevice || order != every_major || frees ||
           mom::runtime::windowsHipLegacy;
  case 20: // HIP 5 missing an import is unloaded before any call.
    installed = 1u << 5;
    missing = errorName;
    return Count::call<countName>(&value) != hipErrorNoDevice || order != every_major || frees != 1;
  case 21: // HIP 5 always gets code object V4, whatever the internal variable held.
    installed = 1u << 5;
    setenv("MOM_HIP_CODE_OBJECT_VERSION", "5", 1);
    Count::call<countName>(&value);
    return !mom::runtime::windowsHipLegacy || std::strcmp(std::getenv("MOM_HIP_CODE_OBJECT_VERSION"), "4");
  case 22: // A driver the controller's isolated probe refused is never loaded in this process.
    setenv("MOM_HIP_DRIVER_REFUSED", "amdhip64_6.dll crashed", 1);
    return Count::call<countName>(&value) != hipErrorNoDevice || loads || !order.empty() ||
           mom::runtime::windowsHipDriverName;
  default: return 2;
  }
#endif
}

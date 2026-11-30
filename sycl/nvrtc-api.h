// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

// Compiler-only NVRTC contract; CUDA driver declarations remain in cuda-api.h.

#include "rtc-program.h"

#include <nvrtc.h>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <stdexcept>
#include <string>
#include <vector>

namespace mom {

// Shared compiler contract: optional lazy loading in Engineering Mode, archive binding in native
// releases. MOM_STATIC_NVRTC is a whole-build policy and must be identical in every host TU.
class NvrtcApi {
  bool loaded_ = false;
#if !defined(MOM_STATIC_NVRTC)
#if defined(_WIN32)
  HMODULE library_ = nullptr;
#else
  void* library_ = nullptr;
  void* builtins_library_ = nullptr;
#endif

  template <typename T>
  bool load_symbol(T& output, const char* const name) {
#if defined(_WIN32)
    output = reinterpret_cast<T>(GetProcAddress(library_, name));
#else
    output = reinterpret_cast<T>(dlsym(library_, name));
#endif
    if (output)
      return true;
    error = std::string("missing NVRTC symbol ") + name;
    return false;
  }
#endif

  // All native algorithms share this compiler. Prefer the checksum-pinned, MoM-owned
  // runtime without relinking an application's SDK; older installs remain optional fallbacks.
  NvrtcApi() {
#if defined(MOM_STATIC_NVRTC)
    // Release mode binds the same compiler API to archive symbols. Its matching builtins and
    // PTX compiler must also be linked statically; there is no application-library search or
    // fallback/extraction path. Engineering keeps the optional dynamic loader below.
    version = &nvrtcVersion;
    create_program = &nvrtcCreateProgram;
    compile_program = &nvrtcCompileProgram;
    get_log_size = &nvrtcGetProgramLogSize;
    get_log = &nvrtcGetProgramLog;
    get_ptx_size = &nvrtcGetPTXSize;
    get_ptx = &nvrtcGetPTX;
    get_cubin_size = &nvrtcGetCUBINSize;
    get_cubin = &nvrtcGetCUBIN;
    get_num_supported_archs = &nvrtcGetNumSupportedArchs;
    get_supported_archs = &nvrtcGetSupportedArchs;
    destroy_program = &nvrtcDestroyProgram;
    error_string = &nvrtcGetErrorString;
    loaded_ = true;
#else
#if defined(_WIN32)
    const char* const names[] = {
      "nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_121_0.dll", "nvrtc64_122_0.dll"
    };
    for (const char* const name : names) {
      if ((library_ = LoadLibraryA(name)))
        break;
    }
#else
    const char* const names[] = {
      "/opt/mom/nvrtc-13.3.33/lib/libnvrtc.so.13.3.33",
      "libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"
    };
    for (const char* const name : names) {
      if ((library_ = dlopen(name, RTLD_NOW | RTLD_LOCAL))) {
        // NVRTC opens its builtins by SONAME, not relative to this absolute
        // compiler path. Keep the matching dependency loaded without changing
        // the application's SDK, global linker configuration, or environment.
        if (name[0] == '/' && !(builtins_library_ = dlopen(
              "/opt/mom/nvrtc-13.3.33/lib/libnvrtc-builtins.so.13.3", RTLD_NOW | RTLD_LOCAL))) {
          error = "the managed NVRTC builtins library is not installed";
          return;
        }
        break;
      }
    }
#endif
    if (!library_) {
      error = "NVRTC is not installed";
      return;
    }
    loaded_ = true;
#if defined(_WIN32)
    version = reinterpret_cast<decltype(version)>(GetProcAddress(library_, "nvrtcVersion"));
#else
    version = reinterpret_cast<decltype(version)>(dlsym(library_, "nvrtcVersion"));
#endif
    const bool ptx =
      load_symbol(create_program, "nvrtcCreateProgram") &&
      load_symbol(compile_program, "nvrtcCompileProgram") &&
      load_symbol(get_log_size, "nvrtcGetProgramLogSize") &&
      load_symbol(get_log, "nvrtcGetProgramLog") &&
      load_symbol(get_ptx_size, "nvrtcGetPTXSize") &&
      load_symbol(get_ptx, "nvrtcGetPTX") &&
      load_symbol(destroy_program, "nvrtcDestroyProgram") &&
      load_symbol(error_string, "nvrtcGetErrorString");
    if (ptx) {
      (void)(load_symbol(get_cubin_size, "nvrtcGetCUBINSize") &&
             load_symbol(get_cubin, "nvrtcGetCUBIN") &&
             load_symbol(get_num_supported_archs, "nvrtcGetNumSupportedArchs") &&
             load_symbol(get_supported_archs, "nvrtcGetSupportedArchs"));
    }
#endif
  }

public:
  NvrtcApi(const NvrtcApi&) = delete;
  NvrtcApi& operator=(const NvrtcApi&) = delete;

  decltype(&nvrtcCreateProgram) create_program = nullptr;
  // Optional: individual kernels may require a compiler version without disabling legacy JIT.
  decltype(&nvrtcVersion) version = nullptr;
  decltype(&nvrtcCompileProgram) compile_program = nullptr;
  decltype(&nvrtcGetProgramLogSize) get_log_size = nullptr;
  decltype(&nvrtcGetProgramLog) get_log = nullptr;
  decltype(&nvrtcGetPTXSize) get_ptx_size = nullptr;
  decltype(&nvrtcGetPTX) get_ptx = nullptr;
  decltype(&nvrtcGetCUBINSize) get_cubin_size = nullptr;
  decltype(&nvrtcGetCUBIN) get_cubin = nullptr;
  decltype(&nvrtcGetNumSupportedArchs) get_num_supported_archs = nullptr;
  decltype(&nvrtcGetSupportedArchs) get_supported_archs = nullptr;
  decltype(&nvrtcDestroyProgram) destroy_program = nullptr;
  decltype(&nvrtcGetErrorString) error_string = nullptr;
  std::string error;

  bool ptx_available() const {
    return loaded_ && create_program && compile_program && get_log_size && get_log &&
           get_ptx_size && get_ptx && destroy_program && error_string;
  }

  bool cubin_available() const {
    return ptx_available() && get_cubin_size && get_cubin && get_num_supported_archs &&
           get_supported_archs;
  }

  static NvrtcApi& instance() {
    // NVRTC stays loaded for the same process lifetime as cached native modules.
    static NvrtcApi api;
    return api;
  }
};

using NvrtcProgram = RtcProgram<NvrtcApi, nvrtcProgram>;

// Select the newest architecture supported by both the compiler and device. Only an exact
// match can emit a CUBIN; the caller chooses its PTX floor for newer devices.
inline int nvrtc_target_arch(NvrtcApi& api, int device_arch, int max_count) {
  int count = 0;
  nvrtcResult status = api.get_num_supported_archs(&count);
  if (status != NVRTC_SUCCESS)
    throw std::runtime_error(rtc_error(api, status, nullptr, "nvrtcGetNumSupportedArchs"));
  if (count <= 0 || count > max_count)
    throw std::runtime_error("invalid NVRTC architecture count");
  std::vector<int> archs(static_cast<size_t>(count));
  status = api.get_supported_archs(archs.data());
  if (status != NVRTC_SUCCESS)
    throw std::runtime_error(rtc_error(api, status, nullptr, "nvrtcGetSupportedArchs"));
  int target = 0;
  for (int arch : archs)
    if (arch <= device_arch && arch > target)
      target = arch;
  return target;
}

// Compile to a bounded CUBIN or PTX. Destroy the program (including on failure) before the
// caller passes the image to the driver. Header arrays, when present, are owned by the caller.
inline std::vector<char> compile_nvrtc(NvrtcApi& api, const char* source, const char* filename,
                                       const char* algorithm, const std::vector<std::string>& options,
                                       bool cubin, size_t max_bytes, int header_count = 0,
                                       const char* const* headers = nullptr, const char* const* names = nullptr) {
  NvrtcProgram program(api);
  const auto check = [&](nvrtcResult status, const char* operation) {
    if (status != NVRTC_SUCCESS)
      throw std::runtime_error(rtc_error(api, status, program.get(), std::string(operation) + "(" + algorithm + ")"));
  };
  check(api.create_program(program.address(), source, filename, header_count, headers, names),
        "nvrtcCreateProgram");
  std::vector<const char*> argv;
  for (const auto& option : options)
    argv.push_back(option.c_str());
  check(api.compile_program(program.get(), static_cast<int>(argv.size()), argv.data()), "nvrtcCompileProgram");
  size_t bytes = 0;
  check((cubin ? api.get_cubin_size : api.get_ptx_size)(program.get(), &bytes),
        cubin ? "nvrtcGetCUBINSize" : "nvrtcGetPTXSize");
  if (!bytes || bytes > max_bytes)
    throw std::runtime_error(std::string(algorithm) + " NVRTC output size is outside its allowed range");
  std::vector<char> image(bytes);
  check((cubin ? api.get_cubin : api.get_ptx)(program.get(), image.data()), cubin ? "nvrtcGetCUBIN" : "nvrtcGetPTX");
  return image;
}

} // namespace mom

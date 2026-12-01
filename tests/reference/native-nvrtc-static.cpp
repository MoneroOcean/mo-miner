// Compile the maintained optional CN/GPU source through the actual shared/static compiler API.
// CPU-only code generation: no explicit driver calls or kernel launches. NVRTC may optionally
// probe the system driver internally; the proof also runs without a driver or GPU exposed.
#include "../../sycl/nvrtc-api.h"

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

static const char source[] =
#include "../../sycl/cn-gpu/cuda-expand-kernel.inc"
    ;

// Disable the optional stack-limit adjustment for this CPU-only compiler probe.
static std::vector<char> compile(mom::NvrtcApi& api, const char* code, const std::string& arch, bool cubin) {
  return mom::compile_nvrtc(api, code, "cn-gpu-expand.cu", "cn/gpu",
                            {"--std=c++17", "--gpu-architecture=" + arch, "--device-as-default-execution-space",
                             "--modify-stack-limit=false"},
                            cubin, 64 * 1024 * 1024);
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fputs("Expected an output directory\n", stderr);
    return 2;
  }
  try {
    auto& api = mom::NvrtcApi::instance();
    if (!api.cubin_available() || !api.version || !api.error.empty()) {
      throw std::runtime_error("NVRTC unavailable: " + api.error);
    }
    int major = 0, minor = 0;
    const auto status = api.version(&major, &minor);
    if (status != NVRTC_SUCCESS) { throw std::runtime_error(api.error_string(status)); }
    for (int sm : {80, 120}) {
      if (mom::nvrtc_target_arch(api, sm, 128) != sm) {
        throw std::runtime_error("Proof compiler lacks a required target");
      }
      for (bool cubin : {false, true}) {
        const auto arch = std::string(cubin ? "sm_" : "compute_") + std::to_string(sm);
        const auto output = compile(api, source, arch, cubin);
        std::ofstream file(std::string(argv[1]) + "/" + arch + (cubin ? ".cubin" : ".ptx"), std::ios::binary);
        file.write(output.data(), static_cast<std::streamsize>(output.size()));
        file.close();
        if (!file) { throw std::runtime_error("Cannot preserve compiler output"); }
        std::printf("NVRTC %d.%d %s %zu bytes\n", major, minor, arch.c_str(), output.size());
      }
    }
    unsigned rejected = 0;
    for (const auto& entry :
         {std::pair<const char*, const char*>{"not CUDA syntax!", "compute_80"}, {source, "compute_9999"}}) {
      try {
        compile(api, entry.first, entry.second, false);
      } catch (const std::runtime_error&) { ++rejected; }
    }
    if (rejected != 2) { throw std::runtime_error("Malformed compiler input unexpectedly succeeded"); }
    std::puts("NVRTC source parity fixture passed; GPU dispatches=0");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}

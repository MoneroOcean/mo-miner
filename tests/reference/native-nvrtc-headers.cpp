// Compile maintained Pearl sources with either embedded includes or the existing SDK include
// paths. This is a CPU-only compiler comparison; it never initializes a device or launches code.
#include "../../sycl/nvrtc-api.h"
#ifndef MOM_NVRTC_DISK_HEADERS
#include "../../native/jit-headers.h"
#include "nvrtc-headers.inc"
#endif
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

static const char standard_source[] =
#include "../../sycl/pearlhash/cuda-kernel.inc"
    ;
static const char compact_source[] =
#include "../../sycl/pearlhash/cuda-compact-kernel.inc"
    ;
int main(int argc, char** argv) {
#ifdef MOM_NVRTC_DISK_HEADERS
  if (argc < 5 || argc > 10) { return 2; }
#else
  if (argc != 2) { return 2; }
#endif
  try {
    auto& api = mom::NvrtcApi::instance();
    if (!api.cubin_available()) { throw std::runtime_error("NVRTC unavailable: " + api.error); }
#ifndef MOM_NVRTC_DISK_HEADERS
    const mom::JitHeaders headers(embedded_resource("jit-headers.gz"), kJitHeadersSize);
    if (headers.find("cute/tensor.hpp").empty() || headers.find("cuda_runtime.h").empty() ||
        headers.find("cuda/std/cstdint").empty()) {
      throw std::runtime_error("Incomplete embedded compiler headers");
    }
#endif
    struct Case {
      const char* name;
      const char* target;
      int rank;
      bool compact;
    };
    for (const auto& test : {Case{"sm80-r128", "sm_80", 128, false},
                             {"sm80-r256", "sm_80", 256, false},
                             {"sm120-r128", "sm_120", 128, false},
                             {"sm120-r256", "sm_120", 256, false},
                             {"sm120a-compact", "sm_120a", 128, true}}) {
      const char* source = test.compact ? compact_source : standard_source;
      std::vector<std::string> options{"--std=c++17", "-DPEARLHASH_RANK=" + std::to_string(test.rank),
                                       "--gpu-architecture=" + std::string(test.target),
                                       "--device-as-default-execution-space", "--use_fast_math"};
#ifdef MOM_NVRTC_DISK_HEADERS
      // SDK normalization may add the canonical nested CCCL root (at most eight roots).
      for (int i = 2; i < argc; ++i) { options.emplace_back("--include-path=" + std::string(argv[i])); }
#endif
      if (test.compact) { options.emplace_back("-DDIRECT_RANK_STRIDE=1"); }
      const auto cubin =
          mom::compile_nvrtc(api, source, "pearlhash-cute.cu", "PearlHash", options, true, 64 * 1024 * 1024,
#ifdef MOM_NVRTC_DISK_HEADERS
                             0, nullptr, nullptr);
#else
                             headers.count(), headers.sources(), headers.names());
#endif
      std::ofstream file(std::string(argv[1]) + "/" + test.name + ".cubin", std::ios::binary);
      file.write(cubin.data(), static_cast<std::streamsize>(cubin.size()));
      file.close();
      if (!file) { throw std::runtime_error("Cannot retain compiler output"); }
      std::printf("Pearl %s %zu bytes\n", test.name, cubin.size());
    }
    std::puts("Maintained Pearl compiler proof passed; GPU dispatches=0");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}

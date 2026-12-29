#include "cuda-fixture.h"
#include <thread>
#define MOM_TEST_CUSTOM_DEVICE
#include "rtc-program-fixture.h"

using CUdevice_attribute = int;
using CUevent = void*;
using CUcontext = void*;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 1, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 2;
constexpr int CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 3;
constexpr int CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 4, CU_EVENT_DEFAULT = 0;
constexpr int CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 5, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 6;
constexpr int CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK = 7, CU_DEVICE_ATTRIBUTE_WARP_SIZE = 8;
static int variant, nvrtc_major = 13, nvrtc_minor = 3;
static std::string compiled_architecture;
nvrtcResult RtcApi::create_program(nvrtcProgram* output, const char*, const char*, int, const char* const*,
                                   const char* const*) {
  return rtc_mock_create_handle(output);
}
nvrtcResult RtcApi::compile_program(nvrtcProgram program, int count, const char* const* options) {
  ++counts.compile;
  for (int i = 0; i < count; ++i)
    if (std::string(options[i]).find("--gpu-architecture=") == 0) compiled_architecture = options[i];
  return rtc_mock_compile_fails(program) ? 1 : NVRTC_SUCCESS;
}
namespace sycl {
struct device {
  backend get_backend() const { return fault == 16 ? backend::opencl : backend::ext_oneapi_cuda; }
};
template <backend> CUdevice get_native(const device&) { return 0; }
} // namespace sycl
static bool mom_is_cuda(const sycl::device& device) { return device.get_backend() == sycl::backend::ext_oneapi_cuda; }
namespace mom {
class CudaDriverApi {
public:
  std::string error = "driver unavailable";
  bool basic_available() const { return true; }
  bool extended_available() const { return true; }
  int init(unsigned) { return 0; }
  // Case 27 is a CUDA 12.4 driver below the 13.3 compiler's major release.
  int (*driver_version)(int*) = +[](int* version) {
    *version = fault == 27 ? 12040 : 13030;
    return 0;
  };
  int (*device_attribute)(int*, int, int) = +[](int* output, int attribute, int) {
    *output = attribute == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ? (fault == 11 ? 7 : 12) : 0;
    return 0;
  };
  int retain_primary(void** context, int) { return rtc_handle(context, 1); }
  int set_current(void*) { return 0; }
  int synchronize() { return 0; }
  int (*release_primary)(int) = +[](int) {
    if (program_live) ++counts.release_with_program;
    return 0;
  };
  int module_load(void** module, const void*) { return rtc_load_module(module, 2); }
  int (*module_unload)(void*) = +[](void*) { return 0; };
  int module_function(void** function, void*, const char*) { return rtc_handle(function, 3); }
  int function_attribute(void*, int, int) { return 0; }
  int event_create(void** event, unsigned) { return rtc_handle(event, 4); }
  int (*event_destroy)(void*) = +[](void*) { return 0; };
  int (*error_string)(int, const char**) = +[](int, const char** detail) {
    *detail = "fake driver error";
    return 0;
  };
  static CudaDriverApi& instance() {
    static CudaDriverApi api;
    return api;
  }
};
struct NvrtcApi : RtcApi {
  static constexpr RtcImage image{25, 128u << 20};
  static int get_ptx_size(nvrtcProgram, std::size_t* size) {
    ++counts.ptx_size;
    return image.size(size);
  }
  static int get_ptx(nvrtcProgram, char* output) {
    ++counts.ptx;
    return image.read(output);
  }
  static int get_cubin_size(nvrtcProgram, std::size_t* size) {
    ++counts.cubin_size;
    return image.size(size);
  }
  static int get_cubin(nvrtcProgram, char* output) {
    ++counts.cubin;
    return image.read(output);
  }
  std::string error = "NVRTC unavailable";
  int (*version)(int*, int*) = +[](int* major, int* minor) {
    *major = nvrtc_major;
    *minor = nvrtc_minor;
    return NVRTC_SUCCESS;
  };
  bool ptx_available() const { return fault != 1; }
  bool cubin_available() const { return fault != 1; }
  int (*get_num_supported_archs)(int*) = +[](int* count) {
    *count = fault == 22 ? 0 : fault == 23 ? 257 : 1;
    return fault == 21 ? 1 : 0;
  };
  int (*get_supported_archs)(int*) = +[](int* archs) {
    *archs = variant == 2 ? 80 : 120;
    return fault == 24 ? 1 : 0;
  };
  static NvrtcApi& instance() {
    static NvrtcApi api;
    return api;
  }
};
namespace jit_cache {
namespace production {
#include "jit-hash.inc"
}
std::uint64_t hash(std::string_view key) {
  // A version following a NUL in a C string can disappear when streamed into the cache key.
  if (key.find(std::string(1, '\0') + "pearlhash-cuda-cache-v2") == key.npos)
    throw std::runtime_error("missing PearlHash cache version");
  return production::hash(key);
}
static std::filesystem::path cached;
std::filesystem::path file(const std::string& name) { return name; }
template <typename Loader> bool load(const std::filesystem::path& path, Loader loader) {
  return (fault == 15 || path == cached) && loader("cached");
}
std::vector<char> read(const std::filesystem::path&, size_t = size_t(-1)) { return {0}; }
void write(const std::filesystem::path& path, const std::vector<char>&) { cached = path; }
} // namespace jit_cache
} // namespace mom
#include "api.inc"
using PearlHashCudaDriverApi = mom::CudaDriverApi;
using PearlHashNvrtcApi = mom::NvrtcApi;
using mom::cuda_check;
static std::filesystem::path pearlhash_cuda_header_root(const char*, const std::vector<std::filesystem::path>&,
                                                        const std::filesystem::path&) {
  return "fixture-headers";
}
alignas(16) static unsigned char fixture_ap[32];
alignas(16) static unsigned char fixture_bp[32];
struct Buffers {
  void* Ap = fixture_ap;
  void* Bp = fixture_bp;
  void* EAL = fixture_ap;
  void* EBRt = fixture_bp;
  void* transcript = &handles[5];
  int transcript_rows = 128;
};
// Keep legacy source-JIT lifetime separate from actual compact admission tests.
struct CompactProfile {
  static bool supports(int, int, int, int) { return false; }
};
#include "pearl.inc"

static void check_candidate_shape() {
  require(PearlHashCudaSearch::supports_shape(131072, 524288, 8192, 128), "rank-128 full shape was rejected");
  require(PearlHashCudaSearch::supports_shape(128, 256, 4096, 256), "rank-256 tile shape was rejected");
  require(!PearlHashCudaSearch::supports_shape(127, 256, 8192, 128), "unaligned M shape was admitted");
  require(!PearlHashCudaSearch::supports_shape(128, 255, 8192, 128), "unaligned N shape was admitted");
  require(!PearlHashCudaSearch::supports_shape(128, 256, 4096, 128), "rank/K mismatch was admitted");
}

int main(int argc, char** argv) {
  return run_checked_main([&] {
    require(read_fault_args(argc, argv, {&variant, &fault}), "expected variant and case");
    check_candidate_shape();
    require(variant == 1 || variant == 2, "invalid variant");
    require(fault >= 0 && fault <= 28, "invalid case");
    if (fault == 13 || fault == 14)
      return run_rtc_owner_case<mom::NvrtcProgram>(fault, mom::NvrtcApi::instance(), RtcApi::create_program);
    bool result = false;
    std::string reason;
    sycl::queue queue;
    if (fault == 28) {
      // A fresh search on each visit forces a lookup by the actual filename, even on a warm cache.
      const auto visit = [&](int major, int minor, unsigned compilations) {
        nvrtc_major = major;
        nvrtc_minor = minor;
        PearlHashCudaSearch value;
        require(value.ensure(queue, Buffers{}, 128, 256, 8192, 128), "cache probe failed");
        require(counts.compile == compilations, "wrong NVRTC cache hit or miss");
      };
      visit(13, 3, 1);
      visit(13, 3, 1);
      visit(12, 3, 2);
      visit(12, 8, 3);
      visit(12, 8, 3);
      std::puts("PASS actual-source NVRTC lifetime");
      return 0;
    }
    {
      PearlHashCudaSearch value;
      Buffers buffers;
      if (fault == 17) buffers.Ap = nullptr;
      else if (fault == 18) buffers.Bp = nullptr;
      else if (fault == 19) buffers.Ap = fixture_ap + 1;
      else if (fault == 20) buffers.Bp = fixture_bp + 1;
      result = value.ensure(queue, buffers, 128, 256, 8192, 128);
      if (fault == 0) {
        value.release();
        value.release();
        TEST_REQUIRE(!value.enabled && !value.checked && !value.module && !value.context && !value.started &&
                     !value.done && !value.packed);
      }
    }
    const bool invalid_packed_buffers = fault >= 17 && fault <= 20;
    const bool creates = fault != 1 && fault != 11 && fault != 15 && fault != 16 && !(fault >= 21 && fault <= 24) &&
                         fault != 27 && !invalid_packed_buffers;
    check_rtc_programs(creates ? 1u : 0u);
    require(fault != 27 || counts.module_load == 0, "older-major driver loaded an image");
    require(counts.release_with_program == 0, "driver resources released before program");
    require(result == (fault == 0 || fault == 15), "fallback/success result changed");
    if (counts.code_size)
      require((variant == 1 ? counts.cubin_size : counts.ptx_size) == counts.code_size,
              "PTX/CUBIN size selection changed");
    if (counts.code) TEST_REQUIRE((variant == 1 ? counts.cubin : counts.ptx) == counts.code);
    if (counts.compile)
      require(compiled_architecture == (variant == 1 ? "--gpu-architecture=sm_120" : "--gpu-architecture=compute_80"),
              "native/forward compiler target changed");
    if (fault == 25 || fault == 26)
      require(counts.code_size == 1 && counts.code == 0, "invalid output size reached retrieval");
    // The log size counts the terminating NUL (here a whole 4096-byte buffer): the message ends at the
    // log text, and a log that could not be read adds nothing. PearlHash only prints its fallback
    // reason, so read the shared compiler's message directly.
    if (fault == 4 || fault == 6) {
      try {
        (void)mom::compile_nvrtc(mom::NvrtcApi::instance(), "source", "probe.cu", "probe", {}, variant == 1, 4096);
      } catch (const std::runtime_error& error) { reason = error.what(); }
      require(!reason.empty() && !program_live, "direct compiler probe leaked its program");
    }
    if (fault == 4) {
      const std::string log = "\nfake compiler diagnostic";
      TEST_REQUIRE(reason.size() > log.size() && reason.compare(reason.size() - log.size(), log.size(), log) == 0);
    }
    if (fault == 6)
      require(reason.find('\0') == reason.npos && reason.find('\n') == reason.npos,
              "unreadable compile log reached the message");
    std::puts("PASS actual-source NVRTC lifetime");
    return 0;
  });
}

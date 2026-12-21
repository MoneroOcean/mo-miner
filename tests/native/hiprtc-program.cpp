#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <new>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

static bool fail_allocation = false;
static unsigned allocation_faults = 0;
void* operator new(std::size_t size) {
  if (fail_allocation) {
    fail_allocation = false;
    ++allocation_faults;
    throw std::bad_alloc();
  }
  if (void* memory = std::malloc(size ? size : 1)) return memory;
  throw std::bad_alloc();
}
// Keep the malloc-backed replacement allocator opaque to GCC's new/delete pairing check.
[[gnu::noinline]] void operator delete(void* memory) noexcept { std::free(memory); }
[[gnu::noinline]] void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }

using hiprtcProgram = void*;
using hiprtcResult = int;
using hipDevice_t = int;
using hipStream_t = void*;
using hipModule_t = void*;
using hipFunction_t = void*;
using hipEvent_t = void*;
using hipError_t = int;
constexpr int HIPRTC_SUCCESS = 0;
constexpr int hipSuccess = 0;
#define HIP_VERSION 70100000
struct hipDeviceProp_t {
  char gcnArchName[64] = "gfx1201:feature";
  int warpSize = 32;
  int multiProcessorCount = 16;
  int maxThreadsPerBlock = 1024;
  size_t sharedMemPerBlock = 65536;
};
static int fault = 0;
static int handles[8];
static bool program_live = false;
static bool compile_options_match = true;
static bool module_code_match = false;
static bool dot8_requested = false; // the current program asks for v_dot4_i32_iu8 (an unlisted target's first probe)
static char stored_probe = 0;       // probe outcome written to the kernel cache
static const char* arch_override;
static std::string walk_prefix;
struct Counts {
  unsigned creates = 0, destroys = 0, null_destroys = 0;
  unsigned compile = 0, log_size = 0, log = 0;
  unsigned code_size = 0, code = 0, module_load = 0;
  unsigned load_with_program = 0;
} counts;

static hiprtcResult create_program(hiprtcProgram* output, const char* source, const char* name, int, const char* const*,
                                   const char* const*) {
  ++counts.creates;
  dot8_requested = source && std::strstr(source, "#define OCTOPUS_DOT4 2");
  if (std::strcmp(name, "octopus-walk.hip") == 0) walk_prefix = source;
  if (fault == 2) return 1;
  if (fault == 12) {
    *output = nullptr;
    return HIPRTC_SUCCESS;
  }
  *output = &handles[0];
  program_live = true;
  return fault == 3 ? 1 : HIPRTC_SUCCESS;
}
static hiprtcResult compile_program(hiprtcProgram program, int count, const char* const* options) {
  ++counts.compile;
  for (int index = 0; options && index < count; ++index)
    if (!std::strcmp(options[index], "-DPEARLHASH_DOT4=2")) dot8_requested = true;
  // Unlisted targets: gfx1300 has dot1 instructions only, gfx1301 neither, so HIPRTC refuses those variants.
  const bool refused = ((fault == 21 || fault == 23) && dot8_requested) || fault == 22;
  const char* const arch = fault == 19                  ? "--offload-arch=gfx1030"
                           : fault == 21 || fault == 23 ? "--offload-arch=gfx1300"
                           : fault == 22                ? "--offload-arch=gfx1301"
                           : fault == 20                ? "--offload-arch=gfx1100"
                                                        : "--offload-arch=gfx1201";
  compile_options_match = count == 3 && options && std::strcmp(options[0], "-O3") == 0 &&
                          std::strcmp(options[1], "--std=c++17") == 0 && std::strcmp(options[2], arch) == 0;
  return !program || refused || fault == 4 || fault == 5 || fault == 6 || fault == 9 ? 1 : HIPRTC_SUCCESS;
}
static hiprtcResult get_log_size(hiprtcProgram program, std::size_t* size) {
  ++counts.log_size;
  if (!program || fault == 5) return 1;
  *size = 4096;
  if (fault == 9) fail_allocation = true;
  return HIPRTC_SUCCESS;
}
static hiprtcResult get_log(hiprtcProgram, char* output) {
  ++counts.log;
  if (fault == 6) return 1;
  std::strcpy(output, "fake compiler diagnostic");
  return HIPRTC_SUCCESS;
}
static hiprtcResult get_code_size(hiprtcProgram, std::size_t* size) {
  ++counts.code_size;
  if (fault == 7) return 1;
  *size = fault == 17 ? 0 : 4096;
  if (fault == 18) *size = 64 * 1024 * 1024 + 1;
  if (fault == 10) fail_allocation = true;
  return HIPRTC_SUCCESS;
}
static hiprtcResult get_code(hiprtcProgram, char* output) {
  ++counts.code;
  if (fault == 8 || fault == 17) return 1;
  std::memset(output, 0, 4096);
  std::memcpy(output, "fake code", 9);
  return HIPRTC_SUCCESS;
}
static hiprtcResult destroy_program(hiprtcProgram* program) {
  if (*program) {
    ++counts.destroys;
    program_live = false;
  } else {
    ++counts.null_destroys;
  }
  // Deliberately do not clear the API out-parameter: the owner must clear its own record.
  return HIPRTC_SUCCESS;
}
static const char* error_string(hiprtcResult) { return "fake compiler error"; }
static hipError_t hipSetDevice(hipDevice_t) { return hipSuccess; }
static hipError_t hipGetDeviceProperties(hipDeviceProp_t* properties, hipDevice_t) {
  if (fault == 15) return 1;
  if (arch_override) std::strcpy(properties->gcnArchName, arch_override);
  // gfx1010 has neither WMMA nor packed int8 dot products; gfx1030 has dot4 but no WMMA.
  if (fault == 11) std::strcpy(properties->gcnArchName, "gfx1010");
  if (fault == 19) std::strcpy(properties->gcnArchName, "gfx1030");
  if (fault == 21 || fault == 23) std::strcpy(properties->gcnArchName, "gfx1300");
  if (fault == 22) std::strcpy(properties->gcnArchName, "gfx1301");
  // gfx1100 has gfx11 WMMA: every algorithm builds its gfx11 kernel.
  if (fault == 20) std::strcpy(properties->gcnArchName, "gfx1100");
  return hipSuccess;
}
static const char* hipGetErrorString(hipError_t) { return "fake HIP error"; }
static hipError_t hipModuleLoadData(hipModule_t* module, const void* image) {
  ++counts.module_load;
  if (program_live) ++counts.load_with_program;
  module_code_match = image && std::memcmp(image, "fake code", 9) == 0;
  *module = &handles[1];
  return hipSuccess;
}
static hipError_t hipModuleGetFunction(hipFunction_t* function, hipModule_t, const char*) {
  *function = &handles[2];
  return hipSuccess;
}
static hipError_t hipEventCreate(hipEvent_t* event) {
  *event = &handles[3];
  return hipSuccess;
}
static hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
static hipError_t hipModuleUnload(hipModule_t) { return hipSuccess; }
namespace sycl {
struct device {};
struct queue {
  device get_device() const { return {}; }
};
} // namespace sycl
static bool mom_is_hip(const sycl::device&) { return true; }
#include "../amd-features.h"
namespace mom {
void hip_queue_identity(sycl::queue&, hipDevice_t& device, hipStream_t& stream) {
  if (fault == 16) throw std::runtime_error("fake HIP interop");
  device = 0;
  stream = &handles[5];
}
void hip_queue_device(sycl::queue& queue, hipDevice_t& device) {
  hipStream_t stream = nullptr;
  hip_queue_identity(queue, device, stream);
}
class HiprtcApi {
public:
  decltype(&::create_program) create_program = ::create_program;
  decltype(&::compile_program) compile_program = ::compile_program;
  decltype(&::get_log_size) get_log_size = ::get_log_size;
  decltype(&::get_log) get_log = ::get_log;
  decltype(&::get_code_size) get_code_size = ::get_code_size;
  decltype(&::get_code) get_code = ::get_code;
  decltype(&::destroy_program) destroy_program = ::destroy_program;
  decltype(&::error_string) error_string = ::error_string;
  std::string error = "HIPRTC unavailable";
  bool available() const { return fault != 1; }
  static HiprtcApi& instance() {
    static HiprtcApi api;
    return api;
  }
};
namespace jit_cache {
std::uint64_t hash(const std::string&) { return 1; }
std::filesystem::path file(const std::string&) { return {}; }
// Case 23 already cached gfx1300's probe outcome (dot1).
std::vector<char> read(const std::filesystem::path&) {
  return fault == 23 ? std::vector<char>{'1'} : std::vector<char>{};
}
template <typename Loader> bool load(const std::filesystem::path&, Loader) { return false; }
void write(const std::filesystem::path&, const std::vector<char>& bytes) {
  if (bytes.size() == 1) stored_probe = bytes[0];
}
} // namespace jit_cache
} // namespace mom

#include "capability.inc"
#include "octopus-kernel.inc"
#include "owner.inc"
#include "compile.inc"
static constexpr unsigned GPU_MAX_HITS = 8;
static constexpr char octopus_amd_walk_source[] = "WALK";
static std::optional<bool> mom_env_flag(const char*) { return std::nullopt; }
#include "octopus.inc"
#include "walahash.inc"
struct Buffers {
  void* Ap = &handles[2];
  void* Bp = &handles[3];
  uint32_t* transcript = reinterpret_cast<uint32_t*>(&handles[4]);
  int transcript_rows = 256;
};
#include "proof-axis.h"
using mom_pearlhash::kAmdLaneCols;
using mom_pearlhash::kAmdLaneRows;
#include "env-parse.inc"
#include "pearl.inc"

static void check(bool valid, const char* message) {
  if (!valid) throw std::runtime_error(message);
}

static void check_octopus_walk(sycl::queue& queue, std::string_view route) {
  OctopusAmdWmma value;
  check(value.ensure(queue, 64), "could not initialize Octopus matrix kernel");
  const bool gfx11 = route == "toom" || route == "gfx11";
  const bool dot1_toom = route == "dot1-toom" || route == "dot1-toom-split";
  check(value.walk_gfx11 == gfx11 && value.walk_toom == (route == "toom" || dot1_toom) &&
            value.walk_split == (route == "dot1-toom-split"),
        "Octopus walk flags changed");
  check(value.ensure_walk(137) == (route != "fallback"), "Octopus walk availability changed");
  std::string expected;
  if (route != "fallback") {
    expected = "#define OCTOPUS_PAGES 137u\n#define OCTOPUS_MAX_HITS 8\n";
    if (gfx11) expected += "#define OCTOPUS_GFX11 1\n";
    if (route == "dot1" || dot1_toom) expected += "#define OCTOPUS_DOT4 1\n";
    if (route == "toom" || dot1_toom) expected += "#define OCTOPUS_TOOM 1\n";
    if (route == "dot1-toom-split") expected += "#define OCTOPUS_SPLIT 1\n";
    expected += octopus_amd_walk_source;
  }
  check(walk_prefix == expected, "Octopus walk HIPRTC specialization changed");
}

int main(int argc, char** argv) {
  try {
    if (argc == 4 && std::strcmp(argv[1], "octopus-walk") == 0) {
      check(std::strlen(argv[2]) < sizeof(hipDeviceProp_t::gcnArchName), "invalid architecture name");
      arch_override = argv[2];
      sycl::queue queue;
      check_octopus_walk(queue, argv[3]);
      std::puts("PASS Octopus persistent walk selection");
      return 0;
    }
    check(argc == 3, "expected algorithm and case");
    const int algorithm = std::atoi(argv[1]);
    fault = std::atoi(argv[2]);
    check(algorithm >= 1 && algorithm <= 3, "invalid algorithm");
    check(fault >= 0 && fault <= 23, "invalid case");
    if (fault == 15 || fault == 16) {
      sycl::queue queue;
      const auto any = [](const auto&) { return true; };
      check(!mom::hip_tuning_enabled(queue, [] { return true; }, any), "optional HIP probe accepted a fault");
      check(!mom::hip_tuning_enabled(queue, []() -> bool { throw 1; }, any), "device error escaped tuning probe");
    }
    if (fault == 15) {
      sycl::queue queue;
      std::string reason;
      check(!mom::hip_gfx12_int8_wmma_supported(queue, &reason), "HIP capability property failure was accepted");
      check(reason == "hipGetDeviceProperties: fake HIP error", "HIP capability property failure lost its reason");
      std::puts("PASS capability property failure");
      return 0;
    }
    if (fault == 16) {
      try {
        sycl::queue queue;
        (void)mom::hip_gfx12_int8_wmma_supported(queue);
        check(false, "HIP capability interop failure was swallowed");
      } catch (const std::runtime_error& error) {
        check(std::string(error.what()) == "fake HIP interop", "HIP capability interop failure changed");
        std::puts("PASS capability interop propagation");
        return 0;
      }
    }
    static_assert(!std::is_copy_constructible_v<mom::HiprtcProgram>);
    static_assert(!std::is_copy_assignable_v<mom::HiprtcProgram>);
    if (fault == 13) {
      {
        mom::HiprtcProgram program(mom::HiprtcApi::instance());
        check(program.get() == nullptr, "empty program is not null");
        program.reset();
        program.reset();
      }
      check(counts.destroys == 0 && counts.null_destroys == 0, "empty program was destroyed");
      std::puts("PASS empty owner");
      return 0;
    }
    if (fault == 14) {
      {
        mom::HiprtcProgram program(mom::HiprtcApi::instance());
        check(create_program(program.address(), "source", "owner", 0, nullptr, nullptr) == 0, "owner create failed");
        program.reset();
        check(program.get() == nullptr, "reset retained handle");
        program.reset();
      }
      check(counts.destroys == 1 && !program_live, "reset/destructor repeated destruction");
      std::puts("PASS explicit reset");
      return 0;
    }
    bool result = false, allocation = false;
    sycl::queue queue;
    try {
      if (algorithm == 1) {
        OctopusAmdWmma value;
        result = value.ensure(queue, 64);
      } else if (algorithm == 2) {
        WalaHashAmdWmma value;
        result = value.ensure(queue);
      } else {
        PearlHashHipSearch value;
        result = value.ensure(queue, Buffers{}, 256, 256, 2048, 128);
      }
    } catch (const std::bad_alloc&) { allocation = true; }
    // WalaHash has no packed dot product kernel; a dot4-only or unlisted GPU keeps its portable route. Unlisted
    // targets probe dot8 then dot1 (21: dot1 accepted, 22: both refused) unless the cache holds the outcome (23).
    const bool unsupported = fault == 11 || ((fault == 19 || fault >= 21) && algorithm == 2);
    const bool succeeds = fault == 0 || fault == 20 || ((fault == 19 || fault == 21 || fault == 23) && !unsupported);
    const bool has_program = fault != 1 && fault != 2 && !unsupported && fault != 12;
    const unsigned programs = fault == 1 || unsupported ? 0u : fault == 21 || fault == 22 ? 2u : 1u;
    check(counts.creates == programs, "create count changed");
    check(stored_probe == (succeeds && fault >= 21 ? '1' : 0), "probe outcome cached wrongly");
    check(counts.destroys == (has_program ? programs : 0u), "temporary program not destroyed once");
    check(!program_live, "temporary program leaked");
    check(counts.null_destroys == 0, "null program passed to destroy");
    const unsigned failure_calls[] = {counts.compile, counts.log_size, counts.log, counts.code_size, counts.code};
    check(algorithm == 3 || !counts.compile || compile_options_match, "HIPRTC compile options changed");
    if (fault >= 4 && fault <= 8) check(failure_calls[fault - 4] == 1, "fault injection stage was not reached");
    if (fault == 17 || fault == 18) check(counts.code_size == 1 && counts.code == 0, "invalid program image was read");
    check(counts.load_with_program == 0, "module loaded before compiler program destruction");
    check(counts.module_load == (succeeds ? 1u : 0u), "module load count changed");
    check(!succeeds || module_code_match, "module load did not receive compiled code");
    check(result == succeeds, "fallback/success result changed");
    check(allocation == ((fault == 9 || fault == 10) && algorithm != 3), "allocation exception boundary changed");
    check(allocation_faults == (fault == 9 || fault == 10 ? 1u : 0u), "allocation injection did not execute");
    std::puts("PASS actual-source RTC lifetime");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL %s\n", error.what());
    return 1;
  }
}

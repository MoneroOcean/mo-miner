#include "hip-fixture.h"
#include "rtc-program-fixture.h"

#define HIP_VERSION 70100000
struct hipDeviceProp_t {
  char gcnArchName[64] = "gfx1201:feature";
  int warpSize = 32, multiProcessorCount = 16, maxThreadsPerBlock = 1024;
  size_t sharedMemPerBlock = 65536;
};
static bool compile_options_match = true, module_code_match = false;
static bool dot8_requested = false; // the current program asks for v_dot4_i32_iu8 (an unlisted target's first probe)
static char stored_probe = 0;       // probe outcome written to the kernel cache
static const char* arch_override;
static std::string walk_prefix;

hiprtcResult RtcApi::create_program(hiprtcProgram* output, const char* source, const char* name, int,
                                    const char* const*, const char* const*) {
  dot8_requested = source && std::strstr(source, "#define OCTOPUS_DOT4 2");
  if (std::strcmp(name, "octopus-walk.hip") == 0) walk_prefix = source;
  return rtc_mock_create_handle(output);
}
hiprtcResult RtcApi::compile_program(hiprtcProgram program, int count, const char* const* options) {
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
  compile_options_match = hipCompileOptions(count, options, arch);
  return refused || rtc_mock_compile_fails(program) ? 1 : HIPRTC_SUCCESS;
}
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
  module_code_match = image && std::memcmp(image, "fake code", 9) == 0;
  return rtc_load_module(module, 1);
}
static hipError_t hipModuleGetFunction(hipFunction_t* function, hipModule_t, const char*) {
  return rtc_handle(function, 2);
}
static hipError_t hipEventCreate(hipEvent_t* event) { return rtc_handle(event, 3); }
static hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
static hipError_t hipModuleUnload(hipModule_t) { return hipSuccess; }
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
struct HiprtcApi : RtcApi {
  static constexpr RtcImage image{17, 64u << 20};
  static int get_code_size(hiprtcProgram, std::size_t* size) { return image.size(size); }
  static int get_code(hiprtcProgram, char* output) { return image.read(output); }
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
#include "pearl.inc"

static void check_octopus_walk(sycl::queue& queue, std::string_view route) {
  OctopusAmdWmma value;
  require(value.ensure(queue, 64), "could not initialize Octopus matrix kernel");
  const bool gfx11 = route == "toom" || route == "gfx11";
  const bool dot1_toom = route == "dot1-toom" || route == "dot1-toom-split";
  const bool toom = route == "toom" || route == "gfx12" || dot1_toom;
  require(value.walk_gfx11 == gfx11 && value.walk_toom == toom && value.walk_split == (route == "dot1-toom-split"),
          "Octopus walk flags changed");
  require(value.ensure_walk(137) == (route != "fallback"), "Octopus walk availability changed");
  std::string expected;
  if (route != "fallback") {
    expected = "#define OCTOPUS_PAGES 137u\n#define OCTOPUS_MAX_HITS 8\n";
    if (gfx11) expected += "#define OCTOPUS_GFX11 1\n";
    if (route == "dot1" || dot1_toom) expected += "#define OCTOPUS_DOT4 1\n";
    if (toom) expected += "#define OCTOPUS_TOOM 1\n";
    if (route == "dot1-toom-split") expected += "#define OCTOPUS_SPLIT 1\n";
    expected += octopus_amd_walk_source;
  }
  require(walk_prefix == expected, "Octopus walk HIPRTC specialization changed");
}

int main(int argc, char** argv) {
  return run_checked_main([&] {
    if (argc == 4 && std::strcmp(argv[1], "octopus-walk") == 0) {
      require(std::strlen(argv[2]) < sizeof(hipDeviceProp_t::gcnArchName), "invalid architecture name");
      arch_override = argv[2];
      sycl::queue queue;
      check_octopus_walk(queue, argv[3]);
      std::puts("PASS Octopus persistent walk selection");
      return 0;
    }
    int algorithm = 0;
    require(read_fault_args(argc, argv, {&algorithm, &fault}), "expected algorithm and case");
    require(algorithm >= 1 && algorithm <= 3, "invalid algorithm");
    require(fault >= 0 && fault <= 23, "invalid case");
    if (fault == 15 || fault == 16) {
      sycl::queue queue;
      const auto any = [](const auto&) { return true; };
      require(!mom::hip_tuning_enabled(queue, [] { return true; }, any), "optional HIP probe accepted a fault");
      require(!mom::hip_tuning_enabled(queue, []() -> bool { throw 1; }, any), "device error escaped tuning probe");
    }
    if (fault == 15) {
      sycl::queue queue;
      std::string reason;
      require(!mom::hip_gfx12_int8_wmma_supported(queue, &reason), "HIP capability property failure was accepted");
      require(reason == "hipGetDeviceProperties: fake HIP error", "HIP capability property failure lost its reason");
      std::puts("PASS capability property failure");
      return 0;
    }
    if (fault == 16) {
      try {
        sycl::queue queue;
        (void)mom::hip_gfx12_int8_wmma_supported(queue);
        require(false, "HIP capability interop failure was swallowed");
      } catch (const std::runtime_error& error) {
        require(std::string(error.what()) == "fake HIP interop", "HIP capability interop failure changed");
        std::puts("PASS capability interop propagation");
        return 0;
      }
    }
    if (fault == 13 || fault == 14)
      return run_rtc_owner_case<mom::HiprtcProgram>(fault, mom::HiprtcApi::instance(), RtcApi::create_program);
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
    const unsigned programs = fault == 1 || unsupported ? 0u : fault == 21 || fault == 22 ? 2u : 1u;
    check_rtc_programs(programs);
    require(stored_probe == (succeeds && fault >= 21 ? '1' : 0), "probe outcome cached wrongly");
    require(algorithm == 3 || !counts.compile || compile_options_match, "HIPRTC compile options changed");
    if (fault == 17 || fault == 18)
      require(counts.code_size == 1 && counts.code == 0, "invalid program image was read");
    require(counts.module_load == (succeeds ? 1u : 0u), "module load count changed");
    require(!succeeds || module_code_match, "module load did not receive compiled code");
    require(result == succeeds, "fallback/success result changed");
    require(allocation == ((fault == 9 || fault == 10) && algorithm != 3), "allocation exception boundary changed");
    std::puts("PASS actual-source RTC lifetime");
    return 0;
  });
}

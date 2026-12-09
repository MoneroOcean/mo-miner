// Intel device memory without device-memory compression, requested per allocation through Level Zero.
//
// The Intel compute runtime compresses device USM on Xe2 (Arc B580) by default, and tables read at random then run at
// the compression's rate, not the memory's (intelUncompressedAlgos in compiler-policy.js). Linux workers turn it off
// for the whole process with the runtime's debug keys, which the Windows driver build does not read. There the workers
// of those algorithms get MOM_INTEL_UNCOMPRESSED=1, and on Battlemage every device allocation of mom_usm_alloc() and
// the NexaPoW table comes from zeMemAllocDevice with two descriptors:
// - the compression hint UNCOMPRESSED (ze_memory_compression_hints_ext_desc_t), honoured from compute runtime 26.35
//   on (SVMAllocsManager::getGraphicsAllocationTypeAndCompressionPreference reads uncompressedHint) and ignored before;
// - the ray-tracing allocation descriptor (ze_raytracing_mem_alloc_ext_desc_t). Ray-tracing memory is never
//   compressed: the same function enables compression only for allocations without allocFlags.rtAllocation, in every
//   runtime version checked (26.31, 26.35, 26.40, 26.44, December 2026 head). Its only other effect is a 48-bit
//   address range on products that need it for ray tracing.
// Windows driver 32.0.101.8860 (Level Zero 1.15.38308) ignores the hint but not the descriptor: Arc B580, same build,
// Etchash 21.12 -> 27.55 MH/s, Autolykos2 40.54 -> 53.50 MH/s, XelisHashV3 2.16 -> 3.00 KH/s.
// A driver that rejects either descriptor fails the call, and the request takes the ordinary SYCL allocation, as
// before; one that ignores both returns ordinary compressed memory, also as before. Only Battlemage takes this path:
// Alchemist (Arc A770) does not compress device USM by default and gains nothing from it.
#if !defined(MOM_SYCL_ADAPTIVECPP)
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#if !defined(_WIN32) && !defined(MOM_EMBEDDED_SYCL_JIT)
#include <dlfcn.h>
#endif
#include <mutex>
#include <unordered_map>

#if defined(MOM_EMBEDDED_SYCL_JIT)
// Native builds link the Level Zero loader statically together with the SYCL runtime.
extern "C" int32_t zeMemAllocDevice(void*, const void*, size_t, size_t, void*, void**);
extern "C" int32_t zeMemFree(void*, void*);
#endif

namespace {

// The few Level Zero declarations used here, with the values of the specification's ze_api.h (ABI-stable).
struct ZeDescriptor {
  uint32_t stype;
  const void* next;
  uint32_t flags;
};
struct ZeDeviceMemAllocDesc {
  uint32_t stype;
  const void* next;
  uint32_t flags;
  uint32_t ordinal;
};
constexpr uint32_t ZE_STYPE_DEVICE_MEM_ALLOC_DESC = 0x15, ZE_STYPE_COMPRESSION_HINTS_EXT_DESC = 0x1000b,
                   ZE_STYPE_RAYTRACING_MEM_ALLOC_EXT_DESC = 0x10002,
                   ZE_STYPE_RELAXED_ALLOCATION_LIMITS_EXP_DESC = 0x00020001, ZE_COMPRESSION_HINT_UNCOMPRESSED = 2,
                   ZE_RELAXED_ALLOCATION_MAX_SIZE = 1;
using ZeMemAllocDevice = int32_t (*)(void*, const void*, size_t, size_t, void*, void**);
using ZeMemFree = int32_t (*)(void*, void*);

struct ZeMemoryApi {
  ZeMemAllocDevice alloc = nullptr;
  ZeMemFree free = nullptr;
};

// Development builds load the SYCL runtime's loader as a shared library: use that already-loaded instance, so the
// handles the runtime hands out stay valid. Resolved on first use, after the runtime has opened its device.
const ZeMemoryApi& ze_memory_api() {
  static const ZeMemoryApi resolved = [] {
    ZeMemoryApi api;
#if defined(MOM_EMBEDDED_SYCL_JIT)
    api.alloc = zeMemAllocDevice;
    api.free = zeMemFree;
#elif defined(_WIN32)
    if (const HMODULE loader = GetModuleHandleA("ze_loader.dll")) {
      api.alloc = reinterpret_cast<ZeMemAllocDevice>(GetProcAddress(loader, "zeMemAllocDevice"));
      api.free = reinterpret_cast<ZeMemFree>(GetProcAddress(loader, "zeMemFree"));
    }
#else
    if (void* const loader = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_NOLOAD)) {
      api.alloc = reinterpret_cast<ZeMemAllocDevice>(dlsym(loader, "zeMemAllocDevice"));
      api.free = reinterpret_cast<ZeMemFree>(dlsym(loader, "zeMemFree"));
      dlclose(loader); // drops only the reference taken here; the runtime keeps the library loaded
    }
#endif
    if (!api.alloc || !api.free) api = {};
    return api;
  }();
  return resolved;
}

bool intel_uncompressed_requested() {
  static const bool requested = mom_env_flag("MOM_INTEL_UNCOMPRESSED").value_or(false);
  return requested;
}

std::mutex intel_uncompressed_mutex;
std::unordered_map<void*, void*> intel_uncompressed_contexts; // allocation -> Level Zero context

} // namespace

// Null means the request stays on the ordinary allocation path (not requested, not Level Zero, or the call failed).
void* mom_intel_alloc_uncompressed(sycl::queue& queue, const size_t bytes) {
  if (!intel_uncompressed_requested() || !bytes) return nullptr;
  try {
    const sycl::device device = queue.get_device();
    if (device.get_backend() != sycl::backend::ext_oneapi_level_zero || !mom_is_bmg_g21(device)) return nullptr;
    const ZeMemoryApi& api = ze_memory_api();
    if (!api.alloc) return nullptr;
    void* const context = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(queue.get_context());
    void* const native_device = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(device);
    // Above the device's single-allocation limit the runtime itself adds the relaxed-limits descriptor
    // (UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS, set by the compiler policy); do the same.
    const ZeDescriptor relaxed{ZE_STYPE_RELAXED_ALLOCATION_LIMITS_EXP_DESC, nullptr, ZE_RELAXED_ALLOCATION_MAX_SIZE};
    const bool large = bytes > device.get_info<sycl::info::device::max_mem_alloc_size>();
    const ZeDescriptor hint{ZE_STYPE_COMPRESSION_HINTS_EXT_DESC, large ? &relaxed : nullptr,
                            ZE_COMPRESSION_HINT_UNCOMPRESSED};
    const ZeDescriptor ray_tracing{ZE_STYPE_RAYTRACING_MEM_ALLOC_EXT_DESC, &hint, 0};
    const ZeDeviceMemAllocDesc desc{ZE_STYPE_DEVICE_MEM_ALLOC_DESC, &ray_tracing, 0, 0};
    void* pointer = nullptr;
    if (api.alloc(context, &desc, bytes, 256, native_device, &pointer) != 0 || !pointer) return nullptr;
    try {
      const std::lock_guard<std::mutex> lock(intel_uncompressed_mutex);
      intel_uncompressed_contexts.emplace(pointer, context);
    } catch (...) {
      api.free(context, pointer);
      return nullptr;
    }
    return pointer;
  } catch (...) { return nullptr; }
}

// False when `pointer` did not come from mom_intel_alloc_uncompressed(), so the caller frees it as ordinary USM.
bool mom_intel_free_uncompressed(void* const pointer) noexcept {
  if (!intel_uncompressed_requested()) return false;
  void* context = nullptr;
  {
    const std::lock_guard<std::mutex> lock(intel_uncompressed_mutex);
    const auto found = intel_uncompressed_contexts.find(pointer);
    if (found == intel_uncompressed_contexts.end()) return false;
    context = found->second;
    intel_uncompressed_contexts.erase(found);
  }
  ze_memory_api().free(context, pointer);
  return true;
}
#endif

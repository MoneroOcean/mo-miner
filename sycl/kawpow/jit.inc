// DPC++ CUDA-backend kawpow JIT: build the per-period search kernel from SYCL *source* at runtime with the ProgPoW
// program baked in as a `const` struct, so the random-math interpreter folds to straight-line constant ops
// (spec-constants do NOT fold on this backend; baking matches the Intel spec-const speedup). The device code is the
// SAME sycl/kawpow/device.inc the AOT build uses; read at runtime and appended after a self-contained prelude
// (constants/structs/FastModData) plus the baked program/dag-mod and a free-function-kernel wrapper. Built whenever the
// binary can target CUDA (MOM_SYCL_HAS_CUDA: the dpcpp-cuda and dpcpp-combined modes); the source-JIT path is taken at
// runtime only on a CUDA device.
#if defined(MOM_SYCL_HAS_CUDA)
#if defined(MOM_EMBEDDED_SYCL_JIT)
// Generated from the maintained device fragments at build time; no release source extraction.
#include "kawpow-jit-resources.inc"
#else
#ifdef _WIN32
// These locate the loaded module (GetModuleHandleEx + GetModuleFileName) so the packaged kawpow_device.inc can ship
// beside it. A translation unit that already has <windows.h> (CUDA builds reach it through nvidia-features.h ->
// cuda-api.h -> runtime/system-driver.h) must use the SDK's declarations, which take an HMODULE; redeclaring them
// with void* conflicts. Otherwise declare just these two instead of including <windows.h>, whose _Interlocked*
// intrinsics clash with MSVC's <atomic> under clang -fsycl ("ambiguous").
#if defined(_WINDOWS_)
using KawpowModuleHandle = HMODULE;
#else
extern "C" __declspec(dllimport) int __stdcall GetModuleHandleExA(unsigned long, const char*, void**);
extern "C" __declspec(dllimport) unsigned long __stdcall GetModuleFileNameA(void*, char*, unsigned long);
using KawpowModuleHandle = void*;
#endif
#else
#include <dlfcn.h> // dladdr: locate the loaded module so packaged device source can ship beside it
#endif
#endif // MOM_EMBEDDED_SYCL_JIT

// Prelude: everything sycl/kawpow/device.inc relies on (it assumes constants/structs/FastModData are
// already defined). Kept byte-compatible with the host KawpowProgram/FastModData so the emitted
// literal initializers below bind correctly; the kawpow test vector guards against drift.
static const char* const KAWPOW_JIT_PRELUDE = R"KJP(
#define MO_KAW_JIT_FOLD 1   // make device.inc force-inline so the baked program const-folds
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/work_group_static.hpp>
#include <cstdint>
using std::uint8_t;
using std::uint32_t;
using std::uint64_t;
namespace syclexp = sycl::ext::oneapi::experimental;

// The shared device body uses the miner wrappers so DPC++/AMDGPU AOT can select
// native wave permutes. CUDA source-JIT has the normal SYCL subgroup builtins.
inline uint32_t mom_select_from_group(const sycl::sub_group& group, uint32_t value, uint32_t lane) {
  return sycl::select_from_group(group, value, lane);
}
inline uint32_t mom_shift_group_left(const sycl::sub_group& group, uint32_t value, uint32_t delta) {
  return sycl::shift_group_left(group, value, delta);
}

constexpr uint32_t KAWPOW_LANES         = 16, KAWPOW_REGS          = 32, KAWPOW_DAG_LOADS     = 4;
constexpr uint32_t KAWPOW_CACHE_WORDS   = 4096, KAWPOW_CNT_DAG       = 64, KAWPOW_CNT_CACHE     = 11;
constexpr uint32_t KAWPOW_CNT_MATH      = 18, KAWPOW_DATA_LOADS    = 256 / (sizeof(uint32_t) * KAWPOW_LANES);
constexpr uint32_t FNV_PRIME            = 0x01000193U, FNV_OFFSET_BASIS     = 0x811c9dc5U;
constexpr uint32_t MAX_KAWPOW_OUTPUTS   = 15;
constexpr uint32_t RAVENCOIN_KAWPOW[15] = {
  0x00000072, 0x00000041, 0x00000056, 0x00000045, 0x0000004E,
  0x00000043, 0x0000004F, 0x00000049, 0x0000004E, 0x0000004B,
  0x00000041, 0x00000057, 0x00000050, 0x0000004F, 0x00000057
};

struct KawpowCacheOp { uint32_t src, dst, merge_mode, merge_shift; };
struct KawpowMathOp { uint32_t src1, src2, dst, math_selector, merge_mode, merge_shift; };
struct KawpowDataOp { uint32_t dst, merge_mode, merge_shift; };
struct KawpowProgram {
  KawpowCacheOp cache[KAWPOW_CNT_CACHE];
  KawpowMathOp math[KAWPOW_CNT_MATH];
  KawpowDataOp data[KAWPOW_DATA_LOADS];
};
struct KawpowResult {
  uint32_t count;
  uint64_t nonce[MAX_KAWPOW_OUTPUTS];
  uint32_t output[MAX_KAWPOW_OUTPUTS][8], mix_hash[MAX_KAWPOW_OUTPUTS][8];
};
// Older on-disk Keccak sidecars also compile the DAG helper when included by the search JIT.
constexpr uint32_t NODE_WORDS = 16;
struct Uint2 { uint32_t x, y; };
struct alignas(16) DagLoad { uint32_t s[KAWPOW_DAG_LOADS]; };  // 16B-align -> one 128-bit dag load (see kawpow.cpp)
struct Kiss99 { uint32_t z, w, jsr, jcong; };

// FastModData / fast_mod_dev mirror sycl/lib-internal.h (the AOT build pulls them from there).
struct FastModData { uint32_t reciprocal, increment, shift, divisor; };
inline uint32_t fast_mod_dev(const uint32_t a, const FastModData d) {
  const uint64_t t = a;
  const uint32_t q = static_cast<uint32_t>(((t + d.increment) * d.reciprocal) >> d.shift);
  return a - q * d.divisor;
}
)KJP";

// Free-function-kernel wrapper. Mirrors the AOT CUDA search lambda, but reads the baked
// BAKED_PROGRAM/BAKED_DAGMOD consts (which fold) and gets work-group local memory from
// work_group_static instead of a local_accessor. Appended after the device .inc + the baked consts.
static const char* const KAWPOW_JIT_WRAPPER = R"KJW(
extern "C"
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void KAWPOW_JIT_KERNEL_NAME(const uint8_t* d_input, const DagLoad* __restrict__ d_dag_load, KawpowResult* d_result,
                       uint32_t intensity, uint64_t start_nonce, uint64_t target, int is_test) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  static syclexp::work_group_static<uint32_t[KAWPOW_CACHE_WORDS]> c_dag;
  const uint32_t lid = item.get_local_id(0);
  const uint32_t gid = item.get_global_id(0);
  const bool active = gid < intensity;
  const uint64_t full_nonce = start_nonce + gid;

  for (uint32_t word = lid * KAWPOW_DAG_LOADS; word < KAWPOW_CACHE_WORDS;
       word += item.get_local_range(0) * KAWPOW_DAG_LOADS) {
    const DagLoad load = d_dag_load[word / KAWPOW_DAG_LOADS];
    for (unsigned i = 0; i < KAWPOW_DAG_LOADS; ++i) {
      c_dag[word + i] = load.s[i];
    }
  }
  item.barrier(sycl::access::fence_space::local_space);

  const auto sg = item.get_sub_group();
  const uint32_t lane_id = static_cast<uint32_t>(sg.get_local_id()[0]) & (KAWPOW_LANES - 1);

  // The per-algo keccak seal is baked into the JIT source as JIT_SEAL/JIT_MAGIC (kawpow_emit_seal),
  // injected after kawpow_device_src() (which defines SealMode) and before this WRAPPER. KawPoW and
  // EvrProgPow use SealMode::KAWPOW with different magic; FiroPow uses SealMode::FIRO.
  uint32_t seed[8];
  kawpow_initial_dev(d_input, static_cast<uint32_t>(full_nonce),
                     static_cast<uint32_t>(full_nonce >> 32),
                     JIT_SEAL, JIT_MAGIC, seed);
  // See MO_KAW_COLD: the mix loop must not carry these sixteen words in registers.
  volatile uint32_t state2[8], digest[8];
  for (unsigned i = 0; i < 8; ++i)
    state2[i] = seed[i];
  const KawpowSgExchange ex{sg, static_cast<uint32_t>(sg.get_local_id()[0]) & ~(KAWPOW_LANES - 1u)};
  uint32_t* const c_dag_ptr = &c_dag[0];
  // JIT_REGS/JIT_CNT_CACHE/JIT_CNT_MATH are baked per-variant (kawpow_emit_shape), injected after the
  // device .inc and before this WRAPPER: KawPoW/FiroPow/EvrProgPow 32/11/18, MeowPow 16/6/9.
  kawpow_search_dev<KawpowSgExchange, uint32_t*, JIT_REGS, JIT_CNT_CACHE, JIT_CNT_MATH>(
    ex, lane_id, state2, c_dag_ptr, d_dag_load, BAKED_PROGRAM, BAKED_DAGMOD, digest);

  uint32_t mix_digest[8];
  for (unsigned i = 0; i < 8; ++i) {
    seed[i] = state2[i];
    mix_digest[i] = digest[i];
  }
  uint32_t final_state[25];
  kawpow_final_dev(seed, mix_digest, JIT_SEAL, JIT_MAGIC, final_state);
  if ((is_test && gid == 0) || (active && target && kawpow_meets_target_words(final_state, target))) {
    store_kawpow_result(d_result, full_nonce, final_state, mix_digest);
  }
}
)KJW";

#if !defined(MOM_EMBEDDED_SYCL_JIT)
// Read an optional JIT source candidate; empty/unreadable files allow the next candidate.
static std::string kawpow_read_file(const std::string& path) {
  if (path.empty()) return {};
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// Directory of the loaded mom.node (so kawpow_device.inc can ship beside it). dladdr on POSIX;
// GetModuleHandleEx/GetModuleFileName on Windows (dlfcn is Linux-only).
static std::string kawpow_module_dir() {
#ifdef _WIN32
  KawpowModuleHandle mod = nullptr;
  // 0x4 = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, 0x2 = ..._UNCHANGED_REFCOUNT; MAX_PATH = 260.
  if (GetModuleHandleExA(0x4u | 0x2u, reinterpret_cast<const char*>(&kawpow_read_file), &mod)) {
    char buf[260] = {};
    const unsigned long n = GetModuleFileNameA(mod, buf, sizeof(buf));
    if (n > 0 && n < sizeof(buf)) {
      const std::string p(buf, n);
      const size_t slash = p.find_last_of("/\\");
      if (slash != std::string::npos) return p.substr(0, slash);
    }
  }
  return {};
#else
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&kawpow_read_file), &info) && info.dli_fname) {
    const std::string p = info.dli_fname;
    const size_t slash = p.find_last_of('/');
    if (slash != std::string::npos) return p.substr(0, slash);
  }
  return {};
#endif
}
#endif // MOM_EMBEDDED_SYCL_JIT

// Use immutable linked fragments in native mode. Engineering/legacy releases retain module-
// adjacent files, source-tree fallback and MOM_KAWPOW_DEVICE_INC. Either path assembles once
// and caches the same device/Keccak bytes; native mode never probes a source file on disk.
static const std::string& kawpow_device_src() {
  static const std::string src = [] {
#if defined(MOM_EMBEDDED_SYCL_JIT)
    std::string device_source(embedded_resource("kawpow-device.inc"));
    std::string keccak_source(embedded_resource("kawpow-keccak.inc"));
    if (device_source.empty() || keccak_source.empty())
      throw std::string("kawpow JIT: missing embedded device/keccak source");
#else
    // MOM_KAWPOW_DEVICE_INC names an explicit device.inc before the module-relative candidates.
    const char* const env = std::getenv("MOM_KAWPOW_DEVICE_INC");
    const std::string dir = kawpow_module_dir();
    const std::string candidates[] = {
        env ? std::string(env) : std::string(),
        dir.empty() ? std::string() : dir + "/kawpow_device.inc",
        dir.empty() ? std::string() : dir + "/sycl/kawpow/device.inc",
        // Development addons are under build/<lin|win>/Release.
        dir.empty() ? std::string() : dir + "/../../../sycl/kawpow/device.inc",
        dir.empty() ? std::string() : dir + "/../../sycl/kawpow/device.inc",
        "sycl/kawpow/device.inc",
    };
    std::string device_path, device_source;
    for (const std::string& path : candidates) {
      device_source = kawpow_read_file(path);
      if (!device_source.empty()) {
        device_path = path;
        break;
      }
    }
    if (device_source.empty())
      throw std::string("kawpow JIT: cannot find kawpow_device.inc beside mom.node or in "
                        "sycl/kawpow/ (set MOM_KAWPOW_DEVICE_INC)");

    const size_t slash = device_path.find_last_of("/\\");
    const std::string source_dir = slash == std::string::npos ? std::string() : device_path.substr(0, slash);
    const std::string keccak_candidates[] = {
        source_dir.empty() ? std::string() : source_dir + "/keccak.inc",
        source_dir.empty() ? std::string() : source_dir + "/kawpow_keccak.inc",
        dir.empty() ? std::string() : dir + "/kawpow_keccak.inc",
        dir.empty() ? std::string() : dir + "/../../../sycl/kawpow/keccak.inc",
        dir.empty() ? std::string() : dir + "/../../sycl/kawpow/keccak.inc",
        "sycl/kawpow/keccak.inc",
    };
    std::string keccak_source;
    for (const std::string& path : keccak_candidates) {
      keccak_source = kawpow_read_file(path);
      if (!keccak_source.empty()) break;
    }
    if (keccak_source.empty()) throw std::string("kawpow JIT: cannot find kawpow_keccak.inc beside the device source");
#endif

    const std::string marker = "#include \"keccak.inc\"";
    const size_t marker_pos = device_source.find(marker);
    if (marker_pos == std::string::npos) throw std::string("kawpow JIT: device source has no keccak include marker");
    device_source.replace(marker_pos, marker.size(), keccak_source);
    return device_source;
  }();
  return src;
}

// Serialize the program and modulus in declaration order so JIT compilation can fold selectors.
static std::string kawpow_emit_baked(const KawpowProgram& p, const FastModData& m) {
  // Emit one struct's brace-init "{a,b,c,...},"; pass fields in declaration order (no field names,
  // so order is the only thing binding the literal to the struct layout).
  const auto braces = [](std::initializer_list<uint32_t> fields) {
    std::string r = "{";
    const char* sep = "";
    for (const uint32_t v : fields) {
      r += sep + std::to_string(v);
      sep = ",";
    }
    return r + "},";
  };
  std::string s = "static const KawpowProgram BAKED_PROGRAM = {{";
  for (const auto& o : p.cache) s += braces({o.src, o.dst, o.merge_mode, o.merge_shift});
  s += "},{";
  for (const auto& o : p.math) s += braces({o.src1, o.src2, o.dst, o.math_selector, o.merge_mode, o.merge_shift});
  s += "},{";
  for (const auto& o : p.data) s += braces({o.dst, o.merge_mode, o.merge_shift});
  s += "}};\n";
  s += "static const FastModData BAKED_DAGMOD = {" + std::to_string(m.reciprocal) + "," + std::to_string(m.increment) +
       "," + std::to_string(m.shift) + "," + std::to_string(m.divisor) + "};\n";
  return s;
}

// Bake the per-algo keccak seal (mode + 15 magic words) into the JIT source as file-scope consts the
// WRAPPER reads, mirroring the Intel SealParams path. KawPoW and EvrProgPow use SealMode::KAWPOW with
// different magic; FiroPow uses SealMode::FIRO (magic ignored device-side, emitted as zeros). SealMode
// is defined by kawpow_device_src(), so this must be injected AFTER it and BEFORE the WRAPPER.
static std::string kawpow_emit_seal(const SealMode seal, const uint32_t magic[15]) {
  std::string s = "static const SealMode JIT_SEAL = SealMode::";
  s += (seal == SealMode::FIRO) ? "FIRO" : "KAWPOW";
  s += ";\nstatic const uint32_t JIT_MAGIC[15] = {";
  const char* sep = "";
  for (unsigned i = 0; i < 15; ++i) {
    s += sep + std::to_string(magic[i]);
    sep = ",";
  }
  s += "};\n";
  return s;
}

// Bake the per-variant inner-loop shape (REGS/CNT_CACHE/CNT_MATH) as JIT_* macros the WRAPPER passes as
// template args to kawpow_search_dev so the program-application chain unrolls to the active counts.
// KawPoW/FiroPow/EvrProgPow 32/11/18; MeowPow 16/6/9. Injected after the device .inc, before the WRAPPER.
static std::string kawpow_emit_shape(const uint32_t regs, const uint32_t cnt_cache, const uint32_t cnt_math) {
  return "#define JIT_REGS " + std::to_string(regs) + "\n#define JIT_CNT_CACHE " + std::to_string(cnt_cache) +
         "\n#define JIT_CNT_MATH " + std::to_string(cnt_math) + "\n";
}

// Every live runtime image needs a distinct free-function kernel symbol. The current and prefetched
// period bundles coexist, and older DPC++ ProgramManager bookkeeping aliases two dynamic images that
// both export `kawpow_search_jit`, eventually asserting while their images are removed. Hash the full
// bundle key (including the DAG modulus) and retain the period in readable form.
static std::string kawpow_jit_kernel_name(const uint64_t period, const FastModData& dag_mod, const SealMode seal,
                                          const uint32_t magic[15], const uint32_t regs, const uint32_t cnt_cache,
                                          const uint32_t cnt_math, const uint32_t l2_keep_pages = 0) {
  uint64_t hash = 1469598103934665603ull;
  const auto add = [&](const uint32_t word) {
    hash ^= word;
    hash *= 1099511628211ull;
  };
  add((uint32_t)period);
  add((uint32_t)(period >> 32));
  add(dag_mod.reciprocal);
  add(dag_mod.increment);
  add(dag_mod.shift);
  add(dag_mod.divisor);
  add(static_cast<uint32_t>(seal));
  for (unsigned i = 0; i < 15; ++i) add(magic[i]);
  add(regs);
  add(cnt_cache);
  add(cnt_math);
  add(l2_keep_pages);
  std::ostringstream name;
  name << "kawpow_search_jit_p" << period << "_h" << std::hex << hash;
  return name.str();
}

// DAG pages the search loads with default caching (device.inc): 3/4 of the device's L2 where the caller keeps pages by
// default (SM 12.0, the only architecture measured; the caller decides because this file is also compiled by the
// SDK-independent source emitter, which has no CUDA device query); elsewhere every page streams as before.
// MOM_KAWPOW_L2_KEEP_MIB overrides it on any CUDA device (0 streams every page).
static uint32_t kawpow_l2_keep_pages(const sycl::device& device, const bool keep_by_default) {
  uint32_t mib = 0;
  uint64_t bytes = 0;
  if (mom_parse_env_u32("MOM_KAWPOW_L2_KEEP_MIB", mib)) bytes = static_cast<uint64_t>(mib) << 20;
  else if (keep_by_default) bytes = device.get_info<sycl::info::device::global_mem_cache_size>() / 4 * 3;
  return static_cast<uint32_t>(std::min<uint64_t>(bytes / 256, UINT32_MAX / KAWPOW_LANES));
}

// Prefix the JIT source with the device's kept-page count (device.inc defaults it to 0).
static std::string kawpow_emit_l2_keep(const uint32_t pages) {
  return "#define KAWPOW_L2_KEEP_PAGES " + std::to_string(pages) + "U\n";
}

// Replace the wrapper's single export placeholder with the bundle-specific kernel symbol.
static std::string kawpow_named_jit_wrapper(const std::string& kernel_name) {
  constexpr const char token[] = "KAWPOW_JIT_KERNEL_NAME";
  std::string wrapper = KAWPOW_JIT_WRAPPER;
  const size_t pos = wrapper.find(token);
  if (pos == std::string::npos) throw std::string("kawpow JIT: kernel-name placeholder is missing");
  wrapper.replace(pos, sizeof(token) - 1, kernel_name);
  return wrapper;
}

#endif // MOM_SYCL_HAS_CUDA

constexpr uint32_t FNV_PRIME = 0x01000193u;
constexpr int LIGHT_CACHE_NUM_ITEMS = 1179641;   // x 64B  = 72 MiB
constexpr int FULL_DATASET_NUM_ITEMS = 37748717; // x 128B = 4.6 GiB
constexpr int FULL_DATASET_ITEM_PARENTS = 512;
constexpr int NUM_DATASET_ACCESSES = 32;
constexpr int LIGHT_CACHE_ROUNDS = 3;
// fixed FishHash seed (FishHash.cpp)
static constexpr uint8_t FISH_SEED[32] = {0xeb, 0x01, 0x63, 0xae, 0xf2, 0xab, 0x1c, 0x5a, 0x66, 0x31, 0x0c,
                                          0x1c, 0x14, 0xd6, 0x0f, 0x42, 0x55, 0xa9, 0xb3, 0x9b, 0x0e, 0xdf,
                                          0x26, 0x53, 0x98, 0x44, 0xf1, 0x17, 0xad, 0x67, 0x21, 0x19};

using FishResult = PowHits<>;

// The NVPTX pipelines leave BLAKE3's rounds rolled: each then reads its message schedule from a table
// and its words from the thread stack. In the memory-bound cooperative kernels that traffic competes
// with the DAG reads (RTX 5060 Ti: FishHash 32.47 -> 33.55 MH/s, KarlsenHashV2 31.51 -> 33.80).
#if (defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)) && defined(__clang__)
#define MOM_BLAKE3_UNROLL _Pragma("unroll")
#endif
#include "../blake3-device.inc"
#include "../ethash-keccak.inc"

// FishHash feeds either the four seed words or one eight-word cache node to legacy Keccak-512.
// Padding fits in the nine-lane rate in both cases. Read all input before writing an aliased node.
template <unsigned Words> inline void keccak512(uint64_t* out, const uint64_t* input) {
  static_assert(Words == 4 || Words == 8);
  uint64_t state[25]{};
  for (unsigned i = 0; i < Words; ++i) state[i] = input[i];
  state[Words] = 1;
  state[8] |= uint64_t{1} << 63;
  keccakF1600(state);
  for (unsigned i = 0; i < 8; ++i) out[i] = state[i];
}

inline uint32_t fnv1_dev(uint32_t u, uint32_t v) { return (u * FNV_PRIME) ^ v; }

// Each u64 contains two independent FNV-1 lanes; carries must never cross the 32-bit boundary.
inline uint64_t fish_fnv_pair(uint64_t a, uint64_t b) {
  const uint32_t lo = fnv1_dev(static_cast<uint32_t>(a), static_cast<uint32_t>(b));
  const uint32_t hi = fnv1_dev(static_cast<uint32_t>(a >> 32), static_cast<uint32_t>(b >> 32));
  return lo | (static_cast<uint64_t>(hi) << 32);
}

inline uint64_t fish_mix_word(uint64_t mix, uint64_t first, uint64_t second, uint64_t third) {
  return first * fish_fnv_pair(mix, second) + (mix ^ third);
}

inline uint32_t fish_fold(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  return fnv1_dev(fnv1_dev(fnv1_dev(a, b), c), d);
}

// ---- dataset item (calculate_dataset_item_1024): 128 bytes = 16 u64 = 32 u32 ----
// item_state for one 64-byte half. cache: light cache (LIGHT_CACHE_NUM_ITEMS x 8 u64).
// Derive one dataset half through the ordered light-cache parent accesses.
inline void fish_item_half(const uint64_t* __restrict cache, uint32_t index, uint64_t mix[8]) {
  for (unsigned i = 0; i < 8; ++i) mix[i] = cache[(index % LIGHT_CACHE_NUM_ITEMS) * 8 + i];
  // mix.word32s[0] ^= index  (low 32 bits of mix[0])
  mix[0] ^= (uint64_t)index;
  keccak512<8>(mix, mix);
  for (uint32_t round = 0; round < (uint32_t)FULL_DATASET_ITEM_PARENTS; ++round) {
    // t = fnv1(index ^ round, mix.word32s[round % 16]);  word32s[w] = (w even) low : high of mix[w/2]
    const unsigned w = round % 16;
    const uint32_t mw = (w & 1) ? (uint32_t)(mix[w / 2] >> 32) : (uint32_t)mix[w / 2];
    const uint32_t t = fnv1_dev(index ^ round, mw);
    const uint32_t parent = t % (uint32_t)LIGHT_CACHE_NUM_ITEMS;
    // mix = fnv1(mix, cache[parent]) over 16 u32
    const uint64_t* pc = cache + (size_t)parent * 8;
    for (unsigned k = 0; k < 8; ++k) mix[k] = fish_fnv_pair(mix[k], pc[k]);
  }
  keccak512<8>(mix, mix);
}

// item -> 16 u64 (128 bytes)
// Join two independently derived halves into a 128-byte dataset item.
inline void fish_dataset_item(const uint64_t* __restrict cache, uint32_t index, uint64_t out[16]) {
  fish_item_half(cache, index * 2, out);         // out[0..7]
  fish_item_half(cache, index * 2 + 1, out + 8); // out[8..15]
}

// ---- Read-only-cache (LDG) DAG load + software prefetch (NVIDIA only) ----
// The FULL DAG-gather is random-access-LATENCY bound: 3 independent 128B item reads per access at
// data-dependent indices, and the 32 accesses are serial. d_dag is const __restrict, which on the
// CUDA backend *should* let the load go through the read-only data cache (ld.global.nc / LDG), but
// the SYCL->NVPTX lowering does not reliably emit .nc for this u64 gather. Force it: ld.global.nc
// keeps the line in the read-only/L1 texture cache (the DAG is read-only for the entire search),
// which on the LSU side widens the per-SM in-flight-miss window without contending for the regular
// global-load cache other warps use. The same 64 bits at the same address are returned -> identical
// value, identical hash. Off the nvptx device pass this is the plain dereference (unchanged
// Intel/CPU codegen, and unchanged for the lazy FULL=false path which never calls it).
inline uint64_t fish_dag_ld(const uint64_t* __restrict p) {
#if defined(__NVPTX__) && (!defined(MOM_SYCL_ADAPTIVECPP) || defined(__CUDA_ARCH__))
  uint64_t v;
  asm("ld.global.nc.u64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}

// Non-semantic hint: pull a DAG item's 128B line toward L1 as soon as its index is known, so the
// LSU overlaps that miss with the serial per-element fold below (and the prior access's tail).
// A prefetch never changes a loaded value, so the computed hash is unaffected; no-op off nvptx.
inline void fish_dag_prefetch(const uint64_t* __restrict p) {
#if defined(__NVPTX__) && (!defined(MOM_SYCL_ADAPTIVECPP) || defined(__CUDA_ARCH__))
  asm volatile("prefetch.global.L1 [%0];" ::"l"(p));
#else
  (void)p;
#endif
}

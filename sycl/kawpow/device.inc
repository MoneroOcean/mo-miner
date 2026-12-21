// Device-side KawPow code, shared verbatim by the AOT build (this file is #included by
// kawpow.cpp) and by the DPC++ CUDA runtime-source JIT path (read at runtime and appended
// after a prelude that defines the constants/structs/FastModData). Keep it self-contained:
// it may rely only on constants/structs/FastModData/fast_mod_dev being already defined.

// Force-inline the program-application chain ONLY on the runtime-JIT path, where a baked `const KawpowProgram` must
// const-propagate through it (the interpreter switches then fold to single ops). On the AOT build (Intel icx / NVIDIA
// AOT) plain `inline` is used so the compiler chooses inlining itself — forcing always_inline there spills registers
// and cost ~16% on Intel. MO_KAW_JIT_FOLD is defined only by the JIT prelude (sycl/kawpow/jit.inc).
#if defined(MO_KAW_JIT_FOLD) && defined(__clang__)
#define MO_KAW_AINLINE inline __attribute__((always_inline))
#else
#define MO_KAW_AINLINE inline
#endif

// Seed and digest words are read or written once per lane hash, never inside the 64-step mix loop.
// The CUDA source-JIT keeps them in thread-local memory (volatile) so they do not occupy registers
// across that loop: the kernel's register count sets how many threads an SM keeps resident.
#if defined(MO_KAW_JIT_FOLD)
// DAG pages kept L2-resident by the CUDA source-JIT search (see the DAG load); the host prepends the device's value.
#ifndef KAWPOW_L2_KEEP_PAGES
#define KAWPOW_L2_KEEP_PAGES 0U
#endif
#define MO_KAW_COLD volatile
// Fully unroll the fixed-count seal, mix-fill and digest loops there as well: their tables fold to
// constants and their arrays stay in registers instead of the thread stack.
#define MO_KAW_UNROLL _Pragma("unroll")
#else
#define MO_KAW_COLD
#define MO_KAW_UNROLL
#endif

MO_KAW_AINLINE uint32_t fnv1a(uint32_t& h, const uint32_t d) {
  h = (h ^ d) * FNV_PRIME;
  return h;
}

// Advance the consensus PRNG; draw order determines the generated program.
MO_KAW_AINLINE uint32_t kiss99(Kiss99& st) {
  st.z = 36969 * (st.z & 65535) + (st.z >> 16);
  st.w = 18000 * (st.w & 65535) + (st.w >> 16);
  const uint32_t mwc = (st.z << 16) + st.w;
  st.jsr ^= st.jsr << 17;
  st.jsr ^= st.jsr >> 13;
  st.jsr ^= st.jsr << 5;
  st.jcong = 69069 * st.jcong + 1234567;
  return (mwc ^ st.jcong) + st.jsr;
}

inline uint32_t merge_shift(const uint32_t selector) { return ((selector >> 16) % 31) + 1; }

MO_KAW_AINLINE uint32_t rotl32_dev(const uint32_t value, const uint32_t shift) {
  const uint32_t s = shift & 31U;
  return (value << s) | (value >> ((0U - s) & 31U));
}

MO_KAW_AINLINE uint32_t rotr32_dev(const uint32_t value, const uint32_t shift) {
  const uint32_t s = shift & 31U;
  return (value >> s) | (value << ((0U - s) & 31U));
}

MO_KAW_AINLINE uint32_t fnv_dev(const uint32_t x, const uint32_t y) { return x * FNV_PRIME ^ y; }

MO_KAW_AINLINE uint32_t mul_hi_dev(const uint32_t a, const uint32_t b) {
  return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) >> 32);
}

// The CUDA source-JIT links the SYCL builtins only after optimization, so sycl::clz, popcount and min
// would each stay a call inside the unrolled program. The compiler builtins lower to one instruction.
#if defined(MO_KAW_JIT_FOLD)
MO_KAW_AINLINE uint32_t clz_dev(const uint32_t x) { return x ? static_cast<uint32_t>(__builtin_clz(x)) : 32U; }
MO_KAW_AINLINE uint32_t popcount_dev(const uint32_t x) { return static_cast<uint32_t>(__builtin_popcount(x)); }
MO_KAW_AINLINE uint32_t min_dev(const uint32_t a, const uint32_t b) { return a < b ? a : b; }
#else
inline uint32_t clz_dev(const uint32_t x) { return sycl::clz(x); }
inline uint32_t popcount_dev(const uint32_t x) { return sycl::popcount(x); }
inline uint32_t min_dev(const uint32_t a, const uint32_t b) { return sycl::min(a, b); }
#endif

// Interpret the consensus math selector; the final selector maps to population count.
MO_KAW_AINLINE uint32_t random_math_dev(const uint32_t a, const uint32_t b, const uint32_t selector) {
  switch (selector) {
  case 0: return a + b;
  case 1: return a * b;
  case 2: return mul_hi_dev(a, b);
  case 3: return min_dev(a, b);
  case 4: return rotl32_dev(a, b);
  case 5: return rotr32_dev(a, b);
  case 6: return a & b;
  case 7: return a | b;
  case 8: return a ^ b;
  case 9: return clz_dev(a) + clz_dev(b);
  default: return popcount_dev(a) + popcount_dev(b);
  }
}

// Merge a program result with consensus unsigned wraparound arithmetic.
MO_KAW_AINLINE void random_merge_dev(uint32_t& a, const uint32_t b, const uint32_t mode, const uint32_t shift) {
  switch (mode) {
  case 0: a = (a * 33) + b; break;
  case 1: a = (a ^ b) * 33; break;
  case 2: a = rotl32_dev(a, shift) ^ b; break;
  default: a = rotr32_dev(a, shift) ^ b; break;
  }
}

// Apply ProgPoW program step I and recurse: cache load I (while I < CNT_CACHE), then random math I,
// unrolled at compile time so a baked program folds to straight-line operations.
// CNT_CACHE/CNT_MATH are template non-type params (default to the KawPoW 11/18) so meowpow can run the
// shorter 6/9 sequence with the SAME KawpowProgram layout (arrays still sized at the 18/11 max; only
// the active prefix is generated/applied). KawPoW/FiroPow/EvrProgPow keep the defaults -> bit-identical.
template <unsigned I, typename LocalDag, unsigned CNT_CACHE = KAWPOW_CNT_CACHE, unsigned CNT_MATH = KAWPOW_CNT_MATH>
MO_KAW_AINLINE void apply_progpow_ops_dev(uint32_t* mix, const LocalDag& c_dag, const KawpowProgram& program) {
  if constexpr (I < CNT_MATH) {
    if constexpr (I < CNT_CACHE) {
      const KawpowCacheOp op = program.cache[I];
      const uint32_t data = c_dag[mix[op.src] & (KAWPOW_CACHE_WORDS - 1)];
      random_merge_dev(mix[op.dst], data, op.merge_mode, op.merge_shift);
    }

    const KawpowMathOp op = program.math[I];
    const uint32_t data = random_math_dev(mix[op.src1], mix[op.src2], op.math_selector);
    random_merge_dev(mix[op.dst], data, op.merge_mode, op.merge_shift);

    apply_progpow_ops_dev<I + 1, LocalDag, CNT_CACHE, CNT_MATH>(mix, c_dag, program);
  }
}

template <unsigned I>
// Unroll DAG-load merges so baked JIT selectors can constant-fold.
MO_KAW_AINLINE void apply_progpow_data_dev(uint32_t* mix, const DagLoad data_dag, const KawpowProgram& program) {
  if constexpr (I < KAWPOW_DATA_LOADS) {
    const KawpowDataOp op = program.data[I];
    random_merge_dev(mix[op.dst], data_dag.s[I], op.merge_mode, op.merge_shift);
    apply_progpow_data_dev<I + 1>(mix, data_dag, program);
  }
}

#include "keccak.inc"
MO_KAW_AINLINE uint32_t bswap32_dev(const uint32_t value) {
  return ((value & 0x000000FFU) << 24) | ((value & 0x0000FF00U) << 8) | ((value & 0x00FF0000U) >> 8) |
         ((value & 0xFF000000U) >> 24);
}

// Cross-lane exchange policies for the search loop. The GPU instantiation maps the 16 ProgPoW lanes onto one 16-wide
// subgroup and exchanges values with shuffles (no barriers); the SLM instantiation keeps the original local-memory
// exchange and runs on any device (CPU SYCL device in particular).

struct KawpowSgExchange {
  sycl::sub_group sg;
  // Base sub-group lane of this work-item's 16-lane ProgPoW group. On NVIDIA the native sub-group is a 32-wide warp
  // holding two ProgPoW groups, so shuffles must stay within the group (base 0 or 16). On a 16-wide Intel sub-group
  // this is always 0, reproducing the original lane indices.
  uint32_t base;
  inline uint32_t lane(const uint32_t l) const { return base + l; }

  // Broadcast the selected nonce seed without crossing the 16-lane team boundary.
  template <typename Word>
  inline void seed(uint32_t& s0, uint32_t& s1, const Word* const state2, const uint32_t h0) const {
    s0 = mom_select_from_group(sg, state2[0], lane(h0));
    s1 = mom_select_from_group(sg, state2[1], lane(h0));
  }

  // Shuffle the next DAG index from its owning team lane.
  inline uint32_t offset(const uint32_t mix0, const uint32_t src_lane) const {
    return mom_select_from_group(sg, mix0, lane(src_lane));
  }

  // Fold team lane hashes and retain only this work-item's nonce digest.
  template <typename Word> inline void digest(Word* const digest_out, const uint32_t lane_hash, const bool keep) const {
    // Each lane j folds fnv1a(fnv1a(basis, lane_hash[j]), lane_hash[j + 8]); lanes 0..7 hold the eight results, which
    // are then distributed to every lane. shift_group_left by 8 stays within each 16-lane group on a 32-wide warp
    // (groups are 16-aligned), so only the distribution select needs rebasing.
    const uint32_t other = mom_shift_group_left(sg, lane_hash, 8);
    uint32_t fold = FNV_OFFSET_BASIS;
    fnv1a(fold, lane_hash);
    fnv1a(fold, other);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const uint32_t value = mom_select_from_group(sg, fold, lane(i));
      if (keep) digest_out[i] = value;
    }
  }
};

struct KawpowSlmExchange {
  sycl::nd_item<1> item;
  uint32_t* share;   // this lane group's 16 share slots
  uint32_t* offsets; // this lane group's offset slot
  uint32_t lane_id;
  bool cpu_offset_barrier;

  // Publish the selected seed through local memory before all lanes consume it.
  template <typename Word>
  inline void seed(uint32_t& s0, uint32_t& s1, const Word* const state2, const uint32_t h0) const {
    if (lane_id == h0) {
      share[0] = state2[0];
      share[1] = state2[1];
    }
    item.barrier(sycl::access::fence_space::local_space);
    s0 = share[0];
    s1 = share[1];
  }

  // Broadcast via local memory; CPU scheduling needs a second fence before reuse.
  inline uint32_t offset(const uint32_t mix0, const uint32_t src_lane) const {
    if (lane_id == src_lane) *offsets = mix0;
    item.barrier(sycl::access::fence_space::local_space);
    const uint32_t selected = *offsets;
    if (cpu_offset_barrier) item.barrier(sycl::access::fence_space::local_space);
    return selected;
  }

  // Fold published lane hashes, then fence before the shared slots are reused.
  template <typename Word> inline void digest(Word* const digest_out, const uint32_t lane_hash, const bool keep) const {
    share[lane_id] = lane_hash;
    item.barrier(sycl::access::fence_space::local_space);

    uint32_t digest_temp[8];
    for (unsigned i = 0; i < 8; ++i) digest_temp[i] = FNV_OFFSET_BASIS;
    for (unsigned i = 0; i < KAWPOW_LANES; ++i) { digest_temp[i % 8] = fnv1a(digest_temp[i % 8], share[i]); }
    if (keep) {
      for (unsigned i = 0; i < 8; ++i) digest_out[i] = digest_temp[i];
    }
    item.barrier(sycl::access::fence_space::local_space);
  }
};

#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
// The AdaptiveCpp CUDA worker's search form, set by kawpow.cpp: `enabled`, `stream_dag` and `cold` are JIT-specialized
// from kawpow_overlap_search, kawpow_stream_dag_load and kawpow_cold_words (state.inc); search_nonce sets `never` for
// the overlapped search, false at run time but opaque to the JIT. `cold` is read by kawpow.cpp's search_nonce alone.
struct KawpowOverlap {
  bool enabled, stream_dag, never, cold;
};

// A round's DAG entry. With stream_dag, one evict-first 128-bit load on a reflected NVIDIA PTX target, as the DPC++
// source-JIT search loads it on newer cards: the entry is read once and should not displace lines that are still
// needed. volatile keeps the overlapped form's untaken re-read a second load rather than a copy of the first. `%{ %}`:
// the generic SSCP pass parses inline assembly with host rules, where bare braces select dialects. The words are
// written through `data`: returned by value, the entry was split into 64-bit halves and the lowered SM 7.0 kernel
// differed from the measured one.
template <typename... Overlap>
inline void kawpow_dag_entry(DagLoad& data, const DagLoad* const entry, [[maybe_unused]] const Overlap... overlap) {
#if defined(__acpp_if_target_sscp)
  __acpp_if_target_sscp(if ((overlap.stream_dag || ...) && mom::nvidia::ptx_target_sm(60) != 0) {
    asm volatile("ld.global.cs.v4.u32 %{%0,%1,%2,%3%}, [%4];"
                 : "=r"(data.s[0]), "=r"(data.s[1]), "=r"(data.s[2]), "=r"(data.s[3])
                 : "l"(entry));
    return;
  })
#endif
  data = *entry;
}
#endif

// One full ProgPoW search round for this work-item's lane group: 16 hashes are
// computed cooperatively; the work-item keeps the digest of its own nonce.
// REGS/CNT_CACHE/CNT_MATH are template non-type params (default to the KawPoW 32/11/18); meowpow
// instantiates 16/6/9. mix[] is always sized at the 32-reg max so the KawpowProgram layout is shared.
// OVERLAP selects the AdaptiveCpp CUDA worker's search form (kawpow_overlap_search in state.inc): the mix fill and
// lane hash are unrolled, so mix stays in registers, and two untaken guards keep each round's DAG load ahead of the
// cache and math sequence. Only that form takes a KawpowOverlap; it is a pack so that the stock form keeps its exact
// signature, and so its exact device code, in every other worker.
template <typename Exchange, typename LocalDag, unsigned REGS = KAWPOW_REGS, unsigned CNT_CACHE = KAWPOW_CNT_CACHE,
          unsigned CNT_MATH = KAWPOW_CNT_MATH, bool OVERLAP = false, typename Word, typename... Overlap>
MO_KAW_AINLINE void kawpow_search_dev(const Exchange& ex, const uint32_t lane_id, const Word* const state2,
                                      const LocalDag& c_dag, const DagLoad* const __restrict__ dag,
                                      const KawpowProgram& program, const FastModData dag_mod, Word* const digest,
                                      const Overlap... overlap) {
  static_assert(sizeof...(Overlap) == (OVERLAP ? 1 : 0), "only the overlapped search takes a KawpowOverlap");
  for (uint32_t h0 = 0; h0 < KAWPOW_LANES; ++h0) {
    uint32_t mix[KAWPOW_REGS];
    uint32_t s0, s1;
    ex.seed(s0, s1, state2, h0);
    fill_mix_dev<REGS, OVERLAP>(s0, s1, lane_id, mix);

    for (uint32_t loop = 0; loop < KAWPOW_CNT_DAG; ++loop) {
      const uint32_t selected_offset = ex.offset(mix[0], loop & (KAWPOW_LANES - 1));
      uint32_t offset = fast_mod_dev(selected_offset, dag_mod);
      offset = offset * KAWPOW_LANES + ((lane_id ^ loop) & (KAWPOW_LANES - 1));
#if defined(MO_KAW_JIT_FOLD)
      // One 128-bit streaming load of the 16-byte-aligned entry. A DAG page is read once, and without the `.cs`
      // operator (evict-first in L1 and L2) it displaces lines that are still needed: RTX 5060 Ti KawPoW
      // 25.16 -> 25.95 MH/s; `.cg` (skip L1) changed nothing. The legacy spelling is deliberate: the source-JIT
      // module's PTX version rejects `L1::evict_first`. Pages below KAWPOW_L2_KEEP_PAGES (baked in by the host; 3/4
      // of the L2 on SM 12.0) load with default caching instead. On the RTX 5060 Ti that leaves the DAG reads per
      // hash unchanged but cuts the DRAM write-back of the thread-local seed/digest lines from 72.5 to 1.2 bytes
      // per hash (Nsight Compute): KawPoW 25.95 -> 26.01 MH/s with 24 of its 32 MiB (16 or 28 MiB: 26.01).
      DagLoad data_dag;
      if (offset < KAWPOW_L2_KEEP_PAGES * KAWPOW_LANES) {
        asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(data_dag.s[0]), "=r"(data_dag.s[1]), "=r"(data_dag.s[2]), "=r"(data_dag.s[3])
            : "l"(dag + offset));
      } else {
        asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
            : "=r"(data_dag.s[0]), "=r"(data_dag.s[1]), "=r"(data_dag.s[2]), "=r"(data_dag.s[3])
            : "l"(dag + offset));
      }
#elif defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      DagLoad data_dag;
      kawpow_dag_entry(data_dag, dag + offset, overlap...);
#else
      DagLoad data_dag = dag[offset];
#endif
      // OVERLAP: left alone, ptxas issues this load right before its first consumer, so the round's dependent cache
      // reads and math start only after the DRAM data arrives. A fence that never runs pins the load above the cache
      // reads. `never` is false at run time but opaque to the compiler; a JIT that could prove it false (for example
      // from a specialized intensity) would drop both guards silently and the load would sink back.
      if constexpr (OVERLAP)
        if ((overlap.never || ...)) sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::work_group);

      apply_progpow_ops_dev<0, LocalDag, CNT_CACHE, CNT_MATH>(mix, c_dag, program);
      // With only a fence here ptxas still hoists the DAG-word merges into the cache and math sequence, where the
      // first one waits on the load. Re-reading the same read-only entry on the untaken path makes the merged words a
      // join of two loads, which keeps the merges after the round's cache and math operations.
      if constexpr (OVERLAP) {
        if ((overlap.never || ...)) {
          sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::work_group);
          kawpow_dag_entry(data_dag, dag + offset, overlap...);
        }
      }
      apply_progpow_data_dev<0>(mix, data_dag, program);
    }

    uint32_t lane_hash = FNV_OFFSET_BASIS;
    if constexpr (OVERLAP) {
#pragma unroll
      for (unsigned i = 0; i < REGS; ++i) lane_hash = fnv1a(lane_hash, mix[i]);
    } else {
      MO_KAW_UNROLL
      for (unsigned i = 0; i < REGS; ++i) lane_hash = fnv1a(lane_hash, mix[i]);
    }

    ex.digest(digest, lane_hash, h0 == lane_id);
  }
}

// ProgPoW seal variant selector. KawPoW and EvrProgPow share the same keccak-f800 seal structure
// (15 magic words absorbed into the high state words), differing only in the magic data; FiroPow uses
// a structurally different seal with NO magic array -- just keccak padding constants. The seal is
// selected per-algo via the SealMode passed to the kernel; the program/DAG machinery is identical for
// all three (only EPOCH_LENGTH and PERIOD_LENGTH change, and those live host-side).
enum class SealMode : uint32_t { KAWPOW = 0, FIRO = 1 };

// Initial keccak-f800 absorb of header+nonce. KAWPOW/EVR: st[10..24] = the 15-word magic array.
// FIRO: st[10]=0x00000001, st[18]=0x80008081, all other high words zero (keccak padding, no magic).
// `magic` is read only in KAWPOW mode (FIRO ignores it).
MO_KAW_AINLINE void kawpow_initial_dev(const uint8_t* const input, const uint32_t nonce_low, const uint32_t nonce_high,
                                       const SealMode seal, const uint32_t* const magic, uint32_t state2[8]) {
  uint32_t st[25];
  const uint32_t* const job_words = reinterpret_cast<const uint32_t*>(input);
  for (unsigned i = 0; i < 8; ++i) st[i] = job_words[i];
  st[8] = nonce_low;
  st[9] = nonce_high;
  if (seal == SealMode::FIRO) {
    for (unsigned i = 10; i < 25; ++i) st[i] = 0;
    st[10] = 0x00000001U;
    st[18] = 0x80008081U;
  } else {
    for (unsigned i = 10; i < 25; ++i) st[i] = magic[i - 10];
  }
  keccak_f800_dev(st);
  for (unsigned i = 0; i < 8; ++i) state2[i] = st[i];
}

// Final keccak-f800 absorb of seed-hash (state2) + digest (mix). KAWPOW/EVR: st[16..24] = magic[0..8].
// FIRO: st[17]=0x00000001, st[24]=0x80008081, all other high words (st[16], st[18..23]) zero.
MO_KAW_AINLINE void kawpow_final_dev(const uint32_t state2[8], const uint32_t digest[8], const SealMode seal,
                                     const uint32_t* const magic, uint32_t final_state[25]) {
  for (unsigned i = 0; i < 8; ++i) {
    final_state[i] = state2[i];
    final_state[i + 8] = digest[i];
  }
  if (seal == SealMode::FIRO) {
    for (unsigned i = 16; i < 25; ++i) final_state[i] = 0;
    final_state[17] = 0x00000001U;
    final_state[24] = 0x80008081U;
  } else {
    for (unsigned i = 16; i < 25; ++i) final_state[i] = magic[i - 16];
  }
  keccak_f800_dev(final_state);
}

// Compare the leading big-endian 64 bits against the compact pool target.
MO_KAW_AINLINE bool kawpow_meets_target_words(const uint32_t output[8], const uint64_t target) {
  const uint32_t hash_hi = bswap32_dev(output[0]), hash_lo = bswap32_dev(output[1]);
  const uint32_t target_hi = static_cast<uint32_t>(target >> 32), target_lo = static_cast<uint32_t>(target);
  return hash_hi < target_hi || (hash_hi == target_hi && hash_lo <= target_lo);
}

// Reserve a bounded hit slot; excess hits increment count but store no payload.
inline void store_kawpow_result(KawpowResult* const result, const uint64_t nonce, const uint32_t output[8],
                                const uint32_t mix_hash[8]) {
  using atomic_ref = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                      sycl::access::address_space::global_space>;
  const uint32_t index = atomic_ref(result->count).fetch_add(1);
  if (index >= MAX_KAWPOW_OUTPUTS) return;

  result->nonce[index] = nonce;
  for (unsigned i = 0; i < 8; ++i) {
    result->output[index][i] = output[i];
    result->mix_hash[index][i] = mix_hash[i];
  }
}

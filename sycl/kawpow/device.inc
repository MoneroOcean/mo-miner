inline uint32_t fnv1a(uint32_t& h, const uint32_t d) {
  h = (h ^ d) * FNV_PRIME;
  return h;
}

// Advance the consensus PRNG; draw order determines the generated program.
inline uint32_t kiss99(Kiss99& st) {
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

inline uint32_t rotl32_dev(const uint32_t value, const uint32_t shift) {
  const uint32_t s = shift & 31U;
  return (value << s) | (value >> ((0U - s) & 31U));
}

inline uint32_t rotr32_dev(const uint32_t value, const uint32_t shift) {
  const uint32_t s = shift & 31U;
  return (value >> s) | (value << ((0U - s) & 31U));
}

inline uint32_t fnv_dev(const uint32_t x, const uint32_t y) { return x * FNV_PRIME ^ y; }

inline uint32_t mul_hi_dev(const uint32_t a, const uint32_t b) {
  return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) >> 32);
}

inline uint32_t clz_dev(const uint32_t x) { return sycl::clz(x); }
inline uint32_t popcount_dev(const uint32_t x) { return sycl::popcount(x); }
inline uint32_t min_dev(const uint32_t a, const uint32_t b) { return sycl::min(a, b); }

// Interpret the consensus math selector; the final selector maps to population count.
inline uint32_t random_math_dev(const uint32_t a, const uint32_t b, const uint32_t selector) {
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
inline void random_merge_dev(uint32_t& a, const uint32_t b, const uint32_t mode, const uint32_t shift) {
  switch (mode) {
  case 0: a = (a * 33) + b; break;
  case 1: a = (a ^ b) * 33; break;
  case 2: a = rotl32_dev(a, shift) ^ b; break;
  default: a = rotr32_dev(a, shift) ^ b; break;
  }
}

// Apply ProgPoW program step I and recurse: cache load I (while I < cnt_cache), then random math I,
// unrolled at compile time so a baked program folds to straight-line operations. The program's shape
// folds with it, so each backend keeps exactly the active steps of the variant.
template <unsigned I, typename LocalDag>
inline void apply_progpow_ops_dev(uint32_t* mix, const LocalDag& c_dag, const KawpowProgram& program) {
  if constexpr (I < PROGPOW_CNT_MATH) {
    if (I < program.cnt_math) {
      if constexpr (I < PROGPOW_CNT_CACHE) {
        if (I < program.cnt_cache) {
          const KawpowCacheOp op = program.cache[I];
          const uint32_t data = c_dag[mix[op.src] & (KAWPOW_CACHE_WORDS - 1)];
          random_merge_dev(mix[op.dst], data, op.merge_mode, op.merge_shift);
        }
      }

      const KawpowMathOp op = program.math[I];
      const uint32_t data = random_math_dev(mix[op.src1], mix[op.src2], op.math_selector);
      random_merge_dev(mix[op.dst], data, op.merge_mode, op.merge_shift);

      apply_progpow_ops_dev<I + 1, LocalDag>(mix, c_dag, program);
    }
  }
}

template <unsigned I>
// Unroll DAG-load merges so specialized selectors can constant-fold.
inline void apply_progpow_data_dev(uint32_t* mix, const DagLoad data_dag, const KawpowProgram& program) {
  if constexpr (I < KAWPOW_DATA_LOADS) {
    const KawpowDataOp op = program.data[I];
    random_merge_dev(mix[op.dst], data_dag.s[I], op.merge_mode, op.merge_shift);
    apply_progpow_data_dev<I + 1>(mix, data_dag, program);
  }
}

#include "keccak.inc"
inline uint32_t bswap32_dev(const uint32_t value) {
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

#if defined(MOM_KAWPOW_INTEL_LARGE_GRF)
// Single-team 16-lane subgroup exchange for Intel SIMD16 kernels. group_broadcast with a uniform
// lane index preserves subgroup uniformity across seed, round offset, and digest distribution so
// IGC keeps kiss99 state and fast_mod reductions in scalar uniform registers.
struct KawpowSgTeamExchange {
  sycl::sub_group sg;

  template <typename Word>
  inline void seed(uint32_t& s0, uint32_t& s1, const Word* const state2, const uint32_t h0) const {
    s0 = sycl::group_broadcast(sg, state2[0], sycl::id<1>(h0));
    s1 = sycl::group_broadcast(sg, state2[1], sycl::id<1>(h0));
  }

  inline uint32_t offset(const uint32_t mix0, const uint32_t src_lane) const {
    return sycl::group_broadcast(sg, mix0, sycl::id<1>(src_lane));
  }

  template <typename Word> inline void digest(Word* const digest_out, const uint32_t lane_hash, const bool keep) const {
    const uint32_t other = mom_shift_group_left(sg, lane_hash, 8);
    uint32_t fold = FNV_OFFSET_BASIS;
    fnv1a(fold, lane_hash);
    fnv1a(fold, other);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const uint32_t value = sycl::group_broadcast(sg, fold, sycl::id<1>(i));
      if (keep) digest_out[i] = value;
    }
  }
};
#endif

// Local-memory slots of one lane group's offset exchange (KawpowSlmExchange::offset).
constexpr uint32_t KAWPOW_OFFSET_SLOTS = 2;

struct KawpowSlmExchange {
  sycl::nd_item<1> item;
  uint32_t* share;   // this lane group's 16 share slots
  uint32_t* offsets; // this lane group's KAWPOW_OFFSET_SLOTS offset slots
  uint32_t lane_id;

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

  // Broadcast via local memory. Nothing keeps a lane group's work-items in step after the barrier: a 16-lane group can
  // span two 8-wide sub-groups (Intel SIMD8, CPU), and one of them can then write the next round's offset before the
  // other has read this one. Consecutive rounds alternate slots (src_lane is the round's low bits), so a slot is
  // written again only two rounds later, past a barrier that every work-item reaches after its read.
  inline uint32_t offset(const uint32_t mix0, const uint32_t src_lane) const {
    uint32_t* const slot = offsets + (src_lane & (KAWPOW_OFFSET_SLOTS - 1));
    if (lane_id == src_lane) *slot = mix0;
    item.barrier(sycl::access::fence_space::local_space);
    return *slot;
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
// The AdaptiveCpp CUDA worker's search form (state.inc kawpow_form). kawpow.cpp specializes each flag.
// `unroll` fully unrolls the mix fill and lane hash (kawpow.cpp search_nonce passes the program's register count as
// kawpow_search_dev's UNROLL_REGS), `stream_dag` loads each round's DAG entry evict-first, `cold` keeps the seed and
// digest words in volatile thread-local memory (read by search_nonce alone), and `guard` adds two untaken fences per
// round that keep its DAG load ahead of its cache reads. search_nonce sets `never`, which the guards test: false at
// run time but opaque to the compiler. The first `keep_pages` DAG pages use default caching even when streaming.
struct KawpowForm {
  bool unroll, stream_dag, never, cold, guard;
  uint32_t keep_pages;
};
// The form as state.inc kawpow_form and MOM_KAWPOW_FORM give it.
constexpr unsigned KAWPOW_FORM_UNROLL = 1, KAWPOW_FORM_GUARD = 2, KAWPOW_FORM_COLD = 4, KAWPOW_FORM_STREAM = 8;

// Stream each 16-byte entry above the kept prefix with one evict-first load. Volatile keeps the guarded re-read
// distinct. The generic SSCP pass parses inline assembly with host rules, so braces must be escaped with %.
// Returning by value split the measured SM 7.0 load into 64-bit halves. Write through the reference instead.
template <typename... Form>
inline void kawpow_dag_entry(DagLoad& data, const DagLoad* const dag, const uint32_t offset,
                             [[maybe_unused]] const Form... form) {
#if defined(__acpp_if_target_sscp)
  __acpp_if_target_sscp(if ((form.stream_dag || ...) && offset >= (0U + ... + form.keep_pages) * KAWPOW_LANES &&
                            mom::nvidia::ptx_target_sm(60) != 0) {
    asm volatile("ld.global.cs.v4.u32 %{%0,%1,%2,%3%}, [%4];"
                 : "=r"(data.s[0]), "=r"(data.s[1]), "=r"(data.s[2]), "=r"(data.s[3])
                 : "l"(dag + offset));
    return;
  })
#endif
  data = dag[offset];
}
#endif

// One full ProgPoW search round for this work-item's lane group: 16 hashes are
// computed cooperatively; the work-item keeps the digest of its own nonce.
// mix[] is always sized at the 32-reg max; the program's shape selects the active registers.
// The AdaptiveCpp CUDA worker passes its form (KawpowForm) and, when the form unrolls, the program's register count
// as UNROLL_REGS: a compile-time count unrolls the mix fill and lane hash so that mix stays in registers (0: the stock
// loops over program.regs). The form is a pack so that the stock search keeps its exact signature, and so its exact
// device code, in every other worker.
template <typename Exchange, typename LocalDag, uint32_t UNROLL_REGS = 0, typename Word, typename... Form>
inline void kawpow_search_dev(const Exchange& ex, const uint32_t lane_id, const Word* const state2,
                              const LocalDag& c_dag, const DagLoad* const __restrict__ dag,
                              const KawpowProgram& program, const FastModData dag_mod, Word* const digest,
                              const Form... form) {
  static_assert(sizeof...(Form) <= 1 && (sizeof...(Form) == 1 || UNROLL_REGS == 0),
                "only the AdaptiveCpp CUDA search takes a KawpowForm, and only it unrolls");
  static_assert(UNROLL_REGS <= KAWPOW_REGS, "mix holds at most KAWPOW_REGS registers");
  const uint32_t regs = UNROLL_REGS ? UNROLL_REGS : program.regs;
  for (uint32_t h0 = 0; h0 < KAWPOW_LANES; ++h0) {
    uint32_t mix[KAWPOW_REGS];
    uint32_t s0, s1;
    ex.seed(s0, s1, state2, h0);
    fill_mix_dev<UNROLL_REGS != 0>(s0, s1, lane_id, mix, regs);

    for (uint32_t loop = 0; loop < KAWPOW_CNT_DAG; ++loop) {
      // The modulus is uniform, so we can reduce the page in the publishing lane before
      // exchange. Keep the short program's order to avoid extra SIMD32 SLM spills on BMG.
      const uint32_t src_lane = loop & (KAWPOW_LANES - 1);
      uint32_t offset;
#if defined(MOM_KAWPOW_INTEL_LARGE_GRF)
      if constexpr (std::is_same_v<Exchange, KawpowSgTeamExchange>)
        offset = fast_mod_dev(ex.offset(mix[0], src_lane), dag_mod);
      else
#endif
        offset = regs == KAWPOW_REGS ? ex.offset(fast_mod_dev(mix[0], dag_mod), src_lane)
                                     : fast_mod_dev(ex.offset(mix[0], src_lane), dag_mod);
      offset = offset * KAWPOW_LANES + ((lane_id ^ loop) & (KAWPOW_LANES - 1));
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      DagLoad data_dag;
      kawpow_dag_entry(data_dag, dag, offset, form...);
#else
      DagLoad data_dag = dag[offset];
#endif
      // guard: left alone, ptxas issues this load right before its first consumer, so the round's dependent cache
      // reads and math start only after the DRAM data arrives. A fence that never runs pins the load above the cache
      // reads. Specializing the intensity would let the compiler prove `never` false, drop both guards and sink
      // the load again.
      if (((form.guard && form.never) || ...))
        sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::work_group);

      apply_progpow_ops_dev<0, LocalDag>(mix, c_dag, program);
      // With only a fence here ptxas still hoists the DAG-word merges into the cache and math sequence, where the
      // first one waits on the load. Re-reading the same read-only entry on the untaken path makes the merged words a
      // join of two loads, which keeps the merges after the round's cache and math operations.
      if constexpr (sizeof...(Form) != 0) { // kawpow_dag_entry exists in the AdaptiveCpp CUDA worker alone
        if (((form.guard && form.never) || ...)) {
          sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::work_group);
          kawpow_dag_entry(data_dag, dag, offset, form...);
        }
      }
      apply_progpow_data_dev<0>(mix, data_dag, program);
    }

    uint32_t lane_hash = FNV_OFFSET_BASIS;
    if constexpr (UNROLL_REGS != 0) {
#pragma unroll
      for (unsigned i = 0; i < regs; ++i) lane_hash = fnv1a(lane_hash, mix[i]);
    } else {
      for (unsigned i = 0; i < regs; ++i) lane_hash = fnv1a(lane_hash, mix[i]);
    }

    ex.digest(digest, lane_hash, h0 == lane_id);
  }
}

#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
// The AdaptiveCpp CUDA search in `form`. Specializing the flags and program leaves one search,
// unrolled for KawPoW's 32 registers or MeowPoW's 16, or rolled over the program's count. Forced inline, as the
// kernel body it was measured in, so that the specialized flags fold before the search is laid out.
template <typename Exchange, typename LocalDag>
inline __attribute__((always_inline)) void kawpow_search_form(const Exchange& ex, const uint32_t lane_id,
                                                              uint32_t* const state2, const LocalDag& c_dag,
                                                              const DagLoad* const __restrict__ dag,
                                                              const KawpowProgram& program, const FastModData dag_mod,
                                                              uint32_t* const digest, const KawpowForm form) {
  const auto search = [&](auto* const seed, auto* const out) {
    if (form.unroll && program.regs == KAWPOW_REGS)
      kawpow_search_dev<Exchange, LocalDag, KAWPOW_REGS>(ex, lane_id, seed, c_dag, dag, program, dag_mod, out, form);
    else if (form.unroll && program.regs == MEOWPOW_REGS)
      kawpow_search_dev<Exchange, LocalDag, MEOWPOW_REGS>(ex, lane_id, seed, c_dag, dag, program, dag_mod, out, form);
    else
      kawpow_search_dev<Exchange, LocalDag, 0>(ex, lane_id, seed, c_dag, dag, program, dag_mod, out, form);
  };
  if (form.cold) {
    // The search reads each seed word and writes each digest word once per lane hash, never inside the round loop.
    // Volatile thread-local copies keep these 16 words out of registers across that loop. Each lane stores its
    // eight digest words once (at h0 == lane_id) before the copy-out reads them.
    volatile uint32_t cold_state2[8], cold_digest[8];
    for (unsigned i = 0; i < 8; ++i) cold_state2[i] = state2[i];
    search(cold_state2, cold_digest);
    // Reload the seed for the final seal too. Otherwise the original eight words stay live
    // across the entire search despite the volatile copy.
    for (unsigned i = 0; i < 8; ++i) {
      state2[i] = cold_state2[i];
      digest[i] = cold_digest[i];
    }
  } else {
    search(state2, digest);
  }
}
#endif

// ProgPoW seal variant selector. KawPoW and EvrProgPow share the same keccak-f800 seal structure
// (15 magic words absorbed into the high state words), differing only in the magic data; FiroPow uses
// a structurally different seal with NO magic array -- just keccak padding constants. ProgPoW 0.9.2
// (PROGPOW) has neither and absorbs the header again in the final round. The seal is selected per-algo
// via the SealMode passed to the kernel.
enum class SealMode : uint32_t { KAWPOW = 0, FIRO = 1, PROGPOW = 2 };

// Initial keccak-f800 absorb of header+nonce. KAWPOW/EVR: st[10..24] = the 15-word magic array.
// FIRO: st[10]=0x00000001, st[18]=0x80008081, all other high words zero (keccak padding, no magic).
// PROGPOW: all high words zero; the 64-bit seed is (bswap(st[0]) << 32) | bswap(st[1]), and state2[0..1]
// hold its low and high word, the order in which the search hashes the seed of the other modes.
// `magic` is read only in KAWPOW mode.
inline void kawpow_initial_dev(const uint8_t* const input, const uint32_t nonce_low, const uint32_t nonce_high,
                               const SealMode seal, const uint32_t* const magic, uint32_t state2[8]) {
  uint32_t st[25];
  const uint32_t* const job_words = reinterpret_cast<const uint32_t*>(input);
  for (unsigned i = 0; i < 8; ++i) st[i] = job_words[i];
  st[8] = nonce_low;
  st[9] = nonce_high;
  if (seal == SealMode::KAWPOW) {
    for (unsigned i = 10; i < 25; ++i) st[i] = magic[i - 10];
  } else {
    for (unsigned i = 10; i < 25; ++i) st[i] = 0;
    if (seal == SealMode::FIRO) {
      st[10] = 0x00000001U;
      st[18] = 0x80008081U;
    }
  }
  keccak_f800_dev(st);
  for (unsigned i = 0; i < 8; ++i) state2[i] = st[i];
  if (seal == SealMode::PROGPOW) {
    state2[0] = bswap32_dev(st[1]);
    state2[1] = bswap32_dev(st[0]);
  }
}

// Final keccak-f800 absorb of seed-hash (state2) + digest (mix). KAWPOW/EVR: st[16..24] = magic[0..8].
// FIRO: st[17]=0x00000001, st[24]=0x80008081, all other high words (st[16], st[18..23]) zero.
// PROGPOW: st[0..7] = header again, st[8..9] = seed, st[10..17] = digest, all other words zero.
inline void kawpow_final_dev(const uint8_t* const input, const uint32_t state2[8], const uint32_t digest[8],
                             const SealMode seal, const uint32_t* const magic, uint32_t final_state[25]) {
  if (seal == SealMode::PROGPOW) {
    const uint32_t* const job_words = reinterpret_cast<const uint32_t*>(input);
    for (unsigned i = 0; i < 8; ++i) final_state[i] = job_words[i];
    final_state[8] = state2[0];
    final_state[9] = state2[1];
    for (unsigned i = 0; i < 8; ++i) final_state[i + 10] = digest[i];
    for (unsigned i = 18; i < 25; ++i) final_state[i] = 0;
    keccak_f800_dev(final_state);
    return;
  }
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
inline bool kawpow_meets_target_words(const uint32_t output[8], const uint64_t target) {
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

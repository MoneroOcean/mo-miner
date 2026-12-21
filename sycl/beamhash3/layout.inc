// BeamHash III Wagner solver kernels and per-device state. Included into beamhash3.cpp inside namespace mom_beamhash3.
//
// Pipeline (5 rounds, k=5):
//   gen/r1   : regenerate each of the 2^25 leaves, applyMix(448), scatter into bucketed[0].
//   round r  : collide bucketed[r-1] per bucket in SLM (low RESTBITS), XOR-merge, record the two parent
//              source IDs in tree[r], then -- for r<5 -- immediately apply the next round's mix and
//              scatter into the alternate bucket arena. Round 5 alone appends its compact final word
//              to a linear buffer for candidate recovery.
//   CUDA/HIP : alternate packed 64-byte rows through level 3, then retain that recovery arena while
//              level 4 emits thin 16-byte work+parent rows; MOM_BEAMHASH3_COMPACT=0 retains the older
//              CUDA-linear/HIP-fused fallback for diagnostics.
//   final    : a level-5 survivor whose merged 24-bit workBits == 0 (and 32 distinct leaves) is a
//              solution; walk tree[5..1] -> 32 leaf indices.
//
// remLen / mergeLen / padNum schedule, computed from the BeamHash III verify3 flow:
//   r1: remLen 448 (w7) padNum 1 -> mergeLen 424 (w7)   treeLen 1->2
//   r2: remLen 424 (w7) padNum 2 -> mergeLen 400 (w7)   treeLen 2->4
//   r3: remLen 400 (w7) padNum 4 -> mergeLen 376 (w6)   treeLen 4->8
//   r4: remLen 376 (w6) padNum 6 -> mergeLen 288 (w5)   treeLen 8->16
//   r5: remLen 288 (w5) padNum 9 -> mergeLen  24 (w1)   treeLen 16->32

// ---- Per-round compile-time schedule -------------------------------------------------------------
// Indexed by round r in 1..5.
constexpr unsigned ROUND_REMLEN[6] = {0, 448, 424, 400, 376, 288};  // pre-round work-bit length
constexpr unsigned ROUND_MERGELEN[6] = {0, 424, 400, 376, 288, 24}; // post-merge work-bit length
// LEVEL L holds the input to round L+1. work words stored / indices stored (= padNum of round L+1).
constexpr unsigned LEVEL_WORDS[6] = {7, 7, 7, 6, 5, 1}; // ceil(remLen_of_next_round / 64), level5=1
// Indices stored per slot: min(treeSize=2^L, MAX_PAD=9). To reconstruct round R+1's first padNum (<=9)
// indices, every node must carry its OWN first 9 (a merge takes leader.prefix ++ follower.prefix capped
// at the merged tree's stored count) -- NOT merely padNum of the next round (that under-stores the
// leader and corrupts the round-5 mix; verified offline vs the JS oracle's full-tree applyMix).
constexpr unsigned LEVEL_NIDX[6] = {1, 2, 4, 8, 9, 0}; // min(2^L, 9); level5 = final (no mix)

// Bucket records are consumed only after applyMix for the following round. BeamHash III deliberately
// discards the high 64 work bits after the round-4 mix, and after the round-5 mix only the low 48-bit
// collision key remains live. Do not carry those dead words through the random bucket arenas. Level 4
// also needs only its lead index (for canonical parent order); recovery uses the separately logged
// source ID. Linear CUDA handoff records retain LEVEL_WORDS/LEVEL_NIDX until their mix has run.
constexpr unsigned BUCKET_WORDS[6] = {7, 7, 7, 5, 1, 1}, BUCKET_NIDX[6] = {1, 2, 4, 8, 1, 0};
constexpr unsigned BUCKET_WORK_BITS[6] = {448, 424, 400, 312, 48, 24};

// ---- Bucketing: collide low 24 bits. RESTBITS in SLM, high BUCKBITS pick the global bucket. ----
constexpr unsigned RESTBITS = 10;
constexpr unsigned BUCKBITS = COLLISION_BIT_SIZE - RESTBITS; // 14
constexpr unsigned NBUCKETS = 1u << BUCKBITS;                // 16384
constexpr unsigned NRESTBINS = 1u << RESTBITS;               // 1024
// mean occupancy 2^25/16384 = 2048; measured peak ~2231 across rounds (≈ +4σ, σ=√2048≈45). 2368 keeps
// ~7.5σ over the mean (and +137 over the observed worst bucket) while trimming the bucket arena to ~3.0
// GiB. A slot overflow only drops that one element (collide clamps cnt<=NSLOTS); 7.5σ makes it astronomical.
constexpr unsigned NSLOTS = 2368;

using dev_atomic_u32 = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                        sycl::access::address_space::global_space>;
using slm_atomic_u32 = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                        sycl::access::address_space::local_space>;

// A "mixed" linear slot stores: LEVEL_WORDS[L] u64 workBits then LEVEL_NIDX[L] u32 indices. We store the u64 work words
// as 2 u32 each (lo, hi). Bucket slots use the post-mix compact shapes above; level 4 carries one explicit source word
// because its 16 dead work bits plus seven index-padding bits are three bits short of the 26-bit recovery source ID.
constexpr unsigned mixed_stride_u32(unsigned L) { return 2 * LEVEL_WORDS[L] + LEVEL_NIDX[L]; }

// Most bucket records do not need a trailing source word. A level-0 source is already its sole leaf prefix; at levels
// 1..3 the <=26-bit linear source ID fits in dead work bits followed (only where needed) by the unused high seven bits
// of stored 25-bit prefix indices. Level 4 is the compact-record exception described above. merge_workbits() masks work
// padding and prefix copies mask to 25 bits, so source metadata cannot affect PoW.
constexpr unsigned bucket_source_u32(unsigned L) { return L == 4 ? 1u : 0u; }
constexpr unsigned bucket_stride_u32(unsigned L) { return 2 * BUCKET_WORDS[L] + BUCKET_NIDX[L] + bucket_source_u32(L); }
constexpr unsigned SOURCE_BITS = 26;
constexpr uint32_t SOURCE_MASK = (1u << SOURCE_BITS) - 1u;
constexpr uint32_t INDEX_MASK = (1u << INDEX_BITS) - 1u;
constexpr uint32_t low_mask_u32(unsigned bits) { return bits >= 32 ? 0xffffffffu : ((1u << bits) - 1u); }

// Spare bits a level-L bucket record offers for packing its source ID (work-word and index padding).
constexpr unsigned bucket_source_capacity(unsigned L) {
  if (L == 0) return INDEX_BITS;
  if (L == 4) return 32;
  const unsigned work_spare = BUCKET_WORDS[L] * 64 - BUCKET_WORK_BITS[L];
  return work_spare + BUCKET_NIDX[L] * (32 - INDEX_BITS);
}
static_assert(NUM_ENTRIES + NUM_ENTRIES / 32 < (1ull << SOURCE_BITS),
              "Beam source IDs must fit the packed bucket field");
static_assert(bucket_source_capacity(1) >= SOURCE_BITS && bucket_source_capacity(2) >= SOURCE_BITS &&
                  bucket_source_capacity(3) >= SOURCE_BITS && bucket_source_capacity(4) >= SOURCE_BITS,
              "Every fused Beam level must carry its source ID losslessly");

// Embed the recovery source reference in this level's spare record bits without changing work fields.
template <unsigned L> inline void bucket_store_source(uint32_t* rec, uint32_t source) {
  source &= SOURCE_MASK;
  if constexpr (L == 0) {
    // The generated level-0 record has prefix[0] == leaf slot == source.
    return;
  } else if constexpr (L == 4) {
    rec[2 * BUCKET_WORDS[L] + BUCKET_NIDX[L]] = source;
  } else {
    constexpr unsigned work_spare = BUCKET_WORDS[L] * 64 - BUCKET_WORK_BITS[L];
    constexpr unsigned work_take = work_spare < SOURCE_BITS ? work_spare : SOURCE_BITS;
    unsigned consumed = 0;
    if constexpr (work_take > 0) {
      constexpr unsigned last = BUCKET_WORDS[L] - 1;
      uint64_t word = (uint64_t)rec[2 * last] | ((uint64_t)rec[2 * last + 1] << 32);
      // Levels 1/2 arrive already masked; level 3 intentionally drops bits 312..375 only after its
      // mix. Clear the newly dead high bits before reusing them for the recovery source ID.
      word &= ~0ull >> work_spare;
      word |= (uint64_t)(source & low_mask_u32(work_take)) << (64 - work_spare);
      rec[2 * last] = (uint32_t)word;
      rec[2 * last + 1] = (uint32_t)(word >> 32);
      source >>= work_take;
      consumed = work_take;
    }
    constexpr unsigned prefix_base = 2 * BUCKET_WORDS[L];
#pragma unroll
    for (int i = (int)BUCKET_NIDX[L] - 1; i >= 0 && consumed < SOURCE_BITS; --i) {
      const unsigned take = std::min(32u - INDEX_BITS, SOURCE_BITS - consumed);
      rec[prefix_base + (unsigned)i] |= (source & low_mask_u32(take)) << INDEX_BITS;
      source >>= take;
      consumed += take;
    }
  }
}

// Recover the source reference from the level-specific spare-bit placement.
template <unsigned L> inline uint32_t bucket_load_source(const uint32_t* rec) {
  if constexpr (L == 0) {
    return rec[2 * BUCKET_WORDS[L]] & INDEX_MASK;
  } else if constexpr (L == 4) {
    return rec[2 * BUCKET_WORDS[L] + BUCKET_NIDX[L]] & SOURCE_MASK;
  } else {
    constexpr unsigned work_spare = BUCKET_WORDS[L] * 64 - BUCKET_WORK_BITS[L];
    constexpr unsigned work_take = work_spare < SOURCE_BITS ? work_spare : SOURCE_BITS;
    uint32_t source = 0;
    unsigned consumed = 0;
    if constexpr (work_take > 0) {
      constexpr unsigned last = BUCKET_WORDS[L] - 1;
      const uint64_t word = (uint64_t)rec[2 * last] | ((uint64_t)rec[2 * last + 1] << 32);
      source = (uint32_t)(word >> (64 - work_spare)) & low_mask_u32(work_take);
      consumed = work_take;
    }
    constexpr unsigned prefix_base = 2 * BUCKET_WORDS[L];
#pragma unroll
    for (int i = (int)BUCKET_NIDX[L] - 1; i >= 0 && consumed < SOURCE_BITS; --i) {
      const unsigned take = std::min(32u - INDEX_BITS, SOURCE_BITS - consumed);
      const uint32_t chunk = (rec[prefix_base + (unsigned)i] >> INDEX_BITS) & low_mask_u32(take);
      source |= chunk << consumed;
      consumed += take;
    }
    return source;
  }
}

// The fused pipeline alternates bucket arenas by level parity. Each arena only needs the widest record
// of the levels it can hold: even levels 0/2/4, odd levels 1/3. Round 5's output is only the compact
// level-5 word, so no wide linear scratch survives between rounds.
constexpr unsigned max_bucket_stride_parity(unsigned parity) {
  unsigned m = 0;
  for (unsigned L = parity; L < NUM_ROUNDS; L += 2) m = std::max(m, bucket_stride_u32(L));
  return m;
}
constexpr unsigned MAX_BUCKET_STRIDE_EVEN = max_bucket_stride_parity(0);
constexpr unsigned MAX_BUCKET_STRIDE_ODD = max_bucket_stride_parity(1);
constexpr unsigned max_bucket_stride_all() { return std::max(MAX_BUCKET_STRIDE_EVEN, MAX_BUCKET_STRIDE_ODD); }
constexpr unsigned max_mixed_stride() {
  unsigned m = 0;
  for (unsigned L = 1; L <= NUM_ROUNDS; ++L) m = std::max(m, mixed_stride_u32(L));
  return m;
}
constexpr unsigned MAX_BUCKET_STRIDE_ALL = max_bucket_stride_all(), MAX_MIXED_STRIDE = max_mixed_stride();
constexpr size_t GENERIC_COLLISION_LOCAL_BYTES = static_cast<size_t>(NRESTBINS + 2 * NSLOTS) * sizeof(uint32_t);
constexpr size_t GENERIC_SCATTER_LOCAL_BYTES_PER_ITEM =
    static_cast<size_t>(MAX_BUCKET_STRIDE_ALL + 1) * sizeof(uint32_t);

// A round can emit slightly MORE survivors than its input (a rest-bin with c slots yields ~c*(c-1)/2
// pairs, so the expected survivor count ~ input but the tail fluctuates above 2^25). Over-provision the
// parent-log source-ID namespace and compact final arena so no survivor (and therefore no solution) is
// dropped to the cap. Level 0 is the exact 2^25 leaf-index namespace and is never materialized.
// Measured per-round survivor counts hug 2^25 to within +0.006% (e.g. 33,556,370 vs 33,554,432). The
// over-provision absorbs the input-dependent tail; 1/32 (~+1.05M slots) is ~170x the observed excess.
constexpr uint64_t MIXED_CAP = (uint64_t)(NUM_ENTRIES + NUM_ENTRIES / 32); // 2^25 * 1.03125

// ---- Compact two-arena solver -------------------------------------------------------------------
// BeamHash III was designed so the shrinking work bits and growing 25-bit index tree can share one
// 512-bit row. Levels 3 and 4 deliberately discard work bits that cannot affect a later collision;
// their complete 8/16-leaf trees then fit beside the remaining 312/48 work bits. Keeping that packed
// representation through every round removes both the wide linear CUDA handoff and the five separate
// recovery logs. This is the layout used by Beam's original BeamHashIII OpenCL solver, expressed here
// without OpenCL vector aliases so the same code can be evaluated by every SYCL backend.
struct BeamCandidate {
  uint32_t leaves[NUM_LEAVES];
};
struct alignas(16) BeamCompactRow {
  uint64_t word[8];
};
struct alignas(16) BeamLevel4Row {
  uint64_t work;
  uint32_t parent[2];
};
static_assert(sizeof(BeamCompactRow) == 64, "A compact Beam row must remain exactly 64 bytes");
static_assert(sizeof(BeamLevel4Row) == 16, "A thin Beam level-4 row must remain exactly 16 bytes");

#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
constexpr unsigned COMPACT_EARLY_BUCKET_BITS = 13, COMPACT_EARLY_SUBGROUP_BITS = 1, COMPACT_EARLY_NSLOTS = 4480;
#else
constexpr unsigned COMPACT_EARLY_BUCKET_BITS = 12, COMPACT_EARLY_SUBGROUP_BITS = 2, COMPACT_EARLY_NSLOTS = 8800;
#endif
constexpr unsigned COMPACT_LATE_BUCKET_BITS = 13, COMPACT_LATE_SUBGROUP_BITS = 1;
// A bucket-major arena places its buckets one slot count apart, so the slot count is also the bucket pitch. AMD (HIP)
// keeps its arenas bucket-major, and 4480 rows put the 8192 late buckets 2^13 x 35 bytes apart (level 3) or 2^11 x 35
// bytes (the 16-byte level-4 rows). Rounds 3 and 4 append faster at every pitch tried without that power of two (4481,
// 4484, 4496 and 4517 rows alike; RX 9060 XT round 3 20.56 -> 20.18 ms, round 4 18.08 -> 17.42 ms), as the c29 and c30
// trims do on AMD. The early levels' 8800 rows (2^11 x 275 bytes) measure the same as 8801. A combined CUDA and HIP
// AdaptiveCpp build tiles its arenas for CUDA (compact-solver.inc), so it keeps the tile-divisible 4480.
#if defined(MOM_SYCL_HAS_HIP) && !defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_ADAPTIVECPP_CUDA)
constexpr unsigned COMPACT_LATE_NSLOTS = 4481;
#else
constexpr unsigned COMPACT_LATE_NSLOTS = 4480;
#endif
constexpr unsigned COMPACT_BUCKET_SUBGROUP_BITS = 14;
constexpr unsigned COMPACT_RESTBITS = COLLISION_BIT_SIZE - COMPACT_BUCKET_SUBGROUP_BITS;
constexpr unsigned COMPACT_NRESTBINS = 1u << COMPACT_RESTBITS;
static_assert(COMPACT_RESTBITS == 10, "Compact Beam SLM geometry must retain 1024 collision chains");
static_assert(COMPACT_EARLY_BUCKET_BITS + COMPACT_EARLY_SUBGROUP_BITS == COMPACT_BUCKET_SUBGROUP_BITS &&
              COMPACT_LATE_BUCKET_BITS + COMPACT_LATE_SUBGROUP_BITS == COMPACT_BUCKET_SUBGROUP_BITS);
// Intel/HIP early rounds concentrate wide random writes into 4096 regions. CUDA keeps 8192
// regions to avoid scanning four partitions per bucket. Thin late rounds use 8192 everywhere.
constexpr unsigned compact_bucket_bits(unsigned level) {
  return level < 3 ? COMPACT_EARLY_BUCKET_BITS : COMPACT_LATE_BUCKET_BITS;
}
constexpr unsigned compact_subgroup_bits(unsigned level) {
  return level < 3 ? COMPACT_EARLY_SUBGROUP_BITS : COMPACT_LATE_SUBGROUP_BITS;
}
constexpr unsigned compact_nbuckets(unsigned level) { return 1u << compact_bucket_bits(level); }
constexpr unsigned compact_subgroups(unsigned level) { return 1u << compact_subgroup_bits(level); }
constexpr unsigned compact_nslots(unsigned level) { return level < 3 ? COMPACT_EARLY_NSLOTS : COMPACT_LATE_NSLOTS; }
constexpr size_t COMPACT_MAX_ROWS =
    std::max((size_t)compact_nbuckets(0) * compact_nslots(0), (size_t)compact_nbuckets(3) * compact_nslots(3));
constexpr unsigned COMPACT_MAX_NBUCKETS = std::max(compact_nbuckets(0), compact_nbuckets(3)), COMPACT_LOCAL_CAP = 2560;
// Words between adjacent compact bucket counters: bucket b counts at ns[b * COMPACT_COUNT_STRIDE]. Intel builds
// space them four words apart. Packed, sixteen counters share each 64-byte line and the B580 serializes their
// appends: spacing raised the B580 Linux eight-window mean from 24.76 to 25.40 Sol/s (sixteen words did no better).
// Other builds keep the packed counters.
#if (defined(__INTEL_LLVM_COMPILER) || defined(MOM_SYCL_INTEL_LAYOUT)) && !defined(MOM_SYCL_HAS_CUDA)
constexpr unsigned COMPACT_COUNT_STRIDE = 4;
#else
constexpr unsigned COMPACT_COUNT_STRIDE = 1;
#endif
constexpr size_t COMPACT_COLLISION_LOCAL_BYTES =
    static_cast<size_t>(COMPACT_NRESTBINS + 2 * COMPACT_LOCAL_CAP + 1) * sizeof(uint32_t);
// Paired logical subgroups retain each original 24-bit collision key in one workgroup.
constexpr unsigned COMPACT_PAIRED_LOCAL_CAP = 2 * COMPACT_LOCAL_CAP, COMPACT_PAIRED_NRESTBINS = 2 * COMPACT_NRESTBINS;
constexpr size_t COMPACT_PAIRED_COLLISION_LOCAL_BYTES =
    static_cast<size_t>(COMPACT_PAIRED_NRESTBINS) * sizeof(uint32_t) +
    2 * static_cast<size_t>(COMPACT_PAIRED_LOCAL_CAP) * sizeof(uint16_t) + sizeof(uint32_t);
static_assert(COMPACT_EARLY_NSLOTS <= UINT16_MAX && COMPACT_LATE_NSLOTS <= UINT16_MAX &&
                  COMPACT_PAIRED_LOCAL_CAP <= UINT16_MAX,
              "Compact paired slot indices must fit uint16_t");
constexpr size_t COMPACT_SEED_LOCAL_BYTES_PER_ITEM = sizeof(BeamCompactRow) + sizeof(uint32_t);

#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
#define MOM_BEAMHASH3_DIR_ROUNDS 1 // both CUDA workers: SM 7.0 on AdaptiveCpp, SM 8.6 on DPC++ (beamhash3_shape)
#endif
#if defined(MOM_BEAMHASH3_DIR_ROUNDS)
// The directory rounds (beam_nvidia_shape; submit_dir_round1 and the kernels after it in compact-solver.inc).
// Round 1 joins the fine seed's level 0 (FINE_* below) with the fine rounds' slot and pair caps. Rounds 1-3 write each
// row once in producer order, at an id taken from its level's counter, and append a 32-bit directory entry to the
// row's bucket: the 26-bit id and the DIR_SUB_BITS collision bits above the bucket's. Rounds 2-4 run eight
// work-groups per bucket, one per value of those bits, each joining its eighth (512 rows on average) in shared memory.
// A group holds 640 rows (+5.7 sigma) and 768 pairs (+5 sigma of 512, sigma 50.6) with their row ids in the 48 KiB
// every CUDA block gets, so two groups stay resident per SM where shared memory is 96 KiB. A group past either writes
// nothing and lists itself; the replay kernel joins it without a cap, so rounds 2-4 drop no row that the split rounds
// keep (their slot and half-bucket caps apply alike).
constexpr unsigned DIR_ID_BITS = 26, DIR_SUB_BITS = 3, DIR_SUBS = 1u << DIR_SUB_BITS;
constexpr uint32_t DIR_ID_MASK = (1u << DIR_ID_BITS) - 1u, DIR_INVALID = DIR_ID_MASK; // a row past its arena
constexpr unsigned DIR_BINS = 1u << (COLLISION_BIT_SIZE - COMPACT_LATE_BUCKET_BITS - DIR_SUB_BITS);
constexpr unsigned DIR_WG = 640, DIR_ROWS = 640, DIR_PAIR_CAP = 768;
constexpr size_t DIR_LOCAL_BYTES = DIR_ROWS * (sizeof(BeamCompactRow) + sizeof(uint32_t) + sizeof(uint16_t)) +
                                   (DIR_BINS + DIR_PAIR_CAP + 3) * sizeof(uint32_t);
// The replay holds a whole bucket's ids and chains (its rows stay in DRAM); a few groups stride over the rare entries.
constexpr unsigned DIR_REPLAY_WG = 256, DIR_REPLAY_GROUPS = 160;
constexpr size_t DIR_REPLAY_LOCAL_BYTES =
    (size_t)COMPACT_LATE_NSLOTS * (sizeof(uint32_t) + sizeof(uint16_t)) + (DIR_BINS + 1) * sizeof(uint32_t);
constexpr size_t DIR_ENTRIES = (size_t)compact_nbuckets(1) * compact_nslots(1);
// d_aux words: the id counters of levels 1-3, the replay counts of rounds 2-4, rows dropped past the arena, then the
// replay list ((bucket << DIR_SUB_BITS) | sub), reused by every round.
constexpr unsigned DIR_AUX_BUMP = 0, DIR_AUX_REPLAY = 3, DIR_AUX_DROPS = 6, DIR_AUX_LIST = 8;
constexpr size_t DIR_AUX_WORDS = DIR_AUX_LIST + (size_t)compact_nbuckets(1) * DIR_SUBS;
static_assert(DIR_ID_BITS + DIR_SUB_BITS <= 32 && COMPACT_MAX_ROWS < DIR_INVALID,
              "A directory entry holds a row id of either arena and its sub-bucket");
static_assert(compact_nbuckets(0) == compact_nbuckets(3) && compact_nslots(0) == compact_nslots(3) &&
                  compact_subgroups(0) == 2,
              "Every directory level has the same buckets and slots");
static_assert(DIR_LOCAL_BYTES <= 48 * 1024 && DIR_REPLAY_LOCAL_BYTES <= 48 * 1024 && DIR_ROWS <= DIR_WG &&
                  DIR_BINS <= DIR_WG && DIR_WG % 32 == 0 && COMPACT_LATE_NSLOTS < UINT16_MAX,
              "Directory rounds: one CUDA block's shared memory, one row per lane quad, 16-bit chain links");
#endif

// Keep arena selection consistent with compiled backend kernels and the compact-layout opt-out.
inline bool beam_compact_enabled(const sycl::device& device) {
#if defined(MOM_SYCL_PORTABLE_OPENCL)
  // The portable worker does not compile the compact kernels, so its arena selection must also
  // remain on the full solver. Otherwise it allocates compact-only state and enters the full path.
  (void)device;
  return false;
#else
  if (!mom_is_cuda(device) && !mom_is_hip(device) && !sycl_is_level_zero_gpu(device)) return false;
  // gpu-tuning.js layout writes MOM_BEAMHASH3_COMPACT; compact is the default where compiled.
  return mom_env_flag("MOM_BEAMHASH3_COMPACT").value_or(true);
#endif
}

// A gpu-tuning.js workgroup override: any width from 16 up to `cap` replaces `fallback` when it still
// fits the kernel's per-item local memory.
inline unsigned beam_env_workgroup(const sycl::device& device, const char* const name, const unsigned fallback,
                                   const unsigned cap, const size_t per_item_local) {
  unsigned long parsed = 0;
  if (!mom_parse_env_ulong(name, parsed) || parsed < 16) return fallback;
  const unsigned override = static_cast<unsigned>(std::min<unsigned long>(parsed, cap));
  return sycl_workgroup_fits(device, override, 0, per_item_local) ? override : fallback;
}

// Choose a supported launch width bounded by fixed collision and per-item scatter local-memory costs.
// Discovery and the solver share this admission: 0 means the device cannot host either kernel.
unsigned beamhash3_workgroup(const sycl::device& device) {
  const bool compact = beam_compact_enabled(device);
  const size_t fixed_local = compact ? COMPACT_COLLISION_LOCAL_BYTES : GENERIC_COLLISION_LOCAL_BYTES;
  const size_t per_item_local = compact ? COMPACT_SEED_LOCAL_BYTES_PER_ITEM : GENERIC_SCATTER_LOCAL_BYTES_PER_ITEM;
  // 128 is the smallest width in both candidate lists below, so they cannot run out of choices.
  if (!sycl_local_memory_fits(device, fixed_local) || !sycl_workgroup_fits(device, 128, 0, per_item_local)) return 0;

  if (compact) {
    unsigned preferred = (mom_is_hip(device) || sycl_is_level_zero_gpu(device)) ? 512 : 256;
#if defined(__linux__) && defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    // On V100, 128 lanes gave 24.84 Sol/s against 24.18 at 256 and 24.50 at 512 in matched runs. Pascal SM 6.1 gains
    // too (GTX 1070 10.40 -> 10.61, GTX 1080 Ti +3.3%); the RTX 2080 Ti (SM 7.5) lost 4.2% at 128.
    const int sm = mom::nvidia::compute_capability(device);
    if (sm == 70 || sm == 61) preferred = 128;
#endif
    // gpu-tuning.js compact_workgroup (or workgroup).
    return beam_env_workgroup(device, "MOM_BEAMHASH3_COMPACT_WG",
                              sycl_default_workgroup(device, {128, 256, 512}, preferred, 0, per_item_local), 512,
                              per_item_local);
  }

  // With SLM-staged collision keys, a larger WG hides the wide-record latency. Packed/fused whole-
  // solve A/Bs on Arc B580 repeated at 11.94 H/s for WG1024 versus 11.39--11.40 for WG640 (+4.8%).
  // On RTX 5060 Ti, DPC++ CUDA's 150-solve stage mean improves 172.7 -> 161.8 ms at WG768, while
  // AdaptiveCpp peaks at WG640 (151.6 ms); HIP remains flat around its WG640 default.
  unsigned preferred = sycl_is_level_zero_gpu(device) ? 1024 : 640;
#if !defined(MOM_SYCL_ADAPTIVECPP)
  if (mom_is_cuda(device)) preferred = 768;
#endif
  // gpu-tuning.js workgroup.
  return beam_env_workgroup(
      device, "MOM_BEAMHASH3_WORKGROUP",
      sycl_default_workgroup(device, {128, 256, 384, 512, 640, 768, 1024}, preferred, 0, per_item_local), 1024,
      per_item_local);
}

// ---- Fine-bucket compact layout of levels 0-3 (older NVIDIA cards, beam_nvidia_shape in compact-solver.inc) ------
// Sixteen of the 24 collision bits pick the bucket, so a bucket holds about 512 rows (32 KiB) instead of 4096. A
// work-group then reads its bucket once, in whole DRAM lines, into shared memory and joins there: a round moves each
// row through DRAM once in and once out. The 8192-bucket rounds read every row's key once per partition and reload
// both rows of every pair, about 2.6 line fetches per row; those reloads stay in L2 only where the L2 holds the
// buckets in flight (32 MiB on SM 8.9 and SM 12.0, against 2.25-6 MiB, 75-118 KiB per SM, on the cards below).
// Level 4 keeps the 8192-bucket layout and the stock final round.
constexpr unsigned FINE_BUCKET_BITS = 16, FINE_NBUCKETS = 1u << FINE_BUCKET_BITS;
constexpr unsigned FINE_BINS = 1u << (COLLISION_BIT_SIZE - FINE_BUCKET_BITS); // collision chains per bucket
// Mean occupancy 512, sigma 22.6: 640 slots are +5.7 sigma. An overflow drops that row, as in the layout above.
constexpr unsigned FINE_NSLOTS = 640, FINE_TILE_ROWS = 64;
constexpr size_t FINE_ROWS = (size_t)FINE_NBUCKETS * FINE_NSLOTS;
// A bucket joins 512 pairs on average (sigma 51; 800 when all 640 slots are used). Pairs past the list are dropped.
constexpr unsigned FINE_PAIR_CAP = 1024;
// A round's work-group gives every slot of a full bucket its own lane, in whole warps: four consecutive lanes stream
// one row.
constexpr unsigned FINE_ROUND_WG = 640;
static_assert(FINE_ROUND_WG % 32 == 0, "A fine Beam round must run whole warps");
constexpr size_t FINE_ROUND_LOCAL_BYTES = FINE_NSLOTS * sizeof(BeamCompactRow) + FINE_BINS * sizeof(uint32_t) +
                                          FINE_NSLOTS * sizeof(uint16_t) + FINE_PAIR_CAP * sizeof(uint32_t) +
                                          sizeof(uint32_t);
static_assert(FINE_NSLOTS % FINE_TILE_ROWS == 0 && FINE_NSLOTS < UINT16_MAX && FINE_ROWS <= SOURCE_MASK + 1ull,
              "Fine Beam slots must fill whole tiles, fit 16-bit chain links and 26-bit source IDs");
// A CUDA block takes at most 48 KiB of shared memory unless its kernel opts in to more, on every architecture.
static_assert(FINE_ROUND_LOCAL_BYTES + 256 <= 48 * 1024, "A fine Beam round must fit one default CUDA block");
// Physical row of a fine (bucket, slot): the tile interleave of beam_pos. 32-bit on purpose (shifts).
static_assert(FINE_ROWS * 4 <= UINT32_MAX, "Fine Beam positions and their 16-byte quarters must fit 32 bits");
inline uint32_t fine_pos(uint32_t bucket, uint32_t slot) {
  return ((slot / FINE_TILE_ROWS) * FINE_NBUCKETS + bucket) * FINE_TILE_ROWS + slot % FINE_TILE_ROWS;
}
// The row of a source ID (`bucket * FINE_NSLOTS + slot`, as the fine rounds record their parents).
inline uint32_t fine_source_pos(uint32_t source) { return fine_pos(source / FINE_NSLOTS, source % FINE_NSLOTS); }
// The fine arenas replace the split layout's (round 4 still writes the stock level 4 into them): 5.0 GiB against 4.4.
// They are admitted only where the device reports that much free memory, plus the 512 MiB the dataset admission keeps
// for the runtime (pow_memory_admits, sycl/intensity.inc), before they are allocated. 64-bit: the sum passes 2^32.
static_assert(FINE_ROWS >= COMPACT_MAX_ROWS && FINE_NBUCKETS >= COMPACT_MAX_NBUCKETS * COMPACT_COUNT_STRIDE,
              "The fine arenas must also hold the split layout's levels and counters");
constexpr uint64_t FINE_ARENA_BYTES =
    2 * ((uint64_t)FINE_ROWS * sizeof(BeamCompactRow) + (uint64_t)FINE_NBUCKETS * sizeof(uint32_t));
constexpr uint64_t FINE_FREE_BYTES = FINE_ARENA_BYTES + (512ull << 20);
constexpr bool beam_fine_memory_admits(const uint64_t free_bytes) { return free_bytes >= FINE_FREE_BYTES; }

constexpr unsigned compact_work_bits(unsigned L) { return BUCKET_WORK_BITS[L]; }
constexpr unsigned compact_tree_len(unsigned L) { return 1u << L; }

// Read a packed 25-bit tree index, including a possible work-word crossing.
inline uint32_t compact_get_index(const BeamCompactRow& row, unsigned work_bits, unsigned index) {
  const unsigned bit = work_bits + index * INDEX_BITS;
  const unsigned wi = bit >> 6;
  const unsigned off = bit & 63;
  uint64_t value = row.word[wi] >> off;
  if (off > 64 - INDEX_BITS && wi + 1 < 8) value |= row.word[wi + 1] << (64 - off);
  return (uint32_t)value & INDEX_MASK;
}

// Replace one packed tree index without disturbing the neighboring work/index bits.
inline void compact_put_index(BeamCompactRow& row, unsigned work_bits, unsigned index, uint32_t value) {
  const unsigned bit = work_bits + index * INDEX_BITS;
  const unsigned wi = bit >> 6;
  const unsigned off = bit & 63;
  const uint64_t v = (uint64_t)(value & INDEX_MASK);
  row.word[wi] |= v << off;
  if (off > 64 - INDEX_BITS && wi + 1 < 8) row.word[wi + 1] |= v >> (64 - off);
}

template <unsigned L>
// Pack this level's live work and tree into the fixed 64-byte compact row.
inline BeamCompactRow compact_make_row(const uint64_t work[WORK_WORDS], const uint32_t* tree) {
  BeamCompactRow row{};
  constexpr unsigned live_bits = compact_work_bits(L);
  constexpr unsigned full_words = live_bits / 64;
  constexpr unsigned tail_bits = live_bits & 63;
  for (unsigned i = 0; i < full_words; ++i) row.word[i] = work[i];
  if constexpr (tail_bits != 0) row.word[full_words] = work[full_words] & (~0ull >> (64 - tail_bits));
  for (unsigned i = 0; i < compact_tree_len(L); ++i) compact_put_index(row, live_bits, i, tree[i]);
  return row;
}

template <unsigned L>
// Expand compact work bits into the mixing representation without reading packed tree bits as work.
inline void compact_load_work(const BeamCompactRow& row, uint64_t work[WORK_WORDS]) {
  constexpr unsigned live_bits = compact_work_bits(L);
  constexpr unsigned full_words = live_bits / 64;
  constexpr unsigned tail_bits = live_bits & 63;
  for (unsigned i = 0; i < WORK_WORDS; ++i) work[i] = 0;
  for (unsigned i = 0; i < full_words; ++i) work[i] = row.word[i];
  if constexpr (tail_bits != 0) work[full_words] = row.word[full_words] & (~0ull >> (64 - tail_bits));
}

// Level 3 ends with a 200-bit tree starting at bit 312. Round 4 needs the first nine indices for
// applyMix, then stores all 16 parent indices starting at bit 48 in the level-4 row. Express those two
// operations as fixed bitstream splices instead of decoding 16 u32s into private memory and packing
// them again. On CUDA that temporary array caused a register-pressure cliff in round 4.
// Expand the level-three packed tree into the word stream consumed by the final mix.
inline void compact_l3_tree_stream(const BeamCompactRow& row, uint64_t tree[4]) {
  tree[0] = (row.word[4] >> 56) | (row.word[5] << 8);
  tree[1] = (row.word[5] >> 56) | (row.word[6] << 8);
  tree[2] = (row.word[6] >> 56) | (row.word[7] << 8);
  tree[3] = row.word[7] >> 56; // only the low eight bits are live
}

// Apply the last tree-dependent Beam mix using the retained level-three child trees.
inline void compact_round4_mix(uint64_t work[WORK_WORDS], const uint64_t leader[4], const uint64_t follower[4]) {
  // applyMix(remLen=288, padNum=9): append leader's eight indices and the low 24 live bits of the
  // follower's first index to the 512-bit temporary value, then perform the standard rotated sum.
  uint64_t t[8];
  for (unsigned i = 0; i < WORK_WORDS; ++i) t[i] = work[i];
  t[4] |= leader[0] << 32;
  t[5] = (leader[0] >> 32) | (leader[1] << 32);
  t[6] = (leader[1] >> 32) | (leader[2] << 32);
  t[7] = (leader[2] >> 32) | (leader[3] << 32) | ((follower[0] & 0xffffffull) << 40);
  const uint64_t result = rotl64(t[0], 29) + rotl64(t[1], 58) + rotl64(t[2], 23) + rotl64(t[3], 52) + rotl64(t[4], 17) +
                          rotl64(t[5], 46) + rotl64(t[6], 11) + rotl64(t[7], 40);
  work[0] = rotl64(result, 24);
}

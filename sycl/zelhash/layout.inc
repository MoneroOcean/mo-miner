
// CUDA needs aligned stores on both compilers; HIP is faster with the denser scalar record stream.
// Both CUDA compilers also share the CUDA record layout (exact bins as a quotient, 16-slot tiles, an 8-byte level 3,
// the low leaf-index bits in level 0) with its tiled rounds (round-cuda.inc), and coalesced leaf->position stores that
// defer the reverse lookup to recovery: the records keep the low 16 index bits, so each recovered leaf searches 1024
// map entries.
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
#define MOM_EQ_ALIGNED_GPU_RECORDS 1
#define MOM_ZELHASH_CUDA_TILES 1
#define MOM_EQ_FORWARD_MAP 1
#endif

// ---- 125,4 parameters (fluxd equihash.{h,cpp}) ----
constexpr unsigned N = 125, K = 4;
constexpr unsigned COLLISION_BIT_LENGTH = N / (K + 1);                      // 25
constexpr unsigned COLLISION_BYTE_LENGTH = (COLLISION_BIT_LENGTH + 7) >> 3; // 4
constexpr unsigned HASH_LENGTH = (K + 1) * COLLISION_BYTE_LENGTH;           // 20  (== EQUIHASH_ROW_LEN)
constexpr unsigned INDICES_PER_HASH = 512 / N;                              // 4
constexpr unsigned HASH_OUTPUT = INDICES_PER_HASH * ((N + 7) >> 3);         // 64
constexpr unsigned SUB_ELEMENT_BYTES = (N + 7) >> 3;                        // 16
constexpr uint64_t HEADER_LEN = 140;
[[maybe_unused]] constexpr uint64_t NUM_ENTRIES = 1ull << (COLLISION_BIT_LENGTH + 1); // 2^26
static_assert(HASH_LENGTH == EQUIHASH_ROW_LEN, "row length must match the host-side dump buffer width");

constexpr unsigned ceil_div_u64(uint64_t value, unsigned divisor) {
  return static_cast<unsigned>((value + divisor - 1u) / divisor);
}
constexpr unsigned ceil_sqrt(unsigned value) {
  unsigned root = 0;
  while (static_cast<uint64_t>(root) * root < value) ++root;
  return root;
}
constexpr unsigned round_up(unsigned value, unsigned alignment) {
  return (value + alignment - 1u) / alignment * alignment;
}
constexpr unsigned round_down(unsigned value, unsigned alignment) { return value / alignment * alignment; }

// Slots per bucket: the mean load plus `deviations` standard deviations, aligned (see below).
constexpr unsigned bucket_capacity(unsigned buckets, unsigned deviations, unsigned alignment,
                                   bool round_capacity_down = false) {
  // Bucket occupancy is binomial. Size the arena from its mean plus a backend-appropriate number
  // of standard deviations, then align the physical stride for vector memory transactions. This
  // derives the old hand-tuned capacities while scaling automatically if the bucket geometry changes.
  const unsigned mean = ceil_div_u64(NUM_ENTRIES, buckets);
  const unsigned limit = mean + deviations * ceil_sqrt(mean);
  return round_capacity_down ? round_down(limit, alignment) : round_up(limit, alignment);
}

// ---- Wagner solver memory plan. Intel oneAPI gains from 16384 super-buckets and 1024-lane groups:
// its ~29-KiB scratch arena amortizes each bucket with fewer register-held pairs per lane. CUDA/HIP instead lose
// materially with that geometry and retain about 8192 buckets, 1024 lanes, and a ~53-KiB arena.
// Four materialized levels hold the gen output and round-0..2 survivors. Round 3 filters its final field in-place and
// emits only zero pairs, so the otherwise 0.27--0.53-GiB level-4 stream is absent.
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
// The DPC++ CUDA rounds within AdaptiveCpp CUDA's 48 KiB of dynamic shared memory per work-group (it cannot opt a
// kernel into more, and SM 6.x allows no more). Those rounds keep TILE_ROWS records per lane in registers and stage two
// 32-bit follower planes, 8 bytes per slot, so a bucket holds at most 6144 slots: 1024 lanes x 6 records x 7 pairs,
// with DPC++'s six-sigma slot headroom and quotient bins over more, smaller buckets. Against the earlier 16384-bucket
// geometry with untiled rounds: GTX 1080 Ti 19.84 -> 27.12 Sol/s. 512 lanes x 8 records in 32 KiB (two work-groups
// per SM) gained nothing there (+0.3%): its tiled recovery was free but its rounds were not faster.
constexpr unsigned RESTBITS = 12; // packed metadata width
constexpr unsigned NBUCKETS = 11799;
constexpr unsigned NRESTBINS = ((1u << COLLISION_BIT_LENGTH) + NBUCKETS - 1u) / NBUCKETS;
constexpr unsigned MAX_SLOTS = bucket_capacity(NBUCKETS, 6u, 16u);
constexpr unsigned ROUND_WG = 1024;
constexpr unsigned TILE_PAIRS_PER_LANE = 7;
// Pair codes, then the bins' heads, sit below the chain links (round-cuda.inc).
static_assert(MAX_SLOTS % ROUND_WG == 0u && 2u * MAX_SLOTS * sizeof(uint32_t) <= 48u * 1024u &&
              NRESTBINS <= (1u << RESTBITS) && NRESTBINS <= TILE_PAIRS_PER_LANE * ROUND_WG);
#elif !defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_HAS_HIP) && !defined(MOM_SYCL_ADAPTIVECPP)
constexpr unsigned RESTBITS = 11;
constexpr unsigned BUCKBITS = COLLISION_BIT_LENGTH - RESTBITS; // 14
constexpr unsigned NBUCKETS = 1u << BUCKBITS;                  // 16384
constexpr unsigned NRESTBINS = 1u << RESTBITS;                 // 2048 exact bins per super-bucket
constexpr unsigned MAX_SLOTS = bucket_capacity(NBUCKETS, 6u, 16u);
constexpr unsigned ROUND_WG = 1024;
#elif defined(MOM_SYCL_HAS_CUDA)
// Eight fixed records per 1024-lane work-group make the collision input fully unrollable. A mildly
// larger, non-power-of-two bucket count keeps the same total capacity while reducing the per-bucket
// cap from 8704 to exactly 8192. The quotient is the exact-bin id and the remainder selects a bucket.
constexpr unsigned RESTBITS = 12; // packed metadata width
constexpr unsigned NBUCKETS = 8759;
constexpr unsigned NRESTBINS = 3831; // ceil(2^25 / 8759)
constexpr unsigned MAX_SLOTS = bucket_capacity(NBUCKETS, 6u, 16u);
constexpr unsigned ROUND_WG = 1024;
constexpr unsigned TILE_PAIRS_PER_LANE = 9;
#else
constexpr unsigned RESTBITS = 12;
constexpr unsigned BUCKBITS = COLLISION_BIT_LENGTH - RESTBITS; // 13
constexpr unsigned NBUCKETS = 1u << BUCKBITS;                  // 8192
constexpr unsigned NRESTBINS = 1u << RESTBITS;                 // 4096 exact bins per super-bucket
#if defined(MOM_SYCL_HAS_HIP)
// Three standard deviations preserve virtually every generated row while avoiding the large,
// power-of-two-related strides that concentrate progressive records in too few cache sets.
constexpr unsigned MAX_SLOTS = bucket_capacity(NBUCKETS, 3u, 16u, true);
#else
constexpr unsigned MAX_SLOTS = bucket_capacity(NBUCKETS, 5u, 64u);
#endif
constexpr unsigned ROUND_WG = 1024;
#endif
#if !defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_HAS_HIP) && !defined(MOM_SYCL_ADAPTIVECPP)
// Intel Xe benefits from walking exact-bin chains directly in SLM. Splitting the two early rounds
// keeps their larger follower records below the device's local-memory limit; later rounds fit whole.
constexpr bool ROUND_DIRECT_CHAINS = true;
#else
constexpr bool ROUND_DIRECT_CHAINS = false;
#endif
// HIP keeps each lane's bucket records in registers from the chain pass, so the follower staging passes of the
// pair-list round no longer reread the whole bucket once per field: RX 9060 XT rounds 16 / 12 / 8 -> 13 / 10 / 7 ms,
// 44.0 -> 51.2 Sol/s. DPC++ keeps the rereading form; both CUDA compilers run the tiled rounds (round-cuda.inc).
#if defined(MOM_SYCL_HAS_HIP)
constexpr bool ROUND_REGISTER_ROWS = true;
#else
constexpr bool ROUND_REGISTER_ROWS = false;
#endif
constexpr unsigned NLEVELS = K + 1;    // five progressive field counts
constexpr unsigned NSTORED_LEVELS = K; // final zero pairs replace level 4
// Slot strides stay 16-aligned. Automatic capacity and MOM_ZELHASH_SLOTS may not fall below the
// mean bucket load plus one standard deviation.
constexpr unsigned SLOT_ALIGNMENT = 16u;
constexpr unsigned MIN_SLOTS = bucket_capacity(NBUCKETS, 1u, SLOT_ALIGNMENT);
static_assert(MAX_SLOTS < (1u << 16));
#if defined(MOM_EQ_FORWARD_MAP)
// The recovery key reserves 14 low bits for a slot; its upper bits identify the bucket.
static_assert(MAX_SLOTS < (1u << 14) && NBUCKETS < (1u << 18));
#endif
#if defined(MOM_ZELHASH_CUDA_TILES)
// Round two holds two follower planes, one chain link per slot, and the exact-bin heads.
constexpr size_t CUDA_DIRECT_MAX_BYTES = (NRESTBINS + 2u * MAX_SLOTS) * sizeof(uint32_t) + MAX_SLOTS * sizeof(uint16_t);
// The direct rounds, and SM 6.1's tiled rounds (State::packed_l2), keep level 2 in eight bytes:
// {f3 | rest_low7 << 25, f4 | rest_high5 << 25 | parent_low2 << 30}. Round 2 needs nothing else; the 14-bit parent
// bucket, which only recovery reads, no longer fits. Round 1 instead leaves, per group, a bitmap of a
// PARENT_TAG_BITS-bit tag of every record it stores (built in shared memory and written once), and every
// PARENT_SNAP-th group first copies the level-2 counters. Recovery brackets a record's slot between two counter rows,
// which bounds the groups that could have written it, and joins those whose bitmap has the record's tag and whose
// index has its two parent bits (see submit_recover).
constexpr unsigned PARENT_TAG_BITS = 16u, PARENT_TAG_WORDS = 1u << (PARENT_TAG_BITS - 5u), PARENT_SNAP = 16u;
constexpr unsigned PARENT_SNAP_ROWS = (NBUCKETS + PARENT_SNAP - 1u) / PARENT_SNAP;
// Groups start in index order with one per SM in flight, so a record stored between two rows comes from a group
// between PARENT_BACK before the first row's group and PARENT_FORWARD after the second row's (RTX 5060 Ti, 3700
// records: from 91 before the first to 2 before the second). Recovery finds any other parent among all groups.
constexpr unsigned PARENT_BACK = 96u, PARENT_FORWARD = 16u;
// The tag key packs the slot into 13 bits; both CUDA layouts fit (DPC++ 8759 x 8192, AdaptiveCpp 11799 x 6144).
static_assert(MAX_SLOTS <= (1u << 13) && NBUCKETS < (1u << 14));
// Slots written in one time window share their high bits across buckets, so the tag mixes the whole key.
inline uint32_t parent_tag(uint32_t bucket, uint32_t slot) {
  return (((bucket << 13) | slot) * 0x9e3779b1u) >> (32u - PARENT_TAG_BITS);
}
// Exact bin of a record whose first two words carry it above their 25-bit fields (compact level 0, packed level 2).
inline uint32_t high_bits_rest(uint32_t w0, uint32_t w1) { return (w0 >> 25) | (((w1 >> 25) & 0x1fu) << 7); }
// The two words of a packed level-2 record.
inline uint32_t packed_level2_w0(uint32_t rest, uint32_t f3) { return f3 | ((rest & 0x7fu) << 25); }
inline uint32_t packed_level2_w1(uint32_t rest, uint32_t f4, uint32_t parent_bucket) {
  return f4 | ((rest >> 7) << 25) | ((parent_bucket & 3u) << 30);
}
#endif
inline uint32_t stored_rest(uint32_t word) { return word & ((1u << RESTBITS) - 1u); }
#if defined(MOM_ZELHASH_CUDA_TILES)
inline uint32_t field_rest(uint32_t field) { return (field & 0x1ffffffu) / NBUCKETS; }
inline uint32_t field_bucket(uint32_t field) { return (field & 0x1ffffffu) % NBUCKETS; }
inline uint32_t field_from_parts(uint32_t bucket, uint32_t rest) { return rest * NBUCKETS + bucket; }
#else
inline uint32_t field_rest(uint32_t field) { return field & (NRESTBINS - 1u); }
inline uint32_t field_bucket(uint32_t field) { return field >> RESTBITS; }
inline uint32_t field_from_parts(uint32_t bucket, uint32_t rest) { return (bucket << RESTBITS) | rest; }
#endif
// Exact-bin key (the bits below the bucket) of a round-R record's next collision field.
template <unsigned R, bool GPU_COMPACT> inline uint32_t collision_rest(const uint32_t* g) {
#if defined(MOM_ZELHASH_CUDA_TILES)
  if constexpr (GPU_COMPACT && R == 0u) return (g[0] >> 25) | (((g[1] >> 25) & 0x1fu) << 7);
#endif
  return R == 0u ? field_rest(g[0]) : stored_rest(g[0]);
}

// Progressive records carry one fewer 25-bit collision field after each round. The common level 0 densely packs five
// fields plus its 26-bit leaf index into five words. CUDA stores the five fields in one aligned vector and keeps the
// recovery-only index in a separate stream. At L>=1 the active field's high bits are the physical bucket and need not
// be stored; w0 combines active_low with the previous (parent) bucket, followed by the remaining full-width fields.
// Parent pair IDs are reconstructed only
// for the handful of final zero nodes, avoiding both the old multi-GiB tree stream and 26 tree bits in
// every survivor. Intel and HIP use the natural {5,4,3,2,1} shape. Intel's heavy level-1 scatter must be emitted as one
// explicit 16-byte vector store: four scalar stores at the same stride are pathological on Xe. CUDA keeps aligned
// 16-byte records through level 2 and the natural 8-byte level 3 used by the final collision round. Physical 16-slot
// tiling below retains aligned transactions without the cache-alias penalty previously seen with dense late records in
// bucket-major order.
constexpr unsigned level_fields(unsigned L) { return NLEVELS - L; } // 5,4,3,2,1
#if !defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_HAS_HIP) && !defined(MOM_SYCL_ADAPTIVECPP)
constexpr unsigned LEVEL_U32_TBL[NLEVELS] = {5, 4, 3, 2, 1};
#else
constexpr unsigned LEVEL_U32_TBL[NLEVELS] = {5, 5, 3, 2, 1};
#endif
// The combined DPC++ binary carries both compile-time shapes and selects by the queue's actual backend.
constexpr unsigned level_u32(unsigned L, bool gpu_compact = false) {
#if defined(MOM_EQ_ALIGNED_GPU_RECORDS)
#if defined(MOM_ZELHASH_CUDA_TILES)
  constexpr unsigned CUDA_U32_TBL[NLEVELS] = {4, 4, 4, 2, 2};
#else
  constexpr unsigned CUDA_U32_TBL[NLEVELS] = {4, 4, 4, 4, 2};
#endif
  if (gpu_compact) return CUDA_U32_TBL[L];
#endif
  return gpu_compact && L == 1 ? 4u : LEVEL_U32_TBL[L];
}
#if defined(MOM_ZELHASH_CUDA_TILES)
// CUDA record levels use 16-slot tiles rather than storing one complete bucket at a time:
//
//   [slot / 16][bucket][slot % 16]
//
// Adjacent lanes still issue two coalesced 16-record segments, while different warps spread their
// random bucket stores across fewer cache sectors. Logical bucket/slot IDs remain unchanged, so the
// common collision and recovery algorithms only need this physical-address translation.
inline size_t cuda_record_pos(uint32_t bucket, uint32_t slot) {
  return (((size_t)(slot >> 4u) * NBUCKETS + bucket) << 4u) + (slot & 15u);
}
#endif
#if defined(MOM_ZELHASH_CUDA_TILES)
// Low 16 bits of a CUDA compact level-0 record's leaf index (see dense_l0_store_compact).
inline uint32_t compact_l0_index_low(const uint32_t* g) {
  return (g[1] >> 30) << 14 | ((g[3] >> 25) & 0x7fu) << 7 | ((g[2] >> 25) & 0x7fu);
}
#endif
// Common dense level-0 leaf: five 25-bit fields + one 26-bit Equihash index = 151 bits in five words.
// f0 stays in w0[24:0], so bucket/rest-bin extraction remains a single masked load. A 20-byte stride is
// also the measured Intel/HIP-safe scatter shape (unlike CUDA's separate aligned hash/index streams).
inline void dense_l0_store(uint32_t* o, const uint32_t* f, uint32_t eh_index) {
  o[0] = f[0] | ((f[1] & 0x7fu) << 25);
  o[1] = (f[1] >> 7) | ((f[2] & 0x3fffu) << 18);
  o[2] = (f[2] >> 14) | ((f[3] & 0x1fffffu) << 11);
  o[3] = (f[3] >> 21) | ((f[4] & 0x01ffffffu) << 4) | ((eh_index & 0x7u) << 29);
  o[4] = eh_index >> 3;
}

// Read field k after the active collision field. Only level zero packs fields across words.
template <bool GPU_COMPACT> inline uint32_t loadFollower(const uint32_t* g, unsigned level, unsigned k) {
  if (level != 0) return g[k + 1u];
#if defined(MOM_ZELHASH_CUDA_TILES)
  if constexpr (GPU_COMPACT) return g[k] & 0x1ffffffu;
#endif
  switch (k) {
  case 0: return ((g[0] >> 25) & 0x7fu) | ((g[1] & 0x3ffffu) << 7);
  case 1: return (g[1] >> 18) | ((g[2] & 0x7ffu) << 14);
  case 2: return (g[2] >> 11) | ((g[3] & 0xfu) << 21);
  default: return (g[3] >> 4) & 0x01ffffffu;
  }
}
inline uint32_t dense_l0_load_index(const uint32_t* g) { return (g[3] >> 29) | ((g[4] & 0x007fffffu) << 3); }
#if !defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_HAS_HIP) && !defined(MOM_SYCL_ADAPTIVECPP)
using IntelU32x4 = uint32_t __attribute__((ext_vector_type(4)));
static_assert(sizeof(IntelU32x4) == 16);
inline void store_intel_u32x4(uint32_t* p, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  *reinterpret_cast<IntelU32x4*>(p) = IntelU32x4{x, y, z, w};
}
#else
inline void store_intel_u32x4(uint32_t* p, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  p[0] = x;
  p[1] = y;
  p[2] = z;
  p[3] = w;
}
#endif
#if defined(MOM_EQ_ALIGNED_GPU_RECORDS)
using NativeU32x4 = uint32_t __attribute__((ext_vector_type(4)));
static_assert(sizeof(NativeU32x4) == 16);
inline void store_aligned_u32x4(uint32_t* p, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
  // Both CUDA toolchains scalarize sycl::vec::store here. Preserve the 16-byte alignment in IR so
  // the two traffic-heavy CUDA rounds lower to one vector global store per survivor.
  *reinterpret_cast<NativeU32x4*>(p) = NativeU32x4{x, y, z, w};
}

// Store a CUDA compact level-0 record: f1..f4 directly, with f0's exact-bin bits in spare high bits.
inline void dense_l0_store_compact(uint32_t* o, const uint32_t* f, [[maybe_unused]] uint32_t eh_index = 0) {
  // CUDA keeps the 125 hash bits in one aligned vector and writes the leaf mapping to a separate
  // stream. Generation scatters and round-0 reads are 16 rather than 20 bytes per row.
#if defined(MOM_ZELHASH_CUDA_TILES)
  // The physical bucket already carries most of f0. Keep only its exact-bin quotient in spare high
  // bits and store f1..f4 directly, so collision rounds avoid unpacking cross-word 25-bit fields.
  // The low 16 leaf-index bits fill the remaining spare bits (f2 word bits 30-31, f3/f4 words bits 25-31):
  // recovery then finds a leaf among 1024 forward-map entries instead of scanning all 2^26.
  const uint32_t rest = field_rest(f[0]);
  store_aligned_u32x4(o, f[1] | ((rest & 0x7fu) << 25), f[2] | ((rest >> 7) << 25) | ((eh_index >> 14) << 30),
                      f[3] | ((eh_index & 0x7fu) << 25), f[4] | (((eh_index >> 7) & 0x7fu) << 25));
#else
  store_aligned_u32x4(o, f[0] | ((f[1] & 0x7fu) << 25), (f[1] >> 7) | ((f[2] & 0x3fffu) << 18),
                      (f[2] >> 14) | ((f[3] & 0x1fffffu) << 11), (f[3] >> 21) | ((f[4] & 0x01ffffffu) << 4));
#endif
}
#endif

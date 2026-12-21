#if !defined(MOM_SYCL_PORTABLE_OPENCL)
#if defined(MOM_BEAMHASH3_ESIMD)
namespace beamhash3_esimd {
namespace esimd = sycl::ext::intel::esimd;
using U32 = esimd::simd<uint32_t, 16>;
using Mask = esimd::simd_mask<16>;

struct U64Pair {
  U32 lo, hi;
};

SYCL_ESIMD_FUNCTION inline U32 mask_to_u32(Mask mask) {
  U32 result(0u);
  result.merge(U32(1u), mask);
  return result;
}

// Carry each SIMD lane's split-word addition exactly without native 64-bit arithmetic.
SYCL_ESIMD_FUNCTION inline U64Pair add(U64Pair a, U64Pair b) {
  const U32 lo = a.lo + b.lo;
  const U32 carry = mask_to_u32(lo < a.lo);
  return {lo, a.hi + b.hi + carry};
}

SYCL_ESIMD_FUNCTION inline U64Pair bit_xor(U64Pair a, U64Pair b) { return {a.lo ^ b.lo, a.hi ^ b.hi}; }

template <unsigned Bits>
// Rotate each lane's paired words at the SipHash compile-time constants.
SYCL_ESIMD_FUNCTION inline U64Pair rotl(U64Pair value) {
  static_assert(Bits > 0 && Bits < 64);
  if constexpr (Bits < 32) {
    return {(value.lo << Bits) | (value.hi >> (32 - Bits)), (value.hi << Bits) | (value.lo >> (32 - Bits))};
  } else if constexpr (Bits == 32) {
    return {value.hi, value.lo};
  } else {
    constexpr unsigned Shift = Bits - 32;
    return {(value.hi << Shift) | (value.lo >> (32 - Shift)), (value.lo << Shift) | (value.hi >> (32 - Shift))};
  }
}

// SipHash nonce (index << 3) + Offset of one leaf work word, as 32-bit halves.
template <unsigned Offset> SYCL_ESIMD_FUNCTION inline U64Pair nonce(U32 index) {
  static_assert(Offset < 8);
  return {(index << 3) | U32(Offset), index >> 29};
}

// Apply the Beam SipHash mixing round independently in every ESIMD lane.
SYCL_ESIMD_FUNCTION inline void sip_round(U64Pair& v0, U64Pair& v1, U64Pair& v2, U64Pair& v3) {
  v0 = add(v0, v1);
  v2 = add(v2, v3);
  v1 = rotl<13>(v1);
  v3 = rotl<16>(v3);
  v1 = bit_xor(v1, v0);
  v3 = bit_xor(v3, v2);
  v0 = rotl<32>(v0);
  v2 = add(v2, v1);
  v0 = add(v0, v3);
  v1 = rotl<17>(v1);
  v3 = rotl<21>(v3);
  v1 = bit_xor(v1, v2);
  v3 = bit_xor(v3, v0);
  v2 = rotl<32>(v2);
}

// Generate the vectorized Beam leaf hash with the same 2/4 rounds as the scalar path.
SYCL_ESIMD_FUNCTION inline U64Pair siphash24(U64Pair s0, U64Pair s1, U64Pair s2, U64Pair s3, U64Pair msg) {
  U64Pair v0 = s0, v1 = s1, v2 = s2, v3 = s3;
  v3 = bit_xor(v3, msg);
  sip_round(v0, v1, v2, v3);
  sip_round(v0, v1, v2, v3);
  v0 = bit_xor(v0, msg);
  v2.lo ^= 0xffu;
  sip_round(v0, v1, v2, v3);
  sip_round(v0, v1, v2, v3);
  sip_round(v0, v1, v2, v3);
  sip_round(v0, v1, v2, v3);
  return bit_xor(bit_xor(v0, v1), bit_xor(v2, v3));
}

// Scatter SIMD compact rows only into reserved in-capacity bucket slots.
SYCL_ESIMD_FUNCTION inline void store_rows(uint32_t* output, U32 buckets, U32 slots, U32 indices, U64Pair w0,
                                           U64Pair w1, U64Pair w2, U64Pair w3, U64Pair w4, U64Pair w5, U64Pair w6) {
  constexpr unsigned ROW_U32 = sizeof(BeamCompactRow) / sizeof(uint32_t);
#pragma unroll
  for (unsigned lane = 0; lane < 16; ++lane) {
    const uint32_t slot = slots[lane];
    if (slot >= COMPACT_EARLY_NSLOTS) continue;
    const uint32_t dst = buckets[lane] * COMPACT_EARLY_NSLOTS + slot;
    U32 row(0u);
    row[0] = w0.lo[lane];
    row[1] = w0.hi[lane];
    row[2] = w1.lo[lane];
    row[3] = w1.hi[lane];
    row[4] = w2.lo[lane];
    row[5] = w2.hi[lane];
    row[6] = w3.lo[lane];
    row[7] = w3.hi[lane];
    row[8] = w4.lo[lane];
    row[9] = w4.hi[lane];
    row[10] = w5.lo[lane];
    row[11] = w5.hi[lane];
    row[12] = w6.lo[lane];
    row[13] = w6.hi[lane];
    row[14] = indices[lane];
    row[15] = 0u;
    esimd::block_store<uint32_t, ROW_U32>(output + (size_t)dst * ROW_U32, row);
  }
}
} // namespace beamhash3_esimd

// Xe2 (Battlemage) executes 64-bit integer add, xor and rotate natively, so its seed keeps each SipHash word in one
// 64-bit lane instead of the 32-bit halves above (carries through compare/select, rotates through four shifts):
// B580 seed 10.2 -> 9.55 ms. Alchemist has no 64-bit integer ALU and keeps the paired form.
namespace beamhash3_esimd64 {
namespace esimd = sycl::ext::intel::esimd;
using U64 = esimd::simd<uint64_t, 16>;
using U32 = esimd::simd<uint32_t, 16>;

template <unsigned Bits> SYCL_ESIMD_FUNCTION inline U64 rotl(U64 value) {
  static_assert(Bits > 0 && Bits < 64);
  return esimd::rol<uint64_t>(value, Bits);
}

// Apply the Beam SipHash mixing round independently in every ESIMD lane.
SYCL_ESIMD_FUNCTION inline void sip_round(U64& v0, U64& v1, U64& v2, U64& v3) {
  v0 += v1;
  v2 += v3;
  v1 = rotl<13>(v1);
  v3 = rotl<16>(v3);
  v1 ^= v0;
  v3 ^= v2;
  v0 = rotl<32>(v0);
  v2 += v1;
  v0 += v3;
  v1 = rotl<17>(v1);
  v3 = rotl<21>(v3);
  v1 ^= v2;
  v3 ^= v0;
  v2 = rotl<32>(v2);
}

// SipHash-2-4 of each lane's leaf-word nonce under the shared key, as in the paired path.
SYCL_ESIMD_FUNCTION inline U64 siphash24(uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3, U64 msg) {
  U64 v0(s0), v1(s1), v2(s2), v3(s3);
  v3 ^= msg;
  sip_round(v0, v1, v2, v3);
  sip_round(v0, v1, v2, v3);
  v0 ^= msg;
  v2 ^= 0xffull;
  sip_round(v0, v1, v2, v3);
  sip_round(v0, v1, v2, v3);
  sip_round(v0, v1, v2, v3);
  sip_round(v0, v1, v2, v3);
  return (v0 ^ v1) ^ (v2 ^ v3);
}
} // namespace beamhash3_esimd64

class BeamCompactSeedEsimd64Kernel;
// The 64-bit-lane form of submit_compact_seed_esimd: same rows, reservations and dropped overflow slots.
static sycl::event submit_compact_seed_esimd64(sycl::queue& q, const uint64_t* d_prePow, BeamCompactRow* d_out,
                                               uint32_t* d_out_ns) {
  static_assert(NUM_ENTRIES % 16 == 0, "ESIMD seed requires 16 leaves per work-item");
  return q.submit([&](sycl::handler& h) {
    h.parallel_for<BeamCompactSeedEsimd64Kernel>(sycl::range<1>((size_t)NUM_ENTRIES / 16),
                                                 [=](sycl::id<1> id) SYCL_ESIMD_KERNEL MOM_SYCL_KERNEL_ARGS_RESTRICT {
      using namespace beamhash3_esimd64;
      const auto key = esimd::block_load<uint64_t, 4>(d_prePow);
      const uint64_t s0 = key[0], s1 = key[1], s2 = key[2], s3 = key[3];
      const U64 indices = U32((uint32_t)id[0] * 16u, 1u);
      const U64 nonce = indices << 3;
      const U64 w0 = siphash24(s0, s1, s2, s3, nonce);
      U64 sum = rotl<29>(w0);
      const U64 w1 = siphash24(s0, s1, s2, s3, nonce | 1ull);
      sum += rotl<58>(w1);
      const U64 w2 = siphash24(s0, s1, s2, s3, nonce | 2ull);
      sum += rotl<23>(w2);
      const U64 w3 = siphash24(s0, s1, s2, s3, nonce | 3ull);
      sum += rotl<52>(w3);
      const U64 w4 = siphash24(s0, s1, s2, s3, nonce | 4ull);
      sum += rotl<17>(w4);
      const U64 w5 = siphash24(s0, s1, s2, s3, nonce | 5ull);
      sum += rotl<46>(w5);
      const U64 w6 = siphash24(s0, s1, s2, s3, nonce | 6ull);
      sum += rotl<11>(w6);
      sum += rotl<40>(indices);
      const U64 mixed = rotl<24>(sum);
      const U32 buckets = U32(mixed) & U32(compact_nbuckets(0) - 1u);
      const U32 slots = esimd::atomic_update<esimd::atomic_op::add>(d_out_ns, buckets * U32(4u * COMPACT_COUNT_STRIDE),
                                                                     U32(1u), esimd::simd_mask<16>(1));
      uint64_t* const output = reinterpret_cast<uint64_t*>(d_out);
#pragma unroll
      for (unsigned lane = 0; lane < 16; ++lane) {
        const uint32_t slot = slots[lane];
        if (slot >= COMPACT_EARLY_NSLOTS) continue;
        const uint32_t dst = buckets[lane] * COMPACT_EARLY_NSLOTS + slot;
        esimd::simd<uint64_t, 8> row;
        row[0] = mixed[lane];
        row[1] = w1[lane];
        row[2] = w2[lane];
        row[3] = w3[lane];
        row[4] = w4[lane];
        row[5] = w5[lane];
        row[6] = w6[lane];
        row[7] = indices[lane];
        esimd::block_store<uint64_t, 8>(output + (size_t)dst * 8u, row);
      }
    });
  });
}

class BeamCompactSeedEsimdKernel;
// Seed compact buckets through ESIMD while retaining bounded reservations and the scalar path's leaf work.
static sycl::event submit_compact_seed_esimd(sycl::queue& q, const uint64_t* d_prePow, BeamCompactRow* d_out,
                                             uint32_t* d_out_ns) {
  static_assert(NUM_ENTRIES % 16 == 0, "ESIMD seed requires 16 leaves per work-item");
  return q.submit([&](sycl::handler& h) {
    h.parallel_for<BeamCompactSeedEsimdKernel>(sycl::range<1>((size_t)NUM_ENTRIES / 16),
                                               [=](sycl::id<1> id) SYCL_ESIMD_KERNEL MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const uint32_t base = (uint32_t)id[0] * 16u;
      using namespace beamhash3_esimd;
      const auto key = esimd::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(d_prePow));
      const U64Pair s0{U32(key[0]), U32(key[1])};
      const U64Pair s1{U32(key[2]), U32(key[3])};
      const U64Pair s2{U32(key[4]), U32(key[5])};
      const U64Pair s3{U32(key[6]), U32(key[7])};
      const U32 indices(base, 1u);
      const U64Pair w0 = siphash24(s0, s1, s2, s3, nonce<0>(indices));
      U64Pair sum = rotl<29>(w0);
      const U64Pair w1 = siphash24(s0, s1, s2, s3, nonce<1>(indices));
      sum = add(sum, rotl<58>(w1));
      const U64Pair w2 = siphash24(s0, s1, s2, s3, nonce<2>(indices));
      sum = add(sum, rotl<23>(w2));
      const U64Pair w3 = siphash24(s0, s1, s2, s3, nonce<3>(indices));
      sum = add(sum, rotl<52>(w3));
      const U64Pair w4 = siphash24(s0, s1, s2, s3, nonce<4>(indices));
      sum = add(sum, rotl<17>(w4));
      const U64Pair w5 = siphash24(s0, s1, s2, s3, nonce<5>(indices));
      sum = add(sum, rotl<46>(w5));
      const U64Pair w6 = siphash24(s0, s1, s2, s3, nonce<6>(indices));
      sum = add(sum, rotl<11>(w6));
      sum = add(sum, rotl<40>(U64Pair{indices, U32(0u)}));
      const U64Pair mixed = rotl<24>(sum);
      const U32 buckets = mixed.lo & U32(compact_nbuckets(0) - 1u);
      const U32 byte_offsets = buckets * U32(4u * COMPACT_COUNT_STRIDE);
      const U32 slots =
          esimd::atomic_update<esimd::atomic_op::add>(d_out_ns, byte_offsets, U32(1u), esimd::simd_mask<16>(1));
      store_rows(reinterpret_cast<uint32_t*>(d_out), buckets, slots, indices, mixed, w1, w2, w3, w4, w5, w6);
    });
  });
}
#endif

// CUDA builds interleave the compact arenas' buckets in tiles (tile t of every bucket, then tile t + 1), so the
// scattered appends of all buckets share DRAM pages while each bucket still reads whole tiles. 64 rows (4 KiB) suit the
// rounds that append 64-byte rows (RTX 5060 Ti fixed-header solve 60.6 -> 59.6 ms; 4/8/16/32/128 rows measured worse
// or equal). Level 3 takes 128-row tiles: round 4 reads each level-3 bucket whole with 1024 lanes, 7.83 -> 7.04 ms,
// while round 3's appends stay at 12.42-12.44 ms (224/448/896/4480 rows: round 3 12.55-17.5 ms). Source IDs stay
// logical (bucket * slots + slot); other backends keep bucket-major arenas, except in Battlemage's layout below.
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
constexpr unsigned BEAM_TILE_ROWS[5] = {64, 64, 64, 128, 64};
#else
constexpr unsigned BEAM_TILE_ROWS[5] = {0, 0, 0, 0, 0};
#endif
static_assert(BEAM_TILE_ROWS[0] == 0 ||
              (COMPACT_EARLY_NSLOTS % BEAM_TILE_ROWS[0] == 0 && COMPACT_EARLY_NSLOTS % BEAM_TILE_ROWS[1] == 0 &&
               COMPACT_EARLY_NSLOTS % BEAM_TILE_ROWS[2] == 0 && COMPACT_LATE_NSLOTS % BEAM_TILE_ROWS[3] == 0 &&
               COMPACT_LATE_NSLOTS % BEAM_TILE_ROWS[4] == 0));
// Battlemage's layout (the kernels' Bmg parameter, chosen in beamhash3.cpp): levels 1-4 in tiles, which take a
// round's 4096 or 8192 append streams faster than bucket-major arenas do. Arc B580 Linux, rounds 1-4 16.8 / 16.3 /
// 17.1 / 10.7 -> 14.2 / 15.1 / 15.7 / 10.3 ms, the final round 2.1 -> 2.3 ms. Another bucket pitch does not do it:
// odd pitches gain at most 0.25 ms a round over the 8800 rows, and 8832 rows, a whole number of pages, cost rounds 1
// and 2 another 4 ms each (21.4 and 20.0 ms). Level 0 stays as the build's seed writes it, bucket-major on this card:
// tiled, it only slowed round 1's reads (14.6 against 13.8 ms). 32 and 64 rows time alike, and 32 divides the early
// capacity.
#if defined(MOM_BEAMHASH3_ESIMD)
static_assert(BEAM_TILE_ROWS[0] == 0, "The ESIMD seeds write level 0 bucket-major");
constexpr unsigned BEAM_BMG_TILE_ROWS[5] = {BEAM_TILE_ROWS[0], 32, 32, 64, 64};
static_assert(COMPACT_EARLY_NSLOTS % BEAM_BMG_TILE_ROWS[1] == 0 && COMPACT_EARLY_NSLOTS % BEAM_BMG_TILE_ROWS[2] == 0 &&
              COMPACT_LATE_NSLOTS % BEAM_BMG_TILE_ROWS[3] == 0 && COMPACT_LATE_NSLOTS % BEAM_BMG_TILE_ROWS[4] == 0);
#else
// mom_is_bmg holds only in the oneAPI worker, the build with this macro. Elsewhere the parameter changes nothing.
constexpr unsigned BEAM_BMG_TILE_ROWS[5] = {BEAM_TILE_ROWS[0], BEAM_TILE_ROWS[1], BEAM_TILE_ROWS[2], BEAM_TILE_ROWS[3],
                                            BEAM_TILE_ROWS[4]};
#endif
// Physical row of a logical (bucket, slot) of level L in a compact arena of `nbuckets` buckets of `nslots` rows.
template <unsigned L, bool Bmg = false>
inline size_t beam_pos(uint32_t bucket, uint32_t slot, uint32_t nbuckets, uint32_t nslots) {
  constexpr unsigned T = Bmg ? BEAM_BMG_TILE_ROWS[L] : BEAM_TILE_ROWS[L];
  if constexpr (T != 0) return ((size_t)(slot / T) * nbuckets + bucket) * T + slot % T;
  else return (size_t)bucket * nslots + slot;
}
template <unsigned L, bool Bmg = false>
inline size_t beam_abs_pos(uint32_t source, uint32_t nbuckets, uint32_t nslots) {
  return beam_pos<L, Bmg>(source / nslots, source % nslots, nbuckets, nslots);
}
#if defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_ADAPTIVECPP)
// Start fetching a row's second 32-byte sector without waiting for it. Issued by the key scan, which streams the first
// sectors; the join then finds the whole row in L2. An L2 prefetch returns no data to the SM: rounds 1-3 12.95 -> 12.82
// ms each on the RTX 5060 Ti against a load whose value is discarded.
inline void beam_fetch_second_sector(const BeamCompactRow& row) {
#if defined(__NVPTX__)
  asm volatile("prefetch.L2 [%0];" ::"l"(&row.word[4]));
#else
  (void)*reinterpret_cast<const volatile uint32_t*>(&row.word[4]);
#endif
}
#endif

template <bool VectorFlush> class BeamCompactSeedKernel;
template <bool VectorFlush, bool Fine, bool UnrolledLeaf> class BeamNvidiaSeedKernel;
// Generate and scatter compact leaf rows for the supported GPU pipeline. VectorFlush stores each staged row from four
// lanes as 16-byte vectors (always on NVPTX; the host selects it for AMD HIP). The older-NVIDIA forms (CUDA builds
// only, beam_nvidia_shape): Fine scatters into the fine-bucket layout, UnrolledLeaf unrolls the leaf words where NVPTX
// is not defined (AdaptiveCpp's CUDA worker).
template <bool VectorFlush = false, bool Fine = false, bool UnrolledLeaf = false>
static sycl::event submit_compact_seed(sycl::queue& q, const uint64_t* d_prePow, BeamCompactRow* d_out,
                                       uint32_t* d_out_ns, unsigned wg) {
  using Kernel = std::conditional_t<Fine || UnrolledLeaf, BeamNvidiaSeedKernel<VectorFlush, Fine, UnrolledLeaf>,
                                    BeamCompactSeedKernel<VectorFlush>>;
  // Fine selects its geometry in place below (packed counters, own bucket mask, slot bound and position): without
  // it every expression is the stock one, token for token, so the stock kernels keep their device code.
  const size_t global = ((size_t)NUM_ENTRIES + wg - 1) / wg * wg;
  return q.submit([&](sycl::handler& h) {
    constexpr uint32_t SENTINEL = 0xffffffffu;
    constexpr unsigned ROW_U32 = sizeof(BeamCompactRow) / sizeof(uint32_t);
    sycl::local_accessor<uint32_t, 1> stage(sycl::range<1>((size_t)wg * ROW_U32), h);
    sycl::local_accessor<uint32_t, 1> destination(sycl::range<1>(wg), h);
    // Xe2 otherwise emits this seed as SIMD32. SIMD16 cuts its generated instruction count from
    // 1,096 to 651 and raised B580 solve-loop throughput from 85 to 86-87 iterations per 10 seconds.
    // The macro leaves NVPTX, AdaptiveCpp/HIP and portable OpenCL at their native subgroup width.
    h.parallel_for<Kernel>(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> it) MOM_REQD_SG_16 MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const uint32_t index = (uint32_t)it.get_global_id(0);
      const unsigned lid = (unsigned)it.get_local_id(0);
      const unsigned lsz = (unsigned)it.get_local_range(0);
      if (index < NUM_ENTRIES) {
#if defined(MOM_BEAMHASH3_INTEL_PAIR32)
        // Stream leaf pairs directly to SLM. An indexed seven-word aggregate made IGC
        // use 896 bytes of private storage and cost about 1% of B580 throughput.
        using mom::SplitWord64;
        const auto key = beam_split_key(d_prePow);
        auto sum = SplitWord64::rotate_left(beam_leaf_word(key, index, 0), 29);
        // Beam rotates successive 64-bit words by multiples of 29 before summing.
#pragma unroll
        for (unsigned offset = 1; offset < WORK_WORDS; ++offset) {
          const auto word = beam_leaf_word(key, index, offset);
          sum = sum + SplitWord64::rotate_left(word, 29 * (offset + 1));
          stage[(size_t)lid * ROW_U32 + 2 * offset] = word.lo;
          stage[(size_t)lid * ROW_U32 + 2 * offset + 1] = word.hi;
        }
        sum = sum + SplitWord64::rotate_left({index, 0}, 40);
        const auto w0 = SplitWord64::rotate_left(sum, 24);
        stage[(size_t)lid * ROW_U32] = w0.lo;
        stage[(size_t)lid * ROW_U32 + 1] = w0.hi;
        stage[(size_t)lid * ROW_U32 + 14] = index;
        stage[(size_t)lid * ROW_U32 + 15] = 0;
        const uint32_t bucket = w0.lo & ((Fine ? FINE_NBUCKETS : compact_nbuckets(0)) - 1u);
#else
        uint64_t prePow[4];
        for (unsigned i = 0; i < 4; ++i) prePow[i] = d_prePow[i];
        uint64_t work[WORK_WORDS];
        make_leaf<UnrolledLeaf>(prePow, index, work);
        uint32_t tree[1] = {index};
        apply_mix(work, tree, 1, ROUND_REMLEN[1]);
        const BeamCompactRow row = compact_make_row<0>(work, tree);
        const uint32_t bucket = (uint32_t)work[0] & ((Fine ? FINE_NBUCKETS : compact_nbuckets(0)) - 1u);
#endif
        const uint32_t slot = dev_atomic_u32(d_out_ns[bucket * (Fine ? 1u : COMPACT_COUNT_STRIDE)]).fetch_add(1u);
        if (slot < (Fine ? FINE_NSLOTS : compact_nslots(0))) {
#if !defined(MOM_BEAMHASH3_INTEL_PAIR32)
          const uint32_t* src = reinterpret_cast<const uint32_t*>(&row);
          for (unsigned k = 0; k < ROW_U32; ++k) stage[(size_t)lid * ROW_U32 + k] = src[k];
#endif
          if constexpr (Fine) destination[lid] = fine_pos(bucket, slot);
          else destination[lid] = (uint32_t)beam_pos<0>(bucket, slot, compact_nbuckets(0), compact_nslots(0));
        } else {
          destination[lid] = SENTINEL;
        }
      } else {
        destination[lid] = SENTINEL;
      }
      sycl::group_barrier(it.get_group());

      // Direct per-lane 64-byte random stores make seed twice as slow as its SipHash work. Stage one
      // workgroup, then let consecutive subgroup lanes flush each row as a coalesced burst.
      auto sg = it.get_sub_group();
      const unsigned sg_size = (unsigned)sg.get_local_range()[0];
      const unsigned lane = (unsigned)sg.get_local_id()[0];
      const unsigned subgroups = (unsigned)sg.get_group_range()[0];
      const unsigned subgroup = (unsigned)sg.get_group_id()[0];
      uint32_t* output = reinterpret_cast<uint32_t*>(d_out);
#if defined(__NVPTX__)
      constexpr bool vector_flush = true;
#else
      constexpr bool vector_flush = VectorFlush;
#endif
      // Four lanes own a row here, so a partial subgroup that is not a multiple of four lanes (a workgroup override
      // such as 99) takes the word-wise flush instead of skipping quarters or never advancing.
      if (vector_flush && (sg_size & 3u) == 0) {
        // Four lanes store one row as 16-byte vectors, so a warp flushes eight rows per step instead of
        // one: the one-row loop was about half of the seed's instructions on the RTX 5060 Ti (seed 9 -> 7 ms).
        static_assert(ROW_U32 == 16);
        const sycl::uint4* staged =
            reinterpret_cast<const sycl::uint4*>(stage.template get_multi_ptr<sycl::access::decorated::no>().get());
        for (unsigned j = lane >> 2;; j += sg_size >> 2) {
          const unsigned r = subgroup + subgroups * j;
          if (r >= lsz) break;
          const uint32_t dst = destination[r];
          if (dst == SENTINEL) continue;
          reinterpret_cast<sycl::uint4*>(output + (size_t)dst * ROW_U32)[lane & 3u] =
              staged[(size_t)r * 4u + (lane & 3u)];
        }
      } else {
        for (unsigned r = subgroup; r < lsz; r += subgroups) {
          const uint32_t dst = destination[r];
          if (dst == SENTINEL) continue;
          for (unsigned k = lane; k < ROW_U32; k += sg_size)
            output[(size_t)dst * ROW_U32 + k] = stage[(size_t)r * ROW_U32 + k];
        }
      }
    });
  });
}

#if defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_ADAPTIVECPP)
// The grouped rounds 1-3 and whole-bucket rounds 4-5 below, for DPC++ CUDA on the architectures measured to gain:
// SM 8.9 and SM 12.0. SM 8.6 takes the fine-bucket rounds below instead, which gained on two RTX 3060 cards (the
// whole-bucket shape gained on one SM 8.6 card, a second did not confirm it). SM 8.0 and the unmeasured architectures
// keep the split rounds, as do other devices and AdaptiveCpp's CUDA worker below SM 8.0 (or the fine-bucket rounds
// below).
inline bool beam_whole_bucket_rounds(const sycl::device& device) {
  const int sm = mom::nvidia::compute_capability(device);
  return sm == 89 || sm == 120;
}
#endif

#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
// The fine-bucket rounds (submit_fine_round) and the AdaptiveCpp vector seed, on the architectures and workers
// mom::nvidia::beamhash3_shape lists. The fine rounds also need their 640-lane group to fit and, read before the
// arenas are allocated, free memory for their arenas (beam_fine_memory_admits); otherwise the split rounds stay. The
// State keeps the result with the arenas it sized, since its own allocation changes the free memory.
inline mom::nvidia::Beamhash3Shape beam_nvidia_shape(const sycl::device& device) {
  if (!mom_is_cuda(device) || !beam_compact_enabled(device)) return {};
  auto shape = mom::nvidia::beamhash3_shape(mom::nvidia::compute_capability(device), mom_sycl_adaptivecpp);
  shape.fine_rounds = shape.fine_rounds && sycl_workgroup_fits(device, FINE_ROUND_WG, FINE_ROUND_LOCAL_BYTES + 256) &&
                      beam_fine_memory_admits(mom::nvidia::free_memory(device));
  // MOM_BEAMHASH3_DIR=0 or 1 overrides the architecture, so vectors can check the directory rounds on other CUDA cards.
  shape.dir_rounds = !shape.fine_rounds && mom_env_flag("MOM_BEAMHASH3_DIR").value_or(shape.dir_rounds) &&
                     sycl_workgroup_fits(device, FINE_ROUND_WG, FINE_ROUND_LOCAL_BYTES + 256) &&
                     sycl_workgroup_fits(device, DIR_WG, DIR_LOCAL_BYTES) &&
                     sycl_workgroup_fits(device, DIR_REPLAY_WG, DIR_REPLAY_LOCAL_BYTES);
  // MOM_BEAMHASH3_THIN=0 or 1 likewise overrides the thin level 0 of the fine or directory rounds.
  shape.thin_level0 =
      (shape.fine_rounds || shape.dir_rounds) && mom_env_flag("MOM_BEAMHASH3_THIN").value_or(shape.thin_level0);
  return shape;
}
#endif

#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA) || defined(MOM_SYCL_HAS_HIP)
// The whole-bucket rounds' level 4 in one 64-bit word per row (BeamLevel4Row takes 16 bytes): key bits 13..37 (bits
// 0..12 are the row's level-4 bucket), then the leader's and the follower's slot in their shared level-3 bucket, then
// that bucket. Round 5 prefilters on the 25 key bits and recomputes a candidate pair's full 48-bit keys from level 3.
// RTX 5060 Ti: round 4 7.04 -> 5.98 ms and round 5 1.29 -> 0.70 ms (timing skeleton).
constexpr unsigned BEAM_L4_KEY_BITS = 25, BEAM_L4_SLOT_BITS = 13;
static_assert(compact_bucket_bits(4) + BEAM_L4_KEY_BITS <= 48 && compact_nslots(3) <= (1u << BEAM_L4_SLOT_BITS) &&
                  compact_bucket_bits(3) == BEAM_L4_SLOT_BITS &&
                  BEAM_L4_KEY_BITS + 3 * BEAM_L4_SLOT_BITS == 64,
              "Packed level-4 word layout");
inline uint64_t beam_l4_pack(const uint64_t key, const uint32_t leader, const uint32_t follower,
                             const uint32_t bucket) {
  return (key >> compact_bucket_bits(4) & ((1ull << BEAM_L4_KEY_BITS) - 1u)) | (uint64_t)leader << BEAM_L4_KEY_BITS |
         (uint64_t)follower << (BEAM_L4_KEY_BITS + BEAM_L4_SLOT_BITS) |
         (uint64_t)bucket << (BEAM_L4_KEY_BITS + 2 * BEAM_L4_SLOT_BITS);
}
// The level-4 row a packed word stands for, with its key recomputed from its two level-3 parents.
inline BeamLevel4Row beam_l4_unpack(const uint64_t word, const BeamCompactRow* d_level3) {
  constexpr uint32_t NB3 = compact_nbuckets(3), NS3 = compact_nslots(3), MASK = (1u << BEAM_L4_SLOT_BITS) - 1u;
  const uint32_t leader = (uint32_t)(word >> BEAM_L4_KEY_BITS) & MASK;
  const uint32_t follower = (uint32_t)(word >> (BEAM_L4_KEY_BITS + BEAM_L4_SLOT_BITS)) & MASK;
  const uint32_t bucket = (uint32_t)(word >> (BEAM_L4_KEY_BITS + 2 * BEAM_L4_SLOT_BITS));
  const BeamCompactRow lrow = d_level3[beam_pos<3>(bucket, leader, NB3, NS3)];
  const BeamCompactRow frow = d_level3[beam_pos<3>(bucket, follower, NB3, NS3)];
  uint64_t lw[WORK_WORDS], fw[WORK_WORDS], merged[WORK_WORDS], ltree[4], ftree[4];
  compact_load_work<3>(lrow, lw);
  compact_load_work<3>(frow, fw);
  merge_workbits(lw, fw, ROUND_MERGELEN[4], merged);
  compact_l3_tree_stream(lrow, ltree);
  compact_l3_tree_stream(frow, ftree);
  compact_round4_mix(merged, ltree, ftree);
  return {merged[0] & 0x0000ffffffffffffull, {bucket * NS3 + leader, bucket * NS3 + follower}};
}
#endif

#if (defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_ADAPTIVECPP)) || defined(MOM_SYCL_HAS_HIP)
class BeamCompactBucketRound4Kernel;
// Round 4 on SM 8.9, SM 12.0 and HIP gfx1030: one 1024-lane work-group joins a whole level-3 bucket. Round 4 reads
// four times the bytes it writes, and here every lane owns fixed slots: the group needs no slot list and no
// reservation, reads each row's collision key once (the partitioned kernel scans every bucket once per partition) and
// chains rows on all eleven collision bits below the bucket. RTX 5060 Ti, round 4 alone: 8.45 ms partitioned, 12.9 /
// 10.2 / 8.0 / 7.7 ms in this form with 256 / 512 / 768 / 1024 lanes, so the group is as large as a block allows.
// Rounds 1-3 write whole 64-byte rows and measured slower in this form at every size from 128 to 1024 lanes. It writes
// packed level-4 words (beam_l4_pack).
static sycl::event submit_compact_round4_bucket(sycl::queue& q, const BeamCompactRow* d_in, const uint32_t* d_in_ns,
                                                uint64_t* d_out, uint32_t* d_out_ns) {
  constexpr unsigned L = 3, WG = 1024, KEY_BATCH = 4;
  constexpr unsigned IN_BUCKET_BITS = compact_bucket_bits(L), IN_NBUCKETS = compact_nbuckets(L);
  constexpr unsigned IN_NSLOTS = compact_nslots(L);
  constexpr unsigned BIN_COUNT = 1u << (COLLISION_BIT_SIZE - IN_BUCKET_BITS);
  constexpr unsigned OUT_NBUCKETS = compact_nbuckets(4), OUT_NSLOTS = compact_nslots(4);
  static_assert(IN_NSLOTS < UINT16_MAX, "A chain link is a 16-bit slot + 1");
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> bin_head(sycl::range<1>(BIN_COUNT), h);
    sycl::local_accessor<uint16_t, 1> bin_next(sycl::range<1>(IN_NSLOTS), h);
    h.parallel_for<BeamCompactBucketRound4Kernel>(
        sycl::nd_range<1>(sycl::range<1>((size_t)IN_NBUCKETS * WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned lid = (unsigned)it.get_local_id(0);
      const uint32_t bucket = (uint32_t)it.get_group(0);
      for (unsigned b = lid; b < BIN_COUNT; b += WG) bin_head[b] = 0;
      sycl::group_barrier(it.get_group());

      const uint32_t count = std::min<uint32_t>(d_in_ns[bucket * COMPACT_COUNT_STRIDE], IN_NSLOTS);
      const auto at = [=](uint32_t slot) { return beam_pos<L>(bucket, slot, IN_NBUCKETS, IN_NSLOTS); };
      // A lane has its key loads in flight together before it chains the first.
      for (unsigned base = lid; base < count; base += KEY_BATCH * WG) {
        uint32_t key[KEY_BATCH];
#pragma unroll
        for (unsigned k = 0; k < KEY_BATCH; ++k) {
          const unsigned s = base + k * WG;
          key[k] = s < count ? (uint32_t)d_in[at(s)].word[0] : 0u;
#if defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_ADAPTIVECPP)
          if (s < count) beam_fetch_second_sector(d_in[at(s)]);
#endif
        }
#pragma unroll
        for (unsigned k = 0; k < KEY_BATCH; ++k) {
          const unsigned s = base + k * WG;
          if (s >= count) continue;
          const uint32_t bin = (key[k] & ((1u << COLLISION_BIT_SIZE) - 1u)) >> IN_BUCKET_BITS;
          bin_next[s] = static_cast<uint16_t>(slm_atomic_u32(bin_head[bin]).exchange(s + 1u));
        }
      }
      sycl::group_barrier(it.get_group());

      // Each lane pairs its own rows with their chain predecessors and moves to its next row as soon as a chain ends.
      unsigned next_own = lid;
      uint32_t link = 0, a_slot = 0, a_lead = 0;
      bool have_a = false;
      BeamCompactRow arow{};
      uint64_t aw[WORK_WORDS];
      for (;;) {
        while (link == 0 && next_own < count) {
          a_slot = next_own;
          link = bin_next[a_slot];
          next_own += WG;
          have_a = false;
        }
        if (link == 0) break;
        const uint32_t b_slot = link - 1u;
        link = bin_next[b_slot];
        if (!have_a) {
          arow = d_in[at(a_slot)];
          compact_load_work<L>(arow, aw);
          a_lead = compact_get_index(arow, compact_work_bits(L), 0);
          have_a = true;
        }
        const BeamCompactRow brow = d_in[at(b_slot)];
        uint64_t bw[WORK_WORDS];
        compact_load_work<L>(brow, bw);
        const bool a_first = a_lead < compact_get_index(brow, compact_work_bits(L), 0);
        uint64_t merged[WORK_WORDS], leader_tree[4], follower_tree[4];
        merge_workbits(aw, bw, ROUND_MERGELEN[4], merged);
        compact_l3_tree_stream(a_first ? arow : brow, leader_tree);
        compact_l3_tree_stream(a_first ? brow : arow, follower_tree);
        compact_round4_mix(merged, leader_tree, follower_tree);
        const uint32_t out_bucket = (uint32_t)merged[0] & (OUT_NBUCKETS - 1u);
        const uint32_t out_slot = dev_atomic_u32(d_out_ns[out_bucket * COMPACT_COUNT_STRIDE]).fetch_add(1u);
        if (out_slot >= OUT_NSLOTS) continue;
        d_out[beam_pos<4>(out_bucket, out_slot, OUT_NBUCKETS, OUT_NSLOTS)] =
            beam_l4_pack(merged[0], a_first ? a_slot : b_slot, a_first ? b_slot : a_slot, bucket);
      }
    });
  });
}
#endif

#if defined(MOM_BEAMHASH3_DIR_ROUNDS)
// The directory rounds of SM 7.0 and 8.6 (DIR_* in layout.inc). The split rounds append every row at a random (bucket,
// slot) of a tiled arena: one partial 128-byte line per row, which binds rounds 1-3 on the V100's 6 MiB L2. Here each
// producer writes its rows contiguously and appends only a 32-bit directory entry to the row's bucket. Round 1 joins
// the fine seed's buckets (submit_dir_round1); rounds 2-4 run eight sibling groups per bucket that scan its directory,
// gather their rows by id into shared memory and join them there. Round 4 writes the stock thin level-4 rows with
// level-3 row ids as parents, which the whole-bucket final round reads directly. Level L lives in arena, directory and
// counters L & 1. Tesla V100 SXM2, 300 W, profiled solve ms against the split rounds 1-3, key pass and gathered round 4
// they replaced (round 1 then read the split level 0): round 1 17.2 -> 15.0, rounds 2 and 3 17.2 / 17.7 -> 14.1 each,
// round 4 9.7 -> 10.2.

// A 16-byte quarter of a row as a vector, so a lane moves its share as one 128-bit access.
using BeamRowQuarter = uint64_t __attribute__((vector_size(16)));
static_assert(sizeof(BeamCompactRow) == 4 * sizeof(BeamRowQuarter) && alignof(BeamRowQuarter) == 16);

// Join rows a and b of level R - 1 (their 24 collision bits equal): the level-R row, or for R == 4 the thin row's work
// in word 0. `a_first` tells whether a leads.
template <unsigned R>
inline BeamCompactRow beam_dir_join(const BeamCompactRow& arow, const BeamCompactRow& brow, bool& a_first) {
  constexpr unsigned L = R - 1, IN_TREE = compact_tree_len(L), OUT_TREE = compact_tree_len(R);
  uint64_t aw[WORK_WORDS], bw[WORK_WORDS], merged[WORK_WORDS];
  compact_load_work<L>(arow, aw);
  compact_load_work<L>(brow, bw);
  a_first = compact_get_index(arow, compact_work_bits(L), 0) < compact_get_index(brow, compact_work_bits(L), 0);
  const BeamCompactRow& leader = a_first ? arow : brow;
  const BeamCompactRow& follower = a_first ? brow : arow;
  merge_workbits(aw, bw, ROUND_MERGELEN[R], merged);
  if constexpr (R == 4) {
    uint64_t leader_tree[4], follower_tree[4];
    compact_l3_tree_stream(leader, leader_tree);
    compact_l3_tree_stream(follower, follower_tree);
    compact_round4_mix(merged, leader_tree, follower_tree);
    BeamCompactRow out{};
    out.word[0] = merged[0];
    return out;
  } else {
    uint32_t tree[OUT_TREE];
    for (unsigned i = 0; i < IN_TREE; ++i) tree[i] = compact_get_index(leader, compact_work_bits(L), i);
    for (unsigned i = 0; i < IN_TREE; ++i) tree[IN_TREE + i] = compact_get_index(follower, compact_work_bits(L), i);
    apply_mix(merged, tree, OUT_TREE, ROUND_REMLEN[R + 1]);
    return compact_make_row<R>(merged, tree);
  }
}

// Append a level-R output. R < 4: row `id` of the payload `d_out` (dropped past `rows_cap`) and its directory entry,
// at a slot of its bucket. R == 4: a stock thin level-4 row whose parents are the level-3 ids, leader first.
template <unsigned R>
inline void beam_dir_emit(const BeamCompactRow& out, const bool a_first, const uint32_t a_id, const uint32_t b_id,
                          const uint32_t id, BeamCompactRow* d_out, uint32_t* d_out_dir, uint32_t* d_out_ns,
                          uint32_t* d_aux, const uint32_t rows_cap) {
  constexpr unsigned NB = compact_nbuckets(R), NS = compact_nslots(R);
  const uint32_t bucket = (uint32_t)out.word[0] & (NB - 1u);
  const uint32_t slot = dev_atomic_u32(d_out_ns[bucket * COMPACT_COUNT_STRIDE]).fetch_add(1u);
  if (slot >= NS) return;
  if constexpr (R == 4) {
    reinterpret_cast<BeamLevel4Row*>(d_out)[beam_pos<4>(bucket, slot, NB, NS)] = {
        out.word[0] & 0x0000ffffffffffffull, {a_first ? a_id : b_id, a_first ? b_id : a_id}};
  } else {
    const bool kept = id < rows_cap;
    if (kept) {
      const BeamRowQuarter* const src = reinterpret_cast<const BeamRowQuarter*>(&out);
      BeamRowQuarter* const dst = reinterpret_cast<BeamRowQuarter*>(d_out + id);
#pragma unroll
      for (unsigned k = 0; k < 4; ++k) dst[k] = src[k];
    } else {
      dev_atomic_u32(d_aux[DIR_AUX_DROPS]).fetch_add(1u);
    }
    const uint32_t sub = ((uint32_t)out.word[0] >> compact_bucket_bits(R)) & (DIR_SUBS - 1u);
    d_out_dir[(size_t)bucket * NS + slot] = (kept ? id : DIR_INVALID) | sub << DIR_ID_BITS;
  }
}

// beam_dir_emit of rounds 2-3 without the payload store, which the caller makes later (submit_dir_round's staged
// stores); returns whether row `id` is to be stored: its slot and the arena kept it. A separate function rather than a
// step of beam_dir_emit, so the replay kernels keep their code.
template <unsigned R>
inline bool beam_dir_emit_deferred(const BeamCompactRow& out, const uint32_t id, uint32_t* d_out_dir,
                                   uint32_t* d_out_ns, uint32_t* d_aux, const uint32_t rows_cap) {
  static_assert(R < 4);
  constexpr unsigned NB = compact_nbuckets(R), NS = compact_nslots(R);
  const uint32_t bucket = (uint32_t)out.word[0] & (NB - 1u);
  const uint32_t slot = dev_atomic_u32(d_out_ns[bucket * COMPACT_COUNT_STRIDE]).fetch_add(1u);
  if (slot >= NS) return false;
  const bool kept = id < rows_cap;
  if (!kept) dev_atomic_u32(d_aux[DIR_AUX_DROPS]).fetch_add(1u);
  const uint32_t sub = ((uint32_t)out.word[0] >> compact_bucket_bits(R)) & (DIR_SUBS - 1u);
  d_out_dir[(size_t)bucket * NS + slot] = (kept ? id : DIR_INVALID) | sub << DIR_ID_BITS;
  return kept;
}

class BeamThinSeedKernel;
// Level 0 without rows (Beamhash3Shape::thin_level0): each leaf appends only its index and the DIR_SUB_BITS key bits
// above the stock bucket's, a directory entry, to its stock bucket. The fine seed's 64-byte appends keep 65,536 lines
// open (8 MiB), which miss an L2 of 2.75 MiB; 8192 buckets of 4-byte entries keep 256 KiB. The group of a fine bucket
// is one stock bucket and sub-bucket, so round 1 (submit_fine_round<1, true> or submit_dir_round1<true>, through
// beam_thin_rows) lists its leaves there and hashes them again into rows. GTX 1080 Ti, 250 W: seed 17 -> 7 ms, round 1
// 28 -> 26 ms, 17.57 -> 20.04 Sol/s (+14 %).
static_assert(compact_bucket_bits(0) + DIR_SUB_BITS == FINE_BUCKET_BITS && NUM_ENTRIES <= DIR_ID_MASK,
              "A thin level-0 entry names a fine bucket and a leaf");
static sycl::event submit_thin_seed(sycl::queue& q, const uint64_t* d_prePow, uint32_t* d_dir, uint32_t* d_ns,
                                    unsigned wg) {
  const size_t global = ((size_t)NUM_ENTRIES + wg - 1) / wg * wg;
  return q.submit([&](sycl::handler& h) {
    h.parallel_for<BeamThinSeedKernel>(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
                                       [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const uint32_t index = (uint32_t)it.get_global_id(0);
      if (index >= NUM_ENTRIES) return;
      uint64_t prePow[4], work[WORK_WORDS];
      for (unsigned i = 0; i < 4; ++i) prePow[i] = d_prePow[i];
      make_leaf<true>(prePow, index, work);
      uint32_t tree[1] = {index};
      apply_mix(work, tree, 1, ROUND_REMLEN[1]);
      constexpr uint32_t NB = compact_nbuckets(0), NS = compact_nslots(0);
      const uint32_t bucket = (uint32_t)work[0] & (NB - 1u);
      const uint32_t slot = dev_atomic_u32(d_ns[bucket]).fetch_add(1u);
      const uint32_t sub = ((uint32_t)work[0] >> compact_bucket_bits(0)) & (DIR_SUBS - 1u);
      if (slot < NS) d_dir[(size_t)bucket * NS + slot] = index | sub << DIR_ID_BITS;
    });
  });
}

// The rows of the thin level 0: group `bucket`, a stock bucket and sub-bucket, lists its leaves from the directory
// (`d_in`, `d_in_ns`) in `list` and counts them in `count[at]`; lane r then hashes leaf r again and passes its row to
// `store(r, row)`. Leaves past FINE_NSLOTS are dropped. After the caller's next barrier `count[at]`, capped at
// FINE_NSLOTS, is the rows.
template <class Store>
inline void beam_thin_rows(const sycl::nd_item<1>& it, const uint32_t bucket, const BeamCompactRow* d_in,
                           const uint32_t* d_in_ns, const uint64_t* d_prePow,
                           const sycl::local_accessor<uint32_t, 1>& list,
                           const sycl::local_accessor<uint32_t, 1>& count, const unsigned at, const Store& store) {
  static_assert(FINE_NSLOTS <= FINE_ROUND_WG);
  const unsigned lid = (unsigned)it.get_local_id(0), lsz = (unsigned)it.get_local_range(0);
  constexpr uint32_t NS = compact_nslots(0);
  const uint32_t stock = bucket & (compact_nbuckets(0) - 1u), sub = bucket >> compact_bucket_bits(0);
  const uint32_t* const dir = reinterpret_cast<const uint32_t*>(d_in) + (size_t)stock * NS;
  const uint32_t entries = std::min<uint32_t>(d_in_ns[stock], NS);
  for (unsigned s = lid; s < entries; s += lsz) {
    const uint32_t e = dir[s];
    if (e >> DIR_ID_BITS != sub) continue;
    const uint32_t r = slm_atomic_u32(count[at]).fetch_add(1u);
    if (r < FINE_NSLOTS) list[r] = e & DIR_ID_MASK;
  }
  sycl::group_barrier(it.get_group());
  if (lid < std::min<uint32_t>(count[at], FINE_NSLOTS)) {
    uint64_t prePow[4], work[WORK_WORDS];
    for (unsigned i = 0; i < 4; ++i) prePow[i] = d_prePow[i];
    uint32_t tree[1] = {list[lid]};
    make_leaf<true>(prePow, tree[0], work);
    apply_mix(work, tree, 1, ROUND_REMLEN[1]);
    store(lid, compact_make_row<0>(work, tree));
  }
}

class BeamDirRound1Kernel;
class BeamThinDirRound1Kernel;
// Round 1, from the fine seed's level 0: one group per fine bucket streams its rows into shared memory and joins there,
// as submit_fine_round does, and writes producer-order rows with their level-1 directory entries. A group takes ids for
// all its pairs at once; with at most one pair per lane (nearly every bucket) its rows are parked in the dead row cache
// and stored by four lanes each, 64 contiguous bytes per row. Against a round 1 that scanned the split level 0 and
// reloaded both rows of every pair, Tesla V100 SXM2, 300 W: seed 9 -> 13 ms, round 1 15 -> 7 ms, 34.38 -> 36.98 Sol/s.
// Thin: from the thin level 0 (submit_thin_seed) and the key. Tesla V100 SXM2, 300 W: seed 13 -> 5 ms, round 1 7 -> 11
// ms, 36.99 -> 41.64 Sol/s.
template <bool Thin = false>
static sycl::event submit_dir_round1(sycl::queue& q, const BeamCompactRow* d_in, const uint32_t* d_in_ns,
                                     BeamCompactRow* d_out, uint32_t* d_out_dir, uint32_t* d_out_ns, uint32_t* d_aux,
                                     const uint32_t rows_cap, const uint64_t* d_prePow = nullptr) {
  using Kernel = std::conditional_t<Thin, BeamThinDirRound1Kernel, BeamDirRound1Kernel>;
  constexpr unsigned STREAM_BATCH = 4, WG = FINE_ROUND_WG, QUARTER_LANES = WG / 4;
  static_assert(FINE_NSLOTS <= WG);
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<BeamCompactRow, 1> cache(sycl::range<1>(FINE_NSLOTS), h);
    sycl::local_accessor<uint32_t, 1> bin_head(sycl::range<1>(FINE_BINS), h);
    sycl::local_accessor<uint16_t, 1> bin_next(sycl::range<1>(FINE_NSLOTS), h);
    sycl::local_accessor<uint32_t, 1> pair(sycl::range<1>(FINE_PAIR_CAP), h);
    sycl::local_accessor<uint32_t, 1> counts(sycl::range<1>(Thin ? 3 : 2), h); // pairs, first output id, Thin: rows
    h.parallel_for<Kernel>(
        sycl::nd_range<1>(sycl::range<1>((size_t)FINE_NBUCKETS * WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned lid = (unsigned)it.get_local_id(0);
      const uint32_t bucket = (uint32_t)it.get_group(0);
      if (lid < 2) counts[lid] = 0;
      if (Thin && lid == 2) counts[2] = 0;
      for (unsigned b = lid; b < FINE_BINS; b += WG) bin_head[b] = 0;
      sycl::group_barrier(it.get_group());
      const uint32_t count = Thin ? 0u : std::min<uint32_t>(d_in_ns[bucket], FINE_NSLOTS);
      const unsigned half = 2u * (lid & 3u), step = WG >> 2;
      for (unsigned base = lid >> 2; base < count; base += STREAM_BATCH * step) {
        uint64_t lo[STREAM_BATCH] = {}, hi[STREAM_BATCH] = {};
#pragma unroll
        for (unsigned k = 0; k < STREAM_BATCH; ++k) {
          const unsigned r = base + k * step;
          if (r >= count) continue;
          const BeamCompactRow& row = d_in[fine_pos(bucket, r)];
          lo[k] = row.word[half];
          hi[k] = row.word[half + 1u];
        }
#pragma unroll
        for (unsigned k = 0; k < STREAM_BATCH; ++k) {
          const unsigned r = base + k * step;
          if (r >= count) continue;
          cache[r].word[half] = lo[k];
          cache[r].word[half + 1u] = hi[k];
          if (half != 0) continue;
          const uint32_t bin = ((uint32_t)lo[k] >> FINE_BUCKET_BITS) & (FINE_BINS - 1u);
          bin_next[r] = static_cast<uint16_t>(slm_atomic_u32(bin_head[bin]).exchange(r + 1u));
        }
      }
      if constexpr (Thin) {
        beam_thin_rows(it, bucket, d_in, d_in_ns, d_prePow, pair, counts, 2u,
                       [&](const uint32_t r, const BeamCompactRow& row) {
          cache[r] = row;
          const uint32_t bin = ((uint32_t)row.word[0] >> FINE_BUCKET_BITS) & (FINE_BINS - 1u);
          bin_next[r] = static_cast<uint16_t>(slm_atomic_u32(bin_head[bin]).exchange(r + 1u));
        });
      }
      sycl::group_barrier(it.get_group());
      const uint32_t rows = Thin ? std::min<uint32_t>(counts[2], FINE_NSLOTS) : count;
      for (unsigned a = lid; a < rows; a += WG) {
        uint32_t links = 0;
        for (uint32_t link = bin_next[a]; link != 0; link = bin_next[link - 1u]) ++links;
        if (links == 0) continue;
        uint32_t p = slm_atomic_u32(counts[0]).fetch_add(links);
        for (uint32_t link = bin_next[a]; link != 0 && p < FINE_PAIR_CAP; link = bin_next[link - 1u])
          pair[p++] = a | (link - 1u) << 16;
      }
      sycl::group_barrier(it.get_group());
      const uint32_t pairs = std::min<uint32_t>(counts[0], FINE_PAIR_CAP);
      if (lid == 0 && pairs != 0) counts[1] = dev_atomic_u32(d_aux[DIR_AUX_BUMP]).fetch_add(pairs);
      sycl::group_barrier(it.get_group());
      const uint32_t first = counts[1];
      if (pairs <= WG) { // uniform: one pair per lane at most, and a cache row for each
        BeamCompactRow out{};
        bool kept = false;
        if (lid < pairs) {
          bool a_first;
          out = beam_dir_join<1>(cache[pair[lid] & 0xffffu], cache[pair[lid] >> 16], a_first);
          kept = beam_dir_emit_deferred<1>(out, first + lid, d_out_dir, d_out_ns, d_aux, rows_cap);
        }
        sycl::group_barrier(it.get_group()); // every join has read its rows and pair entry
        if (lid < pairs) {
          pair[lid] = kept;
          if (kept) cache[lid] = out;
        }
        sycl::group_barrier(it.get_group());
        const unsigned quad = lid >> 2, quarter = lid & 3u;
        for (unsigned r = quad; r < pairs; r += QUARTER_LANES)
          if (pair[r] != 0)
            reinterpret_cast<BeamRowQuarter*>(d_out + first + r)[quarter] =
                reinterpret_cast<const BeamRowQuarter*>(&cache[r])[quarter];
        return;
      }
      for (unsigned p = lid; p < pairs; p += WG) {
        bool a_first;
        const BeamCompactRow out = beam_dir_join<1>(cache[pair[p] & 0xffffu], cache[pair[p] >> 16], a_first);
        beam_dir_emit<1>(out, a_first, 0, 0, first + p, d_out, d_out_dir, d_out_ns, d_aux, rows_cap);
      }
    });
  });
}

template <unsigned R> class BeamDirRoundKernel;
// Rounds 2-4: group (bucket, sub) of the 8192 x 8 scans level R - 1's directory of its bucket, gathers the rows with its
// sub-bucket by id (four lanes per row, 16 bytes each) into shared memory, chains them on the eight collision bits
// left, lists the pairs, reserves one id per pair (R < 4) and lane p joins pair p. Over DIR_ROWS rows or DIR_PAIR_CAP
// pairs the group writes nothing and lists itself for submit_dir_replay. Rounds 2-3 stage their rows when a group has
// at most DIR_ROWS pairs: lane p holds its row across a barrier, after which every join has read the cache, parks it
// in the dead row cache and its kept flag in the dead pair list, and four lanes store each row, eight consecutive rows
// (512 bytes) per warp store, instead of four 16-byte stores per lane at a 64-byte stride. Groups with more pairs store
// directly. Tesla V100 SXM2, 300 W: 31.20 -> 34.38 Sol/s. Rotating the cached rows' quarters over the shared-memory
// banks on top gained 0.6 % more (34.58), under the bar for its 2 extra registers in round 4.
template <unsigned R>
static sycl::event submit_dir_round(sycl::queue& q, const BeamCompactRow* d_in, const uint32_t* d_in_dir,
                                    const uint32_t* d_in_ns, BeamCompactRow* d_out, uint32_t* d_out_dir,
                                    uint32_t* d_out_ns, uint32_t* d_aux, const uint32_t rows_cap) {
  static_assert(R >= 2 && R <= 4);
  constexpr unsigned L = R - 1, NB = compact_nbuckets(L), NS = compact_nslots(L), WG = DIR_WG;
  constexpr unsigned QUARTER_LANES = WG / 4, BIN_SHIFT = compact_bucket_bits(L) + DIR_SUB_BITS;
  static_assert(DIR_ROWS <= 4 * QUARTER_LANES && DIR_ROWS <= UINT16_MAX && DIR_ROWS <= WG && DIR_ROWS <= DIR_PAIR_CAP);
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<BeamCompactRow, 1> cache(sycl::range<1>(DIR_ROWS), h);
    sycl::local_accessor<uint32_t, 1> row_id(sycl::range<1>(DIR_ROWS), h);
    sycl::local_accessor<uint16_t, 1> bin_next(sycl::range<1>(DIR_ROWS), h);
    sycl::local_accessor<uint32_t, 1> bin_head(sycl::range<1>(DIR_BINS), h);
    sycl::local_accessor<uint32_t, 1> pair(sycl::range<1>(DIR_PAIR_CAP), h);
    sycl::local_accessor<uint32_t, 1> counts(sycl::range<1>(3), h); // rows, pairs, first output id
    h.parallel_for<BeamDirRoundKernel<R>>(
        sycl::nd_range<1>(sycl::range<1>((size_t)NB * DIR_SUBS * WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned lid = (unsigned)it.get_local_id(0);
      const uint32_t group = (uint32_t)it.get_group(0);
      const uint32_t bucket = group >> DIR_SUB_BITS, sub = group & (DIR_SUBS - 1u);
      if (lid < 3) counts[lid] = 0;
      if (lid < DIR_BINS) bin_head[lid] = 0;
      sycl::group_barrier(it.get_group());
      const auto replay = [&] {
        const uint32_t k = dev_atomic_u32(d_aux[DIR_AUX_REPLAY + R - 2]).fetch_add(1u);
        d_aux[DIR_AUX_LIST + k] = group;
      };

      // The counters keep counting past the slots they dropped.
      const uint32_t count = std::min<uint32_t>(d_in_ns[bucket * COMPACT_COUNT_STRIDE], NS);
      for (unsigned s = lid; s < count; s += WG) {
        const uint32_t e = d_in_dir[(size_t)bucket * NS + s];
        if ((e >> DIR_ID_BITS) != sub || (e & DIR_ID_MASK) == DIR_INVALID) continue;
        const uint32_t r = slm_atomic_u32(counts[0]).fetch_add(1u);
        if (r < DIR_ROWS) row_id[r] = e & DIR_ID_MASK;
      }
      sycl::group_barrier(it.get_group());
      const uint32_t rows = counts[0];
      if (rows > DIR_ROWS) { // uniform: read after the barrier
        if (lid == 0) replay();
        return;
      }

      // Lanes 4r .. 4r + 3 move the quarters of row r; every load of the group is in flight before the first store.
      const unsigned quad = lid >> 2, quarter = lid & 3u;
      {
        BeamRowQuarter part[4] = {};
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) {
          const unsigned r = quad + k * QUARTER_LANES;
          if (r < rows) part[k] = reinterpret_cast<const BeamRowQuarter*>(d_in + row_id[r])[quarter];
        }
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) {
          const unsigned r = quad + k * QUARTER_LANES;
          if (r >= rows) continue;
          reinterpret_cast<BeamRowQuarter*>(&cache[r])[quarter] = part[k];
          if (quarter != 0) continue;
          const uint32_t bin = ((uint32_t)part[k][0] >> BIN_SHIFT) & (DIR_BINS - 1u);
          bin_next[r] = static_cast<uint16_t>(slm_atomic_u32(bin_head[bin]).exchange(r + 1u));
        }
      }
      sycl::group_barrier(it.get_group());

      // Lane a lists row a's pairs with its chain predecessors. Entries pack both rows (under 2^16).
      if (lid < rows) {
        uint32_t links = 0;
        for (uint32_t link = bin_next[lid]; link != 0; link = bin_next[link - 1u]) ++links;
        if (links != 0) {
          uint32_t p = slm_atomic_u32(counts[1]).fetch_add(links);
          for (uint32_t link = bin_next[lid]; link != 0 && p < DIR_PAIR_CAP; link = bin_next[link - 1u])
            pair[p++] = lid | (link - 1u) << 16;
        }
      }
      sycl::group_barrier(it.get_group());
      const uint32_t pairs = counts[1];
      if (pairs > DIR_PAIR_CAP) {
        if (lid == 0) replay();
        return;
      }
      uint32_t first = 0;
      if constexpr (R < 4) {
        if (lid == 0 && pairs != 0) counts[2] = dev_atomic_u32(d_aux[DIR_AUX_BUMP + R - 1]).fetch_add(pairs);
        sycl::group_barrier(it.get_group());
        first = counts[2];
      }
      if constexpr (R < 4) {
        if (pairs <= DIR_ROWS) { // uniform: one pair per lane at most, and a cache row for each
          BeamCompactRow out{};
          bool kept = false;
          if (lid < pairs) {
            const uint32_t a = pair[lid] & 0xffffu, b = pair[lid] >> 16;
            const BeamCompactRow arow = cache[a], brow = cache[b];
            bool a_first;
            out = beam_dir_join<R>(arow, brow, a_first);
            kept = beam_dir_emit_deferred<R>(out, first + lid, d_out_dir, d_out_ns, d_aux, rows_cap);
          }
          sycl::group_barrier(it.get_group()); // every join has read its rows and pair entry
          if (lid < pairs) {
            pair[lid] = kept;
            if (kept) cache[lid] = out;
          }
          sycl::group_barrier(it.get_group());
          // Lane 4r + k stores quarter k of row r; rows a slot or the arena dropped are skipped, as in beam_dir_emit.
          for (unsigned r = quad; r < pairs; r += QUARTER_LANES)
            if (pair[r] != 0)
              reinterpret_cast<BeamRowQuarter*>(d_out + first + r)[quarter] =
                  reinterpret_cast<const BeamRowQuarter*>(&cache[r])[quarter];
          return;
        }
      }
      for (unsigned p = lid; p < pairs; p += WG) {
        const uint32_t a = pair[p] & 0xffffu, b = pair[p] >> 16;
        const BeamCompactRow arow = cache[a], brow = cache[b];
        bool a_first;
        const BeamCompactRow out = beam_dir_join<R>(arow, brow, a_first);
        beam_dir_emit<R>(out, a_first, row_id[a], row_id[b], first + p, d_out, d_out_dir, d_out_ns, d_aux, rows_cap);
      }
    });
  });
}

template <unsigned R> class BeamDirReplayKernel;
// The (bucket, sub) groups submit_dir_round<R> listed, joined without its caps: a whole bucket's ids and chains in
// shared memory, the rows read from DRAM by id, ids reserved row by row. A few groups stride over the list.
template <unsigned R>
static sycl::event submit_dir_replay(sycl::queue& q, const BeamCompactRow* d_in, const uint32_t* d_in_dir,
                                     const uint32_t* d_in_ns, BeamCompactRow* d_out, uint32_t* d_out_dir,
                                     uint32_t* d_out_ns, uint32_t* d_aux, const uint32_t rows_cap) {
  static_assert(R >= 2 && R <= 4);
  constexpr unsigned L = R - 1, NS = compact_nslots(L), WG = DIR_REPLAY_WG;
  constexpr unsigned BIN_SHIFT = compact_bucket_bits(L) + DIR_SUB_BITS;
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> row_id(sycl::range<1>(NS), h);
    sycl::local_accessor<uint16_t, 1> bin_next(sycl::range<1>(NS), h);
    sycl::local_accessor<uint32_t, 1> bin_head(sycl::range<1>(DIR_BINS), h);
    sycl::local_accessor<uint32_t, 1> rows_seen(sycl::range<1>(1), h);
    h.parallel_for<BeamDirReplayKernel<R>>(
        sycl::nd_range<1>(sycl::range<1>((size_t)DIR_REPLAY_GROUPS * WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned lid = (unsigned)it.get_local_id(0);
      const uint32_t listed = d_aux[DIR_AUX_REPLAY + R - 2];
      for (uint32_t e = (uint32_t)it.get_group(0); e < listed; e += DIR_REPLAY_GROUPS) {
        const uint32_t entry = d_aux[DIR_AUX_LIST + e];
        const uint32_t bucket = entry >> DIR_SUB_BITS, sub = entry & (DIR_SUBS - 1u);
        if (lid == 0) rows_seen[0] = 0;
        for (unsigned b = lid; b < DIR_BINS; b += WG) bin_head[b] = 0;
        sycl::group_barrier(it.get_group());
        const uint32_t count = std::min<uint32_t>(d_in_ns[bucket * COMPACT_COUNT_STRIDE], NS);
        for (unsigned s = lid; s < count; s += WG) {
          const uint32_t d = d_in_dir[(size_t)bucket * NS + s];
          if ((d >> DIR_ID_BITS) != sub || (d & DIR_ID_MASK) == DIR_INVALID) continue;
          const uint32_t r = slm_atomic_u32(rows_seen[0]).fetch_add(1u); // under count <= NS
          row_id[r] = d & DIR_ID_MASK;
          const uint32_t bin = ((uint32_t)d_in[d & DIR_ID_MASK].word[0] >> BIN_SHIFT) & (DIR_BINS - 1u);
          bin_next[r] = static_cast<uint16_t>(slm_atomic_u32(bin_head[bin]).exchange(r + 1u));
        }
        sycl::group_barrier(it.get_group());
        const uint32_t rows = rows_seen[0];
        for (unsigned a = lid; a < rows; a += WG) {
          const BeamCompactRow arow = d_in[row_id[a]];
          for (uint32_t link = bin_next[a]; link != 0; link = bin_next[link - 1u]) {
            const uint32_t b_id = row_id[link - 1u];
            const BeamCompactRow brow = d_in[b_id];
            bool a_first;
            const BeamCompactRow out = beam_dir_join<R>(arow, brow, a_first);
            uint32_t id = 0;
            if constexpr (R < 4) id = dev_atomic_u32(d_aux[DIR_AUX_BUMP + R - 1]).fetch_add(1u);
            beam_dir_emit<R>(out, a_first, row_id[a], b_id, id, d_out, d_out_dir, d_out_ns, d_aux, rows_cap);
          }
        }
        sycl::group_barrier(it.get_group()); // before the next entry reuses the shared memory
      }
    });
  });
}
#endif

template <unsigned R, bool PairPartitions = false, bool Grouped = false> class BeamCompactRoundKernel;
template <unsigned R> class BeamCompactBmgRoundKernel; // paired, in Battlemage's layout
template <unsigned R, bool PairPartitions = false, bool Grouped = false, bool Bmg = false>
// Join compact collisions, carrying packed trees through level three and thin parents at level four.
static sycl::event submit_compact_round(sycl::queue& q, const BeamCompactRow* d_in, const uint32_t* d_in_ns,
                                        BeamCompactRow* d_out, uint32_t* d_out_ns, BeamCandidate* d_cand,
                                        uint32_t* d_cand_count, uint32_t cand_cap, unsigned wg) {
#if defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_ADAPTIVECPP)
  // On SM 8.9 and SM 12.0, one reservation per subgroup reduces local atomic contention on Linux and Windows, and
  // round 4 joins whole buckets: SM 12.0 first, then RTX 4060 Ti 23.20 -> 26.29 Sol/s (+13.3%) and RTX 4070 31.82 ->
  // 36.53 (+14.8%) in production A/B/B/A runs.
  if constexpr (!Grouped && !PairPartitions) {
    if (beam_whole_bucket_rounds(q.get_device())) {
      if constexpr (R == 4)
        return submit_compact_round4_bucket(q, d_in, d_in_ns, reinterpret_cast<uint64_t*>(d_out), d_out_ns);
      else
        return submit_compact_round<R, false, true>(q, d_in, d_in_ns, d_out, d_out_ns, d_cand, d_cand_count, cand_cap,
                                                    wg);
    }
  }
#endif
  static_assert(R >= 1 && R <= NUM_ROUNDS);
  static_assert(!PairPartitions || R <= 4);
  static_assert(!Bmg || (PairPartitions && !Grouped), "Battlemage's layout has paired round kernels only");
  constexpr unsigned L = R - 1;
  constexpr unsigned IN_TREE = compact_tree_len(L);
  constexpr unsigned OUT_TREE = compact_tree_len(R);
  constexpr unsigned mergeLen = ROUND_MERGELEN[R];
  constexpr unsigned IN_BUCKET_BITS = compact_bucket_bits(L), IN_NBUCKETS = compact_nbuckets(L);
  constexpr unsigned IN_SUBGROUP_BITS = compact_subgroup_bits(L), IN_SUBGROUPS = compact_subgroups(L);
  constexpr unsigned MERGED_SUBGROUP_BITS = PairPartitions ? 1u : 0u;
  constexpr unsigned GROUP_SUBGROUP_BITS = IN_SUBGROUP_BITS - MERGED_SUBGROUP_BITS;
  constexpr unsigned GROUP_SUBGROUPS = 1u << GROUP_SUBGROUP_BITS;
  constexpr unsigned BIN_COUNT = PairPartitions ? COMPACT_PAIRED_NRESTBINS : COMPACT_NRESTBINS;
  constexpr unsigned LOCAL_CAP = PairPartitions ? COMPACT_PAIRED_LOCAL_CAP : COMPACT_LOCAL_CAP;
  constexpr unsigned IN_NSLOTS = compact_nslots(L);
  using local_index_t = std::conditional_t<PairPartitions, uint16_t, uint32_t>;
  if constexpr (PairPartitions)
    static_assert(IN_NSLOTS <= UINT16_MAX && COMPACT_PAIRED_LOCAL_CAP <= UINT16_MAX,
                  "Compact paired slot indices must fit uint16_t");
  constexpr unsigned OUT_NBUCKETS = compact_nbuckets(R), OUT_NSLOTS = compact_nslots(R);
  const size_t global = (size_t)IN_NBUCKETS * GROUP_SUBGROUPS * wg;
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> bin_head(sycl::range<1>(BIN_COUNT), h);
    sycl::local_accessor<local_index_t, 1> bin_next(sycl::range<1>(LOCAL_CAP), h);
    sycl::local_accessor<local_index_t, 1> slot_index(sycl::range<1>(LOCAL_CAP), h);
    sycl::local_accessor<uint32_t, 1> local_count(sycl::range<1>(1), h);
    using Kernel =
        std::conditional_t<Bmg, BeamCompactBmgRoundKernel<R>, BeamCompactRoundKernel<R, PairPartitions, Grouped>>;
    h.parallel_for<Kernel>(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> it) MOM_REQD_SG_16 MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned lid = (unsigned)it.get_local_id(0);
      const unsigned lsz = (unsigned)it.get_local_range(0);
      const uint32_t group = (uint32_t)it.get_group(0);
      const uint32_t bucket = group / GROUP_SUBGROUPS;
      const uint32_t subgroup = group & (GROUP_SUBGROUPS - 1u);
      if (lid == 0) local_count[0] = 0;
      for (unsigned b = lid; b < BIN_COUNT; b += lsz) bin_head[b] = 0;
      sycl::group_barrier(it.get_group());

      uint32_t count = d_in_ns[bucket * COMPACT_COUNT_STRIDE];
      if (count > IN_NSLOTS) count = IN_NSLOTS;
      const BeamCompactRow* input = d_in;
      const auto at = [=](uint32_t slot) { return beam_pos<L, Bmg>(bucket, slot, IN_NBUCKETS, IN_NSLOTS); };
      // All lanes must participate in a grouped reservation, including the final partial tile.
      const unsigned end = Grouped ? (count + lsz - 1) / lsz * lsz : count;
      for (unsigned s = lid; s < end; s += lsz) {
        const uint32_t collision = s < count ? (uint32_t)input[at(s)].word[0] & ((1u << COLLISION_BIT_SIZE) - 1u) : 0;
#if defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_ADAPTIVECPP)
        // RTX 5060 Ti: requesting the second sectors here took the fixed-header solve from 56.74 to 55.70 ms.
        if constexpr (Grouped)
          if (s < count) beam_fetch_second_sector(input[at(s)]);
#endif
        const uint32_t input_subgroup = (collision >> IN_BUCKET_BITS) & (IN_SUBGROUPS - 1u);
        const bool selected = s < count && (input_subgroup >> MERGED_SUBGROUP_BITS) == subgroup;
        uint32_t pos;
        if constexpr (Grouped) {
          const auto sg = it.get_sub_group();
          const unsigned active = sycl::reduce_over_group(sg, unsigned(selected), sycl::plus<unsigned>());
          const unsigned prefix = sycl::exclusive_scan_over_group(sg, unsigned(selected), sycl::plus<unsigned>());
          uint32_t base = 0;
          if (sg.leader() && active) base = slm_atomic_u32(local_count[0]).fetch_add(active);
          pos = sycl::group_broadcast(sg, base) + prefix;
          if (!selected) continue;
        } else {
          if (!selected) continue;
          pos = slm_atomic_u32(local_count[0]).fetch_add(1u);
        }
        if (pos >= LOCAL_CAP) continue;
        const uint32_t original_rest = collision >> (IN_BUCKET_BITS + IN_SUBGROUP_BITS);
        const uint32_t rest =
            (original_rest << MERGED_SUBGROUP_BITS) | (input_subgroup & ((1u << MERGED_SUBGROUP_BITS) - 1u));
        const uint32_t prev = slm_atomic_u32(bin_head[rest]).exchange(pos + 1u);
        slot_index[pos] = static_cast<local_index_t>(s);
        bin_next[pos] = static_cast<local_index_t>(prev);
      }
      sycl::group_barrier(it.get_group());

      const uint32_t used = std::min<uint32_t>(local_count[0], LOCAL_CAP);
      if constexpr (Grouped && R < 4) {
        // SM 8.9 and SM 12.0: each lane walks two positions' chains together, so the row loads and output reservations
        // of both are in flight at once. The joins are latency-bound: at 118 registers (two work-groups per SM instead
        // of three) rounds 1-3 still drop 12.83 -> 12.54 ms each on the RTX 5060 Ti.
        const auto join = [&](const BeamCompactRow& arow, const BeamCompactRow& brow, uint32_t& out_bucket) {
          uint64_t aw[WORK_WORDS], bw[WORK_WORDS], merged[WORK_WORDS];
          compact_load_work<L>(arow, aw);
          compact_load_work<L>(brow, bw);
          const bool a_first =
              compact_get_index(arow, compact_work_bits(L), 0) < compact_get_index(brow, compact_work_bits(L), 0);
          const BeamCompactRow& leader = a_first ? arow : brow;
          const BeamCompactRow& follower = a_first ? brow : arow;
          merge_workbits(aw, bw, mergeLen, merged);
          uint32_t tree[OUT_TREE];
          for (unsigned i = 0; i < IN_TREE; ++i) tree[i] = compact_get_index(leader, compact_work_bits(L), i);
          for (unsigned i = 0; i < IN_TREE; ++i)
            tree[IN_TREE + i] = compact_get_index(follower, compact_work_bits(L), i);
          apply_mix(merged, tree, OUT_TREE, ROUND_REMLEN[R + 1]);
          out_bucket = (uint32_t)merged[0] & (OUT_NBUCKETS - 1u);
          return compact_make_row<R>(merged, tree);
        };
        for (unsigned p0 = lid; p0 < used; p0 += 2 * lsz) {
          uint32_t link[2];
          BeamCompactRow arow[2];
#pragma unroll
          for (unsigned k = 0; k < 2; ++k) {
            const unsigned pos = p0 + k * lsz;
            link[k] = pos < used ? bin_next[pos] : 0u;
            if (link[k]) arow[k] = input[at(slot_index[pos])];
          }
          while (link[0] | link[1]) {
            BeamCompactRow brow[2], outrow[2];
            uint32_t out_bucket[2], out_slot[2];
#pragma unroll
            for (unsigned k = 0; k < 2; ++k)
              if (link[k]) brow[k] = input[at(slot_index[link[k] - 1u])];
#pragma unroll
            for (unsigned k = 0; k < 2; ++k) {
              out_slot[k] = OUT_NSLOTS;
              if (!link[k]) continue;
              outrow[k] = join(arow[k], brow[k], out_bucket[k]);
              out_slot[k] = dev_atomic_u32(d_out_ns[out_bucket[k] * COMPACT_COUNT_STRIDE]).fetch_add(1u);
            }
#pragma unroll
            for (unsigned k = 0; k < 2; ++k) {
              if (out_slot[k] < OUT_NSLOTS)
                d_out[beam_pos<R, Bmg>(out_bucket[k], out_slot[k], OUT_NBUCKETS, OUT_NSLOTS)] = outrow[k];
              if (link[k]) link[k] = bin_next[link[k] - 1u];
            }
          }
        }
        return;
      }
      for (unsigned pos = lid; pos < used; pos += lsz) {
        const uint32_t a_slot = slot_index[pos];
        BeamCompactRow arow{};
        bool have_a = false;
        uint64_t aw[WORK_WORDS];
        uint32_t a_lead = 0;
        for (uint32_t link = bin_next[pos]; link != 0; link = bin_next[link - 1u]) {
          const uint32_t b_slot = slot_index[link - 1u];
          if (!have_a) {
            arow = input[at(a_slot)];
            compact_load_work<L>(arow, aw);
            a_lead = compact_get_index(arow, compact_work_bits(L), 0);
            have_a = true;
          }
          const BeamCompactRow brow = input[at(b_slot)];
          if constexpr (R == NUM_ROUNDS) {
            // The physical bucket, half and SLM rest bin already matched low 24 bits. Beam's
            // final round needs all 48 remaining bits equal.
            if (((arow.word[0] ^ brow.word[0]) & 0x0000ffffffffffffull) != 0) continue;
          }
          uint64_t bw[WORK_WORDS];
          compact_load_work<L>(brow, bw);
          const uint32_t b_lead = compact_get_index(brow, compact_work_bits(L), 0);
          const bool a_first = a_lead < b_lead;
          const BeamCompactRow& leader = a_first ? arow : brow;
          const BeamCompactRow& follower = a_first ? brow : arow;
          if constexpr (R == NUM_ROUNDS) {
            uint32_t tree[OUT_TREE];
            for (unsigned i = 0; i < IN_TREE; ++i) tree[i] = compact_get_index(leader, compact_work_bits(L), i);
            for (unsigned i = 0; i < IN_TREE; ++i)
              tree[IN_TREE + i] = compact_get_index(follower, compact_work_bits(L), i);
            bool distinct = true;
            for (unsigned i = 0; i < OUT_TREE && distinct; ++i)
              for (unsigned j = i + 1; j < OUT_TREE; ++j)
                if (tree[i] == tree[j]) {
                  distinct = false;
                  break;
                }
            if (!distinct) continue;
            const uint32_t ci = dev_atomic_u32(d_cand_count[0]).fetch_add(1u);
            if (ci < cand_cap)
              for (unsigned i = 0; i < OUT_TREE; ++i) d_cand[ci].leaves[i] = tree[i];
          } else {
            uint64_t merged[WORK_WORDS];
            merge_workbits(aw, bw, mergeLen, merged);
            if constexpr (R == 4) {
              uint64_t leader_tree[4], follower_tree[4];
              compact_l3_tree_stream(leader, leader_tree);
              compact_l3_tree_stream(follower, follower_tree);
              compact_round4_mix(merged, leader_tree, follower_tree);
              const uint32_t out_bucket = (uint32_t)merged[0] & (OUT_NBUCKETS - 1u);
              const uint32_t out_slot = dev_atomic_u32(d_out_ns[out_bucket * COMPACT_COUNT_STRIDE]).fetch_add(1u);
              if (out_slot < OUT_NSLOTS) {
                const uint32_t a_source = bucket * IN_NSLOTS + a_slot;
                const uint32_t b_source = bucket * IN_NSLOTS + b_slot;
                BeamLevel4Row* level4 = reinterpret_cast<BeamLevel4Row*>(d_out);
                level4[beam_pos<4, Bmg>(out_bucket, out_slot, OUT_NBUCKETS, OUT_NSLOTS)] = {
                    merged[0] & 0x0000ffffffffffffull, {a_first ? a_source : b_source, a_first ? b_source : a_source}};
              }
            } else {
              uint32_t tree[OUT_TREE];
              for (unsigned i = 0; i < IN_TREE; ++i) tree[i] = compact_get_index(leader, compact_work_bits(L), i);
              for (unsigned i = 0; i < IN_TREE; ++i)
                tree[IN_TREE + i] = compact_get_index(follower, compact_work_bits(L), i);
              apply_mix(merged, tree, OUT_TREE, ROUND_REMLEN[R + 1]);
              const BeamCompactRow outrow = compact_make_row<R>(merged, tree);
              const uint32_t out_bucket = (uint32_t)merged[0] & (OUT_NBUCKETS - 1u);
              const uint32_t out_slot = dev_atomic_u32(d_out_ns[out_bucket * COMPACT_COUNT_STRIDE]).fetch_add(1u);
              if (out_slot < OUT_NSLOTS)
                d_out[beam_pos<R, Bmg>(out_bucket, out_slot, OUT_NBUCKETS, OUT_NSLOTS)] = outrow;
            }
          }
        }
      }
    });
  });
}

// Reconstruct a zero root's 32 leaves from the retained level-3 trees and publish distinct ones as a candidate. Fine
// reads level 3 in the fine-bucket layout; Direct (the directory rounds) reads it at the parent ids themselves.
template <bool Bmg = false, bool Fine = false, bool Direct = false>
inline void beam_final_candidate(const BeamLevel4Row& arow, const BeamLevel4Row& brow, const BeamCompactRow* d_level3,
                                 BeamCandidate* d_cand, uint32_t* d_cand_count, uint32_t cand_cap) {
  constexpr uint32_t NB3 = compact_nbuckets(3), NS3 = compact_nslots(3);
  // Level 3 in the fine-bucket layout if `Fine`. The front end folds each constant condition below, so the split
  // layout's instantiations compile as before; a position helper here changed oneAPI's inlining of this function.
  const BeamCompactRow a_leader =
      d_level3[Direct ? arow.parent[0]
               : Fine ? fine_source_pos(arow.parent[0])
                      : beam_abs_pos<3, Bmg>(arow.parent[0], NB3, NS3)];
  const BeamCompactRow b_leader =
      d_level3[Direct ? brow.parent[0]
               : Fine ? fine_source_pos(brow.parent[0])
                      : beam_abs_pos<3, Bmg>(brow.parent[0], NB3, NS3)];
  const bool a_first =
      compact_get_index(a_leader, compact_work_bits(3), 0) < compact_get_index(b_leader, compact_work_bits(3), 0);
  const uint32_t source[4] = {
      a_first ? arow.parent[0] : brow.parent[0],
      a_first ? arow.parent[1] : brow.parent[1],
      a_first ? brow.parent[0] : arow.parent[0],
      a_first ? brow.parent[1] : arow.parent[1],
  };
  uint32_t tree[NUM_LEAVES];
  for (unsigned part = 0; part < 4; ++part) {
    const BeamCompactRow row =
        d_level3[Direct ? source[part]
                 : Fine ? fine_source_pos(source[part])
                        : beam_abs_pos<3, Bmg>(source[part], NB3, NS3)];
    for (unsigned i = 0; i < 8; ++i) tree[part * 8 + i] = compact_get_index(row, compact_work_bits(3), i);
  }
  bool distinct = true;
  for (unsigned i = 0; i < NUM_LEAVES && distinct; ++i)
    for (unsigned j = i + 1; j < NUM_LEAVES; ++j)
      if (tree[i] == tree[j]) {
        distinct = false;
        break;
      }
  if (!distinct) return;
  const uint32_t ci = dev_atomic_u32(d_cand_count[0]).fetch_add(1u);
  if (ci < cand_cap)
    for (unsigned i = 0; i < NUM_LEAVES; ++i) d_cand[ci].leaves[i] = tree[i];
}

#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA) || defined(MOM_SYCL_HAS_HIP)
template <bool CompactLink = false> class BeamCompactFinalBucketKernel;
class BeamDirFinalKernel;
class BeamFineFinalKernel;
// Round 5 on SM 8.9 and SM 12.0 (DPC++), SM 7.0 (AdaptiveCpp) and the fine rounds: one 512-lane work-group per whole
// level-4 bucket reads every key once (the half-bucket groups below read each bucket twice) and chains it on all eleven
// collision bits below the bucket. Beside the 13-bit slot each entry keeps 19 of the 24 key bits the bins do not match
// (bits 29..47), so the join compares in shared memory and loads rows only for the rare prefilter matches. Round 5:
// RTX 5060 Ti 2.52 -> 1.45 ms, GTX 1080 Ti 8 -> 1 ms. Direct: the level-4 parents are level-3 row ids (the directory
// rounds); Fine: level 3 is in the fine-bucket layout. The other (DPC++) instantiation reads packed level-4 words
// (beam_l4_pack), whose entries keep key bits 24..37 beside the slot. CompactLink stores the chain link in the low 13
// bits of code[s] instead of a separate next[] array (LDS 35,078 -> 26,118 B).
template <bool Direct = false, bool Fine = false, bool CompactLink = false>
static sycl::event submit_compact_final_bucket(sycl::queue& q, const BeamLevel4Row* d_in, const uint32_t* d_in_ns,
                                               const BeamCompactRow* d_level3, BeamCandidate* d_cand,
                                               uint32_t* d_cand_count, uint32_t cand_cap) {
  constexpr unsigned L = 4, WG = 512, SLOT_BITS = 13;
  constexpr uint32_t SLOT_MASK = (1u << SLOT_BITS) - 1u;
  constexpr unsigned BUCKET_BITS = compact_bucket_bits(L), NBUCKETS = compact_nbuckets(L), NSLOTS = compact_nslots(L);
  constexpr unsigned BINS = 1u << (COLLISION_BIT_SIZE - BUCKET_BITS);
  constexpr unsigned KEY_SHIFT = 2 * COLLISION_BIT_SIZE - (32 - SLOT_BITS); // 29
  constexpr unsigned BIN_BITS = COLLISION_BIT_SIZE - BUCKET_BITS;
  constexpr bool Packed = !Direct && !Fine;
  static_assert(NSLOTS < (1u << SLOT_BITS) && KEY_SHIFT >= COLLISION_BIT_SIZE, "Prefilter entry layout");
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> bin_head(sycl::range<1>(BINS), h);
    sycl::local_accessor<uint32_t, 1> code(sycl::range<1>(NSLOTS), h);
    sycl::local_accessor<uint16_t, 1> next(sycl::range<1>(CompactLink ? 1u : NSLOTS), h);
    using Kernel = std::conditional_t<Fine, BeamFineFinalKernel,
                                      std::conditional_t<Direct, BeamDirFinalKernel,
                                                         BeamCompactFinalBucketKernel<CompactLink>>>;
    h.parallel_for<Kernel>(
        sycl::nd_range<1>(sycl::range<1>((size_t)NBUCKETS * WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned lid = (unsigned)it.get_local_id(0);
      const uint32_t bucket = (uint32_t)it.get_group(0);
      for (unsigned b = lid; b < BINS; b += WG) bin_head[b] = 0;
      sycl::group_barrier(it.get_group());
      const uint32_t count = std::min<uint32_t>(d_in_ns[bucket * COMPACT_COUNT_STRIDE], NSLOTS);
      const auto at = [=](uint32_t slot) { return beam_pos<L>(bucket, slot, NBUCKETS, NSLOTS); };
      const uint64_t* const d_words = reinterpret_cast<const uint64_t*>(d_in);
      for (unsigned s = lid; s < count; s += WG) {
        uint32_t bin, key;
        if constexpr (Packed) {
          const uint64_t word = d_words[at(s)];
          bin = (uint32_t)word & (BINS - 1u);
          key = (uint32_t)(word >> BIN_BITS) & ((1u << (BEAM_L4_KEY_BITS - BIN_BITS)) - 1u);
        } else {
          const uint64_t work = d_in[at(s)].work;
          bin = ((uint32_t)work & ((1u << COLLISION_BIT_SIZE) - 1u)) >> BUCKET_BITS;
          key = (uint32_t)(work >> KEY_SHIFT);
        }
        const uint32_t prev = slm_atomic_u32(bin_head[bin]).exchange(s + 1u);
        if constexpr (CompactLink) {
          code[s] = prev | key << SLOT_BITS;
        } else {
          code[s] = s | key << SLOT_BITS;
          next[s] = static_cast<uint16_t>(prev);
        }
      }
      sycl::group_barrier(it.get_group());
      for (unsigned s = lid; s < count; s += WG) {
        const uint32_t a_code = code[s];
        uint32_t link = CompactLink ? (a_code & SLOT_MASK) : next[s];
        while (link != 0) {
          const uint32_t b_slot = link - 1u;
          const uint32_t b_code = code[b_slot];
          link = CompactLink ? (b_code & SLOT_MASK) : next[b_slot];
          if ((a_code ^ b_code) >> SLOT_BITS) continue;
          const BeamLevel4Row arow = Packed ? beam_l4_unpack(d_words[at(s)], d_level3) : d_in[at(s)];
          const BeamLevel4Row brow = Packed ? beam_l4_unpack(d_words[at(b_slot)], d_level3) : d_in[at(b_slot)];
          if (((arow.work ^ brow.work) & 0x0000ffffffffffffull) != 0) continue;
          beam_final_candidate<false, Fine, Direct>(arow, brow, d_level3, d_cand, d_cand_count, cand_cap);
        }
      }
    });
  });
}
#endif

class BeamCompactFinalThinKernel;
class BeamCompactFinalThinWideKernel;
template <bool Wide> class BeamCompactBmgFinalThinKernel;
// Filter thin zero-XOR roots and reconstruct distinct canonical leaf trees into bounded candidates. `wide` requires
// 32-lane sub-groups, which the compiler does not choose for this round on its own: Battlemage's final round then
// takes 0.75 ms less (Arc B580 Linux, 73.18 -> 72.42 ms per profiled solve).
template <bool Bmg = false>
static sycl::event submit_compact_final_thin(sycl::queue& q, const BeamLevel4Row* d_in, const uint32_t* d_in_ns,
                                             const BeamCompactRow* d_level3, BeamCandidate* d_cand,
                                             uint32_t* d_cand_count, uint32_t cand_cap, unsigned wg,
                                             const bool wide) {
#if defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_ADAPTIVECPP)
  if (beam_whole_bucket_rounds(q.get_device()))
    return submit_compact_final_bucket(q, d_in, d_in_ns, d_level3, d_cand, d_cand_count, cand_cap);
#endif
  constexpr unsigned L = 4;
  constexpr unsigned BUCKET_BITS = compact_bucket_bits(L);
  constexpr unsigned NBUCKETS = compact_nbuckets(L);
  constexpr unsigned SUBGROUP_BITS = compact_subgroup_bits(L);
  constexpr unsigned SUBGROUPS = compact_subgroups(L);
  constexpr unsigned NSLOTS = compact_nslots(L);
  const size_t global = (size_t)NBUCKETS * SUBGROUPS * wg;
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> bin_head(sycl::range<1>(COMPACT_NRESTBINS), h);
    sycl::local_accessor<uint32_t, 1> bin_next(sycl::range<1>(COMPACT_LOCAL_CAP), h);
    sycl::local_accessor<uint32_t, 1> slot_index(sycl::range<1>(COMPACT_LOCAL_CAP), h);
    sycl::local_accessor<uint32_t, 1> local_count(sycl::range<1>(1), h);
    const auto body = [=](const sycl::nd_item<1>& it) {
      const unsigned lid = (unsigned)it.get_local_id(0);
      const unsigned lsz = (unsigned)it.get_local_range(0);
      const uint32_t group = (uint32_t)it.get_group(0);
      const uint32_t bucket = group / SUBGROUPS;
      const uint32_t half = group & (SUBGROUPS - 1u);
      if (lid == 0) local_count[0] = 0;
      for (unsigned b = lid; b < COMPACT_NRESTBINS; b += lsz) bin_head[b] = 0;
      sycl::group_barrier(it.get_group());

      uint32_t count = d_in_ns[bucket * COMPACT_COUNT_STRIDE];
      if (count > NSLOTS) count = NSLOTS;
      const BeamLevel4Row* input = d_in;
      const auto at = [=](uint32_t slot) { return beam_pos<L, Bmg>(bucket, slot, NBUCKETS, NSLOTS); };
      for (unsigned s = lid; s < count; s += lsz) {
        const uint32_t collision = (uint32_t)input[at(s)].work & ((1u << COLLISION_BIT_SIZE) - 1u);
        if (((collision >> BUCKET_BITS) & (SUBGROUPS - 1u)) != half) continue;
        const uint32_t pos = slm_atomic_u32(local_count[0]).fetch_add(1u);
        if (pos >= COMPACT_LOCAL_CAP) continue;
        const uint32_t rest = collision >> (BUCKET_BITS + SUBGROUP_BITS);
        const uint32_t prev = slm_atomic_u32(bin_head[rest]).exchange(pos + 1u);
        slot_index[pos] = s;
        bin_next[pos] = prev;
      }
      sycl::group_barrier(it.get_group());

      const uint32_t used = std::min<uint32_t>(local_count[0], COMPACT_LOCAL_CAP);
      for (unsigned pos = lid; pos < used; pos += lsz) {
        const BeamLevel4Row arow = input[at(slot_index[pos])];
        for (uint32_t link = bin_next[pos]; link != 0; link = bin_next[link - 1u]) {
          const BeamLevel4Row brow = input[at(slot_index[link - 1u])];
          if (((arow.work ^ brow.work) & 0x0000ffffffffffffull) != 0) continue;

          beam_final_candidate<Bmg>(arow, brow, d_level3, d_cand, d_cand_count, cand_cap);
        }
      }
    };
    const sycl::nd_range<1> groups{sycl::range<1>(global), sycl::range<1>(wg)};
    using Wide = std::conditional_t<Bmg, BeamCompactBmgFinalThinKernel<true>, BeamCompactFinalThinWideKernel>;
    using Narrow = std::conditional_t<Bmg, BeamCompactBmgFinalThinKernel<false>, BeamCompactFinalThinKernel>;
    if (wide)
      h.parallel_for<Wide>(groups,
                           [=](sycl::nd_item<1> it) MOM_REQD_SG(32) MOM_SYCL_KERNEL_ARGS_RESTRICT { body(it); });
    else h.parallel_for<Narrow>(groups, [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT { body(it); });
  });
}

#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
class BeamThinRound1Kernel;
template <unsigned R> class BeamFineRoundKernel;
// Rounds 1-4 on the fine-bucket layout (FINE_BUCKET_BITS in layout.inc). One work-group owns one bucket. Four lanes
// stream each row into shared memory, 16 bytes each, so a warp reads eight consecutive rows (512 bytes) per load, and
// the lane holding a row's first quarter chains it on the eight collision bits the bucket does not fix. Every lane
// then counts its row's chain predecessors and reserves that many entries of a shared pair list; after a barrier lane
// p joins pair p from shared memory, so the lanes of a warp join in the same step instead of waiting for the longest
// chain among them, and no row passes through DRAM twice. Round 4 appends to the stock level-4 layout.
// A 64-byte row spans half the shared-memory banks, so a quarter of rows r and r + 2 starts in the same bank. On SM
// 7.5 shared memory holds quarter q of slot r at quarter q ^ ((r >> 1) & 3), and the joins' row gathers spread over all
// banks (beamhash3_permuted_quarters).
// Thin: round 1 from submit_thin_seed's directory (`d_in`, `d_in_ns`) and the key.
template <unsigned R, bool Thin = false>
static sycl::event submit_fine_round(sycl::queue& q, const BeamCompactRow* d_in, const uint32_t* d_in_ns,
                                     BeamCompactRow* d_out, uint32_t* d_out_ns, const uint64_t* d_prePow = nullptr) {
  static_assert(R >= 1 && R <= 4 && (!Thin || R == 1));
  using Kernel = std::conditional_t<Thin, BeamThinRound1Kernel, BeamFineRoundKernel<R>>;
  constexpr unsigned L = R - 1, IN_TREE = compact_tree_len(L), OUT_TREE = compact_tree_len(R);
  // Loads a lane has in flight before it stores the first: at 640 lanes, a whole bucket.
  constexpr unsigned STREAM_BATCH = 4;
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<BeamCompactRow, 1> cache(sycl::range<1>(FINE_NSLOTS), h);
    sycl::local_accessor<uint32_t, 1> bin_head(sycl::range<1>(FINE_BINS), h);
    sycl::local_accessor<uint16_t, 1> bin_next(sycl::range<1>(FINE_NSLOTS), h);
    sycl::local_accessor<uint32_t, 1> pair(sycl::range<1>(FINE_PAIR_CAP), h);
    sycl::local_accessor<uint32_t, 1> pair_count(sycl::range<1>(Thin ? 2 : 1), h); // pairs, Thin: rows
    h.parallel_for<Kernel>(
        sycl::nd_range<1>(sycl::range<1>((size_t)FINE_NBUCKETS * FINE_ROUND_WG), sycl::range<1>(FINE_ROUND_WG)),
        [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned lid = (unsigned)it.get_local_id(0);
      const unsigned lsz = (unsigned)it.get_local_range(0);
      const uint32_t bucket = (uint32_t)it.get_group(0);
      if (lid == 0) pair_count[0] = 0;
      if (Thin && lid == 1) pair_count[1] = 0;
      for (unsigned b = lid; b < FINE_BINS; b += lsz) bin_head[b] = 0;
      sycl::group_barrier(it.get_group());

      // The counter keeps counting past the slots it dropped.
      const uint32_t count = Thin ? 0u : std::min<uint32_t>(d_in_ns[bucket], FINE_NSLOTS);
      // Lanes 4j .. 4j + 3 hold the 16-byte quarters of rows j, j + step, ... (whole warps, FINE_ROUND_WG): `half` is
      // the first of this lane's two words of a row.
      const unsigned half = 2u * (lid & 3u), step = lsz >> 2;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      const unsigned permute = mom::nvidia::beamhash3_permuted_quarters(mom::nvidia::ptx_target_sm(0)) ? 3u : 0u;
#else
      constexpr unsigned permute = 0; // the fine rounds run on the AdaptiveCpp worker (beamhash3_shape)
#endif
      // The first of the two shared words that hold quarter `q` of slot `r` (see above).
      const auto cached_word = [=](const uint32_t r, const unsigned q) { return 2u * (q ^ ((r >> 1) & permute)); };
      for (unsigned base = lid >> 2; base < count; base += STREAM_BATCH * step) {
        uint64_t lo[STREAM_BATCH] = {}, hi[STREAM_BATCH] = {};
#pragma unroll
        for (unsigned k = 0; k < STREAM_BATCH; ++k) {
          const unsigned r = base + k * step;
          if (r >= count) continue;
          const BeamCompactRow& row = d_in[fine_pos(bucket, r)];
          lo[k] = row.word[half];
          hi[k] = row.word[half + 1u];
        }
#pragma unroll
        for (unsigned k = 0; k < STREAM_BATCH; ++k) {
          const unsigned r = base + k * step;
          if (r >= count) continue;
          const unsigned at = cached_word(r, lid & 3u);
          cache[r].word[at] = lo[k];
          cache[r].word[at + 1u] = hi[k];
          if (half != 0) continue;
          const uint32_t bin = ((uint32_t)lo[k] >> FINE_BUCKET_BITS) & (FINE_BINS - 1u);
          bin_next[r] = static_cast<uint16_t>(slm_atomic_u32(bin_head[bin]).exchange(r + 1u));
        }
      }
      if constexpr (Thin) {
        beam_thin_rows(it, bucket, d_in, d_in_ns, d_prePow, pair, pair_count, 1u,
                       [&](const uint32_t r, const BeamCompactRow& row) {
#pragma unroll
          for (unsigned k = 0; k < 4; ++k) {
            cache[r].word[cached_word(r, k)] = row.word[2u * k];
            cache[r].word[cached_word(r, k) + 1u] = row.word[2u * k + 1u];
          }
          const uint32_t bin = ((uint32_t)row.word[0] >> FINE_BUCKET_BITS) & (FINE_BINS - 1u);
          bin_next[r] = static_cast<uint16_t>(slm_atomic_u32(bin_head[bin]).exchange(r + 1u));
        });
      }
      sycl::group_barrier(it.get_group());
      const uint32_t rows = Thin ? std::min<uint32_t>(pair_count[1], FINE_NSLOTS) : count;

      const auto cached = [&](const uint32_t slot) {
        BeamCompactRow row;
#pragma unroll
        for (unsigned q = 0; q < 4; ++q) {
          row.word[2u * q] = cache[slot].word[cached_word(slot, q)];
          row.word[2u * q + 1u] = cache[slot].word[cached_word(slot, q) + 1u];
        }
        return row;
      };
      const auto join = [&](const uint32_t a_slot, const uint32_t b_slot) {
        const BeamCompactRow arow = cached(a_slot), brow = cached(b_slot);
        uint64_t aw[WORK_WORDS], bw[WORK_WORDS], merged[WORK_WORDS];
        compact_load_work<L>(arow, aw);
        compact_load_work<L>(brow, bw);
        const bool a_first =
            compact_get_index(arow, compact_work_bits(L), 0) < compact_get_index(brow, compact_work_bits(L), 0);
        const BeamCompactRow& leader = a_first ? arow : brow;
        const BeamCompactRow& follower = a_first ? brow : arow;
        merge_workbits(aw, bw, ROUND_MERGELEN[R], merged);
        if constexpr (R == 4) {
          uint64_t leader_tree[4], follower_tree[4];
          compact_l3_tree_stream(leader, leader_tree);
          compact_l3_tree_stream(follower, follower_tree);
          compact_round4_mix(merged, leader_tree, follower_tree);
          // Level 4 keeps the 8192-bucket layout: its 16-byte rows share DRAM lines, and only a few thousand append
          // streams keep their open line cached until it is full. The final round is then the stock one.
          constexpr uint32_t NB4 = compact_nbuckets(4), NS4 = compact_nslots(4);
          const uint32_t out_bucket = (uint32_t)merged[0] & (NB4 - 1u);
          const uint32_t out_slot = dev_atomic_u32(d_out_ns[out_bucket * COMPACT_COUNT_STRIDE]).fetch_add(1u);
          if (out_slot >= NS4) return;
          const uint32_t a_source = bucket * FINE_NSLOTS + a_slot, b_source = bucket * FINE_NSLOTS + b_slot;
          reinterpret_cast<BeamLevel4Row*>(d_out)[beam_pos<4>(out_bucket, out_slot, NB4, NS4)] = {
              merged[0] & 0x0000ffffffffffffull, {a_first ? a_source : b_source, a_first ? b_source : a_source}};
        } else {
          uint32_t tree[OUT_TREE];
          for (unsigned i = 0; i < IN_TREE; ++i) tree[i] = compact_get_index(leader, compact_work_bits(L), i);
          for (unsigned i = 0; i < IN_TREE; ++i)
            tree[IN_TREE + i] = compact_get_index(follower, compact_work_bits(L), i);
          apply_mix(merged, tree, OUT_TREE, ROUND_REMLEN[R + 1]);
          const BeamCompactRow outrow = compact_make_row<R>(merged, tree);
          const uint32_t out_bucket = (uint32_t)merged[0] & (FINE_NBUCKETS - 1u);
          const uint32_t out_slot = dev_atomic_u32(d_out_ns[out_bucket]).fetch_add(1u);
          if (out_slot < FINE_NSLOTS) d_out[fine_pos(out_bucket, out_slot)] = outrow;
        }
      };
      // Entries pack both slots (under 2^16); `pair_count` may pass the list, whose excess pairs are dropped.
      for (unsigned a = lid; a < rows; a += lsz) {
        uint32_t links = 0;
        for (uint32_t link = bin_next[a]; link != 0; link = bin_next[link - 1u]) ++links;
        if (links == 0) continue;
        uint32_t p = slm_atomic_u32(pair_count[0]).fetch_add(links);
        for (uint32_t link = bin_next[a]; link != 0 && p < FINE_PAIR_CAP; link = bin_next[link - 1u])
          pair[p++] = a | (link - 1u) << 16;
      }
      sycl::group_barrier(it.get_group());
      const uint32_t pairs = std::min<uint32_t>(pair_count[0], FINE_PAIR_CAP);
      for (unsigned p = lid; p < pairs; p += lsz) join(pair[p] & 0xffffu, pair[p] >> 16);
    });
  });
}
#endif
#endif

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
// logical (bucket * slots + slot); other backends keep bucket-major arenas.
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
constexpr unsigned BEAM_TILE_ROWS[5] = {64, 64, 64, 128, 64};
#else
constexpr unsigned BEAM_TILE_ROWS[5] = {0, 0, 0, 0, 0};
#endif
static_assert(BEAM_TILE_ROWS[0] == 0 ||
              (COMPACT_EARLY_NSLOTS % BEAM_TILE_ROWS[0] == 0 && COMPACT_EARLY_NSLOTS % BEAM_TILE_ROWS[1] == 0 &&
               COMPACT_EARLY_NSLOTS % BEAM_TILE_ROWS[2] == 0 && COMPACT_LATE_NSLOTS % BEAM_TILE_ROWS[3] == 0 &&
               COMPACT_LATE_NSLOTS % BEAM_TILE_ROWS[4] == 0));
// Physical row of a logical (bucket, slot) of level L in a compact arena of `nbuckets` buckets of `nslots` rows.
template <unsigned L> inline size_t beam_pos(uint32_t bucket, uint32_t slot, uint32_t nbuckets, uint32_t nslots) {
  constexpr unsigned T = BEAM_TILE_ROWS[L];
  if constexpr (T != 0) return ((size_t)(slot / T) * nbuckets + bucket) * T + slot % T;
  else return (size_t)bucket * nslots + slot;
}
template <unsigned L> inline size_t beam_abs_pos(uint32_t source, uint32_t nbuckets, uint32_t nslots) {
  return beam_pos<L>(source / nslots, source % nslots, nbuckets, nslots);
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
// Generate and scatter compact leaf rows for the supported GPU pipeline. VectorFlush stores each staged row from four
// lanes as 16-byte vectors (always on NVPTX; the host selects it for AMD HIP).
template <bool VectorFlush = false>
static sycl::event submit_compact_seed(sycl::queue& q, const uint64_t* d_prePow, BeamCompactRow* d_out,
                                       uint32_t* d_out_ns, unsigned wg) {
  const size_t global = ((size_t)NUM_ENTRIES + wg - 1) / wg * wg;
  return q.submit([&](sycl::handler& h) {
    constexpr uint32_t SENTINEL = 0xffffffffu;
    constexpr unsigned ROW_U32 = sizeof(BeamCompactRow) / sizeof(uint32_t);
    sycl::local_accessor<uint32_t, 1> stage(sycl::range<1>((size_t)wg * ROW_U32), h);
    sycl::local_accessor<uint32_t, 1> destination(sycl::range<1>(wg), h);
    // Xe2 otherwise emits this seed as SIMD32. SIMD16 cuts its generated instruction count from
    // 1,096 to 651 and raised B580 solve-loop throughput from 85 to 86-87 iterations per 10 seconds.
    // The macro leaves NVPTX, AdaptiveCpp/HIP and portable OpenCL at their native subgroup width.
    h.parallel_for<BeamCompactSeedKernel<VectorFlush>>(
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
        const uint32_t bucket = w0.lo & (compact_nbuckets(0) - 1u);
#else
        uint64_t prePow[4];
        for (unsigned i = 0; i < 4; ++i) prePow[i] = d_prePow[i];
        uint64_t work[WORK_WORDS];
        make_leaf(prePow, index, work);
        uint32_t tree[1] = {index};
        apply_mix(work, tree, 1, ROUND_REMLEN[1]);
        const BeamCompactRow row = compact_make_row<0>(work, tree);
        const uint32_t bucket = (uint32_t)work[0] & (compact_nbuckets(0) - 1u);
#endif
        const uint32_t slot = dev_atomic_u32(d_out_ns[bucket * COMPACT_COUNT_STRIDE]).fetch_add(1u);
        if (slot < compact_nslots(0)) {
#if !defined(MOM_BEAMHASH3_INTEL_PAIR32)
          const uint32_t* src = reinterpret_cast<const uint32_t*>(&row);
          for (unsigned k = 0; k < ROW_U32; ++k) stage[(size_t)lid * ROW_U32 + k] = src[k];
#endif
          destination[lid] = (uint32_t)beam_pos<0>(bucket, slot, compact_nbuckets(0), compact_nslots(0));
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
class BeamCompactBucketRound4Kernel;
// Round 4 on SM 12.0: one 1024-lane work-group joins a whole level-3 bucket. Round 4 reads four times the bytes it
// writes, and here every lane owns fixed slots: the group needs no slot list and no reservation, reads each row's
// collision key once (the partitioned kernel scans every bucket once per partition) and chains rows on all eleven
// collision bits below the bucket. RTX 5060 Ti, round 4 alone: 8.45 ms partitioned, 12.9 / 10.2 / 8.0 / 7.7 ms in
// this form with 256 / 512 / 768 / 1024 lanes, so the group is as large as a CUDA block allows. Rounds 1-3 write
// whole 64-byte rows and measured slower in this form at every size from 128 to 1024 lanes.
static sycl::event submit_compact_round4_bucket(sycl::queue& q, const BeamCompactRow* d_in, const uint32_t* d_in_ns,
                                                BeamLevel4Row* d_out, uint32_t* d_out_ns) {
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
          if (s < count) beam_fetch_second_sector(d_in[at(s)]);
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
        const uint32_t a_source = bucket * IN_NSLOTS + a_slot, b_source = bucket * IN_NSLOTS + b_slot;
        d_out[beam_pos<4>(out_bucket, out_slot, OUT_NBUCKETS, OUT_NSLOTS)] = {
            merged[0] & 0x0000ffffffffffffull, {a_first ? a_source : b_source, a_first ? b_source : a_source}};
      }
    });
  });
}
#endif

template <unsigned R, bool PairPartitions = false, bool Grouped = false> class BeamCompactRoundKernel;
template <unsigned R, bool PairPartitions = false, bool Grouped = false>
// Join compact collisions, carrying packed trees through level three and thin parents at level four.
static sycl::event submit_compact_round(sycl::queue& q, const BeamCompactRow* d_in, const uint32_t* d_in_ns,
                                        BeamCompactRow* d_out, uint32_t* d_out_ns, BeamCandidate* d_cand,
                                        uint32_t* d_cand_count, uint32_t cand_cap, unsigned wg) {
#if defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_ADAPTIVECPP)
  // On SM 12.0, one reservation per subgroup reduces local atomic contention on Linux and Windows, and round 4
  // joins whole buckets.
  if constexpr (!Grouped && !PairPartitions) {
    if (mom::nvidia::compute_capability(q.get_device()) == 120) {
      if constexpr (R == 4)
        return submit_compact_round4_bucket(q, d_in, d_in_ns, reinterpret_cast<BeamLevel4Row*>(d_out), d_out_ns);
      else
        return submit_compact_round<R, false, true>(q, d_in, d_in_ns, d_out, d_out_ns, d_cand, d_cand_count, cand_cap,
                                                    wg);
    }
  }
#endif
  static_assert(R >= 1 && R <= NUM_ROUNDS);
  static_assert(!PairPartitions || R <= 4);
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
    h.parallel_for<BeamCompactRoundKernel<R, PairPartitions, Grouped>>(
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
      const auto at = [=](uint32_t slot) { return beam_pos<L>(bucket, slot, IN_NBUCKETS, IN_NSLOTS); };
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
        // SM 12.0: each lane walks two positions' chains together, so the row loads and output reservations of both
        // are in flight at once. The joins are latency-bound: at 118 registers (two work-groups per SM instead of
        // three) rounds 1-3 still drop 12.83 -> 12.54 ms each on the RTX 5060 Ti.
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
                d_out[beam_pos<R>(out_bucket[k], out_slot[k], OUT_NBUCKETS, OUT_NSLOTS)] = outrow[k];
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
                level4[beam_pos<4>(out_bucket, out_slot, OUT_NBUCKETS, OUT_NSLOTS)] = {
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
              if (out_slot < OUT_NSLOTS) d_out[beam_pos<R>(out_bucket, out_slot, OUT_NBUCKETS, OUT_NSLOTS)] = outrow;
            }
          }
        }
      }
    });
  });
}

// Reconstruct a zero root's 32 leaves from the retained level-3 trees and publish distinct ones as a candidate.
inline void beam_final_candidate(const BeamLevel4Row& arow, const BeamLevel4Row& brow, const BeamCompactRow* d_level3,
                                 BeamCandidate* d_cand, uint32_t* d_cand_count, uint32_t cand_cap) {
  constexpr uint32_t NB3 = compact_nbuckets(3), NS3 = compact_nslots(3);
  const BeamCompactRow a_leader = d_level3[beam_abs_pos<3>(arow.parent[0], NB3, NS3)];
  const BeamCompactRow b_leader = d_level3[beam_abs_pos<3>(brow.parent[0], NB3, NS3)];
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
    const BeamCompactRow row = d_level3[beam_abs_pos<3>(source[part], NB3, NS3)];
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

#if defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_ADAPTIVECPP)
class BeamCompactFinalBucketKernel;
// Round 5 on SM 12.0: one 512-lane work-group per whole level-4 bucket reads every key once (the half-bucket groups
// below read each bucket twice) and chains it on all eleven collision bits below the bucket. Beside the 13-bit slot
// each entry keeps 19 of the 24 key bits the bins do not match (bits 29..47), so the join compares in shared memory
// and loads rows only for the rare prefilter matches. RTX 5060 Ti round 5: 2.52 -> 1.45 ms.
static sycl::event submit_compact_final_bucket(sycl::queue& q, const BeamLevel4Row* d_in, const uint32_t* d_in_ns,
                                               const BeamCompactRow* d_level3, BeamCandidate* d_cand,
                                               uint32_t* d_cand_count, uint32_t cand_cap) {
  constexpr unsigned L = 4, WG = 512, SLOT_BITS = 13;
  constexpr unsigned BUCKET_BITS = compact_bucket_bits(L), NBUCKETS = compact_nbuckets(L), NSLOTS = compact_nslots(L);
  constexpr unsigned BINS = 1u << (COLLISION_BIT_SIZE - BUCKET_BITS);
  constexpr unsigned KEY_SHIFT = 2 * COLLISION_BIT_SIZE - (32 - SLOT_BITS); // 29
  static_assert(NSLOTS <= (1u << SLOT_BITS) && KEY_SHIFT >= COLLISION_BIT_SIZE, "Prefilter entry layout");
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> bin_head(sycl::range<1>(BINS), h);
    sycl::local_accessor<uint32_t, 1> code(sycl::range<1>(NSLOTS), h);
    sycl::local_accessor<uint16_t, 1> next(sycl::range<1>(NSLOTS), h);
    h.parallel_for<BeamCompactFinalBucketKernel>(
        sycl::nd_range<1>(sycl::range<1>((size_t)NBUCKETS * WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned lid = (unsigned)it.get_local_id(0);
      const uint32_t bucket = (uint32_t)it.get_group(0);
      for (unsigned b = lid; b < BINS; b += WG) bin_head[b] = 0;
      sycl::group_barrier(it.get_group());
      const uint32_t count = std::min<uint32_t>(d_in_ns[bucket * COMPACT_COUNT_STRIDE], NSLOTS);
      const auto at = [=](uint32_t slot) { return beam_pos<L>(bucket, slot, NBUCKETS, NSLOTS); };
      for (unsigned s = lid; s < count; s += WG) {
        const uint64_t work = d_in[at(s)].work;
        const uint32_t bin = ((uint32_t)work & ((1u << COLLISION_BIT_SIZE) - 1u)) >> BUCKET_BITS;
        code[s] = s | (uint32_t)(work >> KEY_SHIFT) << SLOT_BITS;
        next[s] = static_cast<uint16_t>(slm_atomic_u32(bin_head[bin]).exchange(s + 1u));
      }
      sycl::group_barrier(it.get_group());
      for (unsigned s = lid; s < count; s += WG) {
        const uint32_t a_code = code[s];
        for (uint32_t link = next[s]; link != 0; link = next[link - 1u]) {
          if ((a_code ^ code[link - 1u]) >> SLOT_BITS) continue;
          const BeamLevel4Row arow = d_in[at(s)], brow = d_in[at(link - 1u)];
          if (((arow.work ^ brow.work) & 0x0000ffffffffffffull) != 0) continue;
          beam_final_candidate(arow, brow, d_level3, d_cand, d_cand_count, cand_cap);
        }
      }
    });
  });
}
#endif

class BeamCompactFinalThinKernel;
class BeamCompactFinalThinWideKernel;
// Filter thin zero-XOR roots and reconstruct distinct canonical leaf trees into bounded candidates. `wide` requires
// 32-lane sub-groups, which the compiler does not choose for this round on its own: Battlemage's final round then
// takes 0.75 ms less (Arc B580 Linux, 73.18 -> 72.42 ms per profiled solve).
static sycl::event submit_compact_final_thin(sycl::queue& q, const BeamLevel4Row* d_in, const uint32_t* d_in_ns,
                                             const BeamCompactRow* d_level3, BeamCandidate* d_cand,
                                             uint32_t* d_cand_count, uint32_t cand_cap, unsigned wg,
                                             const bool wide) {
#if defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_ADAPTIVECPP)
  if (mom::nvidia::compute_capability(q.get_device()) == 120)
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
      const auto at = [=](uint32_t slot) { return beam_pos<L>(bucket, slot, NBUCKETS, NSLOTS); };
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

          beam_final_candidate(arow, brow, d_level3, d_cand, d_cand_count, cand_cap);
        }
      }
    };
    const sycl::nd_range<1> groups{sycl::range<1>(global), sycl::range<1>(wg)};
    if (wide)
      h.parallel_for<BeamCompactFinalThinWideKernel>(
          groups, [=](sycl::nd_item<1> it) MOM_REQD_SG(32) MOM_SYCL_KERNEL_ARGS_RESTRICT { body(it); });
    else
      h.parallel_for<BeamCompactFinalThinKernel>(groups,
                                                 [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT { body(it); });
  });
}
#endif

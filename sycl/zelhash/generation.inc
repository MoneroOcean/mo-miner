template <bool NAIVE_TWIST> class ZelHashGenTestKernel;

template <bool NAIVE_TWIST>
// Generate reference or subgroup-scan rows over a bounded prefix for cross-path/oracle comparison.
static sycl::event submit_gen_test(sycl::queue& q, const uint64_t* d_base_h, const uint8_t* d_base_pending,
                                   uint8_t* d_rows /* EQUIHASH_TEST_ROWS * HASH_LENGTH */
) {
  if constexpr (NAIVE_TWIST) {
    constexpr unsigned WG = 64;
    const size_t global = (EQUIHASH_TEST_ROWS + WG - 1) / WG * WG;
    return q.submit([&](sycl::handler& h) {
      h.parallel_for<ZelHashGenTestKernel<true>>(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
                                                 [=](sycl::nd_item<1> it) {
        const uint32_t e = (uint32_t)it.get_global_id(0);
        if (e >= EQUIHASH_TEST_ROWS) return;
        uint64_t base_h[8];
        for (unsigned i = 0; i < 8; ++i) base_h[i] = d_base_h[i];
        uint8_t pending[12];
        for (unsigned i = 0; i < 12; ++i) pending[i] = d_base_pending[i];
        uint8_t row[HASH_LENGTH];
        entry_row_naive(base_h, pending, e, row);
        for (unsigned i = 0; i < HASH_LENGTH; ++i) d_rows[(size_t)e * HASH_LENGTH + i] = row[i];
      });
    });
  } else {
    // Optimized: one sub-group of 16 lanes per 16-aligned block. Each lane g2 computes its own stock
    // hash; inclusive_scan_over_group (lane-wise u32 add) gives the twist prefix-sum for every entry
    // in the block in one pass. EQUIHASH_TEST_ROWS entries span EQUIHASH_TEST_ROWS/4 hash indices, but
    // each hash index e/4 belongs to a 16-block; we run one work-group of 16 per block touched.
    // The largest hash index we need is (EQUIHASH_TEST_ROWS-1)/4; round up to whole 16-blocks.
    constexpr unsigned MAX_HASH_IDX = (EQUIHASH_TEST_ROWS - 1) / INDICES_PER_HASH; // inclusive
    constexpr unsigned NUM_BLOCKS = (MAX_HASH_IDX / 16) + 1;
    constexpr unsigned SG = 16;
    const size_t global = (size_t)NUM_BLOCKS * SG;
    return q.submit([&](sycl::handler& h) {
      h.parallel_for<ZelHashGenTestKernel<false>>(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(SG)),
                                                  [=](sycl::nd_item<1> it) MOM_REQD_SG_16 {
#if defined(MOM_SYCL_PORTABLE_OPENCL)
        const unsigned lane = (unsigned)it.get_local_id(0);
#else
        const sycl::sub_group sg = it.get_sub_group();
        const unsigned lane = sg.get_local_linear_id(); // 0..15 within the block
#endif
        const uint32_t block = (uint32_t)it.get_group(0); // which 16-aligned hash-index block
        const uint32_t hash_idx = block * 16u + lane;     // this lane's hash index g

        uint64_t base_h[8];
        for (unsigned i = 0; i < 8; ++i) base_h[i] = d_base_h[i];
        uint8_t pending[12];
        for (unsigned i = 0; i < 12; ++i) pending[i] = d_base_pending[i];

        // This lane's own stock hash (16 u32 lanes), then an inclusive prefix-sum across the 16 lanes.
        uint32_t mine[16];
        stock_hash_words(base_h, pending, hash_idx, mine);
        uint32_t acc[16];
        for (unsigned i = 0; i < 16; ++i) {
#if defined(MOM_SYCL_PORTABLE_OPENCL)
          // Portable OpenCL may split this 16-item work-group into smaller sub-groups (the
          // pocl CPU runtime uses eight lanes under QEMU). The ZelHash twist is defined over
          // the whole 16-hash block, so use the work-group collective in the portable image.
          acc[i] = sycl::inclusive_scan_over_group(it.get_group(), mine[i], sycl::plus<uint32_t>());
#else
          acc[i] = sycl::inclusive_scan_over_group(sg, mine[i], sycl::plus<uint32_t>());
#endif
        }

        // acc now holds the twist accumulator for hash index `hash_idx` (sum over its 16-block prefix
        // up to and including this lane). Mask bytes 15/31/47/63, then emit the 4 sub-element rows for
        // the (up to) 4 entry indices e = hash_idx*4 + s that fall inside EQUIHASH_TEST_ROWS.
        maskTwist(acc);
        for (unsigned s = 0; s < INDICES_PER_HASH; ++s) {
          const uint32_t e = hash_idx * INDICES_PER_HASH + s;
          if (e >= EQUIHASH_TEST_ROWS) continue;
          uint8_t row[HASH_LENGTH];
          expandRow25(acc + s * (SUB_ELEMENT_BYTES / 4), row);
          for (unsigned i = 0; i < HASH_LENGTH; ++i) d_rows[(size_t)e * HASH_LENGTH + i] = row[i];
        }
      });
    });
  }
}

// =========================================================================================== Solver kernels: gen-fill
// (round-0 bucketing) + collision rounds + candidate collection.
// ===========================================================================================
//
// A level-L slot lives at level[L] + ((bucket * slot_capacity + slot) * level_u32(L, gpu_compact)). At L>=1, w0 carries
// active_low plus the parent bucket. Parent slots are reconstructed from that bucket after the final filter. Level 0
// has no parent metadata; its dense record carries the leaf index. nslots[L*NBUCKETS + bucket] counts occupancy.

using dev_atomic_u32 = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                        sycl::access::address_space::global_space>;
using slm_atomic_u32 = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                        sycl::access::address_space::local_space>;

// Preserve the 16-lane twist prefix sum across supported subgroup implementations.
inline uint32_t zelhash_scan16(const sycl::sub_group& sg, uint32_t x) {
#if defined(__NVPTX__)
  // SYCL's generic segmented scan expands into a much larger NVPTX shuffle network. ZelHash always
  // resets at a 16-hash boundary, so use PTX's native 16-lane clamp and let one warp carry two
  // independent prefixes. This is the CUDA analogue of Intel's native 16-wide sub-group scan.
  const unsigned lane = sg.get_local_linear_id() & 15u;
  uint32_t prior;
  asm volatile("shfl.sync.up.b32 %0, %1, 1, 0x1000, 0xffffffff;" : "=r"(prior) : "r"(x));
  if (lane >= 1u) x += prior;
  asm volatile("shfl.sync.up.b32 %0, %1, 2, 0x1000, 0xffffffff;" : "=r"(prior) : "r"(x));
  if (lane >= 2u) x += prior;
  asm volatile("shfl.sync.up.b32 %0, %1, 4, 0x1000, 0xffffffff;" : "=r"(prior) : "r"(x));
  if (lane >= 4u) x += prior;
  asm volatile("shfl.sync.up.b32 %0, %1, 8, 0x1000, 0xffffffff;" : "=r"(prior) : "r"(x));
  if (lane >= 8u) x += prior;
  return x;
#elif defined(MOM_SYCL_HAS_HIP) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // AMD wavefronts and NVIDIA warps are wider than each independent 16-hash ZelHash prefix. Use four
  // subgroup selects with an explicit 16-lane boundary so a 256-thread work-group can keep whole
  // wavefronts or warps occupied instead of launching one half-filled work-group per hash block.
  const unsigned lane = (unsigned)sg.get_local_linear_id();
  const unsigned team_lane = lane & 15u;
  for (unsigned delta = 1u; delta <= 8u; delta <<= 1u) {
    const unsigned source = team_lane >= delta ? lane - delta : lane;
    const uint32_t prior = mom_select_from_group(sg, x, source);
    if (team_lane >= delta) x += prior;
  }
  return x;
#else
  return sycl::inclusive_scan_over_group(sg, x, sycl::plus<uint32_t>());
#endif
}

#if defined(__NVPTX__) || (defined(MOM_SYCL_ADAPTIVECPP_CUDA) && defined(__acpp_if_target_sscp))
// Issue all sixteen independent shuffles before consuming them. The clamp splits each warp into two teams.
template <unsigned Delta>
[[gnu::always_inline]] inline void zelhash_scan_step(unsigned lane, const uint32_t src[16], uint32_t dst[16]) {
  uint32_t prior[16];
#if defined(__NVPTX__)
#pragma unroll
  for (unsigned i = 0; i < 16; ++i)
    asm volatile("shfl.sync.up.b32 %0, %1, %2, 0x1000, 0xffffffff;" : "=r"(prior[i]) : "r"(src[i]), "n"(Delta));
#else
  __acpp_if_target_sscp(
      _Pragma("unroll")
      for (unsigned i = 0; i < 16; ++i)
        asm volatile("shfl.sync.up.b32 %0, %1, %2, 0x1000, 0xffffffff;" : "=r"(prior[i]) : "r"(src[i]), "n"(Delta));)
#endif
#if defined(__NVPTX__)
  if constexpr (Delta != 1) {
#pragma unroll
    for (unsigned i = 0; i < 16; ++i)
      if (lane >= Delta) dst[i] += prior[i];
    return;
  }
#endif
#pragma unroll
  for (unsigned i = 0; i < 16; ++i) dst[i] = src[i] + (lane >= Delta ? prior[i] : 0u);
}

inline void zelhash_scan16_words(const sycl::sub_group& sg, const uint32_t mine[16], uint32_t acc[16]) {
  const unsigned lane = sg.get_local_linear_id() & 15u;
  zelhash_scan_step<1>(lane, mine, acc);
  zelhash_scan_step<2>(lane, acc, acc);
  zelhash_scan_step<4>(lane, acc, acc);
  zelhash_scan_step<8>(lane, acc, acc);
}
#endif

// ---- Gen-fill: produce all 2^26 entries and scatter each into its round-0 bucket. One sub-group of
// 16 lanes per 16-aligned hash-index block (the validated generation scan), then each lane emits its 4
// sub-element entries. field_bucket() maps field-0 to the physical bucket; the recovery index is
// packed into each common record or written to CUDA's separate cold stream.
template <bool GPU_COMPACT, bool TAIL_HASH = false> class ZelHashGenFillKernelT;
#if defined(MOM_ZELHASH_INTEL_LARGE_GRF)
template <bool GPU_COMPACT> class ZelHashGenFillLargeGrfKernelT;
#endif
template <bool GPU_COMPACT, bool LARGE_GRF = false, bool TAIL_HASH = false>
// Generate the full twisted leaf space and scatter only bounded bucket reservations. TAIL_HASH (AdaptiveCpp CUDA,
// zelhash_tail_hash_gen_fill) hashes with the Equihash family's 64-bit tail function and slices the fields with
// shifts: the indexed BLAKE2b loop and the byte-row expansion keep a 112-byte local-memory frame on SM 6.1-7.5.
static sycl::event submit_gen_fill_impl(sycl::queue& q, const uint64_t* d_base_h, const uint8_t* d_base_pending,
                                        uint32_t* d_level0, uint32_t* d_l0_index, uint32_t* d_nslots,
                                        unsigned slot_capacity) {
  constexpr uint32_t NUM_HASHES = (uint32_t)(NUM_ENTRIES / INDICES_PER_HASH); // 2^24
#if defined(MOM_SYCL_HAS_HIP)
  constexpr unsigned WG = 256u;
#elif defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // The CUDA-selected template uses full blocks for occupancy; Intel launches the false template
  // with its measured 16-wide work-group. AdaptiveCpp CUDA's 16-lane groups half-filled each warp and an SM
  // held at most 32 of them: GTX 1080 Ti generation 52 -> 34 ms per solve with 256 lanes.
  constexpr unsigned WG = GPU_COMPACT ? 256u : 16u;
#else
  constexpr unsigned WG = 16u;
#endif
  const size_t global = NUM_HASHES;
  // The 76-byte Blake base is identical for every work-item. Capture it as plain kernel arguments
  // so all SYCL backends can use their constant/uniform path instead of issuing the same USM loads
  // from every lane. This is a small, measured cross-vendor win and keeps the generator common.
  BaseState base_capture{};
  std::memcpy(base_capture.h, d_base_h, sizeof(base_capture.h));
  std::memcpy(base_capture.pending, d_base_pending, sizeof(base_capture.pending));
  return q.submit([&](sycl::handler& h) {
    const auto kernel = [=](sycl::nd_item<1> it) MOM_REQD_SG_16 MOM_SYCL_KERNEL_ARGS_RESTRICT {
#if !defined(MOM_SYCL_PORTABLE_OPENCL)
      const sycl::sub_group sg = it.get_sub_group();
#endif
      const uint32_t hash_idx = (uint32_t)it.get_global_linear_id();

      // Pair-form base state + the two non-zero message words (block = pending[0..11] || htole32(g)).
      // These are loop-invariant across the 16-block; only g (m1.hi) varies per lane.
      B2bPair base_hp[8];
      for (unsigned i = 0; i < 8; ++i)
        base_hp[i] = B2bPair{(uint32_t)(base_capture.h[i] & 0xffffffffull), (uint32_t)(base_capture.h[i] >> 32)};
      const B2bPair m0{load32_le_dev(base_capture.pending + 0), load32_le_dev(base_capture.pending + 4)};
      const B2bPair m1{load32_le_dev(base_capture.pending + 8), 0u};
      // m1.hi = g is set inside stock_hash_words_pair.

      uint32_t mine[16];
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      if constexpr (TAIL_HASH) {
        // ZelHash's 144-byte message ends in the same 16-byte tail form as Equihash's (Spec is unused there).
        uint64_t digest[8];
        mom_equihash::hash_words_from_tail<void>(base_capture.h, (uint64_t)m0.lo | ((uint64_t)m0.hi << 32), m1.lo,
                                                 hash_idx, digest);
        for (unsigned w = 0; w < 8; ++w) {
          mine[2 * w] = (uint32_t)digest[w];
          mine[2 * w + 1] = (uint32_t)(digest[w] >> 32);
        }
      } else
#endif
        stock_hash_words_pair(base_hp, m0, m1, hash_idx, mine);
      uint32_t acc[16];
#if defined(__NVPTX__)
      zelhash_scan16_words(sg, mine, acc);
#elif defined(MOM_SYCL_PORTABLE_OPENCL)
      // Unlike the tuned GPU images, a portable OpenCL device is not required to expose 16-lane sub-groups. WG is
      // exactly 16 here, making the work-group scan both portable and equivalent to ZelHash's required 16-hash prefix.
      for (unsigned i = 0; i < 16; ++i)
        acc[i] = sycl::inclusive_scan_over_group(it.get_group(), mine[i], sycl::plus<uint32_t>());
#else
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && defined(__acpp_if_target_sscp)
      if (WG % 32u == 0 && mom::nvidia::ptx_target_sm(60) != 0) {
        zelhash_scan16_words(sg, mine, acc);
      } else
#endif
      for (unsigned i = 0; i < 16; ++i) acc[i] = zelhash_scan16(sg, mine[i]);
#endif
      maskTwist(acc);

#if defined(MOM_EQ_FORWARD_MAP)
      uint32_t l0_forward[INDICES_PER_HASH] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
#endif
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
      if constexpr (TAIL_HASH) {
        // The same scatter as the loop below, unrolled so acc and l0_forward stay in registers (AdaptiveCpp keeps
        // the loop of this larger kernel and moves both arrays to local memory otherwise).
#pragma unroll
        for (unsigned s = 0; s < INDICES_PER_HASH; ++s) {
          uint32_t f[NLEVELS];
          words_to_fields_25(acc + s * (SUB_ELEMENT_BYTES / 4), f);
          const uint32_t bucket = field_bucket(f[0]);
          const uint32_t slot = dev_atomic_u32(d_nslots[bucket]).fetch_add(1u);
          l0_forward[s] = slot < slot_capacity ? (bucket << 14) | slot : 0xffffffffu;
          if (slot < slot_capacity)
            dense_l0_store_compact(d_level0 + cuda_record_pos(bucket, slot) * level_u32(0, true), f,
                                   hash_idx * INDICES_PER_HASH + s);
        }
        store_aligned_u32x4(d_l0_index + (size_t)hash_idx * INDICES_PER_HASH, l0_forward[0], l0_forward[1],
                            l0_forward[2], l0_forward[3]);
        return;
      }
#endif
      for (unsigned s = 0; s < INDICES_PER_HASH; ++s) {
        const uint32_t e = hash_idx * INDICES_PER_HASH + s;
        const unsigned base_word = s * (SUB_ELEMENT_BYTES / 4);
        uint32_t f[NLEVELS];
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
        // AdaptiveCpp lowers this byte expansion faster than its fixed shift network. DPC++/NVPTX
        // instead uses the direct four-word slicer below; all later solver stages remain common.
        uint8_t row[HASH_LENGTH];
        expandRow25(acc + base_word, row);
        row_to_fields(row, f);
#else
        words_to_fields_25(acc + base_word, f);
#endif

        const uint32_t bucket = field_bucket(f[0]);
        const uint32_t slot = dev_atomic_u32(d_nslots[bucket]).fetch_add(1u);
#if defined(MOM_EQ_FORWARD_MAP)
        if constexpr (GPU_COMPACT) l0_forward[s] = slot < slot_capacity ? (bucket << 14) | slot : 0xffffffffu;
#endif
        if (slot >= slot_capacity) continue; // drop on overflow
        size_t pos = (size_t)bucket * slot_capacity + slot;
#if defined(MOM_ZELHASH_CUDA_TILES)
        if constexpr (GPU_COMPACT) pos = cuda_record_pos(bucket, slot);
#endif
        uint32_t* rec = d_level0 + pos * level_u32(0, GPU_COMPACT);
#if defined(MOM_EQ_ALIGNED_GPU_RECORDS)
        if constexpr (GPU_COMPACT) {
          dense_l0_store_compact(rec, f, e);
#if !defined(MOM_EQ_FORWARD_MAP)
          d_l0_index[pos] = e;
#endif
        } else
#endif
        {
          dense_l0_store(rec, f, e);
        }
      }
#if defined(MOM_EQ_FORWARD_MAP)
      if constexpr (GPU_COMPACT)
        store_aligned_u32x4(d_l0_index + (size_t)hash_idx * INDICES_PER_HASH, l0_forward[0], l0_forward[1],
                            l0_forward[2], l0_forward[3]);
#endif
    };
#if defined(MOM_ZELHASH_INTEL_LARGE_GRF)
    if constexpr (LARGE_GRF)
      h.parallel_for<ZelHashGenFillLargeGrfKernelT<GPU_COMPACT>>(
          sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
          sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>}, kernel);
    else
#endif
      h.parallel_for<ZelHashGenFillKernelT<GPU_COMPACT, TAIL_HASH>>(
          sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)), kernel);
  });
}

#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
// The tail-hash gen-fill on the AdaptiveCpp CUDA worker's NVIDIA range below SM 8.0 (an unknown SM 0 included, as in
// worker selection; both specializations are exact everywhere): V100 ZelHash 43.17 -> 47.80 Sol/s.
static bool zelhash_tail_hash_gen_fill(const sycl::device& device) {
  return mom::nvidia::compute_capability(device) < 80;
}
#endif

template <bool GPU_COMPACT = false>
// Select the generation specialization matching the backend record layout.
static sycl::event submit_gen_fill(sycl::queue& q, const uint64_t* d_base_h, const uint8_t* d_base_pending,
                                   uint32_t* d_level0, uint32_t* d_l0_index, uint32_t* d_nslots,
                                   unsigned slot_capacity) {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  if constexpr (GPU_COMPACT)
    if (zelhash_tail_hash_gen_fill(q.get_device()))
      return submit_gen_fill_impl<true, false, true>(q, d_base_h, d_base_pending, d_level0, d_l0_index, d_nslots,
                                                     slot_capacity);
#endif
#if defined(MOM_ZELHASH_INTEL_LARGE_GRF)
  // Large GRF avoided measured generator spills on width8; keep other devices on the default.
  if (sycl_is_level_zero_gpu(q.get_device()) && mom_intel_eu_simd_width(q.get_device()) == 8)
    return submit_gen_fill_impl<GPU_COMPACT, true>(q, d_base_h, d_base_pending, d_level0, d_l0_index, d_nslots,
                                                   slot_capacity);
#endif
  return submit_gen_fill_impl<GPU_COMPACT>(q, d_base_h, d_base_pending, d_level0, d_l0_index, d_nslots, slot_capacity);
}

// ---- Collision round R: read level R, collide field R across (bucket, RESTBITS) pairs, XOR the carried fields ->
// write level R+1. One work-group per bucket; SLM rest-bin table indexes by the low RESTBITS of field R. For each
// colliding pair we XOR fields R+1..4, write a survivor at level R+1, map its new active field through field_bucket(),
// and retain its parent bucket for recovery. The final round does not materialize level 4: only pairs whose last field
// XORs to zero can be solutions, so it records their two level-3 nodes directly for the rare recovery pass.

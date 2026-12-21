struct EqCandidateRef {
  uint32_t bucket, slot_a, slot_b;
};
struct EqCandidate {
  uint32_t leaves[1u << K];
};
template <unsigned R, bool GPU_COMPACT> class ZelHashRoundKernel;
template <unsigned R, bool GPU_COMPACT> class ZelHashSplitRoundKernel;
class ZelHashCudaTiledRound0Kernel;
template <unsigned R> class ZelHashCudaTiledLaterRoundKernel;
template <unsigned R> class ZelHashCudaDirectRoundKernel;
template <unsigned R> class ZelHashCudaTiledPackedRoundKernel;
#if defined(MOM_ZELHASH_CUDA_TILES)
// A lane's rank among the lanes of its warp for which `joins` holds, and the warp's count of them. NVPTX takes one
// ballot; the generic sub-group scan (a shuffle network there) serves the other targets, which only compile the
// direct kernels.
inline uint32_t warp_rank(const sycl::sub_group& sg, const bool joins, uint32_t& count) {
#if defined(__NVPTX__)
  uint32_t members;
  asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %1, 0;\n vote.sync.ballot.b32 %0, p, 0xffffffff;\n }"
               : "=r"(members)
               : "r"((uint32_t)joins));
  count = sycl::popcount(members);
  return sycl::popcount(members & ((1u << (sg.get_local_linear_id() & 31u)) - 1u));
#else
  count = sycl::reduce_over_group(sg, (uint32_t)joins, sycl::plus<uint32_t>());
  return sycl::exclusive_scan_over_group(sg, (uint32_t)joins, sycl::plus<uint32_t>());
#endif
}
#endif
// What round 1 leaves for recovery about the parents of its packed level-2 records (layout.inc).
struct ParentTags {
  uint32_t* bitmaps = nullptr; // PARENT_TAG_WORDS words per group
  uint16_t* snap = nullptr;    // the level-2 counters at every PARENT_SNAP-th group
};
// Word i of a register-held row. A loop that is not unrolled would otherwise index the row dynamically and move it to
// local memory.
template <unsigned W> inline uint32_t row_word(const uint32_t (&row)[W], const unsigned i) {
  uint32_t word = row[0];
#pragma unroll
  for (unsigned w = 1; w < W; ++w) word = i == w ? row[w] : word;
  return word;
}
template <unsigned R, bool GPU_COMPACT = false, bool CUDA_DIRECT = false, bool PACKED_L2 = CUDA_DIRECT>
// Join one round's collision buckets, selecting compact backend fragments without changing round order. PACKED_L2:
// round 1 writes level 2 packed, with its parent tags, and round 2 reads it so (the direct rounds always do); the
// tiled rounds 0 and 2 then store only destination buckets [dest_lo, dest_hi) (State::two_passes).
static sycl::event submit_round(sycl::queue& q, const uint32_t* d_in, uint32_t* d_out, const uint32_t* d_in_nslots,
                                uint32_t* d_out_nslots, unsigned wg, unsigned slot_capacity,
                                EqCandidateRef* d_ref = nullptr, uint32_t* d_ref_count = nullptr, uint32_t cand_cap = 0,
                                [[maybe_unused]] ParentTags parent_tags = {},
                                [[maybe_unused]] uint32_t dest_lo = 0, [[maybe_unused]] uint32_t dest_hi = NBUCKETS) {
  // Progressive per-level widths (compile-time): round R reads level R (IN_FIELDS field words at stride
  // IN_U32) and writes level R+1 (OUT_FIELDS = IN_FIELDS-1 field words at stride OUT_U32). Fewer words
  // written per survivor == less scattered global write traffic (the bandwidth bottleneck).
  constexpr unsigned IN_FIELDS = level_fields(R); // 5,4,3,2 for R=0..3
  constexpr unsigned IN_U32 = PACKED_L2 && R == 2u ? 2u : level_u32(R, GPU_COMPACT);
  constexpr unsigned OUT_FIELDS = level_fields(R + 1); // 4,3,2,1
  constexpr unsigned OUT_U32 = level_u32(R + 1, GPU_COMPACT);
#include "round-cuda.inc"
  if constexpr (ROUND_DIRECT_CHAINS) {
    constexpr unsigned SPLITS = R < 2u ? 2u : 1u;
    constexpr unsigned SPLIT_BITS = R < 2u ? 1u : 0u;
    // Each early split averages at most MAX_SLOTS/2 rows. This leaves headroom at the capped input
    // size while keeping round 0 under Xe's 64-KiB SLM limit; the normal cap remains later.
    constexpr unsigned LOCAL_SLOTS = R < 2u ? 2432u : MAX_SLOTS, LOCAL_RESTBINS = NRESTBINS / SPLITS;
    const unsigned split_wg = R < 2u ? 512u : wg;
    const size_t global = (size_t)NBUCKETS * SPLITS * split_wg;
    return q.submit([&](sycl::handler& h) {
      sycl::local_accessor<uint32_t, 1> heads(sycl::range<1>(LOCAL_RESTBINS), h);
      sycl::local_accessor<uint32_t, 1> fields(sycl::range<1>(LOCAL_SLOTS * (IN_FIELDS - 1u)), h);
      sycl::local_accessor<uint16_t, 1> next(sycl::range<1>(LOCAL_SLOTS), h);
      sycl::local_accessor<uint16_t, 1> original(sycl::range<1>(LOCAL_SLOTS), h);
      sycl::local_accessor<uint32_t, 1> local_count(sycl::range<1>(1), h);
      h.parallel_for<ZelHashSplitRoundKernel<R, GPU_COMPACT>>(
          sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(split_wg)),
          [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
        const unsigned group = (unsigned)it.get_group(0);
        const uint32_t bucket = group / SPLITS;
        const uint32_t split = group & (SPLITS - 1u);
        const unsigned lid = (unsigned)it.get_local_id(0);
        const unsigned lsz = (unsigned)it.get_local_range(0);
        uint32_t* const head = heads.template get_multi_ptr<sycl::access::decorated::no>().get();
        uint32_t* const staged = fields.template get_multi_ptr<sycl::access::decorated::no>().get();
        uint16_t* const chain = next.template get_multi_ptr<sycl::access::decorated::no>().get();
        uint16_t* const input_slot = original.template get_multi_ptr<sycl::access::decorated::no>().get();
        uint32_t* const count_ptr = local_count.template get_multi_ptr<sycl::access::decorated::no>().get();

        uint32_t cnt = d_in_nslots[bucket];
        if (cnt > slot_capacity) cnt = slot_capacity;
        for (unsigned bin = lid; bin < LOCAL_RESTBINS; bin += lsz) head[bin] = 0;
        if (lid == 0) count_ptr[0] = 0;
        sycl::group_barrier(it.get_group());

        const uint32_t* in_base = d_in + (size_t)bucket * slot_capacity * IN_U32;
        for (unsigned s = lid; s < cnt; s += lsz) {
          const uint32_t* g = in_base + (size_t)s * IN_U32;
          const uint32_t rest = collision_rest<R, GPU_COMPACT>(g);
          if ((rest & (SPLITS - 1u)) != split) continue;
          const uint32_t pos = slm_atomic_u32(count_ptr[0]).fetch_add(1u);
          if (pos >= LOCAL_SLOTS) continue;
          input_slot[pos] = (uint16_t)s;
          for (unsigned k = 0; k < IN_FIELDS - 1u; ++k)
            staged[(size_t)k * LOCAL_SLOTS + pos] = loadFollower<GPU_COMPACT>(g, R, k);
          const uint32_t previous = slm_atomic_u32(head[rest >> SPLIT_BITS]).exchange(pos + 1u);
          chain[pos] = (uint16_t)previous;
        }
        sycl::group_barrier(it.get_group());

        const uint32_t compact_count = sycl::min(count_ptr[0], (uint32_t)LOCAL_SLOTS);
        for (unsigned a = lid; a < compact_count; a += lsz) {
          for (uint32_t link = chain[a]; link != 0; link = chain[link - 1u]) {
            const unsigned b = link - 1u;
            const uint32_t new_active = staged[a] ^ staged[b];
            if constexpr (R == K - 1u) {
              if (new_active != 0u) continue;
              const uint32_t idx = dev_atomic_u32(d_ref_count[0]).fetch_add(1u);
              if (idx >= cand_cap) continue;
              d_ref[idx] = {bucket, input_slot[a], input_slot[b]};
            } else {
              const uint32_t out_bucket = field_bucket(new_active);
              const uint32_t oslot = dev_atomic_u32(d_out_nslots[out_bucket]).fetch_add(1u);
              if (oslot >= slot_capacity) continue;
              uint32_t* o = d_out + ((size_t)out_bucket * slot_capacity + oslot) * OUT_U32;
              const uint32_t first = field_rest(new_active) | (bucket << RESTBITS);
              if constexpr (R == 0u) {
                store_intel_u32x4(o, first, staged[(size_t)LOCAL_SLOTS + a] ^ staged[(size_t)LOCAL_SLOTS + b],
                                  staged[2u * (size_t)LOCAL_SLOTS + a] ^ staged[2u * (size_t)LOCAL_SLOTS + b],
                                  staged[3u * (size_t)LOCAL_SLOTS + a] ^ staged[3u * (size_t)LOCAL_SLOTS + b]);
              } else {
                o[0] = first;
                for (unsigned k = 1; k < OUT_FIELDS; ++k) {
                  const uint32_t* f = staged + (size_t)k * LOCAL_SLOTS;
                  o[k] = f[a] ^ f[b];
                }
              }
            }
          }
        }
      });
    });
  }
  // The direct rounds and the packed level 2 exist only in the CUDA rounds (round-cuda.inc returned above): this kernel's
  // name must not repeat for them.
  if constexpr (!ROUND_DIRECT_CHAINS && !CUDA_DIRECT && !PACKED_L2) {
    // Register rows index slot lid + j * ROUND_WG, so they need exactly ROUND_WG lanes per bucket.
    if (ROUND_REGISTER_ROWS && wg != ROUND_WG) throw std::string("zelhash register rows need ROUND_WG lanes");
    const size_t global = (size_t)NBUCKETS * wg;
    return q.submit([&](sycl::handler& h) {
    // One reusable SLM arena implements the fast block-local sequence used by mature Equihash solvers:
    // build exact-bin chains, overwrite the now-dead heads with a compact pair list, retain a bounded number of pair
    // IDs in each lane's registers, then overwrite the pair list with staged record fields. Keeping links behind the
    // maximum pair list makes these lifetimes non-overlapping; the selected Intel path uses at most 29 KiB, HIP
    // about 53 KiB. This avoids a random global load for every collision partner.
#if !defined(MOM_SYCL_HAS_CUDA) && !defined(MOM_SYCL_HAS_HIP) && !defined(MOM_SYCL_ADAPTIVECPP)
      // WG1024 x 5 covers every measured Intel pair (a sixth slot did not change survivor counts).
      // The former WG512 x 9 cap silently discarded 150 pairs in the block-400000 exact profile.
      constexpr unsigned PAIRS_PER_LANE = 5u;
#else
      constexpr unsigned PAIRS_PER_LANE = 9u;
#endif
      constexpr unsigned PAIR_CAP = PAIRS_PER_LANE * ROUND_WG;
      constexpr unsigned LINK_U16_OFF = 2u * PAIR_CAP;
      constexpr unsigned COUNTER_U16_OFF = LINK_U16_OFF + MAX_SLOTS;
      constexpr unsigned SCRATCH_U32 = (COUNTER_U16_OFF + 3u) / 2u;
      sycl::local_accessor<uint32_t, 1> scratch(sycl::range<1>(SCRATCH_U32), h);
      constexpr unsigned FOLLOWERS = IN_FIELDS - 1u;
      // Register rows: slot s = lid + j * ROUND_WG of the bucket (slot_capacity <= MAX_SLOTS) lives in rows[j]; level
      // zero packs its four followers into words 0..3, later levels keep them after the active word.
      constexpr unsigned ROW_SLOTS = ROUND_REGISTER_ROWS ? (MAX_SLOTS + ROUND_WG - 1u) / ROUND_WG : 1u;
      constexpr unsigned ROW_WORDS = R == 0u ? 4u : IN_FIELDS;
      h.parallel_for<ZelHashRoundKernel<R, GPU_COMPACT>>(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
                                                         [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
        const uint32_t bucket = (uint32_t)it.get_group(0);
        const unsigned lid = (unsigned)it.get_local_id(0);
        const unsigned lsz = (unsigned)it.get_local_range(0);
        uint32_t* const scratch32 = scratch.template get_multi_ptr<sycl::access::decorated::no>().get();
        uint16_t* const scratch16 = reinterpret_cast<uint16_t*>(scratch32);
        uint16_t* const bin_next = scratch16 + LINK_U16_OFF;
        constexpr unsigned COUNTER_U32 = COUNTER_U16_OFF / 2u;

        uint32_t cnt = d_in_nslots[bucket];
        if (cnt > slot_capacity) cnt = slot_capacity;
        for (unsigned r = lid; r < NRESTBINS; r += lsz) scratch32[r] = 0;
        if (lid == 0) scratch32[COUNTER_U32] = 0;
        sycl::group_barrier(it.get_group());

        const uint32_t* in_base = d_in + (size_t)bucket * slot_capacity * IN_U32;

        // Build the rest-bin linked lists. At levels >=1, w[0] also carries the parent bucket above
        // RESTBITS; masking it still selects the active field's exact low-bit bin.
        [[maybe_unused]] uint32_t rows[ROW_SLOTS][ROW_WORDS];
        if constexpr (ROUND_REGISTER_ROWS) {
#pragma unroll
          for (unsigned j = 0; j < ROW_SLOTS; ++j) {
            const unsigned s = lid + j * ROUND_WG;
            if (s >= cnt) continue;
            const uint32_t* g = in_base + (size_t)s * IN_U32;
#if defined(MOM_EQ_ALIGNED_GPU_RECORDS)
            // CUDA records are aligned 16-byte vectors: one load per row instead of one per word.
            if constexpr (IN_U32 == 4u) {
              const NativeU32x4 v = *reinterpret_cast<const NativeU32x4*>(g);
#pragma unroll
              for (unsigned w = 0; w < ROW_WORDS; ++w) rows[j][w] = v[w];
            } else
#endif
            {
#pragma unroll
              for (unsigned w = 0; w < ROW_WORDS; ++w) rows[j][w] = g[w];
            }
            const uint32_t rb = collision_rest<R, GPU_COMPACT>(rows[j]);
            bin_next[s] = (uint16_t)slm_atomic_u32(scratch32[rb]).exchange(s + 1u);
          }
        } else {
          for (unsigned s = lid; s < cnt; s += lsz) {
            const uint32_t* g = in_base + (size_t)s * IN_U32;
            const uint32_t rb = collision_rest<R, GPU_COMPACT>(g);
            const uint32_t previous = slm_atomic_u32(scratch32[rb]).exchange(s + 1u);
            bin_next[s] = (uint16_t)previous;
          }
        }
        sycl::group_barrier(it.get_group());

        // The predecessor chain contains exactly the records inserted before s, so every unordered pair
        // is emitted once without rereading the heads. Pair-list writes may now safely overwrite heads.
        for (unsigned s = lid; s < cnt; s += lsz) {
          uint32_t link = bin_next[s]; // 1 + predecessor slot
          for (; link != 0; link = bin_next[link - 1u]) {
            const uint32_t t = link - 1u;
            const uint32_t pos = slm_atomic_u32(scratch32[COUNTER_U32]).fetch_add(1u);
            if (pos < PAIR_CAP) scratch32[pos] = (s << 16) | t;
          }
        }
        sycl::group_barrier(it.get_group());

        const uint32_t pair_count = sycl::min(scratch32[COUNTER_U32], (uint32_t)PAIR_CAP);
        uint32_t pair_code[PAIRS_PER_LANE];
        bool pair_valid[PAIRS_PER_LANE];
        for (unsigned j = 0; j < PAIRS_PER_LANE; ++j) {
          const unsigned p = lid + j * lsz;
          pair_valid[j] = p < pair_count;
          pair_code[j] = pair_valid[j] ? scratch32[p] : 0u;
        }
        sycl::group_barrier(it.get_group());

        // A complete 32-bit field occupies at most 34 KiB on the selected paths, so stage each follower
        // in one pass. This is fewer barriers than splitting 64-bit slices into slot halves on portable 64-KiB
        // implementations, while pair IDs remain in registers and random global partner loads disappear.
        uint32_t xf[PAIRS_PER_LANE][FOLLOWERS];
#if defined(MOM_SYCL_HAS_HIP)
#pragma unroll // register rows need a constant follower index
#endif
        for (unsigned k = 0; k < FOLLOWERS; ++k) {
          if constexpr (ROUND_REGISTER_ROWS) {
#pragma unroll
            for (unsigned j = 0; j < ROW_SLOTS; ++j) {
              const unsigned s = lid + j * ROUND_WG;
#if defined(MOM_SYCL_HAS_HIP)
              if (s < cnt) scratch32[s] = loadFollower<GPU_COMPACT>(rows[j], R, k);
#else
              // This follower loop stays rolled: level-0 followers unpack fixed words, later ones select theirs.
              if (s < cnt)
                scratch32[s] = R == 0u ? loadFollower<GPU_COMPACT>(rows[j], R, k) : row_word(rows[j], k + 1u);
#endif
            }
          } else {
            for (unsigned s = lid; s < cnt; s += lsz) {
              const uint32_t* g = in_base + (size_t)s * IN_U32;
              scratch32[s] = loadFollower<GPU_COMPACT>(g, R, k);
            }
          }
          sycl::group_barrier(it.get_group());
          for (unsigned j = 0; j < PAIRS_PER_LANE; ++j) {
            if (!pair_valid[j]) continue;
            const unsigned s = pair_code[j] >> 16;
            const unsigned t = pair_code[j] & 0xffffu;
            xf[j][k] = scratch32[s] ^ scratch32[t];
          }
          sycl::group_barrier(it.get_group());
        }

        for (unsigned j = 0; j < PAIRS_PER_LANE; ++j) {
          if (!pair_valid[j]) continue;
          // Slots always keep the ACTIVE collision field in w[0] and the remaining (higher) fields in
          // w[1..]. The active field XORs to 0; shift the rest down by one so w[0] becomes the NEXT
          // collision field at level R+1. (Position-relative, independent of which absolute field R is.)
          const uint32_t new_active = xf[j][0]; // new active field (full 25-bit)
          if constexpr (R == K - 1u) {
            if (new_active != 0u) continue;
            const uint32_t idx = dev_atomic_u32(d_ref_count[0]).fetch_add(1u);
            if (idx >= cand_cap) continue;
            const uint32_t code = pair_code[j];
            d_ref[idx] = {bucket, code >> 16, code & 0xffffu};
            continue;
          }
          const uint32_t out_bucket = field_bucket(new_active);
          const uint32_t oslot = dev_atomic_u32(d_out_nslots[out_bucket]).fetch_add(1u);
          if (oslot >= slot_capacity) continue;
          // Single compact stream: w0 = active_low | (parent_bucket<<RESTBITS), followers in w1...
          uint32_t* o = d_out + ((size_t)out_bucket * slot_capacity + oslot) * OUT_U32;
          const uint32_t first = field_rest(new_active) | (bucket << RESTBITS);
#if defined(MOM_EQ_ALIGNED_GPU_RECORDS)
          if constexpr (GPU_COMPACT && R == 0) {
            store_aligned_u32x4(o, first, xf[j][1], xf[j][2], xf[j][3]);
          } else if constexpr (GPU_COMPACT && R == 1) {
            store_aligned_u32x4(o, first, xf[j][1], xf[j][2], 0u);
          } else if constexpr (GPU_COMPACT && R == 2) {
            store_aligned_u32x4(o, first, xf[j][1], 0u, 0u);
          } else
#endif
          {
            o[0] = first;
            for (unsigned k = 1; k < OUT_FIELDS; ++k) o[k] = xf[j][k];
          }
        }
      });
    });
  }
}

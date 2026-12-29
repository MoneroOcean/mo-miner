#if defined(MOM_ZELHASH_CUDA_TILES)
if constexpr (GPU_COMPACT) {
  // The tiled rounds of the packed level 2 (SM 6.1) are kernels of their own: round 1 packs it, round 2 reads it, and
  // rounds 0 and 2 store only the destination buckets of their pass [dest_lo, dest_hi).
  constexpr bool TILED_PACKED = PACKED_L2 && !CUDA_DIRECT;
  using TiledKernel = std::conditional_t<
      TILED_PACKED, ZelHashCudaTiledPackedRoundKernel<R>,
      std::conditional_t<R == 0u, ZelHashCudaTiledRound0Kernel, ZelHashCudaTiledLaterRoundKernel<R>>>;
  static_assert(!CUDA_DIRECT || PACKED_L2, "the direct rounds always pack level 2");
  // The tiled round 1 that packs level 2 builds its parent-tag bitmap in the second field plane, dead by its stores.
  constexpr bool TILED_PACK = TILED_PACKED && R == 1u;
  static_assert(!TILED_PACK || MAX_SLOTS + PARENT_TAG_WORDS <= 2u * MAX_SLOTS);
  using Kernel = std::conditional_t<CUDA_DIRECT, ZelHashCudaDirectRoundKernel<R>, TiledKernel>;
  // Each lane keeps TILE_ROWS records of its bucket in registers and TILE_PAIRS_PER_LANE pairs (layout.inc).
  constexpr unsigned TILE_ROWS = MAX_SLOTS / ROUND_WG, PAIRS_PER_LANE = TILE_PAIRS_PER_LANE;
  constexpr unsigned PAIR_CAP = PAIRS_PER_LANE * ROUND_WG;
  constexpr unsigned FOLLOWER_PLANES = R >= 2u ? K - R : 0u;
  constexpr unsigned HEAD_AND_FIELDS = NRESTBINS + FOLLOWER_PLANES * MAX_SLOTS;
  constexpr unsigned LINK_U16_OFF = 2u * (CUDA_DIRECT ? HEAD_AND_FIELDS : PAIR_CAP);
  // The direct round 1 writes the packed level 2 and joins each bucket in two halves (below): the heads of half the
  // exact bins, three follower planes with room for every warp's share of a half, and the parent-tag bitmap.
  constexpr bool HALVES = CUDA_DIRECT && R == 1u;
  constexpr unsigned HALF_BINS = (NRESTBINS + 1u) / 2u, HALF_WARP_SLOTS = 176u;
  constexpr unsigned HALF_SLOTS = (ROUND_WG / 32u) * HALF_WARP_SLOTS, TAGS = HALF_BINS + 3u * HALF_SLOTS;
  constexpr unsigned STAGE_U32 = HALVES        ? TAGS + PARENT_TAG_WORDS
                                 : CUDA_DIRECT ? HEAD_AND_FIELDS + MAX_SLOTS / 2u
                                               : 2u * MAX_SLOTS;
  static_assert(HALVES || LINK_U16_OFF + MAX_SLOTS <= 2u * STAGE_U32);
  static_assert(HALF_WARP_SLOTS < 0xffu && HALF_SLOTS < (1u << 13));
  static_assert(STAGE_U32 * sizeof(uint32_t) <= CUDA_DIRECT_MAX_BYTES);
  const size_t global = (size_t)NBUCKETS * wg;
  return q.submit([&](sycl::handler& h) {
    // After every lane loads its pairs, the same shared storage holds two field planes.
    sycl::local_accessor<uint32_t, 1> scratch(sycl::range<1>(STAGE_U32), h);
    h.parallel_for<Kernel>(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
                           [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const uint32_t bucket = (uint32_t)it.get_group(0);
      const unsigned lid = (unsigned)it.get_local_id(0);
      uint32_t* const scratch32 = scratch.template get_multi_ptr<sycl::access::decorated::no>().get();
      uint16_t* const chain = reinterpret_cast<uint16_t*>(scratch32) + LINK_U16_OFF;
      const uint32_t cnt = sycl::min(d_in_nslots[bucket], (uint32_t)slot_capacity);
      if constexpr (HALVES) {
        // With 8-byte output this round is bound by its partner loads from global memory, not by its traffic. A
        // bucket's records do not fit shared memory with all three followers, half of them do: join the records of
        // even and of odd exact bins one after the other. Each half loads the bucket again (four records of a lane
        // in flight; the second pass hits the L2) and stages its records in shared memory. A warp ranks them with a
        // ballot (no shared counter); the chain link rides in the spare bits of the first two follower words, and
        // the join reads a lane's own records back by rank, so no record stays in registers.
        constexpr unsigned PLANE0 = HALF_BINS, PLANE1 = PLANE0 + HALF_SLOTS, PLANE2 = PLANE1 + HALF_SLOTS;
        // The group's parent-tag bitmap (layout.inc): set in shared memory, written once at the end.
        for (unsigned w = lid; w < PARENT_TAG_WORDS; w += ROUND_WG) scratch32[TAGS + w] = 0;
        // Every PARENT_SNAP-th group copies the output counters before it appends (see layout.inc).
        if (bucket % PARENT_SNAP == 0u)
          for (unsigned d = lid; d < NBUCKETS; d += ROUND_WG)
            parent_tags.snap[(size_t)(bucket / PARENT_SNAP) * NBUCKETS + d] =
                (uint16_t)sycl::min(d_out_nslots[d], 0xffffu);
        for (unsigned half = 0; half < 2u; ++half) {
          for (unsigned r = lid; r < HALF_BINS; r += ROUND_WG) scratch32[r] = 0;
          sycl::group_barrier(it.get_group());
          // One byte per record of this lane: its rank inside the warp's share of the half, 0xff when it is not in.
          uint32_t ranked = 0, ranks_low = 0xffffffffu, ranks_high = 0xffffffffu;
#pragma unroll
          for (unsigned base = 0; base < 8u; base += 4u) {
            NativeU32x4 v[4];
#pragma unroll
            for (unsigned t = 0; t < 4u; ++t) {
              const unsigned s = lid + (base + t) * ROUND_WG;
              v[t] = NativeU32x4{0u, 0u, 0u, 0u};
              if (s < cnt) v[t] = *reinterpret_cast<const NativeU32x4*>(d_in + cuda_record_pos(bucket, s) * IN_U32);
            }
#pragma unroll
            for (unsigned t = 0; t < 4u; ++t) {
              const bool joins = lid + (base + t) * ROUND_WG < cnt && (stored_rest(v[t][0]) & 1u) == half;
              uint32_t joining;
              const uint32_t in_warp = ranked + warp_rank(it.get_sub_group(), joins, joining);
              ranked += joining;
              if (!joins || in_warp >= HALF_WARP_SLOTS) continue; // the cap is 6 deviations above a warp's mean share
              const uint32_t rank = (lid >> 5) * HALF_WARP_SLOTS + in_warp;
              const uint32_t previous = slm_atomic_u32(scratch32[stored_rest(v[t][0]) >> 1]).exchange(rank + 1u);
              scratch32[PLANE0 + rank] = v[t][1] | ((previous & 0x7fu) << 25);
              scratch32[PLANE1 + rank] = v[t][2] | ((previous >> 7) << 25);
              scratch32[PLANE2 + rank] = v[t][3];
              uint32_t& ranks = base == 0u ? ranks_low : ranks_high;
              ranks = (ranks & ~(0xffu << (8u * t))) | (in_warp << (8u * t));
            }
          }
          sycl::group_barrier(it.get_group());
          for (unsigned t = 0; t < 8u; ++t) {
            const uint32_t in_warp = ((t < 4u ? ranks_low : ranks_high) >> (8u * (t & 3u))) & 0xffu;
            if (in_warp == 0xffu) continue;
            const uint32_t own = (lid >> 5) * HALF_WARP_SLOTS + in_warp;
            const uint32_t own2 = scratch32[PLANE0 + own], own3 = scratch32[PLANE1 + own];
            const uint32_t own4 = scratch32[PLANE2 + own];
            for (uint32_t link = (own2 >> 25) | ((own3 >> 25) << 7); link;) {
              const uint32_t f2 = scratch32[PLANE0 + link - 1u], f3 = scratch32[PLANE1 + link - 1u];
              const uint32_t f4 = scratch32[PLANE2 + link - 1u];
              link = (f2 >> 25) | ((f3 >> 25) << 7);
              const uint32_t next = (own2 ^ f2) & 0x1ffffffu;
              const uint32_t dest = field_bucket(next), rest = field_rest(next);
              const uint32_t slot = dev_atomic_u32(d_out_nslots[dest]).fetch_add(1u);
              if (slot >= slot_capacity) continue;
              using NativeU32x2 = uint32_t __attribute__((ext_vector_type(2)));
              *reinterpret_cast<NativeU32x2*>(d_out + cuda_record_pos(dest, slot) * 2u) = NativeU32x2{
                  packed_level2_w0(rest, (own3 ^ f3) & 0x1ffffffu), packed_level2_w1(rest, own4 ^ f4, bucket)};
              const uint32_t tag = parent_tag(dest, slot);
              slm_atomic_u32(scratch32[TAGS + (tag >> 5)]).fetch_or(1u << (tag & 31u));
            }
          }
          sycl::group_barrier(it.get_group());
        }
        for (unsigned w = lid; w < PARENT_TAG_WORDS; w += ROUND_WG)
          parent_tags.bitmaps[(size_t)bucket * PARENT_TAG_WORDS + w] = scratch32[TAGS + w];
        return;
      }
      if constexpr (TILED_PACK) {
        // Every PARENT_SNAP-th group copies the output counters before it appends (see layout.inc).
        if (bucket % PARENT_SNAP == 0u)
          for (unsigned d = lid; d < NBUCKETS; d += ROUND_WG)
            parent_tags.snap[(size_t)(bucket / PARENT_SNAP) * NBUCKETS + d] =
                (uint16_t)sycl::min(d_out_nslots[d], 0xffffu);
      }
      uint32_t w0[TILE_ROWS], w1[TILE_ROWS], w2[TILE_ROWS], w3[TILE_ROWS];
#pragma unroll
      for (unsigned t = 0; t < TILE_ROWS; ++t) {
        const unsigned s = lid + t * ROUND_WG;
        NativeU32x4 v = {0u, 0u, 0u, 0u};
        if (s < cnt) {
          const uint32_t* p = d_in + cuda_record_pos(bucket, s) * IN_U32;
          if constexpr (PACKED_L2 && R == 2u) {
            // Packed level 2 (layout.inc): unpack to the exact bin and the two followers.
            using NativeU32x2 = uint32_t __attribute__((ext_vector_type(2)));
            const NativeU32x2 pair = *reinterpret_cast<const NativeU32x2*>(p);
            v[0] = high_bits_rest(pair[0], pair[1]);
            v[1] = pair[0] & 0x1ffffffu;
            v[2] = pair[1] & 0x1ffffffu;
          } else if constexpr (R == 3u) {
            // Level-3 records are 8-byte aligned pairs: one 64-bit load (two 32-bit loads and stores of these
            // records cost the RTX 5060 Ti 3.9 % of the solve).
            using NativeU32x2 = uint32_t __attribute__((ext_vector_type(2)));
            const NativeU32x2 pair = *reinterpret_cast<const NativeU32x2*>(p);
            v[0] = pair[0];
            v[1] = pair[1];
          } else {
            v = *reinterpret_cast<const NativeU32x4*>(p);
          }
        }
        w0[t] = v[0];
        w1[t] = R == 0u ? v[1] & 0x3fffffffu : v[1]; // level 0 keeps leaf-index bits above its fields
        w2[t] = R == 0u ? v[2] & 0x1ffffffu : v[2];
        w3[t] = R == 0u ? v[3] & 0x1ffffffu : v[3];
      }
      for (unsigned r = lid; r < NRESTBINS; r += ROUND_WG) scratch32[r] = 0;
      sycl::group_barrier(it.get_group());
#pragma unroll
      for (unsigned t = 0; t < TILE_ROWS; ++t) {
        const unsigned s = lid + t * ROUND_WG;
        if (s < cnt) {
          const uint32_t rest = R == 0u ? (w0[t] >> 25) | ((w1[t] >> 25) << 7) : stored_rest(w0[t]);
          if constexpr (CUDA_DIRECT && FOLLOWER_PLANES >= 1u) scratch32[NRESTBINS + s] = w1[t];
          if constexpr (CUDA_DIRECT && FOLLOWER_PLANES == 2u) scratch32[NRESTBINS + MAX_SLOTS + s] = w2[t];
          chain[s] = static_cast<uint16_t>(slm_atomic_u32(scratch32[rest]).exchange(s + 1u));
        }
      }
      sycl::group_barrier(it.get_group());

      if constexpr (CUDA_DIRECT) {
        // Round 0 keeps its records in registers and fetches a pair's predecessor from global memory; the shorter
        // late records fit both followers in shared memory (round 1 returned above).
#pragma unroll
        for (unsigned t = 0; t < TILE_ROWS; ++t) {
          const unsigned a = lid + t * ROUND_WG;
          if (a >= cnt) continue;
          for (uint32_t link = chain[a]; link; link = chain[link - 1u]) {
            const unsigned b = link - 1u;
            if constexpr (R == K - 1u) {
              if (w1[t] == scratch32[NRESTBINS + b]) {
                const uint32_t slot = dev_atomic_u32(d_ref_count[0]).fetch_add(1u);
                if (slot < cand_cap) d_ref[slot] = {bucket, a, b};
              }
            } else {
              NativeU32x4 other{};
              if constexpr (R == 0u) {
                const auto* row = d_in + cuda_record_pos(bucket, b) * IN_U32;
                other = *reinterpret_cast<const NativeU32x4*>(row);
                other[1] &= 0x3fffffffu;
                other[2] &= 0x1ffffffu;
                other[3] &= 0x1ffffffu;
              } else {
                other[1] = scratch32[NRESTBINS + b];
                other[2] = scratch32[NRESTBINS + MAX_SLOTS + b];
              }
              const uint32_t next = R == 0u ? (w0[t] ^ other[0]) & 0x1ffffffu : w1[t] ^ other[1];
              const uint32_t dest = field_bucket(next);
              const uint32_t slot = dev_atomic_u32(d_out_nslots[dest]).fetch_add(1u);
              if (slot >= slot_capacity) continue;
              auto* out = d_out + cuda_record_pos(dest, slot) * OUT_U32;
              const uint32_t meta = field_rest(next) | (bucket << RESTBITS);
              if constexpr (R == 0u)
                store_aligned_u32x4(out, meta, (w1[t] ^ other[1]) & 0x1ffffffu, w2[t] ^ other[2], w3[t] ^ other[3]);
              else {
                using NativeU32x2 = uint32_t __attribute__((ext_vector_type(2)));
                *reinterpret_cast<NativeU32x2*>(out) = NativeU32x2{meta, w2[t] ^ other[2]};
              }
            }
          }
        }
        return;
      }

      // Reserve one contiguous segment per lane with a warp scan before writing any pairs.
      uint32_t local_pairs = 0;
#pragma unroll
      for (unsigned t = 0; t < TILE_ROWS; ++t) {
        const unsigned s = lid + t * ROUND_WG;
        if (s >= cnt) continue;
        for (uint32_t link = chain[s]; link != 0u; link = chain[link - 1u]) ++local_pairs;
      }
      const sycl::sub_group sg = it.get_sub_group();
      const unsigned lane = (unsigned)sg.get_local_linear_id();
      const unsigned warp = lid >> 5;
      const uint32_t lane_prefix = sycl::exclusive_scan_over_group(sg, local_pairs, sycl::plus<uint32_t>());
      const uint32_t warp_total = sycl::reduce_over_group(sg, local_pairs, sycl::plus<uint32_t>());
      if (lane == 0u) scratch32[warp] = warp_total;
      sycl::group_barrier(it.get_group());
      if (warp == 0u) {
        // A work-group of fewer than 32 warps scans zeros above its warp totals.
        constexpr unsigned WARPS = ROUND_WG / 32u;
        const uint32_t v = WARPS == 32u || lane < WARPS ? scratch32[lane] : 0u;
        const uint32_t p = sycl::exclusive_scan_over_group(sg, v, sycl::plus<uint32_t>());
        scratch32[lane] = p;
        if (lane == 31u) scratch32[32] = p + v;
      }
      sycl::group_barrier(it.get_group());
      const uint32_t pair_base = scratch32[warp] + lane_prefix;
      const uint32_t pair_count = sycl::min(scratch32[32], (uint32_t)PAIR_CAP);
      sycl::group_barrier(it.get_group());
      uint32_t local_pos = 0;
#pragma unroll
      for (unsigned t = 0; t < TILE_ROWS; ++t) {
        const unsigned s = lid + t * ROUND_WG;
        if (s >= cnt) continue;
        for (uint32_t link = chain[s]; link != 0u; link = chain[link - 1u]) {
          const uint32_t pos = pair_base + local_pos++;
          if (pos < PAIR_CAP) scratch32[pos] = (s << 16) | (link - 1u);
        }
      }
      sycl::group_barrier(it.get_group());

      uint32_t pair_code[PAIRS_PER_LANE];
      bool pair_valid[PAIRS_PER_LANE];
#pragma unroll
      for (unsigned j = 0; j < PAIRS_PER_LANE; ++j) {
        const unsigned p = lid + j * ROUND_WG;
        pair_valid[j] = p < pair_count;
        pair_code[j] = pair_valid[j] ? scratch32[p] : 0u;
      }
      sycl::group_barrier(it.get_group());

#pragma unroll
      for (unsigned t = 0; t < TILE_ROWS; ++t) {
        const unsigned s = lid + t * ROUND_WG;
        if (s < cnt) {
          // The first-round records pack rest bits above each 25-bit field.
          if constexpr (R == 0u) {
            scratch32[s] = w0[t] & 0x1ffffffu;
            scratch32[MAX_SLOTS + s] = w1[t] & 0x1ffffffu;
          } else {
            scratch32[s] = w1[t];
            if constexpr (R <= 2u) scratch32[MAX_SLOTS + s] = w2[t];
          }
        }
      }
      sycl::group_barrier(it.get_group());
      uint32_t x0[PAIRS_PER_LANE], x1[PAIRS_PER_LANE];
#pragma unroll
      for (unsigned j = 0; j < PAIRS_PER_LANE; ++j) {
        if (!pair_valid[j]) {
          x0[j] = x1[j] = 0u;
          continue;
        }
        const unsigned a = pair_code[j] >> 16, b = pair_code[j] & 0xffffu;
        x0[j] = scratch32[a] ^ scratch32[b];
        if constexpr (R <= 2u) x1[j] = scratch32[MAX_SLOTS + a] ^ scratch32[MAX_SLOTS + b];
        else x1[j] = 0u;
      }

      if constexpr (R <= 1u) {
        sycl::group_barrier(it.get_group());
#pragma unroll
        for (unsigned t = 0; t < TILE_ROWS; ++t) {
          const unsigned s = lid + t * ROUND_WG;
          if (s < cnt) {
            if constexpr (R == 0u) {
              scratch32[s] = w2[t] & 0x1ffffffu;
              scratch32[MAX_SLOTS + s] = w3[t] & 0x1ffffffu;
            } else {
              scratch32[s] = w3[t];
            }
          }
        }
        if constexpr (TILED_PACK)
          for (unsigned w = lid; w < PARENT_TAG_WORDS; w += ROUND_WG) scratch32[MAX_SLOTS + w] = 0;
        sycl::group_barrier(it.get_group());
      }
#pragma unroll
      for (unsigned j = 0; j < PAIRS_PER_LANE; ++j) {
        if (!pair_valid[j]) continue;
        const unsigned a = pair_code[j] >> 16, b = pair_code[j] & 0xffffu;
        const uint32_t new_active = x0[j];
        if constexpr (R == K - 1u) {
          if (new_active != 0u) continue;
          const uint32_t idx = dev_atomic_u32(d_ref_count[0]).fetch_add(1u);
          if (idx < cand_cap) d_ref[idx] = {bucket, a, b};
        } else {
          const uint32_t out_bucket = field_bucket(new_active);
          // A pass stores only its range of destination buckets: fewer bucket tails are open at a time, so more of
          // their DRAM lines leave the L2 whole.
          if constexpr (TILED_PACKED && !TILED_PACK) // round 1 runs once (run_collision_rounds)
            if (out_bucket < dest_lo || out_bucket >= dest_hi) continue;
          const uint32_t oslot = dev_atomic_u32(d_out_nslots[out_bucket]).fetch_add(1u);
          if (oslot >= slot_capacity) continue;
          if constexpr (TILED_PACK) {
            const uint32_t rest = field_rest(new_active);
            using NativeU32x2 = uint32_t __attribute__((ext_vector_type(2)));
            *reinterpret_cast<NativeU32x2*>(d_out + cuda_record_pos(out_bucket, oslot) * 2u) = NativeU32x2{
                packed_level2_w0(rest, x1[j]), packed_level2_w1(rest, scratch32[a] ^ scratch32[b], bucket)};
            const uint32_t tag = parent_tag(out_bucket, oslot);
            slm_atomic_u32(scratch32[MAX_SLOTS + (tag >> 5)]).fetch_or(1u << (tag & 31u));
            continue;
          }
          uint32_t* o = d_out + cuda_record_pos(out_bucket, oslot) * OUT_U32;
          if constexpr (R <= 1u) {
            const uint32_t last = R == 0u ? scratch32[MAX_SLOTS + a] ^ scratch32[MAX_SLOTS + b] : 0u;
            store_aligned_u32x4(o, field_rest(new_active) | (bucket << RESTBITS), x1[j], scratch32[a] ^ scratch32[b],
                                last);
          } else {
#ifdef MOM_SYCL_ADAPTIVECPP_CUDA
            using NativeU32x2 = uint32_t __attribute__((ext_vector_type(2)));
            *reinterpret_cast<NativeU32x2*>(o) = NativeU32x2{field_rest(new_active) | (bucket << RESTBITS), x1[j]};
#else
            o[0] = field_rest(new_active) | (bucket << RESTBITS);
            o[1] = x1[j];
#endif
          }
        }
      }
      if constexpr (TILED_PACK) {
        sycl::group_barrier(it.get_group());
        for (unsigned w = lid; w < PARENT_TAG_WORDS; w += ROUND_WG)
          parent_tags.bitmaps[(size_t)bucket * PARENT_TAG_WORDS + w] = scratch32[MAX_SLOTS + w];
      }
    });
  });
}
#endif

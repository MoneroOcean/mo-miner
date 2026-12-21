struct EqLevels {
  const uint32_t* level[NSTORED_LEVELS];
  const uint32_t* l0_index;
  // Packed level 2 only: round 1's per-group tag bitmaps and the level-2 counter rows.
  const uint32_t* parent_tags = nullptr;
  const uint16_t* parent_snap = nullptr;
};

template <bool GPU_COMPACT, bool CUDA_DIRECT> class ZelHashRecoverKernel;
// Zero roots are rare. Rescan their recorded parent buckets to recover the leaves without carrying
// a 26-bit parent-pair index through every survivor. Reject duplicate leaves before publication.
// CUDA_DIRECT (the packed level 2 of the direct rounds and of SM 6.1's tiled rounds): level 2 names its parent bucket
// only through round 1's tag bitmaps and counter rows (layout.inc).
template <bool GPU_COMPACT = false, bool CUDA_DIRECT = false>
static sycl::event submit_recover(sycl::queue& q, EqLevels lv, const uint32_t* d_nslots, const EqCandidateRef* d_ref,
                                  uint32_t ref_count, EqCandidate* d_cand, uint32_t* d_cand_count, uint32_t cand_cap,
                                  unsigned wg, unsigned slot_capacity, const uint32_t* d_ref_count = nullptr) {
  if (!ref_count) return sycl::event{};
  // On CUDA a device-counted launch walks the candidates with a small persistent grid: the bounded
  // 4096-group grid otherwise spends about a millisecond (RTX 5060 Ti) launching groups that exit at once.
  constexpr uint32_t PERSISTENT_GROUPS = 128;
  const uint32_t groups =
      d_ref_count && mom_is_cuda(q.get_device()) ? std::min(ref_count, PERSISTENT_GROUPS) : ref_count;
  const size_t global = (size_t)groups * wg;
  return q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> bin_head(sycl::range<1>(NRESTBINS), h);
    sycl::local_accessor<uint16_t, 1> bin_next(sycl::range<1>(MAX_SLOTS), h);
    sycl::local_accessor<uint32_t, 1> node_bucket(sycl::range<1>(1u << K), h);
    sycl::local_accessor<uint32_t, 1> node_slot(sycl::range<1>(1u << K), h);
    sycl::local_accessor<uint32_t, 1> next_bucket(sycl::range<1>(1u << K), h);
    sycl::local_accessor<uint32_t, 1> next_slot(sycl::range<1>(1u << K), h);
    sycl::local_accessor<uint32_t, 1> target(sycl::range<1>(K), h);
    sycl::local_accessor<uint32_t, 1> found(sycl::range<1>(1), h);
    sycl::local_accessor<uint32_t, 1> valid(sycl::range<1>(1), h);
    // Direct CUDA layout: every record's first follower for the join, and the candidate parent buckets of the node
    // being expanded (count, the one that matched, the record's tag / parent bits / group window, the buckets).
    // Among all groups about 230 have the tag by chance (a 16-bit tag, 7200 records per group); the window a few.
    constexpr unsigned PARENT_COUNT = 0, PARENT_FOUND = 1, SCAN_TAG = 2, SCAN_BITS = 3, SCAN_FIRST = 4, SCAN_LAST = 5;
    constexpr unsigned PARENT_LIST = 6, PARENT_CAP = 506;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
    // AdaptiveCpp CUDA has 48 KiB of shared memory per group: the join reads the first followers from global memory.
    sycl::local_accessor<uint32_t, 1> first_plane(sycl::range<1>(1u), h);
#else
    sycl::local_accessor<uint32_t, 1> first_plane(sycl::range<1>(CUDA_DIRECT ? MAX_SLOTS : 1u), h);
#endif
    sycl::local_accessor<uint32_t, 1> parents(sycl::range<1>(CUDA_DIRECT ? PARENT_LIST + PARENT_CAP : 1u), h);
    h.parallel_for<ZelHashRecoverKernel<GPU_COMPACT, CUDA_DIRECT>>(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(wg)),
        [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
      const unsigned lid = (unsigned)it.get_local_id(0);
      const unsigned lsz = (unsigned)it.get_local_range(0);
      // The normal in-order chain launches the bounded recovery grid before the host reads the
      // final-round count. This uniform bound removes an entire Windows event-wait quantum.
      const uint32_t limit = d_ref_count ? sycl::min(*d_ref_count, ref_count) : ref_count;
      for (unsigned candidate = (unsigned)it.get_group(0); candidate < limit; candidate += groups) {
        if (lid == 0) {
          node_bucket[0] = node_bucket[1] = d_ref[candidate].bucket;
          node_slot[0] = d_ref[candidate].slot_a;
          node_slot[1] = d_ref[candidate].slot_b;
          valid[0] = 1;
        }
        sycl::group_barrier(it.get_group());

        // The fused final round already supplied the two level-3 children of the discarded level-4
        // zero node. Expand those two subtrees through levels 3..1 to recover all sixteen leaves.
        unsigned node_count = 2;
        for (unsigned level = K - 1u; level != 0; --level) {
          for (unsigned ni = 0; ni < node_count; ++ni) {
#if defined(MOM_ZELHASH_CUDA_TILES)
            if constexpr (CUDA_DIRECT) {
              const unsigned parent_level = level - 1u;
              const bool packed_child = level == 2u;
              // Levels 0 and 2 carry the exact bin above the fields of their first two words; level 1 in word 0.
              const bool high_rest = parent_level != 1u;
              const unsigned parent_u32 = parent_level == 2u ? 2u : level_u32(parent_level, true);
              if (lid == 0) {
                found[0] = parents[PARENT_FOUND] = 0xffffffffu;
                parents[PARENT_COUNT] = 0;
                if (valid[0]) {
                  const uint32_t cb = node_bucket[ni], cs = node_slot[ni];
                  // Levels 3 and 2 are eight-byte records, level 1 sixteen.
                  const unsigned child_u32 = level >= 2u ? 2u : level_u32(level, true);
                  const uint32_t* child = lv.level[level] + cuda_record_pos(cb, cs) * child_u32;
                  if (packed_child) {
                    target[0] = field_from_parts(cb, high_bits_rest(child[0], child[1]));
                    target[1] = child[0] & 0x1ffffffu;
                    target[2] = child[1] & 0x1ffffffu;
                    // The last counter row still at or below the slot: the record was stored after that row's group
                    // read the counter and before the next row's group did.
                    uint32_t row = 0, above = PARENT_SNAP_ROWS;
                    while (above - row > 1u) {
                      const uint32_t mid = (row + above) / 2u;
                      if (lv.parent_snap[(size_t)mid * NBUCKETS + cb] <= cs) row = mid;
                      else above = mid;
                    }
                    parents[SCAN_TAG] = parent_tag(cb, cs);
                    parents[SCAN_BITS] = child[1] >> 30;
                    parents[SCAN_FIRST] = row * PARENT_SNAP > PARENT_BACK ? row * PARENT_SNAP - PARENT_BACK : 0u;
                    parents[SCAN_LAST] = sycl::min((row + 1u) * PARENT_SNAP + PARENT_FORWARD, NBUCKETS - 1u);
                  } else {
                    parents[PARENT_LIST] = child[0] >> RESTBITS;
                    parents[PARENT_COUNT] = 1;
                    target[0] = field_from_parts(cb, stored_rest(child[0]));
                    for (unsigned k = 1; k < level_fields(level); ++k) target[k] = child[k];
                  }
                }
              }
              sycl::group_barrier(it.get_group());
              if (!valid[0]) continue;
              // A packed child's candidate parents: first the window's groups whose index has its two parent bits and
              // whose bitmap has its tag; then, when none of them holds the pair (the window assumes that groups
              // start in index order), every other such group.
              for (unsigned pass = 0; pass < (packed_child ? 2u : 1u); ++pass) {
                if (packed_child) {
                  const uint32_t first = parents[SCAN_FIRST], last = parents[SCAN_LAST], tag = parents[SCAN_TAG];
                  const uint32_t from = pass ? 0u : first, to = pass ? NBUCKETS - 1u : last;
                  for (uint32_t g = from + ((parents[SCAN_BITS] - from) & 3u) + 4u * lid; g <= to; g += 4u * lsz) {
                    if (pass && g >= first && g <= last) continue; // joined in the first pass
                    const uint32_t word = lv.parent_tags[(size_t)g * PARENT_TAG_WORDS + (tag >> 5)];
                    if (((word >> (tag & 31u)) & 1u) == 0u) continue;
                    const uint32_t at = slm_atomic_u32(parents[PARENT_COUNT]).fetch_add(1u);
                    if (at < PARENT_CAP) parents[PARENT_LIST + at] = g;
                  }
                  sycl::group_barrier(it.get_group());
                }
                const uint32_t parent_n = sycl::min(parents[PARENT_COUNT], (uint32_t)PARENT_CAP);
                for (uint32_t pc = 0; pc < parent_n; ++pc) {
                  const uint32_t pb = parents[PARENT_LIST + pc];
                  for (unsigned r = lid; r < NRESTBINS; r += lsz) bin_head[r] = 0;
                  sycl::group_barrier(it.get_group());
                  const uint32_t cnt =
                      sycl::min(d_nslots[(size_t)parent_level * NBUCKETS + pb], (uint32_t)slot_capacity);
                  // A lane's eight records of the bucket (1024 lanes, at most 8192 slots) are loaded four at a time, so
                  // their loads are in flight together instead of one dependent load per pass. The chain walk then
                  // compares the first follower in shared memory and fetches the two records only when it matches.
                  for (unsigned base = 0; base < 8u; base += 4u) {
                    uint32_t head0[4], head1[4];
#pragma unroll
                    for (unsigned t = 0; t < 4u; ++t) {
                      const unsigned s = lid + (base + t) * lsz;
                      head0[t] = head1[t] = 0;
                      if (s < cnt) {
                        using NativeU32x2 = uint32_t __attribute__((ext_vector_type(2)));
                        const NativeU32x2 pair = *reinterpret_cast<const NativeU32x2*>(
                            lv.level[parent_level] + cuda_record_pos(pb, s) * parent_u32);
                        head0[t] = pair[0];
                        head1[t] = pair[1];
                      }
                    }
#pragma unroll
                    for (unsigned t = 0; t < 4u; ++t) {
                      const unsigned s = lid + (base + t) * lsz;
                      if (s >= cnt) continue;
                      const uint32_t rb = high_rest ? high_bits_rest(head0[t], head1[t]) : stored_rest(head0[t]);
#if !defined(MOM_SYCL_ADAPTIVECPP_CUDA)
                      first_plane[s] = high_rest ? head0[t] & 0x1ffffffu : head1[t];
#endif
                      bin_next[s] = (uint16_t)slm_atomic_u32(bin_head[rb]).exchange(s + 1u);
                    }
                  }
                  sycl::group_barrier(it.get_group());
                  const uint32_t want = target[0];
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
                  const auto first_follower = [&](const unsigned slot) {
                    const uint32_t* r = lv.level[parent_level] + cuda_record_pos(pb, slot) * parent_u32;
                    return high_rest ? r[0] & 0x1ffffffu : r[1];
                  };
#endif
                  for (unsigned s = lid; s < cnt; s += lsz) {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
                    const uint32_t mine = first_follower(s);
#else
                    const uint32_t mine = first_plane[s];
#endif
                    for (uint32_t link = bin_next[s]; link != 0; link = bin_next[link - 1u]) {
                      const unsigned t = link - 1u;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
                      if ((mine ^ first_follower(t)) != want) continue;
#else
                      if ((mine ^ first_plane[t]) != want) continue;
#endif
                      const uint32_t* a = lv.level[parent_level] + cuda_record_pos(pb, s) * parent_u32;
                      const uint32_t* b = lv.level[parent_level] + cuda_record_pos(pb, t) * parent_u32;
                      bool match = true;
                      for (unsigned k = 1; k < level_fields(level); ++k) {
                        const uint32_t fa = high_rest ? a[k] & 0x1ffffffu : a[k + 1u];
                        const uint32_t fb = high_rest ? b[k] & 0x1ffffffu : b[k + 1u];
                        if ((fa ^ fb) != target[k]) match = false;
                      }
                      if (match) slm_atomic_u32(found[0]).exchange((s << 16) | t);
                    }
                  }
                  sycl::group_barrier(it.get_group());
                  if (lid == 0 && found[0] != 0xffffffffu) parents[PARENT_FOUND] = pb;
                  sycl::group_barrier(it.get_group());
                  if (parents[PARENT_FOUND] != 0xffffffffu) break;
                }
                if (parents[PARENT_FOUND] != 0xffffffffu) break;
                // An empty list skips the join barriers. Other warps may still be reading its zero count.
                if (lid == 0 && parent_n != 0u) parents[PARENT_COUNT] = 0;
                sycl::group_barrier(it.get_group());
              }
              if (lid == 0) {
                if (found[0] == 0xffffffffu) valid[0] = 0;
                else {
                  next_bucket[2u * ni] = next_bucket[2u * ni + 1u] = parents[PARENT_FOUND];
                  next_slot[2u * ni] = found[0] >> 16;
                  next_slot[2u * ni + 1u] = found[0] & 0xffffu;
                }
              }
              sycl::group_barrier(it.get_group());
              continue;
            }
#endif
            if (lid == 0) {
              found[0] = 0xffffffffu;
              if (valid[0]) {
                const uint32_t cb = node_bucket[ni], cs = node_slot[ni];
                size_t child_pos = (size_t)cb * slot_capacity + cs;
#if defined(MOM_ZELHASH_CUDA_TILES)
                if constexpr (GPU_COMPACT) child_pos = cuda_record_pos(cb, cs);
#endif
                const uint32_t* child = lv.level[level] + child_pos * level_u32(level, GPU_COMPACT);
                next_bucket[2u * ni] = next_bucket[2u * ni + 1u] = child[0] >> RESTBITS;
                target[0] = field_from_parts(cb, stored_rest(child[0]));
                for (unsigned k = 1; k < level_fields(level); ++k) target[k] = child[k];
              }
            }
            for (unsigned r = lid; r < NRESTBINS; r += lsz) bin_head[r] = 0;
            sycl::group_barrier(it.get_group());
            if (!valid[0]) continue;

            const uint32_t pb = next_bucket[2u * ni];
            const unsigned parent_level = level - 1u;
            uint32_t cnt = d_nslots[(size_t)parent_level * NBUCKETS + pb];
            if (cnt > slot_capacity) cnt = slot_capacity;
            const unsigned parent_u32 = level_u32(parent_level, GPU_COMPACT);
            for (unsigned s = lid; s < cnt; s += lsz) {
              size_t record_pos = (size_t)pb * slot_capacity + s;
#if defined(MOM_ZELHASH_CUDA_TILES)
              if constexpr (GPU_COMPACT) record_pos = cuda_record_pos(pb, s);
#endif
              const uint32_t* record = lv.level[parent_level] + record_pos * parent_u32;
              uint32_t rb;
#if defined(MOM_ZELHASH_CUDA_TILES)
              if constexpr (GPU_COMPACT)
                rb = parent_level == 0u ? ((record[0] >> 25) | (((record[1] >> 25) & 0x1fu) << 7))
                                        : stored_rest(record[0]);
              else
#endif
                rb = parent_level == 0u ? field_rest(record[0]) : stored_rest(record[0]);
              const uint32_t previous = slm_atomic_u32(bin_head[rb]).exchange(s + 1u);
              bin_next[s] = (uint16_t)previous;
            }
            sycl::group_barrier(it.get_group());

            for (unsigned s = lid; s < cnt; s += lsz) {
              size_t a_pos = (size_t)pb * slot_capacity + s;
#if defined(MOM_ZELHASH_CUDA_TILES)
              if constexpr (GPU_COMPACT) a_pos = cuda_record_pos(pb, s);
#endif
              const uint32_t* a = lv.level[parent_level] + a_pos * parent_u32;
              for (uint32_t link = bin_next[s]; link != 0; link = bin_next[link - 1u]) {
                const unsigned t = link - 1u;
                size_t b_pos = (size_t)pb * slot_capacity + t;
#if defined(MOM_ZELHASH_CUDA_TILES)
                if constexpr (GPU_COMPACT) b_pos = cuda_record_pos(pb, t);
#endif
                const uint32_t* b = lv.level[parent_level] + b_pos * parent_u32;
                bool match = true;
                for (unsigned k = 0; k < level_fields(level); ++k) {
                  if ((loadFollower<GPU_COMPACT>(a, parent_level, k) ^ loadFollower<GPU_COMPACT>(b, parent_level, k)) !=
                      target[k]) {
                    match = false;
                    break;
                  }
                }
                if (match) slm_atomic_u32(found[0]).exchange((s << 16) | t);
              }
            }
            sycl::group_barrier(it.get_group());
            if (lid == 0) {
              if (found[0] == 0xffffffffu) valid[0] = 0;
              else {
                next_slot[2u * ni] = found[0] >> 16;
                next_slot[2u * ni + 1u] = found[0] & 0xffffu;
              }
            }
            sycl::group_barrier(it.get_group());
          }
          if (!valid[0]) break; // Rejected trees can leave the next level only partly initialized.
          node_count *= 2u;
          for (unsigned i = lid; i < node_count; i += lsz) {
            node_bucket[i] = next_bucket[i];
            node_slot[i] = next_slot[i];
          }
          sycl::group_barrier(it.get_group());
#if defined(MOM_ZELHASH_CUDA_TILES)
          // A tree that reaches one record twice repeats its leaves, so it cannot be a proof. Nearly every zero
          // pair is of this kind (tens per header against a handful of real candidates) and half of them already
          // share a level-2 record: drop one as soon as two of its nodes coincide, before its remaining joins and
          // leaf lookups.
          if constexpr (GPU_COMPACT) {
            if (lid == 0 && valid[0]) {
              for (unsigned i = 0; i < node_count; ++i)
                for (unsigned j = i + 1; j < node_count; ++j)
                  if (node_bucket[i] == node_bucket[j] && node_slot[i] == node_slot[j]) valid[0] = 0;
            }
            sycl::group_barrier(it.get_group());
          }
#endif
        }

        constexpr unsigned PROOF = 1u << K;
        if (lid < PROOF && valid[0]) {
          const size_t leaf_pos = (size_t)node_bucket[lid] * slot_capacity + node_slot[lid];
#if defined(MOM_EQ_ALIGNED_GPU_RECORDS)
          if constexpr (GPU_COMPACT) {
#if defined(MOM_EQ_FORWARD_MAP) && defined(MOM_ZELHASH_CUDA_TILES)
            // The record keeps the leaf index's low 16 bits; its forward-map entry is one of 1024.
            const uint32_t* leaf = lv.level[0] + cuda_record_pos(node_bucket[lid], node_slot[lid]) * level_u32(0, true);
            next_bucket[lid] = compact_l0_index_low(leaf);
            next_slot[lid] = 0xffffffffu;
#elif defined(MOM_EQ_FORWARD_MAP)
            // Generation stores a coalesced leaf->position map. Keep the physical position as
            // the recovery target; a single linear inversion pass resolves all final leaves together.
            next_slot[lid] = (node_bucket[lid] << 14) | node_slot[lid];
#else
            next_slot[lid] = lv.l0_index[leaf_pos];
#endif
          } else
#endif
          {
            const uint32_t* leaf = lv.level[0] + leaf_pos * level_u32(0, GPU_COMPACT);
            next_slot[lid] = dense_l0_load_index(leaf);
          }
        }
        sycl::group_barrier(it.get_group());
#if defined(MOM_EQ_FORWARD_MAP) && defined(MOM_ZELHASH_CUDA_TILES)
        if constexpr (GPU_COMPACT) {
          if (valid[0]) {
            // 16 leaves x 1024 candidate hashes; exactly one entry matches each leaf's position key.
            for (unsigned i = lid; i < PROOF * 1024u; i += lsz) {
              const unsigned leaf_i = i >> 10, high = i & 1023u;
              const uint32_t low = next_bucket[leaf_i];
              const uint32_t index = ((high << 14) | (low >> 2)) * INDICES_PER_HASH + (low & 3u);
              if (lv.l0_index[index] == ((node_bucket[leaf_i] << 14) | node_slot[leaf_i])) next_slot[leaf_i] = index;
            }
          }
          sycl::group_barrier(it.get_group());
        }
#endif
        if (lid == 0 && valid[0]) {
          bool distinct = true;
          for (unsigned i = 0; i < PROOF; ++i)
            for (unsigned j = i + 1; j < PROOF; ++j)
              if (next_slot[i] == next_slot[j]) distinct = false;
          if (distinct) {
            const uint32_t idx = dev_atomic_u32(d_cand_count[0]).fetch_add(1u);
            if (idx < cand_cap)
              for (unsigned i = 0; i < PROOF; ++i) d_cand[idx].leaves[i] = next_slot[i];
          }
        }
        sycl::group_barrier(it.get_group());
      }
    });
  });
}

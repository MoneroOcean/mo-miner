// Both searches fold the same three DAG items. NVPTX batches 48 independent loads to hide
// latency (+19% on L4). Streaming three words at a time avoids the private-memory spill on Intel.
template <bool Full, bool Prefetch>
inline void fish_mix_round(uint32_t mix[32], const uint64_t* __restrict cache,
                           const uint64_t* __restrict dag, uint32_t p0, uint32_t p1, uint32_t p2) {
  uint64_t item0[16], item1[16], item2[16];
  if constexpr (!Full) {
    fish_dataset_item(cache, p0, item0);
    fish_dataset_item(cache, p1, item1);
    fish_dataset_item(cache, p2, item2);
  }
#if defined(__NVPTX__)
  else {
    const auto* q0 = dag + static_cast<size_t>(p0) * 16;
    const auto* q1 = dag + static_cast<size_t>(p1) * 16;
    const auto* q2 = dag + static_cast<size_t>(p2) * 16;
    if constexpr (Prefetch) {
      fish_dag_prefetch(q0);
      fish_dag_prefetch(q1);
      fish_dag_prefetch(q2);
    }
    for (unsigned j = 0; j < 16; ++j) item0[j] = fish_dag_ld(q0 + j);
    for (unsigned j = 0; j < 16; ++j) item1[j] = fish_dag_ld(q1 + j);
    for (unsigned j = 0; j < 16; ++j) item2[j] = fish_dag_ld(q2 + j);
  }
#endif
  for (unsigned j = 0; j < 16; ++j) {
    const auto word = [&](uint32_t page, const uint64_t item[16]) {
#if !defined(__NVPTX__)
      if constexpr (Full) return fish_dag_ld(dag + static_cast<size_t>(page) * 16 + j);
#endif
      return item[j];
    };
    const uint64_t current = mix[2 * j] | (static_cast<uint64_t>(mix[2 * j + 1]) << 32);
    const uint64_t next = fish_mix_word(current, word(p0, item0), word(p1, item1), word(p2, item2));
    mix[2 * j] = static_cast<uint32_t>(next);
    mix[2 * j + 1] = static_cast<uint32_t>(next >> 32);
  }
}

inline void fish_collapse_mix(const uint32_t mix[32], uint8_t hash[32]) {
  for (unsigned i = 0; i < 32; i += 4)
    store32_le_dev(hash + i, fish_fold(mix[i], mix[i + 1], mix[i + 2], mix[i + 3]));
}

template <bool FULL> class FishKernel;

// Search kernel. FULL=true: gather 128B items from the prebuilt 4.6 GB DAG (fast, mining/bench).
// FULL=false: recompute each item from the 72 MB light cache (lazy; validation / low-mem only).
// The nonce and target use the same byte order: BE for live Iron Fish, LE for the short vector.
template <bool FULL>
static sycl::event
submit_fishhash_search(sycl::queue& q, const uint8_t* d_input, unsigned input_size,
                       uint64_t start_nonce,
                       const uint64_t* __restrict d_cache, const uint64_t* __restrict d_dag,
                       uint32_t intensity, const uint8_t* d_target, FishResult* d_result,
                       bool is_test, unsigned nonce_off, bool bigEndian) {
  constexpr unsigned WG = 128; // Latency-bound gathers benefit from more in-flight subgroups.
  const size_t global = mom_round_up_size(intensity, WG);
  return q.submit([&](sycl::handler& h) {
    h.parallel_for<FishKernel<FULL>>(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const uint32_t gid = (uint32_t)it.get_global_id(0);
          if (gid >= intensity)
            return;
          const uint64_t nonce = start_nonce + gid;

          uint8_t header[180];
          const unsigned hlen = input_size <= 180 ? input_size : 180;
          for (unsigned i = 0; i < hlen; ++i)
            header[i] = d_input[i];
          if (bigEndian)
            for (unsigned i = 0; i < 8; ++i)
              header[nonce_off + i] = (uint8_t)(nonce >> (8 * (7 - i))); // BE (Iron Fish @172)
          else
            for (unsigned i = 0; i < 8; ++i)
              header[nonce_off + i] = (uint8_t)(nonce >> (8 * i)); // LE (offline test @32)

          uint8_t seed[64];
          blake3_dev(seed, 64, header, hlen);

          // mix(1024b) = {seed, seed} as 32 u32
          uint32_t mix[32];
          for (unsigned i = 0; i < 16; ++i)
            mix[i] = load32_le_dev(seed + 4 * i);
          for (unsigned i = 0; i < 16; ++i)
            mix[16 + i] = mix[i];

          const uint32_t M = (uint32_t)FULL_DATASET_NUM_ITEMS;
          for (int i = 0; i < NUM_DATASET_ACCESSES; ++i) {
            const uint32_t p0 = mix[0] % M, p1 = mix[4] % M, p2 = mix[8] % M;
            fish_mix_round<FULL, false>(mix, d_cache, d_dag, p0, p1, p2);
          }
          uint8_t mix_hash[32];
          fish_collapse_mix(mix, mix_hash);
          uint8_t final_data[96];
          for (unsigned i = 0; i < 64; ++i)
            final_data[i] = seed[i];
          for (unsigned i = 0; i < 32; ++i)
            final_data[64 + i] = mix_hash[i];
          uint8_t final_hash[32];
          blake3_dev(final_hash, 32, final_data, 96);

          const bool hit = bigEndian ? mom_meets_target_be(final_hash, d_target)
                                     : mom_meets_target_le(final_hash, d_target);
          if ((is_test && gid == 0) || hit)
            mom_store_pow_hit(d_result, nonce, final_hash);
        });
  });
}

// ---- KarlsenHashV2 (FishHashPlus): SAME 4.6 GB DAG, different index derivation + BLAKE3 wrapping.
// powHash = BLAKE3_32(prePow(32)||ts(8 LE)||32 zeros||nonce(8 LE), 80B); seed = powHash(32)||zeros(32);
// mix = seed||seed; 32 rounds (mixGroup-fold index); collapse 32->8 u32; final = BLAKE3_32(mix_hash).
// Input = 80-byte Kaspa-style blob, 8-byte nonce at offset 72.
template <bool FULL> class KarlsenKernel;
// Submit the scalar KarlsenHashV2 search: one nonce per work-item over the full DAG (FULL) or
// light-cache rows derived on the fly for short offline vectors.
template <bool FULL>
static sycl::event submit_karlsenhashv2_search(
    sycl::queue& q, const uint8_t* d_input, unsigned input_size, uint64_t start_nonce,
    const uint64_t* __restrict d_cache, const uint64_t* __restrict d_dag, uint32_t intensity,
    const uint8_t* d_target, FishResult* d_result, bool is_test) {
  constexpr unsigned WG = 128;
  const size_t global = mom_round_up_size(intensity, WG);
  return q.submit([&](sycl::handler& h) {
    h.parallel_for<KarlsenKernel<FULL>>(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const uint32_t gid = (uint32_t)it.get_global_id(0);
          if (gid >= intensity)
            return;
          const uint64_t nonce = start_nonce + gid;

          uint8_t pre[80];
          for (unsigned i = 0; i < 80; ++i)
            pre[i] = (i < input_size) ? d_input[i] : 0;
          for (unsigned i = 0; i < 8; ++i)
            pre[72 + i] = (uint8_t)(nonce >> (8 * i)); // nonce@72 LE

          uint8_t powh[32];
          blake3_dev(powh, 32, pre, 80);

          uint32_t mix[32]; // seed = powHash(32) || zeros(32); mix = seed||seed
          for (unsigned i = 0; i < 8; ++i)
            mix[i] = load32_le_dev(powh + 4 * i);
          for (unsigned i = 8; i < 16; ++i)
            mix[i] = 0;
          for (unsigned i = 0; i < 16; ++i)
            mix[16 + i] = mix[i];

          const uint32_t M = (uint32_t)FULL_DATASET_NUM_ITEMS;
          for (uint32_t rnd = 0; rnd < (uint32_t)NUM_DATASET_ACCESSES; ++rnd) {
            uint32_t mg[8];
            for (unsigned c = 0; c < 8; ++c)
              mg[c] = mix[4 * c] ^ mix[4 * c + 1] ^ mix[4 * c + 2] ^ mix[4 * c + 3];
            const uint32_t p0 = (mg[0] ^ mg[3] ^ mg[6]) % M;
            const uint32_t p1 = (mg[1] ^ mg[4] ^ mg[7]) % M;
            const uint32_t p2 = (mg[2] ^ mg[5] ^ rnd) % M;
            fish_mix_round<FULL, true>(mix, d_cache, d_dag, p0, p1, p2);
          }
          uint8_t mix_hash[32];
          fish_collapse_mix(mix, mix_hash);
          uint8_t final_hash[32];
          blake3_dev(final_hash, 32, mix_hash, 32);

          if ((is_test && gid == 0) || mom_meets_target_le(final_hash, d_target))
            mom_store_pow_hit(d_result, nonce, final_hash);
        });
  });
}

// ---- Cooperative full-DAG search ---------------------------------------------------------------
// A scalar work-item owns all 16 u64 mix elements in the portable path above. On a random 4.6-GiB
// DAG that creates a long 48-load dependency window and a large register footprint. The production
// path instead maps one hash to a logical 16-lane team: each lane owns one u64 mix element and the
// three 128-byte DAG records are loaded as three coalesced 16-lane transactions. CUDA and RDNA run
// two teams per native 32-lane warp/wave; Intel requests a native 16-lane subgroup. Only the three
// data-dependent record indices cross lanes, through native shuffle/select operations.
constexpr unsigned FISH_TEAM = 16;
constexpr unsigned FISH_STAGE_BYTES = 96; // a team's 64-byte seed, then its 32-byte collapsed mix

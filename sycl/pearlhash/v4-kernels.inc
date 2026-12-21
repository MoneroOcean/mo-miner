// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
//
// PearlHash certificate V4 (FP8) device producers, portable SYCL for every target: value-plane leaf CVs, noise lines
// and the attempt keys (the noisy quantizer uses the MMA and lives in v4-search.inc). Each mirrors its v4-host.inc
// counterpart entry for entry. Needs v4.h, blake3.inc and matrix.inc (pearlhash_chunk_cv_streamed, reduce_tree).
// All pointers are device USM; `bad` collects any non-finite value the protocol would reject, and the caller discards
// the attempt when it is set.

namespace pearlhash_v4 {

// Leaf CVs of operand `side`'s value plane (rows x k int8 codes, row-major) under its Merkle key. k is a multiple of
// 1024, so every 1024-byte chunk lies inside one row. With a cached prefix, refresh only the final leaf of each row
// and pack a second copy of those CVs for one contiguous transfer to the host.
inline sycl::event leaf_cvs(sycl::queue& q, const uint8_t* const magnitudes, const uint32_t k, const uint32_t seed,
                            const uint32_t side, const uint32_t rows, const uint8_t* const key, uint8_t* const cvs,
                            const uint32_t pattern, uint8_t* const tails = nullptr) {
  const uint32_t per_row = k / 1024;
  const size_t count = tails ? rows : size_t(rows) * per_row;
  return q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    const size_t chunk = tails ? (id[0] + 1) * per_row - 1 : id[0];
    const uint32_t row_key = row_hash(seed, side, uint32_t(chunk / per_row));
    uint32_t j = uint32_t(chunk % per_row) * 1024;
    pearlhash_chunk_cv_streamed(1024, uint64_t(chunk), key, cvs + chunk * 32,
                                [&] { return uint8_t(operand_value(magnitudes, k, row_key, j++, pattern, side)); });
    if (tails)
      for (uint32_t i = 0; i < 32; i++) tails[id[0] * 32 + i] = cvs[chunk * 32 + i];
  });
}

// Leaf CVs of a unit-scale plane (scale_plane in v4-host.inc): `chunks` whole 1024-byte chunks of 0x80 0x3f, which
// differ only in their chunk index.
inline sycl::event scale_leaf_cvs(sycl::queue& q, const size_t chunks, const uint8_t* const key, uint8_t* const cvs) {
  return q.parallel_for(sycl::range<1>(chunks), [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    uint32_t t = 0;
    pearlhash_chunk_cv_streamed(1024, uint64_t(id[0]), key, cvs + id[0] * 32,
                                [&] { return uint8_t(t++ & 1 ? 0x3f : 0x80); });
  });
}

// Noise lines [0, count) of (side, factor) under line_key, kRank E4M3 codes each.
inline sycl::event noise_lines(sycl::queue& q, const uint8_t* const line_key, const uint8_t side, const uint8_t factor,
                               const uint32_t count, uint8_t* const out, uint32_t* const bad) {
  return q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
    const uint32_t line = uint32_t(id[0]);
    uint8_t material[64] = {side, factor, uint8_t(line), uint8_t(line >> 8), uint8_t(line >> 16), uint8_t(line >> 24)};
    uint8_t xof[32];
    pearlhash_b3::chunk_cv(material, 64, 0, line_key, xof, true);
    if (!noise_line(xof, out + size_t(line) * kRank)) *bad = 1;
  });
}

// Byte offsets of the per-job transcript constants attempt_keys reads (job_constants() in v4-dispatch.inc).
constexpr uint32_t kConstScalesRootA = 0, kConstKeyA = 32, kConstSeedB = 64, kConstSeedALabelKey = 96,
                   kConstParamsA = 128, kConstLineLabel = 160, kConstJackpotLabel = 192, kConstBytes = 224;
constexpr uint32_t kParamsBytes = 9, kLineLabelBytes = 23, kJackpotLabelBytes = 20;

// A's noise-line key and the jackpot key of one attempt from A's values root, on the device so an attempt never
// waits for the host: H_A = keyed(values_root || scales_root), seed A = labelled(H_A || seed B || key A || params A),
// then the two seed-A subkeys (derive_seeds on the host).
inline sycl::event attempt_keys(sycl::queue& q, const uint8_t* const constants, const uint8_t* const root,
                                uint8_t* const line_key, uint8_t* const jackpot_key) {
  return q.single_task([=]() MOM_SYCL_KERNEL_ARGS_RESTRICT {
    uint8_t message[96 + kParamsBytes], hash_a[32], seed_a[32];
    for (int i = 0; i < 32; i++) message[i] = root[i], message[32 + i] = constants[kConstScalesRootA + i];
    pearlhash_b3::b3(message, 64, constants + kConstKeyA, hash_a);
    for (int i = 0; i < 32; i++) {
      message[i] = hash_a[i];
      message[32 + i] = constants[kConstSeedB + i];
      message[64 + i] = constants[kConstKeyA + i];
    }
    for (uint32_t i = 0; i < kParamsBytes; i++) message[96 + i] = constants[kConstParamsA + i];
    pearlhash_b3::b3(message, sizeof(message), constants + kConstSeedALabelKey, seed_a);
    pearlhash_b3::b3(constants + kConstLineLabel, kLineLabelBytes, seed_a, line_key);
    pearlhash_b3::b3(constants + kConstJackpotLabel, kJackpotLabelBytes, seed_a, jackpot_key);
  });
}

} // namespace pearlhash_v4

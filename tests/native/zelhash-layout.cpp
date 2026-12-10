// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <utility>
#include <vector>

#include "../../sycl/blake2b.h"
#include "../../sycl/equihash-core.h"

constexpr unsigned EQUIHASH_ROW_LEN = 20;
namespace mom_zelhash {
// Source fragments deliberately follow their producer dependency order.
// clang-format off
#include "zelhash_layout_math.inc"
#include "../../sycl/zelhash/blake2b.inc"
// clang-format on

#if defined(MOM_EQ_ALIGNED_GPU_RECORDS)
// Record arithmetic uses the exact source body; this scalar boundary does not prove vector lowering.
inline void store_aligned_u32x4(uint32_t* out, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  out[0] = a;
  out[1] = b;
  out[2] = c;
  out[3] = d;
}
#include "zelhash_compact_store.inc"
#endif
} // namespace mom_zelhash

using namespace mom_zelhash;
static unsigned assertions = 0;
static void require(bool condition, const char* message) {
  ++assertions;
  if (condition) return;
  std::fprintf(stderr, "ZelHash layout regression: %s\n", message);
  std::abort();
}
static uint32_t random_word() {
  static uint32_t state = 0xa3c59ac3u;
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

template <bool GPU_COMPACT>
static uint32_t recover_leaf(const std::vector<uint32_t>& records, const std::vector<uint32_t>& index, uint32_t bucket,
                             uint32_t slot, unsigned slot_capacity, bool valid_input = true,
                             uint32_t* low_index = nullptr) {
  constexpr unsigned PROOF = 1u << K;
  const unsigned lid = 0;
  const uint32_t valid[] = {valid_input};
  const uint32_t node_bucket[] = {bucket}, node_slot[] = {slot};
  uint32_t next_slot[] = {0xabcdef12u};
  [[maybe_unused]] uint32_t next_bucket[] = {0xabcdef12u};
  struct Levels {
    const uint32_t* level[1];
    const uint32_t* l0_index;
  };
  const Levels lv = {{records.data()}, index.data()};
#include "zelhash_recovery_leaf.inc"
  if (low_index) *low_index = next_bucket[0];
  return next_slot[0];
}

static void test_layout() {
  require(N == 125 && K == 4 && NUM_ENTRIES == (1ull << 26), "consensus constants");
  require(MAX_SLOTS < (1u << 14) && MAX_SLOTS % 16 == 0, "encoded slot width");
  require(NBUCKETS < (1u << 16), "encoded bucket width");
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  require(MAX_SLOTS == 6144 && NBUCKETS == 11799 && NRESTBINS == 2844 && ROUND_WG == 1024,
          "ACPP CUDA tiled rounds in 48-KiB 1024-lane work-groups");
#elif defined(MOM_SYCL_HAS_CUDA)
  require(MAX_SLOTS == 8192 && NBUCKETS == 8759, "native CUDA geometry preserved");
#elif defined(MOM_SYCL_HAS_HIP)
  require(MAX_SLOTS == 8464 && NBUCKETS == 8192, "HIP geometry preserved");
#elif defined(MOM_SYCL_ADAPTIVECPP)
  require(MAX_SLOTS == 8704 && NBUCKETS == 8192, "ACPP geometry preserved");
#else
  require(MAX_SLOTS == 4480 && NBUCKETS == 16384, "native/portable geometry preserved");
#endif
  for (uint32_t field : {0u, 1u, NBUCKETS - 1u, NBUCKETS, 0x1ffffffu}) {
    require(field_bucket(field) < NBUCKETS && field_rest(field) < NRESTBINS, "field bounds");
    require(field_from_parts(field_bucket(field), field_rest(field)) == field, "field roundtrip");
  }
  for (unsigned sample = 0; sample < 10000; ++sample) {
    uint32_t fields[5];
    for (auto& field : fields) field = random_word() & 0x1ffffffu;
    const uint32_t leaf = random_word() & 0x3ffffffu;
    uint32_t record[5];
    dense_l0_store(record, fields, leaf);
    require((record[0] & 0x1ffffffu) == fields[0], "dense active field");
    require(dense_l0_load_index(record) == leaf, "dense 26-bit leaf roundtrip");
    for (unsigned k = 0; k < 4; ++k) {
      require(loadFollower<false>(record, 0, k) == fields[k + 1], "dense followers");
      require(loadFollower<false>(fields, 1, k) == fields[k + 1], "later-level followers");
    }
#if defined(MOM_EQ_ALIGNED_GPU_RECORDS)
    uint32_t compact[4];
    dense_l0_store_compact(compact, fields, leaf);
    require(collision_rest<0, true>(compact) == field_rest(fields[0]), "compact rest");
    for (unsigned k = 0; k < 4; ++k) require(loadFollower<true>(compact, 0, k) == fields[k + 1], "compact followers");
#if defined(MOM_ZELHASH_CUDA_TILES)
    require(compact_l0_index_low(compact) == (leaf & 0xffffu), "compact low leaf-index bits");
#endif
#endif
  }
  for (uint32_t leaf : {0u, 7u, 8u, 0x3ffffffu}) {
    const uint32_t fields[5] = {0x1ffffffu, 0x1ffffffu, 0x1ffffffu, 0x1ffffffu, 0x1ffffffu};
    uint32_t record[5];
    dense_l0_store(record, fields, leaf);
    require(dense_l0_load_index(record) == leaf, "boundary leaf roundtrip");
  }
#if defined(MOM_ZELHASH_CUDA_TILES)
  std::vector<bool> seen(static_cast<size_t>(64) * NBUCKETS);
  for (uint32_t slot = 0; slot < 64; ++slot)
    for (uint32_t bucket = 0; bucket < NBUCKETS; ++bucket) {
      const size_t physical = cuda_record_pos(bucket, slot);
      require(physical < seen.size() && !seen[physical], "CUDA tile bijection");
      seen[physical] = true;
    }
  require(cuda_record_pos(NBUCKETS - 1, MAX_SLOTS - 1) + 1 == static_cast<size_t>(NBUCKETS) * MAX_SLOTS,
          "last CUDA slot extent");
#endif
#if defined(MOM_SYCL_HAS_CUDA)
  // Packed level 2 of the direct rounds: both followers, the exact bin and two parent-bucket bits in eight bytes.
  for (unsigned sample = 0; sample < 10000; ++sample) {
    const uint32_t rest = random_word() % NRESTBINS, parent = random_word() % NBUCKETS;
    const uint32_t f3 = random_word() & 0x1ffffffu, f4 = random_word() & 0x1ffffffu;
    const uint32_t w0 = packed_level2_w0(rest, f3), w1 = packed_level2_w1(rest, f4, parent);
    require(high_bits_rest(w0, w1) == rest && (w0 & 0x1ffffffu) == f3 && (w1 & 0x1ffffffu) == f4, "packed level 2");
    require((w1 >> 30) == (parent & 3u), "packed level-2 parent bits");
  }
  require(PARENT_SNAP_ROWS * PARENT_SNAP >= NBUCKETS && (PARENT_SNAP_ROWS - 1u) * PARENT_SNAP < NBUCKETS,
          "one counter row per PARENT_SNAP groups");
  // Neighbouring slots of a bucket and one slot of neighbouring buckets (what a time window holds) spread over the
  // tag space: 1024 keys leave at least 1000 distinct 16-bit tags (about 1016 for uniform tags).
  require(PARENT_TAG_BITS == 16u && PARENT_TAG_WORDS * 32u == 1u << PARENT_TAG_BITS, "one bitmap bit per tag");
  for (uint32_t bucket : {0u, 4321u, NBUCKETS - 2u}) {
    std::vector<bool> tags(1u << PARENT_TAG_BITS);
    unsigned distinct = 0;
    for (uint32_t step = 0; step < 512; ++step)
      for (const uint32_t key_bucket : {bucket, (bucket + step + 1u) % NBUCKETS}) {
        const uint32_t tag = parent_tag(key_bucket, key_bucket == bucket ? 3000u + step : 3000u);
        require(tag < tags.size(), "parent tag range");
        distinct += !tags[tag];
        tags[tag] = true;
      }
    require(distinct >= 1000, "parent tags spread over a time window");
  }
#endif
  const unsigned capacity = 16;
  const unsigned bucket = 2, slot = 7;
  const size_t position = static_cast<size_t>(bucket) * capacity + slot;
  std::vector<uint32_t> records((position + 1) * level_u32(0, false));
  std::vector<uint32_t> indices(position + 1, 123456u);
  const uint32_t fields[5] = {};
  dense_l0_store(records.data() + position * level_u32(0, false), fields, 7654321u);
  require(recover_leaf<false>(records, indices, bucket, slot, capacity) == 7654321u,
          "noncompact recovery reads embedded index");
  require(recover_leaf<false>(records, indices, bucket, slot, capacity, false) == 0xabcdef12u,
          "invalid node does not touch leaf");
#if defined(MOM_EQ_ALIGNED_GPU_RECORDS)
#if defined(MOM_EQ_FORWARD_MAP) && defined(MOM_ZELHASH_CUDA_TILES)
  {
    // The leaf's tiled compact record yields its low 16 index bits; the 1024-entry map search is device code.
    const size_t compact_position = cuda_record_pos(bucket, slot);
    std::vector<uint32_t> compact_records((compact_position + 1) * level_u32(0, true));
    const uint32_t leaf_fields[5] = {1u, 2u, 3u, 4u, 5u};
    dense_l0_store_compact(compact_records.data() + compact_position * level_u32(0, true), leaf_fields, 0x2b5a3c7u);
    uint32_t low = 0;
    require(recover_leaf<true>(compact_records, {}, bucket, slot, capacity, true, &low) == 0xffffffffu &&
                low == (0x2b5a3c7u & 0xffffu),
            "CUDA recovery takes the record's low leaf-index bits");
    require(recover_leaf<true>({}, {}, NBUCKETS - 1u, MAX_SLOTS - 1u, MAX_SLOTS, false) == 0xabcdef12u,
            "invalid compact node does not touch the leaf");
  }
#elif defined(MOM_EQ_FORWARD_MAP)
  require(recover_leaf<true>(records, indices, bucket, slot, capacity) == (bucket << 14 | slot),
          "CUDA recovery produces forward inversion target");
  for (const auto& [edge_bucket, edge_slot] : {std::pair{0u, 0u}, std::pair{NBUCKETS - 1u, MAX_SLOTS - 1u}}) {
    const auto key = recover_leaf<true>({}, {}, edge_bucket, edge_slot, MAX_SLOTS);
    require((key >> 14) == edge_bucket && (key & 0x3fffu) == edge_slot && key != 0xffffffffu,
            "forward recovery boundary key and sentinel separation");
  }
  require(recover_leaf<true>({}, {}, NBUCKETS - 1u, MAX_SLOTS - 1u, MAX_SLOTS, false) == 0xabcdef12u,
          "invalid compact node does not touch forward target");
#else
  require(recover_leaf<true>(records, indices, bucket, slot, capacity) == indices[position],
          "ACPP compact recovery reads separate index");
#endif
#endif
}

static void test_hash() {
  for (unsigned header_case = 0; header_case < 8; ++header_case) {
    uint8_t header[140];
    for (auto& byte : header) byte = static_cast<uint8_t>(random_word());
    const BaseState base = make_base_state(header);
    B2bPair paired[8];
    for (unsigned i = 0; i < 8; ++i)
      paired[i] = {static_cast<uint32_t>(base.h[i]), static_cast<uint32_t>(base.h[i] >> 32)};
    const B2bPair m0 = {load32_le_dev(base.pending), load32_le_dev(base.pending + 4)};
    const B2bPair m1 = {load32_le_dev(base.pending + 8), 0};
    for (uint32_t hash_index : {0u, 1u, 15u, 16u, 31u, 0xffffffu}) {
      uint32_t native[16], pairs[16];
      stock_hash_words(base.h, base.pending, hash_index, native);
      stock_hash_words_pair(paired, m0, m1, hash_index, pairs);
      require(std::equal(native, native + 16, pairs), "pair hash equals u64 reference");
      // AdaptiveCpp CUDA's tail-hash gen-fill (generation.inc TAIL_HASH) with the same arguments.
      uint64_t digest[8];
      mom_equihash::hash_words_from_tail<void>(base.h, (uint64_t)m0.lo | ((uint64_t)m0.hi << 32), m1.lo, hash_index,
                                               digest);
      for (unsigned word = 0; word < 8; ++word)
        require(native[2 * word] == (uint32_t)digest[word] && native[2 * word + 1] == (uint32_t)(digest[word] >> 32),
                "Equihash tail hash equals u64 reference");
    }
    for (unsigned block = 0; block < 4; ++block) {
      uint32_t accumulated[16] = {};
      for (unsigned lane = 0; lane < 16; ++lane) {
        const uint32_t g = block * 16 + lane;
        uint32_t stock[16], naive[16], masked[16];
        stock_hash_words_pair(paired, m0, m1, g, stock);
        for (unsigned word = 0; word < 16; ++word) accumulated[word] += stock[word];
        std::copy(accumulated, accumulated + 16, masked);
        for (unsigned word : {3u, 7u, 11u, 15u}) masked[word] &= 0xf8ffffffu;
        zelhash_twist_naive(base.h, base.pending, g, naive);
        require(std::equal(masked, masked + 16, naive), "16-hash u32 prefix equals naive twist");
        for (unsigned sub = 0; sub < 4; ++sub) {
          uint32_t fields[5], reference_fields[5];
          uint8_t row[20];
          words_to_fields_25(masked + 4 * sub, fields);
          entry_row_naive(base.h, base.pending, g * 4 + sub, row);
          row_to_fields(row, reference_fields);
          require(std::equal(fields, fields + 5, reference_fields), "word slicer equals expanded row");
        }
      }
    }
  }
}

int main() {
  test_layout();
  test_hash();
  std::printf("ZelHash source-bound CPU layout/recovery/hash passed: %u assertions\n", assertions);
}

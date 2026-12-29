// Copyright GNU GPLv3 (c) 2026 MoneroOcean Host-only regression for cached PearlHash Merkle leaves.
#include "hex-fixture.h"
#include "pearlhash-input-reference.h"
#include "test-check.h"
#include <numeric>

namespace mom_pearlhash {

static size_t checked_elements(const int rows, const int columns, const char*) {
  if (rows <= 0 || columns <= 0) throw std::string("invalid dimensions");
  const size_t row_count = static_cast<size_t>(rows), column_count = static_cast<size_t>(columns);
  if (row_count > SIZE_MAX / column_count) throw std::string("invalid dimensions");
  return row_count * column_count;
}

static size_t checked_chunk_count(const size_t bytes, const char*) {
  const size_t chunks = bytes / 1024 + (bytes % 1024 != 0);
  if (chunks > static_cast<size_t>(std::numeric_limits<int>::max())) throw std::string("invalid chunk count");
  return chunks;
}

static inline int8_t gv(uint32_t seed, uint32_t idx, bool positive_inputs = false, bool seed_prefix_inputs = false) {
  // Only the compact raw solver uses this legal stream. Legacy native inputs
  // remain the hashed 63/64 stream, rather than inheriting a new seed contract.
  return positive_inputs && seed_prefix_inputs ? qualified_gv(seed, idx) : old_gv(seed, idx, positive_inputs);
}

#include "../../sycl/pearlhash/host.inc"

} // namespace mom_pearlhash
#include "pearlhash-leaves.h"

namespace mom_pearlhash {

constexpr uint32_t seed = 0x12345678u;

struct Opening {
  int m, n, k;
  const uint8_t* key;
  ProofAxis rows, cols;

  // Compare both serialization paths at the same canonical origins, sharing the cached leaves across origins.
  bool matches(uint32_t expected, std::initializer_list<std::pair<int, int>> origins, bool positive = false,
               bool compareReference = false) const {
    const auto a = leaf_cvs('A', seed, m, n, k, key, positive);
    const auto b = leaf_cvs('B', seed, m, n, k, key, positive);
    for (const auto& [r, c] : origins) {
      uint32_t f1 = 0, f2 = 0;
      const auto fresh = build_plain_proof(seed, m, n, k, 128, key, r, c, &f1, nullptr, nullptr, rows, cols, positive);
      const auto cached = build_plain_proof(seed, m, n, k, 128, key, r, c, &f2, &a, &b, rows, cols, positive);
      if (fresh.empty() || fresh != cached || f1 != expected || f1 != f2) return false;
      if (compareReference &&
          fresh == build_plain_proof(seed, m, n, k, 128, key, r, c, &f1, nullptr, nullptr, rows, cols, false))
        return false;
    }
    return true;
  }

  bool refused(int r, int c) const {
    uint32_t factor = 0;
    return build_plain_proof(seed, m, n, k, 128, key, r, c, &factor, nullptr, nullptr, rows, cols).empty();
  }
};

// Retaining B must leave A free to advance, preserve seed zero, and keep legacy proof bytes intact.
static bool fixed_b_host_contract() {
  constexpr int m = 64, n = 64, k = 8192, rank = 128;
  constexpr uint32_t a0 = 0x10203040u, a1 = 0x50607080u, b0 = 0u, b1 = 0xfedcba98u;
  uint8_t header[76]{}, key[32]{};
  for (unsigned i = 0; i < sizeof(header); ++i) header[i] = static_cast<uint8_t>(0x21u + i * 29u);
  derive_key(header, k, rank, key, kPairDist8Axis, kPairDist8Axis);
  const auto a0_leaves = leaf_cvs('A', a0, m, n, k, key, true);
  const auto a1_leaves = leaf_cvs('A', a1, m, n, k, key, true);
  const auto b0_leaves = leaf_cvs('B', b0, m, n, k, key, true);
  const auto b1_leaves = leaf_cvs('B', b1, m, n, k, key, true);
  const CV raw_a0 = merged_root(a0_leaves, key), raw_a1 = merged_root(a1_leaves, key);
  const CV raw_b0 = merged_root(b0_leaves, key), raw_b1 = merged_root(b1_leaves, key);
  std::array<uint8_t, 32> cb0{}, cb1{}, ca0{}, ca1{};
  pearlhash_commitment_seed_b(key, raw_b0.data(), n, cb0.data());
  pearlhash_commitment_seed_b(key, raw_b1.data(), n, cb1.data());
  pearlhash_commitment_seed_a(cb0.data(), raw_a0.data(), m, ca0.data());
  pearlhash_commitment_seed_a(cb0.data(), raw_a1.data(), m, ca1.data());
  if (raw_a0 == raw_a1 || raw_b0 == raw_b1 || cb0 == cb1 || ca0 == ca1) return false;
  const auto proof = [&](uint32_t a, const uint32_t* b, bool positive, const std::vector<CV>* left = nullptr,
                         const std::vector<CV>* right = nullptr) {
    uint32_t factor = 0;
    auto bytes = build_plain_proof(a, m, n, k, rank, key, 0, 0, &factor, left, right, kPairDist8Axis, kPairDist8Axis,
                                   positive, b);
    return std::make_pair(std::move(bytes), factor);
  };
  const auto baseline = proof(a0, &b0, true);
  if (baseline.first.empty() || baseline != proof(a0, &b0, true, &a0_leaves, &b0_leaves)) return false;
  const auto changed = [&](const auto& candidate) {
    return !candidate.first.empty() && candidate.first != baseline.first && candidate.second == baseline.second;
  };
  if (!changed(proof(a1, &b0, true, &a1_leaves, &b0_leaves))) return false;
  if (!changed(proof(a0, &b1, true, &a0_leaves, &b1_leaves))) return false;
  for (bool positive : {true, false}) {
    const auto implicit = proof(a0, nullptr, positive);
    if (implicit.first.empty() || implicit != proof(a0, &a0, positive)) return false;
  }
  return true;
}

} // namespace mom_pearlhash

int main() {
  using namespace mom_pearlhash;
  const auto failure = [](int status, const std::string& message) {
    std::fprintf(stderr, "PearlHash %s\n", message.c_str());
    return status;
  };
  if (!fixed_b_host_contract()) return failure(18, "fixed-B host contract failed");
  uint8_t header[76], key[32];
  for (unsigned i = 0; i < sizeof(header); ++i) header[i] = static_cast<uint8_t>(0x31u + i * 17u);
  derive_key(header, 1024, 128, key);

  // A 16-row K8192 opening spans a complete 128-leaf subtree. No siblings below level 7 are needed.
  for (char which : {'A', 'B'}) {
    auto tree = build_layers(which, seed, 512, 64, 64, 8192, key, nullptr);
    tree.erase(tree.begin(), tree.begin() + 7);
    std::vector<int> rows(16);
    std::iota(rows.begin(), rows.end(), 48);
    std::vector<uint8_t> full, suffix;
    ser_matrix_proof(full, which, seed, 64, 64, 8192, key, 8192, rows);
    const auto encode = [&] {
      suffix.clear();
      ser_matrix_proof(suffix, which, seed, 64, 64, 8192, key, 8192, rows, nullptr, false, &tree, false, 7);
    };
    encode();
    if (full != suffix) return 22;
    --rows.front();
    if (!test::throws<std::string>(encode)) return 23;
    ++rows.front();
    tree.front().pop_back();
    if (!test::throws<std::string>(encode)) return 24;
  }

  // Retained top layers must match the separate canonical reduction, including odd carries.
  for (const char which : {'A', 'B'})
    for (const int count : {1, 2, 3, 5, 6, 7, 9, 16, 17, 31, 32, 33, 48, 65, 127, 128, 129}) {
      std::vector<CV> leaves = leaf_cvs(which, seed, count, count, 1024, key);
      const auto layers = build_layers(which, seed, count, count, count, 1024, key, &leaves);
      const CV expected = merged_root(leaves, key), retained = merged_root(layers.back(), key);
      std::vector<uint8_t> encoded;
      ser_matrix_proof(encoded, which, seed, count, count, 1024, key, 1024, {0}, &leaves);
      // One opened 1024-byte leaf: five u64 fields precede the serialized root.
      constexpr size_t root_offset = 1024 + 5 * sizeof(uint64_t);
      if (expected != retained || encoded.size() < root_offset + 32 ||
          std::memcmp(expected.data(), encoded.data() + root_offset, 32) != 0)
        return failure(1, "retained/serialized root mismatch for " + std::to_string(count) + " leaves");
    }

  // These byte fixtures open 16x16 cells at column 8, a non-canonical origin, so bypass the geometry check.
  std::vector<int> rows(16), cols(16);
  std::iota(rows.begin(), rows.end(), 0);
  std::iota(cols.begin(), cols.end(), 8);
  constexpr int shapes[][3] = {{32, 32, 1024}, {24, 24, 1024}, {32, 24, 4160}};
  for (const auto& [m, n, k] : shapes) {
    const auto cached_a = leaf_cvs('A', seed, m, n, k, key);
    const auto cached_b = leaf_cvs('B', seed, m, n, k, key);
    uint32_t regenerated_factor = 0, cached_factor = 0;
    const auto regenerated = build_plain_proof_lists(seed, m, n, k, 128, key, rows, cols, &regenerated_factor);
    const auto cached =
        build_plain_proof_lists(seed, m, n, k, 128, key, rows, cols, &cached_factor, &cached_a, &cached_b);
    if (regenerated != cached || regenerated_factor != cached_factor)
      return failure(1, "cached PlainProof mismatch for " + std::to_string(cached_a.size()) + " leaves");
    if (m == 32 && n == 32 && k == 1024) {
      // Fixed baseline fixture: the default-false proof bytes must remain identical after adding
      // the optional positive family. The digest is BLAKE3 over the complete base64 proof string.
      uint8_t digest[32], expected_digest[32];
      from_hex("ec1f2ea2917644b191fe0a32a57b63b0ec4697bc4f5a09fc6035eb6b4bbeed74", expected_digest);
      pearlhash_b3::b3(reinterpret_cast<const uint8_t*>(regenerated.data()), regenerated.size(), nullptr, digest);
      if (regenerated.size() != 45080 || std::memcmp(digest, expected_digest, 32) != 0)
        return failure(7, "default-false proof bytes changed");
    }
  }

  // Positive mapping is constrained to the signed-safe byte family, while false remains the
  // reference stream. The fixed vectors cover both 63 and 64 without hardware assumptions.
  std::set<int> positive_values;
  for (const uint32_t fixed_seed : {0u, 1u, 0x12345678u, 0xffffffffu})
    for (uint32_t idx = 0; idx < 4096; ++idx) {
      const int reference = static_cast<int>(gv(fixed_seed, idx, false));
      const int positive = static_cast<int>(gv(fixed_seed, idx, true));
      if (reference != static_cast<int>(gv(fixed_seed, idx)) || (positive != 63 && positive != 64))
        return failure(8, "gv mapping changed or escaped [63,64]");
      positive_values.insert(positive);
    }
  if (positive_values != std::set<int>({63, 64})) return failure(9, "positive gv did not exercise both values");
  for (const int value : {63, 64}) {
    for (int first = -32; first <= 31; ++first)
      for (int second = -32; second <= 31; ++second) {
        const int noised = value + first - second;
        if (noised < 0 || noised > 127 || static_cast<int>(static_cast<int8_t>(noised)) != noised)
          return failure(10, "positive noise escaped signed-safe [0,127]");
      }
  }

  // Cached leaves and regeneration must carry the same explicit positive mode and retain the
  // existing adjustment factor. A reference-mode proof with the same key must differ.
  const Opening square{32, 32, 1024, key, kSquareAxis, kSquareAxis};
  if (!square.matches(262144, {{0, 16}}, true, true)) return failure(11, "positive cached/regenerated mode mismatch");

  auto wrong = leaf_cvs('A', seed, 32, 32, 1024, key);
  const auto cached_b = leaf_cvs('B', seed, 32, 32, 1024, key);
  wrong.pop_back();
  uint32_t factor = 0;
  const auto mismatched = [&] { build_plain_proof(seed, 32, 32, 1024, 128, key, 0, 16, &factor, &wrong, &cached_b); };
  if (!test::throws<std::string>(mismatched)) return failure(1, "accepted a cached leaf count mismatch");

  // Compare the literal little-endian config, its independently hashed header, and the default square key.
  using Config = std::array<uint8_t, 52>;
  const auto check_key = [&](int k, const ProofAxis& rows, const ProofAxis& cols, const Config& config, uint8_t* key) {
    uint8_t actual[52], input[128], expected[32], square[32];
    config_bytes(actual, k, 128, rows, cols);
    if (std::memcmp(actual, config.data(), sizeof actual)) return 2;
    derive_key(header, k, 128, key, rows, cols);
    std::memcpy(input, header, sizeof header);
    std::memcpy(input + sizeof header, config.data(), config.size());
    pearlhash_b3::b3(input, sizeof input, nullptr, expected);
    if (std::memcmp(key, expected, sizeof expected)) return 3;
    derive_key(header, k, 128, square);
    const bool is_square = rows == kSquareAxis && cols == kSquareAxis;
    return (std::memcmp(key, square, sizeof square) == 0) == is_square ? 0 : 5;
  };

  // Pattern counts bind the job key before commitments/noise. Contiguous rectangles with the
  // same 256 cells must not share the square proof's key or serialization.
  for (const int rows : {16, 8, 4}) {
    const int cols = 256 / rows;
    uint8_t rectangle_key[32];
    const Opening rectangle{32, 128, 2048, rectangle_key, ProofAxis::make(1, rows), ProofAxis::make(1, cols)};
    Config config{0, 8, 0, 0, 128};
    config[9] = uint8_t(rows - 1);
    config[15] = uint8_t(cols - 1);
    if (int error = check_key(rectangle.k, rectangle.rows, rectangle.cols, config, rectangle_key)) return error;
    if (!rectangle.matches(524288, {{rows, cols}})) return 4;
  }

  // CUDA's paired rows/columns change the public pattern and retain the same 256-cell area.
  uint8_t pair_key[32];
  const Opening pair{64, 64, 8192, pair_key, kPairDist8Axis, kPairDist8Axis};
  constexpr Config pair_config{0, 0x20, 0, 0, 128, 0, 0, 0, 0, 1, 3, 7, 0, 0, 0, 1, 3, 7};
  if (check_key(pair.k, pair.rows, pair.cols, pair_config, pair_key)) return 12;
  constexpr std::array<int, 16> pair_offsets = {0, 1, 8, 9, 16, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57};
  std::array<unsigned, 64> selected{};
  for (const int base : {0, 2, 4, 6}) {
    std::vector<int> rows, cols;
    if (!proof_lists(kPairDist8Axis, kPairDist8Axis, base, base, 64, 64, rows, cols) || rows != cols ||
        rows.size() != 16)
      return 13;
    for (size_t i = 0; i < pair_offsets.size(); ++i) {
      if (rows[i] != base + pair_offsets[i]) return 14;
      ++selected[static_cast<size_t>(rows[i])];
    }
  }
  if (std::any_of(selected.begin(), selected.end(), [](unsigned count) { return count != 1; })) return 15;
  for (const bool positive : {false, true})
    if (!pair.matches(2097152, {{0, 0}, {2, 2}, {6, 6}}, positive)) return 16;
  for (const int invalid : {-1, 1, 3, 5, 7, 8, 64, std::numeric_limits<int>::max()})
    if (!pair.refused(invalid, 0) || !pair.refused(0, invalid)) return 17;

  // AMD lane openings: rows {4q+e+16i}, columns {c+16j}. The pattern binds the key, every
  // canonical origin opens its own 52x4 cells, and the factor follows the 208-cell area.
  {
    uint8_t lane_key[32];
    const Opening lane{416, 128, 2048, lane_key, kAmdLaneRows, kAmdLaneCols};
    constexpr Config lane_config{0, 8, 0, 0, 128, 0, 0, 0, 0, 3, 3, 12, 0, 0, 15, 3};
    if (check_key(lane.k, lane.rows, lane.cols, lane_config, lane_key)) return 18;
    std::vector<int> rows, cols;
    if (!proof_lists(kAmdLaneRows, kAmdLaneCols, 212, 69, 416, 128, rows, cols) || rows.size() != 52 ||
        cols.size() != 4 || rows[0] != 212 || rows[3] != 215 || rows[4] != 228 || rows.back() != 212 + 3 + 16 * 12 ||
        cols != std::vector<int>{69, 85, 101, 117})
      return 19;
    if (!lane.matches(208u * 16u * 128u, {{212, 69}})) return 20;
    // Non-canonical origins (row % 208 >= 16 or % 4, column % 64 >= 16) and openings past the
    // matrix are rejected before any leaf is generated.
    for (const std::array<int, 2> invalid : {std::array<int, 2>{16, 0}, {2, 0}, {0, 16}, {416, 0}, {208, 128}})
      if (!lane.refused(invalid[0], invalid[1])) return 21;
  }

  // Reject openings the verifier would refuse and coordinates before generating any leaves.
  constexpr int invalid[][4] = {
      {0, 16, 0, 0},  {16, 0, 0, 0},  {3, 16, 0, 0},  {2, 8, 0, 0},    {8, 32, -1, 0},
      {8, 32, 0, -1}, {8, 32, 25, 0}, {8, 32, 0, 33}, {16, 16, 17, 0}, {16, 16, 0, 49},
      {4, 64, -1, 0}, {4, 64, 0, -1}, {4, 64, 29, 0}, {4, 64, 0, 1},   {4, 64, 0, std::numeric_limits<int>::max()}};
  for (const auto& [height, width, r, c] : invalid) {
    const Opening opening{32, 64, 2048, key, ProofAxis::make(1, uint32_t(height)), ProofAxis::make(1, uint32_t(width))};
    if (!opening.refused(r, c)) return failure(6, "accepted invalid proof geometry or coordinates");
  }

  std::puts("PearlHash cached PlainProof matches regenerated proof (power-of-two/non-power-of-two)");
}

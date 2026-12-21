// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
//
// PearlHash certificate V4 host layer: the transcript (keys, operand digests, noise seeds, jackpot), exact prequant
// norms and per-row quantization constants, the CPU replay of one lottery tile, and the PlainProofV4 encoder. It
// ports the v1.6.2 reference (`zk-pow/src/v4/api`) for the dense B200 job MoM mines: rank 32, Blake3Chunk1024
// commitments, the immediate parent as the B-side ancestor (empty ancestor chain), no MoE. Requires v4.h and the
// pearlhash_b3 helpers (blake3.inc). Throws std::string on invalid jobs.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace pearlhash_v4 {

using Hash = std::array<uint8_t, 32>;

constexpr uint8_t kDeviceB200 = 1, kHashIdChunk1024 = 3, kQuantFp8Prequant = 0;
constexpr uint32_t kParentBytes = 108, kHeaderBytes = 76;
constexpr int kMinTileRows = 4, kMinTileCols = 16, kMaxTileCells = 2048;

// ---- Transcript (`transcript.rs`): labelled BLAKE3 under keyed or unkeyed subkeys ----
inline Hash b3_hash(const uint8_t* data, const size_t len, const uint8_t* key) {
  Hash out;
  pearlhash_b3::b3(data, static_cast<uint32_t>(len), key, out.data());
  return out;
}

inline Hash subkey(const char* label, const Hash* parent) {
  return b3_hash(reinterpret_cast<const uint8_t*>(label), std::strlen(label), parent ? parent->data() : nullptr);
}

inline Hash hash_labelled(const std::vector<uint8_t>& message, const char* label, const Hash* parent = nullptr) {
  const Hash key = subkey(label, parent);
  return b3_hash(message.data(), message.size(), key.data());
}

inline void append(std::vector<uint8_t>& out, const uint8_t* data, const size_t len) {
  out.insert(out.end(), data, data + len);
}
inline void append(std::vector<uint8_t>& out, const Hash& hash) { append(out, hash.data(), hash.size()); }
inline void append_le(std::vector<uint8_t>& out, const uint64_t value, const int bytes) {
  for (int i = 0; i < bytes; i++) out.push_back(uint8_t(value >> (8 * i)));
}

// ---- Exact prequant norms (`prequant::exact_norms`, `rne_sqrt_hat`) ----
struct RowNorms {
  uint16_t l2, linf;
};

// RNE_bf16(sqrt(s * 2^(e_max - 14 - wl2) / k)) through the reference's exact integer bracket; the f64 seed only
// locates the answer, the bracket defines it.
inline uint16_t rne_sqrt_hat(const uint64_t s, const int64_t e_max, const int64_t wl2, const uint64_t k) {
  // Exact sign of value * 2^d - c (value < 2^62, c < 2^57 at every call), with u64 shifts that detect overflow.
  auto cmp_shifted = [](const uint64_t value, const int64_t d, const uint64_t c) -> int {
    if (!value) return -1;
    if (d >= 0) {
      if (d >= 64 || (d && (value >> (64 - d)))) return 1; // value * 2^d >= 2^64 > c
      const uint64_t lhs = value << d;
      return lhs < c ? -1 : lhs > c;
    }
    const int64_t g = -d;
    if (g >= 64 || (c >> (64 - g))) return -1; // c * 2^g >= 2^64 > value
    const uint64_t rhs = c << g;
    return value < rhs ? -1 : value > rhs;
  };
  auto bracket = [&](const int64_t t, const int64_t f, bool& lo_ok, bool& hi_ok) {
    const int64_t bottom = (t == 128 && f >= 2) ? 1 : 0, b_lo = 4 * t - 2 + bottom, b_hi = 4 * t + 2;
    const bool odd = t & 1;
    const int64_t d = e_max + 4 - wl2 - 2 * f;
    const int hi = cmp_shifted(s, d, uint64_t(b_hi * b_hi) * k);
    hi_ok = hi < 0 || (hi == 0 && !odd);
    if (!t) {
      lo_ok = true;
      return;
    }
    const int lo = cmp_shifted(s, d, uint64_t(b_lo * b_lo) * k);
    lo_ok = lo > 0 || (lo == 0 && !odd);
  };
  const double log2y = (std::log2(double(s)) - std::log2(double(k)) + double(e_max - 14 - wl2)) / 2.0;
  int64_t f = int64_t(std::floor(log2y)), t;
  if (f < 1) {
    f = 1;
    t = std::clamp<int64_t>(int64_t(std::round(std::exp2(log2y) * 64.0)), 0, 128);
  } else {
    t = int64_t(std::round(std::exp2(log2y - double(f)) * 128.0));
    if (t >= 256) t = 128, f++;
    t = std::max<int64_t>(t, 128);
  }
  for (int step = 0; step < 1024; step++) {
    if (f > 254) break;
    bool lo_ok, hi_ok;
    bracket(t, f, lo_ok, hi_ok);
    if (lo_ok && hi_ok) return uint16_t(t >= 128 ? (f << 7) + (t - 128) : t);
    if (!lo_ok) {
      if (--t == 127 && f >= 2) t = 255, f--;
    } else if (++t == 256) {
      t = 128, f++;
    }
  }
  throw std::string("PearlHash V4 norm bracket did not converge");
}

// One row's (l2, linf) from int8 values and their BF16 block scales, snapped as the reference does.
inline RowNorms exact_row_norms(const int8_t* values, const uint16_t* scales, const uint32_t k) {
  if (k == 0 || k % kBlock) throw std::string("PearlHash V4 depth is not a multiple of the scale block");
  uint32_t ceil_log2_k = 0;
  while ((uint64_t{1} << ceil_log2_k) < k) ceil_log2_k++;
  if (ceil_log2_k > 27) throw std::string("PearlHash V4 depth exceeds the L2 frame");
  const uint32_t wl2 = 27 - ceil_log2_k;
  auto decode = [](const uint16_t code, uint64_t& m, uint32_t& doubled) {
    const uint32_t exp_field = (code & 0x7fffu) >> 7;
    m = (code & 0x7fu) + (exp_field ? 128u : 0u);
    doubled = 2 * std::max(exp_field, 1u);
  };
  uint32_t e_max = 0;
  float linf = 0.0f;
  for (uint32_t b = 0; b < k / kBlock; b++) {
    if ((scales[b] & 0x7f80u) == 0x7f80u) throw std::string("PearlHash V4 scale is not finite");
    unsigned amax = 0;
    for (int i = 0; i < kBlock; i++) amax = std::max(amax, unsigned(std::abs(int(values[b * kBlock + i]))));
    uint64_t m;
    uint32_t doubled;
    decode(scales[b], m, doubled);
    if (amax && m) e_max = std::max(e_max, doubled);
    linf = std::max(linf, float(amax) * bf16_to_f32(scales[b] & 0x7fffu));
  }
  RowNorms norms{0, 0};
  if (!f32_to_bf16(linf, norms.linf)) throw std::string("PearlHash V4 row infinity norm overflows");
  uint64_t sum = 0;
  for (uint32_t b = 0; b < k / kBlock; b++) {
    uint64_t m, squares = 0;
    uint32_t doubled;
    decode(scales[b], m, doubled);
    for (int i = 0; i < kBlock; i++) squares += uint64_t(int(values[b * kBlock + i]) * int(values[b * kBlock + i]));
    const uint32_t shift = e_max > doubled ? e_max - doubled : 0;
    sum += shift >= 64 ? 0 : ((m * m * squares) << wl2) >> shift;
  }
  if (sum) {
    const uint16_t claim = rne_sqrt_hat(sum, e_max, wl2, k);
    norms.l2 = uint16_t((claim + 2u) & ~3u); // round_l2_to_grid: two dropped mantissa bits
  }
  if (norms.l2 >= 0x7f80) throw std::string("PearlHash V4 row L2 norm overflows");
  return norms;
}

// The quantizer's per-row constants (`derive_row_scales`, the norm floor and `downscale`) for the B200 device.
inline RowParams derive_row_params(const RowNorms norms) {
  constexpr double kDelta = 0.5; // Device::B200
  uint16_t floor_bits, max_e4m3, delta_r, delta_over_std, l2, linf, bound, alpha, alpha_l2, beta;
  if (!f32_to_bf16(0x1p-32f, floor_bits) || !f32_to_bf16(448.0f, max_e4m3) ||
      !f32_to_bf16(float(kDelta * std::sqrt(double(kRank))), delta_r) ||
      !f32_to_bf16(float(kDelta * std::sqrt(double(kRank)) / (256.0 * 256.0)), delta_over_std))
    throw std::string("PearlHash V4 constant is not representable");
  l2 = bf16_to_f32(norms.l2) >= bf16_to_f32(floor_bits) ? norms.l2 : floor_bits;
  linf = bf16_to_f32(norms.linf) >= bf16_to_f32(floor_bits) ? norms.linf : floor_bits;
  if (!bf16_fma(delta_r, l2, linf, bound) || !bf16_div(max_e4m3, bound, alpha) || !bf16_mul(alpha, l2, alpha_l2) ||
      !bf16_mul(alpha_l2, delta_over_std, beta))
    throw std::string("PearlHash V4 row scales are not finite");
  RowParams row{bf16_to_f32(alpha), bf16_to_f32(beta), 0, 0};
  const float scaled_rms = row.alpha * bf16_to_f32(l2);
  if (!is_finite(scaled_rms) || scaled_rms < 4.0f)
    throw std::string("PearlHash V4 row RMS is below the downscale floor");
  const int safe_exp = int((f2u(scaled_rms) >> 23) & 0xff) - 127 - 9 + 7;
  if (safe_exp < 0 || safe_exp > 14) throw std::string("PearlHash V4 downscale exponent is out of range");
  row.safe_exp = uint8_t(safe_exp);
  if (!f32_to_fp8((scaled_rms >= 8.0f ? 0.08f : 0.1f) * scaled_rms, row.gs_magn))
    throw std::string("PearlHash V4 downscale bound is not finite");
  return row;
}

// ---- Keyed commitment planes (pearl_blake3::MerkleTree with 1024-byte leaves) ----
// `byte(i)` yields byte i of the unpadded plane; leaves past it are zero-padded to full chunks.
template <typename ByteAt> struct Plane {
  size_t bytes;
  ByteAt byte;
  void chunk(const size_t leaf, uint8_t out[1024]) const {
    for (size_t t = 0; t < 1024; t++) out[t] = leaf * 1024 + t < bytes ? byte(leaf * 1024 + t) : 0;
  }
};

using CVLayers = std::vector<std::vector<Hash>>;

// Pairwise parent layers over leaf CVs up to the (one or two node) top, as MerkleTree::with_chunk_len builds them.
inline CVLayers leaf_layers(std::vector<Hash> leaves, const Hash& key) {
  if (leaves.empty()) throw std::string("PearlHash V4 plane is empty");
  CVLayers layers(1, std::move(leaves));
  while (layers.back().size() > 2) {
    const auto& prev = layers.back();
    std::vector<Hash> next;
    for (size_t i = 0; i < prev.size(); i += 2) {
      if (i + 1 == prev.size()) {
        next.push_back(prev[i]);
      } else {
        Hash parent;
        pearlhash_b3::parent_cv(prev[i].data(), prev[i + 1].data(), key.data(), false, parent.data());
        next.push_back(parent);
      }
    }
    layers.push_back(std::move(next));
  }
  return layers;
}

// Leaf CVs of a plane, then its layers.
template <typename P> inline CVLayers plane_layers(const P& plane, const Hash& key) {
  if (!plane.bytes) throw std::string("PearlHash V4 plane is empty");
  std::vector<Hash> leaves((plane.bytes + 1023) / 1024);
  uint8_t chunk[1024];
  for (size_t i = 0; i < leaves.size(); i++) {
    plane.chunk(i, chunk);
    pearlhash_b3::chunk_cv(chunk, 1024, i, key.data(), leaves[i].data(), leaves.size() == 1);
  }
  return leaf_layers(std::move(leaves), key);
}

inline Hash layers_root(const CVLayers& layers, const Hash& key) {
  const auto& top = layers.back();
  if (top.size() == 1) return top[0]; // one leaf: already the ROOT-finalized hash
  Hash root;
  pearlhash_b3::parent_cv(top[0].data(), top[1].data(), key.data(), true, root.data());
  return root;
}

// MatrixMerkleProof for rows [first_row, first_row + rows) of a plane `row_bytes` wide, in the V4 bincode layout
// (`MerkleProof::serialize_variable_chunk`, then `row_indices`).
template <typename P>
inline void append_opening(std::vector<uint8_t>& out, const P& plane, const CVLayers& layers, const Hash& key,
                           const size_t row_bytes, const uint32_t first_row, const uint32_t rows) {
  const size_t total = layers[0].size();
  const size_t first = size_t(first_row) * row_bytes / 1024, last = (size_t(first_row + rows) * row_bytes - 1) / 1024;
  if (last >= total) throw std::string("PearlHash V4 opening is outside the plane");
  append_le(out, last - first + 1, 8);
  uint8_t chunk[1024];
  for (size_t leaf = first; leaf <= last; leaf++) {
    plane.chunk(leaf, chunk);
    append_le(out, 1024, 8);
    append(out, chunk, 1024);
  }
  append_le(out, last - first + 1, 8);
  for (size_t leaf = first; leaf <= last; leaf++) append_le(out, leaf, 8);
  append_le(out, total, 8);
  append(out, layers_root(layers, key));
  // The opened leaves are one contiguous run, so each level needs at most the two nodes flanking it.
  std::vector<Hash> siblings;
  size_t lo = first, hi = last, level_len = total;
  for (size_t level = 0; level_len > 1; level++) {
    const auto& nodes = layers[level];
    if (lo % 2 == 1) siblings.push_back(nodes[lo - 1]);
    if (hi % 2 == 0 && hi + 1 < level_len) siblings.push_back(nodes[hi + 1]);
    lo /= 2, hi /= 2, level_len = (level_len + 1) / 2;
  }
  append_le(out, siblings.size(), 8);
  for (const auto& sibling : siblings) append(out, sibling);
  append_le(out, rows, 8);
  for (uint32_t r = 0; r < rows; r++) append_le(out, first_row + r, 8);
}

// ---- The dense B200 job MoM mines ----
// The unit-scale plane of `rows` rows at depth k: BF16 1.0 (bytes 0x80 0x3f) for every 8 values.
inline auto scale_plane(const uint32_t rows, const uint32_t k) {
  const auto byte = [](const size_t i) -> uint8_t { return i & 1 ? 0x3f : 0x80; };
  return Plane<decltype(byte)>{size_t(rows) * (k / kBlock) * 2, byte};
}

struct Job {
  std::array<uint8_t, kHeaderBytes> header{};
  std::array<uint8_t, kParentBytes> parent{};
  uint32_t m = 0, n = 0, k = 0, h = 0, w = 0; // A rows, B rows, depth, lottery tile rows (A) and columns (B)
  Hash key_a{}, key_b{}, scales_root_a{}, scales_root_b{};
  std::vector<uint8_t> magnitudes; // the fixed row, k entries
  uint32_t pattern = kFullEntropy;  // the operand pattern (v4.h)
  RowParams row{};
  std::vector<uint8_t> p_a, p_b;
};

inline std::vector<uint8_t> operand_params(const uint32_t rows, const uint32_t tile) {
  std::vector<uint8_t> out;
  append_le(out, rows, 4);
  out.push_back(kHashIdChunk1024);
  append_le(out, tile, 4);
  return out;
}

inline Job make_job(const uint8_t header[kHeaderBytes], const uint8_t parent[kParentBytes], const uint32_t m,
                    const uint32_t n, const uint32_t k, const uint32_t h, const uint32_t w,
                    const Hash* const scales_root_b = nullptr, const uint32_t pattern = kFullEntropy) {
  // The protocol admits 32 | k; MoM keeps whole 1024-byte Merkle chunks per row (the device leaf kernel relies on it).
  if (k < 1024 || k > 65536 || k % 1024)
    throw std::string("PearlHash V4 depth must be a multiple of 1024 in [1024, 65536]");
  // Each side is bounded first so h * w cannot wrap.
  if (h < kMinTileRows || w < kMinTileCols || h > kMaxTileCells || w > kMaxTileCells || h * w > kMaxTileCells ||
      (h * w) % kLanes)
    throw std::string("PearlHash V4 lottery tile is outside the protocol envelope");
  if (!m || !n || m % h || n % w || m > (1u << 24) || n > (1u << 24))
    throw std::string("PearlHash V4 operands are not whole lottery tiles");
  Job job;
  std::memcpy(job.header.data(), header, kHeaderBytes);
  std::memcpy(job.parent.data(), parent, kParentBytes);
  job.m = m, job.n = n, job.k = k, job.h = h, job.w = w;
  job.key_a = hash_labelled({header, header + kHeaderBytes}, "pearl/v4/FP8/key-A");
  job.key_b = hash_labelled({parent, parent + kParentBytes}, "pearl/v4/FP8/key-B");
  job.pattern = pattern;
  job.magnitudes.resize(k);
  std::vector<int8_t> row(k);
  for (uint32_t j = 0; j < k; j++) row[j] = int8_t(job.magnitudes[j] = base_magnitude(k, j, pattern));
  // Signs and the row permutation never change a row's norms, so the fixed row's constants hold for every row.
  const std::vector<uint16_t> scales(k / kBlock, kUnitScale);
  job.row = derive_row_params(exact_row_norms(row.data(), scales.data(), k));
  job.scales_root_a = layers_root(plane_layers(scale_plane(m, k), job.key_a), job.key_a);
  // B's plane can be large: a caller that hashed it elsewhere (the device) passes its root.
  job.scales_root_b =
      scales_root_b ? *scales_root_b : layers_root(plane_layers(scale_plane(n, k), job.key_b), job.key_b);
  job.p_a = operand_params(m, h);
  job.p_b.clear();
  append_le(job.p_b, k, 4);
  append_le(job.p_b, kRank, 2);
  job.p_b.push_back(kQuantFp8Prequant);
  job.p_b.push_back(kDeviceB200);
  const auto b_params = operand_params(n, w);
  append(job.p_b, b_params.data(), b_params.size());
  append_le(job.p_b, 0, 2); // experts: dense
  return job;
}

// Per-attempt transcript values derived from the two value-plane roots.
struct Seeds {
  Hash hash_a, hash_b, seed_a, seed_b, line_key_a, line_key_b, jackpot_key;
};

inline Seeds derive_seeds(const Job& job, const Hash& values_root_a, const Hash& values_root_b) {
  auto digest = [](const Hash& values, const Hash& scales, const Hash& key) {
    uint8_t message[64];
    std::memcpy(message, values.data(), 32);
    std::memcpy(message + 32, scales.data(), 32);
    return b3_hash(message, 64, key.data());
  };
  Seeds s;
  s.hash_a = digest(values_root_a, job.scales_root_a, job.key_a);
  s.hash_b = digest(values_root_b, job.scales_root_b, job.key_b);
  std::vector<uint8_t> message;
  append(message, s.hash_b);
  append(message, job.key_b);
  append(message, job.p_b.data(), job.p_b.size());
  s.seed_b = hash_labelled(message, "pearl/v4/FP8/seed-B");
  message.clear();
  append(message, s.hash_a);
  append(message, s.seed_b);
  append(message, job.key_a);
  append(message, job.p_a.data(), job.p_a.size());
  s.seed_a = hash_labelled(message, "pearl/v4/FP8/seed-A");
  s.line_key_a = subkey("pearl/v4/FP8/noise-line", &s.seed_a);
  s.line_key_b = subkey("pearl/v4/FP8/noise-line", &s.seed_b);
  s.jackpot_key = subkey("pearl/v4/FP8/jackpot", &s.seed_a);
  return s;
}

// The 64-byte noise-line address `side | factor | line(u32 LE)`, zero padded, hashed under the side's line key.
// E_A uses seed A; E_B, F_A and F_B use seed B (side 0 = A, 1 = B; factor 0 = E, 1 = F).
inline void noise_line_bytes(const Hash& line_key, const uint8_t side, const uint8_t factor, const uint32_t line,
                             uint8_t out[kRank]) {
  uint8_t material[64] = {side, factor, uint8_t(line), uint8_t(line >> 8), uint8_t(line >> 16), uint8_t(line >> 24)};
  uint8_t xof[32];
  pearlhash_b3::chunk_cv(material, 64, 0, line_key.data(), xof, true);
  if (!noise_line(xof, out)) throw std::string("PearlHash V4 noise line is not finite");
}

inline auto values_plane(const Job& job, const uint32_t seed, const uint32_t side) {
  const uint32_t k = job.k;
  const uint8_t* magnitudes = job.magnitudes.data();
  const uint32_t pattern = job.pattern;
  const auto byte = [=](const size_t i) {
    return uint8_t(operand_value(magnitudes, k, row_hash(seed, side, uint32_t(i / k)), uint32_t(i % k), pattern, side));
  };
  return Plane<decltype(byte)>{size_t(side ? job.n : job.m) * k, byte};
}

// The k F noise lines of operand `side` (they depend on seed B alone, so a job's attempts share them).
inline std::vector<uint8_t> f_lines(const Job& job, const Seeds& seeds, const uint32_t side) {
  std::vector<uint8_t> f(size_t(job.k) * kRank);
  for (uint32_t j = 0; j < job.k; j++) noise_line_bytes(seeds.line_key_b, uint8_t(side), 1, j, &f[size_t(j) * kRank]);
  return f;
}

// CPU replay of rows [first, first + count) of operand `side`: values, noise E@F (B200, one 32-product group per
// entry) and the noisy quantization, k E4M3 codes per row. `f`, when given, is f_lines(job, seeds, side).
inline std::vector<uint8_t> quantized_rows(const Job& job, const Seeds& seeds, const uint32_t seed, const uint32_t side,
                                           const uint32_t first, const uint32_t count,
                                           const std::vector<uint8_t>* const f_cached = nullptr) {
  const uint32_t k = job.k;
  const std::vector<uint8_t> f = f_cached ? std::vector<uint8_t>() : f_lines(job, seeds, side);
  const uint8_t* const lines = f_cached ? f_cached->data() : f.data();
  std::vector<uint8_t> out(size_t(count) * k);
  std::vector<float> mixed(k);
  for (uint32_t r = 0; r < count; r++) {
    const uint32_t row = first + r;
    uint8_t e[kRank];
    noise_line_bytes(side ? seeds.line_key_b : seeds.line_key_a, uint8_t(side), 0, row, e);
    const uint32_t key = row_hash(seed, side, row);
    for (uint32_t j = 0; j < k; j++) {
      const float noise = b200_dot(e, lines + size_t(j) * kRank, kRank);
      if (!mixed_value(job.row, operand_value(job.magnitudes.data(), k, key, j, job.pattern, side),
                       kUnitScale, noise, mixed[j]))
        throw std::string("PearlHash V4 mixed value is not finite");
    }
    for (uint32_t j = 0; j < k; j++)
      if (!quantize_entry(job.row, mixed[j], mixed[j - j % kCoinBlock], out[size_t(r) * k + j]))
        throw std::string("PearlHash V4 quantized value is not finite");
  }
  return out;
}

// The jackpot of lottery tile (tile_row, tile_col): D = A'B'^T over its h x w cells, the 16-lane fold over
// consecutive row-major chunks, then the keyed BLAKE3 ticket. A's rows come from seed_a, B's from seed_b. `f`, when
// given, holds f_lines of A then B.
inline Hash tile_jackpot(const Job& job, const Seeds& seeds, const uint32_t seed_a, const uint32_t seed_b,
                         const uint32_t tile_row, const uint32_t tile_col,
                         std::array<uint8_t, 64>* message_out = nullptr,
                         const std::array<std::vector<uint8_t>, 2>* const f = nullptr) {
  const auto a = quantized_rows(job, seeds, seed_a, 0, tile_row * job.h, job.h, f ? &(*f)[0] : nullptr);
  const auto b = quantized_rows(job, seeds, seed_b, 1, tile_col * job.w, job.w, f ? &(*f)[1] : nullptr);
  const uint32_t cells = job.h * job.w, per_lane = cells / kLanes;
  uint32_t lanes[kLanes] = {};
  for (uint32_t cell = 0; cell < cells; cell++) {
    const float d = b200_dot(&a[size_t(cell / job.w) * job.k], &b[size_t(cell % job.w) * job.k], int(job.k));
    lanes[cell / per_lane] = fold_word(lanes[cell / per_lane], d);
  }
  std::array<uint8_t, 64> message;
  for (int i = 0; i < kLanes; i++)
    for (int j = 0; j < 4; j++) message[i * 4 + j] = uint8_t(lanes[i] >> (8 * j));
  if (message_out) *message_out = message;
  return b3_hash(message.data(), 64, seeds.jackpot_key.data());
}

// U256 LE(jackpot) <= target * (h * w * k), the protocol's work-scaled bound; target is a little-endian U256.
inline bool jackpot_wins(const Hash& jackpot, const uint8_t target_le[32], const uint32_t h, const uint32_t w,
                         const uint32_t k) {
  const uint64_t factor = uint64_t(h) * w * k;
  uint32_t bound[9] = {};
  uint64_t carry = 0;
  for (int i = 0; i < 8; i++) {
    uint32_t limb = 0;
    for (int j = 0; j < 4; j++) limb |= uint32_t(target_le[i * 4 + j]) << (8 * j);
    const uint64_t product = uint64_t(limb) * factor + carry;
    bound[i] = uint32_t(product);
    carry = product >> 32;
  }
  if (carry || bound[8]) return true; // the bound saturates at U256::MAX
  for (int i = 7; i >= 0; i--) {
    uint32_t limb = 0;
    for (int j = 0; j < 4; j++) limb |= uint32_t(jackpot[i * 4 + j]) << (8 * j);
    if (limb != bound[i]) return limb < bound[i];
  }
  return true;
}

// Merkle layers a proof opens; any left null is built from its plane.
struct ProofLayers {
  const CVLayers *values_a = nullptr, *values_b = nullptr, *scales_a = nullptr, *scales_b = nullptr;
};

// The serialized PlainProofV4 (strict fixint bincode) opening lottery tile (tile_row, tile_col) of an attempt whose
// A rows come from seed_a and B rows from seed_b. Given layers must be those of these seeds' planes under the job's
// keys; the caller checks the leaves an opening uses when they come from elsewhere.
inline std::vector<uint8_t> plain_proof(const Job& job, const uint32_t seed_a, const uint32_t seed_b,
                                        const uint32_t tile_row, const uint32_t tile_col,
                                        const ProofLayers& given = {}) {
  if (tile_row >= job.m / job.h || tile_col >= job.n / job.w) throw std::string("PearlHash V4 tile is out of range");
  const size_t scale_row = size_t(job.k / kBlock) * 2;
  const auto scales_a = scale_plane(job.m, job.k), scales_b = scale_plane(job.n, job.k);
  const auto plane_a = values_plane(job, seed_a, 0), plane_b = values_plane(job, seed_b, 1);
  CVLayers local[4];
  const auto layers = [&](const CVLayers* const have, const int i, const auto& plane, const Hash& key) {
    return have ? have : &(local[i] = plane_layers(plane, key));
  };
  const CVLayers* const values_a = layers(given.values_a, 0, plane_a, job.key_a);
  const CVLayers* const values_b = layers(given.values_b, 1, plane_b, job.key_b);
  const CVLayers* const scale_a = layers(given.scales_a, 2, scales_a, job.key_a);
  const CVLayers* const scale_b = layers(given.scales_b, 3, scales_b, job.key_b);
  std::vector<uint8_t> out;
  append_le(out, kParentBytes + job.p_b.size() + job.p_a.size(), 8);
  append(out, job.parent.data(), kParentBytes);
  append(out, job.p_b.data(), job.p_b.size());
  append(out, job.p_a.data(), job.p_a.size());
  append_le(out, 0, 8); // ancestor chain: the parent is the B-side ancestor
  append_opening(out, plane_a, *values_a, job.key_a, job.k, tile_row * job.h, job.h);
  append_opening(out, plane_b, *values_b, job.key_b, job.k, tile_col * job.w, job.w);
  append_opening(out, scales_a, *scale_a, job.key_a, scale_row, tile_row * job.h, job.h);
  append_opening(out, scales_b, *scale_b, job.key_b, scale_row, tile_col * job.w, job.w);
  out.push_back(0); // moe_witness: None
  return out;
}

inline Hash values_root(const Job& job, const uint32_t seed, const uint32_t side) {
  const auto plane = values_plane(job, seed, side);
  const Hash& key = side ? job.key_b : job.key_a;
  return layers_root(plane_layers(plane, key), key);
}

} // namespace pearlhash_v4

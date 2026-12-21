// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
//
// PearlHash certificate V4 (FP8 E4M3, PIP-3) scalar arithmetic shared by SYCL kernels and the host. Every function
// is a bit-exact port of the v1.6.2 reference (`zk-pow/src/v4/api`: dtype, compute, noise, quantization, utils) with
// the B200 device model; nothing here allocates, recurses or uses floating-point library calls, so device code may
// call it. A `false` return means the reference raises an error (non-finite or out-of-range value) and the attempt
// must be dropped.
#pragma once

#include <cstdint>

// Bit exactness needs IEEE semantics here whatever the translation unit's model: icpx defaults to fast math, whose
// reassociation moves the low bits of fp32_fma's result, and the downscale coin reads exactly those bits. SYCL device
// passes ignore the pragma; with icpx's fast default its spir64 device code still matched the reference bit for bit.
#if defined(__clang__) && !defined(__SYCL_DEVICE_ONLY__)
#define PEARLHASH_V4_FLOAT_CONTROL 1
#pragma float_control(precise, on, push)
#elif defined(__FAST_MATH__)
#error "pearlhash/v4.h needs IEEE floating point; build it without -ffast-math"
#endif

namespace pearlhash_v4 {

constexpr int kRank = 32;          // CommonParams::r, the only admitted rank
constexpr int kBlock = 8;          // prequant BLOCK_SIZE: one BF16 scale per 8 values
constexpr int kGroup = 32;         // B200 products per accumulation group
constexpr int kLanes = 16;         // extractor words in the 64-byte jackpot message
constexpr uint16_t kUnitScale = 0x3f80;

inline uint32_t f2u(const float x) { return __builtin_bit_cast(uint32_t, x); }
inline float u2f(const uint32_t x) { return __builtin_bit_cast(float, x); }
inline bool is_finite(const float x) { return (f2u(x) & 0x7f800000u) != 0x7f800000u; }

inline float bf16_to_f32(const uint16_t bits) { return u2f(uint32_t(bits) << 16); }

// Round to nearest even; rejects non-finite inputs and results in the BF16 infinity code.
inline bool f32_to_bf16(const float x, uint16_t& out) {
  if (!is_finite(x)) return false;
  const uint32_t bits = f2u(x);
  const uint16_t rounded = uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
  if ((rounded & 0x7fff) >= 0x7f80) return false;
  out = rounded;
  return true;
}

// E4M3 decode. Callers never pass the NaN codes 0x7f/0xff: every code here comes from f32_to_fp8 or the noise rule.
inline float fp8_to_f32(const uint8_t code) {
  const uint32_t exp = (code >> 3) & 15u, man = code & 7u;
  const float magnitude = exp ? u2f(((exp + 120u) << 23) | (man << 20)) : float(man) * 0x1p-9f;
  return (code & 0x80) ? -magnitude : magnitude;
}

// Round to nearest even, saturating to 448 (0x7e) instead of producing the NaN slot. -0 keeps its sign code.
inline bool f32_to_fp8(const float x, uint8_t& out) {
  if (!is_finite(x)) return false;
  const uint32_t bits = f2u(x) & 0x7fffffffu;
  const uint8_t sign = (f2u(x) >> 31) ? 0x80 : 0;
  const int e = int(bits >> 23) - 127;
  uint32_t magnitude;
  if (e < -6) {
    // Every E4M3 value below 2^-6 is a multiple of 2^-9: |x| * 512 < 8 is exact, rounded to nearest even.
    const float scaled = u2f(bits) * 512.0f;
    magnitude = uint32_t(scaled);
    const float fraction = scaled - float(magnitude);
    if (fraction > 0.5f || (fraction == 0.5f && (magnitude & 1u))) magnitude++;
  } else {
    uint32_t exp = uint32_t(e + 7), mant = (bits & 0x7fffffu) >> 20;
    const uint32_t rest = bits & 0xfffffu;
    if (rest > 0x80000u || (rest == 0x80000u && (mant & 1u))) {
      if (++mant == 8) mant = 0, exp++;
    }
    magnitude = (exp > 15 || (exp == 15 && mant >= 7)) ? 0x7eu : (exp << 3) | mant;
  }
  out = uint8_t(sign | magnitude);
  return true;
}

inline bool bf16_mul(const uint16_t a, const uint16_t b, uint16_t& out) {
  return f32_to_bf16(bf16_to_f32(a) * bf16_to_f32(b), out);
}

inline bool bf16_div(const uint16_t a, const uint16_t b, uint16_t& out) {
  return f32_to_bf16(bf16_to_f32(a) / bf16_to_f32(b), out);
}

// The neighbour of a finite float one unit in the last place towards +inf (up) or -inf.
inline float float_step(const float x, const bool up) {
  if (x == 0.0f) return u2f(up ? 1u : 0x80000001u);
  const uint32_t bits = f2u(x);
  return u2f(((x > 0.0f) == up) ? bits + 1u : bits - 1u);
}

// a*b + c with one rounding to BF16 (the reference `bf16_fma`). The BF16 product is exact in f32; TwoSum recovers
// the exact residual of the f32 sum, and rounding that sum to odd before the BF16 cast removes the double rounding.
inline bool bf16_fma(const uint16_t a, const uint16_t b, const uint16_t c, uint16_t& out) {
  const float p = bf16_to_f32(a) * bf16_to_f32(b), addend = bf16_to_f32(c), s = p + addend;
  if (!is_finite(p) || !is_finite(s)) return false;
  const float t = s - addend;
  const float residual = (p - t) + (addend - (s - t));
  const float odd = (residual != 0.0f && (f2u(s) & 1u) == 0) ? float_step(s, residual > 0.0f) : s;
  return f32_to_bf16(odd, out);
}

// Correctly rounded f32 fused multiply-add (the reference `fp32_fma`); device code lowers it to fma.rn.f32.
inline bool fp32_fma(const float a, const float b, const float c, float& out) {
  out = __builtin_fmaf(a, b, c);
  return is_finite(out);
}

// ---- B200 FP8 accumulation model (`utils::matmul_fp8_windowed`, 26-bit window) ----
struct GFloat {
  bool sign;
  int exponent;
  uint32_t significand;
};
constexpr int kProductZeroExp = -139;

inline GFloat fp8_product(const uint8_t a, const uint8_t b) {
  const int exp_a = (a >> 3) & 15, exp_b = (b >> 3) & 15;
  const uint32_t sig_a = (a & 7u) | (exp_a ? 8u : 0u), sig_b = (b & 7u) | (exp_b ? 8u : 0u);
  const uint32_t significand = (sig_a * sig_b) << 17;
  const bool sign = ((a ^ b) & 0x80) != 0;
  if (!significand) return {sign, kProductZeroExp, 0};
  return {sign, (exp_a ? exp_a : 1) + (exp_b ? exp_b : 1) - 14, significand};
}

inline GFloat gfloat_from_f32(const float value) {
  const uint32_t bits = f2u(value);
  const bool sign = (bits >> 31) != 0;
  const int exponent = int((bits >> 23) & 0xff);
  const uint32_t fraction = bits & 0x7fffffu;
  if (!exponent && !fraction) return {sign, -133, 0};
  if (exponent) return {sign, exponent - 127, 0x800000u | fraction};
  return {sign, 1 - 127, fraction};
}

inline float gfloat_to_f32(const GFloat g) {
  if (!g.significand) return u2f(uint32_t(g.sign) << 31);
  const int exponent = g.exponent + 127 - ((g.significand & 0x800000u) ? 0 : 1);
  return u2f((uint32_t(g.sign) << 31) | ((uint32_t(exponent) & 0xffu) << 23) | (g.significand & 0x7fffffu));
}

// One B200 group: align the non-zero terms to the largest stored exponent, truncate each to 26 bits below it, sum
// exactly, renormalize towards zero to 26 bits and then to the 24-bit FP32 significand. An all-zero group is +0.
inline GFloat group_sum(const GFloat* values, const int count) {
  constexpr int kWidth = 26, kMinExponent = -126;
  bool any = false;
  int max_exponent = 0;
  for (int i = 0; i < count; i++)
    if (values[i].significand && (!any || values[i].exponent > max_exponent))
      any = true, max_exponent = values[i].exponent;
  if (!any) return {false, kProductZeroExp, 0};
  int64_t acc = 0;
  for (int i = 0; i < count; i++) {
    if (!values[i].significand) continue;
    const int shift = max_exponent - values[i].exponent;
    if (shift >= 32) continue;
    const int64_t aligned = int64_t((values[i].significand << 2) >> shift);
    acc += values[i].sign ? -aligned : aligned;
  }
  const bool sign = acc < 0;
  uint32_t significand = uint32_t(sign ? -acc : acc);
  if (!significand) return {sign, kProductZeroExp, 0};
  const int width = 32 - __builtin_clz(significand);
  int exponent = max_exponent + width - kWidth;
  significand = width > kWidth ? significand >> (width - kWidth) : significand << (kWidth - width);
  if (exponent < kMinExponent) {
    const int shift = kMinExponent - exponent;
    significand = shift >= 32 ? 0 : significand >> shift;
    exponent = kMinExponent;
  }
  significand >>= 2;
  if (!significand) return {sign, kProductZeroExp, 0};
  return {sign, exponent, significand};
}

// One output cell of the B200 product: row `a` and row `b` (k bytes each, k a multiple of 32), groups chained in
// ascending k with the FP32 carry, closed by the singleton re-sum that turns -0 into +0.
inline float b200_dot(const uint8_t* a, const uint8_t* b, const int k, const float carry_in = 0.0f) {
  GFloat terms[kGroup + 1];
  float carry = carry_in;
  for (int base = 0; base < k; base += kGroup) {
    terms[0] = gfloat_from_f32(carry);
    for (int u = 0; u < kGroup; u++) terms[u + 1] = fp8_product(a[base + u], b[base + u]);
    carry = gfloat_to_f32(group_sum(terms, kGroup + 1));
  }
  terms[0] = gfloat_from_f32(carry);
  return gfloat_to_f32(group_sum(terms, 1));
}

// ---- Noise lines (`noise::normalize_line`) ----
// Exact floor(sqrt(value)) by the digit-by-digit method (value < 2^30 in every caller).
inline uint32_t floor_sqrt(uint32_t value) {
  uint32_t root = 0, bit = 1u << 30;
  while (bit > value) bit >>= 2;
  while (bit) {
    if (value >= root + bit) {
      value -= root + bit;
      root = (root >> 1) + bit;
    } else {
      root >>= 1;
    }
    bit >>= 2;
  }
  return root;
}

// 32 keyed-XOF bytes -> one L2-normalized line of E4M3 entries: x = +-(1..128), norm_scaled = floor(||x|| * 32),
// scale = bf16(8192) / bf16(norm_scaled), entry = fp8(bf16(bf16(x) * scale)).
inline bool noise_line(const uint8_t xof[kRank], uint8_t out[kRank]) {
  uint32_t sumsq = 0;
  for (int i = 0; i < kRank; i++) {
    const uint32_t magnitude = (xof[i] & 0x7fu) + 1u;
    sumsq += magnitude * magnitude;
  }
  uint16_t numer, denom, scale;
  if (!f32_to_bf16(8192.0f, numer) || !f32_to_bf16(float(floor_sqrt(sumsq * 1024u)), denom) ||
      !bf16_div(numer, denom, scale))
    return false;
  for (int i = 0; i < kRank; i++) {
    const float x = float(int((xof[i] & 0x7fu) + 1u)) * ((xof[i] & 0x80) ? -1.0f : 1.0f);
    uint16_t xb, entry;
    if (!f32_to_bf16(x, xb) || !bf16_mul(xb, scale, entry) || !f32_to_fp8(bf16_to_f32(entry), out[i])) return false;
  }
  return true;
}

// ---- Noisy quantization (`quantization::noisy_quantize` + `downscale`, one row) ----
// The per-row constants the host derives once from the row's exact norms (see v4-host.inc).
struct RowParams {
  float alpha;       // bf16 alpha, decoded
  float beta;        // bf16 beta, decoded
  uint8_t gs_magn;   // fp8(g * scaled_rms): codes below it may be downscaled
  uint8_t safe_exp;  // E4M3 exponent field of a downscaled entry (0..14)
};

constexpr uint32_t kCoinThreshold = 112, kCoinShift = 8, kCoinBlock = 4;

// mixed = fma(beta, noise, (alpha * scale) * code), as the reference computes it for every entry.
inline bool mixed_value(const RowParams& row, const int8_t code, const uint16_t scale, const float noise, float& out) {
  const float signal = (row.alpha * bf16_to_f32(scale)) * float(code);
  return fp32_fma(row.beta, noise, signal, out);
}

// The final E4M3 code of one entry. `coin_mixed` is the mixed value of the first entry of its 4-entry group in the
// same row; small codes with a passing coin are re-coded at the row's safe exponent with an odd mantissa.
inline bool quantize_entry(const RowParams& row, const float mixed, const float coin_mixed, uint8_t& out) {
  uint8_t code;
  if (!f32_to_fp8(mixed, code)) return false;
  const bool coin = ((f2u(coin_mixed) >> kCoinShift) & 0x7fu) < kCoinThreshold;
  out = ((code & 0x7f) < row.gs_magn && coin) ? uint8_t((code & 0x80) | (row.safe_exp << 3) | ((code & 7) | 1)) : code;
  return true;
}

// ---- MoM's operand choice ----
// The protocol lets the miner pick A and B. MoM gives every row the same multiset of values: one fixed magnitude row
// per k (the reference miner's centred triangular draw), permuted per row by XOR with a row mask (k is a power of
// two) and signed per entry, with unit BF16 scales. Every row then has identical exact norms, so the per-row
// constants are derived once per job on the host, while the commitments change with every attempt seed.
inline uint32_t mix32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

// Operand patterns. Full entropy: every row permutes the fixed row inside blocks and draws a sign per entry.
// Anchored: the fixed row is 14 in its first 6 and last 15 blocks of 32 columns, 4 between, and an anchor of 122 at
// column 0, which B rows move to column 32. Every row draws one sign, and B rows also alternate it on the odd columns
// past the head. The head's products (one 122 x 14 at column 0 and another at 32, then 14 x 14) leave every cell a
// large FP32 carry, while the alternating 4 x 4 bulk cancels pairwise, so the MMA accumulator stays near that carry
// and few of its bits toggle: 5 W less than 4/0 rows at 2392 MHz on the RTX 5060 Ti. Windowed (the mined one at
// k 6144) keeps the same magnitudes and B alternation, holds columns 0..5887 at a fixed base sign to cut inter-row
// sign toggling by ~24x (-7.5 W at 2392 MHz on the RTX 5060 Ti), and signs the final 256 columns in 8-column blocks
// from row_key so pairwise cancellation, norms, and per-attempt seed entropy stay intact. The 14s and the anchor raise
// the row norm, so the injected noise covers the bulk 4s as the jackpot policy's noise-coverage check requires. That
// check is exact for a given depth and passes from k 2048 to 6144 only; longer unalternated heads let the carry make
// summands predictable (15 blocks fail the summand check).
constexpr uint32_t kFullEntropy = 0, kAnchored = 1, kWindowed = 2;
constexpr uint32_t kAnchorHead = 6 * 32, kAnchorTail = 15 * 32, kAnchoredMinK = 2048, kAnchoredMaxK = 6144;
constexpr uint32_t kWindowedSeedCols = 256;

// Magnitude j of the fixed row for depth k.
inline uint8_t base_magnitude(const uint32_t k, const uint32_t j, const uint32_t pattern = kFullEntropy) {
  if (pattern == kAnchored || pattern == kWindowed)
    return j == 0 ? 122 : (j < kAnchorHead || j >= k - kAnchorTail) ? 14 : 4;
  const uint32_t x = mix32(mix32(k ^ 0x50524c34u) ^ j);
  const int v = int(x & 127u) + int((x >> 16) & 127u) - 127;
  return uint8_t(v < 0 ? -v : v);
}

inline uint32_t row_hash(const uint32_t seed, const uint32_t side, const uint32_t row) {
  return mix32(mix32(seed ^ (side << 31)) ^ mix32(row ^ 0x9e3779b9u));
}

// Entry (row, j) of operand `side` (0 = A, 1 = B). `row_key` is row_hash(seed, side, row); `magnitudes` the fixed row.
// In full entropy the row permutes the fixed row inside blocks of the largest power of two dividing k (all of k when
// k is one), so every row keeps the fixed row's norms; signs never change them.
inline int8_t operand_value(const uint8_t* magnitudes, const uint32_t k, const uint32_t row_key, const uint32_t j,
                            const uint32_t pattern = kFullEntropy, const uint32_t side = 0) {
  if (pattern == kAnchored || pattern == kWindowed) {
    // B swaps columns 0 and 32 of the fixed row (both in the head), which moves its anchor to column 32.
    const int magnitude = magnitudes[side && j < 64 ? j ^ 32 : j];
    uint32_t s = row_key & 1u;
    if (pattern == kWindowed && k == kAnchoredMaxK) {
      const uint32_t split = k - kWindowedSeedCols;
      s = j < split ? 0u : (row_key >> ((j - split) >> 3)) & 1u;
    }
    s ^= side & j & uint32_t(j >= kAnchorHead);
    return int8_t(s ? -magnitude : magnitude);
  }
  const uint32_t mask = row_key & ((k & (0u - k)) - 1u);
  const uint32_t signs = mix32(row_key ^ (j >> 5) * 0x85ebca6bu);
  const int magnitude = magnitudes[j ^ mask];
  return int8_t(((signs >> (j & 31u)) & 1u) ? -magnitude : magnitude);
}

// ---- Packed operand panels (the persistent search, v4-search.inc) ----
// A panel holds one 64-byte k slice of a block of rows: 256 rows of A or 192 of B, each row's four 16-byte chunks
// XOR-swizzled by (row / 2) % 4 so ldmatrix reads 8 rows without bank conflicts. Panels run block-major, slice-minor,
// so each slice of a block is one contiguous copy. B rows are permuted inside each 96-row span so that the MMA lane
// (g, t), which gets physical rows 8j + 2t + p (j < 12, t < 4, p < 2), holds whole lottery tiles: physical row
// 8j + 2t + p holds logical row 16t + 2j + p for j < 8 (tile t) and 64 + 8t + 2(j - 8) + p for j >= 8 (half of tile
// 4 + t / 2).
constexpr uint32_t kPanelSlice = 64, kPanelRowsA = 256, kPanelRowsB = 192, kPanelSpan = 96;

inline uint32_t panel_swizzle(const uint32_t row, const uint32_t chunk) {
  return row * kPanelSlice + ((chunk ^ (row >> 1)) & 3) * 16;
}

// Byte offset of entry (row, col) of a rows x k operand packed in panels of `panel_rows` rows (B permuted).
inline size_t panel_offset(const uint32_t row, const uint32_t col, const uint32_t k, const uint32_t panel_rows) {
  uint32_t q = row % panel_rows;
  if (panel_rows == kPanelRowsB) {
    const uint32_t x = q % kPanelSpan, y = x - 64;
    const uint32_t t = x < 64 ? x / 16 : y / 8, j = x < 64 ? (x % 16) >> 1 : 8 + ((y % 8) >> 1);
    q = q - x + 8 * j + 2 * t + (x & 1);
  }
  const size_t panel = size_t(row / panel_rows) * (k / kPanelSlice) + col / kPanelSlice;
  return panel * panel_rows * kPanelSlice + panel_swizzle(q, (col % kPanelSlice) / 16) + col % 16;
}

// ---- Extractor (`utils::xor_fold_extract`) ----
inline uint32_t fold_word(const uint32_t lane, const float value) {
  const uint32_t x = lane * 0x9e3779b1u + f2u(value);
  return (x << 13) | (x >> 19);
}

} // namespace pearlhash_v4

#if defined(PEARLHASH_V4_FLOAT_CONTROL)
#pragma float_control(pop)
#undef PEARLHASH_V4_FLOAT_CONTROL
#endif

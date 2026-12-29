// Copyright GNU GPLv3 (c) 2023-2026 MoneroOcean <support@moneroocean.stream>

#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>

namespace mom::job_boundary {

inline std::string_view strip_hex_prefix(std::string_view hex) {
  const bool prefixed = hex.size() >= 2 && hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X');
  return prefixed ? hex.substr(2) : hex;
}

// Lower-case hex with a 0x prefix and no padding (0 is "0x0"): the MSR register and value text that
// parse_unsigned(text, out, 16, true) reads back.
inline std::string hex_text(const std::uint64_t value) {
  char text[2 + 16] = {'0', 'x'};
  return std::string(text, std::to_chars(text + 2, text + sizeof(text), value, 16).ptr);
}

// Parse a complete unsigned number in `base` (2..36), rejecting empty text, stray characters and
// overflow; `out` is written only on success. Hex input may carry a 0x prefix when allowed.
template <typename UInt>
inline bool parse_unsigned(std::string_view text, UInt& out, int base = 10, bool allow_hex_prefix = false) {
  static_assert(std::is_integral_v<UInt> && std::is_unsigned_v<UInt> && !std::is_same_v<UInt, bool>,
                "UInt must be an unsigned integer type");
  if (base < 2 || base > 36) return false;
  if (allow_hex_prefix && base == 16) text = strip_hex_prefix(text);
  if (text.empty()) return false;
  UInt value{};
  const char* const end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, value, base);
  if (parsed.ec != std::errc{} || parsed.ptr != end) return false;
  out = value;
  return true;
}

// Split "left<delimiter>right" where both sides are non-empty and the delimiter occurs once.
inline bool split_once(std::string_view text, char delimiter, std::string_view& left, std::string_view& right) {
  const std::size_t position = text.find(delimiter);
  if (position == std::string_view::npos || position == 0 || position + 1 == text.size()) return false;
  if (text.find(delimiter, position + 1) != std::string_view::npos) return false;
  left = text.substr(0, position);
  right = text.substr(position + 1);
  return true;
}

// Protocol byte order of the embedded nonce: Iron Fish FishHash headers, XelisHashV3, NexaPow and
// BeamHash III store it big-endian; every other embedded-nonce layout is little-endian.
inline bool nonce_big_endian(std::string_view algo, std::size_t blob_size) {
  return (algo == "fishhash" && blob_size == 180) || algo == "xelishashv3" || algo == "nexapow" || algo == "beamhash3";
}

inline std::size_t fishhash_nonce_offset(std::size_t blob_size) {
  if (blob_size == 40) return 32;
  if (blob_size == 180) return 172;
  return std::numeric_limits<std::size_t>::max();
}

inline bool valid_fishhash_layout(std::size_t blob_size, std::size_t offset) {
  const std::size_t expected = fishhash_nonce_offset(blob_size);
  return expected != std::numeric_limits<std::size_t>::max() && offset == expected;
}

inline bool valid_karlsenhashv2_layout(std::size_t blob_size, std::size_t offset) {
  return blob_size == 80 && offset == 72;
}

inline bool valid_nexapow_size(std::size_t blob_size) { return blob_size == 40 || blob_size == 44 || blob_size == 48; }

inline bool valid_nexapow_layout(std::size_t blob_size, std::size_t offset) {
  return valid_nexapow_size(blob_size) && offset == blob_size - sizeof(std::uint64_t);
}

inline bool valid_cn_gpu_input(std::size_t size) { return size > 0 && size <= 135; }

inline bool valid_beamhash3_input(std::size_t size) { return size == 44; }

inline bool padded_u32_range_fits(std::uint32_t count, std::uint32_t alignment) {
  return alignment != 0 && count <= std::numeric_limits<std::uint32_t>::max() - (alignment - 1);
}

// PearlHash's M: a job's primary tuning value, or the 131072 default below the 128-row minimum. A test
// uses a compact square instead: 2048 on the native HIP path, whose first row slice then exercises the
// native cache traversal, and 256 elsewhere.
inline std::uint64_t pearlhash_effective_m(bool test, bool native, std::uint64_t intensity) {
  return test ? (native ? 2048 : 256) : (intensity >= 128 ? intensity : 131072);
}

// Accept only PearlHash matrix profiles whose dimensions keep tile, transcript and proof indices
// inside the 32-bit signed ranges the kernels use, and whose M*N*K product fits uint64_t.
inline bool valid_pearlhash_shape(std::uint64_t m, std::uint64_t n, std::uint64_t k, std::uint64_t rank) {
  const bool rank_power_of_two = rank && (rank & (rank - 1)) == 0;
  constexpr std::uint64_t max_dimension = std::uint64_t{1} << 24, max_k = std::uint64_t{1} << 16;
  if (m < 128 || m > max_dimension || m % 32 || n < 128 || n > max_dimension || n % 32 || k < 1024 || k > max_k ||
      k % 64 || rank < 128 || rank > 1024 || !rank_power_of_two || k < 16 * rank || k > 4 * rank * rank) {
    return false;
  }
  const std::uint64_t tile_rows = m / 16, tile_columns = n / 16;
  const std::uint64_t maximum = std::numeric_limits<std::uint64_t>::max();
  const std::uint64_t signed_max = std::numeric_limits<std::int32_t>::max();
  return m <= signed_max / rank && n <= signed_max / rank && m <= signed_max / k &&
         tile_rows <= signed_max / tile_columns && n <= maximum / m && m * n <= maximum / k;
}

// Certificate V4 (FP8) shapes: the protocol fixes rank 32, MoM's k is a multiple of 1024 in [1024, 65536], and MoM's
// persistent search covers 16x16 lottery tiles in blocks of 256 A rows by 192 B rows, so M and N are whole blocks.
// Every byte, tile and M*N*K count stays inside the ranges the kernels and the PlainProofV4 encoder use.
inline bool valid_pearlhash_v4_shape(std::uint64_t m, std::uint64_t n, std::uint64_t k, std::uint64_t rank) {
  constexpr std::uint64_t max_dimension = std::uint64_t{1} << 24;
  if (rank != 32 || m < 256 || m > max_dimension || m % 256 || n < 192 || n > max_dimension || n % 192 || k < 1024 ||
      k > (std::uint64_t{1} << 16) || k % 1024)
    return false;
  const std::uint64_t signed_max = std::numeric_limits<std::int32_t>::max();
  return (m / 16) <= signed_max / (n / 16) && m * n <= std::numeric_limits<std::uint64_t>::max() / k;
}

// For non-test C29 dispatches, 0 means a new graph, 1 recovers an earlier proof, and -1 is drained.
inline constexpr std::uint64_t c29_completed_graphs(int result) { return result == 0 ? 1 : 0; }

// A counter step overflowed when it wrapped or changed a pool-owned (masked) prefix bit.
inline bool nonce_overflowed(std::uint64_t previous, std::uint64_t next, std::uint64_t protected_mask) {
  return previous > next || (previous & protected_mask) != (next & protected_mask);
}

// result = base + index * stride without wrapping UInt or changing the masked prefix bits.
template <typename UInt>
inline bool nonce_with_offset(UInt base, std::uint64_t index, std::uint64_t stride, UInt protected_mask, UInt& result) {
  static_assert(std::is_integral_v<UInt> && std::is_unsigned_v<UInt> && !std::is_same_v<UInt, bool>,
                "UInt must be an unsigned integer type");
  if (index && stride > std::numeric_limits<std::uint64_t>::max() / index) return false;
  const std::uint64_t offset = index * stride;
  const UInt maximum = std::numeric_limits<UInt>::max();
  if (offset > static_cast<std::uint64_t>(maximum - base)) return false;
  const UInt candidate = static_cast<UInt>(base + static_cast<UInt>(offset));
  if (protected_mask && (base & protected_mask) != (candidate & protected_mask)) return false;
  result = candidate;
  return true;
}

// PearlHash kernels consume a uint32_t seed even though the native ABI carries it in a uint64_t.
// Keep the worker/thread partition arithmetic wide, but refuse any starting point or successor
// that would leave the low-32-bit domain and repeat an earlier seed.
inline bool pearl_seed_start(std::uint32_t slot, std::uint32_t thread_id, std::uint32_t thread_num,
                             std::uint32_t stride, std::uint32_t& start) {
  return thread_num && thread_id < thread_num && stride &&
         nonce_with_offset<std::uint32_t>(slot, thread_id, stride, 0, start);
}

inline bool pearl_seed_next(std::uint32_t current, std::uint64_t step, std::uint32_t& next) {
  return step && nonce_with_offset<std::uint32_t>(current, 1, step, 0, next);
}

// Visit each target hit a single-blob GPU entry point reported; sycl/lib.h places hit i at
// slot i of its nonce and hash arrays. A count outside [0, capacity] breaks that ABI, so it
// visits nothing rather than reading unwritten or out-of-bounds slots.
template <typename Visit> inline bool for_each_gpu_hit(int hits, unsigned capacity, Visit&& visit) {
  if (hits < 0 || static_cast<unsigned>(hits) > capacity) return false;
  for (unsigned i = 0; i < static_cast<unsigned>(hits); ++i) visit(i);
  return true;
}

// For a batch of `count` nonces starting at `first` with `lane_stride` between lanes, set `last` to its final nonce and
// `next` to the following batch start (`first + batch_stride`). Returns false when this batch or the next one leaves
// the counter range; `last` is then still valid if only the next batch overflowed.
template <typename UInt>
inline bool next_nonce_batch(UInt first, std::uint64_t count, std::uint64_t lane_stride, std::uint64_t batch_stride,
                             UInt protected_mask, UInt& last, UInt& next) {
  if (!count || !nonce_with_offset(first, count - 1, lane_stride, protected_mask, last)) { return false; }
  UInt next_last = 0;
  return nonce_with_offset(first, 1, batch_stride, protected_mask, next) &&
         nonce_with_offset(next, count - 1, lane_stride, protected_mask, next_last);
}

// Walk from the low byte to the high byte in either wire order.
template <typename UInt> constexpr std::size_t nonce_byte(std::size_t i, bool big_endian) {
  static_assert(std::is_integral_v<UInt> && std::is_unsigned_v<UInt> && !std::is_same_v<UInt, bool>,
                "UInt must be an unsigned integer type");
  return big_endian ? sizeof(UInt) - 1 - i : i;
}

template <typename UInt> inline UInt load_nonce(const std::uint8_t* data, bool big_endian) {
  UInt value = 0;
  for (std::size_t i = 0; i < sizeof(UInt); ++i)
    value |= static_cast<UInt>(data[nonce_byte<UInt>(i, big_endian)]) << (i * 8);
  return value;
}

template <typename UInt> inline void store_nonce(std::uint8_t* data, UInt value, bool big_endian) {
  for (std::size_t i = 0; i < sizeof(UInt); ++i)
    data[nonce_byte<UInt>(i, big_endian)] = static_cast<std::uint8_t>(value >> (i * 8));
}

// Decode into hex.size() / 2 bytes. Reject a partial byte before writing to the output.
inline bool decode_hex(std::string_view hex, std::uint8_t* out) {
  if (hex.size() % 2 != 0) return false;
  for (std::size_t i = 0; i < hex.size(); i += 2) {
    if (!parse_unsigned(hex.substr(i, 2), out[i / 2], 16)) return false;
  }
  return true;
}

// Equihash proof lengths fit the one- or three-byte form of Bitcoin CompactSize.
inline unsigned write_compact_size16(const std::uint16_t size, std::uint8_t* out) {
  if (size < 253) {
    out[0] = static_cast<std::uint8_t>(size);
    return 1;
  }
  out[0] = 253;
  out[1] = static_cast<std::uint8_t>(size);
  out[2] = static_cast<std::uint8_t>(size >> 8);
  return 3;
}

// Parse a nonzero 256-bit big-endian target of 2..64 hex digits (even length, no prefix),
// left-padding shorter values with zeros.
inline bool parse_big_target(std::string_view hex, std::uint8_t (&out)[32]) {
  if (hex.empty() || hex.size() > 64 || (hex.size() & 1)) return false;
  std::fill(std::begin(out), std::end(out), std::uint8_t{0});
  if (!decode_hex(hex, out + 32 - hex.size() / 2)) return false;
  return std::any_of(std::begin(out), std::end(out), [](std::uint8_t byte) { return byte != 0; });
}

// A pool share target as the workers compare it. Algorithms whose kernels test the full 256-bit
// value use `bytes` (word is then 1, marking an active target); the CryptoNight, RandomX, C29 and
// KawPoW paths compare one 64-bit word against the hash's most-significant word.
struct ShareTarget {
  bool full = false;
  std::uint64_t word = 0;
  std::uint8_t bytes[32]{};
};

inline bool uses_full_target(std::string_view algo) {
  return algo == "etchash" || algo == "octopus" || algo == "autolykos2" || algo == "pearlhash" || algo == "fishhash" ||
         algo == "c30" || algo == "equihash192_7" || algo == "zelhash" || algo == "zhash" || algo == "beamhash3" ||
         algo == "karlsenhashv2" || algo == "hoohash" || algo == "walahash" || algo == "verthash" ||
         algo == "xelishashv3" || algo == "nexapow" || algo == "qpow";
}

// Parse the job's target hex (without 0x prefix). Full targets are big-endian on the wire; the
// Kaspa-family and Verthash kernels compare little-endian hash words, so their bytes are reversed
// (byte 31 becomes the most significant). Word targets: KawPoW and values longer than 16 digits
// are the most-significant word of a big-endian 256-bit target, 9..16 digits a little-endian
// uint64, and up to 8 digits a little-endian uint32 compact target expanded to the equivalent
// 64-bit threshold. A zero target is invalid.
inline bool parse_share_target(std::string_view algo, std::string_view hex, ShareTarget& target) {
  target = ShareTarget{};
  if (uses_full_target(algo)) {
    if (!parse_big_target(hex, target.bytes)) return false;
    if (algo == "karlsenhashv2" || algo == "hoohash" || algo == "walahash" || algo == "verthash")
      std::reverse(std::begin(target.bytes), std::end(target.bytes));
    target.full = true;
    target.word = 1;
    return true;
  }
  std::uint8_t bytes[32]{};
  if (hex.empty() || hex.size() > 64 || !decode_hex(hex, bytes)) return false;
  const bool high_word = algo == "kawpow" || hex.size() > 16;
  const std::uint64_t value = load_nonce<std::uint64_t>(bytes, high_word);
  if (!value) return false;
  constexpr std::uint64_t compact_limit = std::numeric_limits<std::uint32_t>::max();
  target.word =
      high_word || hex.size() > 8 ? value : std::numeric_limits<std::uint64_t>::max() / (compact_limit / value);
  return true;
}

// Ergo consensus: the Autolykos2 table holds N rows, 2^26 until height 614,400, then 5 % more every 51,200 blocks
// (each step truncates before the increase) until N stops growing at height 4,198,400.
constexpr std::uint32_t AUTOLYKOS2_INIT_N = 0x04000000U, AUTOLYKOS2_MAX_N = 0x7FC9FF98U;
constexpr std::uint32_t AUTOLYKOS2_INCREASE_START = 600U * 1024U, AUTOLYKOS2_INCREASE_END = 4198400U,
                        AUTOLYKOS2_INCREASE_PERIOD = 50U * 1024U;
constexpr std::uint32_t autolykos2_n(const std::uint32_t height) {
  if (height < AUTOLYKOS2_INCREASE_START) return AUTOLYKOS2_INIT_N;
  if (height >= AUTOLYKOS2_INCREASE_END) return AUTOLYKOS2_MAX_N;
  std::uint32_t n = AUTOLYKOS2_INIT_N;
  const std::uint32_t iters = (height - AUTOLYKOS2_INCREASE_START) / AUTOLYKOS2_INCREASE_PERIOD + 1;
  for (std::uint32_t i = 0; i < iters; ++i) n = n / 100U * 105U;
  return n;
}

// DAG epochs of ProgPoW 0.9.2 (Epic Cash and Zano) and of Conflux Octopus.
constexpr std::uint32_t PROGPOW_EPOCH_LENGTH = 30000;
constexpr std::uint64_t OCTOPUS_EPOCH_LENGTH = std::uint64_t{1} << 19;

// The part of a block height that sets the compute configuration of a route whose live jobs carry no seed: the
// Autolykos2 N and the Epic ProgPoW and Octopus DAG epochs. A new one rebuilds the table or DAG at another size, so
// the hashrate window restarts; every other route (a seeded job changes its seed instead) gives one value for all
// heights.
inline std::uint64_t height_epoch(const std::string_view algo, const std::uint32_t height) {
  if (algo == "autolykos2") return autolykos2_n(height);
  if (algo == "progpow") return height / PROGPOW_EPOCH_LENGTH;
  if (algo == "octopus") return height / OCTOPUS_EPOCH_LENGTH;
  return 0;
}

} // namespace mom::job_boundary

#if defined(MOM_SYCL_PORTABLE_OPENCL)
#define AUTOLYKOS_DEVICE_INLINE inline __attribute__((always_inline))
#else
#define AUTOLYKOS_DEVICE_INLINE inline
#endif

constexpr uint32_t CONST_MES_SIZE = 8192;
constexpr uint32_t K_LEN = 32;
constexpr uint32_t TABLE_ENTRY_BYTES = 32;

// The consensus table size N of a height (native/job-boundary.h, which the includer provides).
using mom::job_boundary::autolykos2_n;

// Device memory a table must leave free: results and the runtime's own use. State::ensure_table also tries the
// allocation with the dispatch's headroom, so this only caps the plan where a driver would overcommit device memory.
constexpr uint64_t TABLE_RESERVE_BYTES = 256ULL << 20;

// A truncated table of R = f N rows evaluates only the nonces whose 33 rows it holds, a share f^33 of them, so an
// evaluated nonce costs about 2 / f^33 compressions and 1 / f^32 + 32 row reads. Below 0.85 N (213 candidates per
// evaluated nonce, a sixth of the full rate) it keeps little lead over recomputing rows, so no table is kept.
inline uint32_t autolykos_table_min_rows(const uint32_t n_len) { return n_len / 20U * 17U; }

// Rows of the precomputed table on a device with global_bytes of memory: all n_len rows when they and the reserve fit,
// else as many as fit down to autolykos_table_min_rows, else none (every nonce then recomputes its rows).
inline uint32_t autolykos_table_rows(const uint64_t global_bytes, const uint32_t n_len) {
  const uint64_t fit =
      global_bytes > TABLE_RESERVE_BYTES ? (global_bytes - TABLE_RESERVE_BYTES) / TABLE_ENTRY_BYTES : 0;
  if (fit >= n_len) return n_len;
  return fit >= autolykos_table_min_rows(n_len) ? static_cast<uint32_t>(fit) : 0;
}

// The rows to try first: the plan, or fewer where the runtime reports free memory (free_bytes, 0 if unknown), so the
// first trial normally fits; none below autolykos_table_min_rows. A failed CUDA allocation prints a runtime error line
// per trial.
inline uint32_t autolykos_first_trial_rows(const uint32_t planned, const uint32_t n_len, const uint64_t free_bytes,
                                           const uint64_t headroom) {
  if (!free_bytes) return planned;
  const uint64_t fit = free_bytes > headroom ? (free_bytes - headroom) / TABLE_ENTRY_BYTES : 0;
  return fit >= autolykos_table_min_rows(n_len) ? static_cast<uint32_t>(std::min<uint64_t>(planned, fit)) : 0;
}

// What the dispatch still allocates after the table: kernel stacks and results, and for the split search the part of
// its index words (32 bytes a nonce) and row flags (1 byte) not yet held from an earlier plan. Held scratch already
// counts as used in the free memory the runtime reports, so it must not be budgeted again.
inline uint64_t autolykos_table_headroom(const uint32_t intensity, const bool split, const uint32_t bhashes_held,
                                         const uint32_t held_flags) {
  const auto missing = [&](const uint32_t held) { return intensity > held ? uint64_t{intensity - held} : 0; };
  return (64ULL << 20) + (split ? missing(bhashes_held) * 32U + missing(held_flags) : 0);
}

// Try `planned` rows, then N / 256 fewer at a time, the last trial exactly at autolykos_table_min_rows; fits(rows)
// allocates and says whether it succeeded. Returns the rows that fit, 0 if not even the floor did.
template <typename Fits> uint32_t autolykos_allocate_rows(const uint32_t planned, const uint32_t n_len, Fits&& fits) {
  const uint32_t least = autolykos_table_min_rows(n_len), step = std::max(n_len / 256U, 1U);
  if (!least || planned < least) return 0;
  for (uint32_t rows = planned;; rows = rows - least > step ? rows - step : least) {
    if (fits(rows)) return rows;
    if (rows == least) return 0;
  }
}

// A table that did not fit at failed_height, after `failures` failed plans in a row, is planned again 1, 2, 4 ... and
// at most 64 blocks later (memory another process held may be free again, also at the last N, which never changes),
// and at once on a lower height.
inline bool autolykos_table_retry_due(const uint32_t failures, const uint32_t failed_height, const uint32_t height) {
  if (height < failed_height) return true;
  const uint32_t wait = 1U << std::min(failures ? failures - 1U : 0U, 6U);
  return height - failed_height >= wait;
}

// Items per launch of the search without a table, where every nonce recomputes its 33 rows (2,148 compressions instead
// of 3): one launch of a whole batch runs for seconds, which trips the Windows display-driver timeout and the xe
// scheduler resets the table build is chunked for. A compute unit is an NVIDIA SM, an AMD CU or an Intel EU, which hold
// very different thread counts, so launches are sized by time: four work-groups per compute unit until one is timed,
// then the timed launch scaled to RECOMPUTE_LAUNCH_US, growing at most 8x so one fast outlier cannot plan a launch of
// seconds, and never below four work-groups per compute unit, which a first launch that waited for the JIT would
// otherwise plan (an 18.7 s first launch on an RTX 5060 Ti took 170 s of one-work-group launches to recover). Always
// whole multiples of that launch, or the batch: a work-item runs for milliseconds here, so a launch that ends in a
// part-filled wave of work-groups idles the device for most of a work-item's time (Arc B580: 58 launches of up to
// 212 ms per batch, cut at work-groups, ran 5.4 % below one launch of the batch).
constexpr uint64_t RECOMPUTE_LAUNCH_US = 200000;
inline size_t autolykos_recompute_launch_items(const size_t batch_items, const uint32_t compute_units,
                                               const uint32_t workgroup, const size_t timed_items = 0,
                                               const uint64_t timed_us = 0) {
  const uint64_t group = std::max(workgroup, 1U), least = uint64_t{std::max(compute_units, 1U)} * group * 4U;
  uint64_t items = least;
  if (timed_items && timed_us)
    items = std::max(least,
                     std::min(uint64_t{timed_items} * RECOMPUTE_LAUNCH_US / timed_us, uint64_t{timed_items} * 8U));
  return static_cast<size_t>(std::min<uint64_t>(batch_items, items / least * least));
}

// Select an IV word without device-global tables on the portable backend.
inline uint64_t blake2b_iv(const unsigned index) {
  if constexpr (mom_sycl_portable_opencl) {
    switch (index) {
    case 0: return mom_blake2b::IV[0];
    case 1: return mom_blake2b::IV[1];
    case 2: return mom_blake2b::IV[2];
    case 3: return mom_blake2b::IV[3];
    case 4: return mom_blake2b::IV[4];
    case 5: return mom_blake2b::IV[5];
    case 6: return mom_blake2b::IV[6];
    default: return mom_blake2b::IV[7];
    }
  } else {
    return mom_blake2b::IV[index];
  }
}

// Decode packed schedule selectors to avoid portable device-global constant loads.
AUTOLYKOS_DEVICE_INLINE uint8_t blake2b_sigma(const unsigned round, const unsigned index) {
  // Rounds 1 and 11 share this permutation. Keeping it as the initialized/default value avoids an
  // llvm-spirv switch phi with two identical incoming edges, which Mesa's SPIR-V validator rejects.
  uint64_t packed = 0x357b20c16df984aeULL;
  switch (round) {
  case 0: packed = 0xfedcba9876543210ULL; break;
  case 2: packed = 0x491763eadf250c8bULL; break;
  case 3: packed = 0x8f04a562ebcd1397ULL; break;
  case 4: packed = 0xd386cb1efa427509ULL; break;
  case 5: packed = 0x91ef57d438b0a6c2ULL; break;
  case 6: packed = 0xb8293670a4def15cULL; break;
  case 7: packed = 0xa2684f05931ce7bdULL; break;
  case 8: packed = 0x5a417d2c803b9ef6ULL; break;
  case 9: packed = 0x0dc3e9bf5167482aULL; break;
  case 10: packed = 0xfedcba9876543210ULL; break;
  default: break;
  }
  return static_cast<uint8_t>((packed >> (index * 4U)) & 0xfU);
}

struct AutolykosJobData {
  uint8_t message[HASH_LEN], target[HASH_LEN];
};

struct AutolykosPortableResult {
  uint32_t found;
  uint64_t nonce;
  uint8_t output[HASH_LEN];
};

// Fast unsigned remainder by a runtime divisor. The K_LEN=32 dataset reads do `idx % n_len` per nonce and n_len is a
// per-height runtime value. Keeping this divide-free helps both NVIDIA's nvptx image and Intel Level Zero on Arc. M =
// floor(2^64 / n_len) + 1 is precomputed once on the host (modM), then x % n_len == hi64( (M*x mod 2^64) * n_len ).
// Bit-exact for x, n_len in [1, 2^32). Build the reciprocal for 32-bit remainder; zero denotes an unused modulus.
inline uint64_t modM(const uint32_t d) { return d ? (0xFFFFFFFFFFFFFFFFULL / d) + 1ULL : 0ULL; }

AUTOLYKOS_DEVICE_INLINE uint32_t mod_u32(const uint32_t x, const uint32_t d, const uint64_t M) {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  // The high word of ceil(2^64 / d) is floor(2^32 / d) for d > 1.
  // The quotient can be one low, so one subtraction repairs the remainder.
  // The shorter expression spills on SM 12.0 at 256 threads.
  const int sm = mom::nvidia::ptx_target_sm(60);
  if (sm == 75 || sm == 86) {
    const uint32_t q = static_cast<uint32_t>((x * (M >> 32)) >> 32);
    const uint32_t r = x - q * d;
    return d <= 1 ? 0 : (r >= d ? r - d : r);
  }
#endif
  return static_cast<uint32_t>(mom_mul_hi_u64(M * static_cast<uint64_t>(x), static_cast<uint64_t>(d)));
}

// Build a floor reciprocal for 64-bit division, handling exact reciprocal boundaries.
inline uint64_t divM64(const uint32_t d) {
  if (!d) return 0;
  const uint64_t q = 0xFFFFFFFFFFFFFFFFULL / d;
  return (0xFFFFFFFFFFFFFFFFULL % d) == static_cast<uint64_t>(d - 1U) ? q + 1ULL : q;
}

// Exact Barrett reduction for h3 = uint64 % n_len. For x < 2^64 and d < 2^32, q = high64(x * floor(2^64/d)) is at most
// one low, so one subtraction after x - q*d produces the exact remainder. Reduce a 64-bit input with one correction;
// the floor reciprocal cannot overestimate.
AUTOLYKOS_DEVICE_INLINE uint32_t mod_u64(const uint64_t x, const uint32_t d, const uint64_t M) {
  if (d <= 1) return 0;
  const uint64_t q = mom_mul_hi_u64(x, M);
  uint64_t r = x - q * static_cast<uint64_t>(d);
  if (r >= d) r -= d;
  return static_cast<uint32_t>(r);
}

// Byte-swap one 32-bit word in registers (bswap32_dev uses volatile stack bytes for portable OpenCL).
// On non-portable SPIR-V, rotate + bitselect lowers to 16-wide 32-bit rol + bfn instead of folding
// paired swaps into llvm.bswap.i64, which Windows IGC 1.70 miscompiles on Xe2 64-byte GRFs (M8 offsets
// scaled for 32-byte GRFs corrupt lanes 8..15 and write out-of-bounds GRF r128 in 128-GRF SIMD16).
AUTOLYKOS_DEVICE_INLINE uint32_t autolykos_swap32_dev(const uint32_t v) {
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__SPIR__) || defined(__SPIRV__))
  if constexpr (!mom_sycl_portable_opencl) return sycl::bitselect(sycl::rotate(v, 24U), sycl::rotate(v, 8U), 0x00FF00FFU);
#endif
  return (v >> 24) | ((v >> 8) & 0x0000FF00U) | ((v << 8) & 0x00FF0000U) | (v << 24);
}

// Preserve explicit byte operations on portable stacks that mislower canonical swaps.
AUTOLYKOS_DEVICE_INLINE uint64_t bswap64_dev(const uint64_t value) {
  if constexpr (mom_sycl_portable_opencl) {
    // Keep this as ordinary shifts for OpenCL SPIR-V consumers. LLVM otherwise recognizes the
    // expression as llvm.bswap, which llvm-spirv can leave as an unresolved implementation helper.
    volatile uint64_t source = value;
    uint64_t result = 0;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const volatile uint64_t byte = (source >> (i * 8U)) & 0xffU;
      result |= byte << ((7U - i) * 8U);
    }
    return result;
  } else {
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__SPIR__) || defined(__SPIRV__))
    return (static_cast<uint64_t>(autolykos_swap32_dev(static_cast<uint32_t>(value))) << 32) |
           static_cast<uint64_t>(autolykos_swap32_dev(static_cast<uint32_t>(value >> 32)));
#else
    return ((value & 0x00000000000000FFULL) << 56) | ((value & 0x000000000000FF00ULL) << 40) |
           ((value & 0x0000000000FF0000ULL) << 24) | ((value & 0x00000000FF000000ULL) << 8) |
           ((value & 0x000000FF00000000ULL) >> 8) | ((value & 0x0000FF0000000000ULL) >> 24) |
           ((value & 0x00FF000000000000ULL) >> 40) | ((value & 0xFF00000000000000ULL) >> 56);
#endif
  }
}

// Use volatile byte extraction to retain the portable compiler workaround.
AUTOLYKOS_DEVICE_INLINE uint32_t bswap32_dev(const uint32_t value) {
  volatile uint32_t source = value;
  uint32_t result = 0;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    const volatile uint32_t byte = (source >> (i * 8U)) & 0xffU;
    result |= byte << ((3U - i) * 8U);
  }
  return result;
}

// Retain explicit portable shift halves; callers use nonzero shifts below 64.
AUTOLYKOS_DEVICE_INLINE uint64_t rotr64_dev(const uint64_t value, const unsigned shift) {
  if constexpr (mom_sycl_portable_opencl) {
    volatile uint64_t right = value >> shift, left = value << (64U - shift);
    return right | left;
  } else {
    return (value >> shift) | (value << (64U - shift));
  }
}

// Load consensus words bytewise, retaining the portable volatile-input workaround.
AUTOLYKOS_DEVICE_INLINE uint32_t load32_be_dev(const uint8_t* const input) {
  if constexpr (mom_sycl_portable_opencl) {
    const volatile uint8_t* const bytes = input;
    uint32_t value = static_cast<uint32_t>(bytes[0]) << 24;
    value |= static_cast<uint32_t>(bytes[1]) << 16;
    value |= static_cast<uint32_t>(bytes[2]) << 8;
    value |= static_cast<uint32_t>(bytes[3]);
    return value;
  } else {
    return (static_cast<uint32_t>(input[0]) << 24) | (static_cast<uint32_t>(input[1]) << 16) |
           (static_cast<uint32_t>(input[2]) << 8) | static_cast<uint32_t>(input[3]);
  }
}

AUTOLYKOS_DEVICE_INLINE uint64_t load64_be_dev(const uint8_t* const input) {
  return (static_cast<uint64_t>(load32_be_dev(input)) << 32) | static_cast<uint64_t>(load32_be_dev(input + 4));
}

// Read one little-endian 64-bit BLAKE2b message word.
AUTOLYKOS_DEVICE_INLINE uint64_t load64_le_dev(const uint8_t* const input) {
  return static_cast<uint64_t>(input[0]) | (static_cast<uint64_t>(input[1]) << 8) |
         (static_cast<uint64_t>(input[2]) << 16) | (static_cast<uint64_t>(input[3]) << 24) |
         (static_cast<uint64_t>(input[4]) << 32) | (static_cast<uint64_t>(input[5]) << 40) |
         (static_cast<uint64_t>(input[6]) << 48) | (static_cast<uint64_t>(input[7]) << 56);
}

// Store consensus word bytes explicitly on both native and portable paths.
AUTOLYKOS_DEVICE_INLINE void store32_be_dev(uint8_t* const output, const uint32_t value) {
  if constexpr (mom_sycl_portable_opencl) {
    volatile uint8_t* const bytes = output;
    bytes[0] = static_cast<uint8_t>(value >> 24);
    bytes[1] = static_cast<uint8_t>(value >> 16);
    bytes[2] = static_cast<uint8_t>(value >> 8);
    bytes[3] = static_cast<uint8_t>(value);
  } else {
    output[0] = static_cast<uint8_t>(value >> 24);
    output[1] = static_cast<uint8_t>(value >> 16);
    output[2] = static_cast<uint8_t>(value >> 8);
    output[3] = static_cast<uint8_t>(value);
  }
}

AUTOLYKOS_DEVICE_INLINE uint8_t word_byte_be_dev(const uint32_t word, const unsigned byte_index) {
  return static_cast<uint8_t>(word >> ((3U - byte_index) * 8U));
}

// Absorb big-endian consensus words as a little-endian Blake2b message lane.
AUTOLYKOS_DEVICE_INLINE uint64_t pack_be32_pair_as_blake_word(const uint32_t a, const uint32_t b) {
  if constexpr (mom_sycl_portable_opencl) {
    volatile uint32_t av = a, bv = b;
    uint64_t result = static_cast<uint64_t>((av >> 24) & 0xffU);
    result |= static_cast<uint64_t>((av >> 16) & 0xffU) << 8;
    result |= static_cast<uint64_t>((av >> 8) & 0xffU) << 16;
    result |= static_cast<uint64_t>(av & 0xffU) << 24;
    result |= static_cast<uint64_t>((bv >> 24) & 0xffU) << 32;
    result |= static_cast<uint64_t>((bv >> 16) & 0xffU) << 40;
    result |= static_cast<uint64_t>((bv >> 8) & 0xffU) << 48;
    result |= static_cast<uint64_t>(bv & 0xffU) << 56;
    return result;
  } else {
    return (static_cast<uint64_t>((a >> 24) & 0xffU) << 0) | (static_cast<uint64_t>((a >> 16) & 0xffU) << 8) |
           (static_cast<uint64_t>((a >> 8) & 0xffU) << 16) | (static_cast<uint64_t>(a & 0xffU) << 24) |
           (static_cast<uint64_t>((b >> 24) & 0xffU) << 32) | (static_cast<uint64_t>((b >> 16) & 0xffU) << 40) |
           (static_cast<uint64_t>((b >> 8) & 0xffU) << 48) | (static_cast<uint64_t>(b & 0xffU) << 56);
  }
}

// Apply Blake2b G with unsigned 64-bit wraparound and the reference rotation sequence.
AUTOLYKOS_DEVICE_INLINE void blake2b_g(uint64_t& a, uint64_t& b, uint64_t& c, uint64_t& d, const uint64_t x,
                                       const uint64_t y) {
  a = a + b + x;
  d = rotr64_dev(d ^ a, 32);
  c += d;
  b = rotr64_dev(b ^ c, 24);
  a = a + b + y;
  d = rotr64_dev(d ^ a, 16);
  c += d;
  b = rotr64_dev(b ^ c, 63);
}

// Compress one block with its cumulative byte count and optional final-block flag.
AUTOLYKOS_DEVICE_INLINE void blake2b_compress_dev(uint64_t h[8], const uint64_t m[16], const uint64_t t,
                                                  const bool last) {
  uint64_t v[16];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) v[i] = h[i];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) v[i + 8] = blake2b_iv(i);
  v[12] ^= t;
  if (last) v[14] = ~v[14];

  // Native builds unroll this loop and fold the constant table. The generic OpenCL profile keeps
  // the compact switch-based form to avoid multi-minute JIT compilation on CPU implementations.
#if defined(MOM_SYCL_PORTABLE_OPENCL)
#pragma unroll 1
#else
#pragma unroll
#endif
  for (unsigned r = 0; r < 12; ++r) {
    if constexpr (mom_sycl_portable_opencl) {
      blake2b_g(v[0], v[4], v[8], v[12], m[blake2b_sigma(r, 0)], m[blake2b_sigma(r, 1)]);
      blake2b_g(v[1], v[5], v[9], v[13], m[blake2b_sigma(r, 2)], m[blake2b_sigma(r, 3)]);
      blake2b_g(v[2], v[6], v[10], v[14], m[blake2b_sigma(r, 4)], m[blake2b_sigma(r, 5)]);
      blake2b_g(v[3], v[7], v[11], v[15], m[blake2b_sigma(r, 6)], m[blake2b_sigma(r, 7)]);
      blake2b_g(v[0], v[5], v[10], v[15], m[blake2b_sigma(r, 8)], m[blake2b_sigma(r, 9)]);
      blake2b_g(v[1], v[6], v[11], v[12], m[blake2b_sigma(r, 10)], m[blake2b_sigma(r, 11)]);
      blake2b_g(v[2], v[7], v[8], v[13], m[blake2b_sigma(r, 12)], m[blake2b_sigma(r, 13)]);
      blake2b_g(v[3], v[4], v[9], v[14], m[blake2b_sigma(r, 14)], m[blake2b_sigma(r, 15)]);
    } else {
      // Preserve the proven native source shape. DPC++ HIP miscompiled the equivalent helper-lambda
      // indexing form on gfx1200 and produced a deterministic wrong Autolykos hash.
      blake2b_g(v[0], v[4], v[8], v[12], m[mom_blake2b::SIGMA[r][0]], m[mom_blake2b::SIGMA[r][1]]);
      blake2b_g(v[1], v[5], v[9], v[13], m[mom_blake2b::SIGMA[r][2]], m[mom_blake2b::SIGMA[r][3]]);
      blake2b_g(v[2], v[6], v[10], v[14], m[mom_blake2b::SIGMA[r][4]], m[mom_blake2b::SIGMA[r][5]]);
      blake2b_g(v[3], v[7], v[11], v[15], m[mom_blake2b::SIGMA[r][6]], m[mom_blake2b::SIGMA[r][7]]);
      blake2b_g(v[0], v[5], v[10], v[15], m[mom_blake2b::SIGMA[r][8]], m[mom_blake2b::SIGMA[r][9]]);
      blake2b_g(v[1], v[6], v[11], v[12], m[mom_blake2b::SIGMA[r][10]], m[mom_blake2b::SIGMA[r][11]]);
      blake2b_g(v[2], v[7], v[8], v[13], m[mom_blake2b::SIGMA[r][12]], m[mom_blake2b::SIGMA[r][13]]);
      blake2b_g(v[3], v[4], v[9], v[14], m[mom_blake2b::SIGMA[r][14]], m[mom_blake2b::SIGMA[r][15]]);
    }
  }

#pragma unroll
  for (unsigned i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
}

// Initialize the unkeyed 32-byte digest parameters, not the 64-byte Blake2b default.
AUTOLYKOS_DEVICE_INLINE void blake2b256_init_dev(uint64_t h[8]) {
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) h[i] = blake2b_iv(i);
  h[0] ^= 0x01010020ULL;
}

// Serialize the truncated digest as little-endian Blake2b lanes.
AUTOLYKOS_DEVICE_INLINE void blake2b256_output_dev(const uint64_t h[8], uint8_t out[32]) {
#pragma unroll
  for (unsigned i = 0; i < 32; ++i) out[i] = static_cast<uint8_t>(h[i >> 3] >> ((i & 7U) * 8U));
}

// Hash at most one 128-byte block; the short search messages need no streaming state.
AUTOLYKOS_DEVICE_INLINE void blake2b256_oneblock_dev(const uint8_t* const input, const uint32_t len, uint8_t out[32]) {
  uint64_t h[8], m[16];
  blake2b256_init_dev(h);
#pragma unroll
  for (unsigned i = 0; i < 16; ++i) m[i] = 0;
  for (uint32_t i = 0; i < len; ++i) { m[i >> 3] |= static_cast<uint64_t>(input[i]) << ((i & 7U) * 8U); }
  blake2b_compress_dev(h, m, len, true);
  blake2b256_output_dev(h, out);
}

// Reference row derivation for the no-table path and independent fast-table verification.
AUTOLYKOS_DEVICE_INLINE void autolykos_prehash_digest_dev(const uint32_t index, const uint32_t height,
                                                          uint8_t digest[32]) {
  uint64_t h[8], m[16];
  blake2b256_init_dev(h);

  uint64_t ctr = 0;
  m[0] = pack_be32_pair_as_blake_word(index, height);
#pragma unroll
  for (unsigned i = 1; i < 16; ++i) m[i] = bswap64_dev(ctr++);

  uint64_t total = 0;
  for (unsigned block = 0; block < 64; ++block) {
    total += 128;
    blake2b_compress_dev(h, m, total, false);
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) m[i] = bswap64_dev(ctr++);
  }

  m[0] = bswap64_dev(CONST_MES_SIZE / sizeof(uint64_t) - 1);
#pragma unroll
  for (unsigned i = 1; i < 16; ++i) m[i] = 0;
  total += 8;
  blake2b_compress_dev(h, m, total, true);
  blake2b256_output_dev(h, digest);
}

// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
//
// HooHash search filter; included inside namespace mom_hoohash after blake3-device.inc.
//
// The matrix stage needs each row's product only modulo 1024: the branch test is frac(product / 1024) <= 0.02 and the
// output byte is the low byte of floor(product). A uint64_t in Q54 holds exactly that residue and wraps for free, so a
// linear term is one multiply-add and its branch test one compare.
//
// Lanes of one sub-group reach their nonlinear terms at different elements. Every lane therefore walks the 4096
// elements with its own cursor, and the sub-group alternates one nonlinear evaluation with runs of at most 16 linear
// steps: a lane that meets a nonlinear term waits for the next evaluation, and the nonlinear code runs once per round
// instead of once per lane and term. Nothing here names the sub-group size; a wider sub-group only shares more.
//
// The nonlinear argument keeps the consensus FP64 operations and its branch selectors are read from the bits of the
// same FP64 product, so they match canonical math wherever the device rounds those operations correctly. Only the
// periodic function value is approximated, in integer arithmetic. Every candidate is recomputed by the canonical host
// path, so a difference can only lose a share. Host comparisons with canonical math differed on about one nonce in
// 3e7: a table error that carries a sum across an integer, or a row of linear terms whose exact sum is an integer,
// where the rounding of the reference's own FP64 chain decides.

// One run is the 16 nibbles of a 64-bit window.
static constexpr unsigned PHASED_LUT_BITS = 12, PHASED_WINDOW = 16;
// The linear coefficients plus the spare entries a lane may read after its last element.
static constexpr size_t PHASED_TABLE = 4096 + PHASED_WINDOW;
// frac(product / 1024) <= 0.02 in Q54 modulo 1024; 0.02 * 2^64 is exact in a double.
static constexpr uint64_t PHASED_THRESHOLD = static_cast<uint64_t>(.02 * 0x1p64);

// Third-order Taylor terms of one periodic function about a grid point, per grid step: value and slope in Q60, the
// two curvature terms in Q46. The truncation error is below 2^-41 for exp(sin + cos) and below 2^-42 for sin^2.
struct PhasedEntry {
  int64_t value, slope;
  int32_t quadratic, cubic;
};

inline uint64_t shl_join(uint64_t a, uint64_t b, unsigned shift) {
  return shift ? (a << shift) | (b >> (64 - shift)) : a;
}

inline int64_t mul_hi_s64(int64_t a, int64_t b) {
  const uint64_t ua = static_cast<uint64_t>(a), ub = static_cast<uint64_t>(b);
  return static_cast<int64_t>(mom_mul_hi_u64(ua, ub) - (static_cast<uint64_t>(a >> 63) & ub) -
                              (static_cast<uint64_t>(b >> 63) & ua));
}

// The bits of 1 / 2pi, which is 4 / pi three places down; the two zero words stand for the bits above the binary
// point.
static constexpr uint64_t TURN_BITS[] = {0x0000000000000000ULL, 0x0000000000000000ULL, 0x0000000000000001ULL,
                                         0x45f306dc9c882a53ULL, 0xf84eafa3ea69bb81ULL, 0xb6c52b3278872083ULL,
                                         0xfca2c757bd778ac3ULL, 0x6e48dc74849ba5c0ULL};

// y / 2pi modulo 1 as a 64-bit fraction: the 53-bit significand times the 128-bit window of 1 / 2pi that the exponent
// selects, so the integer turns wrap away. Within two units for |y| < 2^247; larger arguments, which no job produces,
// only clamp the window.
inline uint64_t turn_fraction(uint64_t bits) {
  const uint32_t biased = static_cast<uint32_t>(bits >> 52) & 0x7ff;
  const uint64_t significand = (bits & ((1ULL << 52) - 1)) | (biased ? 1ULL << 52 : 0);
  // |y| is significand * 2^(max(biased, 1) - 1075), and bit 189 of TURN_BITS has weight 1/2.
  const int32_t raw = static_cast<int32_t>(biased ? biased : 1) - 1075 + 189;
  const uint32_t position = static_cast<uint32_t>(raw < 0 ? 0 : raw > 383 ? 383 : raw);
  const uint32_t word = position >> 6, shift = position & 63;
  const uint64_t z0 = shl_join(TURN_BITS[word], TURN_BITS[word + 1], shift);
  const uint64_t z1 = shl_join(TURN_BITS[word + 1], TURN_BITS[word + 2], shift);
  const uint64_t turn = z0 * significand + mom_mul_hi_u64(z1, significand);
  return bits >> 63 ? 0 - turn : turn;
}

// Evaluate a table at a turn fraction; Q60.
inline int64_t phased_lookup(const PhasedEntry* table, uint64_t turn) {
  const uint64_t rounded = turn + (1ULL << (63 - PHASED_LUT_BITS));
  const PhasedEntry term = table[rounded >> (64 - PHASED_LUT_BITS)];
  // Signed offset from the nearest grid point in grid steps, a 64-bit fraction in [-1/2, 1/2).
  const int64_t offset = static_cast<int64_t>((rounded << PHASED_LUT_BITS) ^ (1ULL << 63));
  const int32_t offset32 = static_cast<int32_t>(offset >> 32);
  const int32_t quadratic = term.quadratic + static_cast<int32_t>((static_cast<int64_t>(term.cubic) * offset32) >> 32);
  const int64_t slope = term.slope + ((static_cast<int64_t>(quadratic) * offset32) >> 18);
  return term.value + mul_hi_s64(slope, offset);
}

// The argument of one nonlinear term as the bits of its double, and the function it selects.
struct PhasedArgument {
  uint64_t y;
  bool periodic, exp_branch;
};

// The filter's only FP64 arithmetic: the consensus operations on one nonlinear term's argument, in the reference
// order. Every matrix entry is in [0, 1e6], so x is finite and nonnegative, each branch returns a finite value and the
// reference's nonfinite retry never runs.
inline PhasedArgument phased_argument(double entry, double hash_factor, uint32_t nibble, double nonce_term) {
  const double x = entry * hash_factor * nibble + nonce_term, scaled = x * .000001;
  const uint64_t scaled_bits = sycl::bit_cast<uint64_t>(scaled);
  const uint32_t biased = static_cast<uint32_t>(scaled_bits >> 52);
  PhasedArgument argument;
  uint32_t quadrant;
  double divisor;
  if (biased >= 1025 && biased <= 1077) {
    // 4 <= scaled < 2^55: scaled modulo 8 in Q61 is a left shift of the significand, so a = frac(scaled / 8) and
    // b = frac(scaled / 4) and their comparisons are exact, and 1 + b is exact because b has no bit below 2^-52.
    const uint64_t residue = ((scaled_bits & ((1ULL << 52) - 1)) | 1ULL << 52) << (biased - 1014);
    argument.exp_branch = residue < static_cast<uint64_t>(.33 * 0x1p64);
    argument.periodic = residue < static_cast<uint64_t>(.66 * 0x1p64);
    quadrant = static_cast<uint32_t>(residue >> 61) & 3;
    divisor = sycl::bit_cast<double>(0x3ff0000000000000ULL | (residue << 1) >> 12);
  } else {
    const double a = scaled / 8 - sycl::floor(scaled / 8), b = scaled / 4 - sycl::floor(scaled / 4);
    argument.exp_branch = a < .33;
    argument.periodic = a < .66;
    quadrant = b < .25 ? 0 : b < .5 ? 1 : b < .75 ? 2 : 3;
    divisor = 1 + b;
  }
  const double y = quadrant < 2 ? x + (quadrant ? -divisor : divisor) : quadrant == 2 ? x * divisor : x / divisor;
  argument.y = sycl::bit_cast<uint64_t>(y);
  return argument;
}

// One nonlinear term times nibble * 1234, in Q54 modulo 1024.
inline uint64_t phased_term(PhasedArgument argument, uint32_t nibble, const PhasedEntry* exp_table,
                            const PhasedEntry* sin2_table) {
  const uint32_t factor = nibble * 1234;
  if (argument.periodic) {
    const int64_t value = phased_lookup(argument.exp_branch ? exp_table : sin2_table, turn_fraction(argument.y));
    return static_cast<uint64_t>(value >> 6) * factor;
  }
  // 1 / sqrt(|y| + 1) * factor in single precision, from |y| truncated to a float: within 2^-21 of its value, which
  // is itself below 2^-9 unless |y| < 2^46.
  const uint32_t exponent = static_cast<uint32_t>(argument.y >> 52) & 0x7ff;
  const float truncated = exponent < 897 ? 0.0f
                                         : sycl::bit_cast<float>((exponent > 1150 ? 254u : exponent - 896) << 23 |
                                                                 (static_cast<uint32_t>(argument.y >> 29) & 0x7fffff));
  const float term = sycl::rsqrt(truncated + 1.0f) * static_cast<float>(factor);
  return static_cast<uint64_t>(term * 0x1p40f) << 14;
}

// How a run's linear steps are issued. LOOP stops at the first step that needs the nonlinear term. UNROLLED predicates
// sixteen steps on the same condition, so the run's coefficient loads issue together; PRELOADED also loads all sixteen
// before the first step, holding them in registers. The three give the same product.
enum PhasedRunForm : unsigned { PHASED_RUN_LOOP = 0, PHASED_RUN_UNROLLED = 1, PHASED_RUN_PRELOADED = 2 };
// The run's sixteen steps have a constant count, so the hint always fully unrolls them; the host test builds with GCC.
#if defined(__clang__)
#define MOM_PHASED_UNROLL _Pragma("unroll")
#else
#define MOM_PHASED_UNROLL
#endif

// Approximate matrix mixing for GPU filtering; canonical host math decides valid shares. `scaled` holds the linear
// coefficients matrix * 0.0001 in Q54 and the spare entries; a round is one nonlinear evaluation and `runs` runs of
// linear steps.
template <unsigned RunForm>
inline __attribute__((always_inline)) void filter_phased(const uint8_t first[32], uint32_t hash_mod, uint64_t nonce,
                                                         const double* matrix, const uint64_t* scaled,
                                                         const PhasedEntry* exp_table, const PhasedEntry* sin2_table,
                                                         uint32_t runs, uint8_t out[32]) {
  // Nibble j of the hash is nibble j & 15 of word j >> 4, most significant first.
  uint64_t nibbles[4];
  for (unsigned i = 0; i < 4; ++i) {
    uint64_t word = 0;
    for (unsigned j = 0; j < 8; ++j) word = word << 8 | first[8 * i + j];
    nibbles[i] = word;
  }
  const double hash_factor = hash_mod, nonce_term = static_cast<double>(nonce & 255);
  // `packed` collects the eight bytes of the current sixteen rows; sums[3 - n] ends as big-endian bytes 8n..8n+7.
  uint64_t product = 0, packed = 0, sums[4] = {}, window = 0;
  uint32_t cursor = 0, nibble = 0, row_value = 0;
  // The branch state survives a row change; only a zero leading nibble, which leaves the new product at 0, resets it.
  bool complex_branch = true;
  // Finish one element: the branch state for the next one, the row's floor at a row end, the next nibble.
  const auto advance = [&] {
    complex_branch = product <= PHASED_THRESHOLD;
    if (!(++cursor & 63)) {
      row_value = static_cast<uint32_t>(product >> 54);
      product = 0;
    }
    window <<= 4;
    nibble = static_cast<uint32_t>(window >> 60);
  };
  while (cursor < 4096) {
    for (uint32_t run = 0; run < runs; ++run) {
      // The next 16 nibbles from the cursor, wrapping at the row end; the top nibble is the cursor's.
      const uint32_t start = cursor, word = (cursor >> 4) & 3;
      window = shl_join(nibbles[word], nibbles[(word + 1) & 3], 4 * (cursor & 15));
      nibble = static_cast<uint32_t>(window >> 60);
      // A finished lane takes no step; one that finishes inside a run reads at most the spare entries.
      uint32_t steps = cursor < 4096 ? PHASED_WINDOW : 0;
      if (!run && steps && complex_branch && nibble) {
        product += phased_term(phased_argument(matrix[cursor], hash_factor, nibble, nonce_term), nibble, exp_table,
                               sin2_table);
        advance();
        --steps;
      }
      // A zero nibble leaves the product and the branch state as they are, so a waiting lane steps over it here.
      if constexpr (RunForm == PHASED_RUN_LOOP) {
        for (; steps && !(complex_branch && nibble); --steps) {
          product += scaled[cursor] * nibble;
          advance();
        }
      } else {
        // Step j reads element cursor + j of the run's start. A run starting at most at element 4096 reads at most
        // element 4111, inside the spare entries; a finished lane reads the first sixteen.
        const uint64_t* const coefficients = scaled + (steps ? cursor : 0);
        uint64_t preloaded[PHASED_WINDOW];
        if constexpr (RunForm == PHASED_RUN_PRELOADED) {
          MOM_PHASED_UNROLL
          for (unsigned j = 0; j < PHASED_WINDOW; ++j) preloaded[j] = coefficients[j];
        }
        bool live = true;
        MOM_PHASED_UNROLL
        for (unsigned j = 0; j < PHASED_WINDOW; ++j) {
          live = live && j < steps && !(complex_branch && nibble);
          if (live) {
            product += (RunForm == PHASED_RUN_PRELOADED ? preloaded[j] : coefficients[j]) * nibble;
            advance();
          }
        }
      }
      // A run crosses at most one row end. Byte n is the low byte of floor(row 2n) + floor(row 2n + 1).
      if (!((cursor ^ start) >> 6)) continue;
      const uint32_t rows = cursor >> 6;
      packed <<= (rows & 1) ? 8 : 0;
      packed = (packed & ~255ULL) | ((packed + row_value) & 255);
      if (rows & 15) continue;
      sums[3] = sums[2];
      sums[2] = sums[1];
      sums[1] = sums[0];
      sums[0] = packed;
    }
  }
  uint8_t mixed[32];
  for (unsigned i = 0; i < 32; ++i) mixed[i] = first[i] ^ static_cast<uint8_t>(sums[3 - i / 8] >> (56 - 8 * (i & 7)));
  blake3_dev(out, 32, mixed, 32);
}

inline PhasedEntry phased_entry(double value, double first, double second, double third, double step) {
  return {std::llrint(value * 0x1p60), std::llrint(first * step * 0x1p60),
          static_cast<int32_t>(std::lrint(second * step * step / 2 * 0x1p46)),
          static_cast<int32_t>(std::lrint(third * step * step * step / 6 * 0x1p46))};
}

// exp(sin + cos) and sin^2 with their first three derivatives on a 2^PHASED_LUT_BITS grid of one turn.
inline void phased_fill_tables(PhasedEntry* exp_table, PhasedEntry* sin2_table) {
  constexpr unsigned size = 1u << PHASED_LUT_BITS;
  constexpr double step = 6.28318530717958647693 / size;
  for (unsigned i = 0; i < size; ++i) {
    const double angle = step * i, sine = std::sin(angle), cosine = std::cos(angle);
    const double sum = sine + cosine, difference = cosine - sine, value = std::exp(sum);
    exp_table[i] = phased_entry(value, value * difference, value * (difference * difference - sum),
                                value * difference * (difference * difference - 3 * sum - 1), step);
    sin2_table[i] =
        phased_entry(sine * sine, 2 * sine * cosine, 2 * (cosine * cosine - sine * sine), -8 * sine * cosine, step);
  }
}

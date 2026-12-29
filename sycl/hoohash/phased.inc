// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
//
// HooHash search filter; included inside namespace mom_hoohash after blake3-device.inc.
//
// The matrix stage needs each row's product only modulo 1024: the branch test is frac(product / 1024) <= 0.02 and the
// output byte is the low byte of floor(product). A uint32_t in Q22 holds that residue and wraps for free, so a linear
// term is one 32-bit multiply-add and its branch test one compare. Each term carries a rounding error of at most
// 2^-23 times its nibble; summed over a row they move a row floor or a branch test on about one nonce in 5,000, which
// only loses that nonce (see the device test in hoohash.cpp).
//
// Lanes of one sub-group reach their nonlinear terms at different elements. Every lane therefore walks the 4096
// elements with its own cursor, and the sub-group alternates one nonlinear evaluation with runs of at most 16 linear
// steps: a lane that meets a nonlinear term waits for the next evaluation, and the nonlinear code runs once per round
// instead of once per lane and term. Nothing here names the sub-group size; a wider sub-group only shares more.
//
// The nonlinear argument keeps the consensus FP64 operations and its branch selectors are read from the bits of the
// same FP64 product, so they match canonical math wherever the device rounds those operations correctly. Only the
// periodic function value is approximated, in integer arithmetic. Every candidate is recomputed by the canonical host
// path, so a difference can only lose a share.

// SPIR-V keeps b3_round out of line even with constant round numbers. Specialize the fixed message schedule here.
template <unsigned R>
static inline __attribute__((always_inline)) void b3_fixed_round(uint32_t st[16], const uint32_t m[16]) {
  constexpr const uint8_t* sc = B3_MSG[R];
  b3_g(st, 0, 4, 8, 12, m[sc[0]], m[sc[1]]);
  b3_g(st, 1, 5, 9, 13, m[sc[2]], m[sc[3]]);
  b3_g(st, 2, 6, 10, 14, m[sc[4]], m[sc[5]]);
  b3_g(st, 3, 7, 11, 15, m[sc[6]], m[sc[7]]);
  b3_g(st, 0, 5, 10, 15, m[sc[8]], m[sc[9]]);
  b3_g(st, 1, 6, 11, 12, m[sc[10]], m[sc[11]]);
  b3_g(st, 2, 7, 8, 13, m[sc[12]], m[sc[13]]);
  b3_g(st, 3, 4, 9, 14, m[sc[14]], m[sc[15]]);
}

// HooHash consumes just the first eight output words.
static inline __attribute__((always_inline)) void b3_fixed(uint32_t out[8], const uint32_t cv[8], const uint32_t m[16],
                                                           uint32_t len, uint32_t flags) {
  uint32_t st[16] = {cv[0],    cv[1],    cv[2],    cv[3],    cv[4], cv[5], cv[6], cv[7],
                     B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3], 0,     0,     len,   flags};
  b3_fixed_round<0>(st, m);
  b3_fixed_round<1>(st, m);
  b3_fixed_round<2>(st, m);
  b3_fixed_round<3>(st, m);
  b3_fixed_round<4>(st, m);
  b3_fixed_round<5>(st, m);
  b3_fixed_round<6>(st, m);
  for (unsigned i = 0; i < 8; ++i) out[i] = st[i] ^ st[i + 8];
}

struct Header {
  uint32_t cv[8], tail0, tail1;
};

inline Header prepare_header(const uint8_t* input) {
  Header header;
  uint32_t m[16];
  for (unsigned i = 0; i < 16; ++i) m[i] = load32_le_dev(input + 4 * i);
  b3_fixed(header.cv, B3_IV, m, 64, 1);
  header.tail0 = load32_le_dev(input + 64);
  header.tail1 = load32_le_dev(input + 68);
  return header;
}

// One run is the 16 nibbles of a 64-bit window.
static constexpr unsigned PHASED_LUT_BITS = 12, PHASED_WINDOW = 16;
// The linear coefficients plus the spare entries a lane may read after its last element.
static constexpr size_t PHASED_TABLE = 4096 + PHASED_WINDOW;
// frac(product / 1024) <= 0.02 in Q22 modulo 1024; 0.02 * 2^32 is exact in a double.
static constexpr uint32_t PHASED_THRESHOLD = static_cast<uint32_t>(.02 * 0x1p32);

// One linear coefficient, matrix * 0.0001 rounded to Q22: below 100 * 2^22, so it fits. Rounding, not truncation, keeps
// the row sums unbiased.
inline uint32_t phased_coefficient(double entry) { return static_cast<uint32_t>(std::lround(entry * .0001 * 0x1p22)); }

// Third-order Taylor terms of one periodic function about a grid point, per grid step: value and slope in Q60, the
// two curvature terms in Q46. The truncation error is below 2^-41 for exp(sin + cos) and below 2^-42 for sin^2.
struct PhasedEntry {
  int64_t value, slope;
  int32_t quadratic, cubic;
};

constexpr uint64_t shl_join(uint64_t a, uint64_t b, unsigned shift) {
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

#if defined(__linux__) && !defined(_WIN32) && defined(MOM_SYCL_INTEL_LAYOUT)
#define MOM_HOOHASH_G21
#elif defined(__linux__) && !defined(_WIN32) && defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP) && \
    !defined(MOM_SYCL_PORTABLE_OPENCL) && !defined(MOM_SYCL_ADAPTIVECPP_CUDA) && !defined(MOM_SYCL_HAS_CUDA)
#define MOM_HOOHASH_RDNA
#endif

#if defined(MOM_HOOHASH_G21) || defined(MOM_HOOHASH_RDNA)

// All four argument branches give 1 <= y < 2^57. Subtraction starts at x >= 1e6 and division at x >= 3e6.
// At exponent e the reciprocal starts at bit e + 137. Omitting the last word of the 128-bit window changes
// the reciprocal by less than 2^-96, hence the turn by at most 2^-43 for a 53-bit significand.
struct G21Turns {
  struct alignas(16) Window {
    uint32_t d, c, b;
  };
  Window entries[64]{};
  constexpr G21Turns() {
    for (unsigned e = 0; e < 64; ++e) {
      const unsigned pos = e + 137, w = pos >> 6, s = pos & 63;
      const uint64_t high = shl_join(TURN_BITS[w], TURN_BITS[w + 1], s);
      const uint64_t low = shl_join(TURN_BITS[w + 1], TURN_BITS[w + 2], s);
      entries[e] = {static_cast<uint32_t>(high >> 32), static_cast<uint32_t>(high), static_cast<uint32_t>(low >> 32)};
    }
  }
};
static constexpr G21Turns G21_TURNS;

// SIMD16 only. Pack the multiplier into the low half so IGC emits one mad instead of mul + macl + add;
// the accumulator wraps modulo 2^32.
inline uint32_t g21_mad(uint32_t product, uint32_t coeff, uint32_t multiplier) {
#if defined(__SPIR__) && !defined(MOM_SYCL_PORTABLE_OPENCL)
  uint32_t result;
  asm("{\n"
      ".decl A v_type=G type=ud num_elts=16 align=dword alias=<%1, 0>\n"
      ".decl B v_type=G type=uw num_elts=32 align=dword alias=<%2, 0>\n"
      ".decl C v_type=G type=ud num_elts=16 align=dword alias=<%3, 0>\n"
      ".decl D v_type=G type=ud num_elts=16 align=dword alias=<%0, 0>\n"
      "mad (M1, 16) D(0,0)<1> A(0,0)<1;1,0> B(0,0)<2;1,0> C(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(result)
      : "rw"(coeff), "rw"(multiplier), "rw"(product));
  return result;
#else
  return product + coeff * (multiplier & 0xffffu);
#endif
}

inline uint32_t g21_bswap(uint32_t w) {
#if defined(__SPIR__) && !defined(MOM_SYCL_PORTABLE_OPENCL)
  const uint32_t r8 = (w << 8) | (w >> 24), r24 = (w >> 8) | (w << 24), mask = 0xff00ff00u;
  uint32_t out;
  asm("{\n"
      ".decl A v_type=G type=ud num_elts=16 align=GRF alias=<%1, 0>\n"
      ".decl B v_type=G type=ud num_elts=16 align=GRF alias=<%2, 0>\n"
      ".decl M v_type=G type=ud num_elts=1 align=dword alias=<%3, 0>\n"
      ".decl D v_type=G type=ud num_elts=16 align=GRF alias=<%0, 0>\n"
      "bfn.xac (M1, 16) D(0,0)<1> A(0,0)<1;1,0> B(0,0)<1;1,0> M(0,0)<0;1,0>\n"
      "}\n"
      : "=rw"(out)
      : "rw"(r24), "rw"(r8), "rw.u"(mask));
  return out;
#else
  return w >> 24 | (w >> 8 & 0xff00u) | (w << 8 & 0xff0000u) | w << 24;
#endif
}

typedef uint32_t G21Pair __attribute__((vector_size(8)));

// Select FMA operands in 32-bit integer halves so IGC emits neither branches nor a 1/16-rate FP64 select.
inline double g21_nondiv_fma(double divisor, double x, uint32_t quadrant) {
#if defined(__SPIR__) && !defined(MOM_SYCL_PORTABLE_OPENCL)
  const G21Pair xp = sycl::bit_cast<G21Pair>(x);
  const uint32_t sign_one = 0x3ff00000u | (quadrant << 31);
  G21Pair mp, ap;
  asm("{\n"
      ".decl XL v_type=G type=ud num_elts=16 align=GRF alias=<%4, 0>\n"
      ".decl XH v_type=G type=ud num_elts=16 align=GRF alias=<%5, 0>\n"
      ".decl Q  v_type=G type=ud num_elts=16 align=GRF alias=<%6, 0>\n"
      ".decl SO v_type=G type=ud num_elts=16 align=GRF alias=<%7, 0>\n"
      ".decl ML v_type=G type=ud num_elts=16 align=GRF alias=<%0, 0>\n"
      ".decl MH v_type=G type=ud num_elts=16 align=GRF alias=<%1, 0>\n"
      ".decl AL v_type=G type=ud num_elts=16 align=GRF alias=<%2, 0>\n"
      ".decl AH v_type=G type=ud num_elts=16 align=GRF alias=<%3, 0>\n"
      ".decl P  v_type=P num_elts=16\n"
      "cmp.lt (M1, 16) P Q(0,0)<1;1,0> 0x2:ud\n"
      "(!P) sel (M1, 16) ML(0,0)<1> XL(0,0)<1;1,0> 0x0:ud\n"
      "(P)  sel (M1, 16) MH(0,0)<1> SO(0,0)<1;1,0> XH(0,0)<1;1,0>\n"
      "(P)  sel (M1, 16) AL(0,0)<1> XL(0,0)<1;1,0> 0x0:ud\n"
      "(P)  sel (M1, 16) AH(0,0)<1> XH(0,0)<1;1,0> 0x0:ud\n"
      "}\n"
      : "=rw"(mp[0]), "=rw"(mp[1]), "=rw"(ap[0]), "=rw"(ap[1])
      : "rw"(xp[0]), "rw"(xp[1]), "rw"(quadrant), "rw"(sign_one));
  return sycl::fma(divisor, sycl::bit_cast<double>(mp), sycl::bit_cast<double>(ap));
#elif defined(MOM_HOOHASH_RDNA)
  const double unit = quadrant ? -1.0 : 1.0;
  return sycl::fma(divisor, quadrant < 2 ? unit : x, quadrant < 2 ? x : 0.0);
#else
  return quadrant < 2 ? sycl::fma(divisor, quadrant ? -1.0 : 1.0, x) : sycl::fma(divisor, x, 0.0);
#endif
}

inline G21Pair g21_wide(uint32_t a, uint32_t b) {
#if defined(__SPIR__) && !defined(MOM_SYCL_PORTABLE_OPENCL)
  G21Pair p;
  asm("{\n"
      ".decl A v_type=G type=ud num_elts=16 align=dword alias=<%1, 0>\n"
      ".decl B v_type=G type=ud num_elts=16 align=dword alias=<%2, 0>\n"
      ".decl P v_type=G type=ud num_elts=32 align=GRF alias=<%0, 0>\n"
      "madw (M1, 16) P(0,0)<1> A(0,0)<1;1,0> B(0,0)<1;1,0> 0x0:ud\n"
      "}\n"
      : "=rw"(p)
      : "rw"(a), "rw"(b));
  return p;
#else
  const uint64_t prod = static_cast<uint64_t>(a) * b;
  return G21Pair{static_cast<uint32_t>(prod), static_cast<uint32_t>(prod >> 32)};
#endif
}

inline G21Pair g21_add64(G21Pair a, G21Pair b) {
#if defined(__SPIR__) && !defined(MOM_SYCL_PORTABLE_OPENCL)
  G21Pair s;
  asm("{\n"
      ".decl L v_type=G type=ud num_elts=16 align=GRF alias=<%0, 0>\n"
      ".decl H v_type=G type=ud num_elts=16 align=GRF alias=<%1, 0>\n"
      ".decl A v_type=G type=ud num_elts=16 align=GRF alias=<%2, 0>\n"
      ".decl X v_type=G type=ud num_elts=16 align=GRF alias=<%3, 0>\n"
      ".decl B v_type=G type=ud num_elts=16 align=GRF alias=<%4, 0>\n"
      ".decl Y v_type=G type=ud num_elts=16 align=GRF alias=<%5, 0>\n"
      ".decl C v_type=G type=ud num_elts=16 align=GRF\n"
      "addc (M1, 16) L(0,0)<1> C(0,0)<1> A(0,0)<1;1,0> B(0,0)<1;1,0>\n"
      "add3 (M1, 16) H(0,0)<1> C(0,0)<1;1,0> X(0,0)<1;1,0> Y(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(s[0]), "=rw"(s[1])
      : "rw"(a[0]), "rw"(a[1]), "rw"(b[0]), "rw"(b[1]));
  return s;
#else
  const uint32_t lo = a[0] + b[0];
  return G21Pair{lo, a[1] + b[1] + (lo < a[0])};
#endif
}

struct G21Turn {
  uint32_t hi, lo;
};

// Bits 32..95 of (y:x) * (d:c:b), with the two carries into the high word.
inline G21Turn g21_turn(uint64_t bits) {
  const uint32_t top = static_cast<uint32_t>(bits >> 32);
  const auto t = G21_TURNS.entries[((top >> 20) - 1023) & 63];
  const uint32_t x = static_cast<uint32_t>(bits), y = (top & 0xfffff) | 0x100000;
#if defined(MOM_HOOHASH_RDNA)
  // AdaptiveCpp lacks sycl::mul_hi. Only the high half of x*b reaches the window.
  const uint64_t s = static_cast<uint64_t>(x) * t.c + static_cast<uint64_t>(y) * t.b +
                     (static_cast<uint64_t>(x) * t.b >> 32);
  return {static_cast<uint32_t>(s >> 32) + x * t.d + y * t.c, static_cast<uint32_t>(s)};
#else
  const G21Pair s = g21_add64(g21_add64(g21_wide(x, t.c), g21_wide(y, t.b)),
                              G21Pair{sycl::mul_hi(x, t.b), x * t.d + y * t.c});
  return {s[1], s[0]};
#endif
}

// Use a signed high product directly. IGC expands sycl::mul_hi(int, int) with two extra sign products.
inline int32_t g21_mul_hi(int32_t a, int32_t b) {
#if defined(__SPIR__) && !defined(MOM_SYCL_PORTABLE_OPENCL)
  int32_t result;
  asm("{\n"
      ".decl A v_type=G type=d num_elts=16 align=dword alias=<%1, 0>\n"
      ".decl B v_type=G type=d num_elts=16 align=dword alias=<%2, 0>\n"
      ".decl D v_type=G type=d num_elts=16 align=dword alias=<%0, 0>\n"
      "mulh (M1, 16) D(0,0)<1> A(0,0)<1;1,0> B(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(result)
      : "rw"(a), "rw"(b));
  return result;
#else
  return static_cast<int32_t>((static_cast<int64_t>(a) * b) >> 32);
#endif
}

// Pack each periodic grid entry into 16 bytes (one d32x4 load instead of d64x2 + d32x2):
// (value >> 22) + 1 fits 41 unsigned bits (32 low + 9 high), slope >> 22 and quadratic fit 32 signed bits,
// and |cubic| < 2^19 fits the upper 22 signed bits above the 9 high bits of (value >> 22) + 1.
struct alignas(16) G21Entry {
  uint32_t value_lo;
  int32_t slope, quadratic, cubic_hi;
};

inline G21Entry g21_pack_entry(PhasedEntry e) {
  const uint64_t v38 = static_cast<uint64_t>((e.value >> 22) + 1);
  return {static_cast<uint32_t>(v38), static_cast<int32_t>(e.slope >> 22), e.quadratic,
          static_cast<int32_t>((static_cast<uint32_t>(e.cubic) << 10) | static_cast<uint32_t>(v38 >> 32))};
}

// Keep 32 bits of signed offset from the nearest grid point. Rounding the index wraps at one turn.
// The Q46 curvature and the Q38 slope fit signed words on this grid. A single float for the whole
// function loses too much precision before multiplication by a factor as large as 18510.
inline uint32_t g21_periodic_eval(G21Entry term, G21Turn turn, uint32_t factor) {
  constexpr unsigned shift = 32 - PHASED_LUT_BITS;
  const int32_t offset = static_cast<int32_t>((turn.hi << PHASED_LUT_BITS) | (turn.lo >> shift));
  const int32_t cubic = term.cubic_hi >> 10;
  const int32_t q = term.quadratic + g21_mul_hi(cubic, offset);
  const int32_t slope = term.slope + (g21_mul_hi(q, offset) >> 8);
  const int32_t delta = g21_mul_hi(slope, offset);
  const uint64_t base38 =
      (static_cast<uint64_t>(static_cast<uint32_t>(term.cubic_hi) & 0x3ffu) << 32) | term.value_lo;
  // The Q38 rounding unit is pre-added in g21_pack_entry. Keep the original Q36 cutoff before
  // scaling and rounding to Q22 via two 32x16 MADs (0 <= value < 2^39, factor < 2^15).
  const uint64_t value = static_cast<uint64_t>((static_cast<int64_t>(base38) + delta) >> 2);
  const uint32_t v_lo = static_cast<uint32_t>(value) & 0x3fffu;
  const uint32_t v_hi = static_cast<uint32_t>(value >> 14);
  return g21_mad(g21_mad(8192u, v_lo, factor) >> 14, v_hi, factor);
}

inline uint32_t g21_periodic(const G21Entry* table, G21Turn turn, uint32_t factor) {
  constexpr unsigned shift = 32 - PHASED_LUT_BITS;
  return g21_periodic_eval(table[(turn.hi + (1u << (shift - 1))) >> shift], turn, factor);
}

inline uint32_t g21_periodic(const PhasedEntry* table, G21Turn turn, uint32_t factor) {
  constexpr unsigned shift = 32 - PHASED_LUT_BITS;
  return g21_periodic_eval(g21_pack_entry(table[(turn.hi + (1u << (shift - 1))) >> shift]), turn, factor);
}
#endif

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

// x / divisor for x in [3e6, 6.5e16] and divisor in [1.75, 2), the only range phased_argument divides in, far from
// overflow and underflow, so it needs none of the scaling and fixup steps of a general division. A float reciprocal
// of the truncated divisor is within 2^-21 (a float division may be off by 2.5 ulps), one Newton step takes it within
// about 2^-42, and Markstein's correction then rounds x / divisor correctly unless it lies within about 2^-84 of a
// rounding midpoint: about one random quotient in 2^31 (host test: 0 of 2e8). The divisor 2 - 2^-52 misrounds short
// significands, but only scaled == 4 - 2^-50 yields it; a misrounded quotient only loses that nonce.
inline double phased_divide(double x, double divisor, bool truncate = false) {
  const uint32_t truncated = 0x3f800000u | (static_cast<uint32_t>(sycl::bit_cast<uint64_t>(divisor) >> 29) & 0x7fffff);
  // The reciprocal is in [0.5, 1), so its double has the same exponent and needs no conversion instruction.
  const uint32_t reciprocal = sycl::bit_cast<uint32_t>(1.0f / sycl::bit_cast<float>(truncated));
  double y = sycl::bit_cast<double>(0x3fe0000000000000ULL | static_cast<uint64_t>(reciprocal & 0x7fffff) << 29);
  y = sycl::fma(sycl::fma(-divisor, y, 1.0), y, y);
  const double quotient = x * y;
  // Only the inverse root discards the bottom 29 bits. The Newton estimate is within about 2^11 ulps
  // before correction. Keep both FMAs within 8192 ulps of either truncation boundary, including powers of two.
  if (truncate && ((static_cast<uint32_t>(sycl::bit_cast<uint64_t>(quotient)) + 8192) & 0x1fffffff) > 16384)
    return quotient;
  return sycl::fma(sycl::fma(-divisor, quotient, x), y, quotient);
}

// The argument of one nonlinear term as the bits of its double, and the function it selects.
struct PhasedArgument {
  uint64_t y;
  bool periodic, exp_branch;
};

// The filter's only FP64 arithmetic: the consensus operations on one nonlinear term's argument, in the reference
// order. Every matrix entry is in [0, 1e6], so x is finite and nonnegative, each branch returns a finite value and the
// reference's nonfinite retry never runs.
template <bool EmulatedFp64, bool G21 = false>
inline PhasedArgument phased_argument(double entry, double hash_factor, uint32_t nibble, double nonce_term) {
  double nibble_d;
#if defined(MOM_HOOHASH_G21) || defined(MOM_HOOHASH_RDNA)
  if constexpr (G21) {
    // 1 <= nibble <= 15 is exact in float; rebias directly to avoid a 1/16-rate uint->double conversion on Xe2.
    const uint32_t nf = sycl::bit_cast<uint32_t>(static_cast<float>(nibble));
    nibble_d = sycl::bit_cast<double>(static_cast<uint64_t>((nf >> 3) + 0x38000000u) << 32);
  } else
#endif
    nibble_d = static_cast<double>(nibble);
  const double x = entry * hash_factor * nibble_d + nonce_term, scaled = x * .000001;
  const uint64_t scaled_bits = sycl::bit_cast<uint64_t>(scaled);
  const uint32_t biased = static_cast<uint32_t>(scaled_bits >> 52);
  PhasedArgument argument;
  uint32_t quadrant;
  double divisor;
#if defined(MOM_HOOHASH_G21) || defined(MOM_HOOHASH_RDNA)
  if constexpr (G21) {
    // 0 <= scaled < 2^36 on HooHash (biased <= 1058). Below 4.0, floor(scaled / 8) and floor(scaled / 4) are zero.
    if (biased >= 1025) {
      // At 4 <= scaled < 8 the exponent's low bit supplies the implicit one.
      // For larger values the shift discards all exponent bits and the implicit one.
      const uint64_t residue = scaled_bits << (biased - 1014);
      argument.exp_branch = residue < static_cast<uint64_t>(.33 * 0x1p64);
      argument.periodic = residue < static_cast<uint64_t>(.66 * 0x1p64);
      quadrant = static_cast<uint32_t>(residue >> 61) & 3;
      divisor = sycl::bit_cast<double>(0x3ff0000000000000ULL | (residue << 1) >> 12);
    } else {
      argument.exp_branch = scaled_bits < 0x40051eb851eb851fULL;
      argument.periodic = true;
      quadrant = (scaled_bits >= 0x3ff0000000000000ULL) + (scaled_bits >= 0x4000000000000000ULL) +
                 (scaled_bits >= 0x4008000000000000ULL);
      divisor = 1.0 + scaled * 0.25;
    }
  } else
#endif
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
  double y;
#if defined(MOM_HOOHASH_G21) || defined(MOM_HOOHASH_RDNA)
  if constexpr (G21) {
    if (quadrant == 3) y = phased_divide(x, divisor, !argument.periodic);
    else y = g21_nondiv_fma(divisor, x, quadrant);
  } else
#endif
  {
    y = quadrant < 2    ? x + (quadrant ? -divisor : divisor)
        : quadrant == 2 ? x * divisor
        : EmulatedFp64  ? x / divisor
                        : phased_divide(x, divisor);
  }
  argument.y = sycl::bit_cast<uint64_t>(y);
  return argument;
}

// One nonlinear term times nibble * 1234, in Q22 modulo 1024.
template <bool G21 = false, typename Table = PhasedEntry>
inline uint32_t phased_term(PhasedArgument argument, uint32_t nibble, const Table* exp_table,
                            const Table* sin2_table) {
  const uint32_t factor = nibble * 1234;
  if (argument.periodic) {
#if defined(MOM_HOOHASH_G21) || defined(MOM_HOOHASH_RDNA)
    if constexpr (G21) return g21_periodic(argument.exp_branch ? exp_table : sin2_table, g21_turn(argument.y), factor);
    else
#endif
    {
      // The value is below 5 in Q60, so in Q36 its product with factor < 2^15 fits 64 bits; round once to Q22.
      const uint64_t turn = turn_fraction(argument.y);
      const int64_t value = phased_lookup(argument.exp_branch ? exp_table : sin2_table, turn);
      return static_cast<uint32_t>((static_cast<uint64_t>(value >> 24) * factor + (1u << 13)) >> 14);
    }
  }
  // 1 / sqrt(|y| + 1) * factor in single precision, from |y| truncated to a float: within 2^-21 of its value, which
  // is itself below 2^-9 unless |y| < 2^46.
#if defined(MOM_HOOHASH_G21) || defined(MOM_HOOHASH_RDNA)
  if constexpr (G21) {
    // This branch requires scaled >= 5.28. Even after division y exceeds 2^21, so it is normal
    // as a float and the scaled term is below 2^26. Drop 29 bits and rebias the exponent directly.
    const float truncated = sycl::bit_cast<float>(static_cast<uint32_t>(argument.y >> 29) - (896u << 23));
    const float term = sycl::rsqrt(truncated + 1.0f) * static_cast<float>(factor);
    return static_cast<uint32_t>(term * 0x1p22f + .5f);
  }
#endif
  const uint32_t exponent = static_cast<uint32_t>(argument.y >> 52) & 0x7ff;
  const float truncated = exponent < 897 ? 0.0f
                                         : sycl::bit_cast<float>((exponent > 1150 ? 254u : exponent - 896) << 23 |
                                                                 (static_cast<uint32_t>(argument.y >> 29) & 0x7fffff));
  const float term = sycl::rsqrt(truncated + 1.0f) * static_cast<float>(factor);
  return static_cast<uint32_t>(static_cast<uint64_t>(term * 0x1p22f + .5f));
}

// Keep the architecture selector's values. PRELOADED reads all sixteen coefficients before the first step.
enum PhasedRunForm : unsigned { PHASED_RUN_LOOP = 0, PHASED_RUN_PRELOADED = 2, PHASED_RUN_G21 = 3 };
// The run's sixteen steps have a constant count, so the hint always fully unrolls them; the host test builds with GCC.
#if defined(__clang__)
#define MOM_PHASED_UNROLL _Pragma("unroll")
#else
#define MOM_PHASED_UNROLL
#endif

// Each byte is the low byte of the sum of two consecutive row floors.
inline void phased_pack(uint32_t rows, uint32_t row_value, uint64_t& packed, uint64_t sums[4]) {
  packed <<= (rows & 1) ? 8 : 0;
  packed = (packed & ~255ULL) | ((packed + row_value) & 255);
  if (rows & 15) return;
  sums[3] = sums[2];
  sums[2] = sums[1];
  sums[1] = sums[0];
  sums[0] = packed;
}

#if defined(MOM_HOOHASH_G21)
template <unsigned RunForm, typename Table>
inline void mix_g21(const uint64_t nibbles[4], uint32_t hash_mod, uint64_t nonce, const double* matrix,
                    const uint32_t* scaled, const Table* exp_table, const Table* sin2_table, uint64_t sums[4]) {
  static_assert(RunForm == PHASED_RUN_G21);
  static_assert(PHASED_WINDOW == 16 && PHASED_THRESHOLD == 0x051eb851u);
  constexpr unsigned width = PHASED_WINDOW;
  uint64_t packed = 0;
  // Every row starts with the same nibbles. A leading zero sets the branch from the new, zero product.
  // Skip up to eight such nibbles once per row. A longer zero prefix is handled by ordinary runs.
  const uint32_t skip = sycl::clz(static_cast<uint32_t>(nibbles[0] >> 32)) / 4;
  uint32_t product = 0, cursor = skip;
  uint32_t nonlinear = ~0u;
  // Alternate nonlinear opportunities and linear-only runs. Waiting lanes keep the same cursor.
  for (uint32_t run = 0; cursor < 4096; run ^= 1) {
    const uint64_t n0 = nibbles[0], n1 = nibbles[1], n2 = nibbles[2], n3 = nibbles[3];
    const unsigned word = (cursor >> 4) & 3;
    // Stop at each 16-nibble boundary. Shifting a single word pads later positions with zeros,
    // so their speculative sums equal the last valid prefix.
    const uint64_t a = (word & 2) ? ((word & 1) ? n3 : n2) : ((word & 1) ? n1 : n0);
    const uint64_t window = a << (4 * (cursor & 15));
    const uint32_t first = window >> 60;
    const bool complex = (nonlinear & first) != 0;
    if (run && complex) continue;

    // Two d32x8 gathers. The cursor is only dword-aligned. At most 15 spare entries are read.
    using Coefficients = uint32_t __attribute__((vector_size(width * sizeof(uint32_t))));
    Coefficients coefficients;
    __builtin_memcpy(&coefficients, scaled + cursor, sizeof(coefficients));
    uint32_t nib0 = first;
    if (complex) {
      const auto arg = phased_argument<false, true>(matrix[cursor], hash_mod, first, static_cast<double>(nonce & 255));
      product += phased_term<true>(arg, first, exp_table, sin2_table);
      nib0 = 0;
    }

    // A failed comparison freezes both the product and cursor for the rest of the run. Read
    // each nibble with one byte-region operation and feed the low word to a 32x16 MAD.
    // D(1,0) keeps the digit on the odd GRF bank opposite the accumulator in the G21 build.
    uint32_t end_cursor;
#if defined(__SPIR__) && !defined(MOM_SYCL_PORTABLE_OPENCL)
#define MOM_G21_STEP(j, op, byte, imm)                                                                                \
    ".decl C" #j " v_type=G type=ud num_elts=16 align=GRF alias=<%[c" #j "], 0>\n"                                    \
    #op " (M1, 16) D(1,0)<1> Z(0," #byte ")<8;1,0> " #imm ":uw\n"                                                     \
    "cmp.gt (M1, 16) P X(0,0)<1;1,0> 0x51eb851:ud\n"                                                                  \
    "(P) add (M1, 16) E(0,0)<1> E(0,0)<1;1,0> 1:ud\n"                                                                 \
    "(P) mad (M1, 16) X(0,0)<1> C" #j "(0,0)<1;1,0> W(1,0)<2;1,0> X(0,0)<1;1,0>\n"
    asm("{\n"
        ".decl X v_type=G type=ud num_elts=16 align=GRF alias=<%[x], 0>\n"
        ".decl E v_type=G type=ud num_elts=16 align=GRF alias=<%[end], 0>\n"
        ".decl CUR v_type=G type=ud num_elts=16 align=GRF alias=<%[cur], 0>\n"
        ".decl N v_type=G type=uw num_elts=32 align=GRF alias=<%[nib], 0>\n"
        ".decl Z v_type=G type=ub num_elts=128 align=GRF alias=<%[data], 0>\n"
        ".decl C0 v_type=G type=ud num_elts=16 align=GRF alias=<%[c0], 0>\n"
        ".decl D v_type=G type=ud num_elts=32 align=GRFx2\n"
        ".decl W v_type=G type=uw num_elts=64 align=GRF alias=<D, 0>\n"
        ".decl P v_type=P num_elts=16\n"
        "add (M1, 16) E(0,0)<1> CUR(0,0)<1;1,0> 1:ud\n"
        "mad (M1, 16) X(0,0)<1> C0(0,0)<1;1,0> N(0,0)<2;1,0> X(0,0)<1;1,0>\n"
        MOM_G21_STEP(1, and, 7, 15)
        MOM_G21_STEP(2, shr, 6, 4)
        MOM_G21_STEP(3, and, 6, 15)
        MOM_G21_STEP(4, shr, 5, 4)
        MOM_G21_STEP(5, and, 5, 15)
        MOM_G21_STEP(6, shr, 4, 4)
        MOM_G21_STEP(7, and, 4, 15)
        MOM_G21_STEP(8, shr, 3, 4)
        MOM_G21_STEP(9, and, 3, 15)
        MOM_G21_STEP(10, shr, 2, 4)
        MOM_G21_STEP(11, and, 2, 15)
        MOM_G21_STEP(12, shr, 1, 4)
        MOM_G21_STEP(13, and, 1, 15)
        MOM_G21_STEP(14, shr, 0, 4)
        MOM_G21_STEP(15, and, 0, 15)
        "}\n"
        : [x] "+rw"(product), [end] "=rw"(end_cursor)
        : [cur] "rw"(cursor), [nib] "rw"(nib0), [data] "rw"(window),
          [c0] "rw"(coefficients[0]), [c1] "rw"(coefficients[1]), [c2] "rw"(coefficients[2]),
          [c3] "rw"(coefficients[3]), [c4] "rw"(coefficients[4]), [c5] "rw"(coefficients[5]),
          [c6] "rw"(coefficients[6]), [c7] "rw"(coefficients[7]), [c8] "rw"(coefficients[8]),
          [c9] "rw"(coefficients[9]), [c10] "rw"(coefficients[10]), [c11] "rw"(coefficients[11]),
          [c12] "rw"(coefficients[12]), [c13] "rw"(coefficients[13]), [c14] "rw"(coefficients[14]),
          [c15] "rw"(coefficients[15]));
#undef MOM_G21_STEP
#else
    product += coefficients[0] * nib0;
    end_cursor = cursor + 1;
    for (unsigned j = 1; j < width && product > PHASED_THRESHOLD; ++j) {
      const uint32_t digit = (window >> (60 - 4 * j)) & 15;
      product += coefficients[j] * digit;
      ++end_cursor;
    }
#endif
    nonlinear = product <= PHASED_THRESHOLD ? ~0u : 0u;

    const uint32_t next = (cursor | (width - 1)) + 1;
    cursor = end_cursor < next ? end_cursor : next;
    if (cursor & 63) continue;

    const uint32_t row_value = product >> 22;
    product = 0;

    // Save each completed group of eight bytes when the next one starts. The last
    // group stays in packed. Odd rows start a byte and even rows add modulo 256.
#if defined(__SPIR__) && !defined(MOM_SYCL_PORTABLE_OPENCL)
    asm("{\n"
        ".decl K v_type=G type=uq num_elts=16 align=GRF alias=<%0, 0>\n"
        ".decl A v_type=G type=uq num_elts=16 align=GRF alias=<%1, 0>\n"
        ".decl B v_type=G type=uq num_elts=16 align=GRF alias=<%2, 0>\n"
        ".decl C v_type=G type=uq num_elts=16 align=GRF alias=<%3, 0>\n"
        ".decl R v_type=G type=ud num_elts=16 align=GRF alias=<%4, 0>\n"
        ".decl V v_type=G type=ud num_elts=16 align=GRF alias=<%5, 0>\n"
        ".decl T v_type=G type=ud num_elts=16 align=GRF\n"
        ".decl L v_type=G type=ud num_elts=32 align=GRF alias=<K, 0>\n"
        ".decl M v_type=G type=ud num_elts=1 align=dword alias=<%6, 0>\n"
        ".decl P v_type=P num_elts=16\n"
        "and (M1, 16) T(0,0)<1> R(0,0)<1;1,0> 960:ud\n"
        "cmp.eq (M1, 16) P T(0,0)<1;1,0> 64:ud\n"
        "(P) mov (M1, 16) C(0,0)<1> B(0,0)<1;1,0>\n"
        "(P) mov (M1, 16) B(0,0)<1> A(0,0)<1;1,0>\n"
        "(P) mov (M1, 16) A(0,0)<1> K(0,0)<1;1,0>\n"
        "and (M1, 16) T(0,0)<1> R(0,0)<1;1,0> 64:ud\n"
        "cmp.ne (M1, 16) P T(0,0)<1;1,0> 0:ud\n"
        "(P) shl (M1, 16) K(0,0)<1> K(0,0)<1;1,0> 8:ud\n"
        "add (M1, 16) T(0,0)<1> L(0,0)<2;1,0> V(0,0)<1;1,0>\n"
        "bfn.xac (M1, 16) L(0,0)<2> T(0,0)<1;1,0> L(0,0)<2;1,0> M(0,0)<0;1,0>\n"
        "}\n"
        : "+rw"(packed), "+rw"(sums[1]), "+rw"(sums[2]), "+rw"(sums[3])
        : "rw"(cursor), "rw"(row_value), "rw.u"(255u));
#else
    const uint32_t rows = cursor >> 6;
    if ((rows & 15) == 1) {
      sums[3] = sums[2];
      sums[2] = sums[1];
      sums[1] = packed;
    }
    packed <<= (rows & 1) ? 8 : 0;
    packed = (packed & ~255ULL) | ((packed + row_value) & 255);
#endif
    cursor += skip;
    if (skip) nonlinear = ~0u;
  }
  sums[0] = packed;
}
#endif

#if defined(__linux__) && !defined(_WIN32) && defined(MOM_SYCL_INTEL_LAYOUT) && !defined(MOM_SYCL_ADAPTIVECPP) && \
    !defined(MOM_SYCL_PORTABLE_OPENCL) && !defined(__NVPTX__) && !defined(__AMDGCN__)
#define MOM_HOOHASH_ACM
// Alchemist lacks native FP64. Only nonnegative normal numbers and zero occur here.
// Keep the argument in binary64 bits and round each operation separately, ties to even.
constexpr uint64_t ACM_UNIT = 1ULL << 52;
inline uint64_t acm_sig(uint64_t a) { return (a & (ACM_UNIT - 1)) | ACM_UNIT; }

inline uint64_t acm_uint(uint32_t n) {
  const unsigned z = sycl::clz(n);
  return n ? (static_cast<uint64_t>(1053 - z) << 52) + (static_cast<uint64_t>(n) << (21 + z)) : 0;
}

// The leading one is at bit 55 or 56. The bottom bit includes all discarded bits.
inline uint64_t acm_round(uint64_t m, uint32_t e) {
  const uint32_t carry = m >> 56;
  m = (m >> carry) | (m & 1);
  return (static_cast<uint64_t>(e + carry - 1) << 52) + ((m + 3 + ((m >> 3) & 1)) >> 3);
}

// Normalize the integer separately. The 85-bit product needs 57 leading bits and a sticky bit.
inline uint64_t acm_scale(uint64_t a, uint32_t n) {
  const uint32_t z = sycl::clz(n);
  const uint64_t b = n << (z & 31), x = acm_sig(a);
  const uint64_t lo = static_cast<uint32_t>(x) * b;
  const uint64_t m = (((x >> 32) * b) << 4) + (lo >> 28);
  return a && n ? acm_round(m | ((lo & 0xfffffff) != 0), (a >> 52) + 31 - z) : 0;
}

inline uint64_t acm_mul(uint64_t a, uint64_t b) {
  const uint64_t x = acm_sig(a), y = acm_sig(b), lo = x * y;
  const uint64_t m = (mom_mul_hi_u64(x, y) << 15) | (lo >> 49) | ((lo << 15) != 0);
  return a && b ? acm_round(m, (a >> 52) + (b >> 52) - 1023) : 0;
}

inline uint64_t acm_add(uint64_t a, uint64_t b, bool subtract = false) {
  const uint64_t hi = a < b ? b : a, lo = a < b ? a : b;
  const uint32_t e = hi >> 52, gap = e - (lo >> 52);
  const uint32_t shift = gap < 63 ? gap : 63;
  const uint64_t x = acm_sig(hi) << 3, y = acm_sig(lo) << 3;
  const uint64_t aligned = (y >> shift) | (((y >> shift) << shift) != y);
  const uint64_t m = subtract ? x - aligned : x + aligned;
  // Subtraction occurs only for x >= 1e6, so it loses at most one leading bit.
  const unsigned drop = m < (ACM_UNIT << 3);
  return lo ? acm_round(m << drop, e - drop) : hi;
}

inline uint64_t acm_divide(uint64_t x, uint64_t divisor) {
  // Just below scaled = 4, adding one to the fraction can round the divisor to exactly two.
  if (divisor == 0x4000000000000000ULL) return x - ACM_UNIT;
  const uint64_t a = acm_sig(x), b = acm_sig(divisor);
  const unsigned drop = a < b;
  uint64_t r = (a << drop) - b;
  const float inv = 1.0f / static_cast<float>(static_cast<uint32_t>(b >> 22));
  // Each digit estimate differs by < 0.5 before rounding (at most 18 bits, b >= 1.75 * 2^52).
  // Rounding up can overshoot by one. The residual fits signed 54 bits even when the products wrap.
  const auto digit = [&](unsigned n) {
    const float top = static_cast<float>(static_cast<uint32_t>(r >> 22));
    const uint32_t q = static_cast<uint32_t>(top * inv * static_cast<float>(1u << n) + 0.5f);
    r = (r << n) - b * q;
    const bool over = r >> 63;
    if (over) r += b;
    return q - over;
  };
  const uint64_t h = digit(18);
  const uint64_t m = digit(17);
  const uint64_t l = digit(17);
  const uint64_t q = ((x >> 52) - drop) << 52 | h << 34 | m << 17 | l;
  return q + (2 * r > b || (2 * r == b && (q & 1)));
}

inline PhasedArgument acm_argument(double entry, uint32_t hash, uint32_t nibble, uint32_t nonce) {
  const uint64_t p = acm_scale(sycl::bit_cast<uint64_t>(entry), hash);
  const uint64_t x = acm_add(acm_scale(p, nibble), acm_uint(nonce));
  const uint64_t scaled = acm_mul(x, sycl::bit_cast<uint64_t>(.000001));
  const uint32_t biased = scaled >> 52;
  PhasedArgument arg;
  uint32_t quadrant;
  uint64_t divisor;
  if (biased >= 1025) {
    const uint64_t residue = acm_sig(scaled) << (biased - 1014);
    arg.exp_branch = residue < static_cast<uint64_t>(.33 * 0x1p64);
    arg.periodic = residue < static_cast<uint64_t>(.66 * 0x1p64);
    quadrant = static_cast<uint32_t>(residue >> 61) & 3;
    divisor = 0x3ff0000000000000ULL | (residue << 1) >> 12;
  } else {
    arg.exp_branch = scaled < 0x40051eb851eb851fULL;
    arg.periodic = true;
    quadrant = (scaled >= 0x3ff0000000000000ULL) + (scaled >= 0x4000000000000000ULL) +
               (scaled >= 0x4008000000000000ULL);
    divisor = acm_add(0x3ff0000000000000ULL, scaled ? scaled - 2 * ACM_UNIT : 0);
  }
  arg.y = quadrant < 2 ? acm_add(x, divisor, quadrant != 0)
                       : quadrant == 2 ? acm_mul(x, divisor) : acm_divide(x, divisor);
  return arg;
}

// One nonlinear opportunity per period. Stop at a word boundary so speculative
// coefficients see zero nibbles past the boundary. A zero at a row start resets the branch.
inline void acm_mix(const uint64_t nibbles[4], uint32_t hash_mod, uint64_t nonce, const double* matrix,
                    const uint32_t* scaled, const PhasedEntry* exp_table, const PhasedEntry* sin2_table,
                    uint64_t sums[4]) {
  const uint32_t skip = sycl::clz(static_cast<uint32_t>(nibbles[0] >> 32)) / 4;
  uint32_t cursor = skip, product = 0, nonlinear = ~0u;
  uint64_t packed = 0;
  for (unsigned run = 0; cursor < 4096; run = run == 2 ? 0 : run + 1) {
    const unsigned word = (cursor >> 4) & 3;
    const uint64_t window = nibbles[word] << (4 * (cursor & 15));
    uint32_t first = window >> 60;
    if (nonlinear & first) {
      if (run) continue;
      const auto arg = acm_argument(matrix[cursor], hash_mod, first, nonce & 255);
      product += phased_term(arg, first, exp_table, sin2_table);
      first = 0;
    }
    uint32_t prefix[16];
    MOM_PHASED_UNROLL
    for (unsigned j = 0; j < 16; ++j) {
      const uint32_t nib = j ? (window >> (60 - 4 * j)) & 15 : first;
      product += scaled[cursor + j] * nib;
      prefix[j] = product;
    }
    uint32_t take = 16;
    MOM_PHASED_UNROLL
    for (unsigned j = 15; j; --j) {
      if (prefix[j - 1] <= PHASED_THRESHOLD) {
        product = prefix[j - 1];
        take = j;
      }
    }
    nonlinear = product <= PHASED_THRESHOLD ? ~0u : 0u;
    const unsigned boundary = (cursor | 15) + 1;
    cursor = cursor + take < boundary ? cursor + take : boundary;
    if (cursor & 63) continue;
    phased_pack(cursor >> 6, product >> 22, packed, sums);
    product = 0;
    cursor += skip;
    if (skip) nonlinear = ~0u;
  }
}
#endif

#if defined(MOM_HOOHASH_RDNA)
static constexpr unsigned PHASED_RUN_RDNA = 4;

// Keep one 16-nibble word per run. Zeros shifted in beyond its end do not change the product,
// so we can clamp the cursor just once and keep row handling out of the unrolled steps.
inline void mix_rdna(const uint64_t nibbles[4], uint32_t hash_mod, uint64_t nonce, const double* matrix,
                     const uint32_t* scaled, const G21Entry* exp_table, const G21Entry* sin2_table, uint64_t sums[4]) {
  static_assert(PHASED_WINDOW == 16 && sizeof(G21Entry) == 16);
  const uint32_t skip = sycl::clz(static_cast<uint32_t>(nibbles[0] >> 32)) / 4;
  uint32_t cursor = skip, product = 0;
  bool nonlinear = true;
  uint64_t packed = 0;
  // Alternate one nonlinear opportunity with one linear-only run. Waiting lanes keep their cursor.
  for (unsigned run = 0; cursor < 4096; run ^= 1) {
    const unsigned word = (cursor >> 4) & 3;
    const uint64_t current = (word & 2) ? ((word & 1) ? nibbles[3] : nibbles[2])
                                        : ((word & 1) ? nibbles[1] : nibbles[0]);
    const uint64_t window = current << (4 * (cursor & 15));
    const uint32_t first = window >> 60;
    const bool complex = nonlinear && first;
    if (run && complex) continue;

    // At most 15 spare coefficients are read. Start the loads before the divergent term.
    uint32_t coeff[PHASED_WINDOW];
    MOM_PHASED_UNROLL
    for (unsigned j = 0; j < PHASED_WINDOW; ++j) coeff[j] = scaled[cursor + j];
    if (complex) {
      const auto arg = phased_argument<false, true>(matrix[cursor], hash_mod, first, nonce & 255);
      product += phased_term<true>(arg, first, exp_table, sin2_table);
    }
    product += coeff[0] * (complex ? 0 : first);

    // Once a step fails the test, the frozen product fails every later test too.
    uint32_t end = cursor + 1;
    MOM_PHASED_UNROLL
    for (unsigned j = 1; j < PHASED_WINDOW; ++j) {
      const uint32_t digit = (window >> (60 - 4 * j)) & 15;
      const bool live = product > PHASED_THRESHOLD;
      product += coeff[j] * (live ? digit : 0u);
      end += live;
    }
    nonlinear = product <= PHASED_THRESHOLD;
    const uint32_t next = (cursor | 15u) + 1;
    cursor = end < next ? end : next;
    if (cursor & 63) continue;
    phased_pack(cursor >> 6, product >> 22, packed, sums);
    product = 0;
    // The branch state carries across rows unless a leading zero tests the reset product.
    cursor += skip;
    if (skip) nonlinear = true;
  }
}
#endif

// Approximate matrix mixing for GPU filtering; canonical host math decides valid shares. `scaled` holds the linear
// coefficients (phased_coefficient) and the spare entries; a round is one nonlinear evaluation and `runs` runs of
// linear steps.
template <unsigned RunForm, bool EmulatedFp64>
inline __attribute__((always_inline)) void
mix_phased(const uint64_t nibbles[4], uint32_t hash_mod, uint64_t nonce, const double* matrix, const uint32_t* scaled,
           const PhasedEntry* exp_table, const PhasedEntry* sin2_table, uint32_t runs, uint64_t sums[4]) {
  const double hash_factor = hash_mod, nonce_term = static_cast<double>(nonce & 255);
  // `packed` collects the eight bytes of the current sixteen rows; sums[3 - n] ends as big-endian bytes 8n..8n+7.
  uint64_t packed = 0;
  // The run's window as two words: as one 64-bit value the compilers keep the nibble and its zero test in 64 bits.
  uint32_t product = 0, cursor = 0, nibble = 0, row_value = 0, window_high = 0, window_low = 0;
  // The branch state survives a row change; only a zero leading nibble, which leaves the new product at 0, resets it.
  // It is a mask, all ones for the nonlinear branch, so that `complex_branch & nibble` tests a nonlinear term: as a
  // bool IGC keeps it in a byte register and converts it back on every step.
  uint32_t complex_branch = ~0u;
  // Finish one element: the branch state and the nibble for the next one. `row_end` then finishes a row: its floor, and
  // a zero product for the next one.
  const auto step = [&] {
    complex_branch = product <= PHASED_THRESHOLD ? ~0u : 0u;
    ++cursor;
    window_high = window_high << 4 | window_low >> 28;
    window_low <<= 4;
    nibble = window_high >> 28;
  };
  const auto row_end = [&] {
    if (cursor & 63) return;
    row_value = product >> 22;
    product = 0;
  };
  const auto advance = [&] {
    step();
    row_end();
  };
  while (cursor < 4096) {
    for (uint32_t run = 0; run < runs; ++run) {
      // The next 16 nibbles from the cursor, wrapping at the row end; the top nibble is the cursor's.
      const uint32_t start = cursor, word = (cursor >> 4) & 3;
      uint64_t window;
      if constexpr (EmulatedFp64) {
        // Alchemist is faster with indexed words across the emulation calls.
        window = shl_join(nibbles[word], nibbles[(word + 1) & 3], 4 * (cursor & 15));
      } else {
        // Constant indices keep all four words in registers and avoid a 32-byte local frame.
        const uint64_t n0 = nibbles[0], n1 = nibbles[1], n2 = nibbles[2], n3 = nibbles[3];
        const uint64_t cur = (word & 2) ? ((word & 1) ? n3 : n2) : ((word & 1) ? n1 : n0);
        const uint64_t next = (word & 2) ? ((word & 1) ? n0 : n3) : ((word & 1) ? n2 : n1);
        window = shl_join(cur, next, 4 * (cursor & 15));
      }
      window_high = static_cast<uint32_t>(window >> 32);
      window_low = static_cast<uint32_t>(window);
      nibble = window_high >> 28;
      // A finished lane takes no step; one that finishes inside a run reads at most the spare entries.
      uint32_t steps = cursor < 4096 ? PHASED_WINDOW : 0;
      if (!run && steps && (complex_branch & nibble)) {
        product += phased_term(phased_argument<EmulatedFp64>(matrix[cursor], hash_factor, nibble, nonce_term), nibble,
                               exp_table, sin2_table);
        advance();
        --steps;
      }
      // A zero nibble leaves the product and the branch state as they are, so a waiting lane steps over it here.
      if constexpr (RunForm == PHASED_RUN_LOOP) {
        // At most one row end falls inside a run: step up to it, finish the row there, then step on.
        const uint32_t end = cursor + steps, row_stop = (cursor | 63) + 1;
        const uint32_t stop = end < row_stop ? end : row_stop;
        while (cursor != stop && !(complex_branch & nibble)) {
          product += scaled[cursor] * nibble;
          step();
        }
        if (cursor == row_stop) row_end();
        while (cursor != end && !(complex_branch & nibble)) {
          product += scaled[cursor] * nibble;
          step();
        }
      } else {
        // Step j reads element cursor + j of the run's start. A run starting at most at element 4096 reads at most
        // element 4111, inside the spare entries; a finished lane reads the first sixteen. Indexing the frozen window
        // with masked updates removes all 32 per-step branches from the unrolled run.
        const uint32_t* const coefficients = scaled + (steps ? cursor : 0);
        uint32_t preloaded[PHASED_WINDOW];
        MOM_PHASED_UNROLL
        for (unsigned j = 0; j < PHASED_WINDOW; ++j) preloaded[j] = coefficients[j];
        const uint32_t rem_in_row = 64u - (cursor & 63u);
        uint32_t live = ~0u;
        MOM_PHASED_UNROLL
        for (unsigned j = 0; j < PHASED_WINDOW; ++j) {
          const uint32_t nib = (j < 8 ? window_high >> (28 - 4 * j) : window_low >> (60 - 4 * j)) & 15u;
          live &= (j < steps && !(complex_branch & nib)) ? ~0u : 0u;
          const uint32_t next_prod = product + preloaded[j] * nib;
          const uint32_t next_cb = next_prod <= PHASED_THRESHOLD ? ~0u : 0u;
          product = live ? next_prod : product;
          complex_branch = live ? next_cb : complex_branch;
          cursor += live & 1u;
          const uint32_t hit_row = (live && j + 1 == rem_in_row) ? ~0u : 0u;
          row_value = hit_row ? (product >> 22) : row_value;
          product &= ~hit_row;
        }
      }
      // A run crosses at most one row end. Byte n is the low byte of floor(row 2n) + floor(row 2n + 1).
      if (!((cursor ^ start) >> 6)) continue;
      const uint32_t rows = cursor >> 6;
      phased_pack(rows, row_value, packed, sums);
    }
  }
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

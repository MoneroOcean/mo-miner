// GLV split of a secp256k1 scalar and the signed-digit recoding of its halves (included after device.inc; plain 32-bit
// limb arithmetic, shared by the SYCL kernels and the host test).
//
// k = a + lambda b (mod n) with |a|, |b| < 0.636 * 2^128. With the lattice basis C, D (n = C^2 + CD + D^2, lambda D = C
// mod n), u = round(k C / n), v = round(k D / n), a = k - uC - v(C+D) and b = uD - vC. a + lambda b = k holds for any
// u and v; rounding only keeps the halves short: |a| <= (C + (C+D)) / 2 and |b| <= (C+D) / 2 up to the 2^-28 error
// of the truncated quotients below. Both halves then share one fixed-base table (lambda (x, y) = (beta x, y)).
//
// Each magnitude uses 26/26/26/25/25 or 17/17/17/26/26/25 bits from the bottom. In the signed recoding, a
// digit above half its range borrows from the next window. The last window is not recoded; with the carry it stays
// below 41 * 2^19 (0.636 * 2^25 + 1 = 21.34 M < 21.50 M).

#if defined(__clang__) || defined(__GNUC__)
#define MOM_NEXAPOW_GLV_INLINE inline __attribute__((always_inline))
#else
#define MOM_NEXAPOW_GLV_INLINE inline
#endif

struct GlvHalf {
  uint32_t w[4];  // magnitude
  bool negative;
};

constexpr uint32_t kGlvRows = 5u, kGlv6Rows = 6u;
// Both layouts leave the same 25 bits above bit 102, including space for the carry.
constexpr uint32_t kGlvLastEntries = 41u << 19;
constexpr uint32_t glv_bits(const uint32_t row, const uint32_t rows) {
  if (rows == kGlv6Rows) return row < 3u ? 17u : row == 5u ? 25u : 26u;
  return row < 3u ? 26u : 25u;
}
constexpr uint32_t glv_start(const uint32_t row, const uint32_t rows) {
  return row < 3u ? row * glv_bits(0, rows) : 3u * glv_bits(0, rows) + (row - 3u) * glv_bits(3, rows);
}
constexpr uint32_t glv_entries(const uint32_t row, const uint32_t rows) {
  return row + 1u == rows ? kGlvLastEntries : 1u << (glv_bits(row, rows) - 1u);
}
constexpr uint32_t glv_offset(const uint32_t row, const uint32_t rows) {
  return row < 3u ? row * glv_entries(0, rows) : 3u * glv_entries(0, rows) + (row - 3u) * glv_entries(3, rows);
}
constexpr uint32_t glv_points(const uint32_t rows) { return glv_offset(rows - 1u, rows) + kGlvLastEntries; }

constexpr uint32_t kGlvC[4] = {0x9284eb15u, 0xe86c90e4u, 0xa7d46bcdu, 0x3086d221u};
constexpr uint32_t kGlvD[4] = {0x0abfe4c3u, 0x6f547fa9u, 0x010e8828u, 0xe4437ed6u};
constexpr uint32_t kGlvCD[5] = {0x9d44cfd8u, 0x57c1108du, 0xa8e2f3f6u, 0x14ca50f7u, 0x00000001u};
// 2^288 E / n rounded, for E = C and E = D.
constexpr uint32_t kGlvQuotientC[5] = {0x3daa8a14u, 0x9284eb15u, 0xe86c90e4u, 0xa7d46bcdu, 0x3086d221u};
constexpr uint32_t kGlvQuotientD[5] = {0x221208adu, 0x0abfe4c4u, 0x6f547fa9u, 0x010e8828u, 0xe4437ed6u};
// The cube root of unity in the field (lambda (x, y) = (beta x, y)).
constexpr U256 kGlvBeta{{0x719501eeu, 0xc1396c28u, 0x12f58995u, 0x9cf04975u, 0xac3434e9u, 0x6e64479eu, 0x657c0710u,
                         0x7ae96a2bu}};

// round(kh * q / 2^192) of a 160-bit kh and a 160-bit quotient constant, without the columns below 2^128 (their
// sum is below 2^164, an error of 2^-28 of the result's unit).
MOM_NEXAPOW_GLV_INLINE void glv_quotient(const uint32_t kh[5], const uint32_t q[5], uint32_t out[4]) {
  uint32_t t[10] = {};
  for (uint32_t i = 0; i != 5u; ++i) {
    uint64_t carry = 0;
    for (uint32_t j = i < 4u ? 4u - i : 0u; j != 5u; ++j) {
      const uint64_t sum = t[i + j] + static_cast<uint64_t>(kh[i]) * q[j] + carry;
      t[i + j] = static_cast<uint32_t>(sum);
      carry = sum >> 32;
    }
    t[i + 5u] = static_cast<uint32_t>(carry);
  }
  uint64_t carry = t[5] >> 31;  // the half
  for (uint32_t i = 0; i != 4u; ++i) {
    carry += t[6u + i];
    out[i] = static_cast<uint32_t>(carry);
    carry >>= 32;
  }
}

// out = a * b mod 2^160 for na x nb limbs.
MOM_NEXAPOW_GLV_INLINE void glv_multiply_low(const uint32_t* a, const uint32_t na, const uint32_t* b, const uint32_t nb,
                             uint32_t out[5]) {
  uint32_t t[5] = {};
  for (uint32_t i = 0; i != na; ++i) {
    uint64_t carry = 0;
    for (uint32_t j = 0; i + j < 5u && j != nb; ++j) {
      const uint64_t sum = t[i + j] + static_cast<uint64_t>(a[i]) * b[j] + carry;
      t[i + j] = static_cast<uint32_t>(sum);
      carry = sum >> 32;
    }
    if (i + nb < 5u) t[i + nb] = static_cast<uint32_t>(carry);
  }
  for (uint32_t i = 0; i != 5u; ++i) out[i] = t[i];
}

// Signed value mod 2^160 (|value| < 2^128) as sign and magnitude.
MOM_NEXAPOW_GLV_INLINE GlvHalf glv_signed(const uint32_t value[5]) {
  GlvHalf half{};
  half.negative = value[4] != 0u;
  uint64_t carry = 1;
  for (uint32_t i = 0; i != 4u; ++i) {
    carry += static_cast<uint32_t>(~value[i]);
    half.w[i] = half.negative ? static_cast<uint32_t>(carry) : value[i];
    carry >>= 32;
  }
  return half;
}

// Split k into a and b with a + lambda b = k (mod n): 30 products for the quotients, 41 for the halves.
MOM_NEXAPOW_GLV_INLINE void glv_split(const U256& k, GlvHalf& a, GlvHalf& b) {
  uint32_t u[4], v[4];
  glv_quotient(k.w + 3, kGlvQuotientC, u);
  glv_quotient(k.w + 3, kGlvQuotientD, v);
  uint32_t sum[5], s[5], vd[5], ucd[5], low[5];
  uint64_t carry = 0;
  for (uint32_t i = 0; i != 5u; ++i) {
    carry += (i < 4u ? static_cast<uint64_t>(u[i]) + v[i] : 0u);
    sum[i] = static_cast<uint32_t>(carry);
    carry >>= 32;
  }
  glv_multiply_low(sum, 5u, kGlvC, 4u, s);
  glv_multiply_low(v, 4u, kGlvD, 4u, vd);
  glv_multiply_low(u, 4u, kGlvCD, 5u, ucd);
  int64_t borrow = 0;
  for (uint32_t i = 0; i != 5u; ++i) {  // k - S - vD
    const int64_t d = static_cast<int64_t>(k.w[i]) - s[i] - vd[i] - borrow;
    low[i] = static_cast<uint32_t>(d);
    borrow = -(d >> 32);
  }
  a = glv_signed(low);
  borrow = 0;
  for (uint32_t i = 0; i != 5u; ++i) {  // u (C+D) - S
    const int64_t d = static_cast<int64_t>(ucd[i]) - s[i] - borrow;
    low[i] = static_cast<uint32_t>(d);
    borrow = -(d >> 32);
  }
  b = glv_signed(low);
}

// Signed digit of the half's row, in [-2^(width-1) + 1, 2^(width-1)] below the last row. `carry` is the borrow of the
// rows below (zero before row 0), updated for the next row.
MOM_NEXAPOW_GLV_INLINE int32_t glv_digit(const GlvHalf& half, const uint32_t row, const uint32_t rows,
                                        uint32_t& carry) {
  const uint32_t start = glv_start(row, rows), width = glv_bits(row, rows), limb = start >> 5, shift = start & 31u;
  const uint64_t pair = static_cast<uint64_t>(half.w[limb]) | (limb != 3u ? static_cast<uint64_t>(half.w[limb + 1u]) << 32 : 0u);
  const int32_t digit = static_cast<int32_t>((pair >> shift) & ((1u << width) - 1u)) + static_cast<int32_t>(carry);
  const int32_t range = 1 << width;
  if (row + 1u == rows) return digit;
  carry = digit > range / 2 ? 1u : 0u;
  return carry ? digit - range : digit;
}

#undef MOM_NEXAPOW_GLV_INLINE

// The scalars of the staged table check (setup, host side): edge cases of the split and `extra` pseudo-random ones.
// Zero halves (a below 2^128, lambda b), carries, the order's neighbours, 2^255, and five random ones above the order.
inline std::vector<U256> glv_check_scalars(const uint32_t extra) {
  const U256 one = np_one(), minus_one = np_sub_mod(np_zero(), one, kGroupOrder);
  const U256 lambda{{0x1b23bd72u, 0xdf02967cu, 0x20816678u, 0x122e22eau, 0x8812645au, 0xa5261c02u, 0xc05c30e0u,
                     0x5363ad4cu}};
  U256 half_order{}, low128{}, high128{}, small{};
  half_order.w[7] = 0x80000000u;
  for (unsigned i = 0; i != 4; ++i) low128.w[i] = 0xffffffffu;
  high128.w[4] = 1u;
  small.w[0] = 12345u;
  std::vector<U256> scalars{one,
                            minus_one,
                            np_sub_mod(minus_one, one, kGroupOrder),
                            lambda,
                            np_sub_mod(np_zero(), lambda, kGroupOrder),
                            np_mul_mod(lambda, small, kGroupOrder),
                            np_mul_mod(lambda, lambda, kGroupOrder),
                            low128,
                            high128,
                            half_order,
                            small};
  uint64_t state = 0x6c1f93a24be0d775ULL;
  for (uint32_t i = 0; i != extra + 5u; ++i) {
    U256 k{};
    for (uint32_t& word : k.w) {
      state ^= state << 7;
      state ^= state >> 9;
      state ^= state << 8;
      word = static_cast<uint32_t>(state);
    }
    scalars.push_back(i < extra ? np_reduce_mod(k, kGroupOrder) : k);
  }
  return scalars;
}


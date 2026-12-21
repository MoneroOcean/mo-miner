// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
//
// secp256k1 field products in nine 29-bit limbs, for devices whose wide multiply is a 32x32+64 multiply-add and whose
// carries are dear (AMD RDNA: v_mad_u64_u32 takes four issue slots with or without the 64-bit addend, a 64-bit add
// through VCC nearly as many). A column of the product holds at most nine 58- to 61-bit terms, so it sums in one
// 64-bit accumulator without a carry: 81 multiply-adds for a product against 100 in 10x26. Whole columns are reduced
// once, so a sum of two products, or a product plus a field element, costs one reduction.
#include <cstdint>

namespace mom_nexa_field9 {

// The column loops must unroll and the column arrays become registers in every caller.
#if defined(__clang__)
#define MOM_NEXAPOW_FIELD9_INLINE inline __attribute__((always_inline))
#define MOM_NEXAPOW_FIELD9_UNROLL _Pragma("unroll")
#else
#define MOM_NEXAPOW_FIELD9_INLINE inline
#define MOM_NEXAPOW_FIELD9_UNROLL
#endif

constexpr uint32_t kLimbs = 9u, kBits = 29u, kMask = (1u << kBits) - 1u;
// 2^261 = 2^37 + 31264 (mod p): limb 9 + j is worth kFold at limb j plus 2^8 at limb j + 1.
constexpr uint32_t kFold = 31264u;
// The largest column sum reduce() takes: the folds add less than 2^45 to a column before its carry is added.
constexpr uint64_t kColumnLimit = ~uint64_t{0} - (uint64_t{1} << 46);

// Add the column sums of a * b to c. The caller bounds the limbs so that no column passes kColumnLimit.
MOM_NEXAPOW_FIELD9_INLINE void accumulate(uint64_t c[17], const uint32_t a[9], const uint32_t b[9]) {
  MOM_NEXAPOW_FIELD9_UNROLL
  for (uint32_t k = 0; k != 17u; ++k) {
    uint64_t sum = c[k];
    MOM_NEXAPOW_FIELD9_UNROLL
    for (uint32_t i = 0; i != 9u; ++i)
      if (k >= i && k - i < 9u) sum += static_cast<uint64_t>(a[i]) * b[k - i];
    c[k] = sum;
  }
}

// Add the column sums of a * a to c: 45 multiply-adds. Limbs of a must be below 2^31.
MOM_NEXAPOW_FIELD9_INLINE void accumulate_square(uint64_t c[17], const uint32_t a[9]) {
  uint32_t doubled[9];
  MOM_NEXAPOW_FIELD9_UNROLL
  for (uint32_t i = 0; i != 9u; ++i) doubled[i] = a[i] << 1u;
  MOM_NEXAPOW_FIELD9_UNROLL
  for (uint32_t k = 0; k != 17u; ++k) {
    uint64_t sum = c[k];
    MOM_NEXAPOW_FIELD9_UNROLL
    for (uint32_t i = 0; i != 9u; ++i)
      if (k > 2u * i && k - i < 9u) sum += static_cast<uint64_t>(doubled[i]) * a[k - i];
    if (!(k & 1u)) sum += static_cast<uint64_t>(a[k >> 1u]) * a[k >> 1u];
    c[k] = sum;
  }
}

// Reduce column sums of at most kColumnLimit to limbs below 2^29, limb 2 below 2^29 + 2^23 (a value below 2^261 +
// 2^81, not canonical).
MOM_NEXAPOW_FIELD9_INLINE void reduce(uint64_t c[17], uint32_t r[9]) {
  // Limbs 9..16 of the product; the carry out of column 16 is limbs 17 and 18.
  uint32_t high[8];
  uint64_t carry = 0u;
  MOM_NEXAPOW_FIELD9_UNROLL
  for (uint32_t k = 0; k != 8u; ++k) {
    carry += c[9u + k];
    high[k] = static_cast<uint32_t>(carry) & kMask;
    carry >>= kBits;
  }
  const uint32_t limb17 = static_cast<uint32_t>(carry) & kMask, limb18 = static_cast<uint32_t>(carry >> kBits);
  c[0] += static_cast<uint64_t>(high[0]) * kFold;
  MOM_NEXAPOW_FIELD9_UNROLL
  for (uint32_t k = 1; k != 8u; ++k)
    c[k] += static_cast<uint64_t>(high[k]) * kFold + (static_cast<uint64_t>(high[k - 1u]) << 8u);
  c[8] += static_cast<uint64_t>(limb17) * kFold + (static_cast<uint64_t>(high[7]) << 8u);
  carry = 0u;
  MOM_NEXAPOW_FIELD9_UNROLL
  for (uint32_t k = 0; k != 9u; ++k) {
    carry += c[k];
    r[k] = static_cast<uint32_t>(carry) & kMask;
    carry >>= kBits;
  }
  // What is left at 2^261 and above, in units of 2^261 (below 2^44): this pass's carry, the 2^8 share of limb 17, and
  // limb 18 (below 2^6), itself worth kFold + 2^37 there.
  const uint64_t over = carry + (static_cast<uint64_t>(limb17) << 8u) + static_cast<uint64_t>(limb18) * kFold +
                        (static_cast<uint64_t>(limb18) << 37u);
  uint64_t low = over * kFold + r[0];
  r[0] = static_cast<uint32_t>(low) & kMask;
  low = (low >> kBits) + (over << 8u) + r[1];
  r[1] = static_cast<uint32_t>(low) & kMask;
  r[2] += static_cast<uint32_t>(low >> kBits);
}

#undef MOM_NEXAPOW_FIELD9_UNROLL
#undef MOM_NEXAPOW_FIELD9_INLINE

} // namespace mom_nexa_field9

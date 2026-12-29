#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && !defined(MOM_NEXAPOW_FORCE_PORTABLE) && !defined(MOM_NEXAPOW_PORTABLE_FIELD32)
#define MOM_NEXAPOW_ACPP_PTX_FIELD
#endif
#include "field-10x26-ref.inc"
#include "field-8x32-portable.inc"
// AMD's HIP worker multiplies in nine 29-bit limbs.
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
#define MOM_NEXAPOW_FIELD_9X29
#include "field-9x29.inc"
#endif
#if defined(MOM_NEXAPOW_SYCL_NATIVE_FIELD) || defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
#include "field-4x64-ptx.inc"
#include "field-8x32-hybrid-ptx.inc"
#endif

namespace sycl_pipeline {

#if defined(__clang__) || defined(__GNUC__)
#define MOM_NEXAPOW_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#define MOM_NEXAPOW_ALWAYS_INLINE inline
#endif
#if defined(MOM_NEXAPOW_SYCL_NATIVE_FIELD) && !defined(MOM_NEXAPOW_FORCE_PORTABLE) && defined(__SYCL_DEVICE_ONLY__) && \
    defined(__NVPTX__)
#define MOM_NEXAPOW_USE_NATIVE_FIELD
#endif
#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_PORTABLE_FIELD32) || \
    defined(MOM_NEXAPOW_ACPP_PTX_FIELD) || defined(MOM_NEXAPOW_FIELD_9X29)
#define MOM_NEXAPOW_FIELD_INLINE MOM_NEXAPOW_ALWAYS_INLINE
#else
#define MOM_NEXAPOW_FIELD_INLINE inline
#endif

constexpr uint32_t kWorkGroup = 128u, kPublicCurveWorkGroup = 64u, kNonceCurveWorkGroup = 128u;
constexpr uint32_t kCompactPoints = 32u * 255u;

// The first wide_rows rows are wide_bits windows and the others narrow_bits ones, in scalar, table and addition order.
// The last row's window may end past bit 255: window_value() reads zeros there, and the table holds only the entries
// of the bits that are left (table_last_bits).
// A glv layout is the signed-digit table of two scalar halves (glv.inc): its rows hold digits 1..2^(bits-1), the
// last one the carry too. Both halves use the same rows.
// A signed_digits layout is a full-scalar signed-digit table for half-range magnitudes (< 2^255, negating scalars
// >= 2^255 via kGroupOrder - k): rows below the last hold 1..2^(bits-1), the last holds 1..2^last_bits for the carry.
struct TableLayout {
  uint32_t wide_bits, wide_rows, narrow_bits;
  uint32_t total_rows;
  bool glv = false;
  bool signed_digits = false;
};
static_assert(std::is_trivially_copyable<TableLayout>::value);

constexpr uint32_t kSignedRows = 11u;
constexpr TableLayout kSmallTable{22u, 4u, 21u, 12u}, kLargeTable{24u, 3u, 23u, 11u};
// 11 signed-digit rows (24/24/24/23x7/22 bits over 255-bit half-range scalars): 3.50 GiB, half of kLargeTable for
// the same 20 curve additions per nonce. Fits 6-8 GiB cards with full headroom without falling back to kSmallTable.
constexpr TableLayout kSignedLargeTable{24u, 3u, 23u, kSignedRows, false, true};
// 18 rows of 15- and 14-bit windows: 22.0 MiB of points, held by a 32 MiB or larger L2 (kL2TableMinCache).
constexpr TableLayout kL2Table{15u, 4u, 14u, 18u};
// Mixed: ten 15-bit rows and the scalar's top 14 bits stay in L2 (21.0 MiB), the four 23-bit rows between them are
// 2 GiB of DRAM: 14 additions instead of kL2Table's 17, four of them from DRAM. The L2 rows lead, as the `wide` group
// although they are the narrower ones, because the rows are added in table order.
constexpr TableLayout kMixedTable{15u, 10u, 23u, 15u};
// Cache: four 16-bit rows, 16 MiB that an AMD Infinity Cache holds, lead eight 24-bit DRAM rows (8 GiB): 11 additions
// instead of the large table's 10, eight DRAM gathers instead of 11 (nexapow_cache_table_class).
constexpr TableLayout kCacheTable{16u, 4u, 24u, 12u};
// GLV: five rows of 26/26/26/25/25-bit signed windows shared by the two 128-bit halves of a scalar, 8.28 GiB: 10
// gathers and additions per multiplication instead of the large table's 11 (nexapow_glv_class).
constexpr TableLayout kGlvTable{26u, 3u, 25u, kGlvRows, true};
// Three 17-bit signed rows (12 MiB) lead two 26-bit rows and the 25-bit top row.
constexpr TableLayout kGlv6Hot12{17u, 3u, 26u, kGlv6Rows, true};

constexpr uint32_t table_entries(const uint32_t bits) { return (1u << bits) - 1u; }
constexpr uint32_t table_last_bits(const TableLayout layout) {
  const uint32_t scalar_bits = layout.signed_digits ? 255u : 256u;
  return scalar_bits - layout.wide_rows * layout.wide_bits -
         (layout.total_rows - layout.wide_rows - 1u) * layout.narrow_bits;
}
constexpr uint32_t table_points(const TableLayout layout) {
  if (layout.glv) return glv_points(layout.total_rows);
  if (layout.signed_digits)
    return layout.wide_rows * (1u << (layout.wide_bits - 1u)) +
           (layout.total_rows - layout.wide_rows - 1u) * (1u << (layout.narrow_bits - 1u)) +
           (1u << table_last_bits(layout));
  return layout.wide_rows * table_entries(layout.wide_bits) +
         (layout.total_rows - layout.wide_rows - 1u) * table_entries(layout.narrow_bits) +
         table_entries(table_last_bits(layout));
}
static_assert(table_points(kSmallTable) == 33554420u);
static_assert(table_points(kLargeTable) == 117440501u);
static_assert(table_points(kSignedLargeTable) == 58720256u);
static_assert(table_points(kL2Table) == 360430u);
static_assert(table_points(kMixedTable) == 33898481u);
static_assert(table_points(kCacheTable) == 134479860u);
static_assert(table_points(kGlvTable) == 138936320u);
static_assert(table_points(kGlv6Hot12) == 88801280u);

#if defined(MOM_NEXAPOW_PORTABLE_FIELD32)
struct Field {
  uint32_t n[8];
};
#else
struct Field {
  uint32_t n[10];
};
#endif
struct alignas(16) AffineTablePoint {
  U256 x, y;
};
struct CurvePoint {
  Field x, y, zz, zzz;
  bool infinity;
};
struct PointPlanes {
  Field *x = nullptr, *y = nullptr, *z = nullptr;
};
struct SearchResult {
  static constexpr uint32_t kCapacity = 15;
  // A nonce is staged when either of its two signatures meets the target and only one of them is valid, so twice
  // the reported capacity is staged.
  static constexpr uint32_t kStaged = 2u * kCapacity;
  // The signature with the RFC 6979 nonce met the target, the one with the negated nonce did, and (set by the
  // residue pass) the nonce point's y is a quadratic residue, which makes the first signature the valid one.
  static constexpr uint8_t kPositive = 1, kNegative = 2, kResidue = 4;
  uint32_t count, pad;
  uint64_t nonce[kStaged];
  uint8_t signs[kStaged + 2];
};
struct HeaderContext {
  uint32_t words[10], state[8], word10_prefix, extra_bytes;
};

static_assert(sizeof(AffineTablePoint) == 64);
static_assert(alignof(AffineTablePoint) == 16);
static_assert(sizeof(SearchResult) == 8 + 9 * SearchResult::kStaged + 2);

MOM_NEXAPOW_FIELD_INLINE Field field_zero() { return {}; }
MOM_NEXAPOW_FIELD_INLINE Field field_one() {
  Field result{};
  result.n[0] = 1u;
  return result;
}
#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
namespace field32 = mom_nexa_field32_hybrid_ptx;

// PTX inversion, residue and group arithmetic operate on four little-endian 64-bit limbs.
MOM_NEXAPOW_FIELD_INLINE void pack_limbs64(const uint32_t words[8], uint64_t limbs[4]) {
  for (unsigned i = 0; i < 4; ++i) limbs[i] = words[2 * i] | (static_cast<uint64_t>(words[2 * i + 1]) << 32);
}

MOM_NEXAPOW_FIELD_INLINE void unpack_limbs64(const uint64_t limbs[4], uint32_t words[8]) {
  for (unsigned i = 0; i < 4; ++i) {
    words[2 * i] = static_cast<uint32_t>(limbs[i]);
    words[2 * i + 1] = static_cast<uint32_t>(limbs[i] >> 32);
  }
}
#elif defined(MOM_NEXAPOW_PORTABLE_FIELD32)
namespace field32 = mom_nexa_field32_portable;
#endif

#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_PORTABLE_FIELD32)
constexpr bool field_uses_8x32() { return true; }
#elif defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
// The SSCP image selects its field representation at device JIT time.
// Every representation-dependent operation specializes identically; no Field crosses to the host.
inline __attribute__((always_inline)) bool field_uses_8x32() {
  __acpp_if_target_sscp(
      namespace jit = sycl::AdaptiveCpp_jit; namespace q = jit::reflection_query;
      return jit::knows<q::compiler_backend>() && jit::reflect<q::compiler_backend>() == jit::compiler_backend::ptx &&
             jit::knows<q::target_vendor_id>() && jit::reflect<q::target_vendor_id>() == jit::vendor_id::nvidia &&
             jit::knows<q::target_arch>() && jit::reflect<q::target_arch>() >= 61;) return false;
}
#endif

#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_PORTABLE_FIELD32)
// Both backends store canonical 8x32 limbs in the first eight words.
MOM_NEXAPOW_FIELD_INLINE Field field_from_u256(const U256& value) {
  Field result{};
  for (uint32_t i = 0; i != 8u; ++i) result.n[i] = value.w[i];
  return result;
}

// Canonicalize the selected field representation before conversion or comparison.
MOM_NEXAPOW_FIELD_INLINE void field_normalize(Field&) {}

// Canonicalize as needed and convert field limbs to the shared 8x32 integer representation.
MOM_NEXAPOW_FIELD_INLINE U256 field_to_u256(const Field& value) {
  U256 result{};
  for (uint32_t i = 0; i != 8u; ++i) result.w[i] = value.n[i];
#ifdef MOM_NEXAPOW_USE_NATIVE_FIELD
  // The PTX field's values are below 2^256, not always below p.
  field32::canonical(result.w);
#endif
  return result;
}

// Multiply exact field values using the backend-selected limb representation.
MOM_NEXAPOW_FIELD_INLINE Field field_mul(const Field& a, const Field& b) {
  Field result{};
  field32::mul(result.n, a.n, b.n);
  return result;
}

// Square exact field values using the backend-selected limb representation.
MOM_NEXAPOW_FIELD_INLINE Field field_square(const Field& value) {
  Field result{};
  field32::square(result.n, value.n);
  return result;
}

// Reduce limb magnitude without requiring a fully canonical field encoding.
MOM_NEXAPOW_FIELD_INLINE void field_normalize_weak(Field&) {}

// Subtract modulo the field prime using the backend-selected limb representation.
MOM_NEXAPOW_FIELD_INLINE Field field_sub(const Field& a, const Field& b) {
  Field result{};
  field32::sub(result.n, a.n, b.n);
  return result;
}

#elif defined(MOM_NEXAPOW_FIELD_9X29)
namespace field9 = mom_nexa_field9;

// Limb bounds of this representation. "Reduced" limbs are those of a product, a normalized value or a table
// coordinate: below 2^29 + 2^23. field_sub() returns "loose" limbs, up to 2^30 more than its minuend's. A product
// takes reduced limbs against reduced or loose ones, a square reduced ones, and a sum of two products one of each
// kind (field_mul_sub_mul): nine terms of a column then stay below field9::kColumnLimit.

// 64 p in limbs that each exceed a reduced limb, so that a + kNegate - b has no negative limb for a reduced b.
constexpr uint32_t kNegate[9] = {
    0x3fff0bc0u, 0x3ffffdfeu, 0x3ffffffeu, 0x3ffffffeu, 0x3ffffffeu, 0x3ffffffeu, 0x3ffffffeu, 0x3ffffffeu, 0x3ffffffeu,
};

MOM_NEXAPOW_FIELD_INLINE Field field_from_u256(const U256& value) {
  Field result{};
  for (uint32_t i = 0; i != 9u; ++i) result.n[i] = np_window_value(value, 29u * i, i == 8u ? 24u : 29u);
  return result;
}

// Reduce limb magnitude without requiring a fully canonical field encoding: fold the bits from 2^256 up and carry.
// Takes limbs below 2^32 - 2^18; returns limbs below 2^29, the top one below 2^24 + 8.
MOM_NEXAPOW_FIELD_INLINE void field_normalize_weak(Field& value) {
  const uint32_t carry = value.n[8] >> 24u;
  value.n[8] &= 0x00ffffffu;
  value.n[0] += carry * 0x3d1u;
  value.n[1] += carry << 3u;
  for (uint32_t i = 0; i != 8u; ++i) {
    value.n[i + 1u] += value.n[i] >> 29u;
    value.n[i] &= field9::kMask;
  }
}

// Canonicalize the selected field representation before conversion or comparison.
MOM_NEXAPOW_FIELD_INLINE void field_normalize(Field& value) {
  field_normalize_weak(value);
  // Below 2^256 + 2^235 now: subtract p once more when the value is p or more.
  uint32_t ones = field9::kMask;
  for (uint32_t i = 2; i != 8u; ++i) ones &= value.n[i];
  const uint32_t carry = (value.n[8] >> 24u) | ((value.n[8] == 0x00ffffffu) & (ones == field9::kMask) &
                                                ((value.n[1] + 8u + ((value.n[0] + 0x3d1u) >> 29u)) > field9::kMask));
  value.n[0] += carry * 0x3d1u;
  value.n[1] += carry << 3u;
  for (uint32_t i = 0; i != 8u; ++i) {
    value.n[i + 1u] += value.n[i] >> 29u;
    value.n[i] &= field9::kMask;
  }
  value.n[8] &= 0x00ffffffu;
}

// Canonicalize as needed and convert field limbs to the shared 8x32 integer representation.
MOM_NEXAPOW_FIELD_INLINE U256 field_to_u256(Field value) {
  field_normalize(value);
  U256 result{};
  for (uint32_t i = 0; i != 9u; ++i) {
    const uint32_t low = 29u * i, word = low >> 5u, shift = low & 31u;
    result.w[word] |= value.n[i] << shift;
    if (shift && word != 7u) result.w[word + 1u] |= value.n[i] >> (32u - shift);
  }
  return result;
}

MOM_NEXAPOW_FIELD_INLINE Field field_reduce(uint64_t columns[17]) {
  Field result{};
  field9::reduce(columns, result.n);
  return result;
}

// Multiply exact field values using the backend-selected limb representation.
MOM_NEXAPOW_FIELD_INLINE Field field_mul(const Field& a, const Field& b) {
  uint64_t columns[17] = {};
  field9::accumulate(columns, a.n, b.n);
  return field_reduce(columns);
}

// Square exact field values using the backend-selected limb representation.
MOM_NEXAPOW_FIELD_INLINE Field field_square(const Field& value) {
  uint64_t columns[17] = {};
  field9::accumulate_square(columns, value.n);
  return field_reduce(columns);
}

// Subtract a reduced value modulo the field prime, without carries: loose limbs.
MOM_NEXAPOW_FIELD_INLINE Field field_sub(const Field& a, const Field& b) {
  Field result{};
  for (uint32_t i = 0; i != 9u; ++i) result.n[i] = a.n[i] + kNegate[i] - b.n[i];
  return result;
}

// a - b with reduced limbs, for a difference that is squared.
MOM_NEXAPOW_FIELD_INLINE Field field_difference(const Field& a, const Field& b) {
  Field result = field_sub(a, b);
  field_normalize_weak(result);
  return result;
}

// a * b - c for a reduced c, which enters the product's low columns: one reduction, reduced limbs.
MOM_NEXAPOW_FIELD_INLINE Field field_mul_sub(const Field& a, const Field& b, const Field& c) {
  uint64_t columns[17] = {};
  for (uint32_t i = 0; i != 9u; ++i) columns[i] = kNegate[i] - c.n[i];
  field9::accumulate(columns, a.n, b.n);
  return field_reduce(columns);
}

// a^2 - b - 2 c for reduced b and c, likewise.
MOM_NEXAPOW_FIELD_INLINE Field field_square_sub2(const Field& a, const Field& b, const Field& c) {
  uint64_t columns[17] = {};
  for (uint32_t i = 0; i != 9u; ++i) columns[i] = 2u * kNegate[i] - b.n[i] - 2u * c.n[i];
  field9::accumulate_square(columns, a.n);
  return field_reduce(columns);
}

// a^2 + b - 2 c for reduced b and c, likewise: 2 kNegate + b - 2 c stays below 2^32 and positive.
MOM_NEXAPOW_FIELD_INLINE Field field_square_add_sub2(const Field& a, const Field& b, const Field& c) {
  uint64_t columns[17] = {};
  for (uint32_t i = 0; i != 9u; ++i) columns[i] = 2u * kNegate[i] + b.n[i] - 2u * c.n[i];
  field9::accumulate_square(columns, a.n);
  return field_reduce(columns);
}

// Compute a*b-c*d in the selected field representation for curve-point updates: both products' columns in one
// reduction, for reduced a, c and d.
MOM_NEXAPOW_FIELD_INLINE Field field_mul_sub_mul(const Field& a, const Field& b, const Field& c, const Field& d) {
  uint64_t columns[17] = {};
  field9::accumulate(columns, a.n, b.n);
  field9::accumulate(columns, c.n, field_sub(field_zero(), d).n);
  return field_reduce(columns);
}

#else
MOM_NEXAPOW_FIELD_INLINE Field field_from_u256(const U256& value) {
#ifdef MOM_NEXAPOW_ACPP_PTX_FIELD
  if (field_uses_8x32()) {
    Field result{};
    for (uint32_t i = 0; i != 8u; ++i) result.n[i] = value.w[i];
    return result;
  }
#endif
  Field result{};
  for (uint32_t i = 0; i != 10u; ++i) result.n[i] = np_window_value(value, 26u * i, i == 9u ? 22u : 26u);
  return result;
}

// Canonicalize the selected field representation before conversion or comparison.
MOM_NEXAPOW_FIELD_INLINE void field_normalize(Field& value) {
#ifdef MOM_NEXAPOW_ACPP_PTX_FIELD
  if (field_uses_8x32()) return;
#endif
  uint32_t t0 = value.n[0], t1 = value.n[1], t2 = value.n[2], t3 = value.n[3], t4 = value.n[4], t5 = value.n[5],
           t6 = value.n[6], t7 = value.n[7], t8 = value.n[8], t9 = value.n[9], m, x = t9 >> 22u;
  t9 &= 0x03fffffu;
  t0 += x * 0x3d1u;
  t1 += x << 6u;
  t1 += t0 >> 26u;
  t0 &= 0x3ffffffu;
  t2 += t1 >> 26u;
  t1 &= 0x3ffffffu;
  t3 += t2 >> 26u;
  t2 &= 0x3ffffffu;
  m = t2;
  t4 += t3 >> 26u;
  t3 &= 0x3ffffffu;
  m &= t3;
  t5 += t4 >> 26u;
  t4 &= 0x3ffffffu;
  m &= t4;
  t6 += t5 >> 26u;
  t5 &= 0x3ffffffu;
  m &= t5;
  t7 += t6 >> 26u;
  t6 &= 0x3ffffffu;
  m &= t6;
  t8 += t7 >> 26u;
  t7 &= 0x3ffffffu;
  m &= t7;
  t9 += t8 >> 26u;
  t8 &= 0x3ffffffu;
  m &= t8;
  x = (t9 >> 22u) | ((t9 == 0x03fffffu) & (m == 0x3ffffffu) & ((t1 + 0x40u + ((t0 + 0x3d1u) >> 26u)) > 0x3ffffffu));
  t0 += x * 0x3d1u;
  t1 += x << 6u;
  t1 += t0 >> 26u;
  t0 &= 0x3ffffffu;
  t2 += t1 >> 26u;
  t1 &= 0x3ffffffu;
  t3 += t2 >> 26u;
  t2 &= 0x3ffffffu;
  t4 += t3 >> 26u;
  t3 &= 0x3ffffffu;
  t5 += t4 >> 26u;
  t4 &= 0x3ffffffu;
  t6 += t5 >> 26u;
  t5 &= 0x3ffffffu;
  t7 += t6 >> 26u;
  t6 &= 0x3ffffffu;
  t8 += t7 >> 26u;
  t7 &= 0x3ffffffu;
  t9 = (t9 + (t8 >> 26u)) & 0x03fffffu;
  t8 &= 0x3ffffffu;
  const uint32_t normalized[] = {t0, t1, t2, t3, t4, t5, t6, t7, t8, t9};
  for (uint32_t i = 0; i != 10u; ++i) value.n[i] = normalized[i];
}

// Canonicalize as needed and convert field limbs to the shared 8x32 integer representation.
MOM_NEXAPOW_FIELD_INLINE U256 field_to_u256(Field value) {
#ifdef MOM_NEXAPOW_ACPP_PTX_FIELD
  if (field_uses_8x32()) {
    U256 result{};
    for (uint32_t i = 0; i != 8u; ++i) result.w[i] = value.n[i];
    field32::canonical(result.w);
    return result;
  }
#endif
  field_normalize(value);
  U256 result{};
  for (uint32_t i = 0; i != 10u; ++i) {
    const uint32_t low = 26u * i, word = low >> 5u, shift = low & 31u;
    result.w[word] |= value.n[i] << shift;
    if (shift && word != 7u) result.w[word + 1u] |= value.n[i] >> (32u - shift);
  }
  return result;
}

// Multiply exact field values using the backend-selected limb representation.
MOM_NEXAPOW_FIELD_INLINE Field field_mul(const Field& a, const Field& b) {
  Field result{};
#ifdef MOM_NEXAPOW_ACPP_PTX_FIELD
  if (field_uses_8x32()) {
    field32::mul(result.n, a.n, b.n);
    return result;
  }
#endif
  mom_nexa_field10_ref::mul(result.n, a.n, b.n);
  return result;
}

// Square exact field values using the backend-selected limb representation.
MOM_NEXAPOW_FIELD_INLINE Field field_square(const Field& value) {
  Field result{};
#ifdef MOM_NEXAPOW_ACPP_PTX_FIELD
  if (field_uses_8x32()) {
    field32::square(result.n, value.n);
    return result;
  }
#endif
  mom_nexa_field10_ref::square(result.n, value.n);
  return result;
}

// Reduce limb magnitude without requiring a fully canonical field encoding.
MOM_NEXAPOW_FIELD_INLINE void field_normalize_weak(Field& value) {
#ifdef MOM_NEXAPOW_ACPP_PTX_FIELD
  if (field_uses_8x32()) return;
#endif
  uint32_t carry = value.n[9] >> 22u;
  value.n[9] &= 0x03fffffu;
  value.n[0] += carry * 0x3d1u;
  value.n[1] += carry << 6u;
  for (uint32_t i = 0; i != 9u; ++i) {
    value.n[i + 1u] += value.n[i] >> 26u;
    value.n[i] &= 0x3ffffffu;
  }
}

// Subtract modulo the field prime using the backend-selected limb representation.
MOM_NEXAPOW_FIELD_INLINE Field field_sub(const Field& a, const Field& b) {
  constexpr uint32_t prime[10] = {
      0x3fffc2fu, 0x3ffffbfu, 0x3ffffffu, 0x3ffffffu, 0x3ffffffu,
      0x3ffffffu, 0x3ffffffu, 0x3ffffffu, 0x3ffffffu, 0x03fffffu,
  };
  Field result{};
#ifdef MOM_NEXAPOW_ACPP_PTX_FIELD
  if (field_uses_8x32()) {
    field32::sub(result.n, a.n, b.n);
    return result;
  }
#endif
  for (uint32_t i = 0; i != 10u; ++i) result.n[i] = 4u * prime[i] - b.n[i] + a.n[i];
  return result;
}

#endif

// Invert the field value using the selected representation's exact secp256k1 arithmetic.
MOM_NEXAPOW_FIELD_INLINE Field field_inverse(const Field& value) {
#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
  if (field_uses_8x32()) {
    uint32_t words[8];
    for (uint32_t i = 0; i != 8u; ++i) words[i] = value.n[i];
    field32::canonical(words);
    uint64_t limbs[4];
    pack_limbs64(words, limbs);
    mom_nexa_field64_ptx::inverse(limbs);
    Field result{};
    unpack_limbs64(limbs, result.n);
    return result;
  }
#endif
  return field_from_u256(np_field_inverse(field_to_u256(value)));
}

#ifndef MOM_NEXAPOW_FIELD_9X29
// Compute a*b-c*d in the selected field representation for curve-point updates.
MOM_NEXAPOW_FIELD_INLINE Field field_mul_sub_mul(const Field& a, const Field& b, const Field& c, const Field& d) {
#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_PORTABLE_FIELD32) || \
    defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
  if (field_uses_8x32()) {
    Field result{};
    field32::mul_sub_mul(result.n, a.n, b.n, c.n, d.n);
    return result;
  }
#endif
  return field_sub(field_mul(a, b), field_mul(c, d));
}
#endif

// a + b for two table coordinates (canonical, below p), as a product operand: the deferred addition's b + y
// (add_affine_deferred). The 9x29 limbs add to below 2^30, a loose operand; the 8x32 sum, below 2p, is back below
// 2^256 after one fold of 2^256 = 2^32 + 977 (mod p); the 10x26 and portable fields subtract the negation.
MOM_NEXAPOW_FIELD_INLINE Field field_add_table(const Field& a, const Field& b) {
#if defined(MOM_NEXAPOW_FIELD_9X29)
  Field result{};
  for (uint32_t i = 0; i != 9u; ++i) result.n[i] = a.n[i] + b.n[i];
  return result;
#else
#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
  if (field_uses_8x32()) {
    Field result{};
    uint32_t carry;
    asm volatile("add.cc.u32 %0, %9, %17;\n\t"
                 "addc.cc.u32 %1, %10, %18;\n\t"
                 "addc.cc.u32 %2, %11, %19;\n\t"
                 "addc.cc.u32 %3, %12, %20;\n\t"
                 "addc.cc.u32 %4, %13, %21;\n\t"
                 "addc.cc.u32 %5, %14, %22;\n\t"
                 "addc.cc.u32 %6, %15, %23;\n\t"
                 "addc.cc.u32 %7, %16, %24;\n\t"
                 "addc.u32 %8, 0, 0;"
                 : "=&r"(result.n[0]), "=&r"(result.n[1]), "=&r"(result.n[2]), "=&r"(result.n[3]), "=&r"(result.n[4]),
                   "=&r"(result.n[5]), "=&r"(result.n[6]), "=r"(result.n[7]), "=r"(carry)
                 : "r"(a.n[0]), "r"(a.n[1]), "r"(a.n[2]), "r"(a.n[3]), "r"(a.n[4]), "r"(a.n[5]), "r"(a.n[6]),
                   "r"(a.n[7]), "r"(b.n[0]), "r"(b.n[1]), "r"(b.n[2]), "r"(b.n[3]), "r"(b.n[4]), "r"(b.n[5]),
                   "r"(b.n[6]), "r"(b.n[7]));
    asm volatile("add.cc.u32 %0, %0, %8;\n\t"
                 "addc.cc.u32 %1, %1, %9;\n\t"
                 "addc.cc.u32 %2, %2, 0;\n\t"
                 "addc.cc.u32 %3, %3, 0;\n\t"
                 "addc.cc.u32 %4, %4, 0;\n\t"
                 "addc.cc.u32 %5, %5, 0;\n\t"
                 "addc.cc.u32 %6, %6, 0;\n\t"
                 "addc.u32 %7, %7, 0;"
                 : "+&r"(result.n[0]), "+&r"(result.n[1]), "+&r"(result.n[2]), "+&r"(result.n[3]), "+&r"(result.n[4]),
                   "+&r"(result.n[5]), "+&r"(result.n[6]), "+r"(result.n[7])
                 : "r"(carry * 977u), "r"(carry));
    return result;
  }
#endif
  return field_sub(a, field_sub(field_zero(), b));
#endif
}

// Select the exact field residue predicate required by Schnorr signing.
MOM_NEXAPOW_FIELD_INLINE bool field_quadratic_residue(const Field& value) {
#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
  if (field_uses_8x32()) {
    uint32_t words[8];
    for (uint32_t i = 0; i != 8u; ++i) words[i] = value.n[i];
    field32::canonical(words);
    uint64_t limbs[4];
    pack_limbs64(words, limbs);
    return mom_nexa_field64_ptx::is_quadratic_residue(limbs);
  }
#endif
  return np_quadratic_residue(field_to_u256(value));
}

// Add or subtract modulo the secp256k1 group order, preserving carry/borrow reduction.
template <bool Add> MOM_NEXAPOW_ALWAYS_INLINE U256 group_op(const U256& a, const U256& b) {
#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
  if (field_uses_8x32()) {
    constexpr uint64_t order[4] = {
        0xbfd25e8cd0364141ULL,
        0xbaaedce6af48a03bULL,
        0xfffffffffffffffeULL,
        0xffffffffffffffffULL,
    };
    uint64_t lhs[4], rhs[4], output[4];
    pack_limbs64(a.w, lhs);
    pack_limbs64(b.w, rhs);
    if constexpr (Add) mom_nexa_field64_ptx::add_mod(output, lhs, rhs, order);
    else mom_nexa_field64_ptx::sub_mod(output, lhs, rhs, order);
    U256 result{};
    unpack_limbs64(output, result.w);
    return result;
  }
#endif
  return Add ? np_add_mod(a, b, kGroupOrder) : np_sub_mod(a, b, kGroupOrder);
}

// Reduce high group-product limbs by folding the complement of the group order.
template <uint32_t HighLimbs, uint32_t OutputLimbs>
MOM_NEXAPOW_ALWAYS_INLINE void group_fold_complement(uint32_t* output, const uint32_t* low, const uint32_t* high) {
  constexpr uint32_t complement[5] = {
      0x2fc9bebfu, 0x402da173u, 0x50b75fc4u, 0x45512319u, 1u,
  };
  uint64_t carry = 0u;
#if defined(__SYCL_DEVICE_ONLY__)
#pragma unroll
#endif
  for (uint32_t column = 0; column != OutputLimbs; ++column) {
    uint64_t lower = carry, upper = 0u;
    if (column < 8u) {
      const uint64_t before = lower;
      lower += low[column];
      upper += lower < before;
    }
#if defined(__SYCL_DEVICE_ONLY__)
#pragma unroll
#endif
    for (uint32_t limb = 0; limb != HighLimbs; ++limb) {
      const int factor = static_cast<int>(column) - static_cast<int>(limb);
      if (factor >= 0 && factor < 5) np_comba_add_product(lower, upper, high[limb], complement[factor]);
    }
    output[column] = static_cast<uint32_t>(lower);
    carry = np_comba_carry(lower, upper);
  }
}

// Multiply modulo the group order with explicit limb reduction.
MOM_NEXAPOW_ALWAYS_INLINE U256 group_mul(const U256& a, const U256& b) {
  uint32_t product[16], work[13], high[5];
#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
  if (field_uses_8x32()) field32::detail::mul_256(a.w, b.w, product);
  else
#endif
    np_comba_mul(a, b, product);
  group_fold_complement<8, 13>(work, product, product + 8);
  for (uint32_t i = 0; i != 5u; ++i) high[i] = work[8u + i];
  group_fold_complement<5, 9>(work, work, high);
  uint32_t overflow = work[8];
  group_fold_complement<1, 9>(work, work, &overflow);
  overflow = work[8];
  group_fold_complement<1, 9>(work, work, &overflow);
  U256 result{}, reduced{};
  for (uint32_t i = 0; i != 8u; ++i) result.w[i] = work[i];
  if (!np_sub_raw(result, kGroupOrder, reduced)) result = reduced;
  return result;
}

// The point planes hold one Field (40 bytes on every device of a DPC++ worker) per nonce. On NVPTX only the PTX field's
// eight limbs are stored, at a 32-byte stride inside the same allocation: a fifth less traffic for the curve kernels'
// stores and the products and finish kernels' loads. Other devices index the planes as before.
#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
MOM_NEXAPOW_ALWAYS_INLINE Field plane_get(const Field* plane, const uint32_t index) {
  if (field_uses_8x32()) {
    const sycl::uint4* words = reinterpret_cast<const sycl::uint4*>(plane) + 2u * index;
    const sycl::uint4 low = words[0], high = words[1];
    Field value{};
    value.n[0] = low.x();
    value.n[1] = low.y();
    value.n[2] = low.z();
    value.n[3] = low.w();
    value.n[4] = high.x();
    value.n[5] = high.y();
    value.n[6] = high.z();
    value.n[7] = high.w();
    return value;
  }
  return plane[index];
}

MOM_NEXAPOW_ALWAYS_INLINE void plane_set(Field* plane, const uint32_t index, const Field& value) {
  if (field_uses_8x32()) {
    sycl::uint4* words = reinterpret_cast<sycl::uint4*>(plane) + 2u * index;
    words[0] = sycl::uint4(value.n[0], value.n[1], value.n[2], value.n[3]);
    words[1] = sycl::uint4(value.n[4], value.n[5], value.n[6], value.n[7]);
    return;
  }
  plane[index] = value;
}
#define MOM_NEXAPOW_PLANE_GET(plane, index)        plane_get(plane, index)
#define MOM_NEXAPOW_PLANE_SET(plane, index, value) plane_set(plane, index, value)
#else
#define MOM_NEXAPOW_PLANE_GET(plane, index)        (plane)[index]
#define MOM_NEXAPOW_PLANE_SET(plane, index, value) ((plane)[index] = (value))
#endif

// Precompute SHA blocks for the selected fixed-extranonce serialization width.
template <unsigned ExtraBytes>
inline HeaderContext make_header_context_mode(const uint8_t header[32], const uint8_t extranonce[8]) {
  static_assert(ExtraBytes == 0u || ExtraBytes == 4u || ExtraBytes == 8u);
  HeaderContext output{};
  output.extra_bytes = ExtraBytes;
  for (uint32_t word = 0; word != 8u; ++word) {
    const uint32_t byte = 31u - 4u * word;
    output.words[word] = (static_cast<uint32_t>(header[byte]) << 24u) |
                         (static_cast<uint32_t>(header[byte - 1u]) << 16u) |
                         (static_cast<uint32_t>(header[byte - 2u]) << 8u) | header[byte - 3u];
  }
  if constexpr (ExtraBytes == 4u) {
    output.words[8] = 0x0c000000u | (static_cast<uint32_t>(extranonce[0]) << 16u) |
                      (static_cast<uint32_t>(extranonce[1]) << 8u) | extranonce[2];
    output.words[9] = static_cast<uint32_t>(extranonce[3]) << 24u;
  } else if constexpr (ExtraBytes == 8u) {
    output.words[8] = 0x10000000u | (static_cast<uint32_t>(extranonce[0]) << 16u) |
                      (static_cast<uint32_t>(extranonce[1]) << 8u) | extranonce[2];
    output.words[9] = (static_cast<uint32_t>(extranonce[3]) << 24u) | (static_cast<uint32_t>(extranonce[4]) << 16u) |
                      (static_cast<uint32_t>(extranonce[5]) << 8u) | extranonce[6];
    output.word10_prefix = static_cast<uint32_t>(extranonce[7]) << 24u;
  }
  constexpr unsigned prefixRounds = 8u + ExtraBytes / 4u;
  mom_sha256::rounds<0, prefixRounds>(mom_sha256::kInitialState, output.words, output.state);
  return output;
}

// Select the work-blob serialization layout before preparing invariant SHA state.
inline HeaderContext make_header_context(const uint8_t header[32], const uint8_t extranonce[8],
                                         const unsigned extra_bytes) {
  if (extra_bytes == 0u) return make_header_context_mode<0u>(header, extranonce);
  if (extra_bytes == 4u) return make_header_context_mode<4u>(header, extranonce);
  return make_header_context_mode<8u>(header, extranonce);
}

// Hash the nonce-bearing work using invariant header state and the selected extranonce width.
template <unsigned ExtraBytes, class Ops = mom_sha256::PlainOps>
MOM_NEXAPOW_ALWAYS_INLINE void fast_header_sha256(const HeaderContext& context, const uint64_t nonce,
                                                  uint32_t output[8], const Ops& ops = Ops{}) {
  uint32_t w[16] = {
      context.words[0],
      context.words[1],
      context.words[2],
      context.words[3],
      context.words[4],
      context.words[5],
      context.words[6],
      context.words[7],
      0u,
      0u,
      0u,
      0u,
      0u,
      0u,
  };
  if constexpr (ExtraBytes == 0u) {
    w[8] = 0x08000000u | (static_cast<uint32_t>(nonce >> 40u) & 0x00ffffffu);
    w[9] = static_cast<uint32_t>(nonce >> 8u);
    w[10] = (static_cast<uint32_t>(nonce) << 24u) | 0x00800000u;
    w[15] = 328u;
  } else if constexpr (ExtraBytes == 4u) {
    w[8] = context.words[8];
    w[9] = context.words[9] | (static_cast<uint32_t>(nonce >> 40u) & 0x00ffffffu);
    w[10] = static_cast<uint32_t>(nonce >> 8u);
    w[11] = (static_cast<uint32_t>(nonce) << 24u) | 0x00800000u;
    w[15] = 360u;
  } else {
    w[8] = context.words[8];
    w[9] = context.words[9];
    w[10] = context.word10_prefix | (static_cast<uint32_t>(nonce >> 40u) & 0x00ffffffu);
    w[11] = static_cast<uint32_t>(nonce >> 8u);
    w[12] = (static_cast<uint32_t>(nonce) << 24u) | 0x00800000u;
    w[15] = 392u;
  }
  constexpr unsigned prefixRounds = 8u + ExtraBytes / 4u;
  mom_sha256::rounds<prefixRounds, 64>(context.state, w, output, ops);
  for (unsigned i = 0; i < 8; ++i) output[i] += mom_sha256::kInitialState[i];
}

// Hash the nonce-bearing work using invariant header state and the selected extranonce width.
template <class Ops = mom_sha256::PlainOps>
MOM_NEXAPOW_ALWAYS_INLINE void fast_header_sha256(const HeaderContext& context, const uint64_t nonce,
                                                  uint32_t output[8], const Ops& ops = Ops{}) {
  if (context.extra_bytes == 0u) fast_header_sha256<0u>(context, nonce, output, ops);
  else if (context.extra_bytes == 4u) fast_header_sha256<4u>(context, nonce, output, ops);
  else fast_header_sha256<8u>(context, nonce, output, ops);
}

// Hash a fixed 32-byte word digest with compile-time SHA padding.
template <class Ops = mom_sha256::PlainOps>
MOM_NEXAPOW_ALWAYS_INLINE __attribute__((flatten)) void fast_sha256_32(const uint32_t input[8], uint32_t output[8],
                                                                       const Ops& ops = Ops{}) {
  uint32_t block[16]{};
  for (uint32_t i = 0; i != 8u; ++i) block[i] = input[i];
  block[8] = 0x80000000u;
  block[15] = 256u;
  mom_sha256::init(output);
  mom_sha256::compress(output, block, ops);
}

// SHA-256 emits its most significant word first; group arithmetic consumes little-endian limbs.
template <class Ops = mom_sha256::PlainOps>
MOM_NEXAPOW_ALWAYS_INLINE U256 hash_work(const HeaderContext& context, uint64_t nonce, U256& message,
                                         const Ops& ops = Ops{}) {
  uint32_t first[8], mining[8], digest[8];
  fast_header_sha256(context, nonce, first, ops);
  fast_sha256_32(first, mining, ops);
  fast_sha256_32(mining, digest, ops);
  U256 key{};
  for (unsigned i = 0; i < 8; ++i) {
    key.w[i] = mining[7 - i];
    message.w[i] = digest[7 - i];
  }
  return key;
}

// Build and validate the Schnorr challenge using fixed SHA blocks for the compressed public key.
MOM_NEXAPOW_ALWAYS_INLINE __attribute__((flatten)) bool fast_challenge(const U256& nonce_x, const U256& public_x,
                                                                       const uint32_t public_y_lsb, const U256& h1,
                                                                       U256& challenge) {
  uint32_t block[16]{}, state[8], message[8];
  for (uint32_t i = 0; i != 8u; ++i) block[i] = nonce_x.w[7u - i];
  block[8] = ((2u + public_y_lsb) << 24u) | (public_x.w[7] >> 8u);
  for (uint32_t i = 1u; i != 8u; ++i) block[8u + i] = (public_x.w[8u - i] << 24u) | (public_x.w[7u - i] >> 8u);
  mom_sha256::init(state);
  mom_sha256::compress(state, block);
  for (uint32_t i = 0; i != 8u; ++i) message[i] = h1.w[7u - i];
  block[0] = ((public_x.w[0] & 0xffu) << 24u) | (message[0] >> 8u);
  for (uint32_t i = 1u; i != 8u; ++i) block[i] = (message[i - 1u] << 24u) | (message[i] >> 8u);
  block[8] = (message[7] << 24u) | 0x00800000u;
  for (uint32_t i = 9u; i != 15u; ++i) block[i] = 0u;
  block[15] = 776u;
  mom_sha256::compress(state, block);
  for (uint32_t i = 0; i != 8u; ++i) challenge.w[i] = state[7u - i];
  return np_valid_scalar(challenge);
}

inline uint32_t reverse_bytes(const uint32_t value) {
  return (value >> 24u) | ((value >> 8u) & 0x0000ff00u) | ((value << 8u) & 0x00ff0000u) | (value << 24u);
}

// Hash the serialized Schnorr signature and compare its display-order digest to the inclusive target.
MOM_NEXAPOW_ALWAYS_INLINE __attribute__((flatten)) bool signature_meets_target(const U256& r, const U256& s,
                                                                               const uint8_t target[32]) {
  uint32_t block[16], state[8];
  for (uint32_t i = 0; i != 8u; ++i) {
    block[i] = r.w[7u - i];
    block[8u + i] = s.w[7u - i];
  }
  mom_sha256::init(state);
  mom_sha256::compress(state, block);
  for (uint32_t i = 0; i != 16u; ++i) block[i] = 0u;
  block[0] = 0x80000000u;
  block[15] = 512u;
  mom_sha256::compress(state, block);
  for (uint32_t i = 0; i != 8u; ++i) {
    const uint32_t value = reverse_bytes(state[7u - i]);
    const uint32_t limit = (static_cast<uint32_t>(target[4u * i]) << 24u) |
                           (static_cast<uint32_t>(target[4u * i + 1u]) << 16u) |
                           (static_cast<uint32_t>(target[4u * i + 2u]) << 8u) | target[4u * i + 3u];
    if (value != limit) return value < limit;
  }
  return true;
}

// Complete both Schnorr signatures the nonce point allows (nonce k when its y is a quadratic residue, n - k
// otherwise), hash them and stage the nonce when either meets the target. Which one is valid needs the point's y,
// which only the residue pass computes, for the staged candidates.
MOM_NEXAPOW_ALWAYS_INLINE void finish_signature(const uint32_t ordinal, const uint64_t first_nonce,
                                                const U256& public_x, const uint32_t public_y_lsb, const U256& nonce_x,
                                                const U256& h1, const U256& private_key, const U256& nonce_key,
                                                const uint8_t target[32], SearchResult* result) {
  U256 challenge{};
  if (!fast_challenge(nonce_x, public_x, public_y_lsb, h1, challenge)) return;
  const U256 product = group_mul(challenge, private_key);
  const U256 positive = group_op<true>(nonce_key, product);
  const U256 negative = group_op<false>(product, nonce_key);
  const bool positive_candidate = signature_meets_target(nonce_x, positive, target);
  const bool negative_candidate = signature_meets_target(nonce_x, negative, target);
  if (!positive_candidate && !negative_candidate) return;
  using Atomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                  sycl::access::address_space::global_space>;
  const uint32_t index = Atomic(result->count).fetch_add(1u);
  if (index < SearchResult::kStaged) {
    result->nonce[index] = first_nonce + ordinal;
    result->signs[index] = static_cast<uint8_t>((positive_candidate ? SearchResult::kPositive : 0u) |
                                                (negative_candidate ? SearchResult::kNegative : 0u));
  }
}

// Split the inverted product of a nonce's two Z factors, normalize both x coordinates and the public key's y, and
// finish the nonce's signatures.
MOM_NEXAPOW_ALWAYS_INLINE void finish_nonce(const uint32_t ordinal, const Field& product_inverse,
                                            const PointPlanes& public_points, const PointPlanes& nonce_points,
                                            const U256* h1, const U256* private_keys, const U256* nonce_keys,
                                            const uint64_t first_nonce, const uint8_t* target, SearchResult* result) {
  const Field public_inverse = field_mul(MOM_NEXAPOW_PLANE_GET(nonce_points.z, ordinal), product_inverse);
  const Field nonce_inverse = field_mul(MOM_NEXAPOW_PLANE_GET(public_points.z, ordinal), product_inverse);
  const U256 public_x = field_to_u256(field_mul(MOM_NEXAPOW_PLANE_GET(public_points.x, ordinal), public_inverse));
  const U256 public_y = field_to_u256(field_mul(MOM_NEXAPOW_PLANE_GET(public_points.y, ordinal), public_inverse));
  const U256 nonce_x = field_to_u256(field_mul(MOM_NEXAPOW_PLANE_GET(nonce_points.x, ordinal), nonce_inverse));
  finish_signature(ordinal, first_nonce, public_x, public_y.w[0] & 1u, nonce_x, h1[ordinal], private_keys[ordinal],
                   nonce_keys[ordinal], target, result);
}

constexpr uint32_t table_bits(const TableLayout layout, const uint32_t row) {
  return row < layout.wide_rows ? layout.wide_bits : layout.narrow_bits;
}
constexpr uint32_t table_start(const TableLayout layout, const uint32_t row) {
  return row < layout.wide_rows ? row * layout.wide_bits
                                : layout.wide_rows * layout.wide_bits + (row - layout.wide_rows) * layout.narrow_bits;
}
constexpr uint32_t table_offset(const TableLayout layout, const uint32_t row) {
  if (layout.glv) return glv_offset(row, layout.total_rows);
  const uint32_t wide_entries =
      layout.signed_digits ? (1u << (layout.wide_bits - 1u)) : table_entries(layout.wide_bits);
  const uint32_t narrow_entries =
      layout.signed_digits ? (1u << (layout.narrow_bits - 1u)) : table_entries(layout.narrow_bits);
  return row < layout.wide_rows ? row * wide_entries
                                : layout.wide_rows * wide_entries + (row - layout.wide_rows) * narrow_entries;
}
constexpr uint32_t table_row_entries(const TableLayout layout, const uint32_t row) {
  if (layout.glv) return glv_entries(row, layout.total_rows);
  const uint32_t bits = row + 1u == layout.total_rows ? table_last_bits(layout) : table_bits(layout, row);
  if (layout.signed_digits) return row + 1u == layout.total_rows ? (1u << bits) : (1u << (bits - 1u));
  return table_entries(bits);
}
constexpr bool table_layout_is_complete(const TableLayout layout) {
  const uint32_t last = layout.total_rows - 1u, bits = table_last_bits(layout);
  if (layout.glv) {
    for (uint32_t row = 0; row <= last; ++row)
      if (table_start(layout, row) != glv_start(row, layout.total_rows)) return false;
    return table_start(layout, last) + glv_bits(last, layout.total_rows) == 128u;
  }
  const uint32_t expected_bits = layout.signed_digits ? 255u : 256u;
  return layout.wide_rows < last && bits >= 1u && bits <= layout.narrow_bits &&
         table_start(layout, last) + bits == expected_bits &&
         table_offset(layout, last) + table_row_entries(layout, last) == table_points(layout);
}
static_assert(table_layout_is_complete(kSmallTable));
static_assert(table_layout_is_complete(kLargeTable));
static_assert(table_layout_is_complete(kSignedLargeTable));
static_assert(table_layout_is_complete(kL2Table));
static_assert(table_layout_is_complete(kMixedTable));
static_assert(table_layout_is_complete(kCacheTable));
static_assert(table_layout_is_complete(kGlvTable));
static_assert(table_layout_is_complete(kGlv6Hot12));
static_assert(table_offset(kGlv6Hot12, kGlv6Hot12.wide_rows) * sizeof(AffineTablePoint) == 12u << 20);

// Gather the requested affine generator-table entry in the backend's field representation.
template <bool Retain = false>
MOM_NEXAPOW_ALWAYS_INLINE AffineTablePoint load_table_point(const AffineTablePoint* table, const uint64_t index,
                                                           [[maybe_unused]] const bool cold = false) {
#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
  if (field_uses_8x32()) {
    const uint32_t* input = reinterpret_cast<const uint32_t*>(table + index);
    AffineTablePoint result{};
#ifdef MOM_NEXAPOW_ACPP_PTX_FIELD
    // `%{ %}`: the generic SSCP pass parses inline assembly with host rules, where bare braces select dialects.
    // Immediate byte offsets off one base address avoid keeping four 64-bit pointer registers live per gather.
    asm("ld.global.nc.v4.u32 %{%0,%1,%2,%3%}, [%4];"
        : "=r"(result.x.w[0]), "=r"(result.x.w[1]), "=r"(result.x.w[2]), "=r"(result.x.w[3]) : "l"(input));
    asm("ld.global.nc.v4.u32 %{%0,%1,%2,%3%}, [%4+16];"
        : "=r"(result.x.w[4]), "=r"(result.x.w[5]), "=r"(result.x.w[6]), "=r"(result.x.w[7]) : "l"(input));
    asm("ld.global.nc.v4.u32 %{%0,%1,%2,%3%}, [%4+32];"
        : "=r"(result.y.w[0]), "=r"(result.y.w[1]), "=r"(result.y.w[2]), "=r"(result.y.w[3]) : "l"(input));
    asm("ld.global.nc.v4.u32 %{%0,%1,%2,%3%}, [%4+48];"
        : "=r"(result.y.w[4]), "=r"(result.y.w[5]), "=r"(result.y.w[6]), "=r"(result.y.w[7]) : "l"(input));
    return result;
#else
    // The CUDA worker ships PTX 8.5 for SM80. Choose one policy per row for all four aligned loads.
#if __SYCL_CUDA_ARCH__ >= 800 && __PTX_VERSION__ >= 740
    uint64_t policy = 0;
    if constexpr (Retain) {
      uint64_t first, last;
      asm("createpolicy.fractional.L2::evict_first.b64 %0;" : "=l"(first));
      asm("createpolicy.fractional.L2::evict_last.b64 %0;" : "=l"(last));
      policy = cold ? first : last;
    }
#endif
    const auto load = [&](const uint32_t* ptr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
#if __SYCL_CUDA_ARCH__ >= 800 && __PTX_VERSION__ >= 740
      if constexpr (Retain)
        asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(ptr), "l"(policy));
      else
#endif
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(ptr));
    };
    load(input + 0, result.x.w[0], result.x.w[1], result.x.w[2], result.x.w[3]);
    load(input + 4, result.x.w[4], result.x.w[5], result.x.w[6], result.x.w[7]);
    load(input + 8, result.y.w[0], result.y.w[1], result.y.w[2], result.y.w[3]);
    load(input + 12, result.y.w[4], result.y.w[5], result.y.w[6], result.y.w[7]);
    return result;
#endif
  }
#endif
  const auto* input = reinterpret_cast<const sycl::uint4*>(table + index);
  const sycl::uint4 x0 = input[0], x1 = input[1], y0 = input[2], y1 = input[3];
  return {{{x0.x(), x0.y(), x0.z(), x0.w(), x1.x(), x1.y(), x1.z(), x1.w()}},
          {{y0.x(), y0.y(), y0.z(), y0.w(), y1.x(), y1.y(), y1.z(), y1.w()}}};
}

inline CurvePoint infinity() { return {field_zero(), field_zero(), field_zero(), field_zero(), true}; }

// The 9x29 field computes each compound value of an addition (a*b - c, a^2 - b - 2c, a*b - c*d) with one reduction.
// The other fields keep the step-by-step form: the same operations written through the compound wrappers changed the
// Level Zero code and cost the Arc B580 1.4% (30.71 -> 30.28 MH/s).
#if defined(MOM_NEXAPOW_FIELD_9X29)
// Same contracts as the step-by-step add_affine_pair(), add_affine() and add_affine_deferred() below.
template <bool DeferY = false>
MOM_NEXAPOW_ALWAYS_INLINE CurvePoint add_affine_pair(const U256& x1, const U256& y1, const U256& x2, const U256& y2) {
  const Field ax1 = field_from_u256(x1), ay1 = field_from_u256(y1);
  const Field h = field_difference(field_from_u256(x2), ax1);
  const Field r = field_difference(field_from_u256(y2), ay1);
  const Field hh = field_square(h), hhh = field_mul(h, hh);
  const Field xhh = field_mul(ax1, hh);
  const Field x = field_square_sub2(r, hhh, xhh);
  if constexpr (DeferY) return {x, field_mul(r, field_sub(xhh, x)), hh, hhh, false};
  return {x, field_mul_sub_mul(r, field_sub(xhh, x), ay1, hhh), hh, hhh, false};
}

// The 9x29 form of add_affine_deferred() negates h and r, as add_affine() does, so that both take one fused
// reduction: h = u - X, r = (b + y) ZZZ - T, X' = r^2 + h^3 - 2 v with v = x ZZ' (= u h^2), ZZZ' = ZZZ h^3 and
// T' = r (v - X'): the other form's T' and ZZZ' both negated, the same point.
MOM_NEXAPOW_ALWAYS_INLINE void add_affine_deferred(CurvePoint& point, Field& b, const U256& x, const U256& y,
                                                   const bool with_y) {
  const Field affine_x = field_from_u256(x), affine_y = field_from_u256(y);
  // At infinity, before the accumulator's first point, b is still zero.
  if (__builtin_expect(point.infinity, 0)) {
    point = {affine_x, affine_y, field_one(), field_one(), false};
    return;
  }
  const Field h = field_mul_sub(affine_x, point.zz, point.x);
  const Field r = field_mul_sub(field_add_table(b, affine_y), point.zzz, point.y);
  const Field hh = field_square(h), hhh = field_mul(h, hh);
  point.zz = field_mul(point.zz, hh);
  const Field v = field_mul(affine_x, point.zz);
  point.x = field_square_add_sub2(r, hhh, v);
  if (with_y) {
    point.y = field_mul(r, field_sub(v, point.x));
    point.zzz = field_mul(point.zzz, hhh);
    b = affine_y;
  }
}

// `SplitY` changes nothing here: field_mul_sub_mul() already reduces y once.
template <bool SplitY = false>
MOM_NEXAPOW_ALWAYS_INLINE CurvePoint add_affine(const CurvePoint& point, const U256& x, const U256& y,
                                                const bool with_y = true) {
  const Field affine_x = field_from_u256(x), affine_y = field_from_u256(y);
  if (__builtin_expect(point.infinity, 0)) return {affine_x, affine_y, field_one(), field_one(), false};
  const Field h = field_mul_sub(affine_x, point.zz, point.x);
  const Field r = field_mul_sub(affine_y, point.zzz, point.y);
  const Field hh = field_square(h), hhh = field_mul(h, hh);
  const Field xhh = field_mul(point.x, hh);
  const Field output_x = field_square_sub2(r, hhh, xhh);
  Field output_y = point.y, output_zzz = point.zzz;
  if (with_y) {
    output_y = field_mul_sub_mul(r, field_sub(xhh, output_x), point.y, hhh);
    output_zzz = field_mul(point.zzz, hhh);
  }
  return {output_x, output_y, field_mul(point.zz, hh), output_zzz, false};
}
#else
// Add two finite affine points into the Jacobian representation used by staged multiplication. `DeferY` leaves out
// y's - y1 h^3, as add_affine_deferred() carries it: the sum's y is the returned y minus y1 times its zzz.
template <bool DeferY = false>
MOM_NEXAPOW_ALWAYS_INLINE CurvePoint add_affine_pair(const U256& x1, const U256& y1, const U256& x2, const U256& y2) {
  const Field ax1 = field_from_u256(x1), ay1 = field_from_u256(y1);
  const Field h = field_sub(field_from_u256(x2), ax1);
  const Field r = field_sub(field_from_u256(y2), ay1);
  const Field hh = field_square(h), hhh = field_mul(h, hh);
  const Field xhh = field_mul(ax1, hh);
  Field x = field_sub(field_sub(field_sub(field_square(r), hhh), xhh), xhh);
  field_normalize_weak(x);
  Field y = DeferY ? field_mul(r, field_sub(xhh, x)) : field_mul_sub_mul(r, field_sub(xhh, x), ay1, hhh);
  field_normalize_weak(y);
  return {x, y, hh, hhh, false};
}

// add_affine() on an accumulator whose y is deferred: point.y holds T and the actual y is T - b * zzz, where b is the
// y of the previous table point (zero after a single point). The sum's y is then r (v - X') - y * zzz' with the table
// point's y in the second term (the U2/S2 form of the XYZZ addition: h = X - u, r = T - (b + y) zzz, v = u h^2), so
// T' = r (v - X') and b' = y: seven multiplications and two squarings, one fewer than add_affine(), for the same X'
// and zz' and a sum whose y and zzz are both negated. multiply() restores y once at the end.
MOM_NEXAPOW_ALWAYS_INLINE void add_affine_deferred(CurvePoint& point, Field& b, const U256& x, const U256& y,
                                                   const bool with_y) {
  const Field affine_x = field_from_u256(x), affine_y = field_from_u256(y);
  // At infinity, before the accumulator's first point, b is still zero.
  if (__builtin_expect(point.infinity, 0)) {
    point = {affine_x, affine_y, field_one(), field_one(), false};
    return;
  }
  const Field u = field_mul(affine_x, point.zz);
  const Field h = field_sub(point.x, u);
  const Field r = field_sub(point.y, field_mul(field_add_table(b, affine_y), point.zzz));
  const Field hh = field_square(h), hhh = field_mul(h, hh), v = field_mul(u, hh);
  point.zz = field_mul(point.zz, hh);
  point.x = field_sub(field_sub(field_sub(field_square(r), hhh), v), v);
  field_normalize_weak(point.x);
  if (with_y) {
    point.y = field_mul(r, field_sub(v, point.x));
    field_normalize_weak(point.y);
    point.zzz = field_mul(point.zzz, hhh);
    b = affine_y;
  }
}

#if defined(MOM_NEXAPOW_SYCL_NATIVE_FIELD)
// The last addition of an x-only deferred multiply, of which only X' and zz' are read: with h = X - u and d = h^2,
// X' = r^2 - h^3 - 2 u d = r^2 - (X + u) d and zz' = zz d. Four multiplications and two squarings against
// add_affine_deferred()'s five and two without y; multiply<false, true, true>() peels it off its loop, which then
// always computes y.
MOM_NEXAPOW_ALWAYS_INLINE void add_affine_deferred_x(CurvePoint& point, const Field& b, const U256& x, const U256& y) {
  const Field affine_x = field_from_u256(x), affine_y = field_from_u256(y);
  if (__builtin_expect(point.infinity, 0)) {
    point = {affine_x, affine_y, field_one(), field_one(), false};
    return;
  }
  const Field r = field_sub(point.y, field_mul(field_add_table(affine_y, b), point.zzz));
  const Field u = field_mul(affine_x, point.zz), d = field_square(field_sub(point.x, u));
  // X + u as X - (0 - u): field_add_table() needs operands below p, which X and u need not be.
  point.x = field_sub(field_square(r), field_mul(field_sub(point.x, field_sub(field_zero(), u)), d));
  field_normalize_weak(point.x);
  point.zz = field_mul(point.zz, d);
}
#endif

// Add a finite table point to a Jacobian accumulator, retaining the infinity fast path. Without `with_y` (the same
// for every work-item) the sum's y and zzz are not computed and keep stale values: five multiplications and two
// squarings instead of eight and two, for a sum of which only x is read. `SplitY` retires hh first and computes y's
// a*b - c*d as two reduced products, so no unreduced product lives across the second multiplication: one more
// reduction for fewer live registers (mom::nvidia::nexapow_split_nonce_addition).
template <bool SplitY = false>
MOM_NEXAPOW_ALWAYS_INLINE CurvePoint add_affine(const CurvePoint& point, const U256& x, const U256& y,
                                                const bool with_y = true) {
  const Field affine_x = field_from_u256(x), affine_y = field_from_u256(y);
  if (__builtin_expect(point.infinity, 0)) return {affine_x, affine_y, field_one(), field_one(), false};
  const Field h = field_sub(field_mul(affine_x, point.zz), point.x);
  const Field r = field_sub(field_mul(affine_y, point.zzz), point.y);
  const Field hh = field_square(h), hhh = field_mul(h, hh);
  const Field xhh = field_mul(point.x, hh);
  if constexpr (SplitY) {
    const Field zz = field_mul(point.zz, hh);
    Field output_x = field_sub(field_sub(field_sub(field_square(r), hhh), xhh), xhh);
    field_normalize_weak(output_x);
    Field output_y = point.y, output_zzz = point.zzz;
    if (with_y) {
      const Field lhs = field_mul(r, field_sub(xhh, output_x));
      output_y = field_sub(lhs, field_mul(point.y, hhh));
      field_normalize_weak(output_y);
      output_zzz = field_mul(point.zzz, hhh);
    }
    return {output_x, output_y, zz, output_zzz, false};
  }
  Field output_x = field_sub(field_sub(field_sub(field_square(r), hhh), xhh), xhh);
  field_normalize_weak(output_x);
  Field output_y = point.y, output_zzz = point.zzz;
  if (with_y) {
    output_y = field_mul_sub_mul(r, field_sub(xhh, output_x), point.y, hhh);
    field_normalize_weak(output_y);
    output_zzz = field_mul(point.zzz, hhh);
  }
  return {output_x, output_y, field_mul(point.zz, hh), output_zzz, false};
}
#endif

// Normalize a finite Jacobian point with one field inverse.
inline AffineTablePoint affine(const CurvePoint& point) {
  const Field inverse = field_inverse(field_mul(point.zz, point.zzz));
  return {field_to_u256(field_mul(point.x, field_mul(point.zzz, inverse))),
          field_to_u256(field_mul(point.y, field_mul(point.zz, inverse)))};
}

inline uint32_t window_value(const U256& scalar, const uint32_t low, const uint32_t width) {
  const uint32_t limb = low >> 5u, shift = low & 31u;
  uint64_t value = static_cast<uint64_t>(scalar.w[limb]) >> shift;
  if (shift && limb != 7u) value |= static_cast<uint64_t>(scalar.w[limb + 1u]) << (32u - shift);
  return static_cast<uint32_t>(value) & ((1u << width) - 1u);
}

// Accumulate fixed-base generator windows using the selected table layout. With `x_only` the last addition
// skips y: the Schnorr nonce point only contributes its x coordinate. `SplitY` selects add_affine()'s split form,
// `DeferY` add_affine_deferred() (nexapow_defer_y_class), and `PeelX` (compile-time, DPC++ CUDA non-GLV nonce kernel
// only) peels the x-only last row into add_affine_deferred_x() without touching the non-peeled instantiations.
template <bool SplitY = false, bool DeferY = false, bool PeelX = false>
MOM_NEXAPOW_ALWAYS_INLINE CurvePoint multiply(const U256& scalar, const AffineTablePoint* table,
                                              TableLayout layout, const bool x_only = false) {
  layout.glv = false;  // Keep signed row offsets out of the unsigned kernels even with runtime widths.
#if defined(MOM_NEXAPOW_ACPP_PTX_FIELD) && defined(__linux__) && !defined(_WIN32)
  // Signed layouts dispatch to multiply_signed(). On Pascal, carrying the redundant flag
  // through the split nonce loop costs the fifth 128-thread block per SM (96 -> 101 registers).
  if constexpr (SplitY) {
    __acpp_if_target_sscp(
        namespace jit = sycl::AdaptiveCpp_jit;
        if (field_uses_8x32() && jit::reflect<jit::reflection_query::target_arch>() == 61)
          layout.signed_digits = false;)
  }
#endif
#if defined(MOM_NEXAPOW_SYCL_NATIVE_FIELD)
  static_assert(!PeelX || DeferY);
#else
  static_assert(!PeelX);
#endif
  const uint32_t wide_entries = table_entries(layout.wide_bits);
  const uint32_t first_digit = window_value(scalar, table_start(layout, 0u), table_bits(layout, 0u));
  const uint32_t second_digit = window_value(scalar, table_start(layout, 1u), table_bits(layout, 1u));
  CurvePoint result;
  Field b = field_zero();  // With DeferY the accumulator's y is result.y - b * result.zzz.
  if (__builtin_expect(first_digit && second_digit, 1)) {
    const AffineTablePoint first = load_table_point(table, first_digit - 1u);
    const AffineTablePoint second = load_table_point(table, wide_entries + second_digit - 1u);
    result = add_affine_pair<DeferY>(first.x, first.y, second.x, second.y);
    if constexpr (DeferY) b = field_from_u256(first.y);
  } else {
    result = infinity();
    if (first_digit) {
      const AffineTablePoint point = load_table_point(table, first_digit - 1u);
      result = add_affine<SplitY>(result, point.x, point.y);
    }
    if (second_digit) {
      const AffineTablePoint point = load_table_point(table, wide_entries + second_digit - 1u);
      result = add_affine<SplitY>(result, point.x, point.y);
    }
  }
  const uint32_t last = layout.total_rows - 1u;
  const uint32_t rows = PeelX ? last : layout.total_rows;
#if defined(__SYCL_DEVICE_ONLY__)
#pragma unroll 1
#endif
  for (uint32_t row = 2u; row != rows; ++row) {
    const uint32_t digit = window_value(scalar, table_start(layout, row), table_bits(layout, row));
    if (__builtin_expect(digit != 0u, 1)) {
      const AffineTablePoint point = load_table_point(table, table_offset(layout, row) + digit - 1u);
      const bool with_y = PeelX || !x_only || row + 1u != layout.total_rows;
      if constexpr (DeferY) add_affine_deferred(result, b, point.x, point.y, with_y);
      else result = add_affine<SplitY>(result, point.x, point.y, with_y);
    }
  }
#if defined(MOM_NEXAPOW_SYCL_NATIVE_FIELD)
  if constexpr (PeelX) {
    const uint32_t digit = window_value(scalar, table_start(layout, last), table_bits(layout, last));
    if (__builtin_expect(digit != 0u, 1)) {
      const AffineTablePoint point = load_table_point(table, table_offset(layout, last) + digit - 1u);
      add_affine_deferred_x(result, b, point.x, point.y);
    }
  } else
#endif
  if constexpr (DeferY) {
    if (!x_only) {
      result.y = field_sub(result.y, field_mul(b, result.zzz));
      field_normalize_weak(result.y);
    }
  }
  return result;
}

// The table point of a signed digit: row `row` holds 1..|digit| times 2^start G, y flipped for a negative digit.
// `negative` is the half's sign, so a negative digit of a negative half adds the table's own point.
template <bool Retain>
MOM_NEXAPOW_ALWAYS_INLINE AffineTablePoint glv_table_point(const AffineTablePoint* table, const uint32_t rows,
                                                          const uint32_t row, const int32_t digit, const bool negative) {
  const uint64_t index = uint64_t{glv_offset(row, rows)} + (digit < 0 ? -digit : digit) - 1u;
  AffineTablePoint point = load_table_point<Retain>(table, index, row >= kGlv6Hot12.wide_rows);
  if ((digit < 0) != negative) {
    uint64_t borrow = 0;
    for (uint32_t i = 0; i != 8u; ++i) {  // p - y
      const uint64_t difference = static_cast<uint64_t>(kFieldPrime.w[i]) - point.y.w[i] - borrow;
      point.y.w[i] = static_cast<uint32_t>(difference);
      borrow = (difference >> 32) & 1u;
    }
  }
  return point;
}

// Sum b first, scale its x by beta once (leaving y, zzz and the deferred term intact), then accumulate a.
template <bool SplitY = false, bool DeferY = false, bool PeelX = false, bool Retain = false>
MOM_NEXAPOW_ALWAYS_INLINE CurvePoint multiply_glv(const U256& scalar, const AffineTablePoint* table,
                                                  const bool x_only = false, const uint32_t rows = kGlvRows) {
  static_assert(!PeelX || DeferY);
  GlvHalf half, next;
  glv_split(scalar, next, half);  // `half` is b, summed first; `next` is a
  uint32_t carry = 0;
  const int32_t first_digit = glv_digit(half, 0u, rows, carry);
  const int32_t second_digit = glv_digit(half, 1u, rows, carry);
  CurvePoint result;
  Field b = field_zero();  // With DeferY the accumulator's y is result.y - b * result.zzz.
  if (__builtin_expect(first_digit && second_digit, 1)) {
    const AffineTablePoint first = glv_table_point<Retain>(table, rows, 0u, first_digit, half.negative);
    const AffineTablePoint second = glv_table_point<Retain>(table, rows, 1u, second_digit, half.negative);
    result = add_affine_pair<DeferY>(first.x, first.y, second.x, second.y);
    if constexpr (DeferY) b = field_from_u256(first.y);
  } else {
    result = infinity();
    if (first_digit) {
      const AffineTablePoint point = glv_table_point<Retain>(table, rows, 0u, first_digit, half.negative);
      result = add_affine<SplitY>(result, point.x, point.y);
    }
    if (second_digit) {
      const AffineTablePoint point = glv_table_point<Retain>(table, rows, 1u, second_digit, half.negative);
      result = add_affine<SplitY>(result, point.x, point.y);
    }
  }
  // The portable OpenCL image leaves the hint out: on this constant-trip loop it survives as
  // SPV_INTEL_unstructured_loop_controls, which the portable build rejects. Every other image keeps the measured form.
#if defined(__SYCL_DEVICE_ONLY__) && !defined(MOM_SYCL_PORTABLE_OPENCL)
#pragma unroll 1
#endif
  for (uint32_t step = 2u; step != 2u * rows - PeelX; ++step) {
    uint32_t row = step;
    if (step == rows) {
      if (!result.infinity) result.x = field_mul(result.x, field_from_u256(kGlvBeta));
      half = next;
      carry = 0;
    }
    if (step >= rows) row -= rows;
    const int32_t digit = glv_digit(half, row, rows, carry);
    if (__builtin_expect(digit != 0, 1)) {
      const AffineTablePoint point = glv_table_point<Retain>(table, rows, row, digit, half.negative);
      const bool with_y = PeelX || !x_only || step + 1u != 2u * rows;
      if constexpr (DeferY) add_affine_deferred(result, b, point.x, point.y, with_y);
      else result = add_affine<SplitY>(result, point.x, point.y, with_y);
    }
  }
#if defined(MOM_NEXAPOW_SYCL_NATIVE_FIELD)
  if constexpr (PeelX) {
    const int32_t digit = glv_digit(half, rows - 1u, rows, carry);
    if (__builtin_expect(digit != 0, 1)) {
      const AffineTablePoint point = glv_table_point<Retain>(table, rows, rows - 1u, digit, half.negative);
      add_affine_deferred_x(result, b, point.x, point.y);
    }
  } else
#else
  static_assert(!PeelX);
#endif
  if constexpr (DeferY) {
    if (!x_only) {
      result.y = field_sub(result.y, field_mul(b, result.zzz));
      field_normalize_weak(result.y);
    }
  }
  return result;
}

// Fold any 256-bit scalar into (mag < 2^255, negative) with (negative ? -mag : mag) == scalar (mod n).
MOM_NEXAPOW_ALWAYS_INLINE bool signed_reduce(const U256& scalar, U256& mag) {
  U256 reduced{};
  mag = np_sub_raw(scalar, kGroupOrder, reduced) ? scalar : reduced;
  if (mag.w[7] & 0x80000000u) {
    np_sub_raw(kGroupOrder, mag, reduced);
    mag = reduced;
    return true;
  }
  return false;
}

MOM_NEXAPOW_ALWAYS_INLINE int32_t signed_digit(const U256& mag, const uint32_t row, uint32_t& carry) {
  const uint32_t start = table_start(kSignedLargeTable, row);
  const uint32_t width = row + 1u == kSignedRows ? table_last_bits(kSignedLargeTable) : table_bits(kSignedLargeTable, row);
  const int32_t digit = static_cast<int32_t>(window_value(mag, start, width)) + static_cast<int32_t>(carry);
  if (row + 1u == kSignedRows) return digit;
  const int32_t range = 1 << width;
  carry = digit > (range >> 1) ? 1u : 0u;
  return carry ? digit - range : digit;
}

MOM_NEXAPOW_ALWAYS_INLINE AffineTablePoint signed_table_point(const AffineTablePoint* table, const uint32_t row,
                                                              const int32_t digit, const bool negative) {
  const uint64_t index = uint64_t{table_offset(kSignedLargeTable, row)} + (digit < 0 ? -digit : digit) - 1u;
  AffineTablePoint point = load_table_point(table, index);
  if ((digit < 0) != negative) {
    uint64_t borrow = 0;
    for (uint32_t i = 0; i != 8u; ++i) {
      const uint64_t difference = static_cast<uint64_t>(kFieldPrime.w[i]) - point.y.w[i] - borrow;
      point.y.w[i] = static_cast<uint32_t>(difference);
      borrow = (difference >> 32) & 1u;
    }
  }
  return point;
}

// Accumulate fixed-base signed-digit windows for kSignedLargeTable (11 rows, 3.50 GiB, 20 additions per nonce).
template <bool SplitY = false, bool DeferY = false, bool PeelX = false>
MOM_NEXAPOW_ALWAYS_INLINE CurvePoint multiply_signed(const U256& scalar, const AffineTablePoint* table,
                                                     const bool x_only = false) {
#if defined(MOM_NEXAPOW_SYCL_NATIVE_FIELD)
  static_assert(!PeelX || DeferY);
#else
  static_assert(!PeelX);
#endif
  U256 mag{};
  const bool negative = signed_reduce(scalar, mag);
  uint32_t carry = 0;
  const int32_t first_digit = signed_digit(mag, 0u, carry);
  const int32_t second_digit = signed_digit(mag, 1u, carry);
  CurvePoint result;
  Field b = field_zero();
  if (__builtin_expect(first_digit && second_digit, 1)) {
    const AffineTablePoint first = signed_table_point(table, 0u, first_digit, negative);
    const AffineTablePoint second = signed_table_point(table, 1u, second_digit, negative);
    result = add_affine_pair<DeferY>(first.x, first.y, second.x, second.y);
    if constexpr (DeferY) b = field_from_u256(first.y);
  } else {
    result = infinity();
    if (first_digit) {
      const AffineTablePoint point = signed_table_point(table, 0u, first_digit, negative);
      result = add_affine<SplitY>(result, point.x, point.y);
    }
    if (second_digit) {
      const AffineTablePoint point = signed_table_point(table, 1u, second_digit, negative);
      result = add_affine<SplitY>(result, point.x, point.y);
    }
  }
  constexpr uint32_t last = kSignedRows - 1u;
  constexpr uint32_t rows = PeelX ? last : kSignedRows;
#if defined(__SYCL_DEVICE_ONLY__) && !defined(MOM_SYCL_PORTABLE_OPENCL)
#pragma unroll 1
#endif
  for (uint32_t row = 2u; row != rows; ++row) {
    const int32_t digit = signed_digit(mag, row, carry);
    if (__builtin_expect(digit != 0, 1)) {
      const AffineTablePoint point = signed_table_point(table, row, digit, negative);
      const bool with_y = PeelX || !x_only || row + 1u != kSignedRows;
      if constexpr (DeferY) add_affine_deferred(result, b, point.x, point.y, with_y);
      else result = add_affine<SplitY>(result, point.x, point.y, with_y);
    }
  }
#if defined(MOM_NEXAPOW_SYCL_NATIVE_FIELD)
  if constexpr (PeelX) {
    const int32_t digit = signed_digit(mag, last, carry);
    if (__builtin_expect(digit != 0, 1)) {
      const AffineTablePoint point = signed_table_point(table, last, digit, negative);
      add_affine_deferred_x(result, b, point.x, point.y);
    }
  } else
#endif
  if constexpr (DeferY) {
    if (!x_only) {
      result.y = field_sub(result.y, field_mul(b, result.zzz));
      field_normalize_weak(result.y);
    }
  }
  return result;
}

// The multiplication of a curve kernel compiled for its layout kind.
template <uint32_t GlvRows, bool SplitY, bool DeferY, bool PeelX = false>
MOM_NEXAPOW_ALWAYS_INLINE CurvePoint multiply_curve(const U256& scalar, const AffineTablePoint* table,
                                                    const TableLayout layout, const bool x_only = false) {
  if constexpr (GlvRows == kSignedRows) {
    return multiply_signed<SplitY, DeferY, PeelX>(scalar, table, x_only);
  } else if constexpr (GlvRows) {
    static_assert(!PeelX || GlvRows == kGlv6Rows);
    return multiply_glv<SplitY, DeferY, PeelX, GlvRows == kGlv6Rows>(scalar, table, x_only, GlvRows);
  } else {
    return multiply<SplitY, DeferY, PeelX>(scalar, table, layout, x_only);
  }
}

// The ordinary schedules use the five-row GLV kernel, the eleven-row signed-digit kernel, or an unsigned table.
template <class Launch> inline void with_layout_kind(const TableLayout layout, Launch&& launch) {
  if (layout.glv) launch(std::integral_constant<uint32_t, kGlvRows>{});
  else if (layout.signed_digits) launch(std::integral_constant<uint32_t, kSignedRows>{});
  else launch(std::integral_constant<uint32_t, 0>{});
}

// The multiplication of the table's layout, for the kernels that are not compiled per layout.
inline CurvePoint multiply_layout(const U256& scalar, const AffineTablePoint* table, const TableLayout layout) {
  if (layout.glv) return multiply_glv(scalar, table, false, layout.total_rows);
  if (layout.signed_digits) return multiply_signed(scalar, table);
  return multiply(scalar, table, layout);
}

// A form of the multiplication that the curve kernels take, for the table check: 0 the full point, 1 the full point
// of the deferred-y form (only on backends that compile deferred-y curve kernels; Intel never uses DeferY and Windows
// Arc IGC miscompiles that unused instantiation), 2 (or 1 without deferred-y) the x-only nonce point (its x, y left
// zero), and (on DPC++ CUDA where enabled) 3 the peeled deferred-y x-only nonce point.
inline AffineTablePoint multiply_form(const U256& scalar, const AffineTablePoint* table, const TableLayout layout,
                                      const uint32_t form) {
  const auto run = [&](const auto deferred, const bool x_only) {
    if (layout.glv) return multiply_glv<false, decltype(deferred)::value>(scalar, table, x_only, layout.total_rows);
    if (layout.signed_digits) return multiply_signed<false, decltype(deferred)::value>(scalar, table, x_only);
    return multiply<false, decltype(deferred)::value>(scalar, table, layout, x_only);
  };
  // Share one non-deferred evaluation between form 0 and the x-only form, and one field_inverse across all forms
  // so cold SSCP JIT (Windows HIP MultiplyCheckKernel) does not inline nine curve multiplications and three inversions.
#if (defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)) || defined(MOM_SYCL_ADAPTIVECPP_CUDA) || \
    defined(MOM_SYCL_HAS_CUDA)
  constexpr uint32_t full_forms = 2u;
  CurvePoint point = form == 1u ? run(std::true_type{}, false) : run(std::false_type{}, form >= full_forms);
#else
  constexpr uint32_t full_forms = 1u;
  CurvePoint point = run(std::false_type{}, form >= full_forms);
#endif
#if defined(MOM_NEXAPOW_SYCL_NATIVE_FIELD)
  if (form == 3u)
    point = layout.glv             ? multiply_curve<kGlv6Rows, false, true, true>(scalar, table, layout, true)
            : layout.signed_digits ? multiply_signed<false, true, true>(scalar, table, true)
                                   : multiply<false, true, true>(scalar, table, layout, true);
#endif
  const bool full = form < full_forms;
  const Field inverse = field_inverse(full ? field_mul(point.zz, point.zzz) : point.zz);
  if (!full) return {field_to_u256(field_mul(point.x, inverse)), U256{}};
  return {field_to_u256(field_mul(point.x, field_mul(point.zzz, inverse))),
          field_to_u256(field_mul(point.y, field_mul(point.zz, inverse)))};
}

// Store a staged curve point and expose its Z factor for batch inversion.
MOM_NEXAPOW_ALWAYS_INLINE Field store_curve(const CurvePoint& point, const uint32_t index, const PointPlanes& output) {
  if (point.infinity) {
    MOM_NEXAPOW_PLANE_SET(output.x, index, field_zero());
    MOM_NEXAPOW_PLANE_SET(output.y, index, field_zero());
    MOM_NEXAPOW_PLANE_SET(output.z, index, field_zero());
    return field_zero();
  }
  const Field z = field_mul(point.zz, point.zzz);
  MOM_NEXAPOW_PLANE_SET(output.x, index, field_mul(point.x, point.zzz));
  MOM_NEXAPOW_PLANE_SET(output.y, index, field_mul(point.y, point.zz));
  MOM_NEXAPOW_PLANE_SET(output.z, index, z);
  return z;
}

// Store a staged point of which only x is needed, as it is; its Z factor for batch inversion is ZZ itself.
MOM_NEXAPOW_ALWAYS_INLINE Field store_curve_x(const CurvePoint& point, const uint32_t index,
                                              const PointPlanes& output) {
  const Field zz = point.infinity ? field_zero() : point.zz;
  MOM_NEXAPOW_PLANE_SET(output.x, index, point.infinity ? field_zero() : point.x);
  MOM_NEXAPOW_PLANE_SET(output.z, index, zz);
  return zz;
}

// The NVPTX backend keeps tree_down out of line, and the finish kernel then stores its live state on the stack
// around the call and reloads it (20 64-bit stores, 17 loads per work-item); the tree walks are inlined there.
#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
#define MOM_NEXAPOW_TREE_INLINE MOM_NEXAPOW_ALWAYS_INLINE
#else
#define MOM_NEXAPOW_TREE_INLINE inline
#endif
// Build the local product tree for batch inversion; all work-items participate in its barriers.
MOM_NEXAPOW_TREE_INLINE void tree_up(const sycl::nd_item<1>& item, const sycl::local_accessor<Field, 1>& tree) {
  const uint32_t lane = item.get_local_linear_id();
  for (uint32_t nodes = kWorkGroup / 2u; nodes; nodes >>= 1u) {
    if (lane < nodes) {
      const uint32_t node = nodes + lane;
      tree[node] = field_mul(tree[2u * node], tree[2u * node + 1u]);
    }
#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
    if (!field_uses_8x32() || nodes >= 64u) item.barrier(sycl::access::fence_space::local_space);
    else sycl::group_barrier(item.get_sub_group());
#else
    item.barrier(sycl::access::fence_space::local_space);
#endif
  }
}

// Publish the root inversion before descending the local product tree.
MOM_NEXAPOW_TREE_INLINE void tree_root_barrier(const sycl::nd_item<1>& item) {
#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
  if (field_uses_8x32()) sycl::group_barrier(item.get_sub_group());
  else
#endif
    item.barrier(sycl::access::fence_space::local_space);
}

// Each child multiplies its own product by the parent inverse, producing its sibling's inverse.
// Leave the siblings swapped until read so every lane overwrites only its own input, without a
// read/write race or an extra barrier. The root alone is unswapped.
MOM_NEXAPOW_TREE_INLINE void tree_down(const sycl::nd_item<1>& item, const sycl::local_accessor<Field, 1>& tree) {
  const uint32_t lane = item.get_local_linear_id();
  for (uint32_t nodes = 2u; nodes <= kWorkGroup; nodes <<= 1u) {
    if (lane < nodes) {
      const uint32_t node = nodes + lane;
      const uint32_t parent = nodes == 2u ? 1u : ((node >> 1u) ^ 1u);
      tree[node] = field_mul(tree[parent], tree[node]);
    }
#if defined(MOM_NEXAPOW_USE_NATIVE_FIELD) || defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
    if (!field_uses_8x32() || nodes >= 32u) item.barrier(sycl::access::fence_space::local_space);
    else sycl::group_barrier(item.get_sub_group());
#else
    item.barrier(sycl::access::fence_space::local_space);
#endif
  }
}
#undef MOM_NEXAPOW_TREE_INLINE

// The curve kernels are functors so that NVPTX can carry .minnctapersm: the driver JIT that turns the DPC++ PTX into
// SASS takes no program build options (a --maxrregcount there changes nothing), and on its own it gives these kernels
// 120 registers, 16 warps per SM, where the random table loads were the top stall. Ten 64-wide public-key groups and
// five 128-wide nonce groups per SM (20 warps) fit 96 and 94 registers without spilling; 24 warps spill and lose.
// Six signed rows need 16 warps per SM to avoid spills in both curve kernels.
#ifdef MOM_NEXAPOW_USE_NATIVE_FIELD
#define MOM_NEXAPOW_PUBLIC_OCCUPANCY [[intel::min_work_groups_per_cu(GlvRows == kGlv6Rows ? 8 : 10)]]
#define MOM_NEXAPOW_NONCE_OCCUPANCY  [[intel::min_work_groups_per_cu(GlvRows == kGlv6Rows ? 4 : 5)]]
#else
#define MOM_NEXAPOW_PUBLIC_OCCUPANCY
#define MOM_NEXAPOW_NONCE_OCCUPANCY
#endif
template <bool DeferY, uint32_t GlvRows> struct PublicCurveFunctor {
  uint32_t count;
  const U256* private_keys;
  const AffineTablePoint* table;
  TableLayout layout;
  PointPlanes public_points;
  [[sycl::reqd_work_group_size(kPublicCurveWorkGroup)]] MOM_NEXAPOW_PUBLIC_OCCUPANCY MOM_SYCL_KERNEL_ARGS_RESTRICT void
  operator()(sycl::nd_item<1> item) const {
    const uint32_t ordinal = item.get_global_linear_id();
    if (ordinal < count)
      store_curve(multiply_curve<GlvRows, false, DeferY>(private_keys[ordinal], table, layout), ordinal, public_points);
  }
};
template <bool SplitY, bool DeferY, uint32_t GlvRows, bool PeelX = false> struct NonceCurveFunctor {
  uint32_t count;
  const U256* nonce_keys;
  const uint32_t* valid;
  const AffineTablePoint* table;
  TableLayout layout;
  PointPlanes nonce_points;
  [[sycl::reqd_work_group_size(kNonceCurveWorkGroup)]] MOM_NEXAPOW_NONCE_OCCUPANCY MOM_SYCL_KERNEL_ARGS_RESTRICT void
  operator()(sycl::nd_item<1> item) const {
    const uint32_t ordinal = item.get_global_linear_id();
    if (ordinal < count && valid[ordinal])
      store_curve_x(multiply_curve<GlvRows, SplitY, DeferY, PeelX>(nonce_keys[ordinal], table, layout, true), ordinal,
                    nonce_points);
  }
};
// One launch of the overlapped schedule (nexapow_overlap_slices): its even work-groups run both curve stages of one
// slice of the batch and its odd ones the hash stage of the next slice, so ready hash waves take the issue slots that
// gather-stalled curve waves leave idle. An empty range idles its role. The hash is the fused one with plain
// additions, as on HIP, where the schedule is taken by default.
template <bool DeferY, uint32_t GlvRows> struct OverlapFunctor {
  uint32_t curve_begin, curve_end, hash_begin, hash_end;
  HeaderContext context;
  uint64_t first_nonce;
  U256* private_keys;
  U256* nonce_keys;
  U256* h1;
  uint32_t* valid;
  const AffineTablePoint* table;
  TableLayout layout;
  PointPlanes public_points, nonce_points;
  [[sycl::reqd_work_group_size(kWorkGroup)]] MOM_SYCL_KERNEL_ARGS_RESTRICT void
  operator()(sycl::nd_item<1> item) const {
    const uint32_t group = static_cast<uint32_t>(item.get_group_linear_id());
    const uint32_t offset = (group >> 1u) * kWorkGroup + static_cast<uint32_t>(item.get_local_linear_id());
    if (group & 1u) {
      const uint32_t ordinal = hash_begin + offset;
      if (ordinal >= hash_end) return;
      U256 h1_value{};
      const U256 private_key = hash_work(context, first_nonce + ordinal, h1_value);
      const U256 nonce_key = np_rfc6979(h1_value, private_key);
      private_keys[ordinal] = private_key;
      nonce_keys[ordinal] = nonce_key;
      h1[ordinal] = h1_value;
      valid[ordinal] = np_valid_scalar(private_key) && np_valid_scalar(nonce_key);
      return;
    }
    const uint32_t ordinal = curve_begin + offset;
    if (ordinal >= curve_end) return;
    store_curve(multiply_curve<GlvRows, false, DeferY>(private_keys[ordinal], table, layout), ordinal, public_points);
    if (valid[ordinal])
      store_curve_x(multiply_curve<GlvRows, false, DeferY>(nonce_keys[ordinal], table, layout, true), ordinal, nonce_points);
  }
};
#undef MOM_NEXAPOW_PUBLIC_OCCUPANCY
#undef MOM_NEXAPOW_NONCE_OCCUPANCY
#undef MOM_NEXAPOW_USE_NATIVE_FIELD
#undef MOM_NEXAPOW_ACPP_PTX_FIELD
#undef MOM_NEXAPOW_FIELD_INLINE
#undef MOM_NEXAPOW_ALWAYS_INLINE
class ShiftedTableKernel;
class LargeTableKernel;
class TableCheckKernel;
class MultiplyCheckKernel;
class HashKernel;
template <class Ops> class InitialHashKernel;
template <class Ops> class Rfc6979Kernel;
class ProductsKernel;
class ChainProductsKernel;
class BlockInverseKernel;
class ChainInverseKernel;
class FinishKernel;
class FinishChainKernel;
class ResidueKernel;

} // namespace sycl_pipeline

// kL2Table replaces the capacity-selected table on Ada (SM 8.9) with a 32 MiB or larger L2 (rates in nexapow.cpp's
// notes): with the 7 GiB table an RTX 4070, at 2.74x the SM count x clock of an RTX 3060, takes about the same
// public/nonce time per 2^22 nonces (22.1/20.4 against 23.0/24.0 ms), so 18 additions from L2 beat 11 or 12 gathered
// ones. Not elsewhere: SM 8.6 lost 21% (RTX 3070, 4 MiB L2), and SM 12.0's curve kernels follow the field, so the RTX
// 5060 Ti's 32 MiB L2 would only pay the additions. Measured on Linux with the DPC++ CUDA worker (MOM_SYCL_HAS_CUDA);
// its Windows build shares the choice, AdaptiveCpp's CUDA worker and the other backends keep the capacity table.
constexpr int kL2TableSm = 89;
constexpr uint64_t kL2TableMinCache = uint64_t{32} << 20;
// The table was measured at 11/16 of the cache, which the staged planes pass through as well. A larger share (Ada's
// 24 MiB parts would run at 92%) needs its own measurement before the layout grows or the floor drops.
static_assert(sycl_pipeline::table_points(sycl_pipeline::kL2Table) <=
              kL2TableMinCache / 16u * 11u / sizeof(sycl_pipeline::AffineTablePoint));
// kMixedTable is the class's first choice (ensure()): four DRAM gathers save three of the 17 additions, and its L2 rows
// take less of the cache than kL2Table.

enum class NexaL2Table { None, Mixed, Glv6Hot12 };

struct NexaL2Choice {
  NexaL2Table table = NexaL2Table::None;
  bool mixed_fallback = false;
};

// On the DPC++ CUDA worker, use six signed rows only when the large table would crowd out the batch.
// The three hot rows take at most half of L2. With cold evict-first and hot evict-last, RTX 4060 Ti 8 GB
// at 160 W went from 73.99 MH/s (mixed) to 81.32 MH/s (+9.92% / +9.88%, ABBA / BAAB).
inline NexaL2Choice nexapow_l2_table_class([[maybe_unused]] const sycl::device& device,
                                           [[maybe_unused]] const uint64_t memory,
                                           [[maybe_unused]] const uint64_t headroom,
                                           [[maybe_unused]] const bool automatic) {
#if defined(MOM_SYCL_HAS_CUDA)
  const int sm = mom::nvidia::compute_capability(device);
  bool hot_eligible = false;
#if defined(MOM_NEXAPOW_SYCL_NATIVE_FIELD) && !defined(MOM_NEXAPOW_FORCE_PORTABLE)
  using namespace sycl_pipeline;
  // Budget 5.68 GiB (rounded up to MiB) for the 5420 MiB allocation, plus the batch and both seed tables.
  constexpr uint64_t hot_budget = uint64_t{5817} << 20;
  static_assert(uint64_t{table_points(kGlv6Hot12)} * sizeof(AffineTablePoint) <= hot_budget);
  constexpr uint64_t large_bytes = uint64_t{table_points(kLargeTable)} * sizeof(AffineTablePoint);
  const uint64_t reserve = headroom + 8u * kCompactPoints * sizeof(AffineTablePoint);
  if (automatic && sm >= 80 && mom_is_cuda(device) && memory >= hot_budget + reserve) {
    const uint64_t free = mom::nvidia::free_memory(device);
    hot_eligible = free && free < large_bytes + reserve && free >= hot_budget + reserve;
  }
#endif
  if (!hot_eligible && sm != kL2TableSm) return {};
  try {
    const uint64_t cache = device.get_info<sycl::info::device::global_mem_cache_size>();
    const bool ada_mixed = sm == kL2TableSm && cache >= kL2TableMinCache;
    if (hot_eligible && cache >= (uint64_t{24} << 20)) return {NexaL2Table::Glv6Hot12, ada_mixed};
    if (ada_mixed) return {NexaL2Table::Mixed, false};
  } catch (const sycl::exception&) {
    // Missing cache data cannot admit the hinted or mixed L2 table.
  }
#endif
  return {};
}

// Whether the split hash kernels add on the multiply-add pipe (mom_sha256::MultiplyAddOps). Their SHA-256 runs at the
// integer ALU pipe's limit (SHF/LOP3/IADD3 are 91% of the instructions) while IMAD idles. Measured on Linux at the
// hosts' power limits, ABBA then BAAB, hash stage and rate: RTX 2060 SUPER (SM 7.5, AdaptiveCpp worker, 125 W)
// 7.61 -> 6.90 ms per 2^20, 39.93 -> 40.57 MH/s (+1.6%); RTX 3060 (SM 8.6, DPC++ worker, 150 W) 31.77 -> 29.14 ms per
// 2^22, 47.34 -> 47.95 MH/s (+1.3%). Moving one rotation of each Sigma1 and sigma0 onto IMAD.WIDE as well lost on both
// (-1.3%, -0.4%). RTX 5060 Ti (SM 12.0, DPC++, 150 W): 86.24 -> 83.14 MH/s (-3.6%). MOM_NEXAPOW_SHA_MULTIPLY_ADD=1 or 0
// forces the choice on any device.
inline bool nexapow_sha_multiply_add_class([[maybe_unused]] const sycl::device& device) {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) || defined(MOM_SYCL_HAS_CUDA)
  if (mom_is_cuda(device)) {
    const int sm = mom::nvidia::compute_capability(device);
    return sm == 75 || sm == 86;
  }
#endif
  return false;
}

// Whether the nonce curve kernel takes the split addition (mom::nvidia::nexapow_split_nonce_addition). Only the
// AdaptiveCpp CUDA worker, where it was measured, compiles that kernel.
inline bool nexapow_split_nonce_addition_class([[maybe_unused]] const sycl::device& device) {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
  if (mom_is_cuda(device)) return mom::nvidia::nexapow_split_nonce_addition(mom::nvidia::compute_capability(device));
#endif
  return false;
}

// The curve kernels that have a deferred-y form (multiply<SplitY, true>, add_affine_deferred()): one multiplication
// fewer per addition, 646 -> 583 wide multiply-adds per addition in the SM 8.6/8.9 public-key loop. The NVIDIA workers
// compile it for the public-key kernel only: their nonce kernel spills with it (29 STL / 21 LDL at 96 registers).
// HIP takes it on both curves, in the staged and the overlapped kernels. On the RTX 5060 Ti (SM 12.0, DPC++ worker,
// 150 W) the public-key stage ran slower with it (27.2 -> 28.1 ms per 2^23, -0.6 % in both halves of an ABBA/BAAB),
// so NVIDIA keeps the plain form by default except on mom::nvidia::prefers_nexapow_deferred_y SMs.
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
#define MOM_NEXAPOW_DEFER_PUBLIC
#define MOM_NEXAPOW_DEFER_NONCE
#elif defined(MOM_SYCL_ADAPTIVECPP_CUDA) || defined(MOM_SYCL_HAS_CUDA)
#define MOM_NEXAPOW_DEFER_PUBLIC
#endif

// Whether the curve kernels take their deferred-y form by default: mom::amd::prefers_nexapow_deferred_y targets and
// mom::nvidia::prefers_nexapow_deferred_y SMs. MOM_NEXAPOW_DEFER_Y=1 or 0 forces the choice wherever the form is
// compiled. Failed queries keep the plain form.
inline bool nexapow_defer_y_class([[maybe_unused]] sycl::queue& queue) {
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) || defined(MOM_SYCL_HAS_CUDA)
  const sycl::device device = queue.get_device();
  if (mom_is_cuda(device)) return mom::nvidia::prefers_nexapow_deferred_y(mom::nvidia::compute_capability(device));
#endif
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
  return mom::hip_tuning_enabled(queue, [&] { return mom_is_hip(queue.get_device()); },
                                 mom::amd::prefers_nexapow_deferred_y);
#endif
  return false;
}

// kCacheTable replaces the large table on cards with 32 MiB of Infinity Cache. There the large table's curve kernels
// run at the card's random-read rate (RX 9060 XT: 22 gathers per nonce at 1.13 G/s against 1.25 G/s random 64-byte
// reads), so three DRAM rows traded for four cache-resident ones put them back on the VALU limit despite the extra
// addition: 36.50 -> 37.87 MH/s (+3.7%). Larger caches already keep enough of the large table's gathers, and the
// extra addition loses: RX 7900 XT (80 MiB) -6.0%, RX 9070 XT (64 MiB) -3.9%. Its 8 GiB need an 11 GiB card, as the
// 7 GiB large table needs 10.
constexpr uint64_t kCacheTableMinMemory = uint64_t{11} << 30;
// The glv table's 8.28 GiB and the batch buffers: the same 11 GiB card class.
constexpr uint64_t kGlvTableMinMemory = uint64_t{11} << 30;

// Whether the glv table is the default on the device: mom::amd::prefers_nexapow_glv targets,
// mom::nvidia::prefers_nexapow_glv SMs, and Battlemage, the ones measured; other devices keep their table until an
// A/B shows the gain. Failed queries keep the current table.
inline bool nexapow_glv_class([[maybe_unused]] sycl::queue& queue) {
  const sycl::device device = queue.get_device();
  if (mom_is_bmg(device)) return true;
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) || defined(MOM_SYCL_HAS_CUDA)
  if (mom_is_cuda(device)) return mom::nvidia::prefers_nexapow_glv(mom::nvidia::compute_capability(device));
#endif
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
  return mom::hip_tuning_enabled(queue, [&] { return mom_is_hip(device); }, mom::amd::prefers_nexapow_glv);
#endif
  return false;
}

// Whether the non-GLV staged nonce curve kernel takes the peeled deferred-y form
// (mom::nvidia::prefers_nexapow_peeled_nonce, DPC++ CUDA worker only).
inline bool nexapow_peeled_nonce_enabled([[maybe_unused]] const sycl::device& device) {
#if defined(MOM_SYCL_HAS_CUDA)
  if (mom_is_cuda(device))
    return mom_env_flag("MOM_NEXAPOW_NONCE_PEEL")
        .value_or(mom::nvidia::prefers_nexapow_peeled_nonce(mom::nvidia::compute_capability(device)));
#endif
  return false;
}

// Whether the device is in kCacheTable's class. Non-HIP devices and failed queries keep the capacity table.
inline bool nexapow_cache_table_class([[maybe_unused]] sycl::queue& queue) {
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
  return mom::hip_tuning_enabled(queue, [&] { return mom_is_hip(queue.get_device()); },
                                 mom::amd::has_32mib_infinity_cache);
#endif
  return false;
}

// Slices of the overlapped schedule (OverlapFunctor) on the device: eight on
// mom::amd::prefers_nexapow_hash_curve_overlap targets (four gave +5.2 % against eight's +6.5 % on the RX 9070 XT),
// else 0, the staged kernels, as when the query fails.
inline uint32_t nexapow_overlap_slices([[maybe_unused]] sycl::queue& queue) {
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
  return mom::hip_tuning_enabled(queue, [&] { return mom_is_hip(queue.get_device()); },
                                 mom::amd::prefers_nexapow_hash_curve_overlap)
             ? 8u
             : 0u;
#endif
  return 0u;
}

// Whether a card below the 10 GiB class takes the large table by default where it fits (ensure(), table_headroom()).
inline bool nexapow_tight_large_table_class([[maybe_unused]] const sycl::device& device) {
#if defined(__linux__)
  return mom_is_cuda(device);
#else
  return false;
#endif
}

class NexaPowSyclSearch {
  using Affine = sycl_pipeline::AffineTablePoint;
  using Field = sycl_pipeline::Field;
  using Planes = sycl_pipeline::PointPlanes;
  using SearchResult = sycl_pipeline::SearchResult;

  sycl_pipeline::TableLayout layout_ = sycl_pipeline::kSmallTable;
  Affine* table_ = nullptr;
  U256 *private_keys_ = nullptr, *nonce_keys_ = nullptr, *h1_ = nullptr;
  uint32_t* valid_ = nullptr;
  Planes public_{}, nonce_{};
  Field *products_ = nullptr, *inverses_ = nullptr, *chain_ = nullptr;
  uint8_t* target_ = nullptr;
  SearchResult* result_ = nullptr;
  uint32_t capacity_ = 0;
  bool checked_ = false, enabled_ = false;
  bool sha_multiply_add_ = false;  // the hash kernels' additions (nexapow_sha_multiply_add_class), latched by ensure()
  bool split_nonce_addition_ = false;  // nexapow_split_nonce_addition_class, latched by ensure()
  bool defer_y_ = false;               // nexapow_defer_y_class or MOM_NEXAPOW_DEFER_Y, latched by ensure()
  bool nonce_peel_ = false;            // DPC++ CUDA staged nonce only, latched after layout fallback
  uint32_t overlap_slices_ = 0;        // nexapow_overlap_slices or MOM_NEXAPOW_OVERLAP, latched by ensure()
  std::string error_;

  // Release one owned USM allocation and optionally retain its first cleanup exception.
  template <typename T> static void release_one(T*& pointer, sycl::queue& queue, const bool checked = false) {
    if (!pointer) return;
    // A throwing free may already have retired it; never retry the same pointer.
    T* allocation = pointer;
    pointer = nullptr;
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
    if (mom_hip_free_split(allocation)) return;
#elif !defined(MOM_SYCL_ADAPTIVECPP)
    if (mom_intel_free_uncompressed(allocation)) return;
#endif
    try {
      sycl::free(allocation, queue);
    } catch (...) {
      if (checked) throw;
    }
  }

  template <typename... Ptrs> static void release_all(sycl::queue& queue, Ptrs&... ptrs) noexcept {
    (release_one(ptrs, queue), ...);
  }

  // Release per-batch staged scratch after the caller drains work; retain the reusable generator table.
  void release_buffers(sycl::queue& queue) noexcept {
    release_all(queue, result_, target_, chain_, inverses_, products_, nonce_.z, nonce_.x, public_.z, public_.y,
                public_.x, valid_, h1_, nonce_keys_, private_keys_);
    capacity_ = 0;
  }

  // Grow the staged nonce scratch as one allocation group and unwind incomplete setup.
  void allocate_buffers(sycl::queue& queue, const uint32_t count, const bool chains) {
    if (count <= capacity_ && result_) return;
    release_buffers(queue);
    const size_t blocks = (static_cast<size_t>(count) + sycl_pipeline::kWorkGroup - 1u) / sycl_pipeline::kWorkGroup;
    const auto alloc = [&](auto*& dst, const size_t n) {
      using Elem = std::remove_pointer_t<std::remove_reference_t<decltype(dst)>>;
      dst = sycl::malloc_device<Elem>(n, queue);
      if (!dst) throw std::string("NexaPoW staged SYCL buffer allocation failed");
    };
    try {
      alloc(private_keys_, count);
      alloc(nonce_keys_, count);
      alloc(h1_, count);
      alloc(valid_, count);
      alloc(public_.x, count);
      alloc(public_.y, count);
      alloc(public_.z, count);
      alloc(nonce_.x, count);
      alloc(nonce_.z, count);
      alloc(products_, blocks);
      alloc(inverses_, blocks);
      // Whole chains: `blocks` chains of kWorkGroup nonces cover the padded batch.
      if (chains) alloc(chain_, blocks * sycl_pipeline::kWorkGroup);
      alloc(target_, 32);
      alloc(result_, 1);
    } catch (...) {
      release_buffers(queue);
      throw;
    }
    capacity_ = count;
  }

  // Device memory a large table below the 10 GiB class must leave free: allocate_buffers() for `count` nonces (292 B
  // each, 0.29 GiB at the 2^20 nonces of 5-10 GiB CUDA cards) plus slack for runtime allocations such as kernel local
  // memory. An RTX 2060 SUPER 8 GB passed a 512 MiB probe beside the table and then held 7572 MiB in use at 2^20.
  static uint64_t table_headroom(const uint32_t count) {
    const uint64_t blocks = (uint64_t{count} + sycl_pipeline::kWorkGroup - 1u) / sycl_pipeline::kWorkGroup;
    const uint64_t padded = blocks * sycl_pipeline::kWorkGroup;
    return uint64_t{count} * (3 * sizeof(U256) + sizeof(uint32_t) + 5 * sizeof(Field)) +
           (2 * blocks + padded) * sizeof(Field) + (uint64_t{256} << 20);
  }

  // Build the selected fixed-base generator table, then normalize its points with batched inversion.
  // headroom: bytes that must still be allocatable beside the table (one probe allocation, freed again), so a large
  // table below its card class leaves room for the staged batch buffers instead of failing at the first search.
  bool setup_tables(sycl::queue& queue, const sycl_pipeline::TableLayout layout, std::string& failure,
                    const uint64_t headroom = 0) {
    Affine* compact = nullptr;
    Affine* shifted = nullptr;
    try {
      compact = sycl::malloc_device<Affine>(sycl_pipeline::kCompactPoints, queue);
      shifted = sycl::malloc_device<Affine>(7u * sycl_pipeline::kCompactPoints, queue);
      if (!compact || !shifted) throw std::string("NexaPoW staged SYCL seed-table allocation failed");
      const size_t points = sycl_pipeline::table_points(layout);
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
      // Null keeps the ordinary single allocation (Linux, a table below 4 GiB, or a failed range mapping).
      if (points >= MOM_HIP_SPLIT_MIN_BYTES / sizeof(Affine))
        table_ = static_cast<Affine*>(mom_hip_alloc_split(queue, points * sizeof(Affine)));
#elif !defined(MOM_SYCL_ADAPTIVECPP)
      table_ = static_cast<Affine*>(mom_intel_alloc_uncompressed(queue, points * sizeof(Affine)));
#endif
      if (!table_) table_ = sycl::malloc_device<Affine>(points, queue);
      if (!table_) throw std::string("NexaPoW staged SYCL table allocation failed");
      if (headroom) {
        uint8_t* probe = sycl::malloc_device<uint8_t>(headroom, queue);
        if (!probe) throw std::string("NexaPoW staged SYCL table headroom allocation failed");
        release_one(probe, queue);
      }
    } catch (...) {
      // Allocation-only absence is recoverable: no table commands have been submitted yet.
      release_one(compact, queue);
      release_one(shifted, queue);
      release_one(table_, queue);
      // AdaptiveCpp also records the failed allocation as an asynchronous error, which the fallback table's first wait
      // would raise: RTX 2060 SUPER 8 GB hosts whose large-table headroom probe failed lost every search that way.
      mom_clear_async_errors();
      failure = "NexaPoW staged SYCL table allocation failed";
      return false;
    }
    // The readback destination must outlive the catch-path queue drain.
    Affine check{};
    try {
      queue.memcpy(compact, np_generator_table(), sizeof(GeneratorTable));
      queue.submit([&](sycl::handler& handler) {
        handler.parallel_for<sycl_pipeline::ShiftedTableKernel>(sycl::range<1>(7u * sycl_pipeline::kCompactPoints),
                                                                [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const uint32_t ordinal = id[0], bank = ordinal / sycl_pipeline::kCompactPoints;
          const uint32_t within = ordinal % sycl_pipeline::kCompactPoints;
          const uint32_t row = within / 255u, digit = within % 255u + 1u;
          const uint32_t shift = bank + 1u, low = (digit << shift) & 255u;
          const uint32_t high = digit >> (8u - shift);
          sycl_pipeline::CurvePoint sum = sycl_pipeline::infinity();
          if (low)
            sum = sycl_pipeline::add_affine(sum, compact[row * 255u + low - 1u].x, compact[row * 255u + low - 1u].y);
          if (high && row + 1u != 32u)
            sum = sycl_pipeline::add_affine(sum, compact[(row + 1u) * 255u + high - 1u].x,
                                            compact[(row + 1u) * 255u + high - 1u].y);
          shifted[ordinal] = high && row + 1u == 32u ? Affine{} : sycl_pipeline::affine(sum);
        });
      });
      for (uint32_t window = 0; window != layout.total_rows; ++window) {
        const uint32_t entries = sycl_pipeline::table_row_entries(layout, window);
        Affine* output = table_ + sycl_pipeline::table_offset(layout, window);
        queue.submit([&](sycl::handler& handler) {
          handler.parallel_for<sycl_pipeline::LargeTableKernel>(sycl::range<1>(entries),
                                                                [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
            const uint32_t ordinal = id[0];
            const uint32_t digit = ordinal + 1u;
            const uint32_t start = sycl_pipeline::table_start(layout, window);
            const uint32_t shift = start & 7u, row = start / 8u;
            const Affine* input = shift ? shifted + (shift - 1u) * sycl_pipeline::kCompactPoints : compact;
            sycl_pipeline::CurvePoint sum = sycl_pipeline::infinity();
            // Four bytes: a glv row's digits reach 41 * 2^19.
            for (uint32_t part = 0; part != 4u; ++part) {
              const uint32_t part_digit = (digit >> (8u * part)) & 255u;
              if (part_digit)
                sum = sycl_pipeline::add_affine(sum, input[(row + part) * 255u + part_digit - 1u].x,
                                                input[(row + part) * 255u + part_digit - 1u].y);
            }
            output[ordinal] = sycl_pipeline::affine(sum);
          });
        });
      }
      const U256 check_scalar{
          {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}};
      const Affine* table = table_;
      const sycl::event table_check = queue.submit([&](sycl::handler& handler) {
        handler.single_task<sycl_pipeline::TableCheckKernel>([=]() MOM_SYCL_KERNEL_ARGS_RESTRICT {
          shifted[0] = sycl_pipeline::affine(sycl_pipeline::multiply_layout(check_scalar, table, layout));
        });
      });
      // Do not submit the host copy behind the long table build: some runtimes busy-spin during
      // that submission. Finish the self-check with the shared low-CPU wait first.
      sycl_wait_and_throw(table_check, queue.get_device());
      sycl_wait_and_throw(queue.memcpy(&check, shifted, sizeof(check)), queue.get_device());
      const Point expected = np_affine(np_scalar_mul(check_scalar));
      release_one(compact, queue, true);
      release_one(shifted, queue, true);
      if (np_cmp(check.x, expected.x) || np_cmp(check.y, expected.y)) {
        // Completed, wrong arithmetic can try the smaller layout; a failed dispatch cannot.
        release_one(table_, queue, true);
        failure = "NexaPoW staged SYCL table self-check failed";
        return false;
      }
      return true;
    } catch (...) {
      // Earlier table commands can still own these pointers after a later submission fails.
      sycl_cleanup_noexcept("nexapow staged setup wait", [&] { queue.wait_and_throw(); });
      release_one(compact, queue);
      release_one(shifted, queue);
      release_one(table_, queue);
      throw;
    }
  }

  // Compare the staged multiplication of the active layout with the host's fixed-base reference for edge scalars,
  // in each form the curve kernels compile: the full point, the deferred-y point (where compiled), and the x of
  // the x-only nonce point.
  bool check_multiplications(sycl::queue& queue, const sycl_pipeline::TableLayout layout, std::string& failure) {
    const std::vector<U256> scalars = glv_check_scalars(0);
    const size_t count = scalars.size();
    U256* inputs = nullptr;
    Affine* outputs = nullptr;
#if defined(MOM_NEXAPOW_DEFER_PUBLIC) || defined(MOM_NEXAPOW_DEFER_NONCE)
    constexpr unsigned full_forms = 2u;
#else
    constexpr unsigned full_forms = 1u;
#endif
#if defined(MOM_NEXAPOW_SYCL_NATIVE_FIELD)
    const unsigned forms = layout.total_rows == sycl_pipeline::kGlvTable.total_rows ? 3u : 4u;
#else
    constexpr unsigned forms = full_forms + 1u;
#endif
    std::vector<Affine> results(forms * count);
    try {
      inputs = sycl::malloc_device<U256>(count, queue);
      outputs = sycl::malloc_device<Affine>(results.size(), queue);
      if (!inputs || !outputs) throw std::string("NexaPoW staged SYCL check allocation failed");
      queue.memcpy(inputs, scalars.data(), count * sizeof(U256));
      const Affine* table = table_;
      const sycl::event check = queue.submit([&](sycl::handler& handler) {
        handler.parallel_for<sycl_pipeline::MultiplyCheckKernel>(sycl::range<1>(results.size()),
                                                                 [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          outputs[id[0]] = sycl_pipeline::multiply_form(inputs[id[0] / forms], table, layout, id[0] % forms);
        });
      });
      sycl_wait_and_throw(check, queue.get_device());
      sycl_wait_and_throw(queue.memcpy(results.data(), outputs, results.size() * sizeof(Affine)), queue.get_device());
      release_one(inputs, queue, true);
      release_one(outputs, queue, true);
    } catch (...) {
      sycl_cleanup_noexcept("nexapow staged check wait", [&] { queue.wait_and_throw(); });
      release_one(inputs, queue);
      release_one(outputs, queue);
      throw;
    }
    for (size_t i = 0; i != count; ++i) {
      const Point expected = np_affine(np_generator_mul(scalars[i]));
      for (unsigned form = 0; form != forms; ++form) {
        const Affine& got = results[forms * i + form];
        if (np_cmp(got.x, expected.x) || (form < full_forms && np_cmp(got.y, expected.y))) {
          failure = "NexaPoW staged SYCL multiplication check failed";
          return false;
        }
      }
    }
    return true;
  }

public:
  bool defer_y() const { return defer_y_; }
  bool nonce_peel() const { return nonce_peel_; }

  // Row counts tell the layouts apart (two equal ones would not compile as case labels), and the first row's width
  // the two of twelve rows.
  const char* table_name() const {
    static_assert(sycl_pipeline::kCacheTable.total_rows == sycl_pipeline::kSmallTable.total_rows &&
                  sycl_pipeline::kCacheTable.wide_bits != sycl_pipeline::kSmallTable.wide_bits);
    switch (layout_.total_rows) {
    case sycl_pipeline::kGlvTable.total_rows: return "glv";
    case sycl_pipeline::kGlv6Hot12.total_rows: return "glv6-hot12";
    case sycl_pipeline::kMixedTable.total_rows: return "mixed";
    case sycl_pipeline::kL2Table.total_rows: return "l2";
    case sycl_pipeline::kLargeTable.total_rows: return layout_.signed_digits ? "signed-large" : "large";
    case sycl_pipeline::kSmallTable.total_rows:
    default: return layout_.wide_bits == sycl_pipeline::kCacheTable.wide_bits ? "cache" : "small";
    }
  }

  uint32_t table_points() const { return sycl_pipeline::table_points(layout_); }

  // Layouts by their whole shape: the cache and small tables share a row count, as do large and signed-large.
  static constexpr bool same_layout(const sycl_pipeline::TableLayout a, const sycl_pipeline::TableLayout b) {
    return a.wide_bits == b.wide_bits && a.wide_rows == b.wide_rows && a.narrow_bits == b.narrow_bits &&
           a.total_rows == b.total_rows && a.glv == b.glv && a.signed_digits == b.signed_digits;
  }

  // Choose a capacity-compatible fixed-base table and initialize it before staged search.
  // count: the caller's batch size, which a large table below the 10 GiB class must leave room for.
  bool ensure(sycl::queue& queue, const sycl::device& device, const uint32_t count, std::string* reason = nullptr) {
    if (checked_) {
      if (reason) *reason = error_;
      return enabled_;
    }
    // MOM_NEXAPOW_MEMORY_MIB=n plans the table (and the batch, sycl/intensity.inc) for a card of n MiB.
    const uint64_t memory = mom_planned_memory(device, "MOM_NEXAPOW_MEMORY_MIB");
    // The 5-GiB card class as automatic admission applies it (pow_card_class_admits, sycl/pow-intensity.h), so every
    // card offered NexaPoW automatically takes this route.
    if (!pow_card_class_admits(memory, uint64_t{5} << 30)) {
      checked_ = true;
      error_ = "the staged SYCL table requires a 5 GiB card";
      if (reason) *reason = error_;
      return false;
    }

    // Linux Alchemist reaches only a few GiB of a table without a page walk, so the 7 GiB large table's gathers run at
    // the page-walk rate (0.79 G random 64-byte reads/s at 7 GiB against 4.05 at 2.2 GiB on the Arc A770) and the 2 GiB
    // small table is faster despite its extra row: A770 28.53 -> 32.32 MH/s. MOM_NEXAPOW_LARGE_TABLE=1 or 0 forces
    // the choice where memory allows. Ada (kL2TableSm) takes the mixed table instead, whose L2 rows replace most of
    // the DRAM gathers; MOM_NEXAPOW_L2_TABLE=1 or 0 forces Ada's choice on or off, and an explicit large/small request
    // also keeps it off. MOM_NEXAPOW_MIXED_TABLE=0 stays with the all-L2 table, which is also what a failed mixed
    // table (2 GiB more) falls back to, and =1 takes the mixed table on any card. Cards with 32 MiB of Infinity Cache
    // take the cache table in place of the large one; MOM_NEXAPOW_CACHE_TABLE=1 or 0 forces that choice where memory
    // allows, and an explicit large/small request keeps it off.
    sha_multiply_add_ = mom_env_flag("MOM_NEXAPOW_SHA_MULTIPLY_ADD").value_or(nexapow_sha_multiply_add_class(device));
    split_nonce_addition_ = nexapow_split_nonce_addition_class(device);
    const auto defer_request = mom_env_flag("MOM_NEXAPOW_DEFER_Y");
    defer_y_ = defer_request.value_or(nexapow_defer_y_class(queue));
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
    // MOM_NEXAPOW_OVERLAP=slices (1 to 64) takes the overlapped schedule on HIP, =0 the staged kernels.
    unsigned long slices = 0;
    overlap_slices_ = mom_parse_env_ulong("MOM_NEXAPOW_OVERLAP", slices) && slices <= 64u
                          ? static_cast<uint32_t>(slices)
                          : nexapow_overlap_slices(queue);
#else
    overlap_slices_ = 0u;
#endif
    const std::optional<bool> large_request = mom_env_flag("MOM_NEXAPOW_LARGE_TABLE");
    const bool large = large_request.value_or(!mom_is_linux_alchemist(device));
    // Below the 10 GiB class the large table is taken where it fits beside table_headroom(): by default on Linux CUDA
    // devices (RTX 2060 SUPER 8 GB under a 125 W limit: 38.14 -> 40.07 MH/s, +5.1%, 7572 MiB in use), and on any
    // device with MOM_NEXAPOW_LARGE_TABLE=1. Setup proves the headroom with a real allocation beside the table and
    // falls back to the small table. Windows is left out: WDDM can page memory instead of failing the allocation.
    const uint64_t headroom = table_headroom(count);
    const auto l2_request = mom_env_flag("MOM_NEXAPOW_L2_TABLE");
    const auto mixed_request = mom_env_flag("MOM_NEXAPOW_MIXED_TABLE");
    const auto glv_request = mom_env_flag("MOM_NEXAPOW_GLV");
    const auto cache_request = mom_env_flag("MOM_NEXAPOW_CACHE_TABLE");
    const auto signed_request = mom_env_flag("MOM_NEXAPOW_SIGNED_TABLE");
    // The measured pair uses a deferred public key and a peeled nonce. Keep explicit schedules and layouts.
    const bool automatic = !mixed_request && !glv_request && !cache_request && !signed_request && !overlap_slices_ &&
                           defer_request.value_or(true) && mom_env_flag("MOM_NEXAPOW_NONCE_PEEL").value_or(true);
    const NexaL2Choice l2_choice = large_request || l2_request || signed_request
                                       ? NexaL2Choice{}
                                       : nexapow_l2_table_class(device, memory, headroom, automatic);
    const bool hot12 = l2_choice.table == NexaL2Table::Glv6Hot12;
    const bool l2 = l2_request.value_or(l2_choice.table != NexaL2Table::None);
    const bool cache = memory >= kCacheTableMinMemory &&
                       cache_request.value_or(!large_request && !signed_request && nexapow_cache_table_class(queue));
    const bool signed_fits =
        memory >= uint64_t{sycl_pipeline::table_points(sycl_pipeline::kSignedLargeTable)} * sizeof(Affine) + headroom;
    // Below 10 GiB (6-8 GiB cards across Linux/Windows, NVIDIA/AMD/Intel), kSignedLargeTable (3.50 GiB) keeps
    // kLargeTable's 20 curve additions at half the VRAM without triggering 8 GiB tight-table OOMs.
    const bool signed_large =
        signed_fits && signed_request.value_or(!large_request && !l2 && !cache && large &&
                                               memory < (uint64_t{10} << 30));
    const bool tight_large =
        !signed_large && memory < (uint64_t{10} << 30) &&
        memory >= uint64_t{sycl_pipeline::table_points(sycl_pipeline::kLargeTable)} * sizeof(Affine) + headroom &&
        large_request.value_or(nexapow_tight_large_table_class(device));
    // The glv table: where the large table is the default and the card holds the 8.28 GiB table beside the batch
    // buffers (11 GiB, kGlvTableMinMemory). A scalar splits into two 128-bit halves that share five signed-digit rows,
    // so a multiplication gathers and adds ten points instead of the large table's eleven, for a split of 71 wide
    // multiplies (glv.inc). Radeon Pro W6800 (213 W): 57.43 -> 60.93 MH/s (+6.1%; ABBA 57.62 -> 61.01, BAAB 57.24 ->
    // 60.84), the public-key kernel at 147 VGPRs against 103 (three waves per SIMD instead of four, no scratch); Arc
    // B580 (190 W): 30.86 -> 32.11 MH/s (+4.1%; ABBA 30.86 -> 32.11, BAAB 30.86 -> 32.11). The table is built at setup
    // (+19% points) and checked against the host multiple. MOM_NEXAPOW_GLV=1 or 0 forces the choice where memory
    // allows; MOM_NEXAPOW_GLV_CHECK=count checks that many more scalars at setup.
    const bool glv_fits =
        memory >= uint64_t{sycl_pipeline::table_points(sycl_pipeline::kGlvTable)} * sizeof(Affine) + headroom;
    const bool glv = glv_fits && glv_request.value_or(!large_request && !signed_request && !l2 && !cache && large &&
                                                      pow_card_class_admits(memory, kGlvTableMinMemory) &&
                                                      nexapow_glv_class(queue));
    const sycl_pipeline::TableLayout capacity =
        cache ? sycl_pipeline::kCacheTable
        : signed_large ? sycl_pipeline::kSignedLargeTable
        : large && (memory >= (uint64_t{10} << 30) || tight_large) ? sycl_pipeline::kLargeTable
                                                                   : sycl_pipeline::kSmallTable;
    const bool mixed = mixed_request.value_or(l2);
    const sycl_pipeline::TableLayout preferred = hot12   ? sycl_pipeline::kGlv6Hot12
                                                 : glv   ? sycl_pipeline::kGlvTable
                                                 : mixed ? sycl_pipeline::kMixedTable
                                                 : l2    ? sycl_pipeline::kL2Table
                                                         : capacity;
    const sycl_pipeline::TableLayout fallback =
        hot12   ? (l2_choice.mixed_fallback ? sycl_pipeline::kMixedTable : sycl_pipeline::kSmallTable)
        : glv   ? capacity
        : mixed ? sycl_pipeline::kL2Table
                : sycl_pipeline::kSmallTable;
    const auto try_setup = [&](const sycl_pipeline::TableLayout layout, std::string& failure) {
      layout_ = layout;
      const bool tight =
          (tight_large && same_layout(layout, sycl_pipeline::kLargeTable)) || layout.glv || layout.signed_digits;
      if (!setup_tables(queue, layout, failure, tight ? headroom : 0u)) return false;
      bool multiplied = false;
      try {
        multiplied = check_multiplications(queue, layout, failure);
      } catch (...) {
        // The check drained its queue before rethrowing. An unlatched retry would overwrite the table pointer.
        release_one(table_, queue);
        throw;
      }
      if (!multiplied) {
        release_one(table_, queue, true);
        return false;
      }
      const bool retained = same_layout(layout, sycl_pipeline::kGlv6Hot12);
      if (retained) defer_y_ = true;
      nonce_peel_ = retained || (!layout.glv && !overlap_slices_ && nexapow_peeled_nonce_enabled(device));
      enabled_ = true;
      error_.clear();
      return true;
    };

    std::string first_failure;
    if (!try_setup(preferred, first_failure) && !same_layout(preferred, fallback)) {
      const std::string preferred_failure = std::string(table_name()) + " table setup failed: " + first_failure;
      std::string fallback_failure;
      if (!try_setup(fallback, fallback_failure))
        error_ = preferred_failure + "; " + table_name() + " table setup failed: " + fallback_failure;
      else  // A working fallback is not an error, but the preferred table should not vanish silently.
        std::fprintf(stderr, "NexaPoW staged SYCL: %s; using the %s table\n", preferred_failure.c_str(), table_name());
    } else if (!first_failure.empty()) {
      error_ = first_failure;
    }
    // Latch only a completed setup decision, never a submitted-work exception.
    checked_ = true;
    if (reason) *reason = error_;
    return enabled_;
  }

  // Release staged scratch and the reusable generator table on their owning queue.
  void release(sycl::queue& queue) noexcept {
    release_buffers(queue);
    release_one(table_, queue);
    enabled_ = false;
  }

  // Run the staged hash, ECC, batch-inversion, and signature pipeline for the requested nonce batch.
  // Returns how many candidate nonces (at most kCapacity) it wrote; the host re-verifies each.
  uint32_t search(sycl::queue& queue, const uint8_t header[32], const uint8_t extranonce[8], const uint64_t first_nonce,
                  const uint8_t target[32], const uint32_t count, const unsigned extra_bytes,
                  uint64_t found_nonces[SearchResult::kCapacity]) {
    using namespace sycl_pipeline;
    // Linux Alchemist runs SHA256d and RFC6979 faster in separate kernels.
    const auto device = queue.get_device();
    const bool split_hash = mom_env_flag("MOM_NEXAPOW_SPLIT_HASH")
                                .value_or(!sycl_is_level_zero_gpu(device) || mom_is_linux_alchemist(device));
    // Level Zero and HIP devices walk the batch inversion as serial chains, others as work-group trees (see below).
    const bool chain_inverse = sycl_is_level_zero_gpu(device) || mom_is_hip(device);
    allocate_buffers(queue, count, chain_inverse);
    SearchResult found{};
    MomSyclHostTransferGuard host_transfers(queue, "nexapow staged host transfers");
    queue.memcpy(target_, target, 32);
    queue.memset(result_, 0, sizeof(SearchResult));
    U256* private_keys = private_keys_;
    U256* nonce_keys = nonce_keys_;
    U256* h1 = h1_;
    uint32_t* valid = valid_;
    const Affine* table = table_;
    const sycl_pipeline::TableLayout layout = layout_;
    const HeaderContext context = make_header_context(header, extranonce, extra_bytes);
    const size_t global = (static_cast<size_t>(count) + kWorkGroup - 1u) / kWorkGroup * kWorkGroup;
    const Planes public_points = public_, nonce_points = nonce_;
    Field* products = products_;
    Field* inverses = inverses_;
    const uint8_t* device_target = target_;
    SearchResult* result = result_;
    [[maybe_unused]] const bool defer_y = defer_y_;
#if defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP)
    if (overlap_slices_ != 0u) {
      // Slice i's curves run beside slice i + 1's hash; the first launch hashes only, the last one curves only.
      const uint32_t slices = overlap_slices_;
      const uint32_t slice = ((count + slices - 1u) / slices + kWorkGroup - 1u) / kWorkGroup * kWorkGroup;
      const auto range_begin = [&](const uint32_t i) { return std::min(count, i * slice); };
      for (uint32_t i = 0; i <= slices; ++i) {
        const uint32_t curve_begin = i ? range_begin(i - 1u) : 0u, curve_end = i ? range_begin(i) : 0u;
        const uint32_t hash_begin = i < slices ? range_begin(i) : 0u, hash_end = i < slices ? range_begin(i + 1u) : 0u;
        const uint32_t groups =
            (std::max(curve_end - curve_begin, hash_end - hash_begin) + kWorkGroup - 1u) / kWorkGroup;
        if (groups == 0u) continue;
        queue.submit([&](sycl::handler& handler) {
          const auto launch = [&](const auto defer) {
            with_layout_kind(layout, [&](const auto glv) {
              handler.parallel_for(sycl::nd_range<1>(static_cast<size_t>(2u * groups) * kWorkGroup, kWorkGroup),
                                   OverlapFunctor<decltype(defer)::value, decltype(glv)::value>{
                                       curve_begin, curve_end, hash_begin, hash_end, context, first_nonce,
                                       private_keys, nonce_keys, h1, valid, table, layout, public_points,
                                       nonce_points});
            });
          };
#ifdef MOM_NEXAPOW_DEFER_NONCE
          if (defer_y) return launch(std::true_type{});
#endif
          launch(std::false_type{});
        });
      }
    } else
#endif
    {
      if (split_hash) {
        // The ops object is a kernel argument, so MultiplyAddOps::one is not a compile-time constant (AdaptiveCpp
        // specializes invariant arguments only from ACPP_ADAPTIVITY_LEVEL 2, above its default).
        const auto submit_split = [&](const auto ops) {
          using Ops = decltype(ops);
          queue.submit([&](sycl::handler& handler) {
            handler.parallel_for<InitialHashKernel<Ops>>(
                sycl::nd_range<1>(global, kWorkGroup),
                [=](sycl::nd_item<1> item) [[sycl::reqd_work_group_size(kWorkGroup)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
              const uint32_t ordinal = item.get_global_linear_id();
              if (ordinal >= count) return;
              U256 h1_value{};
              const U256 private_key = hash_work(context, first_nonce + ordinal, h1_value, ops);
              private_keys[ordinal] = private_key;
              h1[ordinal] = h1_value;
              valid[ordinal] = np_valid_scalar(private_key);
            });
          });
          queue.submit([&](sycl::handler& handler) {
            handler.parallel_for<Rfc6979Kernel<Ops>>(
                sycl::nd_range<1>(global, kWorkGroup),
                [=](sycl::nd_item<1> item) [[sycl::reqd_work_group_size(kWorkGroup)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
              const uint32_t ordinal = item.get_global_linear_id();
              if (ordinal >= count || !valid[ordinal]) return;
              const U256 nonce_key = np_rfc6979(h1[ordinal], private_keys[ordinal], 0u, ops);
              nonce_keys[ordinal] = nonce_key;
              valid[ordinal] = np_valid_scalar(nonce_key);
            });
          });
        };
        if (sha_multiply_add_)
          submit_split(mom_sha256::MultiplyAddOps{});
        else
          submit_split(mom_sha256::PlainOps{});
      } else
        queue.submit([&](sycl::handler& handler) {
          handler.parallel_for<HashKernel>(
              sycl::nd_range<1>(global, kWorkGroup),
              [=](sycl::nd_item<1> item) [[sycl::reqd_work_group_size(kWorkGroup)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
            const uint32_t ordinal = item.get_global_linear_id();
            if (ordinal >= count) return;
            U256 h1_value{};
            const U256 private_key = hash_work(context, first_nonce + ordinal, h1_value);
            const U256 nonce_key = np_rfc6979(h1_value, private_key);
            private_keys[ordinal] = private_key;
            nonce_keys[ordinal] = nonce_key;
            h1[ordinal] = h1_value;
            valid[ordinal] = np_valid_scalar(private_key) && np_valid_scalar(nonce_key);
          });
        });
      queue.submit([&](sycl::handler& handler) {
#if defined(MOM_SYCL_HAS_CUDA) && defined(MOM_NEXAPOW_SYCL_NATIVE_FIELD)
        if (layout.total_rows == kGlv6Rows) {
          handler.parallel_for(sycl::nd_range<1>(global, kPublicCurveWorkGroup),
                               PublicCurveFunctor<true, kGlv6Rows>{count, private_keys, table, layout, public_points});
          return;
        }
#endif
        const auto launch = [&](const auto defer) {
          with_layout_kind(layout, [&](const auto glv) {
            handler.parallel_for(sycl::nd_range<1>(global, kPublicCurveWorkGroup),
                                 PublicCurveFunctor<decltype(defer)::value, decltype(glv)::value>{
                                     count, private_keys, table, layout, public_points});
          });
        };
#ifdef MOM_NEXAPOW_DEFER_PUBLIC
        if (defer_y) return launch(std::true_type{});
#endif
        launch(std::false_type{});
      });
      [[maybe_unused]] const bool split_nonce_addition = split_nonce_addition_;
      [[maybe_unused]] const bool nonce_peel = nonce_peel_;
      queue.submit([&](sycl::handler& handler) {
        const sycl::nd_range<1> range(global, kNonceCurveWorkGroup);
#if defined(MOM_SYCL_HAS_CUDA) && defined(MOM_NEXAPOW_SYCL_NATIVE_FIELD)
        if (nonce_peel) {
          if (layout.glv)
            handler.parallel_for(range, NonceCurveFunctor<false, true, kGlv6Rows, true>{
                                            count, nonce_keys, valid, table, layout, nonce_points});
          else if (layout.signed_digits)
            handler.parallel_for(range, NonceCurveFunctor<false, true, kSignedRows, true>{
                                            count, nonce_keys, valid, table, layout, nonce_points});
          else
            handler.parallel_for(range, NonceCurveFunctor<false, true, 0, true>{
                                            count, nonce_keys, valid, table, layout, nonce_points});
          return;
        }
#endif
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
        if (split_nonce_addition) {
          with_layout_kind(layout, [&](const auto glv) {
            handler.parallel_for(range, NonceCurveFunctor<true, false, decltype(glv)::value>{
                                            count, nonce_keys, valid, table, layout, nonce_points});
          });
          return;
        }
#endif
#ifdef MOM_NEXAPOW_DEFER_NONCE
        if (defer_y) {
          with_layout_kind(layout, [&](const auto glv) {
            handler.parallel_for(range, NonceCurveFunctor<false, true, decltype(glv)::value>{
                                            count, nonce_keys, valid, table, layout, nonce_points});
          });
          return;
        }
#endif
        with_layout_kind(layout, [&](const auto glv) {
          handler.parallel_for(range, NonceCurveFunctor<false, false, decltype(glv)::value>{
                                          count, nonce_keys, valid, table, layout, nonce_points});
        });
      });
    }
    // The batch inversion's element of a nonce is the product of both points' Z factors. Work-group trees multiply
    // them in a local accessor between barriers, here and again in the finish kernel. On Level Zero and HIP those
    // barriers cost more than the multiplications, so there chain c multiplies the elements of nonces c, c + blocks,
    // c + 2 * blocks, ... in one work-item and keeps the prefix products; after the block inversion a second pass
    // walks each chain back into the nonces' inverses and the finish kernel needs no tree. Arc B580, ms per 2^21
    // nonces: trees 1.3 here + 9.6 finish; chains 0.9 here + 1.4 back + 5.5 finish. RX 9060 XT, per 2^23: trees
    // 5.7 + 31.2; chains 3.7 + 4.9 + 16.3.
    const uint32_t blocks = static_cast<uint32_t>(global / kWorkGroup);
    Field* chain_values = chain_;
    if (chain_inverse)
      queue.submit([&](sycl::handler& handler) {
        handler.parallel_for<ChainProductsKernel>(sycl::range<1>(blocks),
                                                  [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const uint32_t chain = static_cast<uint32_t>(id[0]);
          Field product = field_one();
          for (uint32_t step = 0; step != kWorkGroup; ++step) {
            const uint32_t ordinal = step * blocks + chain;
            if (ordinal < count && valid[ordinal])
              product = field_mul(product, field_mul(MOM_NEXAPOW_PLANE_GET(public_points.z, ordinal),
                                                     MOM_NEXAPOW_PLANE_GET(nonce_points.z, ordinal)));
            chain_values[ordinal] = product;
          }
          products[chain] = product;
        });
      });
    else
      queue.submit([&](sycl::handler& handler) {
        sycl::local_accessor<Field, 1> tree(sycl::range<1>(2u * kWorkGroup), handler);
        handler.parallel_for<ProductsKernel>(
            sycl::nd_range<1>(global, kWorkGroup),
            [=](sycl::nd_item<1> item) [[sycl::reqd_work_group_size(kWorkGroup)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const uint32_t ordinal = item.get_global_linear_id(), lane = item.get_local_linear_id();
          Field value = field_one();
          if (ordinal < count && valid[ordinal])
            value = field_mul(MOM_NEXAPOW_PLANE_GET(public_points.z, ordinal),
                              MOM_NEXAPOW_PLANE_GET(nonce_points.z, ordinal));
          tree[kWorkGroup + lane] = value;
          item.barrier(sycl::access::fence_space::local_space);
          tree_up(item, tree);
          if (!lane) products[item.get_group_linear_id()] = tree[1];
        });
      });
    const size_t inverse_global = (static_cast<size_t>(blocks) + kWorkGroup - 1u) / kWorkGroup * kWorkGroup;
    queue.submit([&](sycl::handler& handler) {
      sycl::local_accessor<Field, 1> tree(sycl::range<1>(2u * kWorkGroup), handler);
      handler.parallel_for<BlockInverseKernel>(sycl::nd_range<1>(inverse_global, kWorkGroup),
                                               [=](sycl::nd_item<1> item) MOM_SYCL_KERNEL_ARGS_RESTRICT {
        const uint32_t ordinal = item.get_global_linear_id(), lane = item.get_local_linear_id();
        tree[kWorkGroup + lane] = ordinal < blocks ? products[ordinal] : field_one();
        item.barrier(sycl::access::fence_space::local_space);
        tree_up(item, tree);
        if (!lane) tree[1] = field_inverse(tree[1]);
        tree_root_barrier(item);
        tree_down(item, tree);
        if (ordinal < blocks) inverses[ordinal] = tree[kWorkGroup + (lane ^ 1u)];
      });
    });
    sycl::event finish;
    if (chain_inverse) {
      queue.submit([&](sycl::handler& handler) {
        handler.parallel_for<ChainInverseKernel>(sycl::range<1>(blocks),
                                                 [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const uint32_t chain = static_cast<uint32_t>(id[0]);
          // The inverse of the prefix product through the current nonce, starting from the whole chain's.
          Field inverse = inverses[chain];
          for (uint32_t step = kWorkGroup; step-- != 0u;) {
            const uint32_t ordinal = step * blocks + chain;
            const Field before = step ? chain_values[ordinal - blocks] : field_one();
            // Times the prefix before this nonce it is the inverse of the nonce's own element.
            chain_values[ordinal] = field_mul(inverse, before);
            if (ordinal < count && valid[ordinal])
              inverse = field_mul(inverse, field_mul(MOM_NEXAPOW_PLANE_GET(public_points.z, ordinal),
                                                     MOM_NEXAPOW_PLANE_GET(nonce_points.z, ordinal)));
          }
        });
      });
      finish = queue.submit([&](sycl::handler& handler) {
        handler.parallel_for<FinishChainKernel>(sycl::range<1>(count),
                                                [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const uint32_t ordinal = static_cast<uint32_t>(id[0]);
          if (valid[ordinal])
            finish_nonce(ordinal, chain_values[ordinal], public_points, nonce_points, h1, private_keys, nonce_keys,
                         first_nonce, device_target, result);
        });
      });
    } else
      finish = queue.submit([&](sycl::handler& handler) {
        sycl::local_accessor<Field, 1> tree(sycl::range<1>(2u * kWorkGroup), handler);
        handler.parallel_for<FinishKernel>(sycl::nd_range<1>(global, kWorkGroup),
                                           [=](sycl::nd_item<1> item) [[sycl::reqd_work_group_size(kWorkGroup)]]
                                           MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const uint32_t ordinal = item.get_global_linear_id(), lane = item.get_local_linear_id();
          Field value = field_one();
          const bool active = ordinal < count && valid[ordinal];
          if (active)
            value = field_mul(MOM_NEXAPOW_PLANE_GET(public_points.z, ordinal),
                              MOM_NEXAPOW_PLANE_GET(nonce_points.z, ordinal));
          tree[kWorkGroup + lane] = value;
          item.barrier(sycl::access::fence_space::local_space);
          tree_up(item, tree);
          if (!lane) tree[1] = inverses[item.get_group_linear_id()];
          tree_root_barrier(item);
          tree_down(item, tree);
          if (active)
            finish_nonce(ordinal, tree[kWorkGroup + (lane ^ 1u)], public_points, nonce_points, h1, private_keys, nonce_keys,
                         first_nonce, device_target, result);
        });
      });
    // Do not submit the host copy behind the search: some runtimes busy-spin during that
    // submission. Complete the final kernel with the shared low-CPU wait first.
    sycl_wait_and_throw(finish, queue.get_device());
    sycl_wait_and_throw(queue.memcpy(&found, result_, sizeof(found)), queue.get_device());
    if (!found.count) return 0;
    const uint32_t staged = std::min(found.count, SearchResult::kStaged);
    // Residue pass: redo the nonce multiplication of the few staged nonces with its y coordinate, which decides
    // whether the signature with the nonce or the one with its negation is the valid one.
    sycl_wait_and_throw(queue.submit([&](sycl::handler& handler) {
      handler.parallel_for<ResidueKernel>(sycl::range<1>(staged), [=](sycl::id<1> id) MOM_SYCL_KERNEL_ARGS_RESTRICT {
        // A nonce outside the batch can only come from a faulty device and has no scalar to redo.
        const uint64_t ordinal = result->nonce[id[0]] - first_nonce;
        if (ordinal >= count) return;
        const CurvePoint point = multiply_layout(nonce_keys[ordinal], table, layout);
        if (field_quadratic_residue(field_mul(point.y, point.zzz))) result->signs[id[0]] |= SearchResult::kResidue;
      });
    }),
                        queue.get_device());
    sycl_wait_and_throw(queue.memcpy(&found, result_, sizeof(found)), queue.get_device());
    uint32_t candidates = 0;
    for (uint32_t index = 0; index < staged && candidates < SearchResult::kCapacity; ++index) {
      const uint8_t signs = found.signs[index];
      // A nonce outside the batch passes through: the caller's verification reports and drops it.
      if (found.nonce[index] - first_nonce >= count ||
          (signs & (signs & SearchResult::kResidue ? SearchResult::kPositive : SearchResult::kNegative)))
        found_nonces[candidates++] = found.nonce[index];
    }
    return candidates;
  }
};
#undef MOM_NEXAPOW_PLANE_SET
#undef MOM_NEXAPOW_PLANE_GET
#undef MOM_NEXAPOW_DEFER_PUBLIC
#undef MOM_NEXAPOW_DEFER_NONCE

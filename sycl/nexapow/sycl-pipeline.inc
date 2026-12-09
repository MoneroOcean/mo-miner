#if defined(MOM_SYCL_ADAPTIVECPP_CUDA) && !defined(MOM_NEXAPOW_FORCE_PORTABLE) && !defined(MOM_NEXAPOW_PORTABLE_FIELD32)
#define MOM_NEXAPOW_ACPP_PTX_FIELD
#endif
#include "field-10x26-ref.inc"
#include "field-8x32-portable.inc"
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
    defined(MOM_NEXAPOW_ACPP_PTX_FIELD)
#define MOM_NEXAPOW_FIELD_INLINE MOM_NEXAPOW_ALWAYS_INLINE
#else
#define MOM_NEXAPOW_FIELD_INLINE inline
#endif

constexpr uint32_t kWorkGroup = 128u, kPublicCurveWorkGroup = 64u, kNonceCurveWorkGroup = 128u;
constexpr uint32_t kCompactPoints = 32u * 255u;

struct TableLayout {
  uint32_t wide_bits, wide_rows, narrow_bits;
  uint32_t total_rows;
};
static_assert(std::is_trivially_copyable<TableLayout>::value);

constexpr TableLayout kSmallTable{22u, 4u, 21u, 12u}, kLargeTable{24u, 3u, 23u, 11u};

constexpr uint32_t table_entries(const uint32_t bits) { return (1u << bits) - 1u; }
constexpr uint32_t table_points(const TableLayout layout) {
  return layout.wide_rows * table_entries(layout.wide_bits) +
         (layout.total_rows - layout.wide_rows) * table_entries(layout.narrow_bits);
}
static_assert(table_points(kSmallTable) == 33554420u);
static_assert(table_points(kLargeTable) == 117440501u);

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
#ifdef MOM_NEXAPOW_USE_NATIVE_FIELD
MOM_NEXAPOW_ALWAYS_INLINE Field plane_get(const Field* plane, const uint32_t index) {
  const sycl::uint4* words = reinterpret_cast<const sycl::uint4*>(plane) + 2u * index;
  const sycl::uint4 low = words[0], high = words[1];
  Field value{};
  value.n[0] = low.x(); value.n[1] = low.y(); value.n[2] = low.z(); value.n[3] = low.w();
  value.n[4] = high.x(); value.n[5] = high.y(); value.n[6] = high.z(); value.n[7] = high.w();
  return value;
}

MOM_NEXAPOW_ALWAYS_INLINE void plane_set(Field* plane, const uint32_t index, const Field& value) {
  sycl::uint4* words = reinterpret_cast<sycl::uint4*>(plane) + 2u * index;
  words[0] = sycl::uint4(value.n[0], value.n[1], value.n[2], value.n[3]);
  words[1] = sycl::uint4(value.n[4], value.n[5], value.n[6], value.n[7]);
}
#define MOM_NEXAPOW_PLANE_GET(plane, index) plane_get(plane, index)
#define MOM_NEXAPOW_PLANE_SET(plane, index, value) plane_set(plane, index, value)
#else
#define MOM_NEXAPOW_PLANE_GET(plane, index) (plane)[index]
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
template <unsigned ExtraBytes>
MOM_NEXAPOW_ALWAYS_INLINE void fast_header_sha256(const HeaderContext& context, const uint64_t nonce,
                                                  uint32_t output[8]) {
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
  mom_sha256::rounds<prefixRounds, 64>(context.state, w, output);
  for (unsigned i = 0; i < 8; ++i) output[i] += mom_sha256::kInitialState[i];
}

// Hash the nonce-bearing work using invariant header state and the selected extranonce width.
MOM_NEXAPOW_ALWAYS_INLINE void fast_header_sha256(const HeaderContext& context, const uint64_t nonce,
                                                  uint32_t output[8]) {
  if (context.extra_bytes == 0u) fast_header_sha256<0u>(context, nonce, output);
  else if (context.extra_bytes == 4u) fast_header_sha256<4u>(context, nonce, output);
  else fast_header_sha256<8u>(context, nonce, output);
}

// Hash a fixed 32-byte word digest with compile-time SHA padding.
MOM_NEXAPOW_ALWAYS_INLINE __attribute__((flatten)) void fast_sha256_32(const uint32_t input[8], uint32_t output[8]) {
  uint32_t block[16]{};
  for (uint32_t i = 0; i != 8u; ++i) block[i] = input[i];
  block[8] = 0x80000000u;
  block[15] = 256u;
  mom_sha256::init(output);
  mom_sha256::compress(output, block);
}

// SHA-256 emits its most significant word first; group arithmetic consumes little-endian limbs.
MOM_NEXAPOW_ALWAYS_INLINE U256 hash_work(const HeaderContext& context, uint64_t nonce, U256& message) {
  uint32_t first[8], mining[8], digest[8];
  fast_header_sha256(context, nonce, first);
  fast_sha256_32(first, mining);
  fast_sha256_32(mining, digest);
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
  const uint32_t wide_entries = table_entries(layout.wide_bits);
  const uint32_t narrow_entries = table_entries(layout.narrow_bits);
  return row < layout.wide_rows ? row * wide_entries
                                : layout.wide_rows * wide_entries + (row - layout.wide_rows) * narrow_entries;
}
constexpr bool table_layout_is_complete(const TableLayout layout) {
  const uint32_t last = layout.total_rows - 1u;
  return table_start(layout, last) + table_bits(layout, last) == 256u &&
         table_offset(layout, last) + table_entries(table_bits(layout, last)) == table_points(layout);
}
static_assert(table_layout_is_complete(kSmallTable));
static_assert(table_layout_is_complete(kLargeTable));
// Gather the requested affine generator-table entry in the backend's field representation.
MOM_NEXAPOW_ALWAYS_INLINE AffineTablePoint load_table_point(const AffineTablePoint* table, const uint64_t index) {
#ifdef MOM_NEXAPOW_USE_NATIVE_FIELD
  const uint32_t* input = reinterpret_cast<const uint32_t*>(table + index);
  AffineTablePoint result{};
#define MOM_NEXAPOW_LOAD4(offset, a, b, c, d) \
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "l"(input + offset))
  MOM_NEXAPOW_LOAD4(0, result.x.w[0], result.x.w[1], result.x.w[2], result.x.w[3]);
  MOM_NEXAPOW_LOAD4(4, result.x.w[4], result.x.w[5], result.x.w[6], result.x.w[7]);
  MOM_NEXAPOW_LOAD4(8, result.y.w[0], result.y.w[1], result.y.w[2], result.y.w[3]);
  MOM_NEXAPOW_LOAD4(12, result.y.w[4], result.y.w[5], result.y.w[6], result.y.w[7]);
#undef MOM_NEXAPOW_LOAD4
  return result;
#else
  const auto* input = reinterpret_cast<const sycl::uint4*>(table + index);
  const sycl::uint4 x0 = input[0], x1 = input[1], y0 = input[2], y1 = input[3];
  return {{{x0.x(), x0.y(), x0.z(), x0.w(), x1.x(), x1.y(), x1.z(), x1.w()}},
          {{y0.x(), y0.y(), y0.z(), y0.w(), y1.x(), y1.y(), y1.z(), y1.w()}}};
#endif
}

inline CurvePoint infinity() { return {field_zero(), field_zero(), field_zero(), field_zero(), true}; }

// Add two finite affine points into the Jacobian representation used by staged multiplication.
MOM_NEXAPOW_ALWAYS_INLINE CurvePoint add_affine_pair(const U256& x1, const U256& y1, const U256& x2, const U256& y2) {
  const Field ax1 = field_from_u256(x1), ay1 = field_from_u256(y1);
  const Field h = field_sub(field_from_u256(x2), ax1);
  const Field r = field_sub(field_from_u256(y2), ay1);
  const Field hh = field_square(h), hhh = field_mul(h, hh);
  const Field xhh = field_mul(ax1, hh);
  Field x = field_sub(field_sub(field_sub(field_square(r), hhh), xhh), xhh);
  field_normalize_weak(x);
  Field y = field_mul_sub_mul(r, field_sub(xhh, x), ay1, hhh);
  field_normalize_weak(y);
  return {x, y, hh, hhh, false};
}

// Add a finite table point to a Jacobian accumulator, retaining the infinity fast path. Without `with_y` (the same
// for every work-item) the sum's y and zzz are not computed and keep stale values: five multiplications and two
// squarings instead of eight and two, for a sum of which only x is read.
MOM_NEXAPOW_ALWAYS_INLINE CurvePoint add_affine(const CurvePoint& point, const U256& x, const U256& y,
                                                const bool with_y = true) {
  const Field affine_x = field_from_u256(x), affine_y = field_from_u256(y);
  if (__builtin_expect(point.infinity, 0)) return {affine_x, affine_y, field_one(), field_one(), false};
  const Field h = field_sub(field_mul(affine_x, point.zz), point.x);
  const Field r = field_sub(field_mul(affine_y, point.zzz), point.y);
  const Field hh = field_square(h), hhh = field_mul(h, hh);
  const Field xhh = field_mul(point.x, hh);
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

// Accumulate fixed-base generator windows using the capacity-selected table layout. With `x_only` the last addition
// skips y: the Schnorr nonce point only contributes its x coordinate.
MOM_NEXAPOW_ALWAYS_INLINE CurvePoint multiply(const U256& scalar, const AffineTablePoint* table,
                                              const TableLayout layout, const bool x_only = false) {
  const uint32_t wide_entries = table_entries(layout.wide_bits);
  const uint32_t first_digit = window_value(scalar, table_start(layout, 0u), table_bits(layout, 0u));
  const uint32_t second_digit = window_value(scalar, table_start(layout, 1u), table_bits(layout, 1u));
  CurvePoint result;
  if (__builtin_expect(first_digit && second_digit, 1)) {
    const AffineTablePoint first = load_table_point(table, first_digit - 1u);
    const AffineTablePoint second = load_table_point(table, wide_entries + second_digit - 1u);
    result = add_affine_pair(first.x, first.y, second.x, second.y);
  } else {
    result = infinity();
    if (first_digit) {
      const AffineTablePoint point = load_table_point(table, first_digit - 1u);
      result = add_affine(result, point.x, point.y);
    }
    if (second_digit) {
      const AffineTablePoint point = load_table_point(table, wide_entries + second_digit - 1u);
      result = add_affine(result, point.x, point.y);
    }
  }
#if defined(__SYCL_DEVICE_ONLY__)
#pragma unroll 1
#endif
  for (uint32_t row = 2u; row != layout.total_rows; ++row) {
    const uint32_t digit = window_value(scalar, table_start(layout, row), table_bits(layout, row));
    if (__builtin_expect(digit != 0u, 1)) {
      const AffineTablePoint point = load_table_point(table, table_offset(layout, row) + digit - 1u);
      result = add_affine(result, point.x, point.y, !x_only || row + 1u != layout.total_rows);
    }
  }
  return result;
}

// Store a staged curve point and expose its Z factor for batch inversion.
MOM_NEXAPOW_ALWAYS_INLINE Field store_curve(const CurvePoint& point, const uint32_t index, const PointPlanes& output) {
  if (point.infinity) {
#ifdef MOM_NEXAPOW_USE_NATIVE_FIELD
    plane_set(output.x, index, field_zero());
    plane_set(output.y, index, field_zero());
    plane_set(output.z, index, field_zero());
#else
    output.x[index] = output.y[index] = output.z[index] = field_zero();
#endif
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
#ifdef MOM_NEXAPOW_USE_NATIVE_FIELD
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
#ifdef MOM_NEXAPOW_USE_NATIVE_FIELD
    if (nodes >= 64u) item.barrier(sycl::access::fence_space::local_space);
    else sycl::group_barrier(item.get_sub_group());
#else
    item.barrier(sycl::access::fence_space::local_space);
#endif
  }
}

// Publish the root inversion before descending the local product tree.
MOM_NEXAPOW_TREE_INLINE void tree_root_barrier(const sycl::nd_item<1>& item) {
#ifdef MOM_NEXAPOW_USE_NATIVE_FIELD
  sycl::group_barrier(item.get_sub_group());
#else
  item.barrier(sycl::access::fence_space::local_space);
#endif
}

// Distribute the root inverse to each leaf using sibling products and workgroup barriers.
MOM_NEXAPOW_TREE_INLINE void tree_down(const sycl::nd_item<1>& item, const sycl::local_accessor<Field, 1>& tree) {
  const uint32_t lane = item.get_local_linear_id();
  for (uint32_t nodes = 1u; nodes != kWorkGroup; nodes <<= 1u) {
    if (lane < nodes) {
      const uint32_t node = nodes + lane;
      const Field inverse = tree[node], left = tree[2u * node], right = tree[2u * node + 1u];
      tree[2u * node] = field_mul(inverse, right);
      tree[2u * node + 1u] = field_mul(inverse, left);
    }
#ifdef MOM_NEXAPOW_USE_NATIVE_FIELD
    if (nodes >= 32u) item.barrier(sycl::access::fence_space::local_space);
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
#ifdef MOM_NEXAPOW_USE_NATIVE_FIELD
#define MOM_NEXAPOW_PUBLIC_OCCUPANCY [[intel::min_work_groups_per_cu(10)]]
#define MOM_NEXAPOW_NONCE_OCCUPANCY [[intel::min_work_groups_per_cu(5)]]
#else
#define MOM_NEXAPOW_PUBLIC_OCCUPANCY
#define MOM_NEXAPOW_NONCE_OCCUPANCY
#endif
struct PublicCurveFunctor {
  uint32_t count;
  const U256* private_keys;
  const AffineTablePoint* table;
  TableLayout layout;
  PointPlanes public_points;
  [[sycl::reqd_work_group_size(kPublicCurveWorkGroup)]] MOM_NEXAPOW_PUBLIC_OCCUPANCY MOM_SYCL_KERNEL_ARGS_RESTRICT void
  operator()(sycl::nd_item<1> item) const {
    const uint32_t ordinal = item.get_global_linear_id();
    if (ordinal < count) store_curve(multiply(private_keys[ordinal], table, layout), ordinal, public_points);
  }
};
struct NonceCurveFunctor {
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
      store_curve_x(multiply(nonce_keys[ordinal], table, layout, true), ordinal, nonce_points);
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
class HashKernel;
class InitialHashKernel;
class Rfc6979Kernel;
class ProductsKernel;
class ChainProductsKernel;
class BlockInverseKernel;
class ChainInverseKernel;
class FinishKernel;
class FinishChainKernel;
class ResidueKernel;

} // namespace sycl_pipeline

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
  uint32_t searches_ = 0;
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

  // Release per-batch staged scratch after the caller drains work; retain the reusable generator table.
  void release_buffers(sycl::queue& queue) noexcept {
    release_one(result_, queue);
    release_one(target_, queue);
    release_one(chain_, queue);
    release_one(inverses_, queue);
    release_one(products_, queue);
    release_one(nonce_.z, queue);
    release_one(nonce_.x, queue);
    release_one(public_.z, queue);
    release_one(public_.y, queue);
    release_one(public_.x, queue);
    release_one(valid_, queue);
    release_one(h1_, queue);
    release_one(nonce_keys_, queue);
    release_one(private_keys_, queue);
    capacity_ = 0;
  }

  // Grow the staged nonce scratch as one allocation group and unwind incomplete setup.
  void allocate_buffers(sycl::queue& queue, const uint32_t count, const bool chains) {
    if (count <= capacity_ && result_) return;
    release_buffers(queue);
    const size_t blocks = (static_cast<size_t>(count) + sycl_pipeline::kWorkGroup - 1u) / sycl_pipeline::kWorkGroup;
    try {
      private_keys_ = sycl::malloc_device<U256>(count, queue);
      nonce_keys_ = sycl::malloc_device<U256>(count, queue);
      h1_ = sycl::malloc_device<U256>(count, queue);
      valid_ = sycl::malloc_device<uint32_t>(count, queue);
      public_.x = sycl::malloc_device<Field>(count, queue);
      public_.y = sycl::malloc_device<Field>(count, queue);
      public_.z = sycl::malloc_device<Field>(count, queue);
      nonce_.x = sycl::malloc_device<Field>(count, queue);
      nonce_.z = sycl::malloc_device<Field>(count, queue);
      products_ = sycl::malloc_device<Field>(blocks, queue);
      inverses_ = sycl::malloc_device<Field>(blocks, queue);
      // Whole chains: `blocks` chains of kWorkGroup nonces cover the padded batch.
      if (chains) chain_ = sycl::malloc_device<Field>(blocks * sycl_pipeline::kWorkGroup, queue);
      target_ = sycl::malloc_device<uint8_t>(32, queue);
      result_ = sycl::malloc_device<SearchResult>(1, queue);
      if (!private_keys_ || !nonce_keys_ || !h1_ || !valid_ || !public_.x || !public_.y || !public_.z || !nonce_.x ||
          !nonce_.z || !products_ || !inverses_ || (chains && !chain_) || !target_ || !result_)
        throw std::string("NexaPoW staged SYCL buffer allocation failed");
    } catch (...) {
      release_buffers(queue);
      throw;
    }
    capacity_ = count;
  }

  // Build the selected fixed-base generator table, then normalize its points with batched inversion.
  bool setup_tables(sycl::queue& queue, const sycl_pipeline::TableLayout layout, std::string& failure) {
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
    } catch (...) {
      // Allocation-only absence is recoverable: no table commands have been submitted yet.
      release_one(compact, queue);
      release_one(shifted, queue);
      release_one(table_, queue);
      failure = "NexaPoW staged SYCL table allocation failed";
      return false;
    }
    // The readback destination must outlive the catch-path queue drain.
    Affine check{};
    try {
      queue.memcpy(compact, kGeneratorWindow8, sizeof(kGeneratorWindow8));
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
        const uint32_t entries = sycl_pipeline::table_entries(sycl_pipeline::table_bits(layout, window));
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
            for (uint32_t part = 0; part != 3u; ++part) {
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
          shifted[0] = sycl_pipeline::affine(sycl_pipeline::multiply(check_scalar, table, layout));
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

public:
  const char* table_name() const {
    return layout_.wide_bits == sycl_pipeline::kLargeTable.wide_bits ? "large" : "small";
  }

  uint32_t table_points() const { return sycl_pipeline::table_points(layout_); }

  uint64_t table_bytes() const { return static_cast<uint64_t>(table_points()) * sizeof(Affine); }

  // Choose a capacity-compatible fixed-base table and initialize it before staged search.
  bool ensure(sycl::queue& queue, const sycl::device& device, std::string* reason = nullptr) {
    if (checked_) {
      if (reason) *reason = error_;
      return enabled_;
    }
    const uint64_t memory = device.get_info<sycl::info::device::global_mem_size>();
    // The 5-GiB card class, with the 256-MiB slack of automatic admission (card_class_reserved, sycl/intensity.inc),
    // so every card offered NexaPoW automatically takes this route.
    if (memory + (uint64_t{256} << 20) < (uint64_t{5} << 30)) {
      checked_ = true;
      error_ = "the staged SYCL table requires a 5 GiB card";
      if (reason) *reason = error_;
      return false;
    }

    // Linux Alchemist reaches only a few GiB of a table without a page walk, so the 7 GiB large table's gathers run at
    // the page-walk rate (0.79 G random 64-byte reads/s at 7 GiB against 4.05 at 2.2 GiB on the Arc A770) and the 2 GiB
    // small table is faster despite its extra row: A770 28.53 -> 32.32 MH/s. MOM_NEXAPOW_LARGE_TABLE=1 or 0 forces
    // the choice where memory allows.
    const bool large = mom_env_flag("MOM_NEXAPOW_LARGE_TABLE").value_or(!mom_is_linux_alchemist(device));
    const sycl_pipeline::TableLayout preferred =
        memory >= (uint64_t{10} << 30) && large ? sycl_pipeline::kLargeTable : sycl_pipeline::kSmallTable;
    const auto try_setup = [&](const sycl_pipeline::TableLayout layout, std::string& failure) {
      layout_ = layout;
      if (setup_tables(queue, layout, failure)) {
        enabled_ = true;
        error_.clear();
        return true;
      }
      return false;
    };

    std::string first_failure;
    if (!try_setup(preferred, first_failure) && preferred.wide_bits == sycl_pipeline::kLargeTable.wide_bits) {
      const std::string large_failure = first_failure;
      std::string small_failure;
      if (!try_setup(sycl_pipeline::kSmallTable, small_failure))
        error_ = "large table setup failed: " + large_failure + "; small table setup failed: " + small_failure;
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
    // Diagnostic: time each stage of the second search (the first one includes setup).
    const bool stats = mom_env_flag("MOM_NEXAPOW_STATS").value_or(false) && searches_++ == 1u;
    // Linux Alchemist runs SHA256d and RFC6979 faster in separate kernels.
    const auto device = queue.get_device();
    const bool split_hash = mom_env_flag("MOM_NEXAPOW_SPLIT_HASH")
                                .value_or(!sycl_is_level_zero_gpu(device) || mom_is_linux_alchemist(device));
    auto last = std::chrono::steady_clock::now();
    const auto mark = [&](const char* stage) {
      if (!stats) return;
      queue.wait_and_throw();
      const auto now = std::chrono::steady_clock::now();
      std::fprintf(stderr, "NEXAPOW_SYCL_STATS %s=%.3fms\n", stage,
                   std::chrono::duration<double, std::milli>(now - last).count());
      last = now;
    };
    // Level Zero GPUs walk the batch inversion as serial chains, other devices as work-group trees (see below).
    const bool chain_inverse = sycl_is_level_zero_gpu(device);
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
    if (split_hash) {
      queue.submit([&](sycl::handler& handler) {
        handler.parallel_for<InitialHashKernel>(
            sycl::nd_range<1>(global, kWorkGroup),
            [=](sycl::nd_item<1> item) [[sycl::reqd_work_group_size(kWorkGroup)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const uint32_t ordinal = item.get_global_linear_id();
          if (ordinal >= count) return;
          U256 h1_value{};
          const U256 private_key = hash_work(context, first_nonce + ordinal, h1_value);
          private_keys[ordinal] = private_key;
          h1[ordinal] = h1_value;
          valid[ordinal] = np_valid_scalar(private_key);
        });
      });
      queue.submit([&](sycl::handler& handler) {
        handler.parallel_for<Rfc6979Kernel>(
            sycl::nd_range<1>(global, kWorkGroup),
            [=](sycl::nd_item<1> item) [[sycl::reqd_work_group_size(kWorkGroup)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
          const uint32_t ordinal = item.get_global_linear_id();
          if (ordinal >= count || !valid[ordinal]) return;
          const U256 nonce_key = np_rfc6979(h1[ordinal], private_keys[ordinal]);
          nonce_keys[ordinal] = nonce_key;
          valid[ordinal] = np_valid_scalar(nonce_key);
        });
      });
    } else
      queue.submit([&](sycl::handler& handler) {
        handler.parallel_for<HashKernel>(sycl::nd_range<1>(global, kWorkGroup),
                                         [=](sycl::nd_item<1> item)
                                             [[sycl::reqd_work_group_size(kWorkGroup)]] MOM_SYCL_KERNEL_ARGS_RESTRICT {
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
    mark("hash");
    const Planes public_points = public_, nonce_points = nonce_;
    Field* products = products_;
    Field* inverses = inverses_;
    const uint8_t* device_target = target_;
    SearchResult* result = result_;
    queue.submit([&](sycl::handler& handler) {
      handler.parallel_for(sycl::nd_range<1>(global, kPublicCurveWorkGroup),
                           PublicCurveFunctor{count, private_keys, table, layout, public_points});
    });
    mark("public");
    queue.submit([&](sycl::handler& handler) {
      handler.parallel_for(sycl::nd_range<1>(global, kNonceCurveWorkGroup),
                           NonceCurveFunctor{count, nonce_keys, valid, table, layout, nonce_points});
    });
    mark("nonce");
    // The batch inversion's element of a nonce is the product of both points' Z factors. Work-group trees multiply
    // them in a local accessor between barriers, here and again in the finish kernel. On Level Zero those barriers
    // cost more than the multiplications, so there chain c multiplies the elements of nonces c, c + blocks,
    // c + 2 * blocks, ... in one work-item and keeps the prefix products; after the block inversion a second pass
    // walks each chain back into the nonces' inverses and the finish kernel needs no tree. Arc B580, ms per 2^21
    // nonces: trees 1.3 here + 9.6 finish; chains 0.9 here + 1.4 back + 5.5 finish.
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
    mark("products");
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
        if (ordinal < blocks) inverses[ordinal] = tree[kWorkGroup + lane];
      });
    });
    mark("inverse");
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
      mark("chains");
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
            finish_nonce(ordinal, tree[kWorkGroup + lane], public_points, nonce_points, h1, private_keys, nonce_keys,
                         first_nonce, device_target, result);
        });
      });
    // Do not submit the host copy behind the search: some runtimes busy-spin during that
    // submission. Complete the final kernel with the shared low-CPU wait first.
    sycl_wait_and_throw(finish, queue.get_device());
    mark("finish");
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
        const CurvePoint point = multiply(nonce_keys[ordinal], table, layout);
        if (field_quadratic_residue(field_mul(point.y, point.zzz))) result->signs[id[0]] |= SearchResult::kResidue;
      });
    }), queue.get_device());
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

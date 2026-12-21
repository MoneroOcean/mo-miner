// Compile with actual sycl-pipeline.inc arithmetic prefix and feature predicate extracted
// as nexapow_fields.inc and nexapow_field_gate.inc, and its table-layout and curve-addition
// sections as nexapow_curve_layout.inc and nexapow_curve.inc; no SYCL runtime is loaded.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

#include "../../sycl/sha256.h"

#ifdef TEST_NEXAPOW_ACPP_HOST
#define MOM_SYCL_ADAPTIVECPP_CUDA
#define __acpp_if_target_sscp(...)
#endif
namespace nexa {
#include "../../sycl/nexapow/device.inc"
#include "../../sycl/nexapow/glv.inc"
#include "nexapow_fields.inc"
namespace sycl_pipeline {
#include "nexapow_curve_layout.inc"
// Generate just the requested point, using the production builder's row boundaries and bit positions.
constexpr AffineTablePoint kGlvTableSentinel{}, kGlv6TableSentinel{};
template <bool Retain = false>
inline AffineTablePoint load_table_point(const AffineTablePoint* table, const uint64_t index, const bool cold = false) {
  if (table != &kGlvTableSentinel && table != &kGlv6TableSentinel) return table[index];
  const TableLayout layout = table == &kGlvTableSentinel ? kGlvTable : kGlv6Hot12;
  assert(index < table_points(layout));
  uint32_t row = 0;
  while (row + 1u != layout.total_rows && index >= table_offset(layout, row + 1u)) ++row;
  if constexpr (Retain) assert(table == &kGlv6TableSentinel && cold == (row >= 3u));
  const uint32_t start = table_start(layout, row);
  const uint64_t digit = index - table_offset(layout, row) + 1u, shifted = digit << (start & 31u);
  U256 scalar{};
  scalar.w[start >> 5] = static_cast<uint32_t>(shifted);
  scalar.w[(start >> 5) + 1u] = static_cast<uint32_t>(shifted >> 32);
  const Point point = np_affine(np_generator_mul(scalar));
  return {point.x, point.y};
}
#include "nexapow_curve.inc"
} // namespace sycl_pipeline
} // namespace nexa
#ifdef TEST_NEXAPOW_ACPP_HOST
#undef __acpp_if_target_sscp
#endif

// Execute the actual source predicate with SDK-shaped reflection stubs. Unknown
// queries must not be reflected; this tests admission, not PTX materialization.
namespace sycl::AdaptiveCpp_jit {
namespace reflection_query {
struct compiler_backend {};
struct target_vendor_id {};
struct target_arch {};
} // namespace reflection_query
namespace compiler_backend { constexpr int ptx = 1; }
namespace vendor_id { constexpr int nvidia = 4318; }
static std::array<bool, 3> known;
static std::array<int, 3> value;
template <typename Query> constexpr unsigned index() {
  return std::is_same_v<Query, reflection_query::compiler_backend>   ? 0
         : std::is_same_v<Query, reflection_query::target_vendor_id> ? 1
                                                                     : 2;
}
template <typename Query> bool knows() { return known[index<Query>()]; }
template <typename Query> int reflect() {
  assert(known[index<Query>()]);
  return value[index<Query>()];
}
} // namespace sycl::AdaptiveCpp_jit
#define __acpp_if_target_sscp(...) __VA_ARGS__
namespace gate_fixture {
#include "nexapow_field_gate.inc"
}
#undef __acpp_if_target_sscp

namespace deferred {
using namespace nexa;
namespace field = nexa::sycl_pipeline;

// kGeneratorWindow8 is the table of this layout: row r, digit d holds d * 2^(8 r) * G.
constexpr field::TableLayout kLayout{8u, 2u, 8u, 32u};
static_assert(field::table_layout_is_complete(kLayout));

unsigned failures = 0;
void fail(const char* what, const unsigned index) {
  if (failures++ < 8) std::fprintf(stderr, "deferred-y addition mismatch: %s (case %u)\n", what, index);
}
bool same(const field::Field& a, const field::Field& b) {
  return np_cmp(field::field_to_u256(a), field::field_to_u256(b)) == 0;
}
U256 negate(const field::Field& value) { return np_field_sub(np_zero(), field::field_to_u256(value)); }

// The deferred form must give the plain form's x and zz and the same y/zzz up to one common sign (its additions negate
// both), including degenerate sums (zz = 0); and finite public points must be the reference multiple.
void compare(const U256& scalar, const std::vector<field::AffineTablePoint>& table, const bool x_only,
             const unsigned index, const bool degenerate = false) {
  const field::CurvePoint plain = field::multiply<false, false>(scalar, table.data(), kLayout, x_only);
  const field::CurvePoint defer = field::multiply<false, true>(scalar, table.data(), kLayout, x_only);
  if (plain.infinity != defer.infinity) return fail("infinity", index);
#if defined(MOM_NEXAPOW_SYCL_NATIVE_FIELD)
  if (x_only) {
    const field::CurvePoint peeled = field::multiply<false, true, true>(scalar, table.data(), kLayout, true);
    if (plain.infinity != peeled.infinity) return fail("peeled infinity", index);
    if (!plain.infinity) {
      if (!same(plain.x, peeled.x)) fail("peeled x", index);
      if (!same(plain.zz, peeled.zz)) fail("peeled zz", index);
    }
  }
#endif
  if (plain.infinity) return;
  if (!same(plain.x, defer.x)) fail("x", index);
  if (!same(plain.zz, defer.zz)) fail("zz", index);
  if (degenerate && !np_zero_p(field::field_to_u256(plain.zz))) fail("edge case not reached", index);
  if (!x_only) {
    const bool positive = same(plain.y, defer.y) && same(plain.zzz, defer.zzz);
    const bool negative = np_cmp(field::field_to_u256(plain.y), negate(defer.y)) == 0 &&
                          np_cmp(field::field_to_u256(plain.zzz), negate(defer.zzz)) == 0;
    if (!positive && !negative) fail("y/zzz", index);
  }
  if (degenerate) return;
  const Point reference = np_affine(np_scalar_mul(scalar));
  for (const field::CurvePoint* point : {&plain, &defer}) {
    const U256 x = np_field_mul(field::field_to_u256(point->x), np_field_inverse(field::field_to_u256(point->zz)));
    if (reference.infinity || np_cmp(x, reference.x)) fail("reference x", index);
    if (x_only) continue;
    const U256 y = np_field_mul(field::field_to_u256(point->y), np_field_inverse(field::field_to_u256(point->zzz)));
    if (np_cmp(y, reference.y)) fail("reference y", index);
  }
}

U256 with_digit(U256 scalar, const unsigned row, const unsigned digit) {
  const unsigned shift = 8u * row;
  scalar.w[shift >> 5] = (scalar.w[shift >> 5] & ~(0xffu << (shift & 31u))) | (digit << (shift & 31u));
  return scalar;
}

int run(uint32_t& random) {
  const auto next = [&random] {
    random ^= random << 13;
    random ^= random >> 17;
    random ^= random << 5;
    return random;
  };
  std::vector<field::AffineTablePoint> table(32u * 255u);
  for (unsigned row = 0; row != 32u; ++row)
    for (unsigned digit = 0; digit != 255u; ++digit)
      table[row * 255u + digit] = {kGeneratorWindow8[row][digit][0], kGeneratorWindow8[row][digit][1]};
  unsigned index = 0;
  // Zero digits: an all-zero scalar, each single digit (the first two seed the accumulator alone, later ones add to
  // infinity), and zero first, second or last digits.
  std::vector<U256> scalars{U256{}};
  for (const unsigned row : {0u, 1u, 2u, 17u, 31u}) scalars.push_back(with_digit(U256{}, row, 0x5au));
  // One point precedes the last digit, so the deferred term is still zero.
  for (const unsigned row : {0u, 1u, 17u, 30u})
    scalars.push_back(with_digit(with_digit(U256{}, row, 0xa5u), 31u, 0x5au));
  for (unsigned sample = 0; sample != 48u; ++sample) {
    U256 scalar{};
    for (unsigned row = 0; row != 32u; ++row) scalar = with_digit(scalar, row, 1u + next() % 255u);
    if (sample % 4u == 1u) scalar = with_digit(scalar, sample % 3u == 2u ? 31u : sample % 3u, 0u);
    if (sample % 8u == 3u)
      for (unsigned row = 0; row != 32u; ++row)
        if (next() % 3u == 0u) scalar = with_digit(scalar, row, 0u);
    if (np_cmp(scalar, kGroupOrder) >= 0) scalar.w[7] &= 0x7fffffffu;
    scalars.push_back(scalar);
  }
  for (const U256& scalar : scalars) {
    compare(scalar, table, false, index);
    compare(scalar, table, true, index++);
  }
  // Degenerate sums: the table entry that row `row` adds equals the accumulated point (a doubling), its negation (a
  // sum at infinity), or shares only its x. The plain and deferred forms must still agree on what they store.
  for (const unsigned row : {1u, 2u, 9u, 31u}) {
    for (unsigned kind = 0; kind != 3u; ++kind) {
      U256 scalar{};
      for (unsigned r = 0; r != 32u; ++r) scalar = with_digit(scalar, r, 1u + next() % 255u);
      scalar.w[7] &= 0x7fffffffu;
      U256 lower{};
      for (unsigned r = 0; r != row; ++r) lower = with_digit(lower, r, np_window_value(scalar, 8u * r, 8u));
      const Point sum = np_affine(np_scalar_mul(lower));
      const unsigned entry = row * 255u + np_window_value(scalar, 8u * row, 8u) - 1u;
      std::vector<field::AffineTablePoint> edge = table;
      U256 other{};
      for (auto& word : other.w) word = next();
      const U256 y = kind == 0u ? sum.y : kind == 1u ? np_field_sub(np_zero(), sum.y) : np_reduce_mod(other, kFieldPrime);
      edge[entry] = {sum.x, y};
      compare(scalar, edge, false, index, true);
      compare(scalar, edge, true, index++, true);
    }
  }
  return failures ? 1 : 0;
}

// multiply_glv() on the real field: the plain and deferred forms, full and x-only, against the reference multiple.
int run_glv() {
  uint64_t state = 0x2f6b1d8c93e4a057ULL;
  const auto next = [&state] {
    state ^= state << 7;
    state ^= state >> 9;
    state ^= state << 8;
    return static_cast<uint32_t>(state);
  };
  const U256 lambda{{0x1b23bd72u, 0xdf02967cu, 0x20816678u, 0x122e22eau, 0x8812645au, 0xa5261c02u, 0xc05c30e0u,
                     0x5363ad4cu}};
  std::vector<U256> scalars{np_one(), np_sub_mod(np_zero(), np_one(), kGroupOrder), lambda,
                            np_sub_mod(np_zero(), lambda, kGroupOrder)};
  U256 small{};
  small.w[0] = 0x2ab5u;
  scalars.push_back(np_mul_mod(lambda, small, kGroupOrder));  // a zero half
  small.w[3] = 0xffffffffu;
  scalars.push_back(small);                                   // the other half zero
  for (unsigned i = 0; i != 120u; ++i) {
    U256 scalar{};
    for (uint32_t& word : scalar.w) word = next();
    if (i % 3u == 1u) scalar.w[4] = scalar.w[5] = scalar.w[6] = scalar.w[7] = 0u;
    if (i % 5u == 2u) scalar.w[0] = scalar.w[1] = 0u;
    scalars.push_back(np_reduce_mod(scalar, kGroupOrder));
  }
  unsigned failures = 0;
  for (unsigned index = 0; index != scalars.size(); ++index) {
    const U256& scalar = scalars[index];
    const Point reference = np_affine(np_generator_mul(scalar));
    for (const auto layout : {field::kGlvTable, field::kGlv6Hot12}) {
      const bool hot = layout.total_rows == kGlv6Rows;
      const auto* table = hot ? &field::kGlv6TableSentinel : &field::kGlvTableSentinel;
      for (unsigned form = 0; form != 4u; ++form) {
        const bool deferred = form & 1u, x_only = form & 2u;
        const field::CurvePoint point =
            deferred ? field::multiply_glv<false, true>(scalar, table, x_only, layout.total_rows)
                     : field::multiply_glv(scalar, table, x_only, layout.total_rows);
        bool ok = !point.infinity;
        if (ok) {
          const U256 x = np_field_mul(field::field_to_u256(point.x), np_field_inverse(field::field_to_u256(point.zz)));
          ok = np_cmp(x, reference.x) == 0;
          if (ok && !x_only) {
            const U256 y = np_field_mul(field::field_to_u256(point.y), np_field_inverse(field::field_to_u256(point.zzz)));
            ok = np_cmp(y, reference.y) == 0;
          }
        }
        if (!ok && failures++ < 8)
          std::fprintf(stderr, "glv%u multiplication mismatch: scalar %u form %u\n", layout.total_rows, index, form);
      }
    }
#ifdef MOM_NEXAPOW_SYCL_NATIVE_FIELD
    const auto* table = &field::kGlv6TableSentinel;
    const auto pub = field::affine(field::multiply_curve<kGlv6Rows, false, true>(scalar, table, field::kGlv6Hot12));
    const auto nonce = field::multiply_form(scalar, table, field::kGlv6Hot12, 3u);
    if (np_cmp(pub.x, reference.x) || np_cmp(pub.y, reference.y) || np_cmp(nonce.x, reference.x)) {
      std::fprintf(stderr, "glv6-hot12 curve mismatch: scalar %u\n", index);
      return 1;
    }
#endif
  }
  return failures ? 1 : 0;
}
} // namespace deferred

int main() {
  using namespace nexa;
  namespace field = nexa::sycl_pipeline;
  static_assert(sizeof(field::Field) == 40);
  static_assert(std::is_trivially_copyable_v<field::Field>);
#ifdef MOM_NEXAPOW_ACPP_PTX_FIELD
  assert(!field::field_uses_8x32()); // Host materialization cannot select device PTX.
#endif
  namespace jit = sycl::AdaptiveCpp_jit;
  unsigned gate_cases = 0;
  for (const int backend : {0, 1, 2}) {
    for (const int vendor : {0, 4098, 4318, 32902}) {
      for (const int arch : {-1, 0, 50, 60, 61, 62, 70, 79, 80, 120}) {
        for (unsigned mask = 0; mask < 8; ++mask) {
          jit::known = {(mask & 1u) != 0, (mask & 2u) != 0, (mask & 4u) != 0};
          jit::value = {backend, vendor, arch};
          assert(gate_fixture::field_uses_8x32() == (mask == 7 && backend == 1 && vendor == 4318 && arch >= 61));
          ++gate_cases;
        }
      }
    }
  }

  const U256 two = np_add_mod(np_one(), np_one(), kFieldPrime);
  std::vector<U256> inputs{np_zero(),
                           np_one(),
                           np_sub_mod(kFieldPrime, np_one(), kFieldPrime),
                           np_sub_mod(kFieldPrime, two, kFieldPrime),
                           np_sub_mod(kGroupOrder, np_one(), kGroupOrder),
                           np_sub_mod(kGroupOrder, two, kGroupOrder)};
  for (const unsigned bit : {25u, 26u, 31u, 32u, 63u, 64u, 127u, 128u, 254u, 255u}) {
    U256 value{};
    value.w[bit / 32] = uint32_t{1} << (bit % 32);
    inputs.push_back(np_sub_mod(value, np_one(), kFieldPrime));
    inputs.push_back(value);
    inputs.push_back(np_add_mod(value, np_one(), kFieldPrime));
  }
  uint32_t random = 0x87654321;
  for (unsigned i = 0; i < 16; ++i) {
    U256 value{};
    for (auto& word : value.w) {
      random ^= random << 13;
      random ^= random >> 17;
      random ^= random << 5;
      word = random;
    }
    inputs.push_back(np_reduce_mod(value, kFieldPrime));
  }
  const auto equal = [](const U256& a, const U256& b) { assert(np_cmp(a, b) == 0); };
  auto prime = field::field_from_u256(kFieldPrime);
  field::field_normalize(prime);
  equal(field::field_to_u256(prime), np_zero());
  U256 prime_plus_one{};
  assert(np_add_raw(kFieldPrime, np_one(), prime_plus_one) == 0);
  auto above_prime = field::field_from_u256(prime_plus_one);
  field::field_normalize_weak(above_prime);
  equal(field::field_to_u256(above_prime), np_one());
  for (unsigned i = 0; i < inputs.size(); ++i) {
    const U256 a = inputs[i], b = inputs[(i + 1) % inputs.size()];
    auto fa = field::field_from_u256(a), fb = field::field_from_u256(b);
    equal(field::field_to_u256(fa), a);
#ifdef MOM_NEXAPOW_FIELD_9X29
    for (unsigned limb = 0; limb < 10; ++limb)
      assert(fa.n[limb] <= (limb == 9 ? 0u : limb == 8 ? 0xffffffu : 0x1fffffffu));
#else
    for (unsigned limb = 0; limb < 10; ++limb) assert(fa.n[limb] <= (limb == 9 ? 0x3fffffu : 0x3ffffffu));
#endif
    auto normalized = fa;
    field::field_normalize_weak(normalized);
    field::field_normalize(normalized);
    equal(field::field_to_u256(normalized), a);
    equal(field::field_to_u256(field::field_mul(fa, fb)), np_field_mul(a, b));
    equal(field::field_to_u256(field::field_square(fa)), np_field_square(a));
    auto difference = field::field_sub(fa, fb);
    field::field_normalize_weak(difference);
    equal(field::field_to_u256(difference), np_field_sub(a, b));
    equal(field::field_to_u256(field::field_mul_sub_mul(fa, fb, fb, fb)),
          np_field_sub(np_field_mul(a, b), np_field_square(b)));
#ifdef MOM_NEXAPOW_FIELD_9X29
    equal(field::field_to_u256(field::field_difference(fa, fb)), np_field_sub(a, b));
    equal(field::field_to_u256(field::field_mul_sub(fa, fb, fb)), np_field_sub(np_field_mul(a, b), b));
    equal(field::field_to_u256(field::field_square_sub2(fa, fb, fa)),
          np_field_sub(np_field_sub(np_field_sub(np_field_square(a), b), a), a));
#endif
    equal(field::field_to_u256(field::field_inverse(fa)), np_field_inverse(a));
    if (!np_zero_p(a)) {
      equal(field::field_to_u256(field::field_mul(fa, field::field_inverse(fa))), np_one());
      assert(field::field_quadratic_residue(fa) == np_quadratic_residue(a));
    }
    const U256 ga = np_reduce_mod(a, kGroupOrder), gb = np_reduce_mod(b, kGroupOrder);
    equal(field::group_op<true>(ga, gb), np_add_mod(ga, gb, kGroupOrder));
    equal(field::group_op<false>(ga, gb), np_sub_mod(ga, gb, kGroupOrder));
    equal(field::group_mul(ga, gb), np_mul_mod(ga, gb, kGroupOrder));
  }
#ifdef MOM_NEXAPOW_FIELD_9X29
  // Every limb at the largest value its kind allows (see the bounds in sycl-pipeline.inc), then mixed patterns: a
  // column sum that left 64 bits, or a negative limb, would change the result.
  const auto reduced_limbs = [](const field::Field& value) {
    for (unsigned limb = 0; limb < 9; ++limb)
      if (value.n[limb] >= (limb == 2 ? 0x20800000u : 0x20000000u)) return false;
    return value.n[9] == 0;
  };
  for (unsigned round = 0; round < 4096; ++round) {
    field::Field reduced[3]{}, loose{};
    for (auto& value : reduced) {
      for (unsigned limb = 0; limb < 9; ++limb) {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        const uint32_t pick = random >> 29;
        value.n[limb] = !round || pick == 0 ? 0x207fffffu : pick == 1 ? 0u : pick == 2 ? 0x1fffffffu : random % 0x20800000u;
      }
    }
    for (unsigned limb = 0; limb < 9; ++limb) {
      random ^= random << 13;
      random ^= random >> 17;
      random ^= random << 5;
      loose.n[limb] = reduced[0].n[limb] + (!round || (random & 1u) ? field::kNegate[limb] : random % field::kNegate[limb]);
    }
    const U256 a = field::field_to_u256(reduced[0]), b = field::field_to_u256(reduced[1]),
               c = field::field_to_u256(reduced[2]), l = field::field_to_u256(loose);
    const field::Field results[] = {
        field::field_mul(reduced[0], reduced[1]),
        field::field_mul(reduced[0], loose),
        field::field_mul(loose, reduced[1]),
        field::field_square(reduced[0]),
        field::field_mul_sub(reduced[0], loose, reduced[1]),
        field::field_square_sub2(reduced[0], reduced[1], reduced[2]),
        field::field_mul_sub_mul(reduced[0], loose, reduced[1], reduced[2]),
        field::field_difference(loose, reduced[1]),
    };
    const U256 expected[] = {
        np_field_mul(a, b),
        np_field_mul(a, l),
        np_field_mul(l, b),
        np_field_square(a),
        np_field_sub(np_field_mul(a, l), b),
        np_field_sub(np_field_sub(np_field_sub(np_field_square(a), b), c), c),
        np_field_sub(np_field_mul(a, l), np_field_mul(b, c)),
        np_field_sub(l, b),
    };
    for (unsigned i = 0; i < 8; ++i) {
      assert(reduced_limbs(results[i]));
      equal(field::field_to_u256(results[i]), expected[i]);
    }
    equal(field::field_to_u256(field::field_sub(field::field_sub(loose, reduced[1]), reduced[2])),
          np_field_sub(np_field_sub(l, b), c));
  }
#endif
  // Fallback exponentiation defines inverse(0)=0; this does not establish a
  // zero-input contract for the PTX binary-GCD helper.
  equal(field::field_to_u256(field::field_inverse(field::field_zero())), np_zero());
  equal(field::field_to_u256(field::field_one()), np_one());
  if (deferred::run(random)) return 1;
  if (deferred::run_glv()) return 1;
  std::printf("Nexa field fallback: %zu arithmetic cases; %u reflected admission cases passed\n", inputs.size(),
              gate_cases);
}

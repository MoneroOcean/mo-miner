// Host-only differential test. Run through npm test -- host.

#include "hex-fixture.h"
#include "nexapow-host.h"
#include "test-check.h"

using test::require;

namespace mom_nexapow {
#include "../../sycl/nexapow/field-8x32-portable.inc"

// Independent Legendre-symbol oracle: exponentiate through the shared fixed power chain.
inline bool np_quadratic_residue_power(const U256& value) {
  // Since p == 3 (mod 4), value is a residue iff value^((p + 1) / 4) squares back.
  const auto chain = np_field_power_chain(value);
  U256 root = chain.x223;
  for (unsigned i = 0; i < 23; ++i) root = np_field_square(root);
  root = np_field_mul(root, chain.x22);
  for (unsigned i = 0; i < 6; ++i) root = np_field_square(root);
  root = np_field_mul(root, chain.x2);
  root = np_field_square(np_field_square(root));
  return np_cmp(np_field_square(root), value) == 0;
}

inline bool same_point(const Point& left, const Point& right) {
  if (left.infinity || right.infinity) return left.infinity == right.infinity;
  const U256 left_z2 = np_field_square(left.z);
  const U256 right_z2 = np_field_square(right.z);
  const U256 left_x = np_field_mul(left.x, right_z2);
  const U256 right_x = np_field_mul(right.x, left_z2);
  if (np_cmp(left_x, right_x) != 0) return false;
  const U256 left_z3 = np_field_mul(left_z2, left.z);
  const U256 right_z3 = np_field_mul(right_z2, right.z);
  return np_cmp(np_field_mul(left.y, right_z3), np_field_mul(right.y, left_z3)) == 0;
}

inline bool sign_reference(const uint8_t h1[32], const U256& private_key, uint8_t signature[64]) {
  if (np_zero_p(private_key) || np_cmp(private_key, kGroupOrder) >= 0) return false;
  const Point public_key = np_affine(np_scalar_mul(private_key));
  for (unsigned counter = 0; counter != 256; ++counter) {
    U256 k = np_rfc6979(np_from_be(h1), private_key, counter);
    if (np_zero_p(k) || np_cmp(k, kGroupOrder) >= 0) continue;
    const Point nonce_point = np_affine(np_scalar_mul(k));
    if (!np_quadratic_residue(nonce_point.y)) k = np_sub_mod(np_zero(), k, kGroupOrder);
    U256 challenge{};
    if (!np_challenge(nonce_point.x, public_key, h1, challenge)) return false;
    const U256 s = np_add_mod(k, np_mul_mod(challenge, private_key, kGroupOrder), kGroupOrder);
    np_to_be(nonce_point.x, signature);
    np_to_be(s, signature + 32);
    return true;
  }
  return false;
}

void check_scalar(const U256& scalar, const unsigned ordinal) {
  if (!same_point(np_scalar_mul(scalar), np_generator_mul(scalar)))
    throw std::logic_error("fixed-base mismatch for scalar " + std::to_string(ordinal));
}

// Both independent reductions must be canonical. Repeat the portable one over each half of the input.
void check_reduction(const std::array<uint32_t, 16>& input, const U256& expected) {
  U256 portable{};
  const U256 reference = np_field_reduce(input.data());
  mom_nexa_field32_portable::reduce(input.data(), portable.w);
  const auto matches = [&](const uint32_t* words) { return !std::memcmp(words, expected.w, sizeof(expected.w)); };
  constexpr auto failure = "portable reduction regression failure";
  require(matches(portable.w) && matches(reference.w) && np_cmp(portable, kFieldPrime) < 0 &&
              np_cmp(reference, kFieldPrime) < 0,
          failure);
  for (unsigned offset : {0u, 8u}) {
    auto alias = input;
    mom_nexa_field32_portable::reduce(alias.data(), alias.data() + offset);
    require(matches(alias.data() + offset), failure);
  }
}

// Recreate each input before exercising a separate output and every possible output/input alias.
// The expected value always comes from the reference implementation on the original operands.
template <typename Operation, typename... Inputs>
void checkAliases(const char* name, Operation operation, const U256& expected, const Inputs&... inputs) {
  const auto run = [&](unsigned slot, Inputs... operands) {
    U256 separate{};
    U256* destinations[] = {&separate, &operands...};
    U256& output = *destinations[slot];
    operation(output.w, operands.w...);
    return !std::memcmp(output.w, expected.w, sizeof(output.w)) && np_cmp(output, kFieldPrime) < 0;
  };
  for (unsigned slot = 0; slot <= sizeof...(inputs); ++slot) {
    if (run(slot, inputs...)) continue;
    const std::string prefix = std::string("portable ") + name;
    if (!slot) throw std::logic_error(prefix + " mismatch");
    if (sizeof...(inputs) == 1) throw std::logic_error(prefix + " in-place mismatch");
    throw std::logic_error(prefix + " output alias mismatch at " + std::to_string(slot - 1));
  }
}

// Both binary operands may also be the output itself.
void check_field_arithmetic(const U256& a, const U256& b, const U256& c, const U256& d) {
  namespace portable = mom_nexa_field32_portable;
  const U256 product = np_field_mul(a, b), squared = np_field_square(a);
  checkAliases("sub", portable::sub, np_field_sub(a, b), a, b);
  checkAliases("mul", portable::mul, product, a, b);
  checkAliases("square", portable::square, squared, a);
  checkAliases("fused", portable::mul_sub_mul, np_field_sub(product, np_field_mul(c, d)), a, b, c, d);

  U256 output = a;
  portable::sub(output.w, output.w, output.w);
  const U256 zero{};
  require(!std::memcmp(output.w, zero.w, sizeof(output.w)), "portable sub same-storage mismatch");
  output = a;
  portable::mul(output.w, output.w, output.w);
  TEST_REQUIRE(!std::memcmp(output.w, squared.w, sizeof(output.w)) && np_cmp(output, kFieldPrime) < 0);
}

// The built generator table keeps the bytes of the table that was tracked as source until 2026-12 (SHA-256 of the
// 522,240 bytes), is built once, and sampled entries are the reference ladder's multiples d * 2^(8 r) * G.
void check_generator_table() {
  uint8_t kPinned[32];
  from_hex("c70d5e79753885ee9049dfba825785d0808d4e3eef1232689afa464146936f1c", kPinned);
  const GeneratorTable& table = np_generator_table();
  uint8_t digest[32];
  static_assert(sizeof(table) == 522240, "32 windows x 255 digits x two 32-byte coordinates");
  mom_sha256::hash(reinterpret_cast<const uint8_t*>(&table), sizeof(table), digest);
  require(!std::memcmp(digest, kPinned, sizeof(digest)) && &np_generator_table() == &table,
          "generator table differs from the pinned bytes");
  for (const unsigned window : {0u, 1u, 7u, 17u, 31u})
    for (const unsigned digit : {1u, 2u, 3u, 128u, 254u, 255u}) {
      U256 scalar{};
      scalar.w[window / 4u] = digit << (8u * (window % 4u));
      const Point expected = np_affine(np_scalar_mul(scalar));
      if (np_cmp(table[window][digit - 1u][0], expected.x) || np_cmp(table[window][digit - 1u][1], expected.y))
        throw std::logic_error("generator table entry " + std::to_string(window) + "/" + std::to_string(digit) +
                               " differs from the reference ladder");
    }
}

} // namespace mom_nexapow

static void run() {
  using namespace mom_nexapow;
  unsigned ordinal = 0;
  check_generator_table();
  std::array<uint32_t, 16> input{};
  check_reduction(input, {});
  std::copy_n(kFieldPrime.w, 8, input.begin());
  check_reduction(input, {});
  input = {};
  input[8] = 1;
  check_reduction(input, U256{{977u, 1u}});
  // For B=2^32 and C=B+977, (2^512-1) mod p = C^2-1.
  input.fill(UINT32_MAX);
  check_reduction(input, U256{{977u * 977u - 1u, 2u * 977u, 1u}});
  // The first correction wraps to 2^64-1, so the final correction must carry into word 2.
  input[0] = 0u - (977u * 977u - 977u + 1u);
  input[1] = 0u - 2u * 977u;
  check_reduction(input, U256{{976u, 1u, 1u}});

  U256 window_scalar{
      {0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u, 0x0f1e2d3cu, 0x4b5a6978u, 0x8796a5b4u, 0xc3d2e1f0u}};
  for (unsigned low = 0; low != 256; ++low)
    for (unsigned width = 1; width <= 32 && low + width <= 256; ++width) {
      unsigned expected = 0;
      for (unsigned bit = 0; bit != width; ++bit)
        expected |= ((window_scalar.w[(low + bit) >> 5] >> ((low + bit) & 31u)) & 1u) << bit;
      if (np_window_value(window_scalar, low, width) != expected)
        throw std::logic_error("window extraction mismatch at " + std::to_string(low) + "/" + std::to_string(width));
    }
  for (unsigned low : {0u, 1u, 2u, 3u, 15u, 16u}) check_scalar(U256{{low}}, ordinal++);
  const U256 edges[] = {
      {0, 0, 0, 0, 0, 0, 0, 0x80000000u},
      {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0x7fffffffu},
      {0xd0364140u, 0xbfd25e8cu, 0xaf48a03bu, 0xbaaedce6u, 0xfffffffeu, 0xffffffffu, 0xffffffffu, 0xffffffffu},
      {0xd0364141u, 0xbfd25e8cu, 0xaf48a03bu, 0xbaaedce6u, 0xfffffffeu, 0xffffffffu, 0xffffffffu, 0xffffffffu},
  };
  for (const auto& edge : edges) check_scalar(edge, ordinal++);

  uint32_t zero[8]{}, one[8]{1}, negative_one[8];
  mom_nexa_field32_portable::mul_sub_mul(negative_one, zero, zero, one, one);
  const U256 expected_negative_one = np_field_sub(np_zero(), np_one());
  require(!std::memcmp(negative_one, expected_negative_one.w, sizeof(negative_one)),
          "portable 8x32 fused subtraction underflow mismatch");
  for (unsigned i = 1; i <= 64; ++i) check_scalar(U256{{i}}, ordinal++);

  const U256 directed[] = {np_zero(), np_one(), U256{{UINT32_MAX}}, expected_negative_one};
  for (const auto& a : directed)
    for (const auto& b : directed) check_field_arithmetic(a, b, b, a);

  uint64_t random_state = 0x4f1bbcdc3a7e91d5ULL;
  for (unsigned sample = 0; sample < 1024; ++sample) {
    U256 value = sampleValue(random_state), other = sampleValue(random_state);
    U256 third = sampleValue(random_state), fourth = sampleValue(random_state);
    std::array<uint32_t, 16> reduction_input{};
    for (unsigned i = 0; i < 8; ++i) {
      reduction_input[i] = value.w[i];
      reduction_input[8u + i] = other.w[i];
    }
    const U256 reduction_expected = np_field_reduce(reduction_input.data());
    check_reduction(reduction_input, reduction_expected);
    value = np_reduce_mod(value, kFieldPrime);
    other = np_reduce_mod(other, kFieldPrime);
    third = np_reduce_mod(third, kFieldPrime);
    fourth = np_reduce_mod(fourth, kFieldPrime);
    check_field_arithmetic(value, other, third, fourth);
    if (np_quadratic_residue(value) != np_quadratic_residue_power(value))
      throw std::logic_error("binary Jacobi mismatch for field value " + std::to_string(sample));
  }
  for (unsigned sample = 0; sample < 24; ++sample) {
    U256 scalar = np_reduce_mod(sampleValue(random_state), kGroupOrder);
    if (np_zero_p(scalar)) scalar = np_one();
    check_scalar(scalar, ordinal++);
  }

  uint8_t messages[2][32]{}, private_bytes[2][32]{};
  private_bytes[0][31] = 1;
  from_hex("00112233445566778899aabbccddeeff1032547698badcfe0123456789abcdef", messages[1]);
  from_hex("123456789abcdef0112233445566778899aabbccddeeff001020304050607080", private_bytes[1]);
  for (unsigned i = 0; i < 2; ++i) {
    const U256 private_key = np_from_be(private_bytes[i]);
    uint8_t optimized[64]{}, reference[64]{};
    if (np_sign(messages[i], private_key, optimized) != sign_reference(messages[i], private_key, reference) ||
        std::memcmp(optimized, reference, sizeof(optimized)) != 0)
      throw std::logic_error("RFC6979 signature mismatch for vector " + std::to_string(i));
  }
  // The device hash stage's multiply-add additions (mom_sha256::MultiplyAddOps) give the plain RFC6979 nonces.
  for (unsigned sample = 0; sample < 256; ++sample) {
    const U256 message = sampleValue(random_state), key = sampleValue(random_state);
    const unsigned counter = sample % 3u;
    const U256 multiply_add = np_rfc6979(message, key, counter, mom_sha256::MultiplyAddOps{});
    if (np_cmp(multiply_add, np_rfc6979(message, key, counter)) != 0)
      throw std::logic_error("multiply-add RFC6979 mismatch for sample " + std::to_string(sample));
  }
}

int main() { return run_checked_test("nexapow fixed-base differential tests passed", run); }

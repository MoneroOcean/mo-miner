// Host-only test of the GLV split and signed-digit recoding of the staged NexaPoW fixed-base table. Run through
// npm test -- host.

#include "nexapow-host.h"
#include "test-check.h"

using test::require;

namespace mom_nexapow {
#include "../../sycl/nexapow/glv.inc"

inline U256 half_value(const GlvHalf& half) {
  U256 magnitude{};
  for (unsigned i = 0; i != 4; ++i) magnitude.w[i] = half.w[i];
  return half.negative ? np_sub_mod(np_zero(), magnitude, kGroupOrder) : magnitude;
}

struct Totals {
  unsigned long long cases = 0;
  uint32_t top = 0, top_carry = 0; // the largest magnitude's top window and the last row's digit
};

// The halves recombine to k modulo n, the digits to the halves, and every digit fits its table row.
void check_scalar(const U256& k, Totals& totals) {
  GlvHalf halves[2];
  glv_split(k, halves[0], halves[1]);
  const U256 sum =
      np_add_mod(half_value(halves[0]), np_mul_mod(kLambda, half_value(halves[1]), kGroupOrder), kGroupOrder);
  const U256 expected = np_reduce_mod(k, kGroupOrder);
  require(np_cmp(sum, expected) == 0, "GLV halves do not recombine to the scalar");
  for (const GlvHalf& half : halves) {
    U256 magnitude{};
    for (unsigned i = 0; i != 4; ++i) magnitude.w[i] = half.w[i];
    for (const uint32_t rows : {kGlvRows, kGlv6Rows}) {
      U256 rebuilt{};
      uint32_t carry = 0;
      for (uint32_t row = 0; row != rows; ++row) {
        const int32_t digit = glv_digit(half, row, rows, carry);
        const uint32_t size = digit < 0 ? 0u - static_cast<uint32_t>(digit) : static_cast<uint32_t>(digit);
        if (size > glv_entries(row, rows) || (row + 1u == rows && digit < 0))
          throw std::logic_error("GLV digit " + std::to_string(digit) + " outside row " + std::to_string(row));
        if (row + 1u == rows && size > totals.top_carry) totals.top_carry = size;
        U256 term{}; // |digit| * 2^start
        const uint64_t shifted = static_cast<uint64_t>(size) << (glv_start(row, rows) & 31u);
        term.w[glv_start(row, rows) >> 5] = static_cast<uint32_t>(shifted);
        term.w[(glv_start(row, rows) >> 5) + 1u] = static_cast<uint32_t>(shifted >> 32);
        if (digit < 0) np_sub_raw(rebuilt, term, rebuilt);
        else np_add_raw(rebuilt, term, rebuilt);
      }
      require(np_cmp(rebuilt, magnitude) == 0, "GLV digits do not rebuild the half");
    }
    if (half.w[3] > totals.top) totals.top = half.w[3];
    // Below 0.636 * 2^128 (0.6353 plus the quotient error): the table's last row depends on it.
    require(half.w[3] < 0xa2d0e560u, "GLV half above 0.636 * 2^128");
  }
  ++totals.cases;
}

} // namespace mom_nexapow

static int run() {
  using namespace mom_nexapow;
  Totals totals;
  // lambda (x, y) = (beta x, y)
  {
    const Point point = np_affine(np_scalar_mul(kLambda));
    require(np_cmp(point.x, np_field_mul(kGeneratorX, kGlvBeta)) == 0 && np_cmp(point.y, kGeneratorY) == 0,
            "GLV beta does not match lambda");
  }
  const U256 one = np_one(), order_minus_one = np_sub_mod(np_zero(), one, kGroupOrder);
  std::vector<U256> scalars{one,
                            order_minus_one,
                            np_sub_mod(order_minus_one, one, kGroupOrder),
                            kLambda,
                            np_sub_mod(np_zero(), kLambda, kGroupOrder),
                            np_mul_mod(kLambda, kLambda, kGroupOrder)};
  for (unsigned shift = 0; shift != 8; ++shift) {
    U256 value{};
    value.w[shift] = 0xffffffffu;
    scalars.push_back(value);
    U256 high{};
    for (unsigned i = 0; i <= shift; ++i) high.w[i] = 0xffffffffu;
    scalars.push_back(high);
  }
  U256 all_ones{};
  for (uint32_t& word : all_ones.w) word = 0xffffffffu;
  scalars.push_back(all_ones);
  scalars.push_back(U256{{0, 0, 0, 0, 0, 0, 0, 0x80000000u}});
  try {
    for (const U256& scalar : scalars) check_scalar(scalar, totals);
  } catch (const std::logic_error& error) { return test::failure("%s\nscalar %llu\n", error.what(), totals.cases); }
  // The scalars the staged table check uses.
  for (const U256& k : glv_check_scalars(4096)) check_scalar(k, totals);
  // lambda b with a small b has a zero half; a below 2^128 has none.
  for (uint32_t b = 1; b != 1000; ++b) {
    U256 small{};
    small.w[0] = b;
    check_scalar(small, totals);
    check_scalar(np_mul_mod(kLambda, small, kGroupOrder), totals);
    GlvHalf a, c;
    glv_split(np_mul_mod(kLambda, small, kGroupOrder), a, c);
    require(!(a.w[0] | a.w[1] | a.w[2] | a.w[3]) && c.w[0] == b && !c.negative, "GLV split of lambda b is not (0, b)");
  }
  uint64_t state = 0x6c1f93a24be0d775ULL;
  for (unsigned long long sample = 0; sample != 2000000ULL; ++sample) {
    U256 k = sampleValue(state);
    if (sample & 1u) k = np_reduce_mod(k, kGroupOrder);
    check_scalar(k, totals);
  }
  // Table rows: offsets are contiguous and the point count is the table's.
  for (const uint32_t rows : {kGlvRows, kGlv6Rows}) {
    uint32_t start = 0, offset = 0;
    for (uint32_t row = 0; row != rows; ++row) {
      require(glv_start(row, rows) == start && glv_offset(row, rows) == offset, "GLV rows are not contiguous");
      start += glv_bits(row, rows);
      offset += glv_entries(row, rows);
    }
    if (start != 128u || offset != glv_points(rows)) return 1;
  }
  std::printf("nexapow GLV tests passed (%llu scalars, top word %08x, last digit %u of %u)\n", totals.cases, totals.top,
              totals.top_carry, kGlvLastEntries);
  return 0;
}

int main() { return run_checked_main(run); }

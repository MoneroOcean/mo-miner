// Host-only test of the GLV split and signed-digit recoding of the staged NexaPoW fixed-base table. Run through
// npm test -- host.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../../sycl/sha256.h"

namespace mom_nexapow {
#include "../../sycl/nexapow/device.inc"
#include "../../sycl/nexapow/glv.inc"

constexpr U256 kLambda{{0x1b23bd72u, 0xdf02967cu, 0x20816678u, 0x122e22eau, 0x8812645au, 0xa5261c02u, 0xc05c30e0u,
                        0x5363ad4cu}};

inline uint64_t next_random(uint64_t& state) {
  state ^= state << 7;
  state ^= state >> 9;
  state ^= state << 8;
  return state;
}

inline U256 half_value(const GlvHalf& half) {
  U256 magnitude{};
  for (unsigned i = 0; i != 4; ++i) magnitude.w[i] = half.w[i];
  return half.negative ? np_sub_mod(np_zero(), magnitude, kGroupOrder) : magnitude;
}

struct Totals {
  unsigned long long cases = 0;
  uint32_t top = 0, top_carry = 0;  // the largest magnitude's top window and the last row's digit
};

// The halves recombine to k modulo n, the digits to the halves, and every digit fits its table row.
int check_scalar(const U256& k, Totals& totals) {
  GlvHalf halves[2];
  glv_split(k, halves[0], halves[1]);
  const U256 sum = np_add_mod(half_value(halves[0]), np_mul_mod(kLambda, half_value(halves[1]), kGroupOrder), kGroupOrder);
  const U256 expected = np_reduce_mod(k, kGroupOrder);
  if (np_cmp(sum, expected) != 0) {
    std::fputs("GLV halves do not recombine to the scalar\n", stderr);
    return 1;
  }
  for (const GlvHalf& half : halves) {
    U256 magnitude{};
    for (unsigned i = 0; i != 4; ++i) magnitude.w[i] = half.w[i];
    for (const uint32_t rows : {kGlvRows, kGlv6Rows}) {
      U256 rebuilt{};
      uint32_t carry = 0;
      for (uint32_t row = 0; row != rows; ++row) {
        const int32_t digit = glv_digit(half, row, rows, carry);
        const uint32_t size = digit < 0 ? 0u - static_cast<uint32_t>(digit) : static_cast<uint32_t>(digit);
        if (size > glv_entries(row, rows) || (row + 1u == rows && digit < 0)) {
          std::fprintf(stderr, "GLV digit %d outside row %u\n", digit, row);
          return 1;
        }
        if (row + 1u == rows && size > totals.top_carry) totals.top_carry = size;
        U256 term{};  // |digit| * 2^start
        const uint64_t shifted = static_cast<uint64_t>(size) << (glv_start(row, rows) & 31u);
        term.w[glv_start(row, rows) >> 5] = static_cast<uint32_t>(shifted);
        term.w[(glv_start(row, rows) >> 5) + 1u] = static_cast<uint32_t>(shifted >> 32);
        if (digit < 0) np_sub_raw(rebuilt, term, rebuilt);
        else np_add_raw(rebuilt, term, rebuilt);
      }
      if (np_cmp(rebuilt, magnitude) != 0) {
        std::fputs("GLV digits do not rebuild the half\n", stderr);
        return 1;
      }
    }
    if (half.w[3] > totals.top) totals.top = half.w[3];
    // Below 0.636 * 2^128 (0.6353 plus the quotient error): the table's last row depends on it.
    if (half.w[3] >= 0xa2d0e560u) {
      std::fputs("GLV half above 0.636 * 2^128\n", stderr);
      return 1;
    }
  }
  ++totals.cases;
  return 0;
}

}  // namespace mom_nexapow

int main() {
  using namespace mom_nexapow;
  Totals totals;
  // lambda (x, y) = (beta x, y)
  {
    const Point point = np_affine(np_scalar_mul(kLambda));
    if (np_cmp(point.x, np_field_mul(kGeneratorX, kGlvBeta)) != 0 || np_cmp(point.y, kGeneratorY) != 0) {
      std::fputs("GLV beta does not match lambda\n", stderr);
      return 1;
    }
  }
  const U256 one = np_one(), order_minus_one = np_sub_mod(np_zero(), one, kGroupOrder);
  U256 scalars[32]{};
  unsigned count = 0;
  const auto put = [&](const U256& k) { scalars[count++] = k; };
  put(one);
  put(order_minus_one);
  put(np_sub_mod(order_minus_one, one, kGroupOrder));
  put(kLambda);
  put(np_sub_mod(np_zero(), kLambda, kGroupOrder));
  put(np_mul_mod(kLambda, kLambda, kGroupOrder));
  for (unsigned shift = 0; shift != 8; ++shift) {
    U256 value{};
    value.w[shift] = 0xffffffffu;
    put(value);
    U256 high{};
    for (unsigned i = 0; i <= shift; ++i) high.w[i] = 0xffffffffu;
    put(high);
  }
  U256 all_ones{};
  for (uint32_t& word : all_ones.w) word = 0xffffffffu;
  put(all_ones);
  put(U256{{0, 0, 0, 0, 0, 0, 0, 0x80000000u}});
  for (unsigned i = 0; i != count; ++i)
    if (check_scalar(scalars[i], totals)) { std::fprintf(stderr, "scalar %u\n", i); return 1; }
  for (const U256& k : glv_check_scalars(4096))  // the scalars the staged table check uses
    if (check_scalar(k, totals)) return 1;
  // lambda b with a small b has a zero half; a below 2^128 has none.
  for (uint32_t b = 1; b != 1000; ++b) {
    U256 small{};
    small.w[0] = b;
    if (check_scalar(small, totals) || check_scalar(np_mul_mod(kLambda, small, kGroupOrder), totals)) return 1;
    GlvHalf a, c;
    glv_split(np_mul_mod(kLambda, small, kGroupOrder), a, c);
    if (a.w[0] | a.w[1] | a.w[2] | a.w[3] || c.w[0] != b || c.negative) {
      std::fputs("GLV split of lambda b is not (0, b)\n", stderr);
      return 1;
    }
  }
  uint64_t state = 0x6c1f93a24be0d775ULL;
  for (unsigned long long sample = 0; sample != 2000000ULL; ++sample) {
    U256 k{};
    for (uint32_t& word : k.w) word = static_cast<uint32_t>(next_random(state));
    if (sample & 1u) k = np_reduce_mod(k, kGroupOrder);
    if (check_scalar(k, totals)) return 1;
  }
  // Table rows: offsets are contiguous and the point count is the table's.
  for (const uint32_t rows : {kGlvRows, kGlv6Rows}) {
    uint32_t start = 0, offset = 0;
    for (uint32_t row = 0; row != rows; ++row) {
      if (glv_start(row, rows) != start || glv_offset(row, rows) != offset) {
        std::fputs("GLV rows are not contiguous\n", stderr);
        return 1;
      }
      start += glv_bits(row, rows);
      offset += glv_entries(row, rows);
    }
    if (start != 128u || offset != glv_points(rows)) return 1;
  }
  std::printf("nexapow GLV tests passed (%llu scalars, top word %08x, last digit %u of %u)\n", totals.cases, totals.top,
              totals.top_carry, kGlvLastEntries);
  return 0;
}

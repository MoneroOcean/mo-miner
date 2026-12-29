// Host-only differential regression for the operation selector in the XelisHashV3 kernel.
#define MOM_XELISHASHV3_HOST_TEST 1
#include "../../sycl/xelishashv3/xelishashv3.cpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>

namespace {

using U128 = unsigned __int128;

struct Input {
  uint64_t a, b, c, result;
  uint32_t r, i, j;
};

U128 combine(uint64_t hi, uint64_t lo) { return (static_cast<U128>(hi) << 64) | lo; }

uint64_t isqrt_reference(uint64_t value) {
  uint64_t root = static_cast<uint64_t>(std::sqrt(static_cast<long double>(value)));
  while (static_cast<U128>(root) * root > value) { --root; }
  while (static_cast<U128>(root + 1) * (root + 1) <= value) { ++root; }
  return root;
}

uint64_t rotl_reference(uint64_t value, uint32_t count) {
  const uint32_t shift = count & 63;
  return (value << shift) | (value >> ((64 - shift) & 63));
}

uint64_t murmur_reference(uint64_t value) {
  value ^= value >> 55;
  value *= 0xff51afd7ed558ccdULL;
  value ^= value >> 32;
  value *= 0xc4ceb9fe1a85ec53ULL;
  return value ^ (value >> 15);
}

uint64_t modpow_reference(uint64_t base, uint64_t exp, uint64_t mod) {
  mod += mod == 0;
  if (mod == 1) return 0;
  base %= mod;
  if (base < 2) return base;
  if (!exp) return 1;
  uint64_t out = 1;
  while (exp) {
    if (exp & 1) out = static_cast<uint64_t>(static_cast<U128>(out) * base % mod);
    exp >>= 1;
    if (exp) base = static_cast<uint64_t>(static_cast<U128>(base) * base % mod);
  }
  return out;
}

uint64_t reference(uint32_t op, const Input& in) {
  const uint64_t t0 = rotl_reference(in.result, in.r);
  const uint64_t i = in.i, j = in.j;
  switch (op) {
  case 0:
    return static_cast<uint64_t>(combine(in.a + i, isqrt_reference(in.b + j)) %
                                 static_cast<U128>(murmur_reference(in.c ^ in.result ^ i ^ j) | 1));
  case 1: {
    const uint64_t divisor = isqrt_reference(in.b | 2);
    return rotl_reference((in.c + i) % divisor, in.i + in.j) * isqrt_reference(in.a + j);
  }
  case 2: return isqrt_reference(in.a + i) * isqrt_reference(in.c + j) ^ (in.b + i + j);
  case 3: return (in.a + in.b) * in.c;
  case 4: return (in.b - in.c) * in.a;
  case 5: return in.c - in.a + in.b;
  case 6: return in.a - in.b + in.c;
  case 7: return in.b * in.c + in.a;
  case 8: return in.c * in.a + in.b;
  case 9: return in.a * in.b * in.c;
  case 10: return static_cast<uint64_t>(combine(in.a, in.b) % static_cast<U128>(in.c | 1));
  case 11: {
    const U128 t1 = combine(in.b, in.c), t2 = combine(t0, in.a | 2);
    return t2 > t1 ? in.c : static_cast<uint64_t>(t1 % t2);
  }
  case 12: return static_cast<uint64_t>(combine(in.c, in.a) / static_cast<U128>(in.b | 4));
  case 13: {
    const U128 t1 = combine(t0, in.b), t2 = combine(in.a, in.c | 8);
    return t1 > t2 ? static_cast<uint64_t>(t1 / t2) : in.a ^ in.b;
  }
  case 14: return static_cast<uint64_t>((combine(in.b, in.a) * in.c) >> 64);
  case 15:
    return static_cast<uint64_t>(
        (combine(in.a, in.c) * combine(in.result >> (in.r & 63) | in.result << ((64 - (in.r & 63)) & 63), in.b)) >> 64);
  default: return 0;
  }
}

template <bool Fp64> bool check(uint32_t op, const Input& in, const double* lut, uint64_t case_number) {
  const uint64_t expected = reference(op, in);
  const uint64_t actual =
      mom_xelishashv3::operation<false, Fp64>(op, in.a, in.b, in.c, in.r, in.result, in.i, in.j, Fp64 ? lut : nullptr);
  // The NVPTX form with one shared division for both division groups must agree on every input.
  const uint64_t merged = mom_xelishashv3::operation_merged(op, in.a, in.b, in.c, in.r, in.result, in.i, in.j);
  if (expected == actual && expected == merged) return true;
  std::cerr << "operation fp64=" << Fp64 << ' ' << op << " mismatch at case " << case_number << ": a=0x" << std::hex
            << in.a << " b=0x" << in.b << " c=0x" << in.c << " result=0x" << in.result << " r=" << std::dec << in.r
            << " i=" << in.i << " j=" << in.j << " expected=0x" << std::hex << expected << " actual=0x" << actual
            << " merged=0x" << merged << std::dec << '\n';
  return false;
}

// The 128-bit helpers define a zero divisor as one and return the low word of each result.
struct Division {
  U128 numerator, divisor;
  uint64_t case_number;

  bool matches(const char* name, uint64_t q, uint64_t r) const {
    const U128 effective = divisor ? divisor : 1;
    const uint64_t expected_q = numerator / effective, expected_r = numerator % effective;
    if (q == expected_q && r == expected_r) return true;
    std::cerr << name << " mismatch at case " << case_number << ": hi=0x" << std::hex
              << uint64_t(numerator >> 64) << " lo=0x" << uint64_t(numerator)
              << " divisor_hi=0x" << uint64_t(divisor >> 64) << " divisor_lo=0x" << uint64_t(divisor)
              << " expected_q=0x" << expected_q << " actual_q=0x" << q << " expected_r=0x" << expected_r
              << " actual_r=0x" << r << std::dec << '\n';
    return false;
  }
};

bool check_divmod64(uint64_t numerator, uint64_t divisor, uint64_t case_number) {
  if (!divisor) {
    std::cerr << "divmod64 zero divisor at case " << case_number << '\n';
    return false;
  }
  uint64_t q, r;
  mom_xelishashv3::divmod64(numerator, divisor, q, r);
  return Division{numerator, divisor, case_number}.matches("divmod64", q, r);
}

bool check_divmod128_fallback(uint64_t hi, uint64_t lo, uint64_t divisor, uint64_t case_number) {
  const Division expected{combine(hi, lo), divisor, case_number};
  uint64_t fast_q, fast_r, preinv_q, preinv_r, newton_q, newton_r;
  mom_xelishashv3::divmod128_fast<false, false>(hi, lo, divisor, fast_q, fast_r);
  mom_xelishashv3::divmod128_preinv(hi, lo, divisor, preinv_q, preinv_r);
  mom_xelishashv3::divmod128_newton<false, false>(hi, lo, divisor, nullptr, newton_q, newton_r);
  return expected.matches("divmod128_preinv", preinv_q, preinv_r) &&
         expected.matches("divmod128_fast fp64=0", fast_q, fast_r) &&
         expected.matches("divmod128_newton fp64=0", newton_q, newton_r);
}

bool check_div96_fallback(uint64_t r, uint32_t x, uint64_t divisor, uint64_t case_number) {
  const U128 numerator = (static_cast<U128>(r) << 32) | x;
  uint64_t actual_r;
  const uint32_t actual_q = mom_xelishashv3::div96<false, false>(r, x, divisor, 0, actual_r);
  return numerator / divisor <= UINT32_MAX &&
         Division{numerator, divisor, case_number}.matches("div96 fp64=0", actual_q, actual_r);
}

bool check_divmod128_by128_fallback(U128 numerator, U128 divisor, uint64_t case_number) {
  uint64_t q, r;
  mom_xelishashv3::divmod128_by128<false, false>(numerator >> 64, numerator, divisor >> 64, divisor, nullptr, q, r);
  return Division{numerator, divisor, case_number}.matches("divmod128_by128 fp64=0", q, r);
}

bool check_mul_hi64_portable(uint64_t a, uint64_t b, uint64_t case_number) {
  const uint64_t expected = static_cast<uint64_t>((static_cast<U128>(a) * b) >> 64);
  const uint64_t actual = mom_xelishashv3::mul_hi64_portable(a, b);
  if (actual == expected) return true;
  std::cerr << "mul_hi64_portable mismatch at case " << case_number << ": a=0x" << std::hex << a << " b=0x" << b
            << " expected=0x" << expected << " actual=0x" << actual << std::dec << '\n';
  return false;
}

bool check_modpow(uint64_t base, uint64_t exp, uint64_t mod, uint64_t case_number) {
  const uint64_t expected = modpow_reference(base, exp, mod);
  const uint64_t fp64 = mom_xelishashv3::modpow<false, true>(base, exp, mod);
  const uint64_t integer = mom_xelishashv3::modpow<false, false>(base, exp, mod);
  if (expected == fp64 && expected == integer) return true;
  std::cerr << "modpow mismatch at case " << case_number << ": base=0x" << std::hex << base
            << " exp=0x" << exp << " mod=0x" << mod << " expected=0x" << expected << " fp64=0x" << fp64
            << " integer=0x" << integer << std::dec << '\n';
  return false;
}

struct DirectFacts {
  uint64_t mod64_cases = 0, mod64_mismatches = 0;
  uint64_t divmod128_cases = 0, divmod128_mismatches = 0, domain_failures = 0;
};

void direct_divmod128(DirectFacts& f, U128 n, uint64_t d, const double* lut) {
  ++f.divmod128_cases;
  uint64_t actual_q, actual_r;
  mom_xelishashv3::divmod128_newton<>(static_cast<uint64_t>(n >> 64), static_cast<uint64_t>(n), d, lut, actual_q,
                                      actual_r);
  const U128 expected_q = n / d, expected_r = n % d;
  f.divmod128_mismatches +=
      actual_q != static_cast<uint64_t>(expected_q) || actual_r != static_cast<uint64_t>(expected_r);
}

// Exercise both sides of the divisor and of a second exact multiple.
std::array<U128, 10> division_edges(U128 d, U128 multiple) {
  return {0, 1, d - 1, d, d + 1, multiple - 1, multiple, multiple + 1, UINT64_MAX - 1, UINT64_MAX};
}

constexpr std::array<uint64_t, 3> low_words = {0, 1, UINT64_MAX};

void direct_divisor(DirectFacts& f, uint64_t d, const double* lut) {
  if (d <= UINT32_MAX) {
    ++f.domain_failures;
    return;
  }
  constexpr uint64_t max64 = UINT64_MAX;
  constexpr U128 max128 = ~U128(0);
  const U128 largest = (max64 / d) * d;
  // Wide intermediates keep the value just above UINT64_MAX out of the 64-bit cases.
  for (U128 value : division_edges(d, largest)) {
    if (value > max64) continue;
    ++f.mod64_cases;
    f.mod64_mismatches += mom_xelishashv3::mod64_newton<>(uint64_t(value), d, lut) != value % d;
  }

  const std::array<uint64_t, 4> quotients = {{0, 1, max64 - 1, max64}};
  const std::array<uint64_t, 3> remainders = {{0, 1, d - 1}};
  for (uint64_t q : quotients) {
    const U128 product = static_cast<U128>(q) * d;
    for (uint64_t r : remainders)
      if (product <= max128 - r) direct_divmod128(f, product + r, d, lut);
  }
  const std::array<uint64_t, 4> high_words = {{0, d - 1, d, max64}};
  for (uint64_t hi : high_words)
    for (uint64_t lo : low_words) direct_divmod128(f, combine(hi, lo), d, lut);
}

DirectFacts run_direct_checks(const double* lut) {
  constexpr uint64_t base = UINT64_C(1) << 32;
  DirectFacts f;
  for (uint64_t d = base; d <= base + 4096; ++d) direct_divisor(f, d, lut);
  for (unsigned bit = 33; bit < 64; ++bit) {
    const uint64_t power = UINT64_C(1) << bit;
    direct_divisor(f, power - 1, lut);
    direct_divisor(f, power, lut);
    if (power != UINT64_MAX) direct_divisor(f, power + 1, lut);
  }
  direct_divisor(f, UINT64_MAX - 1, lut);
  direct_divisor(f, UINT64_MAX, lut);
  return f;
}

struct ModPowInput {
  uint64_t base, exp, mod;
};

// Both sides of the sign bit and the transition to the high word recur in all three suites.
constexpr uint64_t sign32 = UINT64_C(1) << 31;
constexpr uint64_t word32 = UINT64_C(1) << 32;
constexpr uint64_t sign64 = UINT64_C(1) << 63;

bool run_integer_carry_checks() {
  constexpr uint64_t WORD_EDGES[] = {0, 1, word32 - 1, word32, sign64 - 1, sign64, UINT64_MAX - 1, UINT64_MAX};
  uint64_t multiply_cases = 0;
  for (uint64_t a : WORD_EDGES)
    for (uint64_t b : WORD_EDGES)
      if (!check_mul_hi64_portable(a, b, multiply_cases++)) return false;

  std::mt19937_64 random(0x6d756c6869636172ULL);
  for (uint64_t n = 0; n < 20000; ++n) {
    const uint64_t a = random(), b = random();
    if (!check_mul_hi64_portable(a, b, multiply_cases++)) return false;
  }

  // These two estimates need a quotient correction, with and without a carry in r + v1.
  uint64_t division_cases = 0;
  if (!check_divmod128_by128_fallback(combine(2, 1), combine(1, 1), division_cases++) ||
      !check_divmod128_by128_fallback(combine(5, UINT64_MAX - 3), combine(1, UINT64_MAX), division_cases++))
    return false;

  constexpr U128 max128 = ~static_cast<U128>(0);
  for (unsigned bit = 0; bit < 64; ++bit) {
    for (uint64_t low : low_words) {
      const U128 divisor = combine(UINT64_C(1) << bit, low);
      const U128 largest_multiple = (max128 / divisor) * divisor;
      // largest_multiple + 1 may wrap, so take the lower neighbor and the absolute maximum.
      for (U128 numerator : {divisor - 1, divisor, divisor + 1, largest_multiple - 1, largest_multiple, max128})
        if (!check_divmod128_by128_fallback(numerator, divisor, division_cases++)) return false;
    }
  }
  std::cout << "XelisHashV3 integer carry regression passed: " << multiply_cases << " portable multiply cases, "
            << division_cases << " divmod128_by128 cases\n";
  return true;
}

bool run_integer_fallback_checks() {
  constexpr uint64_t DIVISORS[] = {
      0, 1, 2, 3,
      sign32 - 1, sign32,
      word32 - 1, word32, word32 + 1,
      sign64 - 1, sign64, sign64 + 1,
      UINT64_MAX - 1, UINT64_MAX,
  };
  constexpr uint64_t LOW_WORDS[] = {0, 1, UINT64_C(0x0123456789abcdef), UINT64_MAX};
  uint64_t div_cases = 0;
  for (const uint64_t divisor : DIVISORS) {
    const uint64_t effective = divisor ? divisor : 1;
    const uint64_t next = effective == UINT64_MAX ? effective : effective + 1;
    const uint64_t high_words[] = {0, effective - 1, effective, next, UINT64_MAX};
    for (uint64_t hi : high_words)
      for (uint64_t lo : LOW_WORDS)
        if (!check_divmod128_fallback(hi, lo, divisor, div_cases++)) return false;
  }

  // Normalized d with r/(d >> 32) two high: the fallback must apply both overestimate corrections.
  if (!check_div96_fallback(UINT64_C(0x7fffffff80000000), 0, UINT64_C(0x80000000ffffffff), 0)) return false;

  constexpr std::array<ModPowInput, 18> MODPOW_EDGES = {{
      {0, 0, 0},
      {0, 0, 1},
      {1, 0, 0},
      {1, 0, 1},
      {0, 1, 2},
      {2, 0, 3},
      {2, 1, 3},
      {3, 2, 5},
      {UINT64_MAX, UINT64_MAX, UINT64_MAX},
      {UINT64_MAX, 1, 2},
      {UINT64_MAX, 2, sign64},
      {sign64, UINT64_MAX, UINT64_MAX - 1},
      {UINT64_C(0x0123456789abcdef), UINT64_C(0xfedcba9876543210), 7},
      {UINT64_C(0x0123456789abcdef), 0, word32},
      {word32 + 1, 3, word32},
      {sign64 - 1, 17, sign64 + 1},
      {sign64 + 1, 31, sign64 - 1},
      {UINT64_MAX - 1, UINT64_MAX, UINT64_MAX - 2},
  }};
  uint64_t modpow_cases = 0;
  for (const ModPowInput& input : MODPOW_EDGES) {
    if (!check_modpow(input.base, input.exp, input.mod, modpow_cases++)) return false;
  }

  constexpr uint64_t RANDOM_FALLBACK_CASES = 20000;
  std::mt19937_64 random(0x4d4f4d58454c4953ULL);
  for (uint64_t n = 0; n < RANDOM_FALLBACK_CASES; ++n) {
    // Consume the same random word even when injecting a zero or one.
    const auto next_divisor = [&] {
      const uint64_t value = random();
      return (n & 7) < 2 ? (n & 7) : value;
    };
    const uint64_t divisor = next_divisor(), hi = random(), lo = random();
    if (!check_divmod128_fallback(hi, lo, divisor, div_cases++)) return false;
    const uint64_t mod = next_divisor(), base = random(), exp = random();
    if (!check_modpow(base, exp, mod, modpow_cases++)) return false;
  }
  std::cout << "XelisHashV3 integer fallback regression passed: " << div_cases << " divmod128 cases, " << modpow_cases
            << " modpow cases\n";
  return true;
}

} // namespace

int main() {
  double lut[512];
  for (unsigned i = 0; i < 512; ++i) { lut[i] = 1.0 / ((512.5 + i) * (1u << 22)); }

  const std::array<Input, 12> edges = {{
      {0, 0, 0, 0, 0, 0, 0},
      {1, 1, 1, 1, 1, 1, 1},
      {2, 4, 8, 16, 2, 0, 3},
      {UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX, 63, 1, 0xffffffffU},
      {UINT64_MAX, 0, 1, 0xaaaaaaaaaaaaaaaaULL, 0, 0, 0},
      {0, UINT64_MAX, 0, 0x5555555555555555ULL, 63, 1, 0xffffffffU},
      {sign64, sign64 - 1, sign64, sign64, 32, 0, 1},
      {sign64 - 1, sign64, sign64 - 1, sign64 - 1, 31, 1, 0},
      {0, sign64, UINT64_MAX, 17, 47, 0, 0xffffffffU},
      {UINT64_MAX, 0, sign64, 23, 48, 1, 0},
      {0x0123456789abcdefULL, 0xfedcba9876543210ULL, 0x1111111111111111ULL, 0x2222222222222222ULL, 7, 0, 0xffffffffU},
      {0xfedcba9876543210ULL, 0x0123456789abcdefULL, 0xeeeeeeeeeeeeeeeeULL, 0xddddddddddddddddULL, 56, 1, 0},
  }};

  uint64_t case_number = 0;
  const auto check_operations = [&](const Input& in) {
    for (uint32_t op = 0; op < 16; ++op) {
      const uint64_t current_case = case_number++;
      if (!check<true>(op, in, lut, current_case) || !check<false>(op, in, lut, current_case)) return false;
    }
    return true;
  };
  for (const Input& in : edges)
    if (!check_operations(in)) return 1;

  std::mt19937_64 random(0x58454c4953563301ULL);
  constexpr uint32_t RANDOM_CASES = 2000000;
  for (uint32_t n = 0; n < RANDOM_CASES; ++n) {
    const Input in = {
        random(),
        random(),
        random(),
        random(),
        static_cast<uint32_t>(random() % (531 * 128)),
        n & 1,
        static_cast<uint32_t>(random() % (531 * 64)),
    };
    if (!check_operations(in)) return 1;
  }

  constexpr uint64_t DIVISOR_CENTERS[] = {1, 2, sign32 - 1, sign32, word32 - 1, word32, sign64 - 1, sign64, UINT64_MAX};
  const U128 max_u64 = static_cast<U128>(UINT64_MAX);
  uint64_t directed_divmod_cases = 0;
  for (uint64_t center : DIVISOR_CENTERS) {
    const U128 first = center > 4 ? center - 4 : 1;
    const U128 last = std::min(max_u64, U128(center) + 4);
    for (U128 divisor128 = first; divisor128 <= last; ++divisor128) {
      for (U128 numerator128 : division_edges(divisor128, divisor128 * 2)) {
        if (numerator128 > max_u64) continue;
        if (!check_divmod64(static_cast<uint64_t>(numerator128), static_cast<uint64_t>(divisor128),
                            directed_divmod_cases++))
          return 1;
      }
    }
  }

  constexpr uint64_t RANDOM_DIVISOR_CASES = 5000000;
  std::mt19937_64 divisor_random(0xd1f640b3a2c19e77ULL);
  for (uint64_t n = 0; n < RANDOM_DIVISOR_CASES; ++n) {
    const uint64_t numerator = divisor_random();
    uint64_t divisor = divisor_random();
    if (!divisor) divisor = 1;
    if (!check_divmod64(numerator, divisor, directed_divmod_cases + n)) return 1;
  }

  if (!run_integer_carry_checks() || !run_integer_fallback_checks()) return 1;

  const DirectFacts direct = run_direct_checks(lut);
  if (direct.domain_failures || direct.mod64_mismatches || direct.divmod128_mismatches) {
    std::cerr << "XelisHashV3 direct division aggregate mismatch: mod64_cases=" << direct.mod64_cases
              << " mod64_mismatches=" << direct.mod64_mismatches << " divmod128_cases=" << direct.divmod128_cases
              << " divmod128_mismatches=" << direct.divmod128_mismatches
              << " domain_failures=" << direct.domain_failures << '\n';
    return 1;
  }
  std::cout << "XelisHashV3 direct division regression passed: mod64_cases=" << direct.mod64_cases
            << ", divmod128_cases=" << direct.divmod128_cases << '\n';

  std::cout << "XelisHashV3 divmod64 regression passed: " << directed_divmod_cases << " directed cases, "
            << RANDOM_DIVISOR_CASES << " random nonzero divisors\n";
  std::cout << "XelisHashV3 operation regression passed: 16 operations, " << edges.size() << " edge cases, "
            << RANDOM_CASES << " random cases\n";
  return 0;
}

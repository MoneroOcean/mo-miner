#define _GNU_SOURCE

// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#include "host-math.h"
#include "../blake3-device.inc"

#include <math.h>

typedef double (*MathFunction)(double);

#if defined(__GLIBC__)
#include <dlfcn.h>
#include <pthread.h>

static pthread_once_t math_once = PTHREAD_ONCE_INIT;
static MathFunction sin_function, cos_function, exp_function;
static MathFunction sqrt_function, floor_function, fabs_function;

// Resolve system libm explicitly so SYCL frontend substitutions cannot alter consensus math.
static void resolve_math(void) {
#define MOM_RESOLVE_MATH(name) \
  name##_function = (MathFunction)dlvsym(RTLD_NEXT, #name, "GLIBC_2.2.5")
  MOM_RESOLVE_MATH(sin);
  MOM_RESOLVE_MATH(cos);
  MOM_RESOLVE_MATH(exp);
  MOM_RESOLVE_MATH(sqrt);
  MOM_RESOLVE_MATH(floor);
  MOM_RESOLVE_MATH(fabs);
#undef MOM_RESOLVE_MATH
}

// Fail before hashing if any canonical system-math symbol is unavailable.
const char* mom_hoohash_math_error(void) {
  pthread_once(&math_once, resolve_math);
  return sin_function && cos_function && exp_function && sqrt_function && floor_function &&
                 fabs_function
             ? 0
             : "hoohash cannot resolve canonical system math";
}

#define MOM_HOST_MATH_WRAPPER(name)                 \
  static double mom_hoohash_##name(double value) {  \
    pthread_once(&math_once, resolve_math);          \
    return name##_function ? name##_function(value) \
                           : NAN;                    \
  }
#else
const char* mom_hoohash_math_error(void) { return 0; }

#define MOM_HOST_MATH_WRAPPER(name)                 \
  static double mom_hoohash_##name(double value) {  \
    static MathFunction volatile function = name; \
    return function(value);                       \
  }
#endif

// Keep the canonical host check outside SYCL frontend math substitution.
MOM_HOST_MATH_WRAPPER(sin)
MOM_HOST_MATH_WRAPPER(cos)
MOM_HOST_MATH_WRAPPER(exp)
MOM_HOST_MATH_WRAPPER(sqrt)
MOM_HOST_MATH_WRAPPER(floor)
MOM_HOST_MATH_WRAPPER(fabs)

#undef MOM_HOST_MATH_WRAPPER

static uint64_t rotl64(uint64_t value, unsigned count) {
  return value << count | value >> (64 - count);
}

// Expand the seed with the reference PRNG and preserve the FP64 scaling operation order.
void mom_hoohash_make_matrix(const uint8_t seed[32], double matrix[4096]) {
  uint64_t s0 = load64_le_dev(seed), s1 = load64_le_dev(seed + 8), s2 = load64_le_dev(seed + 16),
           s3 = load64_le_dev(seed + 24);
  for (unsigned i = 0; i < 4096; ++i) {
    const uint64_t value = rotl64(s0 + s3, 23) + s0;
    const uint64_t temporary = s1 << 17;
    s2 ^= s0;
    s3 ^= s1;
    s1 ^= s2;
    s0 ^= s3;
    s2 ^= temporary;
    s3 = rotl64(s3, 45);
    matrix[i] = (double)(uint32_t)value / 4294967295.0 * 1000000.0;
  }
}

// Evaluate the reference nonlinear branches with system libm and the exact pole special case.
static double canonical_complex_value(double x) {
  const double a = x * .000001 / 8 - mom_hoohash_floor(x * .000001 / 8);
  const double b = x * .000001 / 4 - mom_hoohash_floor(x * .000001 / 4);
  const double y = b < .25   ? x + (1 + b)
                   : b < .5  ? x - (1 + b)
                   : b < .75 ? x * (1 + b)
                             : x / (1 + b);
  if (a < .33)
    return mom_hoohash_exp(mom_hoohash_sin(y) + mom_hoohash_cos(y));
  if (a < .66) {
    const double pi = 3.141592653589793238462643383279502884;
    if (y == pi / 2 || y == 3 * pi / 2)
      return 0;
    const double sine = mom_hoohash_sin(y);
    return sine * sine;
  }
  return 1 / mom_hoohash_sqrt(mom_hoohash_fabs(y) + 1);
}

// Retry nonfinite results with scaled input, retaining the reference cutoff and retry factor.
static double canonical_finite_complex(double x) {
  double result = canonical_complex_value(x);
  unsigned rounds = 1;
  while (!isfinite(result)) {
    x *= .1;
    if (x <= 1e-13)
      return 0;
    ++rounds;
    result = canonical_complex_value(x);
  }
  return result * rounds;
}

// Preserve row/column accumulation order and carry the branch state across matrix rows.
static void canonical_mix(const uint8_t first[32], uint32_t hash_mod, uint64_t nonce,
                          const double matrix[4096], uint8_t mixed[32]) {
  uint64_t even = 0;
  double sw = 0;
  for (unsigned row = 0; row < 64; ++row) {
    double product = 0;
    for (unsigned j = 0; j < 64; ++j) {
      const uint8_t value = (j & 1) ? first[j / 2] & 15 : first[j / 2] >> 4;
      if (value) {
        const unsigned k = row * 64 + j;
        if (sw <= .02)
          product += canonical_finite_complex(matrix[k] * hash_mod * value +
                                              (double)(nonce & 255)) *
                     value * 1234;
        else
          product += matrix[k] * .0001 * value;
      }
      // A leading zero nibble resets the branch state for the new row.
      sw = product / 1024 - mom_hoohash_floor(product / 1024);
    }
    const uint64_t value = (uint64_t)product;
    if (row & 1)
      mixed[row / 2] = first[row / 2] ^ (uint8_t)(even + value);
    else
      even = value;
  }
}

// Recompute a candidate independently of GPU approximations before accepting its target test.
void mom_hoohash_canonical_hash(const uint8_t input[72], uint64_t nonce, uint8_t output[32]) {
  uint8_t header[80], first[32], mixed[32];
  for (unsigned i = 0; i < 72; ++i)
    header[i] = input[i];
  for (unsigned i = 0; i < 8; ++i)
    header[72 + i] = (uint8_t)(nonce >> (8 * i));
  blake3_dev(first, 32, header, sizeof(header));

  uint32_t hash_mod = 0;
  for (unsigned i = 0; i < 8; ++i)
    hash_mod ^= (uint32_t)first[4 * i] << 24 | (uint32_t)first[4 * i + 1] << 16 |
                (uint32_t)first[4 * i + 2] << 8 | first[4 * i + 3];

  double matrix[4096];
  mom_hoohash_make_matrix(input, matrix);
  canonical_mix(first, hash_mod, nonce, matrix, mixed);
  blake3_dev(output, 32, mixed, sizeof(mixed));
}

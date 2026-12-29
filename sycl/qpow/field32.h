// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
// QPoW search path for Intel GPUs (qpow.cpp's SIMD8 and SIMD16 kernels) in 32-bit words. Exact, like the host path,
// but for one product wrap that reduce leaves in (1.6 x 10^-12 per hash).
//
// IGC spells every 64-bit add, shift and compare as several dword instructions and moves; with the state and sums in
// uint64_t they made up most of the kernel. Here the state is pairs of words, sums have explicit
// carries, and the rounds hold no 64-bit value. The rounds are poseidon2.h's, except that the external layer leaves its
// outputs unreduced (the next round constant takes the fold) and each internal diagonal product takes the row sum into
// its 32x32 product columns.
#pragma once

#include <utility>

#include "poseidon2.h"

namespace mom_qpow::field32 {

// Xe-LP uses the same subgroup size as Alchemist, without add3 or bfn.
class PlainKernel;

// [0] + 2^32 [1], any value below 2^64 (not canonical). A vector, not a struct: LLVM turns copies of an 8-byte struct
// into 64-bit integers, which IGC then splits again with moves and shifts.
typedef uint32_t Felt __attribute__((vector_size(8)));
// x + B (y + carry) + B^2 z. On Linux Arc the two limb sums accumulate independently.
// Other paths propagate the low carry immediately and keep carry zero.
struct Row {
  uint32_t x, y, z;
  uint32_t carry = 0;
};

inline Felt felt(const uint64_t x) { return Felt{static_cast<uint32_t>(x), static_cast<uint32_t>(x >> 32)}; }
inline uint64_t value(const Felt a) { return uint64_t{a[1]} << 32 | a[0]; }
[[gnu::always_inline]] inline Row row(const Felt a) { return {a[0], a[1], 0}; }

// a * b in a kernel of sub-group width W (W = 0 disables vISA). At W = 16, vISA's madw
// leaves the low and high words in two registers (multiply into the accumulator, high word, low word from the
// accumulator): three instructions, where IGC's own product takes four. A two-word vector is then the two registers
// madw writes (all low words, then all high words). Its addend stays the immediate 0: with a register addend the B580
// returned a high word 1 too large for 43 % of random inputs. A Uniform b (the internal diagonal, a kernel argument)
// is read as one scalar register: a constant b would take a move per product.
template <unsigned W, bool Uniform = false>
[[gnu::always_inline]] inline Felt wide(const uint32_t a, const uint32_t b) {
#if defined(__SPIR__) && !defined(MOM_SYCL_PORTABLE_OPENCL)
  if constexpr (W == 16) {
    Felt p;
    if constexpr (Uniform)
      asm("{\n"
          ".decl A v_type=G type=ud num_elts=16 align=dword alias=<%1, 0>\n"
          ".decl B v_type=G type=ud num_elts=1 align=dword alias=<%2, 0>\n"
          ".decl P v_type=G type=ud num_elts=32 align=GRF alias=<%0, 0>\n"
          "madw (M1, 16) P(0,0)<1> A(0,0)<1;1,0> B(0,0)<0;1,0> 0x0:ud\n"
          "}\n"
          : "=rw"(p)
          : "rw"(a), "rw.u"(b));
    else
      asm("{\n"
          ".decl A v_type=G type=ud num_elts=16 align=dword alias=<%1, 0>\n"
          ".decl B v_type=G type=ud num_elts=16 align=dword alias=<%2, 0>\n"
          ".decl P v_type=G type=ud num_elts=32 align=GRF alias=<%0, 0>\n"
          "madw (M1, 16) P(0,0)<1> A(0,0)<1;1,0> B(0,0)<1;1,0> 0x0:ud\n"
          "}\n"
          : "=rw"(p)
          : "rw"(a), "rw"(b));
    return p;
  }
#endif
  return felt(uint64_t{a} * b);
}

template <unsigned W, bool Sub = false, bool Fold = false> [[gnu::always_inline]] inline Felt add64(Felt a, Felt b);

// x + 2^32 y + 2^64 u + 2^96 v = (x - u) + 2^32 (y + u) - v (mod p), as 2^64 = 2^32 - 1 and 2^96 = -1. With
// l + 2^32 h + 2^64 c = (x - u) + 2^32 (y + u) that is l + 2^32 (h + c) - (v + c), below 2^64 as c = 1 leaves
// h <= 2^32 - 2. Needs v + c < 2^32: true for every product here (v = 2^32 - 1 only for a, b within 2^32 of 2^64, and
// then c = 0). Lazy: the difference wraps only for y = u = 0 and x < v, by 2^64 = p + 2^32 - 1, and is left so (2^32 - 1
// too large). Random products do that once in 2^65, but every square of n 2^48 (0 < n < 2^16) does: 2^-48 of the
// inputs of each of a hash's 452 squares, 1.6 x 10^-12 per hash. fold (v = 0) never wraps.
template <unsigned W = 0>
[[gnu::always_inline]] inline Felt reduce(const uint32_t x, const uint32_t y, const uint32_t u, const uint32_t v) {
  const uint32_t l = x - u, h = y + u - (x < u), c = h < y, z = v + c;
  // Subtract the high word as a compare mask. IGC produces -c directly and add3 can negate it for free.
  return add64<W, /*Sub=*/true>(Felt{l, h}, Felt{z, 0u - c});
}

// The four products g, j, i, k (weights 1, 2^32, 2^32, 2^64) plus r, reduced once. The sum stays below 2^128 for
// r < 12 * 2^64 and b <= the largest internal diagonal entry, whose top word also keeps v + c < 2^32. A product's high
// word is below b's word, so r.z <= 11 and the carries into word 2 fit in j's high word (Diag, the internal diagonal)
// or i's when b's low or high word is at most 2^32 - 13 (any b for r = 0). Small: b's two words sum below 2^32 - 32, so
// j's and i's high words with all of that fit one word, and word 3 takes one carry instead of two.
template <unsigned W, bool Diag = false, bool Small = false>
[[gnu::always_inline]] inline Felt combine(const Felt g, const Felt j, const Felt i, const Felt k, const Row r) {
  const uint32_t x = g[0] + r.x, p = g[1] + (x < g[0]), z = p + r.y; // g[1] <= 2^32 - 2: p cannot wrap
  // Add the two middle columns as word pairs so each carry feeds its high word directly. Leave the last
  // carry in C++ so IGC can add it to the correction in reduce.
  const Felt td = add64<W>(j, Felt{z, Diag ? r.z : 0u});
  const Felt ye = add64<W>(i, Felt{td[0], (Diag ? 0u : r.z) + (z < p)});
  const Felt mv = Small ? k : add64<W>(k, Felt{td[1], 0});
  const uint32_t u = mv[0] + (Small ? td[1] + ye[1] : ye[1]);
  return reduce<W>(x, ye[0], u, mv[1] + (u < mv[0]));
}

template <unsigned W, bool Uniform = false, bool Small = false>
[[gnu::always_inline]] inline Felt mul_add(const Felt a, const Felt b, const Row r) {
  return combine<W, Uniform, Small>(wide<W, Uniform>(a[0], b[0]), wide<W, Uniform>(a[1], b[0]),
                                    wide<W, Uniform>(a[0], b[1]), wide<W, Uniform>(a[1], b[1]), r);
}

template <unsigned W> [[gnu::always_inline]] inline Felt mul(const Felt a, const Felt b) {
  return mul_add<W>(a, b, Row{0, 0, 0});
}

// x * x from three products: the cross product counts twice.
template <unsigned W> [[gnu::always_inline]] inline Felt square(const Felt a) {
  const Felt j = wide<W>(a[1], a[0]);
  return combine<W>(wide<W>(a[0], a[0]), j, j, wide<W>(a[1], a[1]), Row{0, 0, 0});
}

template <unsigned W> [[gnu::always_inline]] inline Felt sbox(const Felt x) {
  const Felt x2 = square<W>(x), x3 = mul<W>(x2, x), x4 = square<W>(x2);
  return mul<W>(x3, x4);
}

// a +/- b mod 2^64. Each width fills one register per word (64 bytes at SIMD16, 32 at SIMD8).
// add3 reads the carry or borrow straight from the accumulator. Fold subtracts the low word but adds the
// high word, so (u,u) contributes (2^32 - 1) u, including the borrow from the low subtraction.
template <unsigned W, bool Sub, bool Fold> [[gnu::always_inline]] inline Felt add64(const Felt a, const Felt b) {
  static_assert(!Fold || Sub);
#if defined(__SPIR__) && !defined(MOM_SYCL_PORTABLE_OPENCL)
  if constexpr (W == 16 || W == 8) {
    Felt s;
    // clang-format off
#define MOM_QPOW_REG(V, N, I) ".decl " #V " v_type=G type=ud num_elts=" #N " align=GRF alias=<%" #I ", 0>\n"
#define MOM_QPOW_PAIR(N, OP, SIGN, HI)                                                             \
  asm("{\n"                                                                                        \
      MOM_QPOW_REG(L, N, 0) MOM_QPOW_REG(H, N, 1)                                                  \
      MOM_QPOW_REG(A, N, 2) MOM_QPOW_REG(X, N, 3)                                                  \
      MOM_QPOW_REG(B, N, 4) MOM_QPOW_REG(Y, N, 5)                                                  \
      ".decl C v_type=G type=ud num_elts=" #N " align=GRF\n"                                       \
      OP " (M1, " #N ") L(0,0)<1> C(0,0)<1> A(0,0)<1;1,0> B(0,0)<1;1,0>\n"                         \
      "add3 (M1, " #N ") H(0,0)<1> " SIGN "C(0,0)<1;1,0> X(0,0)<1;1,0> " HI "Y(0,0)<1;1,0>\n"      \
      "}\n"                                                                                        \
      : "=rw"(s[0]), "=rw"(s[1])                                                                   \
      : "rw"(a[0]), "rw"(a[1]), "rw"(b[0]), "rw"(b[1]))
    // clang-format on
    if constexpr (W == 16) {
      if constexpr (Fold) MOM_QPOW_PAIR(16, "subb", "(-)", "");
      else if constexpr (Sub) MOM_QPOW_PAIR(16, "subb", "(-)", "(-)");
      else MOM_QPOW_PAIR(16, "addc", "", "");
    } else {
      if constexpr (Fold) MOM_QPOW_PAIR(8, "subb", "(-)", "");
      else if constexpr (Sub) MOM_QPOW_PAIR(8, "subb", "(-)", "(-)");
      else MOM_QPOW_PAIR(8, "addc", "", "");
    }
#undef MOM_QPOW_PAIR
    return s;
  }
#endif
  if constexpr (Sub) return Felt{a[0] - b[0], a[1] + (Fold ? b[1] : 0u - b[1]) - (a[0] < b[0])};
  const uint32_t lo = a[0] + b[0];
  return Felt{lo, a[1] + b[1] + (lo < a[0])};
}

// a + b. The carry out of word 1 is bit 31 of the majority of a.y, b.y and the complement of the sum's word 1 (equal
// top bits of a.y and b.y are the carry, unequal ones make it the complement of the sum's). For unsplit rows the add is
// one vISA block: addc and add3 for words 0 and 1, the majority as one bfn where IGC emits two (bit a + 2 b + 4 s of
// the immediate 0x8e is its value for top bits a, b and s), the shift and word 2. With word 2 in C++ IGC merges the
// word-2 sums of chained adds (152 fewer instructions per hash), yet the B580 ran the block 0.7 % faster.
template <unsigned W> [[gnu::always_inline]] inline Row add(const Row a, const Row b) {
#if defined(MOM_QPOW_XE2)
  if constexpr (W) {
    const Felt lo = add64<W>(Felt{a.x, a.carry}, Felt{b.x, b.carry});
    const Felt hi = add64<W>(Felt{a.y, a.z}, Felt{b.y, b.z});
    return {lo[0], hi[0], hi[1], lo[1]};
  }
#endif
#if defined(__SPIR__) && !defined(MOM_SYCL_PORTABLE_OPENCL)
  if constexpr (W == 16 || W == 8) {
    Row r;
    // clang-format off
#define MOM_QPOW_ROW(N)                                                                            \
  asm("{\n"                                                                                        \
      MOM_QPOW_REG(X, N, 0) MOM_QPOW_REG(Y, N, 1) MOM_QPOW_REG(Z, N, 2)                            \
      MOM_QPOW_REG(AX, N, 3) MOM_QPOW_REG(AY, N, 4) MOM_QPOW_REG(AZ, N, 5)                         \
      MOM_QPOW_REG(BX, N, 6) MOM_QPOW_REG(BY, N, 7) MOM_QPOW_REG(BZ, N, 8)                         \
      ".decl C v_type=G type=ud num_elts=" #N " align=GRF\n"                                       \
      ".decl M v_type=G type=ud num_elts=" #N " align=GRF\n"                                       \
      "addc (M1, " #N ") X(0,0)<1> C(0,0)<1> AX(0,0)<1;1,0> BX(0,0)<1;1,0>\n"                      \
      "add3 (M1, " #N ") Y(0,0)<1> C(0,0)<1;1,0> AY(0,0)<1;1,0> BY(0,0)<1;1,0>\n"                  \
      "bfn.x8e (M1, " #N ") M(0,0)<1> AY(0,0)<1;1,0> BY(0,0)<1;1,0> Y(0,0)<1;1,0>\n"               \
      "shr (M1, " #N ") M(0,0)<1> M(0,0)<1;1,0> 0x1f:ud\n"                                         \
      "add3 (M1, " #N ") Z(0,0)<1> AZ(0,0)<1;1,0> BZ(0,0)<1;1,0> M(0,0)<1;1,0>\n"                  \
      "}\n"                                                                                        \
      : "=rw"(r.x), "=rw"(r.y), "=rw"(r.z)                                                         \
      : "rw"(a.x), "rw"(a.y), "rw"(a.z), "rw"(b.x), "rw"(b.y), "rw"(b.z))
    // clang-format on
    if constexpr (W == 16) MOM_QPOW_ROW(16);
    else MOM_QPOW_ROW(8);
#undef MOM_QPOW_ROW
#undef MOM_QPOW_REG
    return r;
  }
#endif
  const Felt s = add64<W>(Felt{a.x, a.y}, Felt{b.x, b.y});
  const uint32_t c = ((a.y & b.y) | ((a.y ^ b.y) & ~s[1])) >> 31;
  return {s[0], s[1], a.z + b.z + c};
}

[[gnu::always_inline]] inline Felt fold(const Row s) {
  const uint32_t y = s.y + s.carry;
  return reduce(s.x, y, s.z + (y < s.y), 0);
}

// a + k for k < p: a wrap leaves the sum at most p - 2, so adding 2^32 - 1 cannot wrap again. The carry test misses
// only k's high word 2^32 - 1 with a carry into it, impossible for k < p (its one such value has low word 0).
[[gnu::always_inline]] inline Felt add_small(const Felt a, const uint64_t k) {
  const Felt b = felt(k);
  const uint32_t lo = a[0] + b[0], hi = a[1] + b[1] + (lo < a[0]), c = hi < a[1];
  return Felt{lo - c, hi + c - (lo < c)};
}

// fold(q) + k for an external round constant k: 2^64 q.z = 2^32 q.z - q.z, so k takes q.z as (k.lo - q.z,
// k.hi + q.z + q.carry). Both carries fit the constant bounds below. Then wrap the 64-bit sum as in add_small.
template <unsigned W> [[gnu::always_inline]] inline Felt add_rc(const Row q, const uint64_t k) {
  const Felt b = felt(k), s = add64<W>(Felt{q.x, q.y}, Felt{b[0] - q.z, b[1] + q.z + q.carry});
  const uint32_t c = s[1] < q.y;
#if defined(MOM_QPOW_XE2)
  if constexpr (W) return add64<W>(s, Felt{0u - c, 0}); // the comparison mask is already c * kEps
#endif
  return add64<W, /*Sub=*/true>(s, Felt{c, 0u - c});
}
#if defined(MOM_QPOW_XE2)
static_assert([] {
  // Both independent carries are bounded by the number of inputs minus one.
  for (const auto& round : kExternalRc)
    for (const uint64_t k : round)
      if ((k >> 32) > 0xFFFFFFFEu - 54) return false;
  for (const uint64_t k : kBridgeRc)
    if ((k >> 32) > 0xFFFFFFFEu - 1566) return false;
  for (const uint64_t k : kPreInternal)
    if (uint32_t(k) < 27 || (k >> 32) > 0xFFFFFFFEu - 54) return false;
  return true;
}(), "add_rc needs room for both carries in the high constant word");
#endif
static_assert([] {
  for (const auto& round : kExternalRc)
    for (const uint64_t k : round)
      if (static_cast<uint32_t>(k) < 27 || (k >> 32) > 0xFFFFFFFEu - 27) return false;
  return true;
}(), "add_rc needs every external constant's low word at least 27 and its high word at most 2^32 - 29");

// poseidon2.h's external_layer with its outputs unreduced: each sums at most 28 inputs.
template <unsigned W> [[gnu::always_inline]] inline void external_layer(const Felt* const s, Row* const r) {
  Row u[4];
  MOM_QPOW_UNROLL
  for (unsigned k = 0; k < 4; ++k) u[k] = add<W>(add<W>(row(s[k]), row(s[4 + k])), row(s[8 + k]));
  MOM_QPOW_UNROLL
  for (unsigned j = 0; j < 12; j += 4) {
    Row w[4];
    MOM_QPOW_UNROLL
    for (unsigned k = 0; k < 4; ++k) w[k] = add<W>(u[k], row(s[j + k]));
    const Row t01 = add<W>(w[0], w[1]), t23 = add<W>(w[2], w[3]), t0123 = add<W>(t01, t23);
    const Row t01123 = add<W>(t0123, w[1]), t01233 = add<W>(t0123, w[3]);
    r[j + 3] = add<W>(t01233, add<W>(w[0], w[0]));
    r[j + 1] = add<W>(t01123, add<W>(w[2], w[2]));
    r[j] = add<W>(t01123, t01);
    r[j + 2] = add<W>(t01233, t23);
  }
}

// 2^K a.
template <unsigned K, unsigned W> [[gnu::always_inline]] inline Row shl(const Row a) {
#if defined(MOM_QPOW_XE2)
  if constexpr (W) return {a.x << K, a.y << K, a.z << K | a.y >> (32 - K), a.carry << K | a.x >> (32 - K)};
#endif
  return {a.x << K, a.y << K | a.x >> (32 - K), a.z << K | a.y >> (32 - K)};
}

// poseidon2.h's bridge_layer with its outputs unreduced, below 784 * 2^64; the next round adds kBridgeRc.
template <unsigned W> [[gnu::always_inline]] inline void bridge_layer(const Felt* const s, Row* const r) {
  Row v[4];
  MOM_QPOW_UNROLL
  for (unsigned k = 0; k < 4; ++k) {
    const Row u = add<W>(add<W>(row(s[k]), row(s[4 + k])), row(s[8 + k]));
    v[k] = add<W>(u, shl<2, W>(u));
  }
  MOM_QPOW_UNROLL
  for (unsigned j = 0; j < 12; j += 4) {
    Row w[4], p[4];
    MOM_QPOW_UNROLL
    for (unsigned k = 0; k < 4; ++k) w[k] = add<W>(v[k], row(s[j + k]));
    MOM_QPOW_UNROLL
    for (unsigned i = 0; i < 4; ++i) p[i] = add<W>(w[i], w[(i + 1) % 4]);
    const Row sum = add<W>(p[0], p[2]), five = add<W>(sum, shl<2, W>(sum)), ten = add<W>(five, five);
    MOM_QPOW_UNROLL
    for (unsigned i = 0; i < 4; ++i) r[j + i] = add<W>(ten, add<W>(w[i], shl<2, W>(p[(i + 1) % 4])));
  }
}

constexpr bool small(const uint64_t b) { return (b >> 32) + static_cast<uint32_t>(b) < 0xFFFFFFE0u; }

// D = u + e v and B D = w + e z (mod p), B = 2^32, e = B - 1. Use two 64-bit dots where neither
// can carry. On the three unwrapped rows z = w + v: share y w and restore the carry of x + y in Q.
template <unsigned W, unsigned I>
[[gnu::always_inline]] inline Felt diag_row(const Felt a, const Felt b, const Row sum, const Felt k, const Felt l) {
  constexpr uint64_t d = kDiag[I], wrap = d / kEps - (d >> 32);
  constexpr uint64_t u0 = d % kEps, w0 = (d & kEps) - wrap;
  if constexpr (!W || u0 + w0 > kEps - 3 || d / kEps + u0 - wrap > kEps - 3)
    return mul_add<W, true, small(d)>(a, b, sum);

  const uint32_t x = a[0], y = a[1], w = b[0] - wrap, v = b[1] + wrap, u = b[0] + b[1] + wrap;
  const Felt m = wide<W, true>(y, w);
  const Felt dot = add64<W>(add64<W>(m, k), wide<W, true>(x, u));
  Felt q;
  if constexpr (!wrap) {
    const uint32_t r = x + y;
    q = add64<W>(add64<W>(m, l), wide<W, true>(r, v));
    q[1] += r < x ? v : 0u;
  } else {
    q = add64<W>(add64<W>(wide<W, true>(x, v), l), wide<W, true>(y, u - 1));
  }
  // As in reduce, but dot[1] >= 1 rules out its lazy wrap.
  const Felt t = add64<W, /*Sub=*/true, /*Fold=*/true>(dot, Felt{q[0], q[0]});
  const uint32_t c = t[1] < dot[1];
  return add64<W, true>(t, Felt{q[1] + c, 0u - c});
}

template <unsigned W, unsigned... I>
[[gnu::always_inline]] inline void diagonal(Felt* const s, const uint64_t* const diag, const Row sum,
                                            std::integer_sequence<unsigned, I...>) {
  // k + e l represents sum. Adding B + e^2 = p keeps the first dot at least B.
  const Felt k = add64<W>(Felt{sum.x, 1}, Felt{sum.y, 0}), l = felt(uint64_t{sum.y} + sum.z + kEps);
  ((s[I] = diag_row<W, I>(s[I], felt(diag[I]), sum, k, l)), ...);
}

#if defined(MOM_QPOW_XE2)
// K + e L represents the twelve lanes, shifted key and B bias. Apply the same biases
// as internal_shift by subtracting each negative dot from its adjusted addend, modulo B^2.
template <unsigned W, unsigned I> [[gnu::always_inline]] inline Felt signed_dot(Felt a, Felt b, Felt k, Felt l) {
  constexpr auto h = amd::split_dot(kDiag[I]);
  static_assert(!h.neg_q || h.neg_a);
  static_assert(uint64_t{h.u} + h.w <= kEps - 4 && uint64_t{h.v} + h.z <= kEps - 4);
  // The differences are zero at run time. Derive the coefficients from uniform kernel arguments
  // so IGC hoists them once instead of materializing the immediate operands in the loop.
  const uint32_t dl = b[0] - uint32_t(kDiag[I]), dh = b[1] - uint32_t(kDiag[I] >> 32);
  const uint32_t u = h.u + (h.neg_a ? -(dl + dh) : dl + dh), w = h.w + (h.neg_a ? -dl : dl);
  const uint32_t v = h.v + (h.neg_q ? -dh : dh), z = h.z + (h.neg_q ? -(dl + dh) : dl + dh);
  // B <= K < 4B and L < 2B. Each positive dot fits. A negative one wraps exactly once,
  // leaving A >= B in either case. Thus the final subtraction cannot wrap.
  if constexpr (h.neg_a) k[1] -= 4;
  // L can exceed B. Subtracting 3B leaves the high word below B-1 even when both products are zero.
  if constexpr (h.neg_q) l[1] -= 3;
  const Felt ku = add64<W, h.neg_a>(k, wide<W, true>(a[0], u)), yw = wide<W, true>(a[1], w);
  const Felt p = add64<W, h.neg_a>(ku, yw);
  Felt q;
  if constexpr (W == 8 && uint64_t{h.w} + h.v == h.z) {
    // For z = w + v, Q shares y*w with P. Restore the carry of x + y in the high word of (x + y)*v.
    const uint32_t r = a[0] + a[1];
    q = add64<W, h.neg_q>(add64<W, h.neg_q>(l, yw), wide<W, true>(r, v));
    q[1] += r < a[0] ? (h.neg_q ? -v : v) : 0u;
  } else {
    q = add64<W, h.neg_q>(add64<W, h.neg_q>(l, wide<W, true>(a[0], v)), wide<W, true>(a[1], z));
  }
  const Felt t = add64<W, true, true>(p, Felt{q[0], q[0]});
  const uint32_t c = t[1] < p[1];
  return add64<W, true>(t, Felt{q[1] + c, 0u - c});
}

template <unsigned W = 16, unsigned... I>
[[gnu::always_inline]] inline void signed_dots(Felt* s, const uint64_t* diag, Row sum,
                                               std::integer_sequence<unsigned, I...>) {
  // The shared middle coefficient is sum.y + sum.carry. B = 1 + e and B^2 = e (mod p).
  // K includes the B bias. Each carry from 13 terms is at most 12.
  const Felt m = add64<W>(Felt{sum.y, 0}, Felt{sum.carry, 0});
  const Felt k = add64<W>(Felt{sum.x, 1}, m), l = add64<W>(m, Felt{sum.z, 0});
  ((s[I] = signed_dot<W, I>(s[I], felt(diag[I]), k, l)), ...);
}
#endif

// The row sum of s[1..11] does not wait for the S-box. With zero top word, add_rc also adds
// the internal constant (below p) and uses the same paired carry instructions.
template <unsigned W>
[[gnu::always_inline]] inline void internal_round(Felt* const s, const uint64_t rc, const uint64_t* const diag) {
#if defined(MOM_QPOW_XE2)
  if constexpr (W) {
    Row sum = row(felt(rc));
    MOM_QPOW_UNROLL
    for (unsigned i = 1; i < 12; ++i) sum = add<W>(sum, row(s[i]));
    s[0] = sbox<W>(s[0]);
    signed_dots<W>(s, diag, add<W>(sum, row(s[0])), std::make_integer_sequence<unsigned, 12>{});
    return;
  }
#endif
  Row sum = row(s[1]);
  MOM_QPOW_UNROLL
  for (unsigned i = 2; i < 12; ++i) sum = add<W>(sum, row(s[i]));
  s[0] = sbox<W>(W ? add_rc<W>(row(s[0]), rc) : add_small(s[0], rc));
  sum = add<W>(sum, row(s[0]));
  diagonal<W>(s, diag, sum, std::make_integer_sequence<unsigned, 12>{});
}

// Copy one round at a time so IGC loads its constants in three blocks instead of twelve scalar loads.
template <unsigned W>
[[gnu::always_inline]] inline void external_boxes(Felt* const s, const Row* const r, const RoundWord* const rc) {
  uint64_t k[12];
  __builtin_memcpy(k, rc, sizeof(k));
  MOM_QPOW_UNROLL
  for (unsigned i = 0; i < 12; ++i) s[i] = sbox<W>(add_rc<W>(r[i], k[i]));
}

// The permutation from its initial external round `first` up to the S-box outputs of terminal round 7, each external
// round on the previous layer's rows. Round 1 (first = 1) starts from the S-box outputs s[0] and s[4], the steps' P
// (p) and the segment's E(o) (segment_setup with no constants): E(s0 e0 + s4 e4) is (2w, w, w, 3w) in chunk j, for
// w = 2 s0 + s4, s0 + 2 s4, s0 + s4, and the steps add (3, 2, 1, 1) P_j. Round 0 (first = 0) starts from the S-box
// outputs of the third permutation's round 7 through bridge_layer, with kBridgeRc for round 0's constants. The internal
// rounds load the next round's constant first, so the load does not hold up the S-box. Round 7's S-boxes stay in the
// terminal loop: the B580 runs a straight-line round slower than another trip of the loop.
template <unsigned W>
[[gnu::always_inline]] inline void permute_from(Felt* const s, const Segment& g, const unsigned first,
                                                const uint64_t* const p = nullptr) {
  Row r[12];
  if (first == 1) {
    const Row a = row(s[0]), b = row(s[4]), ab = add<W>(a, b);
    const Row v[3] = {add<W>(a, ab), add<W>(b, ab), ab};
    MOM_QPOW_UNROLL
    for (unsigned j = 0; j < 3; ++j) {
      const Row w = v[j], w2 = add<W>(w, w), w3 = add<W>(w2, w), q = row(felt(p[j])), q2 = add<W>(q, q);
      r[4 * j] = add<W>(add<W>(w2, add<W>(q2, q)), row(felt(g.o[4 * j])));
      r[4 * j + 1] = add<W>(add<W>(w, q2), row(felt(g.o[4 * j + 1])));
      r[4 * j + 2] = add<W>(add<W>(w, q), row(felt(g.o[4 * j + 2])));
      r[4 * j + 3] = add<W>(add<W>(w3, q), row(felt(g.o[4 * j + 3])));
    }
  } else bridge_layer<W>(s, r);
  for (unsigned k = first; k < 4; ++k) {
    const RoundWord* const rc = k == 0 ? kBridgeRc : kExternalRc[k];
    external_boxes<W>(s, r, rc);
    external_layer<W>(s, r);
  }
  const RoundWord* keys = kInternalRc;
#if defined(MOM_QPOW_XE2)
  if constexpr (W) {
    MOM_QPOW_UNROLL
    for (unsigned i = 0; i < 12; ++i) s[i] = add_rc<W>(r[i], kPreInternal[i]);
    keys = kInternalQ;
  } else
#endif
  {
    MOM_QPOW_UNROLL
    for (unsigned i = 0; i < 12; ++i) s[i] = fold(r[i]);
  }
  uint64_t rc = keys[0];
  for (unsigned k = 0; k < 22; ++k) {
    const uint64_t next = keys[k + (k < 21)];
    internal_round<W>(s, rc, g.diag);
    rc = next;
  }
  MOM_QPOW_UNROLL
  for (unsigned i = 0; i < 12; ++i) r[i] = row(s[i]);
  for (unsigned k = 4;; ++k) {
    external_boxes<W>(s, r, kExternalRc[k]);
    if (k == 7) break;
    external_layer<W>(s, r);
  }
}

// a - k for k < 2^32: a borrow out of the high word leaves 2^64 = 2^32 - 1 too much, which then cannot borrow again.
[[gnu::always_inline]] inline Felt sub_small(const Felt a, const uint32_t k) {
  const uint32_t lo = a[0] - k, hi = a[1] - (a[0] < k), c = hi > a[1], l = lo + c;
  return Felt{l, hi - c + (l < lo)};
}

// poseidon2.h's item_boxes and first_word in 32-bit words.
template <unsigned W>
[[gnu::always_inline]] inline void item_boxes(const Segment& g, const uint32_t t0, uint64_t& o0, uint64_t& o4) {
  o0 = value(sbox<W>(sub_small(felt(g.x0), 35 * t0)));
  o4 = value(sbox<W>(add_small(felt(g.x4), 35 * t0)));
}

template <unsigned W>
[[gnu::always_inline]] inline uint64_t first_word(const Segment& g, const uint64_t o0, const uint64_t o4,
                                                  const uint64_t* const p) {
  Felt s[12];
  s[0] = felt(o0);
  s[4] = felt(o4);
  permute_from<W>(s, g, 1, p);
  permute_from<W>(s, g, 0);
  // Row 0 of E: 4 s0 + 6 s1 + 2 (s2 + s3 + s4 + s8) + 3 (s5 + s9) + (s6 + s7 + s10 + s11), 28 inputs.
  const Row three = add<W>(row(s[5]), row(s[9]));
  Row half = add<W>(add<W>(add<W>(row(s[0]), row(s[0])), add<W>(row(s[1]), row(s[1]))), add<W>(row(s[1]), three));
  half = add<W>(half, add<W>(add<W>(row(s[2]), row(s[3])), add<W>(row(s[4]), row(s[8]))));
  const Row one = add<W>(add<W>(row(s[6]), row(s[7])), add<W>(row(s[10]), row(s[11])));
  return canon(value(fold(add<W>(add<W>(half, half), add<W>(three, one)))));
}

} // namespace mom_qpow::field32

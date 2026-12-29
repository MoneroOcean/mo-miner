// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
// QPoW (Quantus): Poseidon2 over Goldilocks, width 12, after Quantus-Network/qp-poseidon (MIT-0) and
// Quantus-Network/chain qpow-math (MIT). Header-only, exact, shared by the host verifier and the device kernel.
//
// hash = squeeze-twice sponge over header(32) || nonce(64): 4 bytes per felt (u32 little-endian), rate 8, a
// terminator felt 1 and one padding felt 1 in the fourth block, output canonical state[0..4] as little-endian
// u64 after the fourth and again after a fifth permutation. The share value is that 64-byte string read as a
// big-endian U512, so its top 64 bits are bswap64(canonical state[0]) after the fourth permutation.
#pragma once

#include <cstdint>
#include <cstring>

#include "../pow-target.h"

// The AMD field core: the AdaptiveCpp HIP worker, or MOM_QPOW_AMD_MODEL for host tests.
#if (defined(MOM_SYCL_ADAPTIVECPP) && defined(MOM_SYCL_HAS_HIP) && !defined(MOM_SYCL_ADAPTIVECPP_CUDA) && \
     !defined(MOM_QPOW_HOST_TEST)) ||                                                                     \
    defined(MOM_QPOW_AMD_MODEL)
#define MOM_QPOW_AMD 1
#include "field-amd.h"
#elif defined(__linux__) && !defined(MOM_QPOW_DEVICE_MODEL) && !defined(MOM_SYCL_PORTABLE_OPENCL) && \
    !defined(MOM_SYCL_ADAPTIVECPP) && (defined(__SPIR__) || defined(MOM_QPOW_HOST_TEST))
#define MOM_QPOW_XE2 1
#include "field-amd.h" // Share split_dot and the signed diagonal biases with the Intel SIMD16 kernel.
#endif

namespace mom_qpow {

// The 12-wide state loops must unroll and the state helpers inline, or the device compilers keep the state in
// thread-local memory (the rolled DPC++ NVPTX kernel had a 304-byte stack frame; unrolled, LLVM stopped inlining).
// Most backends keep the round loops rolled to bound code size. NVPTX specializes the fixed external rounds.
#if defined(__SYCL_DEVICE_ONLY__) || (defined(MOM_SYCL_ADAPTIVECPP) && defined(__clang__))
#define MOM_QPOW_UNROLL _Pragma("unroll")
#else
#define MOM_QPOW_UNROLL
#endif

#if defined(MOM_QPOW_HOST_TEST)
inline uint64_t wide32(const uint32_t a, const uint32_t b) { return static_cast<uint64_t>(a) * b; }
#else
inline uint64_t wide32(const uint32_t a, const uint32_t b) { return mom_mul_wide_u32(a, b); }
#endif

// The 128-bit product from four 32-bit products, for SPIR-V devices (no 128-bit integers; on the Arc B580 it also beats
// DPC++'s 64-bit mul_hi): computing both halves from the same products keeps it to four multiplies. NVPTX has its own
// forms below.
[[gnu::always_inline]] inline void product_split(const uint64_t a, const uint64_t b, uint64_t& hi, uint64_t& lo) {
  const uint32_t a0 = static_cast<uint32_t>(a), a1 = a >> 32, b0 = static_cast<uint32_t>(b), b1 = b >> 32;
  const uint64_t p0 = wide32(a0, b0), p1 = wide32(a0, b1), p2 = wide32(a1, b0), p3 = wide32(a1, b1);
  const uint64_t mid = (p0 >> 32) + static_cast<uint32_t>(p1) + static_cast<uint32_t>(p2);
  lo = mid << 32 | static_cast<uint32_t>(p0);
  hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
}

[[gnu::always_inline]] inline void product(const uint64_t a, const uint64_t b, uint64_t& hi, uint64_t& lo) {
#if defined(MOM_QPOW_AMD)
  amd::product(a, b, hi, lo);
#elif defined(MOM_QPOW_HOST_TEST) || defined(MOM_SYCL_ADAPTIVECPP)
  // AdaptiveCpp lowers the 128-bit product natively, unlike its 64-bit mul_hi.
  const unsigned __int128 x = static_cast<unsigned __int128>(a) * b;
  hi = static_cast<uint64_t>(x >> 64);
  lo = static_cast<uint64_t>(x);
#elif defined(MOM_SYCL_PORTABLE_OPENCL) || defined(__SPIR__)
  product_split(a, b, hi, lo);
#else
  hi = mom_mul_hi_u64(a, b);
  lo = a * b;
#endif
}

// p = 2^64 - 2^32 + 1, so 2^64 = 2^32 - 1 = kEps and 2^96 = -1 (mod p). Values stay in [0, 2^64), not canonical.
inline constexpr uint64_t kP = 0xFFFFFFFF00000001ull, kEps = 0xFFFFFFFFull;

inline uint64_t add(const uint64_t a, const uint64_t b) {
  uint64_t s = a + b;
  const uint64_t c = s < a ? kEps : 0;
  s += c;
  return s + (s < c ? kEps : 0); // a second wrap leaves s below kEps, so no third
}

inline uint64_t sub(const uint64_t a, const uint64_t b) {
  uint64_t d = a - b;
  const uint64_t c = a < b ? kEps : 0;
  const uint64_t e = d;
  d -= c;
  return d - (e < c ? kEps : 0);
}

// NVPTX inline PTX: compiled directly in DPC++ device passes (__NVPTX__), or kept behind SSCP target reflection in
// AdaptiveCpp CUDA so single-pass host code (hash, keep_candidate) stays exact and free of PTX constraints.
#if defined(__NVPTX__) && !defined(MOM_QPOW_HOST_TEST)
#define MOM_QPOW_NVPTX_ASM     1
#define MOM_QPOW_IF_NVPTX(...) {__VA_ARGS__}
#elif defined(MOM_SYCL_ADAPTIVECPP_CUDA) && defined(__acpp_if_target_sscp) && !defined(MOM_QPOW_HOST_TEST)
#define MOM_QPOW_NVPTX_ASM     1
#define MOM_QPOW_NVPTX_SSCP    1
[[gnu::always_inline]] inline bool nvptx_sscp_target() {
  bool r = false;
  __acpp_if_target_sscp(namespace jit = sycl::AdaptiveCpp_jit; namespace query = jit::reflection_query;
                        r = jit::knows<query::compiler_backend>() &&
                            jit::reflect<query::compiler_backend>() == jit::compiler_backend::ptx &&
                            jit::knows<query::target_vendor_id>() &&
                            jit::reflect<query::target_vendor_id>() == jit::vendor_id::nvidia;);
  return r;
}
#define MOM_QPOW_IF_NVPTX(...) __acpp_if_target_sscp(if (nvptx_sscp_target()){__VA_ARGS__})
#else
#define MOM_QPOW_IF_NVPTX(...)
#endif

// x * kEps without a 64-bit multiply-add where that pays: NVPTX gets mul.wide.u32 spelled out (LLVM writes the
// product as a 64-bit mad.lo, which ptxas expands with one more add); elsewhere two 32-bit subtractions.
[[gnu::always_inline]] inline uint64_t eps_mul(const uint32_t x) {
#if defined(MOM_QPOW_NVPTX_ASM)
  MOM_QPOW_IF_NVPTX(uint64_t r; asm("mul.wide.u32 %0, %1, 0xffffffff;" : "=l"(r) : "r"(x)); return r;)
#endif
  // x * (2^32 - 1) = (x << 32) - x, as 32-bit halves: LLVM would turn the 64-bit form back into a multiply.
  const uint32_t lo = 0u - x, hi = x - (x != 0);
  return static_cast<uint64_t>(hi) << 32 | lo;
}

// NVPTX's forms: the lazy reduction below, the negated S-box products and the two-dot-product rows. The host build
// stays exact; MOM_QPOW_DEVICE_MODEL builds the NVPTX values on the host for tests.
#if (defined(__NVPTX__) && !defined(MOM_QPOW_HOST_TEST)) || defined(MOM_QPOW_DEVICE_MODEL)
#define MOM_QPOW_NVPTX_FORMS 1
#endif

// The Linux DPC++ CUDA search can absorb round constants without changing the shared host layout.
#if defined(__linux__) && !defined(_WIN32) && defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && \
    !defined(MOM_SYCL_ADAPTIVECPP) && !defined(MOM_QPOW_HOST_TEST)
#define MOM_QPOW_COMPACT 1
#endif

// Host/device shared layout for the first-layer step sums (`Steps::t`). Defined in both passes of CUDA-enabled builds
// (and MOM_QPOW_NVPTX_FORMS for device-only compiles and host tests) so sizeof(Steps) matches across every worker
// while Intel, AMD and OpenCL builds keep Steps at 1,536 B and skip the setup loop.
#if defined(MOM_SYCL_HAS_CUDA) || defined(MOM_SYCL_ADAPTIVECPP_CUDA) || defined(MOM_QPOW_NVPTX_FORMS)
#define MOM_QPOW_STEP_SUMS 1
#endif

// Lazy device reduction (NVPTX): fold skips its carry correction (lo within hi * kEps of 2^64), rare on these
// well-mixed values; the hashes that slip are counted in DEVELOPMENT.md. Lazy reduction can lose shares. The host
// checks each stored candidate against its exact hash.
#if defined(MOM_QPOW_NVPTX_FORMS)
inline constexpr bool kLazy = true;
#else
inline constexpr bool kLazy = false;
#endif

// hi * 2^64 + lo = lo - h1 + h0 kEps (mod p) for hi = h0 + 2^32 h1.
[[gnu::always_inline]] inline uint64_t reduce128(const uint64_t hi, const uint64_t lo) {
#if defined(MOM_QPOW_AMD)
  return amd::reduce(hi, lo);
#else
  const uint64_t t1 = eps_mul(static_cast<uint32_t>(hi));
  uint64_t t0 = lo - (hi >> 32);
  if (lo < (hi >> 32)) t0 -= kEps; // t0 >= 2^64 - 2^32 after the borrow, so this cannot borrow again
  uint64_t t2 = t0 + t1;
  if (t2 < t1) t2 += kEps;
  return t2;
#endif
}

// Whether s = a + b wrapped. SPIR-V reads it from the high words: IGC spells a 64-bit compare as three compares and
// two selects (Arc B580, this file's kernel: +1.9 %). The host test checks that form.
[[gnu::always_inline]] inline bool wrapped(const uint64_t a, const uint64_t b, const uint64_t s) {
#if defined(__SPIR__) || defined(MOM_QPOW_HOST_TEST)
  const uint32_t x = a >> 32, y = b >> 32, z = s >> 32;
  return ((x & y) | ((x | y) & ~z)) >> 31;
#else
  return s < a;
#endif
}

// a + b for b < p: a wrap leaves the sum at most p - 2, so adding kEps cannot wrap again.
[[gnu::always_inline]] inline uint64_t add_small(const uint64_t a, const uint64_t b) {
#if defined(MOM_QPOW_AMD)
  return amd::add_small(a, b);
#else
  uint64_t s = a + b;
  if (wrapped(b, a, s)) s += kEps;
  return s;
#endif
}

#if defined(MOM_QPOW_NVPTX_ASM)
// %ctaid.y: zero in the kernel's one-dimensional grid, but a value ptxas cannot fold, so initial Acc carries pair into
// IADD3.X instead of materialising a SEL and ~h enters IADD3.X without a LOP3.
[[gnu::always_inline]] inline uint32_t grid_y() {
  MOM_QPOW_IF_NVPTX(uint32_t r; asm("mov.u32 %0, %%ctaid.y;" : "=r"(r)); return r;)
  return 0;
}
#define MOM_QPOW_ZERO grid_y()
#else
#define MOM_QPOW_ZERO 0
#endif

// lo + 2^64 * hi for a small hi: the linear layers add up to 28 words before one reduction.
struct Acc {
  uint64_t lo;
  uint32_t hi;
};

// NVPTX gets the 96-bit sums as 32-bit carry chains. Elsewhere the carries are written as branches: ptxas then
// predicates one add instead of selecting the carry and adding it.
[[gnu::always_inline]] inline Acc acc_add(const Acc a, const Acc b) {
#if defined(MOM_QPOW_NVPTX_ASM)
  MOM_QPOW_IF_NVPTX(Acc r; asm("%{\n\t"
                               ".reg .u32 a0, a1, b0, b1, r0, r1;\n\t"
                               "mov.b64 %{a0, a1%}, %2;\n\t"
                               "mov.b64 %{b0, b1%}, %4;\n\t"
                               "add.cc.u32 r0, a0, b0;\n\t"
                               "addc.cc.u32 r1, a1, b1;\n\t"
                               "addc.u32 %1, %3, %5;\n\t"
                               "mov.b64 %0, %{r0, r1%};\n\t"
                               "%}" : "=l"(r.lo),
                               "=r"(r.hi) : "l"(a.lo), "r"(a.hi), "l"(b.lo), "r"(b.hi));
                    return r;)
#endif
#if defined(MOM_QPOW_AMD)
  Acc r = a;
  amd::acc_add(r.lo, r.hi, b.lo, b.hi);
  return r;
#else
  Acc r{a.lo + b.lo, a.hi + b.hi};
  if (wrapped(b.lo, a.lo, r.lo)) ++r.hi;
  return r;
#endif
}

[[gnu::always_inline]] inline Acc acc_add(const Acc a, const uint64_t x) { return acc_add(a, Acc{x, 0}); }

// 2^K a, for sums that stay below 2^96: two funnel shifts on NVPTX avoid high-word shift/OR masks.
template <unsigned K> [[gnu::always_inline]] inline Acc acc_shl(const Acc a) {
#if defined(MOM_QPOW_NVPTX_ASM)
  MOM_QPOW_IF_NVPTX(Acc r; asm("%{\n\t"
                               ".reg .u32 a0, a1, r0, r1;\n\t"
                               "mov.b64 %{a0, a1%}, %2;\n\t"
                               "shl.b32 r0, a0, %3;\n\t"
                               "shf.l.clamp.b32 r1, a0, a1, %3;\n\t"
                               "shf.l.clamp.b32 %1, a1, %4, %3;\n\t"
                               "mov.b64 %0, %{r0, r1%};\n\t"
                               "%}" : "=l"(r.lo),
                               "=r"(r.hi) : "l"(a.lo), "n"(K), "r"(a.hi));
                    return r;)
#endif
  return {a.lo << K, (a.hi << K) + static_cast<uint32_t>(a.lo >> (64 - K))};
}

#if defined(MOM_QPOW_COMPACT)
// Subtract center * B in the high limb, before the lazy fold wraps. B = 2^32.
[[gnu::always_inline]] inline uint64_t centered_fold(const Acc a, const int center) {
  uint64_t r;
  asm("%{\n\t"
      ".reg .u32 a0, a1, r0, r1;\n\t"
      "mov.b64 %{a0, a1%}, %1;\n\t"
      "sub.cc.u32 r0, a0, %2;\n\t"
      "addc.u32 r1, a1, %2;\n\t"
      "add.u32 r1, r1, %3;\n\t"
      "mov.b64 %0, %{r0, r1%};\n\t"
      "%}"
      : "=l"(r)
      : "l"(a.lo), "r"(a.hi), "r"(-1 - center));
  return r;
}
#endif

// hi * kEps < 2^37 here, so a wrap leaves r below it and adding kEps cannot wrap again.
[[gnu::always_inline]] inline uint64_t fold(const Acc a) {
#if defined(MOM_QPOW_NVPTX_ASM)
  // a.lo + a.hi * (2^32 - 1) = (a0 - a2) + 2^32 (a1 + a2 - 1 + [a0 >= a2]) (mod 2^64), in two 32-bit adds.
  MOM_QPOW_IF_NVPTX(uint64_t r; asm("%{\n\t"
                                    ".reg .u32 a0, a1, r0, r1;\n\t"
                                    "mov.b64 %{a0, a1%}, %1;\n\t"
                                    "sub.cc.u32 r0, a0, %2;\n\t"
                                    "addc.u32 r1, a1, %2;\n\t"
                                    "add.u32 r1, r1, -1;\n\t"
                                    "mov.b64 %0, %{r0, r1%};\n\t"
                                    "%}" : "=l"(r) : "l"(a.lo),
                                    "r"(a.hi));
                    return r;)
#endif
#if defined(MOM_QPOW_AMD)
  return amd::fold(a.lo, a.hi);
#else
  const uint64_t e = eps_mul(a.hi), r = a.lo + e;
  return !kLazy && wrapped(a.lo, e, r) ? r + kEps : r;
#endif
}

// fold(a) + k, exact on every backend and without a multiply, for a constant k whose low word is at least a.hi and
// whose high word plus a.hi is at most 2^32 - 2: 2^64 a.hi = 2^32 a.hi - a.hi, so k takes a.hi into its words without
// a borrow or a carry and stays below p, which add_small needs. NVPTX folds the wrap correction + c * kEps in six
// 32-bit adds with no IADD.64.
[[gnu::always_inline]] inline uint64_t add_rc(const Acc a, const uint64_t k) {
#if defined(MOM_QPOW_NVPTX_ASM)
  MOM_QPOW_IF_NVPTX(uint64_t r; asm("%{\n\t"
                                    ".reg .u32 a0, a1, k0, k1, t0, t1, s0, s1, r0, r1, c, nc, d;\n\t"
                                    ".reg .pred q;\n\t"
                                    "mov.b64 %{a0, a1%}, %1;\n\t"
                                    "mov.b64 %{k0, k1%}, %3;\n\t"
                                    "sub.u32 t0, k0, %2;\n\t"
                                    "add.u32 t1, k1, %2;\n\t"
                                    "add.cc.u32 s0, a0, t0;\n\t"
                                    "addc.cc.u32 s1, a1, t1;\n\t"
                                    "addc.u32 c, 0, 0;\n\t"
                                    "setp.eq.u32 q, c, 0;\n\t"
                                    "selp.u32 nc, 1, 0, q;\n\t"
                                    "add.cc.u32 d, nc, 0xffffffff;\n\t"
                                    "addc.cc.u32 r0, s0, 0xffffffff;\n\t"
                                    "addc.u32 r1, s1, 0xffffffff;\n\t"
                                    "add.cc.u32 d, c, 0xffffffff;\n\t"
                                    "addc.u32 r1, r1, 0;\n\t"
                                    "mov.b64 %0, %{r0, r1%};\n\t"
                                    "%}" : "=l"(r) : "l"(a.lo),
                                    "r"(a.hi), "l"(k));
                    return r;)
#endif
  const uint32_t lo = static_cast<uint32_t>(k) - a.hi, hi = static_cast<uint32_t>(k >> 32) + a.hi;
  return add_small(a.lo, uint64_t{hi} << 32 | lo);
}

// a * b + c for a row sum c, reduced once; c is folded first (once per row: the compiler shares the fold between the
// row's twelve calls). NVPTX takes diag_row instead.
[[gnu::always_inline]] inline uint64_t mul_add(const uint64_t a, const uint64_t b, const Acc c) {
  uint64_t hi, lo;
#if defined(MOM_QPOW_AMD)
  amd::product(a, b, hi, lo, fold(c));
#else
  const uint64_t sum = fold(c);
  product(a, b, hi, lo);
  lo += sum;
  hi += lo < sum; // the product's high word is at most 2^64 - 2, so the carry fits
#endif
  return reduce128(hi, lo);
}

// a * b.
[[gnu::always_inline]] inline uint64_t mul(const uint64_t a, const uint64_t b) {
  uint64_t hi, lo;
  product(a, b, hi, lo);
  return reduce128(hi, lo);
}

inline uint64_t canon(const uint64_t x) { return x >= kP ? x - kP : x; }

// x * x.
[[gnu::always_inline]] inline uint64_t square(const uint64_t x) {
#if defined(MOM_QPOW_AMD)
  uint64_t hi, lo;
  amd::square(x, hi, lo);
  return reduce128(hi, lo);
#else
  return mul(x, x);
#endif
}

// NVPTX S-boxes take their products negated: neg_mul(a, b) = -a b and neg_square(a) = -a^2 (mod p), so the chain
// DPC++ computes x^3 and -x^4 from -x^2 in parallel, then x^7 = neg_mul(x^3, -x^4). For a = x + 2^32 y, b = u + 2^32 v
// the four 32x32 products take q = x v + y u + 2e as their 64-bit addends: A = x u + q and D = y v + q + carry, whose
// carries ptxas chains through IMAD.WIDE.U32.X, and -a b = -A - e D - 2 + j + 2^32 top (mod p), with j the carry of q
// and top that of D (A's carry is already in D), folds in five 32-bit adds (neg_fold).
// The fold is lazy: it predicts its final correction from one carry, which goes wrong only when -a b mod p is in
// [e, 2e] (e = 2^32 - 1), for about one operand in 7 * 2^32 (DEVELOPMENT.md). Lazy reduction can lose shares. The host
// checks each stored candidate against its exact hash. MOM_QPOW_DEVICE_MODEL builds the same arithmetic in C.
#if defined(MOM_QPOW_NVPTX_FORMS) || defined(MOM_QPOW_NVPTX_SSCP)
inline constexpr uint64_t kNeg2e = 0 - 2 * kEps; // q - kNeg2e = q + 2e, q - kP = q + e
#endif
#if defined(MOM_QPOW_NVPTX_ASM)
// The fold of the negated product from A, D and the carries j (of q) and top (of D). Its final correction, r + kP
// when h0 = ah + d + 1 - top carries (b), rides in the carries already there: h0 + b, and b into l + d, give
// {l, h} = r + b kP (mod 2^64) without a 64-bit add (an IADD.64 issues like about three instructions here). The zero
// added to ~h must be one ptxas cannot fold: with a literal zero it spends a LOP3 on ~h, with this one ~h goes into
// the IADD3.X as is. The compact form uses ~(h + b) = ~h + (-b) modulo 2^32. Select the mask while
// computing the low carries so that the final IADD3.X can consume both carries and ~h.
#if defined(MOM_QPOW_COMPACT)
#define MOM_QPOW_HIGH_CARRY "setp.ne.u32 w, b, 0; selp.u32 c, 0xffffffff, 0, w;\n\t"
#define MOM_QPOW_HIGH_ADD   "addc.u32 h, c, n;\n\t"
#else
#define MOM_QPOW_HIGH_CARRY          \
  "add.cc.u32 t, b, 0xffffffff;\n\t" \
  "addc.u32 h, h, 0;\n\t"
#define MOM_QPOW_HIGH_ADD "addc.u32 h, %5, n;\n\t"
#endif
[[gnu::always_inline]] inline uint64_t neg_fold(const uint64_t A, const uint64_t D, const uint32_t j,
                                                const uint32_t top) {
  MOM_QPOW_IF_NVPTX(uint64_t r;
                    asm("%{\n\t"
                        ".reg .u32 al, ah, d, dh, l, h, c, b, t, n;\n\t"
                        ".reg .pred w;\n\t"
                        "mov.b64 %{al, ah%}, %1;\n\t"
                        "mov.b64 %{d, dh%}, %2;\n\t"
                        "setp.eq.u32 w, %4, 0;\n\t"
                        "selp.u32 c, 1, 0, w;\n\t"
                        "add.cc.u32 t, c, 0xffffffff;\n\t" // carry in: 1 - top
                        "addc.cc.u32 h, ah, d;\n\t"
                        "addc.u32 b, 0, 0;\n\t" MOM_QPOW_HIGH_CARRY "add.cc.u32 t, %3, 0xffffffff;\n\t" // carry in: j
                        "not.b32 n, al;\n\t"
                        "addc.cc.u32 l, dh, n;\n\t"
                        "not.b32 n, h;\n\t" MOM_QPOW_HIGH_ADD "add.cc.u32 t, b, 0xffffffff;\n\t" // carry in: b
                        "addc.cc.u32 l, l, d;\n\t"
                        "addc.u32 h, h, 0;\n\t"
                        "mov.b64 %0, %{l, h%};\n\t"
                        "%}" : "=l"(r) : "l"(A),
                        "l"(D), "r"(j), "r"(top), "r"(grid_y()));
                    return r;)
  return 0;
}

#undef MOM_QPOW_HIGH_CARRY
#undef MOM_QPOW_HIGH_ADD

[[gnu::always_inline]] inline uint64_t neg_mul(const uint64_t a, const uint64_t b) {
  MOM_QPOW_IF_NVPTX(uint64_t A, D; uint32_t j, top; asm("%{\n\t"
                                                        ".reg .u32 x, y, u, v;\n\t"
                                                        ".reg .u64 q, m;\n\t"
                                                        "mov.b64 %{x, y%}, %4;\n\t"
                                                        "mov.b64 %{u, v%}, %5;\n\t"
                                                        "mul.wide.u32 q, y, u;\n\t"
                                                        "sub.u64 q, q, %6;\n\t"
                                                        "mul.wide.u32 m, x, v;\n\t"
                                                        "mul.wide.u32 %0, x, u;\n\t"
                                                        "mul.wide.u32 %1, y, v;\n\t"
                                                        "add.cc.u64 q, q, m;\n\t"
                                                        "addc.u32 %2, 0, 0;\n\t"
                                                        "add.cc.u64 %0, %0, q;\n\t"
                                                        "addc.cc.u64 %1, %1, q;\n\t"
                                                        "addc.u32 %3, 0, 0;\n\t"
                                                        "%}" : "=l"(A),
                                                        "=l"(D), "=r"(j), "=r"(top) : "l"(a), "l"(b), "l"(kNeg2e));
                    return neg_fold(A, D, j, top);)
  return 0;
}

// q = 2 (x y + e) from one product.
[[gnu::always_inline]] inline uint64_t neg_square(const uint64_t a) {
  MOM_QPOW_IF_NVPTX(uint64_t A, D; uint32_t j, top; asm("%{\n\t"
                                                        ".reg .u32 x, y, ml, mh;\n\t"
                                                        ".reg .u64 q;\n\t"
                                                        "mov.b64 %{x, y%}, %4;\n\t"
                                                        "mul.wide.u32 q, y, x;\n\t"
                                                        "sub.u64 q, q, %5;\n\t"
                                                        "mul.wide.u32 %0, x, x;\n\t"
                                                        "mul.wide.u32 %1, y, y;\n\t"
                                                        "mov.b64 %{ml, mh%}, q;\n\t"
                                                        "add.cc.u32 ml, ml, ml;\n\t"
                                                        "addc.cc.u32 mh, mh, mh;\n\t"
                                                        "addc.u32 %2, 0, 0;\n\t"
                                                        "mov.b64 q, %{ml, mh%};\n\t"
                                                        "add.cc.u64 %0, %0, q;\n\t"
                                                        "addc.cc.u64 %1, %1, q;\n\t"
                                                        "addc.u32 %3, 0, 0;\n\t"
                                                        "%}" : "=l"(A),
                                                        "=l"(D), "=r"(j), "=r"(top) : "l"(a), "l"(kP));
                    return neg_fold(A, D, j, top);)
  return 0;
}
#elif defined(MOM_QPOW_DEVICE_MODEL)
inline uint64_t neg_fold(const uint64_t A, const uint64_t D, const uint32_t j, const uint32_t top) {
  const uint32_t al = static_cast<uint32_t>(A), ah = A >> 32, d = static_cast<uint32_t>(D), dh = D >> 32;
  const uint64_t h0 = uint64_t{ah} + d + (top == 0), l0 = uint64_t{dh} + static_cast<uint32_t>(~al) + j,
                 l1 = (l0 & kEps) + d;
  const uint32_t h = ~static_cast<uint32_t>(h0) + static_cast<uint32_t>(l0 >> 32) + static_cast<uint32_t>(l1 >> 32);
  const uint64_t r = (l1 & kEps) | uint64_t{h} << 32;
  return h0 >> 32 ? r + kP : r;
}

inline uint64_t neg_mul(const uint64_t a, const uint64_t b) {
  const uint64_t x = static_cast<uint32_t>(a), y = a >> 32, u = static_cast<uint32_t>(b), v = b >> 32;
  const uint64_t m = x * v, q = y * u - kNeg2e + m, A = x * u + q;
  const unsigned __int128 D = static_cast<unsigned __int128>(y * v) + q + (A < q);
  return neg_fold(A, static_cast<uint64_t>(D), q < m, static_cast<uint32_t>(D >> 64));
}

inline uint64_t neg_square(const uint64_t a) {
  const uint64_t x = static_cast<uint32_t>(a), y = a >> 32, q = y * x - kP, A = x * x + 2 * q;
  const unsigned __int128 D = static_cast<unsigned __int128>(y * y) + 2 * q + (A < 2 * q);
  return neg_fold(A, static_cast<uint64_t>(D), static_cast<uint32_t>(q >> 63), static_cast<uint32_t>(D >> 64));
}
#endif

[[gnu::always_inline]] inline uint64_t sbox(const uint64_t x) {
#if defined(MOM_QPOW_NVPTX_FORMS)
  // neg_mul starts with hi(a) * lo(b). Put the square second so that product can start before its high limb.
  const uint64_t x2 = neg_square(x), x3 = neg_mul(x, x2), x4 = neg_square(x2);
  return neg_mul(x3, x4);
#else
#if defined(MOM_QPOW_NVPTX_SSCP)
  MOM_QPOW_IF_NVPTX(const uint64_t x2 = neg_square(x), x3 = neg_mul(x, x2), x6 = neg_square(x3); return neg_mul(x, x6);)
#endif
  const uint64_t x2 = square(x), x3 = mul(x2, x), x4 = square(x2);
  return mul(x3, x4);
#endif
}

#if defined(MOM_QPOW_COMPACT)
// For a = x + By and b = u + Bv, the last negative product gives -ab - B*key - 3 modulo p.
// The low dot takes 1-m for the carry m of y*u + key. The second cross carry j stays separate.
[[gnu::always_inline]] inline uint64_t keyed_box(const uint64_t x, const uint64_t key) {
  const uint64_t x2 = neg_square(x), x3 = neg_mul(x, x2), x4 = neg_square(x2);
  uint64_t A, D;
  uint32_t j, top;
  asm("%{\n\t"
      ".reg .u32 x,y,u,v,m,t; .reg .u64 q,w; .reg .pred p;\n\t"
      "mov.b64 %{x,y%},%4; mov.b64 %{u,v%},%5;\n\t"
      "mul.wide.u32 q,y,u; add.cc.u64 q,q,%6; addc.u32 m,0,0;\n\t"
      "mul.wide.u32 w,x,v; add.cc.u64 q,q,w; addc.u32 %2,0,0;\n\t"
      "mul.wide.u32 %0,x,u; mul.wide.u32 %1,y,v;\n\t"
      "setp.eq.u32 p,m,0; selp.u32 t,1,0,p; add.cc.u32 t,t,0xffffffff;\n\t"
      "addc.cc.u64 %0,%0,q; addc.cc.u64 %1,%1,q; addc.u32 %3,0,0;\n\t"
      "%}"
      : "=l"(A), "=l"(D), "=r"(j), "=r"(top)
      : "l"(x3), "l"(x4), "l"(key));
  return neg_fold(A, D, j, top);
}
#endif

// NVPTX constant space keeps the indexed round tables out of global memory.
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
using RoundWord = uint64_t __attribute__((address_space(4)));
#else
using RoundWord = uint64_t;
#endif

// Round constants (seed 0x3141592653589793) and the internal diagonal, qp-poseidon src/poseidon2.rs.
inline constexpr RoundWord kInternalRc[22] = {
    0x97f7798a784ad863, 0xd1d2bf082f60d4f0, 0x69a377a79f9ad206, 0xa9d06906a3858e24, 0x295275001eede5b5,
    0x5874e441117bd746, 0x8a084bbba8ed86cc, 0x3defd7645cde6425, 0x3998cfe6871cc137, 0x3e52ef8bca48314a,
    0x964a209f85dc9ecc, 0x3fcc9ee82cc4577e, 0x8e79b4a5d0096d6d, 0x8492362ad2392556, 0xee72f470262574d6,
    0x1e0e18496da2444a, 0x0f3a74bf215eaac6, 0x1b061b76a1c0ded3, 0x192c42d86803d7a6, 0xf6d49ff997ae0260,
    0x3ec372e7a0fa3786, 0x5538cdf4f23445d3};
inline constexpr uint64_t kDiag[12] = {0xc3b6c08e23ba9300, 0xd84b5de94a324fb6, 0x0d0c371c5b35b84f, 0x7964f570e7188037,
                                       0x5daf18bbd996604b, 0x6743bc47b9595257, 0x5528b9362c59bb70, 0xac45e25b7127b68b,
                                       0xa2077d7dfbb606b5, 0xf3faac6faee378ae, 0x0c6388b51545e883, 0xd27dbb6944917b60};

// NVPTX internal rows D x + C + beta_i (mod p) as two dot products and an exact four-add fold, no 128-bit product. With
// B = 2^32 and e = B - 1 (B^2 = e and B e = -1 mod p), split (+D or -D) = u + e v and (+B D or -B D) = w + e z (mod p)
// in radix e. On rows (0, 8, 9) where (+D, +B D) leaves x0 v + x1 z + L no room below 2^64, complementing one half
// (~x0 = e - x0 on rows 8, 9 with -D, or ~x1 = e - x1 on row 0 with -B D) keeps v + z <= 2^32 - 3 and lets all twelve
// rows use the positive fold. internal_shift() absorbs each row's bias (-e D or +D) into pre/q.
#if defined(MOM_QPOW_NVPTX_FORMS) || defined(MOM_QPOW_NVPTX_SSCP)
struct DiagRow {
  uint32_t u, v, w, z;
  bool neg0, neg1, wide; // wide classifies coefficient ranges for the field tests
};
constexpr DiagRow diag_split(const uint64_t d, const bool neg0, const bool neg1) {
  const uint64_t d0 = d << 32, d1 = (d >> 32) * kEps;
  const uint64_t bd = d0 >= kP - d1 ? d0 - (kP - d1) : d0 + d1;
  const uint64_t r = neg0 ? kP - d : d, b = neg1 ? kP - bd : bd, u = r % kEps, w = b % kEps;
  return {static_cast<uint32_t>(u),
          static_cast<uint32_t>(r / kEps),
          static_cast<uint32_t>(w),
          static_cast<uint32_t>(b / kEps),
          neg0,
          neg1,
          u + w > kEps - 1};
}
struct DiagRows {
  DiagRow row[12];
};
constexpr DiagRows diag_rows() {
  DiagRows t{};
  for (unsigned i = 0; i < 12; ++i) {
    t.row[i] = diag_split(kDiag[i], false, false);
    if (uint64_t{t.row[i].v} + t.row[i].z > kEps - 2) {
      t.row[i] = diag_split(kDiag[i], true, false);
      if (uint64_t{t.row[i].v} + t.row[i].z > kEps - 2) t.row[i] = diag_split(kDiag[i], false, true);
    }
  }
  return t;
}
inline constexpr DiagRows kDiagRows = diag_rows();
static_assert([] {
  for (const DiagRow& k : kDiagRows.row)
    if (uint64_t{k.v} + k.z > kEps - 2 || (k.neg0 && k.neg1)) return false;
  return true;
}(), "each internal row needs v + z <= 2^32 - 3 with at most one complemented half");

// C = K + 2^64 L, with L <= 12 for the sum of twelve lanes and q. Use these limbs directly in both dot products.
struct RowSums {
  uint64_t k, l;
};
[[gnu::always_inline]] inline RowSums row_sums(const Acc c) { return {c.lo, c.hi}; }

// A = K + x0' u + x1' w can carry twice. Each carry adds one to Q = L + x0' v + x1' z since 2^64 = e (mod p).
// Q fits even with both carries by v + z <= B - 3. For the low words A = a + B h and Q = d + B g,
// A + e Q + B = a - d - g + B (h + d + 1) (mod p). Fold the carry of H = h + d + [a >= d] into both limbs.
[[gnu::always_inline]] inline uint64_t diag_row(const uint64_t x, const DiagRow k, const RowSums& r) {
  uint64_t o = 0;
#if defined(MOM_QPOW_NVPTX_ASM)
#define MOM_QPOW_ROW_HEAD                                      \
  "%{\n\t"                                                     \
  ".reg .u32 x, y, u, v, w, z, a, h, d, g, t, H, c, n, l;\n\t" \
  ".reg .u64 A, Q, m;\n\t"                                     \
  ".reg .pred p;\n\t"                                          \
  "mov.b64 %{x, y%}, %1;\n\t"                                  \
  "mov.b64 %{u, v%}, %2;\n\t"                                  \
  "mov.b64 %{w, z%}, %3;\n\t"
#if defined(MOM_QPOW_COMPACT)
// Take the high half first to bound register pressure across unrolled rounds.
#define MOM_QPOW_ROW_DOTS     \
  "mul.wide.u32 m, y, w;\n\t" \
  "add.cc.u64 A, m, %4;\n\t"  \
  "mul.wide.u32 m, y, z;\n\t" \
  "addc.u64 Q, m, %5;\n\t"    \
  "mul.wide.u32 m, x, u;\n\t" \
  "add.cc.u64 A, A, m;\n\t"   \
  "mul.wide.u32 m, x, v;\n\t" \
  "addc.u64 Q, Q, m;\n\t"
#else
#define MOM_QPOW_ROW_DOTS     \
  "mul.wide.u32 m, x, u;\n\t" \
  "add.cc.u64 A, m, %4;\n\t"  \
  "mul.wide.u32 m, x, v;\n\t" \
  "addc.u64 Q, m, %5;\n\t"    \
  "mul.wide.u32 m, y, w;\n\t" \
  "add.cc.u64 A, A, m;\n\t"   \
  "mul.wide.u32 m, y, z;\n\t" \
  "addc.u64 Q, Q, m;\n\t"
#endif
// The carry words feed the next carry through add.cc n, c, -1 (or 1 - c through setp/selp): ptxas turns them back
// into predicates (IADD.X with !P, IADD3.X with two carries).
#define MOM_QPOW_ROW_FOLD            \
  "mov.b64 %{a, h%}, A;\n\t"         \
  "mov.b64 %{d, g%}, Q;\n\t"         \
  "sub.cc.u32 t, a, d;\n\t"          \
  "addc.cc.u32 H, h, d;\n\t"         \
  "addc.u32 c, 0, 0;\n\t"            \
  "setp.eq.u32 p, c, 0;\n\t"         \
  "selp.u32 n, 1, 0, p;\n\t"         \
  "add.cc.u32 n, n, 0xffffffff;\n\t" \
  "not.b32 g, g;\n\t"                \
  "addc.cc.u32 l, t, g;\n\t"         \
  "addc.u32 H, H, 0xffffffff;\n\t"   \
  "add.cc.u32 n, c, 0xffffffff;\n\t" \
  "addc.u32 H, H, 0;\n\t"            \
  "mov.b64 %0, %{l, H%};\n\t"        \
  "%}"
  MOM_QPOW_IF_NVPTX(
      const uint64_t uv = uint64_t{k.v} << 32 | k.u, wz = uint64_t{k.z} << 32 | k.w;
      if (k.neg0) asm(MOM_QPOW_ROW_HEAD "not.b32 x, x;\n\t" MOM_QPOW_ROW_DOTS MOM_QPOW_ROW_FOLD : "=l"(o) : "l"(x),
                      "l"(uv), "l"(wz), "l"(r.k), "l"(r.l));
      else if (k.neg1) asm(MOM_QPOW_ROW_HEAD "not.b32 y, y;\n\t" MOM_QPOW_ROW_DOTS MOM_QPOW_ROW_FOLD : "=l"(o) : "l"(x),
                           "l"(uv), "l"(wz), "l"(r.k), "l"(r.l));
      else asm(MOM_QPOW_ROW_HEAD MOM_QPOW_ROW_DOTS MOM_QPOW_ROW_FOLD : "=l"(o) : "l"(x), "l"(uv), "l"(wz), "l"(r.k),
               "l"(r.l));
      return o;)
#undef MOM_QPOW_ROW_HEAD
#undef MOM_QPOW_ROW_DOTS
#undef MOM_QPOW_ROW_FOLD
#else
  const uint64_t x0 = k.neg0 ? ~static_cast<uint32_t>(x) : static_cast<uint32_t>(x),
                 x1 = k.neg1 ? ~static_cast<uint32_t>(x >> 32) : (x >> 32), m = x1 * k.w;
  const uint64_t a0 = x0 * k.u + r.k, A = a0 + m;
  const uint64_t Q = x0 * k.v + r.l + (a0 < r.k) + x1 * k.z + (A < m);
  const uint32_t a = static_cast<uint32_t>(A), h = A >> 32, d = static_cast<uint32_t>(Q), g = Q >> 32;
  const uint64_t H = uint64_t{h} + d + (a >= d), l = uint64_t{a - d} + ~g + 1 - (H >> 32);
  o = (l & kEps) |
      uint64_t{static_cast<uint32_t>(H) + static_cast<uint32_t>(H >> 32) + static_cast<uint32_t>(l >> 32) - 1} << 32;
#endif
  return o;
}
#endif
// External round constants: rounds 0-3 initial, 4-7 terminal.
inline constexpr RoundWord kExternalRc[8][12] = {
    {0xc002e770975b1607, 0xbca51a8dfe14593a, 0x72938dfbe774f7f9, 0xe4f2fe29e03234ac, 0xd5e0ba2f541b6449,
     0xec33b868f3cc46c1, 0x486dcb55419d475a, 0x6c1cb2a358cc24f1, 0xe3f30d509a1436bb, 0xd9a64f068dca7c29,
     0xe59b3f57aabba1ae, 0x2a3dd4505b478fdc},
    {0xada1f8dc7676ed25, 0x2711aa8b5509d516, 0x4ae6acd0c9c92897, 0x56eb3d6b5256d67a, 0x1f7a9d55923bf51e,
     0x3600427d397a7f68, 0xe5076df75b72c3d0, 0xfcd59aa12c6090ad, 0xcd895e8c68b57a9e, 0x41df7ef9d730ae3e,
     0xee3e2b889abe977d, 0xd29bb7edbeb9c405},
    {0x7d5c08eef608e382, 0x89ae889caaf0802c, 0xb35a8e976d2af617, 0xdb14234eafaf5173, 0x78f04462d48b1c98,
     0x265293b0e47ce88a, 0x999a649b69b9d32f, 0x64b0a186698e01d3, 0xee0b22d0dfae8bb8, 0x4fd53e50ca04a7ee,
     0x5762bfe181f25047, 0xf51593e2beb5e3bd},
    {0x1e5e2b5760e32477, 0x622462a1f9aaaeed, 0xaa284b3ecdb222ae, 0x63c8e72f542bf3fc, 0x3ba588cacb43b5e0,
     0x23eda6f3c99150dd, 0xaad3bea4baac9a5a, 0xe9da8d699b94184a, 0xcdb13f4cd93e024c, 0x902cbd0956f655e3,
     0x5b4e40ffc759532f, 0xde795c20a2357af7},
    {0x7b72c539e0ea4c6e, 0x144573dae2ce9976, 0x802028b68f35fc88, 0x6d36c5022c4fe7c2, 0xa205d0ffa9b9def3,
     0xf6e7e38b1ea6ba2f, 0x34f7909ae5258d64, 0xb0464d9d77b97fca, 0x64ddb9d5de7e00a6, 0x0ed0d75c27975d97,
     0x1cbb36f11127338b, 0x6673e505cfd0b6ba},
    {0x605f902830872e01, 0x3fd5eb927e95fe4f, 0xe81025b5a24c69cd, 0xf7d0ce75de23f74e, 0xf39942b6a8585089,
     0x6d808a08f7b71df6, 0xf8806b6588f49a8b, 0x57df2d8c2a32107a, 0x16e7c2074d654a2d, 0x213de241fcf33835,
     0xb0f2b8905a0976f6, 0xd8e3cf2bbd355417},
    {0xe498691679d9330f, 0x763b45d2a3821b28, 0x0908bf65eb0a1f0d, 0x7691eb2d194b24f4, 0x0e43551233ae13b2,
     0x93c393dbfc2fe76f, 0x98f607485d48cdea, 0xe3d95f30309819c0, 0x1ef581a93eaf6acf, 0x0b24c1b7a030fca4,
     0x624370be5670b327, 0x5f1e28615a11e486},
    {0xfe04051f909e042b, 0x7257e5b147fd3803, 0xe6ae134bb82f2e78, 0x5711fd5cf4784511, 0xf83a42660c08c0bc,
     0x2cd8c96d9a3ce855, 0x7d2ffb1bb0e17271, 0x85ae1528caea3811, 0x52a345d5c7adb0b8, 0x504c4c51f3faee94,
     0xbce34a649cfccaf9, 0xe0a3389266fb6dc9}};

// No constants to add to a layer's outputs.
inline constexpr RoundWord kNoRc[12] = {};

#if defined(MOM_QPOW_AMD_ASM) || (defined(MOM_QPOW_AMD) && defined(MOM_QPOW_AMD_DEVICE_MODEL))
#define MOM_QPOW_AMD_SHIFT 1
#endif

#if defined(MOM_QPOW_NVPTX_FORMS) || defined(MOM_QPOW_NVPTX_SSCP) || defined(MOM_QPOW_AMD_SHIFT) || \
    defined(MOM_QPOW_XE2)
// Compile-time field arithmetic on canonical words, for the tables below.
constexpr uint64_t const_add(const uint64_t a, const uint64_t b) { return a >= kP - b ? a - (kP - b) : a + b; }
constexpr uint64_t const_mul(const uint64_t a, const uint64_t b) {
  const uint64_t a0 = a & kEps, a1 = a >> 32, b0 = b & kEps, b1 = b >> 32, p0 = a0 * b0, p1 = a0 * b1, p2 = a1 * b0;
  const uint64_t mid = (p0 >> 32) + (p1 & kEps) + (p2 & kEps), lo = mid << 32 | (p0 & kEps);
  const uint64_t hi = a1 * b1 + (p1 >> 32) + (p2 >> 32) + (mid >> 32); // hi 2^64 + lo = lo + e h0 - h1 (mod p)
  return const_add(const_add(lo % kP, (hi & kEps) * kEps), kP - (hi >> 32));
}
constexpr uint64_t const_inverse(const uint64_t a) {
  uint64_t r = 1, b = a;
  for (uint64_t n = kP - 2; n; n >>= 1, b = const_mul(b, b))
    if (n & 1) r = const_mul(r, b);
  return r;
}

#if defined(MOM_QPOW_COMPACT)
// B * kEps = -1 mod p, so -B * key - 3 = offset.
constexpr uint64_t box_key(uint64_t offset) { return const_mul(kEps, const_add(offset, 3)); }
#endif

// In the common-sum form, lanes 1-11 hold x_i + d_i(j) before round j and lane 0 holds
// x_0 + r_j, so the S-box takes lane 0 as it is. Round j's layer then gives every lane its offset for round j + 1 if
// d_i(j) = (d_i(j + 1) - r_{j+1} - (beta_i - beta_0)) / D_i and q_j = r_{j+1} - beta_0 - sum_i d_i(j) joins the row
// sum. The beta offsets include the fold's B and any complemented half (diag_row). With
// r_22 = RC4[0] and d(22) = RC4 the last round leaves the terminal rounds' first constants in place, and pre = (r_0,
// d(0)) goes into the last initial layer in place of zeros.
struct InternalShift {
  uint64_t pre[12], q[22];
};
constexpr InternalShift internal_shift() {
  InternalShift t{};
  // Xe2 keeps round 4 in its loop with the other terminal constants.
#if defined(MOM_QPOW_XE2)
  constexpr auto& end = kNoRc;
#else
  constexpr auto& end = kExternalRc[4];
#endif
  uint64_t d[12] = {}, inverse[12] = {}, beta[12] = {};
  for (unsigned i = 0; i < 12; ++i) {
#if !defined(MOM_QPOW_AMD_SHIFT) && !defined(MOM_QPOW_XE2)
    uint64_t b = uint64_t{1} << 32;
    if (kDiagRows.row[i].neg0) b = const_add(b, kP - const_mul(kEps, kDiag[i]));
    if (kDiagRows.row[i].neg1) b = const_add(b, kDiag[i]);
    beta[i] = b;
#else
    // The fold adds B. Complementing A with a 34-bit addend also adds B^2 - 4B,
    // and complementing Q with a 33-bit addend adds e(B^2 - 2B), all modulo p.
    const auto row = amd::split_dot(kDiag[i]);
#if defined(MOM_QPOW_XE2)
    // Xe2 reserves another B in a negative second dot so its high word can take the fold carry.
    // This changes the bias by -B e = 1 (mod p).
    beta[i] = row.neg_q ? kP - (3 * kEps + 1) : row.neg_a ? kP - (2 * kEps + 3) : kEps + 1;
#else
    beta[i] = row.neg_q ? kP - (3 * kEps + 2) : row.neg_a ? kP - (2 * kEps + 3) : kEps + 1;
#endif
#endif
    if (i) {
      d[i] = end[i];
      inverse[i] = const_inverse(kDiag[i]);
    }
  }
#if defined(MOM_QPOW_COMPACT)
  // Work backwards through (diag(D)+J)u = d-beta. The sum of u is sum((d-beta)/D) / (1+sum(1/D)).
  // Only u[0] goes into this round's S-box output. Its input must still have the original round constant.
  d[0] = end[0];
  inverse[0] = const_inverse(kDiag[0]);
  uint64_t denom = 1;
  for (uint64_t v : inverse) denom = const_add(denom, v);
  const uint64_t scale = const_inverse(denom);
  for (unsigned j = 22; j--;) {
    uint64_t sum = 0;
    for (unsigned i = 0; i < 12; ++i) {
      d[i] = const_mul(const_add(d[i], kP - beta[i]), inverse[i]);
      sum = const_add(sum, d[i]);
    }
    sum = const_mul(sum, scale);
    for (unsigned i = 0; i < 12; ++i) d[i] = const_add(d[i], kP - const_mul(sum, inverse[i]));
    t.q[j] = box_key(d[0]);
    d[0] = kInternalRc[j];
  }
#else
  for (unsigned j = 22; j--;) {
    const uint64_t r = j < 21 ? kInternalRc[j + 1] : end[0];
    t.q[j] = const_add(r, kP - beta[0]);
    for (unsigned i = 1; i < 12; ++i) {
      const uint64_t diff = const_add(beta[i], kP - beta[0]);
      d[i] = const_mul(const_add(const_add(d[i], kP - r), kP - diff), inverse[i]);
      t.q[j] = const_add(t.q[j], kP - d[i]);
    }
  }
#endif
  t.pre[0] = kInternalRc[0];
  for (unsigned i = 1; i < 12; ++i) t.pre[i] = d[i];
  return t;
}
inline constexpr InternalShift kShift = internal_shift();
inline constexpr RoundWord kPreInternal[12] = {kShift.pre[0], kShift.pre[1], kShift.pre[2],  kShift.pre[3],
                                               kShift.pre[4], kShift.pre[5], kShift.pre[6],  kShift.pre[7],
                                               kShift.pre[8], kShift.pre[9], kShift.pre[10], kShift.pre[11]};
inline constexpr RoundWord kInternalQ[22] = {
    kShift.q[0],  kShift.q[1],  kShift.q[2],  kShift.q[3],  kShift.q[4],  kShift.q[5],  kShift.q[6],  kShift.q[7],
    kShift.q[8],  kShift.q[9],  kShift.q[10], kShift.q[11], kShift.q[12], kShift.q[13], kShift.q[14], kShift.q[15],
    kShift.q[16], kShift.q[17], kShift.q[18], kShift.q[19], kShift.q[20], kShift.q[21]};
#if defined(MOM_QPOW_COMPACT)
// Pull the next constants plus 14B back through E = (I+J) tensor M4. Undo I+J by subtracting
// one quarter of each column sum, then M4 with circ(-4,3,-11,17)/35. Row 0 is unused.
struct BoxKeys {
  uint64_t row[8][12]{};
};
inline constexpr BoxKeys __attribute__((address_space(4))) kBoxKeys = [] {
  BoxKeys keys{};
  constexpr uint64_t quarter = const_inverse(4), scale = const_inverse(35);
  for (unsigned r = 1; r < 8; ++r) {
    uint64_t y[12];
    for (unsigned i = 0; i < 12; ++i) y[i] = const_add(r == 4 ? kShift.pre[i] : kExternalRc[r][i], uint64_t{14} << 32);
    for (unsigned i = 0; i < 4; ++i) {
      const uint64_t q = const_mul(quarter, const_add(y[i], const_add(y[i + 4], y[i + 8])));
      for (unsigned j = i; j < 12; j += 4) y[j] = const_add(y[j], kP - q);
    }
    for (unsigned i = 0; i < 12; ++i) {
      const auto v = [&](unsigned j) { return y[(i & ~3u) + ((i + j) & 3)]; };
      const uint64_t pos = const_add(const_mul(3, v(1)), const_mul(17, v(3)));
      const uint64_t neg = const_add(const_mul(4, v(0)), const_mul(11, v(2)));
      keys.row[r][i] = box_key(const_mul(scale, const_add(pos, kP - neg)));
    }
  }
  return keys;
}();
static_assert(kShift.q[0] == 0xd6979f34370d9b43 && kBoxKeys.row[1][0] == 0x7252cbad52413431,
              "internal and external S-box keys");
#elif defined(MOM_QPOW_XE2)
static_assert(kShift.q[0] == 0xac359e2321876fdf && kShift.pre[1] == 0x6997b2a53b682e18,
              "shifted constants for signed dots with zero terminal offset");
#elif !defined(MOM_QPOW_AMD_SHIFT)
static_assert(kShift.q[0] == 0xa55f00bdf8089a39 && kShift.pre[1] == 0x8644e48e36bd9154,
              "the shifted internal constants (an independent computation gave these words)");
#else
static_assert(kShift.q[0] == 0x463997549a1e16d5 && kShift.pre[1] == 0x903b26e9c7efb0f6,
              "shifted constants for the AMD signed dots");
#endif
#endif

// External layer E = (I + J) (x) M4, plus the next round's constants c: chunk j becomes M4 (s_j + u) + c_j for the
// column sums u, reduced once per word (inputs below 2^64, so s_j + u is below 2 * 2^64 and each output below
// 15 * 2^64). AMD leaves u unfolded, which saves the four folds' carry waits: s_j + u stays below 4 * 2^64 and each
// output below 29 * 2^64. NVPTX applies M4 first, then sums columns and adds c (also below 29 * 2^64), so
// the column carries pair into IADD3.X without intermediate folds or shifts.
#if defined(MOM_QPOW_NVPTX_FORMS) || defined(MOM_QPOW_NVPTX_SSCP)
[[gnu::always_inline]] inline void external_layer_nvptx(uint64_t* const s, const RoundWord* const c) {
  Acc m[12];
  MOM_QPOW_UNROLL
  for (unsigned j = 0; j < 12; j += 4) {
    const Acc a = acc_add(Acc{s[j], MOM_QPOW_ZERO}, s[j + 1]), b = acc_add(Acc{s[j + 2], MOM_QPOW_ZERO}, s[j + 3]);
    const Acc ab = acc_add(a, b), p = acc_add(ab, s[j + 1]), q = acc_add(ab, s[j + 3]);
    m[j] = acc_add(p, a);
#if defined(MOM_QPOW_COMPACT)
    m[j + 1] = acc_add(p, acc_shl<1>(Acc{s[j + 2], 0}));
    m[j + 2] = acc_add(q, b);
    m[j + 3] = acc_add(q, acc_shl<1>(Acc{s[j], 0}));
#else
    m[j + 1] = acc_add(acc_add(p, s[j + 2]), s[j + 2]);
    m[j + 2] = acc_add(q, b);
    m[j + 3] = acc_add(acc_add(q, s[j]), s[j]);
#endif
  }
  MOM_QPOW_UNROLL
#if defined(MOM_QPOW_COMPACT)
  for (unsigned col = 0; col < 4; ++col) {
    // Starting with column 3 reduces register moves at the loop backedge on sm_120.
    const unsigned k = (col + 3) % 4;
#else
  for (unsigned k = 0; k < 4; ++k) {
#endif
    const Acc u = acc_add(acc_add(m[k], m[4 + k]), m[8 + k]);
    MOM_QPOW_UNROLL
#if defined(MOM_QPOW_COMPACT)
    for (unsigned j = 0; j < 12; j += 4) {
      const Acc v = acc_add(u, m[j + k]);
      s[j + k] = c ? fold(acc_add(v, c[j + k])) : centered_fold(v, 14);
    }
#else
    for (unsigned j = 0; j < 12; j += 4) s[j + k] = fold(acc_add(acc_add(u, m[j + k]), c[j + k]));
#endif
  }
}
#endif
[[gnu::always_inline]] inline void external_layer(uint64_t* const s, const RoundWord* const c = kNoRc) {
#if defined(MOM_QPOW_NVPTX_FORMS)
  external_layer_nvptx(s, c);
#else
#if defined(MOM_QPOW_NVPTX_SSCP)
  MOM_QPOW_IF_NVPTX(external_layer_nvptx(s, c); return;)
#endif
#if defined(MOM_QPOW_AMD_ASM)
  if (amd::rdna34()) return amd::external(s, c);
#endif
#if defined(MOM_QPOW_AMD)
  Acc u[4];
  MOM_QPOW_UNROLL
  for (unsigned k = 0; k < 4; ++k) u[k] = acc_add(acc_add(Acc{s[k], 0}, s[4 + k]), s[8 + k]);
#else
  uint64_t u[4];
  MOM_QPOW_UNROLL
  for (unsigned k = 0; k < 4; ++k) u[k] = fold(acc_add(acc_add(Acc{s[k], 0}, s[4 + k]), s[8 + k]));
#endif
  MOM_QPOW_UNROLL
  for (unsigned j = 0; j < 12; j += 4) {
    Acc w[4];
    MOM_QPOW_UNROLL
    for (unsigned k = 0; k < 4; ++k) w[k] = acc_add(Acc{s[j + k], 0}, u[k]);
    const Acc t01 = acc_add(w[0], w[1]), t23 = acc_add(w[2], w[3]), t0123 = acc_add(t01, t23);
    const Acc t01123 = acc_add(t0123, w[1]), t01233 = acc_add(t0123, w[3]);
    s[j + 3] = fold(acc_add(acc_add(t01233, acc_shl<1>(w[0])), c[j + 3]));
    s[j + 1] = fold(acc_add(acc_add(t01123, acc_shl<1>(w[2])), c[j + 1]));
    s[j] = fold(acc_add(acc_add(t01123, t01), c[j]));
    s[j + 2] = fold(acc_add(acc_add(t01233, t23), c[j + 2]));
  }
#endif
}

// E pad + kExternalRc[0] for the sponge pad of the third absorb, its two terminator felts e0 + e1:
// E pad = (10, 6, 4, 8 | 5, 3, 2, 4 | 5, 3, 2, 4).
inline constexpr RoundWord kBridgeRc[12] = {0xc002e770975b1611, 0xbca51a8dfe145940, 0x72938dfbe774f7fd,
                                            0xe4f2fe29e03234b4, 0xd5e0ba2f541b644e, 0xec33b868f3cc46c4,
                                            0x486dcb55419d475c, 0x6c1cb2a358cc24f5, 0xe3f30d509a1436c0,
                                            0xd9a64f068dca7c2c, 0xe59b3f57aabba1b0, 0x2a3dd4505b478fe0};
static_assert([] {
  constexpr uint64_t pad[12] = {10, 6, 4, 8, 5, 3, 2, 4, 5, 3, 2, 4};
  for (unsigned i = 0; i < 12; ++i) {
    const uint64_t k = kBridgeRc[i];
    if (k != kExternalRc[0][i] + pad[i] || static_cast<uint32_t>(k) < 783 || (k >> 32) > 0xFFFFFFFEu - 783)
      return false;
  }
  return true;
}(), "kBridgeRc is E pad + kExternalRc[0], in add_rc's range for sums below 784 * 2^64");

// The third permutation's last layer, the sponge pad and the fourth permutation's first layer with its constants in
// one: E (E x + pad) + kExternalRc[0] = E^2 x + kBridgeRc. E^2 = (I + 5 J) (x) M4^2 with M4^2 = circ(11, 14, 14, 10),
// so chunk j is M4^2 w for w = x_j + 5 u (u the column sums), whose row i is 10 S + w_i + 4 (w_{i+1} + w_{i+2}) for
// the chunk sum S: 66 sums of three words where the two layers took 106, and 12 exact constant adds for their 32 folds.
// Inputs below 2^64 leave every output below 784 * 2^64.
[[gnu::always_inline]] inline void bridge_layer(uint64_t* const s) {
#if defined(MOM_QPOW_AMD_ASM)
  if (amd::rdna34()) return amd::bridge_layer<kBridgeRc>(s);
#endif
  Acc v[4];
  MOM_QPOW_UNROLL
  for (unsigned k = 0; k < 4; ++k) {
    const Acc u = acc_add(acc_add(Acc{s[k], MOM_QPOW_ZERO}, s[4 + k]), s[8 + k]);
    v[k] = acc_add(u, acc_shl<2>(u));
  }
  MOM_QPOW_UNROLL
  for (unsigned j = 0; j < 12; j += 4) {
    Acc w[4], p[4];
    MOM_QPOW_UNROLL
    for (unsigned k = 0; k < 4; ++k) w[k] = acc_add(v[k], s[j + k]);
    MOM_QPOW_UNROLL
    for (unsigned i = 0; i < 4; ++i) p[i] = acc_add(w[i], w[(i + 1) % 4]);
    const Acc sum = acc_add(p[0], p[2]), ten = acc_shl<1>(acc_add(sum, acc_shl<2>(sum)));
    MOM_QPOW_UNROLL
    for (unsigned i = 0; i < 4; ++i)
      s[j + i] = add_rc(acc_add(ten, acc_add(w[i], acc_shl<2>(p[(i + 1) % 4]))), kBridgeRc[j + i]);
  }
}

#if defined(MOM_QPOW_COMPACT)
// A null constant row tells the layer to subtract 14B at the fold. The keys already include the next constants.
[[gnu::always_inline]] inline void keyed_round(uint64_t* const s, const unsigned next) {
  MOM_QPOW_UNROLL
  for (unsigned col = 0; col < 4; ++col) {
    // Traverse each column together, odd column first in each pair, to keep the loop spill-free.
    MOM_QPOW_UNROLL
    for (unsigned j = 0; j < 12; j += 4) {
      const unsigned i = j + (col ^ 1);
      s[i] = keyed_box(s[i], kBoxKeys.row[next][i]);
    }
  }
  external_layer_nvptx(s, nullptr);
}
#endif

// Let ptxas interleave the twelve independent S-boxes.
[[gnu::always_inline]] inline void sboxes(uint64_t* const s) {
#if defined(MOM_QPOW_AMD_ASM)
  if (amd::rdna34()) return amd::sboxes(s); // RDNA3/4 run them four at a time (field-amd.h)
#endif
  MOM_QPOW_UNROLL
  for (unsigned i = 0; i < 12; ++i) s[i] = sbox(s[i]);
}

// An external round on a state that already holds its constants; the layer adds the next round's.
[[gnu::always_inline]] inline void external_round(uint64_t* const s, const RoundWord* const next) {
  sboxes(s);
  external_layer(s, next);
}

// rc is the round's constant, or with MOM_QPOW_NVPTX_FORMS its q (kInternalQ): lane 0 then holds its S-box input.
#if defined(MOM_QPOW_NVPTX_FORMS) || defined(MOM_QPOW_NVPTX_SSCP)
[[gnu::always_inline]] inline void internal_round_nvptx(uint64_t* const s, const uint64_t rc) {
  // The other eleven inputs can be summed while the S-box runs.
#if defined(MOM_QPOW_COMPACT)
  s[0] = keyed_box(s[0], rc);
  Acc rest{s[1], 0};
#else
  s[0] = sbox(s[0]);
  Acc rest = acc_add(Acc{s[1], MOM_QPOW_ZERO}, rc);
#endif
  MOM_QPOW_UNROLL
  for (unsigned i = 2; i < 12; ++i) rest = acc_add(rest, s[i]);
  const RowSums sums = row_sums(acc_add(rest, s[0]));
  // With the raw sum, row zero can go first without spilling on sm_120. This exposes the next S-box earlier.
  MOM_QPOW_UNROLL
  for (unsigned i = 0; i < 12; ++i) s[i] = diag_row(s[i], kDiagRows.row[i], sums);
}
#endif
[[gnu::always_inline]] inline void internal_round(uint64_t* const s, const uint64_t rc) {
#if defined(MOM_QPOW_NVPTX_FORMS)
  internal_round_nvptx(s, rc);
#else
#if defined(MOM_QPOW_AMD_ASM)
  if (amd::rdna34()) {
    uint64_t k, l;
    s[0] = amd::sbox_sum(s[0], s, rc, k, l);
    return amd::rows<kDiag>(s, k, l);
  }
#elif defined(MOM_QPOW_AMD) && defined(MOM_QPOW_AMD_DEVICE_MODEL)
  s[0] = sbox(s[0]);
  return amd::model_rows<kDiag>(s, rc);
#endif
  // The other eleven inputs can be summed while the S-box runs: on AMD as a tree, whose independent carries need
  // fewer waits than a chain.
  s[0] = sbox(add_small(s[0], rc));
#if defined(MOM_QPOW_AMD)
  Acc pairs[5];
  MOM_QPOW_UNROLL
  for (unsigned i = 0; i < 5; ++i) pairs[i] = acc_add(Acc{s[1 + 2 * i], 0}, s[2 + 2 * i]);
  const Acc rest = acc_add(acc_add(acc_add(pairs[0], pairs[1]), acc_add(pairs[2], pairs[3])), acc_add(pairs[4], s[11]));
#else
  Acc rest{s[1], 0};
  MOM_QPOW_UNROLL
  for (unsigned i = 2; i < 12; ++i) rest = acc_add(rest, s[i]);
#endif
  const Acc acc = acc_add(rest, s[0]);
  MOM_QPOW_UNROLL
  for (unsigned i = 0; i < 12; ++i) s[i] = mul_add(s[i], kDiag[i], acc);
#endif
}

// The permutation from initial external round `first` (its constants already added) up to terminal round `last`,
// whose layer adds `end`.
#if defined(MOM_QPOW_NVPTX_FORMS) || defined(MOM_QPOW_NVPTX_SSCP)
[[gnu::always_inline]] inline void permute_from_nvptx(uint64_t* const s, const unsigned first, const unsigned last,
                                                      const RoundWord* const end) {
  MOM_QPOW_UNROLL
  for (unsigned r = first; r < 4; ++r) external_round(s, r < 3 ? kExternalRc[r + 1] : kPreInternal);
#if defined(MOM_QPOW_NVPTX_SSCP)
#pragma unroll 4 // Larger bodies spill on sm_61.
#elif defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
#pragma unroll 11
#endif
  for (unsigned r = 0; r < 22; ++r) internal_round_nvptx(s, kInternalQ[r]);
  MOM_QPOW_UNROLL
  for (unsigned r = 4; r < last; ++r) external_round(s, r + 1 < last ? kExternalRc[r + 1] : end);
}
#endif
[[gnu::always_inline]] inline void permute_from(uint64_t* const s, const unsigned first, const unsigned last = 8,
                                                const RoundWord* const end = kNoRc) {
#if defined(MOM_QPOW_NVPTX_FORMS)
  permute_from_nvptx(s, first, last, end);
#else
#if defined(MOM_QPOW_NVPTX_SSCP)
  MOM_QPOW_IF_NVPTX(permute_from_nvptx(s, first, last, end); return;)
#endif
#if defined(MOM_QPOW_AMD_SHIFT)
  if (amd::rdna34()) {
    for (unsigned r = first; r < 4; ++r) external_round(s, r < 3 ? kExternalRc[r + 1] : kPreInternal);
    for (unsigned r = 0; r < 22; ++r) internal_round(s, kInternalQ[r]);
  } else
#endif
  {
    for (unsigned r = first; r < 4; ++r) external_round(s, r < 3 ? kExternalRc[r + 1] : kNoRc);
    for (unsigned r = 0; r < 22; ++r) internal_round(s, kInternalRc[r]);
    MOM_QPOW_UNROLL
    for (unsigned i = 0; i < 12; ++i) s[i] = add_small(s[i], kExternalRc[4][i]);
  }
  for (unsigned r = 4; r < last; ++r) external_round(s, r + 1 < last ? kExternalRc[r + 1] : end);
#endif
}

inline void permute(uint64_t* const s) {
  external_layer(s, kExternalRc[0]);
  permute_from(s, 0);
}

inline uint32_t load_u32(const uint8_t* const p) {
  return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 | static_cast<uint32_t>(p[2]) << 16 |
         static_cast<uint32_t>(p[3]) << 24;
}

// Absorb one rate block of 32 bytes (8 felts) and permute.
inline void absorb32(uint64_t* const s, const uint8_t* const bytes) {
  for (unsigned i = 0; i < 8; ++i) s[i] = add(s[i], load_u32(bytes + 4 * i));
  permute(s);
}

inline void squeeze32(const uint64_t* const s, uint8_t* const out) {
  for (unsigned i = 0; i < 4; ++i) {
    const uint64_t v = canon(s[i]);
    for (unsigned b = 0; b < 8; ++b) out[8 * i + b] = static_cast<uint8_t>(v >> (8 * b));
  }
}

// Sponge state after the header and the high nonce half: the first two of the five permutations.
inline void midstate(const uint8_t* const header, const uint8_t* const nonce_high, uint64_t* const s) {
  for (unsigned i = 0; i < 12; ++i) s[i] = 0;
  absorb32(s, header);
  absorb32(s, nonce_high);
}

// The consensus hash of header(32) || nonce(64) into 64 bytes.
inline void hash(const uint8_t* const header, const uint8_t* const nonce, uint8_t* const out) {
  uint64_t s[12];
  midstate(header, nonce, s);
  absorb32(s, nonce + 32);
  s[0] = add(s[0], 1); // the terminator felt
  s[1] = add(s[1], 1); // the finalising one
  permute(s);
  squeeze32(s, out);
  permute(s);
  squeeze32(s, out + 32);
}

// Search nonces. A 64-bit counter c = 2^31 seg + 2^6 t0 + t1 selects the low nonce half: t0 and t1 move the eight low
// felts along (A0, -A0) and (A1, -A1) with A0 = adj(M4) e0 = (4, -17, 11, -3) and A1 = adj(M4) e1 = (-3, 4, -17, 11),
// which M4 maps to -35 e0 and -35 e1: the column sums cancel, and only the first S-box inputs 0 and 4 change with t0,
// 1 and 5 with t1. So the other eight S-boxes are the same for the 2^31 counters of a segment, the host computes the
// 64 cases of t1 once per segment (Steps), and a work-item's 64 counters share t0. Base felts 2^30 leave room for
// 17 (t0 + t1) on either side, so felts are never reduced; felts 6 and 7 carry seg in 30 + 3 bits. Any 64-byte value
// is a valid nonce.
inline constexpr unsigned kSegmentBits = 31, kStepBits = 6;
inline constexpr uint64_t kSegmentMask = (uint64_t{1} << kSegmentBits) - 1;
inline constexpr int32_t kDirection[4] = {4, -17, 11, -3};
[[gnu::always_inline]] inline void low_felts(const uint64_t counter, uint32_t* const felts) {
  const uint64_t seg = counter >> kSegmentBits;
  const int32_t t0 = static_cast<int32_t>((counter & kSegmentMask) >> kStepBits),
                t1 = static_cast<int32_t>(counter & ((1u << kStepBits) - 1));
  MOM_QPOW_UNROLL
  for (unsigned i = 0; i < 8; ++i) felts[i] = 1u << 30;
  felts[6] += static_cast<uint32_t>(seg & ((1u << 30) - 1));
  felts[7] += static_cast<uint32_t>(seg >> 30);
  MOM_QPOW_UNROLL
  for (unsigned i = 0; i < 4; ++i) {
    // |d| <= 17 (t0 + t1) < 2^30 fits int32; the felts add it as unsigned (mod 2^32), since felt 6 passes 2^31.
    const int32_t d = kDirection[i] * t0 + kDirection[(i + 3) % 4] * t1;
    felts[i] += static_cast<uint32_t>(d);
    felts[4 + i] -= static_cast<uint32_t>(d);
  }
}

inline void low_nonce(const uint64_t counter, uint8_t* const bytes) {
  uint32_t felts[8];
  low_felts(counter, felts);
  for (unsigned i = 0; i < 8; ++i)
    for (unsigned b = 0; b < 4; ++b) bytes[4 * i + b] = static_cast<uint8_t>(felts[i] >> (8 * b));
}

// The part of a segment's hashes that does not depend on t0 or t1: the first external round's S-box inputs 0 and 4 at
// t0 = 0 (x0, x4), and in o that round's layer, with the constants rc, of its eight fixed S-box outputs and 0 for the
// other four: E is linear, so first_word adds only E of the outputs that vary. The kernel takes it by value, so it
// lives in the constant bank instead of per-thread registers. diag is kDiag again, for field32.h: Intel kernels read a
// kernel argument as a scalar register, a constant as moves.
struct Segment {
  uint64_t x0, x4, o[12], diag[12];
};

// E of the first S-box outputs 1 and 5 (b and c) for each t1, as P = (2 b + c, b + 2 c, b + c) canonical: chunk j of
// E (b e1 + c e5) is (3, 2, 1, 1) P_j. The kernels read it through a device pointer: indexed by the loop counter, a
// kernel argument would leave the constant bank for a stack copy on NVPTX. With MOM_QPOW_STEP_SUMS, t holds the first
// layer's sums of the segment's part and the steps, o_i + (3, 2, 1, 1)_{i % 4} P_{i / 4} unreduced (below 4 * 2^64),
// for the NVPTX forms: nine 16-byte loads per hash in place of their adds, the folds see the same sums.
#if defined(MOM_QPOW_STEP_SUMS)
typedef uint64_t Words2 __attribute__((vector_size(16)));
typedef uint32_t Words4 __attribute__((vector_size(16)));
struct StepSums {
  Words2 lo[6]; // word i at [i / 2][i % 2]
  Words4 hi[3]; // [i / 4][i % 4]
};
#endif
struct Steps {
  uint64_t p[1u << kStepBits][3];
#if defined(MOM_QPOW_STEP_SUMS)
  StepSums t[1u << kStepBits];
#endif
};

// The host's record of the device steps table: a launch uploads its segment's table unless the device holds it.
// `valid` is false from the submission of an upload until it completed, so after a failed one (whose copy may or may
// not have landed) the next launch uploads again, whichever table it needs.
struct StepsCache {
  Steps rows{};
  bool valid = false;
  template <typename Upload> void use(const Steps& steps, Upload&& upload) {
    if (valid && !std::memcmp(&steps, &rows, sizeof(Steps))) return;
    valid = false;
    upload(steps);
    rows = steps;
    valid = true;
  }
};

// field32.h takes o without the constants (rc = kNoRc): its rounds add each round's constants as they reduce the layer
// before, at no cost over the reduction.
inline Segment segment_setup(const uint64_t* const mid, const uint64_t seg, Steps& steps,
                             const RoundWord* const rc = kExternalRc[1]) {
  uint32_t felts[8];
  low_felts(seg << kSegmentBits, felts);
  uint64_t s[12];
  for (unsigned i = 0; i < 12; ++i) s[i] = i < 8 ? add(mid[i], felts[i]) : mid[i];
  external_layer(s, kExternalRc[0]);
  Segment g{s[0], s[4], {}, {}};
  for (unsigned i = 0; i < 12; ++i) {
    g.o[i] = i % 4 < 2 && i < 8 ? 0 : sbox(s[i]);
    g.diag[i] = kDiag[i];
  }
  external_layer(g.o, rc);
  for (uint32_t t1 = 0; t1 < (1u << kStepBits); ++t1) {
    const uint64_t b = sbox(sub(s[1], 35 * t1)), c = sbox(add(s[5], 35 * t1)), bc = add(b, c);
    steps.p[t1][0] = canon(add(bc, b));
    steps.p[t1][1] = canon(add(bc, c));
    steps.p[t1][2] = canon(bc);
#if defined(MOM_QPOW_STEP_SUMS)
    for (unsigned i = 0; i < 12; ++i) {
      constexpr unsigned times[4] = {3, 2, 1, 1};
      Acc sum{g.o[i], 0};
      for (unsigned n = 0; n < times[i % 4]; ++n) sum = acc_add(sum, steps.p[t1][i / 4]);
      steps.t[t1].lo[i / 2][i % 2] = sum.lo;
      steps.t[t1].hi[i / 4][i % 4] = sum.hi;
    }
#endif
  }
  return g;
}

// The first S-box outputs 0 and 4 of a work-item's counters (t0 < 2^25, so 35 t0 fits in 32 bits).
[[gnu::always_inline]] inline void item_boxes(const Segment& g, const uint32_t t0, uint64_t& o0, uint64_t& o4) {
#if defined(MOM_QPOW_COMPACT)
  // Bias both item boxes by B. Their weights in the three chunks are 3, 3 and 2.
  constexpr auto key = box_key(uint64_t{1} << 32);
  o0 = keyed_box(sub(g.x0, 35 * t0), key);
  o4 = keyed_box(add(g.x4, 35 * t0), key);
#else
  o0 = sbox(sub(g.x0, 35 * t0));
  o4 = sbox(add(g.x4, 35 * t0));
#endif
}

// Canonical state[0] after the fourth permutation for counter 2^31 seg + 2^6 t0 + t1, from the work-item's S-box
// outputs o0, o4 (item_boxes) and the steps' row t1: its byte swap is the hash's top word. The last external round
// computes only row 0 of E, (4, 6, 2, 2 | 2, 3, 1, 1 | 2, 3, 1, 1) on the S-box outputs.
#if defined(MOM_QPOW_NVPTX_FORMS) || defined(MOM_QPOW_NVPTX_SSCP)
[[gnu::always_inline]] inline void first_layer_nvptx(const Acc (&w)[3], const Steps& steps, const unsigned t1,
                                                     uint64_t* const s) {
  Words2 lo[6];
  Words4 hi[3];
  MOM_QPOW_UNROLL
  for (unsigned k = 0; k < 6; ++k) lo[k] = steps.t[t1].lo[k]; // whole vectors: one load each
  MOM_QPOW_UNROLL
  for (unsigned k = 0; k < 3; ++k) hi[k] = steps.t[t1].hi[k];
  const auto sum = [&](const unsigned i) { return Acc{lo[i / 2][i % 2], hi[i / 4][i % 4]}; };
  MOM_QPOW_UNROLL
  for (unsigned j = 0; j < 3; ++j) {
    const Acc w2 = acc_add(w[j], w[j]);
#if defined(MOM_QPOW_COMPACT)
    const int weight = j == 2 ? 2 : 3;
    s[4 * j] = centered_fold(acc_add(w2, sum(4 * j)), 2 * weight);
    s[4 * j + 1] = centered_fold(acc_add(w[j], sum(4 * j + 1)), weight);
    s[4 * j + 2] = centered_fold(acc_add(w[j], sum(4 * j + 2)), weight);
    s[4 * j + 3] = centered_fold(acc_add(acc_add(sum(4 * j + 3), w[j]), w2), 3 * weight);
#else
    s[4 * j] = fold(acc_add(w2, sum(4 * j)));
    s[4 * j + 1] = fold(acc_add(w[j], sum(4 * j + 1)));
    s[4 * j + 2] = fold(acc_add(w[j], sum(4 * j + 2)));
    s[4 * j + 3] = fold(acc_add(acc_add(sum(4 * j + 3), w[j]), w2));
#endif
  }
}

[[gnu::always_inline]] inline uint64_t row0_nvptx(const uint64_t* const s) {
  const Acc a = acc_add(acc_add(acc_add(Acc{s[2], MOM_QPOW_ZERO}, s[3]), s[4]), s[8]),
            b = acc_add(Acc{s[5], MOM_QPOW_ZERO}, s[9]);
  const Acc c = acc_add(acc_add(acc_add(Acc{s[6], MOM_QPOW_ZERO}, s[7]), s[10]), s[11]);
  const Acc h =
      acc_add(acc_add(acc_add(acc_add(acc_add(acc_add(Acc{s[0], MOM_QPOW_ZERO}, s[0]), s[1]), s[1]), s[1]), a), b);
  return canon(fold(acc_add(acc_add(acc_add(h, h), b), c)));
}
#endif
[[gnu::always_inline]] inline uint64_t first_word([[maybe_unused]] const Segment& g, const uint64_t o0,
                                                  const uint64_t o4, const Steps& steps, const unsigned t1) {
  // The first external round's layer: the segment's part, plus E of the S-box outputs o0 and o4, which is
  // (2 w, w, w, 3 w) in chunk j for w = 2 o0 + o4, o0 + 2 o4, o0 + o4, and the steps' (3, 2, 1, 1) P_j.
#if defined(MOM_QPOW_NVPTX_SSCP)
  // grid_y() is zero. Tie the carry to this step so SSCP recomputes the three sums inside the counter loop.
  const unsigned hi = MOM_QPOW_ZERO & t1;
#else
  constexpr unsigned hi = 0;
#endif
  const Acc both = acc_add(Acc{o0, hi}, o4), w[3] = {acc_add(both, o0), acc_add(both, o4), both};
  uint64_t s[12];
#if defined(MOM_QPOW_NVPTX_FORMS)
  first_layer_nvptx(w, steps, t1, s);
#else
#if defined(MOM_QPOW_NVPTX_SSCP)
  bool nvptx_step = false;
  MOM_QPOW_IF_NVPTX(first_layer_nvptx(w, steps, t1, s); nvptx_step = true;)
  if (!nvptx_step)
#endif
  {
    const uint64_t* const p = steps.p[t1];
    MOM_QPOW_UNROLL
    for (unsigned j = 0; j < 3; ++j) {
      const Acc w2 = acc_shl<1>(w[j]), p1{p[j], 0}, p2 = acc_shl<1>(p1);
#if defined(MOM_QPOW_AMD_ASM)
      if (amd::rdna34()) {
        // Tie w to this step so LLVM need not keep 2w and 3w live across both permutations.
        Acc v = w[j];
        asm("" : "+v"(v.lo), "+v"(v.hi) : "r"(t1));
        const Acc v2 = acc_shl<1>(v);
        amd::first4(g.o + 4 * j, v, v2, acc_add(v2, v), p[j], p2, acc_add(p2, p[j]), s + 4 * j);
        continue;
      }
#endif
      s[4 * j] = fold(acc_add(acc_add(w2, acc_add(p2, p[j])), g.o[4 * j]));
      s[4 * j + 1] = fold(acc_add(acc_add(w[j], p2), g.o[4 * j + 1]));
      s[4 * j + 2] = fold(acc_add(acc_add(w[j], p[j]), g.o[4 * j + 2]));
      s[4 * j + 3] = fold(acc_add(acc_add(acc_add(w2, w[j]), p[j]), g.o[4 * j + 3]));
    }
  }
#endif
#if (defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)) || defined(MOM_QPOW_NVPTX_SSCP) || \
    defined(MOM_QPOW_DEVICE_MODEL)
  // Reuse the common rounds. Only the first pass needs the bridge.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
  for (unsigned pass = 0; pass < 2; ++pass) {
#if defined(MOM_QPOW_COMPACT)
    // Keep one copy of each external loop. Unrolling the internal rounds saves loop moves.
#pragma unroll 1
    for (unsigned r = 1 - pass; r < 4; ++r) keyed_round(s, r + 1);
    // Keep the keys in constant memory so ptxas can issue paired loads.
    const volatile RoundWord* const keys = kInternalQ;
#pragma unroll 22
    for (unsigned r = 0; r < 22; ++r) internal_round_nvptx(s, keys[r]);
#pragma unroll 1
    for (unsigned r = 4; r < 7; ++r) keyed_round(s, r + 1);
#else
    // Only the second pass needs round zero. Fixed bounds let the compiler embed the remaining round keys.
    if (pass) external_round(s, kExternalRc[1]);
    permute_from(s, 1, 7, kExternalRc[7]);
#endif
    sboxes(s);
    if (pass == 1) break;
    bridge_layer(s);
  }
#else
#if defined(MOM_QPOW_AMD_SHIFT)
  if (amd::rdna34()) {
    // The bridge belongs on entry to pass two, leaving just one state live across the backedge.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (unsigned pass = 0; pass < 2; ++pass) {
      if (pass) bridge_layer(s);
      permute_from(s, 1 - pass, 7, kExternalRc[7]);
      sboxes(s);
    }
  } else
#endif
  {
    permute_from(s, 1, 7, kExternalRc[7]);
    sboxes(s);
    bridge_layer(s);
    permute_from(s, 0, 7, kExternalRc[7]);
    sboxes(s);
  }
#endif
  // Row 0 is 2 h + b + c, h = 2 s0 + 3 s1 + a + b, for a = s2 + s3 + s4 + s8, b = s5 + s9 and c = s6 + s7 + s10 + s11:
  // one fold of a sum below 28 * 2^64.
#if defined(MOM_QPOW_NVPTX_FORMS)
  return row0_nvptx(s);
#else
#if defined(MOM_QPOW_NVPTX_SSCP)
  MOM_QPOW_IF_NVPTX(return row0_nvptx(s);)
#endif
#if defined(MOM_QPOW_AMD_ASM)
  if (amd::rdna34()) return canon(amd::row0(s));
#endif
  const Acc a = acc_add(acc_add(acc_add(Acc{s[2], 0}, s[3]), s[4]), s[8]), b = acc_add(Acc{s[5], 0}, s[9]);
  const Acc c = acc_add(acc_add(acc_add(Acc{s[6], 0}, s[7]), s[10]), s[11]);
  const Acc h = acc_add(acc_add(acc_add(acc_add(acc_add(acc_shl<1>(Acc{s[0], 0}), s[1]), s[1]), s[1]), a), b);
  return canon(fold(acc_add(acc_add(acc_shl<1>(h), b), c)));
#endif
}

inline uint64_t bswap64(const uint64_t x) {
  uint64_t r = 0;
  for (unsigned b = 0; b < 8; ++b) r |= ((x >> (8 * b)) & 0xff) << (8 * (7 - b));
  return r;
}

// The host verdict on a device candidate of the 72-byte blob `input`, with its exact digest: mining keeps it whenever
// that exact hash meets the target, whatever the device word was, so a lazy device slip can only miss a share; the
// test mode (no target) demands the exact top word from the device.
inline bool keep_candidate(const uint8_t* const input, const uint64_t counter, const uint64_t device_word,
                           const uint8_t* const target, uint8_t* const digest) {
  uint8_t nonce[64];
  std::memcpy(nonce, input + 32, 32);
  low_nonce(counter, nonce + 32);
  hash(input, nonce, digest);
  if (target) return mom_meets_target_be(digest, target);
  uint64_t top_word = 0;
  for (unsigned b = 0; b < 8; ++b) top_word = top_word << 8 | digest[b];
  return bswap64(device_word) == top_word;
}

// qpow()'s result from a launch's device hits (PowHits<uint64_t>), each judged by keep_candidate: the kept counters
// in pnonce, their digest halves in output and mix_hash. Returns the count kept, or -1 in the test mode (no target)
// unless the device reported exactly the one counter `first` it was asked for at an all-ones threshold: a missing or
// stray hit is a device fault, not a lazy slip.
template <typename Hits>
inline int take_hits(const uint8_t* const input, const Hits& hits, const uint64_t first, const uint8_t* const target,
                     uint64_t* const pnonce, uint8_t* const output, uint8_t* const mix_hash) {
  if (!target && (hits.count != 1 || hits.nonce[0] != first)) return -1;
  int found = 0;
  const uint32_t capacity = sizeof(hits.nonce) / sizeof(hits.nonce[0]);
  for (uint32_t i = 0; i < (hits.count < capacity ? hits.count : capacity); ++i) {
    uint8_t digest[64];
    if (!keep_candidate(input, hits.nonce[i], hits.hash[i][0], target, digest)) continue;
    pnonce[found] = hits.nonce[i];
    std::memcpy(output + 32 * found, digest, 32);
    if (mix_hash) std::memcpy(mix_hash + 32 * found, digest + 32, 32);
    ++found;
  }
  return found;
}

#undef MOM_QPOW_COMPACT
#undef MOM_QPOW_ZERO
} // namespace mom_qpow

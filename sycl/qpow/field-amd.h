// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>
// QPoW Goldilocks field core for AMD GPUs (the AdaptiveCpp HIP worker), selected by poseidon2.h. Plain C++, so the
// host tests run the same code (MOM_QPOW_AMD_MODEL); exact on the host, lazy in one rare correction on the device.
//
// RDNA4 costs, from micro-kernels on the RX 9060 XT at full occupancy, in issue cycles per wave instruction:
// v_mad_u64_u32 4 (its 64-bit addend is free), other VALU about 1, and about 1.5 more for each carry or compare mask
// that one VALU instruction writes and the next one reads (an s_wait_alu). So the products take their carries in the
// multiply-add addends, and sums and reductions run 32-bit carry chains instead of 64-bit compares and selects.
#pragma once

#include <cstdint>

namespace mom_qpow::amd {

inline constexpr uint64_t kEps = 0xFFFFFFFFull;

// 32-bit add and subtract with carry in and out: the clang (and GCC 14) builtins, spelled out for older host compilers.
[[gnu::always_inline]] inline uint32_t addc(const uint32_t a, const uint32_t b, const uint32_t c, uint32_t* carry) {
#if __has_builtin(__builtin_addc)
  return __builtin_addc(a, b, c, carry);
#else
  const uint64_t s = uint64_t{a} + b + c;
  *carry = static_cast<uint32_t>(s >> 32);
  return static_cast<uint32_t>(s);
#endif
}

[[gnu::always_inline]] inline uint32_t subc(const uint32_t a, const uint32_t b, const uint32_t c, uint32_t* borrow) {
#if __has_builtin(__builtin_subc)
  return __builtin_subc(a, b, c, borrow);
#else
  const uint64_t d = uint64_t{a} - b - c;
  *borrow = static_cast<uint32_t>(d >> 63);
  return static_cast<uint32_t>(d);
#endif
}

// a * b + s as hi * 2^64 + lo from four 32x32 multiply-adds, each taking the word below as its addend; s rides in the
// first two (a0 b1 + g1 + s1 < 2^64).
[[gnu::always_inline]] inline void product(const uint64_t a, const uint64_t b, uint64_t& hi, uint64_t& lo,
                                           const uint64_t s = 0) {
  const uint32_t a0 = static_cast<uint32_t>(a), a1 = a >> 32, b0 = static_cast<uint32_t>(b), b1 = b >> 32;
  const uint64_t g = uint64_t{a0} * b0 + static_cast<uint32_t>(s);
  const uint64_t i = uint64_t{a0} * b1 + ((g >> 32) + (s >> 32)), j = uint64_t{a1} * b0 + static_cast<uint32_t>(i);
  hi = uint64_t{a1} * b1 + ((i >> 32) + (j >> 32));
  lo = j << 32 | static_cast<uint32_t>(g);
}

// x * x from three products: j = a b + floor(g1 / 2) is half the doubled cross product, as 2 j + (g1 & 1) =
// 2 a b + g1. Keep limb 1 explicit so the shift and OR can fuse.
[[gnu::always_inline]] inline void square_words(const uint64_t z, uint32_t (&x)[4]) {
  const uint32_t a = static_cast<uint32_t>(z), b = z >> 32;
  const uint64_t g = uint64_t{a} * a;
  const uint64_t j = uint64_t{a} * b + (g >> 33);
  const uint64_t h = uint64_t{b} * b + (j >> 31);
  x[0] = static_cast<uint32_t>(g);
  x[1] = (static_cast<uint32_t>(j) << 1) | (static_cast<uint32_t>(g >> 32) & 1u);
  x[2] = static_cast<uint32_t>(h), x[3] = h >> 32;
}

[[gnu::always_inline]] inline void square(const uint64_t x, uint64_t& hi, uint64_t& lo) {
  uint32_t w[4];
  square_words(x, w);
  lo = uint64_t{w[1]} << 32 | w[0], hi = uint64_t{w[3]} << 32 | w[2];
}

// The device skips the final correction of reduce() (see there); the host stays exact (the SSCP device flag), and
// qpow.cpp judges every candidate by its exact hash. MOM_QPOW_AMD_DEVICE_MODEL builds the device values on the host.
[[gnu::always_inline]] inline bool lazy() {
#if defined(MOM_QPOW_AMD_DEVICE_MODEL)
  return true;
#elif defined(__acpp_if_target_sscp)
  bool device = false;
  __acpp_if_target_sscp(device = true;);
  return device;
#else
  return false;
#endif
}

// hi * 2^64 + lo mod p for words x3:x2:x1:x0, with 2^64 = E = 2^32 - 1 and 2^96 = -1. For t = x0 - x2 (borrow b) and
// h = x1 + x2 (carry c), R = (t - x3 - c) + 2^32 (h + c - b) = x0 + 2^32 x1 + E x2 - x3 - c (2^64 - E) represents the
// product, -E <= R < 2^64; h + c - b cannot wrap (c = 1 leaves h <= 2^32 - 2, b = 1 needs x2 > 0). With l = t - x3 - c
// (borrow d) and H = h + c - b - d, H:l wraps when R < 0 (borrow n), and then R + p = H:l - E. R < 0 needs
// x1 + x2 = 0 and x0 < x3, or x1 + x2 = 2^32 and x1 - 1 + x0 < x3: about 2^-34.6 of random words, where the device
// form slips, as it skips that correction.
[[gnu::always_inline]] inline uint64_t reduce(const uint64_t hi, const uint64_t lo) {
  const uint32_t x0 = static_cast<uint32_t>(lo), x1 = lo >> 32, x2 = static_cast<uint32_t>(hi), x3 = hi >> 32;
  uint32_t b, c, d, n, k;
  const uint32_t t = subc(x0, x2, 0u, &b), h = addc(x1, x2, 0u, &c), g = h + c - b;
  const uint32_t l = subc(t, x3, c, &d), hh = subc(g, 0u, d, &n);
  if (lazy()) return uint64_t{hh} << 32 | l;
  const uint32_t q0 = subc(l, 0u - n, 0u, &k);
  return uint64_t{hh - k} << 32 | q0;
}

// lo + 2^64 hi = x0 - hi + 2^32 (x1 + hi) (mod p) for the words x1:x0 of lo, with the limb carries as corrections
// instead of compares: h = x1 + hi (carry c, worth 2^64 = 2^32 - 1) and l = x0 - hi - c (borrow b) give
// l + 2^32 (h + c - b). The high word cannot wrap: c = 1 leaves h + c <= hi, and b = 1 needs hi > 0, so h > 0 or c = 1.
// The result is exact, but may be another representative than lo + hi (2^32 - 1) reduced by compares.
[[gnu::always_inline]] inline uint64_t fold(const uint64_t lo, const uint32_t hi) {
  uint32_t c, b, w;
  const uint32_t h = addc(static_cast<uint32_t>(lo >> 32), hi, 0u, &c);
  const uint32_t l = subc(static_cast<uint32_t>(lo), hi, c, &b);
  return uint64_t{subc(h + c, 0u, b, &w)} << 32 | l;
}

// poseidon2.h's add_small (a + b for b < p) with the same limb corrections: a carry c out of the 64-bit sum adds
// 2^32 - 1 as -c on the low word (borrow d) and +c - d on the high one, which cannot wrap (the sum less 2^64 is at
// most p - 2). The low subtraction can borrow only if c = 1, so c - d is just c ^ d.
[[gnu::always_inline]] inline uint64_t add_small(const uint64_t a, const uint64_t b) {
  uint32_t c0, c, d;
  const uint32_t t = addc(static_cast<uint32_t>(a), static_cast<uint32_t>(b), 0u, &c0);
  const uint32_t h = addc(static_cast<uint32_t>(a >> 32), static_cast<uint32_t>(b >> 32), c0, &c);
  const uint32_t l = subc(t, 0u, c, &d);
  return uint64_t{h + (c ^ d)} << 32 | l;
}

// The 96-bit sum lo + 2^64 hi of two layer accumulators.
[[gnu::always_inline]] inline void acc_add(uint64_t& lo, uint32_t& hi, const uint64_t blo, const uint32_t bhi) {
  uint32_t c0, c1;
  const uint32_t l0 = addc(static_cast<uint32_t>(lo), static_cast<uint32_t>(blo), 0u, &c0);
  const uint32_t l1 = addc(static_cast<uint32_t>(lo >> 32), static_cast<uint32_t>(blo >> 32), c0, &c1);
  lo = uint64_t{l1} << 32 | l0;
  hi += bhi + c1;
}

// For B = 2^32 and e = B - 1, split D and BD as (+/-u +/- ev, +/-w +/- ez).
// Negate both residues if the two quotients are too large. If the remainders
// are too large, replace each r by -(e-r) and increment its quotient.
// This leaves room for the sum in both 64-bit dots, including on rows 0, 8 and 9.
struct Dot {
  uint32_t u, v, w, z;
  bool neg_a, neg_q;
};
constexpr Dot split_dot(const uint64_t d) {
  constexpr uint64_t p = (kEps << 32) + 1;
  // BD = B * low(D) + e * high(D) modulo p. Avoid overflowing the sum.
  const uint64_t l = d << 32, h = (d >> 32) * kEps;
  const uint64_t bd = l >= p - h ? l - (p - h) : l + h;
  const bool neg_q = d / kEps + bd / kEps > kEps - 4;
  const uint64_t a = neg_q ? p - d : d, b = neg_q ? p - bd : bd;
  const bool flip = a % kEps + b % kEps > kEps - 4;
  const auto low = [=](uint64_t x) { return uint32_t(flip ? kEps - x % kEps : x % kEps); };
  const auto high = [=](uint64_t x) { return uint32_t(x / kEps + flip); };
  return {low(a), high(a), low(b), high(b), flip != neg_q, neg_q};
}

// RDNA3/3.5 (gfx11) and RDNA4 (gfx12) blocks in inline asm for the device, several words at a time, so that one wait
// covers the carries of all of them, and with the multiply-add carry outputs consumed directly. They give the same
// words as the C++ device form above. Operands only: AdaptiveCpp parses device code for the host target too, which
// knows no AMDGPU register names, so the carries are "r" operands (an SGPR on AMDGPU: a lane mask, as the runtime
// builds for the device's wave size, 32). s_waitcnt_depctr and v_mad_u64_u32 assemble identically on gfx11 and gfx12.
// The compiler adds no waits for asm, so the blocks wait (s_waitcnt_depctr) before a VALU reads a carry that another
// VALU wrote: for va_sdst and for va_vcc, as an "r" operand may be given vcc under SGPR pressure.
// Outputs that an instruction writes before a later one reads the block's last input are earlyclobber (&). Nor does
// it add s_delay_alu, which it puts before each of its own VALU instructions that reads a VGPR written by one of the
// four before: in asm such a read stalls (3 % of the hash rate on the RX 9060 XT), so the blocks run each step for all
// their words before the next one.
#if defined(__acpp_if_target_sscp) && !defined(MOM_QPOW_HOST_TEST)
[[gnu::always_inline]] inline bool rdna34() {
  bool r = false;
  __acpp_if_target_sscp(namespace jit = sycl::AdaptiveCpp_jit; namespace query = jit::reflection_query;
                        if (jit::knows<query::compiler_backend>() &&
                            jit::reflect<query::compiler_backend>() == jit::compiler_backend::amdgpu &&
                            jit::knows<query::target_arch>()) {
                          const unsigned a = static_cast<unsigned>(jit::reflect<query::target_arch>());
                          r = (a >= 0x1100u && a <= 0x1103u) || (a >= 0x1150u && a <= 0x1153u) || a == 0x1200u ||
                              a == 0x1201u;
                        });
  return r;
}
#define MOM_QPOW_AMD_ASM 1
#define MOM_QPOW_X4(f)   f(0) f(1) f(2) f(3)
#define MOM_QPOW_X1(f)   f(0)
#define MOM_QPOW_X2(f)   f(0) f(1)
#define MOM_QPOW_C4(f)   f(0), f(1), f(2), f(3)
#define MOM_QPOW_X6(f)   MOM_QPOW_X4(f) f(4) f(5)
#define MOM_QPOW_C6(f)   MOM_QPOW_C4(f), f(4), f(5)
#define MOM_QPOW_X4H(f)  f(4) f(5) f(6) f(7)
#define MOM_QPOW_C4H(f)  f(4), f(5), f(6), f(7)
#define MOM_QPOW_X8(f)   MOM_QPOW_X4(f) MOM_QPOW_X4H(f)
#define MOM_QPOW_C8(f)   MOM_QPOW_C4(f), MOM_QPOW_C4H(f)
#define MOM_QPOW_WAIT    "s_waitcnt_depctr depctr_va_sdst(0) depctr_va_vcc(0)\n\t"
#define MOM_QPOW_VSA     "s_waitcnt_depctr depctr_va_sdst(0) depctr_va_vcc(0) depctr_sa_sdst(0)\n\t"
#define MOM_QPOW_D(n)    "s_delay_alu instid0(VALU_DEP_" #n ")\n\t"

// The 32-bit halves of four words.
struct Words4 {
  uint32_t lo[4], hi[4];
};

// The three carry corrections h + c - b - d that end each reduction, in two VALU instructions instead of three: for
// c, b, d in {0, 1}, c - b - d = (c ^ b ^ d) - 2 maj(~c, b, d), with maj(~c, b, d) = (b & d) | (~c & (b ^ d)). The
// carries are SGPR lane masks, so the scalar unit forms the parity (into c) and the majority (into d), and the VALU
// adds -2 or 0 with the parity as carry in. SALU reads the VALU-written masks after the va_sdst wait, and VALU reads
// SALU-written ones after the sa_sdst wait, as the compiler waits for its own code. The SALU instructions write SCC,
// which the compiler may keep live across the block (a loop's compare and branch) and which an operand-only asm
// cannot declare as clobbered: the block keeps it in sv (s_cselect) and restores it (s_cmp).
// On gfx12, once VALU has read either half of an SGPR pair, a SALU write to either half needs
// sa_sdst before even a scalar consumer (RDNA4 ISA 5.7). SSCP knows the target at assembly time.
#define MOM_QPOW_SA    "s_waitcnt_depctr depctr_sa_sdst(0)\n\t"
#define MOM_QPOW_SA12  ".if .amdgcn.gfx_generation_number >= 12\n\t" MOM_QPOW_SA ".endif\n\t"
#define MOM_QPOW_SCC0  "s_cselect_b32 %[sv], -1, 0\n\t"
#define MOM_QPOW_SCC1  "s_cmp_lg_u32 %[sv], 0\n\t"
#define MOM_QPOW_G1(i) "s_xor_b32 %[x" #i "], %[b" #i "], %[d" #i "]\n\t"
#define MOM_QPOW_G2(i) "s_and_b32 %[b" #i "], %[b" #i "], %[d" #i "]\n\t"
#define MOM_QPOW_G3(i) "s_and_not1_b32 %[d" #i "], %[x" #i "], %[c" #i "]\n\t"
#define MOM_QPOW_G4(i) "s_xor_b32 %[c" #i "], %[x" #i "], %[c" #i "]\n\t"
#define MOM_QPOW_G5(i) "s_or_b32 %[d" #i "], %[d" #i "], %[b" #i "]\n\t"
#define MOM_QPOW_GV(i) "v_cndmask_b32_e64 %[v" #i "], 0, -2, %[d" #i "]\n\t"
#define MOM_QPOW_GA(i) "v_add_co_ci_u32_e64 %[h" #i "], null, %[h" #i "], %[v" #i "], %[c" #i "]\n\t"
#define MOM_QPOW_GO(i) \
  [h##i] "+v"(h[i]), [c##i] "+r"(c[i]), [b##i] "+r"(b[i]), [d##i] "+r"(d[i]), [x##i] "=r"(x[i]), [v##i] "=v"(v[i])
#define MOM_QPOW_GS(X)                                      \
  MOM_QPOW_WAIT MOM_QPOW_SCC0 X(MOM_QPOW_G1) X(MOM_QPOW_G2) \
  MOM_QPOW_SA12 X(MOM_QPOW_G3) X(MOM_QPOW_G4)               \
  MOM_QPOW_SA12 X(MOM_QPOW_G5) MOM_QPOW_SCC1 MOM_QPOW_SA
template <unsigned N>
[[gnu::always_inline]] inline void carries3(uint32_t* const h, uint32_t* const c, uint32_t* const b,
                                            uint32_t* const d) {
  uint32_t x[N], v[N], sv;
  if constexpr (N == 8)
    asm(MOM_QPOW_GS(MOM_QPOW_X8) MOM_QPOW_X8(MOM_QPOW_GV) MOM_QPOW_X8(MOM_QPOW_GA)
        : MOM_QPOW_C8(MOM_QPOW_GO), [sv] "=&r"(sv));
  else if constexpr (N == 4)
    asm volatile(MOM_QPOW_GS(MOM_QPOW_X4) MOM_QPOW_X4(MOM_QPOW_GV) MOM_QPOW_D(4) MOM_QPOW_GA(0) MOM_QPOW_D(4)
                     MOM_QPOW_GA(1) MOM_QPOW_D(4) MOM_QPOW_GA(2) MOM_QPOW_D(4) MOM_QPOW_GA(3)
                 : MOM_QPOW_C4(MOM_QPOW_GO), [sv] "=&r"(sv));
  else if constexpr (N == 2)
    asm(MOM_QPOW_GS(MOM_QPOW_X2) MOM_QPOW_GV(0) MOM_QPOW_GV(1) MOM_QPOW_D(2) MOM_QPOW_GA(0) MOM_QPOW_D(2) MOM_QPOW_GA(1)
        : MOM_QPOW_GO(0), MOM_QPOW_GO(1), [sv] "=&r"(sv));
  else asm(MOM_QPOW_GS(MOM_QPOW_X1) MOM_QPOW_GV(0) MOM_QPOW_D(1) MOM_QPOW_GA(0) : MOM_QPOW_GO(0), [sv] "=&r"(sv));
}

// For z = a + 2^32 b, split q = a b at bit 31. Both squares can take their part of 2^33 q as a MAD addend.
// The low MAD's carry k enters both uses of x2 in R1. Even if x2 + k = 2^32, R1's carry and
// borrow cancel in carries3 and the carry supplies the increment of x3 in R2B.
// Keep the low MAD, mul_products<4> and carries3<4> ordered across groups. Interleaving groups extends the
// square temporaries' live ranges and makes LLVM copy register pairs in the following products.
[[gnu::always_inline]] inline void square_mad(const uint64_t z, uint32_t (&x)[4], uint32_t& k) {
  const uint32_t a = static_cast<uint32_t>(z), b = z >> 32;
  const uint64_t q = uint64_t{a} * b;
  const uint64_t h = uint64_t{b} * b + (q >> 31);
  uint64_t l;
  asm volatile(MOM_QPOW_D(1) "v_mad_u64_u32 %0, %1, %2, %2, %3" : "=v"(l), "=r"(k) : "v"(a), "v"(q << 33));
  x[0] = static_cast<uint32_t>(l), x[1] = l >> 32;
  x[2] = static_cast<uint32_t>(h), x[3] = h >> 32;
}

#define MOM_QPOW_R1(i)                                                                    \
  "v_add_co_ci_u32_e64 %[h" #i "], %[c" #i "], %[x1" #i "], %[x2" #i "], %[sk" #i "]\n\t" \
  "v_sub_co_ci_u32_e64 %[l" #i "], %[b" #i "], %[x0" #i "], %[x2" #i "], %[sk" #i "]\n\t"
#define MOM_QPOW_R2B(i) "v_sub_co_ci_u32_e64 %[l" #i "], %[d" #i "], %[l" #i "], %[x3" #i "], %[c" #i "]\n\t"
#define MOM_QPOW_RO(i) \
  [l##i] "=&v"(r.lo[i]), [h##i] "=&v"(r.hi[i]), [c##i] "=&r"(c[i]), [b##i] "=&r"(b[i]), [d##i] "=&r"(d[i])
#define MOM_QPOW_RI(i) \
  [sk##i] "r"(sk[i]), [x0##i] "v"(x[i][0]), [x1##i] "v"(x[i][1]), [x2##i] "v"(x[i][2]), [x3##i] "v"(x[i][3])
#define MOM_QPOW_TIED(i)                                                                                \
  [sk##i] "r"(sk[i]), [x0##i] "[l" #i "]"(x[i][0]), [x1##i] "[h" #i "]"(x[i][1]), [x2##i] "v"(x[i][2]), \
      [x3##i] "v"(x[i][3])
[[gnu::always_inline]] inline Words4 square4(const Words4& a) {
  uint32_t x[4][4], sk[4];
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) square_mad(uint64_t{a.hi[i]} << 32 | a.lo[i], x[i], sk[i]);
  Words4 r;
  uint32_t c[4], b[4], d[4];
  asm(MOM_QPOW_WAIT MOM_QPOW_X4(MOM_QPOW_R1) MOM_QPOW_WAIT MOM_QPOW_X4(MOM_QPOW_R2B)
      : MOM_QPOW_C4(MOM_QPOW_RO)
      : MOM_QPOW_C4(MOM_QPOW_RI));
  carries3<4>(r.hi, c, b, d);
  return r;
}

// The cross MADs add into words 2:1 of a0 b0 + 2^64 a1 b1. Each carry u, v increments word 3.
// The low limb subtracts x2, x3 and u + v + c, where c is the carry of x1 + x2. Use
//   u + v + c = (u | v) + ((u & v) | c) + (u & v & c).
// The two subtractions take the first two masks as borrows. Only a triple carry needs
// a separate increment of x3, which fits since x3 + u + v fits. Moving the borrows
// between subtractions preserves their sum, so carries3 still gets the same correction.
// N0 saves u & v in e and u | v in d before N1 reuses c. NT tests the whole wave.
#define MOM_QPOW_M1(i)  "v_mad_u64_u32 %[m" #i "], %[c" #i "], %[A" #i "], %[b" #i "], %[m" #i "]\n\t"
#define MOM_QPOW_M2(i)  "v_mad_u64_u32 %[m" #i "], %[d" #i "], %[a" #i "], %[B" #i "], %[m" #i "]\n\t"
#define MOM_QPOW_MO(i)  [m##i] "+&v"(m[i]), [c##i] "=&r"(c[i]), [d##i] "=&r"(d[i])
#define MOM_QPOW_MI(i)  [a##i] "v"(a.lo[i]), [A##i] "v"(a.hi[i]), [b##i] "v"(b.lo[i]), [B##i] "v"(b.hi[i])
#define MOM_QPOW_N0(i)                               \
  "s_and_b32 %[e" #i "], %[c" #i "], %[d" #i "]\n\t" \
  "s_or_b32 %[d" #i "], %[c" #i "], %[d" #i "]\n\t"
#define MOM_QPOW_N1(i) "v_add_co_u32 %[h" #i "], %[c" #i "], %[x1" #i "], %[x2" #i "]\n\t"
#define MOM_QPOW_NT(i)                                                                                      \
  "s_and_b32 %[extra], %[e" #i "], %[c" #i "]\n\t"                                                          \
  "s_cbranch_scc0 1f\n\t" MOM_QPOW_SA "v_add_co_ci_u32_e64 %[x3" #i "], null, %[x3" #i "], 0, %[extra]\n\t" \
  "1:\n\t"                                                                                                  \
  "s_or_b32 %[e" #i "], %[e" #i "], %[c" #i "]\n\t"
#define MOM_QPOW_N2(i)     "v_sub_co_ci_u32_e64 %[l" #i "], %[e" #i "], %[x0" #i "], %[x2" #i "], %[e" #i "]\n\t"
#define MOM_QPOW_N3(i)     "v_sub_co_ci_u32_e64 %[l" #i "], %[d" #i "], %[l" #i "], %[x3" #i "], %[d" #i "]\n\t"
#define MOM_QPOW_NSTART(X) MOM_QPOW_WAIT MOM_QPOW_SCC0 X(MOM_QPOW_N0) X(MOM_QPOW_N1)
// Wait for N0's e and the saved SCC together with N1's c, even when every NT skips its increment.
#define MOM_QPOW_NEND(X)           \
  MOM_QPOW_VSA X(MOM_QPOW_NT) \
  MOM_QPOW_SCC1 MOM_QPOW_SA X(MOM_QPOW_N2)
#define MOM_QPOW_NTEMP [extra] "=&r"(extra), [sv] "=&r"(sv)
#define MOM_QPOW_NO(i)                                                                                        \
  [l##i] "=&v"(r.lo[i]), [h##i] "=&v"(r.hi[i]), [x3##i] "+&v"(x3[i]), [c##i] "+&r"(c[i]), [d##i] "+&r"(d[i]), \
      [e##i] "=&r"(e[i])
#define MOM_QPOW_NI(i)                                                                \
  [x0##i] "v"(static_cast<uint32_t>(g[i])), [x1##i] "v"(static_cast<uint32_t>(m[i])), \
      [x2##i] "v"(static_cast<uint32_t>(m[i] >> 32))
// The products of mul4 for N words: the outer ones in C++, the middle ones in asm, which leave their carries in c, d.
template <unsigned N>
[[gnu::always_inline]] inline void mul_products(const Words4& a, const Words4& b, uint64_t* const g, uint64_t* const m,
                                                uint32_t* const x3, uint32_t* const c, uint32_t* const d) {
#pragma unroll
  for (unsigned i = 0; i < N; ++i) {
    g[i] = uint64_t{a.lo[i]} * b.lo[i];
    const uint64_t p = uint64_t{a.hi[i]} * b.hi[i];
    m[i] = g[i] >> 32 | p << 32, x3[i] = p >> 32;
  }
  if constexpr (N == 4)
    asm volatile(MOM_QPOW_X4(MOM_QPOW_M1) MOM_QPOW_X4(MOM_QPOW_M2)
                 : MOM_QPOW_C4(MOM_QPOW_MO)
                 : MOM_QPOW_C4(MOM_QPOW_MI));
  else asm volatile(MOM_QPOW_D(1) MOM_QPOW_M1(0) MOM_QPOW_D(1) MOM_QPOW_M2(0) : MOM_QPOW_MO(0) : MOM_QPOW_MI(0));
}

[[gnu::always_inline]] inline Words4 mul4(const Words4& a, const Words4& b) {
  uint64_t g[4], m[4];
  uint32_t x3[4], c[4], d[4], e[4];
  mul_products<4>(a, b, g, m, x3, c, d);
  Words4 r;
  uint32_t sv, extra;
  asm(MOM_QPOW_NSTART(MOM_QPOW_X4) MOM_QPOW_NEND(MOM_QPOW_X4) MOM_QPOW_X4(MOM_QPOW_N3)
      : MOM_QPOW_NTEMP, MOM_QPOW_C4(MOM_QPOW_NO)
      : MOM_QPOW_C4(MOM_QPOW_NI));
  carries3<4>(r.hi, c, e, d);
  return r;
}

// a * y (words 0-3 of r) and a * a (words 4-7) of four words in one block: mul4's chain for the first, square4's for
// the second, one wait for both.
struct Words8 {
  uint32_t lo[8], hi[8];
};
[[gnu::always_inline]] inline Words8 mul4_square4(const Words4& a, const Words4& y) {
  uint64_t g[4], m[4];
  uint32_t x3[4], c[8], d[8], e[4], b[8], x[8][4], sk[8];
  mul_products<4>(a, y, g, m, x3, c, d);
  // Keep the square after the cross MADs and reuse its low pair in R1. Otherwise
  // the overlapping groups can force LLVM to copy the middle words into fresh pairs.
  Words4 z = a;
  asm volatile("" : "+v"(z.lo[0]), "+v"(z.lo[1]), "+v"(z.lo[2]), "+v"(z.lo[3]));
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) square_mad(uint64_t{z.hi[i]} << 32 | z.lo[i], x[4 + i], sk[4 + i]);
  Words8 r;
  uint32_t sv, extra;
  asm(MOM_QPOW_NSTART(MOM_QPOW_X4) MOM_QPOW_X4H(MOM_QPOW_R1) MOM_QPOW_NEND(MOM_QPOW_X4)
          MOM_QPOW_X4H(MOM_QPOW_R2B) MOM_QPOW_X4(MOM_QPOW_N3)
      : MOM_QPOW_NTEMP, MOM_QPOW_C4(MOM_QPOW_NO), MOM_QPOW_C4H(MOM_QPOW_RO)
      : MOM_QPOW_C4(MOM_QPOW_NI), MOM_QPOW_C4H(MOM_QPOW_TIED));
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) b[i] = e[i]; // a * y's borrow e takes the place of the square's b
  carries3<8>(r.hi, c, b, d);
  return r;
}

// The two carry counts occupy bytes 1 and 3. Sum them for the high
// add and keep the high limb's carry separately for the low subtraction.
[[gnu::always_inline]] inline uint32_t increments(const uint32_t counts) {
  uint32_t r;
  asm(MOM_QPOW_D(1) "v_dot4_u32_u8 %0, %1, 0x01000100, 0" : "=v"(r) : "v"(counts));
  return r;
}

// Collect the high bytes of the two limbs in separate halfwords.
[[gnu::always_inline]] inline uint32_t tops(const uint32_t lo, const uint32_t hi) {
  uint32_t r;
  asm(MOM_QPOW_D(1) "v_perm_b32 %0, %1, %2, 0x0c070c03" : "=v"(r) : "v"(hi), "v"(lo));
  return r;
}

// For each 32-bit limb accumulate both the wrapping sum and the sum
// of its high bytes. If the other 24 bits carry u times, the difference
// of the latter and the wrapping sum's high byte is 256 * carry - u.
// Adding 255 first recovers both carries in parallel, with no borrow
// between halfwords. At most 28 terms here, so u <= 27 and 29 * 255 < 2^16.
[[gnu::always_inline]] inline uint64_t fold_sum(uint32_t sl, uint32_t sh, const uint32_t top) {
  const uint32_t counts = top + 0x00ff00ffu - tops(sl, sh);
  const uint32_t ch = counts >> 24;
  // Add both counts to sh. A wrap in propagation or in fold (never both)
  // contributes +1 above and -1 below, so a single carry suffices.
  uint32_t k, sc, z;
  asm(MOM_QPOW_D(1) "v_add_co_u32 %[sh], %[k], %[sh], %[inc]\n\t" MOM_QPOW_WAIT
                    "v_sub_co_ci_u32_e64 %[sl], %[sc], %[sl], %[top], %[k]\n\t" MOM_QPOW_WAIT
                    "v_cndmask_b32_e64 %[z], 0, -1, %[sc]\n\t" MOM_QPOW_D(
                        1) "v_add_co_ci_u32_e64 %[sh], null, %[sh], %[z], %[k]\n\t"
      : [sl] "+&v"(sl), [sh] "+&v"(sh), [sc] "=&r"(sc), [k] "=&r"(k), [z] "=&v"(z)
      : [inc] "v"(increments(counts)), [top] "v"(ch));
  return uint64_t{sh} << 32 | sl;
}

// The first word already includes its round key. Add the shifted key to the shared sum.
[[gnu::always_inline]] inline uint64_t sbox_sum(const uint64_t v, const uint64_t* const s, const uint64_t rc,
                                                 uint64_t& ksum, uint64_t& lsum) {
  uint32_t x[2][4], sk[2], c[2], b[2], d[2], e[1], x3[1];
  uint64_t g[1], m[1];
  Words4 r, a, y;
  square_mad(v, x[0], sk[0]);
  asm(MOM_QPOW_WAIT MOM_QPOW_R1(0) MOM_QPOW_WAIT MOM_QPOW_R2B(0) : MOM_QPOW_RO(0) : MOM_QPOW_RI(0));
  carries3<1>(r.hi, c, b, d);
  a.lo[0] = r.lo[0], a.hi[0] = r.hi[0], y.lo[0] = static_cast<uint32_t>(v), y.hi[0] = v >> 32;
  mul_products<1>(a, y, g, m, x3, c, d);
  // The same ordering keeps the single-word cross products adjacent under SSCP.
  asm volatile("" : "+v"(r.lo[0]));
  square_mad(uint64_t{r.hi[0]} << 32 | r.lo[0], x[1], sk[1]);
  uint32_t sv, extra;
  asm(MOM_QPOW_NSTART(MOM_QPOW_X1) MOM_QPOW_R1(1) MOM_QPOW_NEND(MOM_QPOW_X1)
          MOM_QPOW_R2B(1) MOM_QPOW_D(2) MOM_QPOW_N3(0)
      : MOM_QPOW_NTEMP, MOM_QPOW_NO(0), MOM_QPOW_RO(1)
      : MOM_QPOW_NI(0), MOM_QPOW_RI(1));
  b[0] = e[0]; // x^3's borrow e and x^4's b take the same place in carries3
  carries3<2>(r.hi, c, b, d);
  a.lo[0] = r.lo[0], a.hi[0] = r.hi[0], y.lo[0] = r.lo[1], y.hi[0] = r.hi[1];
  mul_products<1>(a, y, g, m, x3, c, d);
  asm(MOM_QPOW_NSTART(MOM_QPOW_X1) MOM_QPOW_NEND(MOM_QPOW_X1) MOM_QPOW_D(1) MOM_QPOW_N3(0)
      : MOM_QPOW_NTEMP, MOM_QPOW_NO(0)
      : MOM_QPOW_NI(0));
  carries3<1>(r.hi, c, e, d);

  // Batch the eleven independent permutations ahead of their ADD3 consumers.
  uint32_t tails[12];
#define MOM_QPOW_TB(i)     "v_perm_b32 %[t" #i "], %[h" #i "], %[l" #i "], 0x0c070c03\n\t"
#define MOM_QPOW_TO(i)     [t##i] "=&v"(tails[i])
#define MOM_QPOW_TI(i)     [l##i] "v"(static_cast<uint32_t>(s[i])), [h##i] "v"(static_cast<uint32_t>(s[i] >> 32))
#define MOM_QPOW_T11(f)    f(1) f(2) f(3) f(4) f(5) f(6) f(7) f(8) f(9) f(10) f(11)
#define MOM_QPOW_ARGS11(f) f(1), f(2), f(3), f(4), f(5), f(6), f(7), f(8), f(9), f(10), f(11)
  asm(MOM_QPOW_T11(MOM_QPOW_TB) : MOM_QPOW_ARGS11(MOM_QPOW_TO) : MOM_QPOW_ARGS11(MOM_QPOW_TI));
#undef MOM_QPOW_ARGS11
#undef MOM_QPOW_T11
#undef MOM_QPOW_TI
#undef MOM_QPOW_TO
#undef MOM_QPOW_TB
  uint32_t sl = r.lo[0], sh = r.hi[0], top = tops(sl, sh);
#pragma unroll
  for (unsigned i = 1; i < 12; ++i) {
    const uint32_t l = static_cast<uint32_t>(s[i]), h = s[i] >> 32;
    sl += l, sh += h, top += tails[i];
  }
  sl += static_cast<uint32_t>(rc);
  sh += rc >> 32;
  top += (static_cast<uint32_t>(rc) >> 24) + (static_cast<uint32_t>(rc >> 56) << 16);
  const uint32_t counts = top + 0x00ff00ffu - tops(sl, sh);
  // For limb carry counts cl and ch the sum is sl + B(sh + cl) + e ch = K + e L.
  // Thirteen terms give cl,ch <= 12, so K fits in 34 bits and L in 33.
  const uint32_t low = (counts >> 8) & 255;
  ksum = uint64_t{sl} + sh + low;
  lsum = uint64_t{sh} + increments(counts);
  return uint64_t{r.hi[0]} << 32 | r.lo[0];
}

// x^7 of the twelve words, as sbox(), four at a time.
[[gnu::always_inline]] inline void sboxes(uint64_t* const s) {
#pragma unroll
  for (unsigned j = 0; j < 12; j += 4) {
    Words4 x;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) x.lo[i] = static_cast<uint32_t>(s[j + i]), x.hi[i] = s[j + i] >> 32;
    // Keep LLVM from hoisting all twelve square cross-products above the first group.
    asm volatile("" : "+v"(x.lo[0]), "+v"(x.lo[1]), "+v"(x.lo[2]), "+v"(x.lo[3]));
    const Words4 x2 = square4(x);
    const Words8 p = mul4_square4(x2, x);
    Words4 x3, x4;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      x3.lo[i] = p.lo[i], x3.hi[i] = p.hi[i], x4.lo[i] = p.lo[4 + i], x4.hi[i] = p.hi[4 + i];
    const Words4 x7 = mul4(x3, x4);
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) s[j + i] = uint64_t{x7.hi[i]} << 32 | x7.lo[i];
  }
}

// Limb operations for the first layer.
#define MOM_QPOW_A0(d, x, y, c) "v_add_co_u32 %[" d "0], %[" c "], %[" x "0], %[" y "0]\n\t"
#define MOM_QPOW_A1(d, x, y, c) "v_add_co_ci_u32_e64 %[" d "1], %[" c "], %[" x "1], %[" y "1], %[" c "]\n\t"
#define MOM_QPOW_A2(d, x, y, c) "v_add_co_ci_u32_e64 %[" d "2], null, %[" x "2], %[" y "2], %[" c "]\n\t"
// fold(): h = o1 + o2 (carry k), l = o0 - o2 - k (borrow b), h + k - b, in place.
#define MOM_QPOW_K1(o, k)    "v_add_co_u32 %[" o "1], %[" k "], %[" o "1], %[" o "2]\n\t"
#define MOM_QPOW_K2(o, k, b) "v_sub_co_ci_u32_e64 %[" o "0], %[" b "], %[" o "0], %[" o "2], %[" k "]\n\t"
// Use the dead top limb for -b. The high add consumes k directly as its carry-in.
#define MOM_QPOW_NEG(o, i) "v_cndmask_b32_e64 %[" o "2], 0, -1, %[c" #i "]\n\t"
#define MOM_QPOW_ADJ(o, i) MOM_QPOW_D(4) "v_add_co_ci_u32_e64 %[" o "1], null, %[" o "1], %[" o "2], %[c" #i "]\n\t"
// A small fold almost always leaves both adjustments within their limbs. Skip
// the final k - b only if all masks are clear across the wave. Reduce four
// pairs at a time so one gfx12 wait covers a whole level (and the saved SCC).
// Only SCC is needed from the last OR. Discard its destination to leave no pending scalar write.
#define MOM_QPOW_OR(dst, x, y) "s_or_b32 %[" #dst "], %[" #x "], %[" #y "]\n\t"
#define MOM_QPOW_PAIR(i)       MOM_QPOW_OR(m##i, k##i, b##i)
#define MOM_QPOW_HALVE         MOM_QPOW_SA12 MOM_QPOW_OR(m0, m0, m1) MOM_QPOW_OR(m2, m2, m3)
#define MOM_QPOW_SKIP          MOM_QPOW_HALVE MOM_QPOW_SA12 "s_or_b32 null, %[m0], %[m2]\n\ts_cbranch_scc0 1f\n\t"
#define MOM_QPOW_END_MASKS     "1:\n\t" MOM_QPOW_SCC1
#define MOM_QPOW_MASK(i)       [m##i] "=&r"(m[i])
#define MOM_QPOW_MASK_OUT      [sv] "=&r"(sv), MOM_QPOW_C4(MOM_QPOW_MASK)
#define MOM_QPOW_FIX4(a, b, c, d)                                                                 \
  MOM_QPOW_WAIT MOM_QPOW_SCC0                                                                     \
  MOM_QPOW_OR(m0, c0, c4) MOM_QPOW_OR(m1, c1, c5) MOM_QPOW_OR(m2, c2, c6) MOM_QPOW_OR(m3, c3, c7) \
  MOM_QPOW_SKIP                                                                                   \
  MOM_QPOW_NEG(a, 4) MOM_QPOW_NEG(b, 5) MOM_QPOW_NEG(c, 6) MOM_QPOW_NEG(d, 7)                     \
  MOM_QPOW_ADJ(a, 0) MOM_QPOW_ADJ(b, 1) MOM_QPOW_ADJ(c, 2) MOM_QPOW_ADJ(d, 3) MOM_QPOW_END_MASKS
#define MOM_QPOW_FOLD4(a, b, c, d)                                                                            \
  MOM_QPOW_D(4)                                                                                               \
  MOM_QPOW_K1(a, "c0")                                                                                        \
  MOM_QPOW_D(4)                                                                                               \
  MOM_QPOW_K1(b, "c1") MOM_QPOW_D(4) MOM_QPOW_K1(c, "c2") MOM_QPOW_D(4) MOM_QPOW_K1(d, "c3") MOM_QPOW_WAIT    \
  MOM_QPOW_K2(a, "c0", "c4") MOM_QPOW_K2(b, "c1", "c5") MOM_QPOW_K2(c, "c2", "c6") MOM_QPOW_K2(d, "c3", "c7") \
      MOM_QPOW_FIX4(a, b, c, d)
#define MOM_QPOW_W3(x) [x##0] "=&v"(x[0]), [x##1] "=&v"(x[1]), [x##2] "=&v"(x[2])

// Apply the matrix to the wrapping 32-bit sums and to the packed high
// bytes. Row weight including the constant is 29, so both byte sums
// fit in separate halfwords and each discarded part carries at most 28.
// For limb sum L and high-byte sum T, T - byte3(L) = 256 * carry - u,
// where u is the carry count out of bit 23. Bias each T by 255 before
// subtracting, so byte 1 is the carry count and neither half borrows.
template <class W> [[gnu::always_inline]] inline void external(uint64_t* const s, const W* const keys) {
  uint32_t x[3][12], z[3][12], u[3][4], out[12][3];
#pragma unroll
  for (unsigned i = 0; i < 12; ++i) {
    x[0][i] = static_cast<uint32_t>(s[i]);
    x[1][i] = s[i] >> 32;
    // Tie both limbs to the permute so M4 temporaries stay out of the preceding S-box groups.
    asm volatile("v_perm_b32 %0, %1, %2, 0x0c070c03" : "=v"(x[2][i]), "+v"(x[1][i]), "+v"(x[0][i]));
  }
  // Seven additions per limb of M4. Share three inputs, then add the
  // fourth and one odd input in each ADD3. The even rows take the
  // corresponding adjacent pair, the odd rows take twice the next word.
#pragma unroll
  for (unsigned j = 0; j < 12; j += 4) {
#pragma unroll
    for (unsigned l = 0; l < 3; ++l) {
      const uint32_t a = x[l][j], b = x[l][j + 1], c = x[l][j + 2], d = x[l][j + 3];
      const uint32_t t = a + b + c;
      uint32_t p, q;
      asm("v_add3_u32 %0, %2, %3, %4\n\t"
          "v_add3_u32 %1, %2, %3, %3"
          : "=&v"(p), "=v"(q)
          : "v"(t), "v"(d), "v"(b));
      asm("v_add3_u32 %0, %1, %2, %3" : "=v"(z[l][j]) : "v"(p), "v"(a), "v"(b));
      asm("v_add3_u32 %0, %1, %2, %3" : "=v"(z[l][j + 2]) : "v"(q), "v"(c), "v"(d));
      z[l][j + 1] = p + 2 * c;
      z[l][j + 3] = q + 2 * a;
    }
  }
#pragma unroll
  for (unsigned l = 0; l < 3; ++l) {
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) u[l][k] = z[l][k] + z[l][k + 4] + z[l][k + 8];
  }
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) u[2][i] += 0x00ff00ffu; // Share the fold bias across the three rows.
#pragma unroll
  for (unsigned j = 0; j < 12; j += 4) {
    uint32_t r[3][4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      r[0][i] = static_cast<uint32_t>(keys[j + i]);
      r[1][i] = keys[j + i] >> 32;
    }
    // Pack the two top bytes into separate halfwords. LLVM cannot see which SGPR pairs
    // preceding asm read, so guard the shifted inputs together and wait for the packed results.
#define MOM_QPOW_PACK(i)  "s_pack_ll_b32_b16 %[p" #i "], %[l" #i "], %[h" #i "]\n\t"
#define MOM_QPOW_PKOUT(i) [p##i] "=&r"(r[2][i])
#define MOM_QPOW_PKIN(i)  [l##i] "r"(r[0][i] >> 24), [h##i] "r"(r[1][i] >> 24)
    asm(MOM_QPOW_SA12 MOM_QPOW_X4(MOM_QPOW_PACK) MOM_QPOW_SA
        : MOM_QPOW_C4(MOM_QPOW_PKOUT)
        : MOM_QPOW_C4(MOM_QPOW_PKIN));
#undef MOM_QPOW_PACK
#undef MOM_QPOW_PKOUT
#undef MOM_QPOW_PKIN
#pragma unroll
    for (unsigned l = 0; l < 3; ++l) {
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) out[j + i][l] = z[l][j + i] + u[l][i] + r[l][i];
    }
  }

  // EC leaves the two counts in bytes 1 and 3 of t. DOT4 sums them for the high
  // add. Subtract the high count below. A wrap in propagation or in fold contributes
  // the same +1 above and -1 below. Check the six pairs of masks together.
#define MOM_QPOW_ET(i) "v_perm_b32 %[r" #i "], %[h" #i "], %[a" #i "], 0x0c070c03\n\t"
#define MOM_QPOW_EC(i) "v_sub_nc_u32 %[t" #i "], %[t" #i "], %[r" #i "]\n\t"
#define MOM_QPOW_EI(i) "v_dot4_u32_u8 %[r" #i "], %[t" #i "], 0x01000100, 0\n\t"
#define MOM_QPOW_ES(i) "v_lshrrev_b32 %[t" #i "], 24, %[t" #i "]\n\t"
#define MOM_QPOW_EH(i) "v_add_co_u32 %[h" #i "], %[k" #i "], %[h" #i "], %[r" #i "]\n\t"
#define MOM_QPOW_EL(i) "v_sub_co_ci_u32_e64 %[a" #i "], %[b" #i "], %[a" #i "], %[t" #i "], %[k" #i "]\n\t"
#define MOM_QPOW_EB(i) "v_cndmask_b32_e64 %[t" #i "], 0, -1, %[b" #i "]\n\t"
#define MOM_QPOW_EA(i) "v_add_co_ci_u32_e64 %[h" #i "], null, %[h" #i "], %[t" #i "], %[k" #i "]\n\t"
#define MOM_QPOW_ER(i)                                                                                         \
  [r##i] "=&v"(r[i]), [h##i] "+&v"(o[i][1]), [a##i] "+&v"(o[i][0]), [t##i] "+&v"(o[i][2]), [k##i] "=&r"(k[i]), \
      [b##i] "=&r"(b[i])
#pragma unroll
  for (unsigned j = 0; j < 12; j += 6) {
    auto* const o = out + j;
    uint32_t k[6], b[6], r[6], sv, m[4];
    // After the first level, reuse m1 and m3 for the two remaining pairs.
    asm(MOM_QPOW_X6(MOM_QPOW_ET) MOM_QPOW_X6(MOM_QPOW_EC) MOM_QPOW_X6(MOM_QPOW_EI) MOM_QPOW_X6(MOM_QPOW_ES)
        MOM_QPOW_X6(MOM_QPOW_EH) MOM_QPOW_WAIT MOM_QPOW_X6(MOM_QPOW_EL) MOM_QPOW_WAIT
        MOM_QPOW_SCC0 MOM_QPOW_X4(MOM_QPOW_PAIR) MOM_QPOW_HALVE MOM_QPOW_OR(m1, k4, b4) MOM_QPOW_OR(m3, k5, b5)
        MOM_QPOW_SKIP MOM_QPOW_X6(MOM_QPOW_EB) MOM_QPOW_X6(MOM_QPOW_EA) MOM_QPOW_END_MASKS
        : MOM_QPOW_C6(MOM_QPOW_ER), MOM_QPOW_MASK_OUT);
#pragma unroll
    for (unsigned i = 0; i < 6; ++i) s[j + i] = uint64_t{o[i][1]} << 32 | o[i][0];
  }
#undef MOM_QPOW_ET
#undef MOM_QPOW_EC
#undef MOM_QPOW_EI
#undef MOM_QPOW_ES
#undef MOM_QPOW_EH
#undef MOM_QPOW_EL
#undef MOM_QPOW_EB
#undef MOM_QPOW_EA
#undef MOM_QPOW_ER
}

#define MOM_QPOW_TRIPLE(x, v, reg) \
  [x##0] reg(static_cast<uint32_t>((v).lo)), [x##1] reg(static_cast<uint32_t>((v).lo >> 32)), [x##2] reg((v).hi)
#define MOM_QPOW_S2Z(x, v) \
  [x##0] "r"(static_cast<uint32_t>(v)), [x##1] "r"(static_cast<uint32_t>((v) >> 32)), [x##2] "n"(0)
#define MOM_QPOW_FC(L)                                                                                            \
  MOM_QPOW_A##L("u0", "w2", "p3", "c0") MOM_QPOW_A##L("u1", "w", "p2", "c1") MOM_QPOW_A##L("u2", "w", "p1", "c2") \
      MOM_QPOW_A##L("u3", "w3", "p1", "c3") MOM_QPOW_D(4) MOM_QPOW_A##L("u0", "u0", "g0", "c4") MOM_QPOW_D(4)     \
          MOM_QPOW_A##L("u1", "u1", "g1", "c5") MOM_QPOW_D(4) MOM_QPOW_A##L("u2", "u2", "g2", "c6") MOM_QPOW_D(4) \
              MOM_QPOW_A##L("u3", "u3", "g3", "c7")
// First layer, one chunk. Only w stays live across the 64 steps.
template <class T>
[[gnu::always_inline]] inline void first4(const uint64_t* const o, const T w, const T w2, const T w3, const uint64_t pj,
                                          const T p2, const T p3, uint64_t* const s) {
  uint32_t u0[3], u1[3], u2[3], u3[3], c0, c1, c2, c3, c4, c5, c6, c7, sv, m[4];
  // Scalar inputs such as the top word of p3 can come straight from a SALU carry chain.
  asm(MOM_QPOW_SA12 MOM_QPOW_FC(0) MOM_QPOW_WAIT MOM_QPOW_FC(1) MOM_QPOW_WAIT MOM_QPOW_FC(2)
          MOM_QPOW_FOLD4("u0", "u1", "u2", "u3")
      : MOM_QPOW_W3(u0), MOM_QPOW_W3(u1), MOM_QPOW_W3(u2), MOM_QPOW_W3(u3), [c0] "=&r"(c0), [c1] "=&r"(c1),
        [c2] "=&r"(c2), [c3] "=&r"(c3), [c4] "=&r"(c4), [c5] "=&r"(c5), [c6] "=&r"(c6), [c7] "=&r"(c7),
        MOM_QPOW_MASK_OUT
      : MOM_QPOW_TRIPLE(w, w, "v"), MOM_QPOW_TRIPLE(w2, w2, "v"), MOM_QPOW_TRIPLE(w3, w3, "v"), MOM_QPOW_S2Z(p1, pj),
        MOM_QPOW_TRIPLE(p2, p2, "r"), MOM_QPOW_TRIPLE(p3, p3, "r"), MOM_QPOW_S2Z(g0, o[0]), MOM_QPOW_S2Z(g1, o[1]),
        MOM_QPOW_S2Z(g2, o[2]), MOM_QPOW_S2Z(g3, o[3]));
  s[0] = uint64_t{u0[1]} << 32 | u0[0], s[1] = uint64_t{u1[1]} << 32 | u1[0];
  s[2] = uint64_t{u2[1]} << 32 | u2[0], s[3] = uint64_t{u3[1]} << 32 | u3[0];
}

// E^2 has row weight 784. In radix 2^22 even the largest digit
// stays below 784 * 2^22 and the uncarried matrix fits in three VGPRs
// per word. Rebuild the integer exactly before injecting the constants.
template <const uint64_t (&R)[12]> [[gnu::always_inline]] inline void bridge_layer(uint64_t* const s) {
  uint32_t x[3][12], v[3][4];
#pragma unroll
  for (unsigned i = 0; i < 12; ++i) {
    x[0][i] = static_cast<uint32_t>(s[i]) & 0x3fffffu;
    x[1][i] = static_cast<uint32_t>(s[i] >> 22) & 0x3fffffu;
    x[2][i] = s[i] >> 44;
  }
#pragma unroll
  for (unsigned l = 0; l < 3; ++l) {
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
      const uint32_t u = x[l][k] + x[l][k + 4] + x[l][k + 8];
      v[l][k] = u + 4 * u;
    }
  }
#pragma unroll
  for (unsigned j = 0; j < 12; j += 4) {
    uint32_t y[3][4];
#pragma unroll
    for (unsigned l = 0; l < 3; ++l) {
      uint32_t w[4], p[4];
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) w[i] = x[l][j + i] + v[l][i];
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) p[i] = w[i] + w[(i + 1) % 4];
      const uint32_t t = p[0] + p[2], ten = 2 * t + 8 * t;
#pragma unroll
      for (unsigned i = 0; i < 4; ++i) y[l][i] = w[i] + 4 * p[(i + 1) % 4] + ten;
    }
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      const uint32_t a = y[0][i], b = y[1][i], d = y[2][i];
      const uint32_t m = b + (a >> 22), h = d + (m >> 22);
      const uint32_t lo = a + (b << 22), hi = (m >> 10) + (d << 12), top = h >> 20;
      // kBridgeRc guarantees that both adjustments fit without a carry.
      const uint32_t kl = static_cast<uint32_t>(R[j + i]) - top, kh = (R[j + i] >> 32) + top;
      s[j + i] = add_small(uint64_t{hi} << 32 | lo, uint64_t{kh} << 32 | kl);
    }
  }
}

// Only row zero is needed for the final comparison. Apply its positive
// coefficients to the same three sums as in the internal round.
[[gnu::always_inline]] inline uint64_t row0(const uint64_t* const s) {
  uint32_t x[3][12], y[3];
#pragma unroll
  for (unsigned i = 0; i < 12; ++i) {
    x[0][i] = static_cast<uint32_t>(s[i]);
    x[1][i] = s[i] >> 32;
    asm("v_perm_b32 %0, %1, %2, 0x0c070c03" : "=v"(x[2][i]) : "v"(x[1][i]), "v"(x[0][i]));
  }
#pragma unroll
  for (unsigned i = 0; i < 3; ++i) {
    const auto* const w = x[i];
    const uint32_t a = w[0] + w[1], b = w[5] + w[9];
    const uint32_t c = w[1] + w[2] + w[3] + w[4] + w[8];
    y[i] = 4 * a + 2 * (c + b) + b + w[6] + w[7] + w[10] + w[11];
  }
  return fold_sum(y[0], y[1], y[2]);
}

// A = xu + yw + K and Q = xv + yz + L. Complement a negative column's addend
// within its own width, then complement the entire dot within 64 bits. The resulting
// A + e Q + B differs from the desired row by a fixed bias absorbed by internal_shift.
// Write A = a + B h and Q = d + B g. For t = a - d (borrow b), add h + d + !b
// (carry c), subtract g + c from t (borrow n), then adjust the high word by c - n.
#define MOM_QPOW_PW(i) "v_mad_u64_u32 %[a" #i "], null, %[y" #i "], %[w" #i "], %[k" #i "]\n\t"
#define MOM_QPOW_PU(i) "v_mad_u64_u32 %[a" #i "], null, %[x" #i "], %[u" #i "], %[a" #i "]\n\t"
#define MOM_QPOW_PZ(i) "v_mad_u64_u32 %[q" #i "], null, %[y" #i "], %[z" #i "], %[l" #i "]\n\t"
#define MOM_QPOW_PV(i) "v_mad_u64_u32 %[q" #i "], null, %[x" #i "], %[v" #i "], %[q" #i "]\n\t"
#define MOM_QPOW_PO(i) [a##i] "=&v"(a[i]), [q##i] "=&v"(q[i])
#define MOM_QPOW_PI(i)                                                                                         \
  [x##i] "v"(static_cast<uint32_t>(s[ix[i]])), [y##i] "v"(static_cast<uint32_t>(s[ix[i]] >> 32)),              \
      [u##i] "n"(split_dot(D[ix[i]]).u), [v##i] "n"(split_dot(D[ix[i]]).v), [w##i] "n"(split_dot(D[ix[i]]).w), \
      [z##i] "n"(split_dot(D[ix[i]]).z), [k##i] "v"(ka[i]), [l##i] "v"(lq[i])
#define MOM_QPOW_DT(i)   "v_sub_co_u32 %[l" #i "], %[b" #i "], %[a" #i "], %[d" #i "]\n\t"
#define MOM_QPOW_INVB(i) "s_not_b32 %[b" #i "], %[b" #i "]\n\t"
#define MOM_QPOW_DH(i)   "v_add_co_ci_u32_e64 %[h" #i "], %[c" #i "], %[z" #i "], %[d" #i "], %[b" #i "]\n\t"
#define MOM_QPOW_DL(i)   "v_sub_co_ci_u32_e64 %[l" #i "], %[b" #i "], %[l" #i "], %[g" #i "], %[c" #i "]\n\t"
#define MOM_QPOW_DB(i)   "v_cndmask_b32_e64 %[v" #i "], 0, -1, %[b" #i "]\n\t"
#define MOM_QPOW_DA(i)   "v_add_co_ci_u32_e64 %[h" #i "], null, %[h" #i "], %[v" #i "], %[c" #i "]\n\t"
#define MOM_QPOW_DOUT(i) \
  [l##i] "=&v"(lo[i]), [h##i] "=&v"(hi[i]), [b##i] "=&r"(b[i]), [c##i] "=&r"(c[i]), [v##i] "=&v"(v[i])
#define MOM_QPOW_DIN(i)                                                                   \
  [a##i] "v"(static_cast<uint32_t>(a[i])), [z##i] "v"(static_cast<uint32_t>(a[i] >> 32)), \
      [d##i] "v"(static_cast<uint32_t>(q[i])), [g##i] "v"(static_cast<uint32_t>(q[i] >> 32))

// With both columns complemented, ~a - ~d = d - a. Form h + d + b instead,
// so both its carry and its low word are inverted. t - ~g - !c becomes t + g + c,
// whose carry is !n. With only A complemented, ~h + d + !b = d - h - b (mod B).
#define MOM_QPOW_RT(i) "v_sub_co_u32 %[l" #i "], %[b" #i "], %[d" #i "], %[a" #i "]\n\t"
#define MOM_QPOW_RL(i) "v_add_co_ci_u32_e64 %[l" #i "], %[b" #i "], %[l" #i "], %[g" #i "], %[c" #i "]\n\t"
#define MOM_QPOW_RB(i) "v_cndmask_b32_e64 %[v" #i "], -1, 0, %[b" #i "]\n\t"
#define MOM_QPOW_RA(i) "v_sub_co_ci_u32_e64 %[h" #i "], null, %[v" #i "], %[h" #i "], %[c" #i "]\n\t"
#define MOM_QPOW_MT(i) "v_not_b32 %[v" #i "], %[a" #i "]\n\t"
#define MOM_QPOW_MS(i) "v_sub_co_u32 %[l" #i "], %[b" #i "], %[v" #i "], %[d" #i "]\n\t"
#define MOM_QPOW_MH(i) "v_sub_co_ci_u32_e64 %[h" #i "], %[c" #i "], %[d" #i "], %[z" #i "], %[b" #i "]\n\t"
#define MOM_QPOW_MC(i) "s_not_b32 %[c" #i "], %[c" #i "]\n\t"
#define MOM_QPOW_NEG3(f) f(0) f(1) f(2)
#define MOM_QPOW_MIX(f) f(3) f(4)
#define MOM_QPOW_POS3(f) f(3) f(4) f(5)

template <const uint64_t (&D)[12], bool Mixed, unsigned... I>
[[gnu::always_inline]] inline void dots(uint64_t* const s, const uint64_t k, const uint64_t l) {
  // Local constexpr indices let HIP scalarize the state even with externally initialized device tables.
  constexpr unsigned ix[] = {I...};
  static_assert(sizeof...(I) == 6);
  // Each dot is at most e * (e - 4) + (4B - 1), strictly below B^2.
  static_assert([=] {
    for (unsigned i = 0; i < 6; ++i) {
      const Dot t = split_dot(D[ix[i]]);
      if (t.neg_a != (Mixed && i < 5) || t.neg_q != (Mixed && i < 3)) return false;
      if (uint64_t{t.u} + t.w > kEps - 4 || uint64_t{t.v} + t.z > kEps - 4) return false;
    }
    return true;
  }(), "the six folds must match the signs and both dots including the sum must fit in 64 bits");
  uint64_t a[6], q[6], ka[6], lq[6];
  uint32_t lo[6], hi[6], b[6], c[6], v[6], sv;
#pragma unroll
  for (unsigned i = 0; i < 6; ++i) {
    ka[i] = Mixed && i < 5 ? (k ^ 0x3ffffffffull) : k;
    lq[i] = Mixed && i < 3 ? (l ^ 0x1ffffffffull) : l;
  }
  // Keep each group of products and its fold together, limiting live pairs to one group.
  asm volatile(MOM_QPOW_X6(MOM_QPOW_PW) MOM_QPOW_X6(MOM_QPOW_PZ) MOM_QPOW_X6(MOM_QPOW_PU) MOM_QPOW_X6(MOM_QPOW_PV)
      : MOM_QPOW_C6(MOM_QPOW_PO)
      : MOM_QPOW_C6(MOM_QPOW_PI));
  if constexpr (Mixed) {
    asm volatile(MOM_QPOW_MIX(MOM_QPOW_MT) MOM_QPOW_NEG3(MOM_QPOW_RT) MOM_QPOW_DT(5) MOM_QPOW_MIX(MOM_QPOW_MS)
        MOM_QPOW_WAIT MOM_QPOW_SCC0 MOM_QPOW_INVB(5) MOM_QPOW_NEG3(MOM_QPOW_DH) MOM_QPOW_MIX(MOM_QPOW_MH)
        MOM_QPOW_SA MOM_QPOW_DH(5) MOM_QPOW_WAIT MOM_QPOW_MIX(MOM_QPOW_MC) MOM_QPOW_SCC1 MOM_QPOW_SA
        MOM_QPOW_NEG3(MOM_QPOW_RL) MOM_QPOW_POS3(MOM_QPOW_DL) MOM_QPOW_WAIT
        MOM_QPOW_NEG3(MOM_QPOW_RB) MOM_QPOW_POS3(MOM_QPOW_DB) MOM_QPOW_NEG3(MOM_QPOW_RA) MOM_QPOW_POS3(MOM_QPOW_DA)
        : MOM_QPOW_C6(MOM_QPOW_DOUT), [sv] "=&r"(sv)
        : MOM_QPOW_C6(MOM_QPOW_DIN));
  } else {
    // The same wait covers both the saved SCC and the inverted borrow masks.
    asm volatile(MOM_QPOW_X6(MOM_QPOW_DT) MOM_QPOW_WAIT MOM_QPOW_SCC0 MOM_QPOW_X6(MOM_QPOW_INVB)
        MOM_QPOW_SA MOM_QPOW_SCC1 MOM_QPOW_X6(MOM_QPOW_DH) MOM_QPOW_WAIT MOM_QPOW_X6(MOM_QPOW_DL)
        MOM_QPOW_WAIT MOM_QPOW_X6(MOM_QPOW_DB) MOM_QPOW_X6(MOM_QPOW_DA)
        : MOM_QPOW_C6(MOM_QPOW_DOUT), [sv] "=&r"(sv)
        : MOM_QPOW_C6(MOM_QPOW_DIN));
  }
#pragma unroll
  for (unsigned i = 0; i < 6; ++i) s[ix[i]] = uint64_t{hi[i]} << 32 | lo[i];
}

template <const uint64_t (&D)[12]>
[[gnu::always_inline]] inline void rows(uint64_t* const s, const uint64_t k, const uint64_t l) {
  dots<D, false, 2, 6, 10, 1, 5, 7>(s, k, l);
  dots<D, true, 0, 8, 9, 3, 4, 11>(s, k, l);
}
#elif defined(MOM_QPOW_AMD_DEVICE_MODEL)
inline constexpr bool rdna34() { return true; }

// Model the two independent limb sums directly and the complemented dots before
// the shared positive fold. The device recovers the same counts from packed bytes.
template <const uint64_t (&D)[12]> inline void model_rows(uint64_t* const s, const uint64_t rc) {
  uint64_t sl = rc & kEps, sh = rc >> 32;
  for (unsigned i = 0; i < 12; ++i) {
    sl += s[i] & kEps;
    sh += s[i] >> 32;
  }
  const uint64_t k = (sl & kEps) + (sh & kEps) + (sl >> 32);
  const uint64_t l = (sh & kEps) + (sl >> 32) + (sh >> 32);
  for (unsigned i = 0; i < 12; ++i) {
    const Dot t = split_dot(D[i]);
    const uint64_t x = s[i] & kEps, y = s[i] >> 32;
    uint64_t a = x * t.u + y * t.w + (t.neg_a ? 0x3ffffffffull - k : k);
    uint64_t q = x * t.v + y * t.z + (t.neg_q ? 0x1ffffffffull - l : l);
    if (t.neg_a) a = ~a;
    if (t.neg_q) q = ~q;
    const uint32_t u = static_cast<uint32_t>(a), d = static_cast<uint32_t>(q);
    const uint64_t h = (a >> 32) + d + (u >= d), g = (q >> 32) + (h >> 32);
    s[i] = ((h + (h >> 32) - (u - d < g)) << 32) | static_cast<uint32_t>(u - d - g);
  }
}
#endif

} // namespace mom_qpow::amd

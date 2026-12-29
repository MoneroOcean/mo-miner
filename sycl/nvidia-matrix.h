// Copyright GNU GPLv3 (c) 2026 MoneroOcean <support@moneroocean.stream>

#pragma once

// Tensor Core primitives for the AdaptiveCpp CUDA worker, which serves NVIDIA GPUs below SM 8.0.
// Its single-pass build keeps one generic kernel until the JIT selects a device, so each
// primitive emits PTX only for a reflected NVIDIA target that supports it. Callers branch
// uniformly on the matching predicate; an unknown target fails closed to their portable path.
#if defined(MOM_SYCL_ADAPTIVECPP_CUDA)
#include <cstdint>
#ifndef MOM_TEST_NVIDIA_MATRIX_MOCK
#include <sycl/sycl.hpp>
#include <hipSYCL/sycl/jit.hpp>
#endif
#include "nvidia-features.h"

// The SSCP reflection pass resolves this existing runtime field by its query suffix.
extern "C" bool __acpp_sscp_jit_reflect_knows_ptx_version();
extern "C" int __acpp_sscp_jit_reflect_ptx_version();

namespace mom::nvidia {

struct PtxVersion {
  static bool is_known() { return __acpp_sscp_jit_reflect_knows_ptx_version(); }
  static int get() { return __acpp_sscp_jit_reflect_ptx_version(); }
};

// SM of the reflected NVIDIA PTX target when its PTX version is at least `min_ptx`, else 0.
inline int ptx_target_sm(const int min_ptx) {
  __acpp_if_target_sscp(namespace jit = sycl::AdaptiveCpp_jit; namespace query = jit::reflection_query;
                        if (jit::knows<query::compiler_backend>() &&
                            jit::reflect<query::compiler_backend>() == jit::compiler_backend::ptx &&
                            jit::knows<query::target_vendor_id>() &&
                            jit::reflect<query::target_vendor_id>() == jit::vendor_id::nvidia &&
                            jit::knows<query::target_arch>() && jit::knows<PtxVersion>() &&
                            jit::reflect<PtxVersion>() >= min_ptx) return jit::reflect<query::target_arch>();) return 0;
}

// SM 7.0+ FP16 WMMA (PTX 6.0), SM 7.0+ FP16 mma.m8n8k4 (PTX 6.4) and SM 7.5+ int8 WMMA (PTX 6.3). The JIT emits
// the lowest PTX version its target accepts (6.4 on Volta, 6.3 on Turing), so newer MMA forms are unavailable.
inline bool wmma_f16_target() { return has_f16_mma_8x8x4(ptx_target_sm(60)); }
inline bool mma_f16_k4_target() { return has_f16_mma_8x8x4(ptx_target_sm(64)); }
inline bool wmma_s8_target() { return has_int8_mma(ptx_target_sm(63)); }

// Four packed signed int8 as two exact f16x2 words, element 0 in the low half of `low`. Each
// biased byte becomes the mantissa of 1024 + (x + 128); subtracting 1152 leaves x exactly. Two
// byte permutes and two packed subtracts replace four quarter-rate integer conversions.
[[gnu::always_inline]] inline void s8x4_to_f16x2(const uint32_t word, uint32_t& low, uint32_t& high) {
  __acpp_if_target_sscp(if (wmma_f16_target()) {
    asm("%{ .reg .b32 bias, l, h;\n"
        "mov.b32 bias, 0x64806480;\n"
        "prmt.b32 l, %2, 0x64646464, 0x4140;\n"
        "prmt.b32 h, %2, 0x64646464, 0x4342;\n"
        "sub.rn.f16x2 %0, l, bias;\n"
        "sub.rn.f16x2 %1, h, bias; %}\n"
        : "=r"(low), "=r"(high)
        : "r"(word ^ 0x80808080u));
    return;
  }) const auto half_bits = [](const uint32_t byte) {
    return static_cast<uint32_t>(
        sycl::bit_cast<uint16_t>(static_cast<sycl::half>(static_cast<int>(static_cast<int8_t>(byte)))));
  };
  low = half_bits(word) | half_bits(word >> 8) << 16;
  high = half_bits(word >> 16) | half_bits(word >> 24) << 16;
}

// Four unsigned bytes u as two f16x2 words of the exact FP16 subnormals u * 2^-24 (bit pattern u), element 0 in the
// low half of `low`: one byte permute against zero per word. Volta's Tensor Cores take subnormal inputs and multiply
// them exactly (Fasi, Higham, Mikaitis and Pranesh 2021; confirmed by the PearlHash vectors on a Tesla V100).
[[gnu::always_inline]] inline void u8x4_to_f16x2_subnormal(const uint32_t word, uint32_t& low, uint32_t& high) {
  __acpp_if_target_sscp(if (wmma_f16_target()) {
    asm("prmt.b32 %0, %2, 0, 0x4140;\n"
        "prmt.b32 %1, %2, 0, 0x4342;\n"
        : "=r"(low), "=r"(high)
        : "r"(word));
    return;
  }) low = (word & 0xFFu) | (word & 0xFF00u) << 8;
  high = (word >> 16 & 0xFFu) | (word >> 8 & 0xFF0000u);
}

// m16n16k16 WMMA fragments. Loads read one 16x16 shared tile (leading dimension 16, 32-byte
// aligned): A row-major, B column-major. FP16 A/B fragments take eight registers, int8 ones two;
// accumulators take eight FP32 or s32 registers held as bits. Separate loads let a warp reuse one
// A fragment across a row of B fragments. The clobber orders each load after the shared stores.
#define MOM_NVIDIA_WMMA_LOAD(INSTRUCTION, ...)                                                 \
  asm volatile("%{ .reg .u64 p; .reg .u32 s;\n"                                                \
               "cvta.to.shared.u64 p,%[tile]; cvt.u32.u64 s,p;\n" INSTRUCTION " [s], 16; %}\n" \
               : __VA_ARGS__                                                                   \
               : [tile] "l"(reinterpret_cast<uintptr_t>(tile))                                 \
               : "memory")
#define MOM_NVIDIA_WMMA_F16_FRAGMENT                                                                                \
  "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]), "=r"(fragment[3]), "=r"(fragment[4]), "=r"(fragment[5]), \
      "=r"(fragment[6]), "=r"(fragment[7])
template <bool BOperand>
[[gnu::always_inline]] inline void wmma_load_f16(uint32_t fragment[8], const uint32_t* const tile) {
  __acpp_if_target_sscp(if (wmma_f16_target()) {
    // PTX before 6.3 implies alignment; later versions require the explicit modifier.
    const bool aligned = sycl::AdaptiveCpp_jit::reflect<PtxVersion>() >= 63;
    if (BOperand && aligned)
      MOM_NVIDIA_WMMA_LOAD("wmma.load.b.sync.aligned.m16n16k16.col.shared.f16 "
                           "%{%0,%1,%2,%3,%4,%5,%6,%7%},",
                           MOM_NVIDIA_WMMA_F16_FRAGMENT);
    else if (BOperand)
      MOM_NVIDIA_WMMA_LOAD("wmma.load.b.sync.m16n16k16.col.shared.f16 "
                           "%{%0,%1,%2,%3,%4,%5,%6,%7%},",
                           MOM_NVIDIA_WMMA_F16_FRAGMENT);
    else if (aligned)
      MOM_NVIDIA_WMMA_LOAD("wmma.load.a.sync.aligned.m16n16k16.row.shared.f16 "
                           "%{%0,%1,%2,%3,%4,%5,%6,%7%},",
                           MOM_NVIDIA_WMMA_F16_FRAGMENT);
    else
      MOM_NVIDIA_WMMA_LOAD("wmma.load.a.sync.m16n16k16.row.shared.f16 "
                           "%{%0,%1,%2,%3,%4,%5,%6,%7%},",
                           MOM_NVIDIA_WMMA_F16_FRAGMENT);
  })
}
template <bool BOperand>
[[gnu::always_inline]] inline void wmma_load_s8(uint32_t fragment[2], const uint32_t* const tile) {
  __acpp_if_target_sscp(if (wmma_s8_target()) {
    if (BOperand)
      MOM_NVIDIA_WMMA_LOAD("wmma.load.b.sync.aligned.m16n16k16.col.shared.s8 %{%0,%1%},", "=r"(fragment[0]),
                           "=r"(fragment[1]));
    else
      MOM_NVIDIA_WMMA_LOAD("wmma.load.a.sync.aligned.m16n16k16.row.shared.s8 %{%0,%1%},", "=r"(fragment[0]),
                           "=r"(fragment[1]));
  })
}
#undef MOM_NVIDIA_WMMA_F16_FRAGMENT
#undef MOM_NVIDIA_WMMA_LOAD

#define MOM_NVIDIA_WMMA_ACCUMULATOR \
  "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
// D += A * B with FP32 accumulation; exact for FP16 integer products while |D| stays below 2^24.
[[gnu::always_inline]] inline void wmma_mma_f16(uint32_t d[8], const uint32_t a[8], const uint32_t b[8]) {
#define MOM_NVIDIA_WMMA_MMA(SUFFIX)                                                                                   \
  asm("wmma.mma.sync" SUFFIX ".m16n16k16.row.col.f32.f32 %{%0,%1,%2,%3,%4,%5,%6,%7%}, "                               \
      "%{%8,%9,%10,%11,%12,%13,%14,%15%}, %{%16,%17,%18,%19,%20,%21,%22,%23%}, "                                      \
      "%{%0,%1,%2,%3,%4,%5,%6,%7%};\n"                                                                                \
      : MOM_NVIDIA_WMMA_ACCUMULATOR                                                                                   \
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]), "r"(b[0]), "r"(b[1]), \
        "r"(b[2]), "r"(b[3]), "r"(b[4]), "r"(b[5]), "r"(b[6]), "r"(b[7]))
  __acpp_if_target_sscp(if (wmma_f16_target()) {
    if (sycl::AdaptiveCpp_jit::reflect<PtxVersion>() >= 63) {
      MOM_NVIDIA_WMMA_MMA(".aligned");
    } else {
      MOM_NVIDIA_WMMA_MMA("");
    }
  })
#undef MOM_NVIDIA_WMMA_MMA
}

// One k4 set of wmma_mma_f16: on sm_70 a WMMA is exactly four of these over register pairs 2q, 2q + 1 of its
// fragments (the same HMMA.884 instructions, accumulator layout and summation order). ptxas waits on the scoreboard
// before every set of a WMMA, which makes each tile a chain of dependent sets; as separate instructions a warp can
// issue one set of every tile before the next set of any.
[[gnu::always_inline]] inline void mma_m8n8k4_f16(uint32_t d[8], const uint32_t a0, const uint32_t a1,
                                                  const uint32_t b0, const uint32_t b1) {
  __acpp_if_target_sscp(
      if (mma_f16_k4_target()) asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 %{%0,%1,%2,%3,%4,%5,%6,%7%}, "
                                  "%{%8,%9%}, %{%10,%11%}, %{%0,%1,%2,%3,%4,%5,%6,%7%};\n"
                                  : MOM_NVIDIA_WMMA_ACCUMULATOR
                                  : "r"(a0), "r"(a1), "r"(b0), "r"(b1));)
}

// D += A * B with s32 accumulation (exact while |D| stays below 2^31).
[[gnu::always_inline]] inline void wmma_mma_s8(uint32_t d[8], const uint32_t a[2], const uint32_t b[2]) {
  __acpp_if_target_sscp(
      if (wmma_s8_target()) asm(
          "wmma.mma.sync.aligned.m16n16k16.row.col.s32.s8.s8.s32 %{%0,%1,%2,%3,%4,%5,%6,%7%}, "
          "%{%8,%9%}, %{%10,%11%}, %{%0,%1,%2,%3,%4,%5,%6,%7%};\n" : MOM_NVIDIA_WMMA_ACCUMULATOR : "r"(a[0]),
          "r"(a[1]), "r"(b[0]), "r"(b[1]));)
}
#undef MOM_NVIDIA_WMMA_ACCUMULATOR

// One warp's R x C grid of 16x16 tiles over one 16-deep step. Each A and B fragment is loaded once
// from its shared tile: int8 when `s8` (Turing and newer), FP16 otherwise.
// Fragments must stay in registers: an out-of-line call would move them to local memory.
template <int R, int C>
[[gnu::always_inline]] inline void wmma_grid(const bool s8, uint32_t (&d)[R][C][8], const uint32_t* const (&a_tiles)[R],
                                             const uint32_t* const (&b_tiles)[C]) {
  uint32_t a[R][8], b[C][8];
  for (int i = 0; i < R; ++i) {
    if (s8) wmma_load_s8<false>(a[i], a_tiles[i]);
    else wmma_load_f16<false>(a[i], a_tiles[i]);
  }
  for (int j = 0; j < C; ++j) {
    if (s8) wmma_load_s8<true>(b[j], b_tiles[j]);
    else wmma_load_f16<true>(b[j], b_tiles[j]);
  }
  for (int i = 0; i < R; ++i)
    for (int j = 0; j < C; ++j) {
      if (s8) wmma_mma_s8(d[i][j], a[i], b[j]);
      else wmma_mma_f16(d[i][j], a[i], b[j]);
    }
}

// Store one tile's eight 32-bit fragment registers row-major (leading dimension `ld` elements).
// An FP32 fragment store moves the register bits unchanged, so they may hold integers.
[[gnu::always_inline]] inline void wmma_store_m16n16k16_f32(int32_t* const destination, const uint32_t d[8],
                                                            const unsigned ld) {
#define MOM_NVIDIA_WMMA_STORE(SUFFIX)                                                                           \
  asm volatile("wmma.store.d.sync" SUFFIX ".m16n16k16.row.f32 [%0], "                                           \
               "%{%1,%2,%3,%4,%5,%6,%7,%8%}, %9;\n"                                                             \
               :                                                                                                \
               : "l"(destination), "r"(d[0]), "r"(d[1]), "r"(d[2]), "r"(d[3]), "r"(d[4]), "r"(d[5]), "r"(d[6]), \
                 "r"(d[7]), "r"(ld)                                                                             \
               : "memory");
  __acpp_if_target_sscp(if (wmma_f16_target()) {
    if (sycl::AdaptiveCpp_jit::reflect<PtxVersion>() >= 63) {
      MOM_NVIDIA_WMMA_STORE(".aligned");
    } else {
      MOM_NVIDIA_WMMA_STORE("");
    }
  })
#undef MOM_NVIDIA_WMMA_STORE
}

} // namespace mom::nvidia
#endif

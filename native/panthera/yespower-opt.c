/*-
 * Copyright 2009 Colin Percival
 * Copyright 2012-2019 Alexander Peslyak
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 *
 * This file was originally written by Colin Percival as part of the Tarsnap
 * online backup system.
 *
 * Trimmed to yespower 1.0 (x86-64 SSE2) for Panthera.
 */

/*
 * MoneroOcean's Panthera hash vectors are built with the SSE2 yespower path.
 * mom's native build uses global CPU flags, so keep this file on the same
 * consensus path even when the rest of the miner is compiled with AVX enabled.
 */
#if defined(__AVX__) && !defined(_MSC_VER)
#undef __AVX__
#endif
#if defined(__XOP__) && !defined(_MSC_VER)
#undef __XOP__
#endif

#include <emmintrin.h>

#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "yespower.h"

#include "yespower-platform.c"

extern void panthera_sha256_buf(const void*, size_t, uint8_t[32]);
extern void panthera_hmac_sha256_buf(const void*, size_t, const void*, size_t, uint8_t[32]);
extern void panthera_pbkdf2_sha256(const uint8_t*, size_t, const uint8_t*, size_t, uint64_t, uint8_t*, size_t);

#if defined(_MSC_VER)
#define __thread __declspec(thread)
#endif

typedef union {
  uint32_t w[16];
  __m128i q[4];
} salsa20_blk_t;

/* The SSE2 layout permutes word i to 5*i modulo 16. Only the edges of
 * smix cross the byte boundary. Use memcpy so the caller need not alias
 * an aligned SIMD block. */
static inline void shuffle(const uint8_t* bytes, salsa20_blk_t* block) {
  salsa20_blk_t input;
  memcpy(&input, bytes, sizeof(input));
  for (unsigned i = 0; i < 16; ++i) block->w[i] = input.w[(5 * i) % 16];
}

static inline void unshuffle(const salsa20_blk_t* block, uint8_t* bytes) {
  salsa20_blk_t output;
  for (unsigned i = 0; i < 16; ++i) output.w[(5 * i) % 16] = block->w[i];
  memcpy(bytes, &output, sizeof(output));
}

static inline void xor_block(salsa20_blk_t* x, const salsa20_blk_t* input) {
  for (unsigned i = 0; i < 4; ++i) x->q[i] = _mm_xor_si128(x->q[i], input->q[i]);
}

#define ARX(out, in1, in2, s)                              \
  {                                                        \
    __m128i tmp = _mm_add_epi32(in1, in2);                 \
    out = _mm_xor_si128(out, _mm_slli_epi32(tmp, s));      \
    out = _mm_xor_si128(out, _mm_srli_epi32(tmp, 32 - s)); \
  }

static inline void salsa20(salsa20_blk_t* x) {
  __m128i X0 = x->q[0], X1 = x->q[1], X2 = x->q[2], X3 = x->q[3];
  ARX(X1, X0, X3, 7)
  ARX(X2, X1, X0, 9)
  ARX(X3, X2, X1, 13)
  ARX(X0, X3, X2, 18)
  X1 = _mm_shuffle_epi32(X1, 0x93);
  X2 = _mm_shuffle_epi32(X2, 0x4E);
  X3 = _mm_shuffle_epi32(X3, 0x39);
  ARX(X3, X0, X1, 7)
  ARX(X2, X3, X0, 9)
  ARX(X1, X2, X3, 13)
  ARX(X0, X1, X2, 18)
  X1 = _mm_shuffle_epi32(X1, 0x39);
  X2 = _mm_shuffle_epi32(X2, 0x4E);
  X3 = _mm_shuffle_epi32(X3, 0x93);
  x->q[0] = _mm_add_epi32(x->q[0], X0);
  x->q[1] = _mm_add_epi32(x->q[1], X1);
  x->q[2] = _mm_add_epi32(x->q[2], X2);
  x->q[3] = _mm_add_epi32(x->q[3], X3);
}

enum { SboxBytes = (1 << 11) * 16, SboxMask = SboxBytes - 16 };
#define Smask2 (((uint64_t)SboxMask << 32) | SboxMask)

typedef struct {
  uint8_t *S0, *S1, *S2;
  size_t w;
} pwxform_ctx_t;

#define HI32(X) _mm_shuffle_epi32((X), _MM_SHUFFLE(2, 3, 0, 1))

#if defined(__x86_64__) && defined(__GNUC__) && !defined(_MSC_VER)
#define MAYBE_MEMORY_BARRIER __asm__("" : : : "memory");
#define PWXFORM_SIMD(X)                     \
  {                                         \
    __m128i H;                              \
    __asm__("movd %0, %%rax\n\t"            \
            "pshufd $0xb1, %0, %1\n\t"      \
            "andq %2, %%rax\n\t"            \
            "pmuludq %1, %0\n\t"            \
            "movl %%eax, %%ecx\n\t"         \
            "shrq $0x20, %%rax\n\t"         \
            "paddq (%3,%%rcx), %0\n\t"      \
            "pxor (%4,%%rax), %0\n\t"       \
            : "+x"(X), "=x"(H)              \
            : "d"(Smask2), "S"(S0), "D"(S1) \
            : "cc", "ax", "cx");            \
  }
#else
#define MAYBE_MEMORY_BARRIER /* empty */
#define PWXFORM_SIMD(X)                                   \
  {                                                       \
    uint64_t x = (uint64_t)_mm_cvtsi128_si64(X) & Smask2; \
    uint32_t lo = (uint32_t)x;                            \
    uint32_t hi = (uint32_t)(x >> 32);                    \
    X = _mm_mul_epu32(HI32(X), X);                        \
    X = _mm_add_epi64(X, *(__m128i*)(S0 + lo));           \
    X = _mm_xor_si128(X, *(__m128i*)(S1 + hi));           \
  }
#endif

#define PWXFORM_SIMD_WRITE(X, Sw) \
  PWXFORM_SIMD(X)                 \
  MAYBE_MEMORY_BARRIER            \
  *(__m128i*)(Sw + w) = X;        \
  MAYBE_MEMORY_BARRIER

/* Each round writes the first two lanes. Only the first round writes
 * the other pair. Leave the assembly's load/store barriers in place. */
static inline void pwxform(salsa20_blk_t* block, pwxform_ctx_t* ctx) {
  uint8_t* S0 = ctx->S0;
  uint8_t* S1 = ctx->S1;
  size_t w = ctx->w;
  __m128i X0 = block->q[0], X1 = block->q[1], X2 = block->q[2], X3 = block->q[3];
  for (unsigned round = 0; round < 3; ++round) {
    PWXFORM_SIMD_WRITE(X0, S0)
    PWXFORM_SIMD_WRITE(X1, S1)
    w += 16;
    if (!round) {
      PWXFORM_SIMD_WRITE(X2, S0)
      PWXFORM_SIMD_WRITE(X3, S1)
      w += 16;
    } else {
      PWXFORM_SIMD(X2)
      PWXFORM_SIMD(X3)
    }
  }
  ctx->w = w & SboxMask;
  ctx->S0 = ctx->S2;
  ctx->S1 = S0;
  ctx->S2 = S1;
  block->q[0] = X0;
  block->q[1] = X1;
  block->q[2] = X2;
  block->q[3] = X3;
}

/* With no context we are expanding the S-box, using Salsa on both blocks.
 * The read/write pass saves the combined input in V and overwrites input
 * in place. Read the last block first, before either array can change. */
static inline uint32_t blockmix(const salsa20_blk_t* input, salsa20_blk_t* indexed, salsa20_blk_t* output, size_t count,
                                pwxform_ctx_t* ctx, int save) {
  salsa20_blk_t x = input[count - 1];
  if (indexed) {
    for (size_t i = 0; i < count; ++i) _mm_prefetch((const char*)&indexed[i], _MM_HINT_T0);
    xor_block(&x, &indexed[count - 1]);
  }
  for (size_t i = 0; i < count; ++i) {
    salsa20_blk_t value = input[i];
    if (indexed) xor_block(&value, &indexed[i]);
    if (save) indexed[i] = value;
    xor_block(&x, &value);
    if (ctx) pwxform(&x, ctx);
    if (!ctx || i + 1 == count) salsa20(&x);
    output[i] = x;
  }
  return x.w[0];
}

/* Expand two input blocks into N rows of width 2*r. Each doubling
 * selects from the preceding n rows, sliding forward one row per step.
 * The S-box has a partial final doubling. Row N belongs in scratch. */
static void smix1(salsa20_blk_t* scratch, size_t r, uint32_t N, salsa20_blk_t* V, pwxform_ctx_t* ctx) {
  const size_t width = 2 * r;
  memcpy(V, scratch, 2 * sizeof(*V));
  for (size_t i = 2; i < width; i += 2) blockmix(V + i - 2, NULL, V + i, 2, ctx, 0);

  blockmix(V, NULL, V + width, width, ctx, 0);
  salsa20_blk_t* row = V + 2 * width;
  uint32_t j = blockmix(V + width, NULL, row, width, ctx, 0);
  for (uint32_t n = 2; n < N; n <<= 1) {
    const uint32_t steps = n < N - n ? n : N - n;
    for (uint32_t i = 0; i < steps; ++i) {
      salsa20_blk_t* next = n + i + 1 == N ? scratch : row + width;
      j = blockmix(row, V + ((j & (n - 1)) + i) * width, next, width, ctx, 0);
      row = next;
    }
  }
}

static void smix(uint8_t* B, size_t r, uint32_t N, salsa20_blk_t* V, salsa20_blk_t* XY, pwxform_ctx_t* ctx) {
  const size_t width = 2 * r;
  for (unsigned i = 0; i < 2; ++i) shuffle(B + i * 64, XY + i);
  smix1(XY, 1, 3 * SboxBytes / 128, (salsa20_blk_t*)ctx->S0, NULL);
  smix1(XY, r, N, V, ctx);

  /* One third of N, rounded up to an even number of read/write steps. */
  const uint32_t steps = ((N + 2) / 3 + 1) & ~1u;
  uint32_t j = XY[width - 1].w[0];
  for (uint32_t i = 0; i < steps; ++i) j = blockmix(XY, V + (j & (N - 1)) * width, XY, width, ctx, 1);
  for (size_t i = 0; i < width; ++i) unshuffle(XY + i, B + i * 64);
}

static int fail_hash(yespower_binary_t* dst) {
  memset(dst, 0xff, sizeof(*dst));
  return -1;
}

int yespower(yespower_local_t* local, const uint8_t* src, size_t srclen, const yespower_params_t* params,
             yespower_binary_t* dst) {
  const uint32_t N = params->N, r = params->r;
  if (params->version != YESPOWER_1_0 || N < 1024 || N > 512 * 1024 || r < 8 || r > 32 || (N & (N - 1)) != 0 ||
      (!params->pers && params->perslen)) {
    errno = EINVAL;
    return fail_hash(dst);
  }

  /* B holds one row, V holds N rows, and XY follows V with 64 bytes of padding. */
  const size_t B_size = (size_t)128 * r;
  const size_t need = B_size * (N + 2) + 64 + 3 * SboxBytes;
  if (local->aligned_size < need && (free_region(local) || !alloc_region(local, need))) return fail_hash(dst);
  uint8_t* B = (uint8_t*)local->aligned;
  salsa20_blk_t* V = (salsa20_blk_t*)(B + B_size);
  salsa20_blk_t* XY = V + (size_t)N * 2 * r;
  uint8_t* S = B + need - 3 * SboxBytes;
  pwxform_ctx_t ctx = {S, S + SboxBytes, S + 2 * SboxBytes, 0};

  uint8_t sha256[32];
  panthera_sha256_buf(src, srclen, sha256);
  panthera_pbkdf2_sha256(sha256, sizeof(sha256), params->pers ? params->pers : src, params->perslen, 1, B, 128);
  memcpy(sha256, B, sizeof(sha256));
  smix(B, r, N, V, XY, &ctx);
  panthera_hmac_sha256_buf(B + B_size - 64, 64, sha256, sizeof(sha256), (uint8_t*)dst);

  return 0;
}

int yespower_tls(const uint8_t* src, size_t srclen, const yespower_params_t* params, yespower_binary_t* dst) {
  /* Static thread-local storage already starts as an empty region. */
  static __thread yespower_local_t local;
  return yespower(&local, src, srclen, params, dst);
}

int yespower_init_local(yespower_local_t* local) {
  init_region(local);
  return 0;
}

int yespower_free_local(yespower_local_t* local) { return free_region(local); }

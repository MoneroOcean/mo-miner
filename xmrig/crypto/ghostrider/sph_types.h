/* $Id: sph_types.h 260 2011-07-21 01:02:38Z tp $ */
/*
 * Basic type definitions and endian helpers for x86-64 little-endian (MoM).
 *
 * ==========================(LICENSE BEGIN)============================
 *
 * Copyright (c) 2007-2010  Projet RNRT SAPHIR
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * ===========================(LICENSE END)=============================
 *
 * @file     sph_types.h
 * @author   Thomas Pornin <thomas.pornin@cryptolog.com>
 */

#ifndef SPH_TYPES_H__
#define SPH_TYPES_H__

#include <limits.h>
#include <stdint.h>
#include <string.h>

#if CHAR_BIT != 8
#error This code requires 8-bit bytes
#endif

#if defined(_MSC_VER)
#include <stdlib.h>
#endif

typedef uint32_t sph_u32;
typedef int32_t sph_s32;
typedef uint64_t sph_u64;
typedef int64_t sph_s64;

#define SPH_C32(x)        ((sph_u32)(x))
#define SPH_C64(x)        ((sph_u64)(x))
#define SPH_64            1
#define SPH_64_TRUE       1

#define SPH_T32(x)        ((sph_u32)(x))
#define SPH_ROTL32(x, n)  SPH_T32(((x) << (n)) | ((x) >> (32 - (n))))
#define SPH_ROTR32(x, n)  SPH_ROTL32(x, (32 - (n)))

#define SPH_T64(x)        ((sph_u64)(x))
#define SPH_ROTL64(x, n)  SPH_T64(((x) << (n)) | ((x) >> (64 - (n))))
#define SPH_ROTR64(x, n)  SPH_ROTL64(x, (64 - (n)))

#if defined(_MSC_VER) && !defined(__cplusplus)
#define SPH_INLINE __inline
#else
#define SPH_INLINE inline
#endif

#define SPH_UNALIGNED      1
#define SPH_LITTLE_ENDIAN  1
#define SPH_BIG_ENDIAN     0
#define SPH_LITTLE_FAST    1
#define SPH_BIG_FAST       0
#define SPH_UPTR           sph_u64

static SPH_INLINE sph_u32 sph_bswap32(sph_u32 x)
{
#if defined(__GNUC__) || defined(__clang__)
	return __builtin_bswap32(x);
#elif defined(_MSC_VER)
	return _byteswap_ulong(x);
#else
	x = SPH_ROTL32(x, 16);
	return ((x & SPH_C32(0xFF00FF00)) >> 8) | ((x & SPH_C32(0x00FF00FF)) << 8);
#endif
}

static SPH_INLINE sph_u64 sph_bswap64(sph_u64 x)
{
#if defined(__GNUC__) || defined(__clang__)
	return __builtin_bswap64(x);
#elif defined(_MSC_VER)
	return _byteswap_uint64(x);
#else
	return ((sph_u64)sph_bswap32((sph_u32)x) << 32) | (sph_u64)sph_bswap32((sph_u32)(x >> 32));
#endif
}

static SPH_INLINE void sph_enc16le(void *dst, unsigned val)
{
	uint16_t v = (uint16_t)val;
	memcpy(dst, &v, sizeof v);
}

static SPH_INLINE void sph_enc32be(void *dst, sph_u32 val)
{
	val = sph_bswap32(val);
	memcpy(dst, &val, sizeof val);
}

static SPH_INLINE void sph_enc32be_aligned(void *dst, sph_u32 val)
{
	sph_enc32be(dst, val);
}

static SPH_INLINE sph_u32 sph_dec32be(const void *src)
{
	sph_u32 v;
	memcpy(&v, src, sizeof v);
	return sph_bswap32(v);
}

static SPH_INLINE sph_u32 sph_dec32be_aligned(const void *src)
{
	return sph_dec32be(src);
}

static SPH_INLINE void sph_enc32le(void *dst, sph_u32 val)
{
	memcpy(dst, &val, sizeof val);
}

static SPH_INLINE void sph_enc32le_aligned(void *dst, sph_u32 val)
{
	sph_enc32le(dst, val);
}

static SPH_INLINE sph_u32 sph_dec32le(const void *src)
{
	sph_u32 v;
	memcpy(&v, src, sizeof v);
	return v;
}

static SPH_INLINE sph_u32 sph_dec32le_aligned(const void *src)
{
	return sph_dec32le(src);
}

static SPH_INLINE void sph_enc64be(void *dst, sph_u64 val)
{
	val = sph_bswap64(val);
	memcpy(dst, &val, sizeof val);
}

static SPH_INLINE void sph_enc64be_aligned(void *dst, sph_u64 val)
{
	sph_enc64be(dst, val);
}

static SPH_INLINE sph_u64 sph_dec64be(const void *src)
{
	sph_u64 v;
	memcpy(&v, src, sizeof v);
	return sph_bswap64(v);
}

static SPH_INLINE sph_u64 sph_dec64be_aligned(const void *src)
{
	return sph_dec64be(src);
}

static SPH_INLINE void sph_enc64le(void *dst, sph_u64 val)
{
	memcpy(dst, &val, sizeof val);
}

static SPH_INLINE void sph_enc64le_aligned(void *dst, sph_u64 val)
{
	sph_enc64le(dst, val);
}

static SPH_INLINE sph_u64 sph_dec64le(const void *src)
{
	sph_u64 v;
	memcpy(&v, src, sizeof v);
	return v;
}

static SPH_INLINE sph_u64 sph_dec64le_aligned(const void *src)
{
	return sph_dec64le(src);
}

#endif

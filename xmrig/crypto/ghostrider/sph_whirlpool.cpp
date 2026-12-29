/* $Id: whirlpool.c 227 2010-06-16 17:28:38Z tp $ */
/*
 * WHIRLPOOL implementation (plain WHIRLPOOL only, compile-time T-tables, MoM).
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
 * @author   Thomas Pornin <thomas.pornin@cryptolog.com>
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "sph_whirlpool.h"

namespace {

constexpr uint8_t SBOX[256] = {
	0x18, 0x23, 0xC6, 0xE8, 0x87, 0xB8, 0x01, 0x4F, 0x36, 0xA6, 0xD2, 0xF5, 0x79, 0x6F, 0x91, 0x52,
	0x60, 0xBC, 0x9B, 0x8E, 0xA3, 0x0C, 0x7B, 0x35, 0x1D, 0xE0, 0xD7, 0xC2, 0x2E, 0x4B, 0xFE, 0x57,
	0x15, 0x77, 0x37, 0xE5, 0x9F, 0xF0, 0x4A, 0xDA, 0x58, 0xC9, 0x29, 0x0A, 0xB1, 0xA0, 0x6B, 0x85,
	0xBD, 0x5D, 0x10, 0xF4, 0xCB, 0x3E, 0x05, 0x67, 0xE4, 0x27, 0x41, 0x8B, 0xA7, 0x7D, 0x95, 0xD8,
	0xFB, 0xEE, 0x7C, 0x66, 0xDD, 0x17, 0x47, 0x9E, 0xCA, 0x2D, 0xBF, 0x07, 0xAD, 0x5A, 0x83, 0x33,
	0x63, 0x02, 0xAA, 0x71, 0xC8, 0x19, 0x49, 0xD9, 0xF2, 0xE3, 0x5B, 0x88, 0x9A, 0x26, 0x32, 0xB0,
	0xE9, 0x0F, 0xD5, 0x80, 0xBE, 0xCD, 0x34, 0x48, 0xFF, 0x7A, 0x90, 0x5F, 0x20, 0x68, 0x1A, 0xAE,
	0xB4, 0x54, 0x93, 0x22, 0x64, 0xF1, 0x73, 0x12, 0x40, 0x08, 0xC3, 0xEC, 0xDB, 0xA1, 0x8D, 0x3D,
	0x97, 0x00, 0xCF, 0x2B, 0x76, 0x82, 0xD6, 0x1B, 0xB5, 0xAF, 0x6A, 0x50, 0x45, 0xF3, 0x30, 0xEF,
	0x3F, 0x55, 0xA2, 0xEA, 0x65, 0xBA, 0x2F, 0xC0, 0xDE, 0x1C, 0xFD, 0x4D, 0x92, 0x75, 0x06, 0x8A,
	0xB2, 0xE6, 0x0E, 0x1F, 0x62, 0xD4, 0xA8, 0x96, 0xF9, 0xC5, 0x25, 0x59, 0x84, 0x72, 0x39, 0x4C,
	0x5E, 0x78, 0x38, 0x8C, 0xD1, 0xA5, 0xE2, 0x61, 0xB3, 0x21, 0x9C, 0x1E, 0x43, 0xC7, 0xFC, 0x04,
	0x51, 0x99, 0x6D, 0x0D, 0xFA, 0xDF, 0x7E, 0x24, 0x3B, 0xAB, 0xCE, 0x11, 0x8F, 0x4E, 0xB7, 0xEB,
	0x3C, 0x81, 0x94, 0xF7, 0xB9, 0x13, 0x2C, 0xD3, 0xE7, 0x6E, 0xC4, 0x03, 0x56, 0x44, 0x7F, 0xA9,
	0x2A, 0xBB, 0xC1, 0x53, 0xDC, 0x0B, 0x9D, 0x6C, 0x31, 0x74, 0xF6, 0x46, 0xAC, 0x89, 0x14, 0xE1,
	0x16, 0x3A, 0x69, 0x09, 0x70, 0xB6, 0xD0, 0xED, 0xCC, 0x42, 0x98, 0xA4, 0x28, 0x5C, 0xF8, 0x86,
};

constexpr uint8_t xtime(uint8_t a)
{
	return static_cast<uint8_t>((a << 1) ^ ((a & 0x80) ? 0x1D : 0)); // GF(2^8) mod 0x11D
}

struct WhirlpoolTables {
	sph_u64 T[8][256];
	sph_u64 RC[10];
};

constexpr WhirlpoolTables build_whirlpool_tables()
{
	WhirlpoolTables tbl{};
	for (int x = 0; x < 256; x++) {
		const uint8_t s1 = SBOX[x];
		const uint8_t s2 = xtime(s1);
		const uint8_t s4 = xtime(s2);
		const uint8_t s5 = static_cast<uint8_t>(s4 ^ s1);
		const uint8_t s8 = xtime(s4);
		const uint8_t s9 = static_cast<uint8_t>(s8 ^ s1);
		// MDS row [1, 1, 4, 1, 8, 5, 2, 9] in little-endian byte order.
		const sph_u64 v0 =
			(static_cast<sph_u64>(s1) <<  0) | (static_cast<sph_u64>(s1) <<  8) |
			(static_cast<sph_u64>(s4) << 16) | (static_cast<sph_u64>(s1) << 24) |
			(static_cast<sph_u64>(s8) << 32) | (static_cast<sph_u64>(s5) << 40) |
			(static_cast<sph_u64>(s2) << 48) | (static_cast<sph_u64>(s9) << 56);
		tbl.T[0][x] = v0;
		for (int k = 1; k < 8; k++) {
			tbl.T[k][x] = SPH_ROTL64(v0, 8 * k);
		}
	}
	for (int r = 0; r < 10; r++) {
		sph_u64 rc = 0;
		for (int j = 0; j < 8; j++) {
			rc |= static_cast<sph_u64>(SBOX[8 * r + j]) << (8 * j);
		}
		tbl.RC[r] = rc;
	}
	return tbl;
}

// Built at compile time into read-only data: zero startup work, zero synchronization.
constexpr WhirlpoolTables WT = build_whirlpool_tables();

static_assert(WT.T[0][0] == 0xD83078C018601818ULL);
static_assert(WT.T[7][255] == 0x86C211A444862286ULL);
static_assert(WT.RC[9] == 0x33835AAD07BF2DCAULL);

} // namespace

#define DECL8(z)   sph_u64 z ## 0, z ## 1, z ## 2, z ## 3, \
                   z ## 4, z ## 5, z ## 6, z ## 7

#define READ_DATA_W(x)    do { n ## x = sph_dec64le_aligned((const unsigned char *)src + 8 * (x)); } while (0)
#define READ_STATE_W(x)   do { h ## x = state[x]; } while (0)
#define ROUND0_W(x)       do { n ## x ^= h ## x; } while (0)
#define UPDATE_STATE_W(x) do { state[x] ^= n ## x ^ sph_dec64le_aligned((const unsigned char *)src + 8 * (x)); } while (0)

#define MUL8(FUN)   do { FUN(0); FUN(1); FUN(2); FUN(3); FUN(4); FUN(5); FUN(6); FUN(7); } while (0)

#define BYTE(x, n)  ((unsigned)((x) >> (8 * (n))) & 0xFF)

#define ROUND_ELT(in, i0, i1, i2, i3, i4, i5, i6, i7) \
	(WT.T[0][BYTE(in ## i0, 0)] \
	^ WT.T[1][BYTE(in ## i1, 1)] \
	^ WT.T[2][BYTE(in ## i2, 2)] \
	^ WT.T[3][BYTE(in ## i3, 3)] \
	^ WT.T[4][BYTE(in ## i4, 4)] \
	^ WT.T[5][BYTE(in ## i5, 5)] \
	^ WT.T[6][BYTE(in ## i6, 6)] \
	^ WT.T[7][BYTE(in ## i7, 7)])

#define ROUND(in, out, c0, c1, c2, c3, c4, c5, c6, c7)   do { \
		out ## 0 = ROUND_ELT(in, 0, 7, 6, 5, 4, 3, 2, 1) ^ (c0); \
		out ## 1 = ROUND_ELT(in, 1, 0, 7, 6, 5, 4, 3, 2) ^ (c1); \
		out ## 2 = ROUND_ELT(in, 2, 1, 0, 7, 6, 5, 4, 3) ^ (c2); \
		out ## 3 = ROUND_ELT(in, 3, 2, 1, 0, 7, 6, 5, 4) ^ (c3); \
		out ## 4 = ROUND_ELT(in, 4, 3, 2, 1, 0, 7, 6, 5) ^ (c4); \
		out ## 5 = ROUND_ELT(in, 5, 4, 3, 2, 1, 0, 7, 6) ^ (c5); \
		out ## 6 = ROUND_ELT(in, 6, 5, 4, 3, 2, 1, 0, 7) ^ (c6); \
		out ## 7 = ROUND_ELT(in, 7, 6, 5, 4, 3, 2, 1, 0) ^ (c7); \
	} while (0)

#define TRANSFER(dst, src)   do { \
		dst ## 0 = src ## 0; dst ## 1 = src ## 1; dst ## 2 = src ## 2; dst ## 3 = src ## 3; \
		dst ## 4 = src ## 4; dst ## 5 = src ## 5; dst ## 6 = src ## 6; dst ## 7 = src ## 7; \
	} while (0)

static void
whirlpool_round(const void * __restrict src, sph_u64 * __restrict state)
{
	DECL8(n);
	DECL8(h);

	MUL8(READ_DATA_W);
	MUL8(READ_STATE_W);
	MUL8(ROUND0_W);
	for (int r = 0; r < 10; r++) {
		DECL8(tmp);

		ROUND(h, tmp, WT.RC[r], 0, 0, 0, 0, 0, 0, 0);
		TRANSFER(h, tmp);
		ROUND(n, tmp, h0, h1, h2, h3, h4, h5, h6, h7);
		TRANSFER(n, tmp);
	}
	MUL8(UPDATE_STATE_W);
}

static void
whirlpool_short(sph_whirlpool_context *sc, const void *data, size_t len)
{
	size_t current = (unsigned)sc->count & 63U;
	while (len > 0) {
		size_t clen = 64U - current;
		if (clen > len) clen = len;
		memcpy(sc->buf + current, data, clen);
		data = (const unsigned char *)data + clen;
		current += clen;
		len -= clen;
		if (current == 64U) {
			whirlpool_round(sc->buf, sc->state);
			current = 0;
		}
		sc->count += clen;
	}
}

extern "C" {

void
sph_whirlpool_init(void *cc)
{
	auto *sc = static_cast<sph_whirlpool_context *>(cc);
	memset(sc->state, 0, sizeof sc->state);
	sc->count = 0;
}

void
sph_whirlpool(void *cc, const void *data, size_t len)
{
	auto *sc = static_cast<sph_whirlpool_context *>(cc);
	if (len < 128U) {
		whirlpool_short(sc, data, len);
		return;
	}
	unsigned current = (unsigned)sc->count & 63U;
	if (current > 0) {
		unsigned t = 64U - current;
		whirlpool_short(sc, data, t);
		data = (const unsigned char *)data + t;
		len -= t;
	}
	size_t orig_len = len;
	while (len >= 64U) {
		whirlpool_round(data, sc->state);
		len -= 64U;
		data = (const unsigned char *)data + 64U;
	}
	if (len > 0) {
		memcpy(sc->buf, data, len);
	}
	sc->count += (sph_u64)orig_len;
}

void
sph_whirlpool_close(void *cc, void *dst)
{
	auto *sc = static_cast<sph_whirlpool_context *>(cc);
	unsigned current = (unsigned)sc->count & 63U;
	sc->buf[current++] = 0x80;
	if (current > 32U) {
		memset(sc->buf + current, 0, 64U - current);
		whirlpool_round(sc->buf, sc->state);
		memset(sc->buf, 0, 32U);
	} else {
		memset(sc->buf + current, 0, 32U - current);
	}
	memset(sc->buf + 32U, 0, 16U);
	sph_enc64be_aligned(sc->buf + 48U, sc->count >> 61);
	sph_enc64be_aligned(sc->buf + 56U, sc->count << 3);
	whirlpool_round(sc->buf, sc->state);
	for (int i = 0; i < 8; i++) {
		sph_enc64le((unsigned char *)dst + 8 * i, sc->state[i]);
	}
}

} // extern "C"

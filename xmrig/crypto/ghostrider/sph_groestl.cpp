/* $Id: groestl.c 260 2011-07-21 01:02:38Z tp $ */
/*
 * Groestl-512 implementation (64-bit LE, compile-time T-tables, MoM).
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

#include "sph_groestl.h"

namespace {

constexpr uint8_t xtime(uint8_t a)
{
	return static_cast<uint8_t>((a << 1) ^ ((a & 0x80) ? 0x1B : 0)); // GF(2^8) mod 0x11B
}

struct GroestlTables {
	sph_u64 T[8][256];
};

constexpr GroestlTables build_groestl_tables()
{
	// Generator 3 spans GF(2^8)* mod 0x11B; build exp/log once so inversion is O(1).
	uint8_t exp_tbl[256]{}, log_tbl[256]{};
	uint8_t p = 1;
	for (int i = 0; i < 255; i++) {
		exp_tbl[i] = p;
		log_tbl[p] = static_cast<uint8_t>(i);
		p = static_cast<uint8_t>(p ^ xtime(p));
	}
	exp_tbl[255] = 1; // inv(1) = exp[255 - log[1]] = exp[255] = 1

	GroestlTables tbl{};
	for (int x = 0; x < 256; x++) {
		const uint8_t inv = (x == 0) ? 0 : exp_tbl[255 - log_tbl[x]];
		auto rotl8 = [](uint8_t v, int n) -> uint8_t {
			return static_cast<uint8_t>((v << n) | (v >> (8 - n)));
		};
		const uint8_t s1 = static_cast<uint8_t>(inv ^ rotl8(inv, 1) ^ rotl8(inv, 2) ^ rotl8(inv, 3) ^ rotl8(inv, 4) ^ 0x63);
		const uint8_t s2 = xtime(s1);
		const uint8_t s3 = static_cast<uint8_t>(s2 ^ s1);
		const uint8_t s4 = xtime(s2);
		const uint8_t s5 = static_cast<uint8_t>(s4 ^ s1);
		const uint8_t s7 = static_cast<uint8_t>(s4 ^ s3);
		// MDS column [2, 7, 5, 3, 5, 4, 3, 2], C64e byte-swapped to LE.
		const sph_u64 v0 =
			(static_cast<sph_u64>(s2) <<  0) | (static_cast<sph_u64>(s7) <<  8) |
			(static_cast<sph_u64>(s5) << 16) | (static_cast<sph_u64>(s3) << 24) |
			(static_cast<sph_u64>(s5) << 32) | (static_cast<sph_u64>(s4) << 40) |
			(static_cast<sph_u64>(s3) << 48) | (static_cast<sph_u64>(s2) << 56);
		tbl.T[0][x] = v0;
		for (int k = 1; k < 8; k++) {
			tbl.T[k][x] = SPH_ROTL64(v0, 8 * k);
		}
	}
	return tbl;
}

// Built at compile time into read-only data: zero startup work, zero synchronization.
constexpr GroestlTables GT = build_groestl_tables();

static_assert(GT.T[0][0] == 0xC6A597F4A5F432C6ULL);
static_assert(GT.T[7][255] == 0x2C2C3A584E3A4E62ULL);

} // namespace

#define B64_0(x)    ((x) & 0xFF)
#define B64_1(x)    (((x) >> 8) & 0xFF)
#define B64_2(x)    (((x) >> 16) & 0xFF)
#define B64_3(x)    (((x) >> 24) & 0xFF)
#define B64_4(x)    (((x) >> 32) & 0xFF)
#define B64_5(x)    (((x) >> 40) & 0xFF)
#define B64_6(x)    (((x) >> 48) & 0xFF)
#define B64_7(x)    ((x) >> 56)

#define PC64(j, r)  ((sph_u64)((j) + (r)))
#define QC64(j, r)  (((sph_u64)(r) << 56) ^ (~((sph_u64)(j) << 56)))

#define RBTT(d, a, b0, b1, b2, b3, b4, b5, b6, b7)   do { \
		t[d] = GT.T[0][B64_0(a[b0])] \
			^ GT.T[1][B64_1(a[b1])] \
			^ GT.T[2][B64_2(a[b2])] \
			^ GT.T[3][B64_3(a[b3])] \
			^ GT.T[4][B64_4(a[b4])] \
			^ GT.T[5][B64_5(a[b5])] \
			^ GT.T[6][B64_6(a[b6])] \
			^ GT.T[7][B64_7(a[b7])]; \
	} while (0)

#define COPY16(a, t)   do { \
		for (int i = 0; i < 16; i++) (a)[i] = (t)[i]; \
	} while (0)

#define ROUND_BIG_P(a, r)   do { \
		sph_u64 t[16]; \
		a[0x0] ^= PC64(0x00, r); a[0x1] ^= PC64(0x10, r); \
		a[0x2] ^= PC64(0x20, r); a[0x3] ^= PC64(0x30, r); \
		a[0x4] ^= PC64(0x40, r); a[0x5] ^= PC64(0x50, r); \
		a[0x6] ^= PC64(0x60, r); a[0x7] ^= PC64(0x70, r); \
		a[0x8] ^= PC64(0x80, r); a[0x9] ^= PC64(0x90, r); \
		a[0xA] ^= PC64(0xA0, r); a[0xB] ^= PC64(0xB0, r); \
		a[0xC] ^= PC64(0xC0, r); a[0xD] ^= PC64(0xD0, r); \
		a[0xE] ^= PC64(0xE0, r); a[0xF] ^= PC64(0xF0, r); \
		RBTT(0x0, a, 0x0, 0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0xB); \
		RBTT(0x1, a, 0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7, 0xC); \
		RBTT(0x2, a, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7, 0x8, 0xD); \
		RBTT(0x3, a, 0x3, 0x4, 0x5, 0x6, 0x7, 0x8, 0x9, 0xE); \
		RBTT(0x4, a, 0x4, 0x5, 0x6, 0x7, 0x8, 0x9, 0xA, 0xF); \
		RBTT(0x5, a, 0x5, 0x6, 0x7, 0x8, 0x9, 0xA, 0xB, 0x0); \
		RBTT(0x6, a, 0x6, 0x7, 0x8, 0x9, 0xA, 0xB, 0xC, 0x1); \
		RBTT(0x7, a, 0x7, 0x8, 0x9, 0xA, 0xB, 0xC, 0xD, 0x2); \
		RBTT(0x8, a, 0x8, 0x9, 0xA, 0xB, 0xC, 0xD, 0xE, 0x3); \
		RBTT(0x9, a, 0x9, 0xA, 0xB, 0xC, 0xD, 0xE, 0xF, 0x4); \
		RBTT(0xA, a, 0xA, 0xB, 0xC, 0xD, 0xE, 0xF, 0x0, 0x5); \
		RBTT(0xB, a, 0xB, 0xC, 0xD, 0xE, 0xF, 0x0, 0x1, 0x6); \
		RBTT(0xC, a, 0xC, 0xD, 0xE, 0xF, 0x0, 0x1, 0x2, 0x7); \
		RBTT(0xD, a, 0xD, 0xE, 0xF, 0x0, 0x1, 0x2, 0x3, 0x8); \
		RBTT(0xE, a, 0xE, 0xF, 0x0, 0x1, 0x2, 0x3, 0x4, 0x9); \
		RBTT(0xF, a, 0xF, 0x0, 0x1, 0x2, 0x3, 0x4, 0x5, 0xA); \
		COPY16(a, t); \
	} while (0)

#define ROUND_BIG_Q(a, r)   do { \
		sph_u64 t[16]; \
		a[0x0] ^= QC64(0x00, r); a[0x1] ^= QC64(0x10, r); \
		a[0x2] ^= QC64(0x20, r); a[0x3] ^= QC64(0x30, r); \
		a[0x4] ^= QC64(0x40, r); a[0x5] ^= QC64(0x50, r); \
		a[0x6] ^= QC64(0x60, r); a[0x7] ^= QC64(0x70, r); \
		a[0x8] ^= QC64(0x80, r); a[0x9] ^= QC64(0x90, r); \
		a[0xA] ^= QC64(0xA0, r); a[0xB] ^= QC64(0xB0, r); \
		a[0xC] ^= QC64(0xC0, r); a[0xD] ^= QC64(0xD0, r); \
		a[0xE] ^= QC64(0xE0, r); a[0xF] ^= QC64(0xF0, r); \
		RBTT(0x0, a, 0x1, 0x3, 0x5, 0xB, 0x0, 0x2, 0x4, 0x6); \
		RBTT(0x1, a, 0x2, 0x4, 0x6, 0xC, 0x1, 0x3, 0x5, 0x7); \
		RBTT(0x2, a, 0x3, 0x5, 0x7, 0xD, 0x2, 0x4, 0x6, 0x8); \
		RBTT(0x3, a, 0x4, 0x6, 0x8, 0xE, 0x3, 0x5, 0x7, 0x9); \
		RBTT(0x4, a, 0x5, 0x7, 0x9, 0xF, 0x4, 0x6, 0x8, 0xA); \
		RBTT(0x5, a, 0x6, 0x8, 0xA, 0x0, 0x5, 0x7, 0x9, 0xB); \
		RBTT(0x6, a, 0x7, 0x9, 0xB, 0x1, 0x6, 0x8, 0xA, 0xC); \
		RBTT(0x7, a, 0x8, 0xA, 0xC, 0x2, 0x7, 0x9, 0xB, 0xD); \
		RBTT(0x8, a, 0x9, 0xB, 0xD, 0x3, 0x8, 0xA, 0xC, 0xE); \
		RBTT(0x9, a, 0xA, 0xC, 0xE, 0x4, 0x9, 0xB, 0xD, 0xF); \
		RBTT(0xA, a, 0xB, 0xD, 0xF, 0x5, 0xA, 0xC, 0xE, 0x0); \
		RBTT(0xB, a, 0xC, 0xE, 0x0, 0x6, 0xB, 0xD, 0xF, 0x1); \
		RBTT(0xC, a, 0xD, 0xF, 0x1, 0x7, 0xC, 0xE, 0x0, 0x2); \
		RBTT(0xD, a, 0xE, 0x0, 0x2, 0x8, 0xD, 0xF, 0x1, 0x3); \
		RBTT(0xE, a, 0xF, 0x1, 0x3, 0x9, 0xE, 0x0, 0x2, 0x4); \
		RBTT(0xF, a, 0x0, 0x2, 0x4, 0xA, 0xF, 0x1, 0x3, 0x5); \
		COPY16(a, t); \
	} while (0)

#define PERM_BIG_P(a)   do { \
		for (int r = 0; r < 14; r += 2) { \
			ROUND_BIG_P(a, r + 0); \
			ROUND_BIG_P(a, r + 1); \
		} \
	} while (0)

#define PERM_BIG_Q(a)   do { \
		for (int r = 0; r < 14; r += 2) { \
			ROUND_BIG_Q(a, r + 0); \
			ROUND_BIG_Q(a, r + 1); \
		} \
	} while (0)

static void
compress_big(sph_u64 * __restrict H, const unsigned char * __restrict buf)
{
	sph_u64 g[16], m[16];
	for (size_t u = 0; u < 16; u++) {
		m[u] = sph_dec64le_aligned(buf + (u << 3));
		g[u] = m[u] ^ H[u];
	}
	PERM_BIG_P(g);
	PERM_BIG_Q(m);
	for (size_t u = 0; u < 16; u++) {
		H[u] ^= g[u] ^ m[u];
	}
}

extern "C" {

void
sph_groestl512_init(void *cc)
{
	auto *sc = static_cast<sph_groestl512_context *>(cc);
	sc->ptr = 0;
	memset(sc->state, 0, sizeof sc->state);
	sc->state[15] = ((sph_u64)(512 & 0xFF) << 56) | ((sph_u64)(512 & 0xFF00) << 40);
	sc->count = 0;
}

void
sph_groestl512(void *cc, const void *data, size_t len)
{
	auto *sc = static_cast<sph_groestl512_context *>(cc);
	unsigned char *buf = sc->buf;
	size_t ptr = sc->ptr;
	if (len < (sizeof sc->buf) - ptr) {
		memcpy(buf + ptr, data, len);
		sc->ptr = ptr + len;
		return;
	}

	sph_u64 H[16];
	memcpy(H, sc->state, sizeof H);
	while (len > 0) {
		size_t clen = (sizeof sc->buf) - ptr;
		if (clen > len) clen = len;
		memcpy(buf + ptr, data, clen);
		ptr += clen;
		data = (const unsigned char *)data + clen;
		len -= clen;
		if (ptr == sizeof sc->buf) {
			compress_big(H, buf);
			sc->count++;
			ptr = 0;
		}
	}
	memcpy(sc->state, H, sizeof H);
	sc->ptr = ptr;
}

void
sph_groestl512_close(void *cc, void *dst)
{
	auto *sc = static_cast<sph_groestl512_context *>(cc);
	unsigned char pad[136];
	size_t ptr = sc->ptr;
	size_t pad_len;
	sph_u64 count;

	pad[0] = 0x80;
	if (ptr < 120) {
		pad_len = 128 - ptr;
		count = sc->count + 1;
	} else {
		pad_len = 256 - ptr;
		count = sc->count + 2;
	}
	memset(pad + 1, 0, pad_len - 9);
	sph_enc64be(pad + pad_len - 8, count);
	sph_groestl512(sc, pad, pad_len);

	sph_u64 H[16], x[16];
	memcpy(H, sc->state, sizeof H);
	memcpy(x, H, sizeof x);
	PERM_BIG_P(x);
	for (size_t u = 0; u < 16; u++) {
		H[u] ^= x[u];
	}
	for (size_t u = 0; u < 8; u++) {
		sph_enc64le((unsigned char *)dst + (u << 3), H[u + 8]);
	}
	sph_groestl512_init(sc);
}

} // extern "C"

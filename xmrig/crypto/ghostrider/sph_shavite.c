/* $Id: shavite.c 227 2010-06-16 17:28:38Z tp $ */
/*
 * SHAvite-3 implementation.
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
#include <string.h>

#include "sph_shavite.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _MSC_VER
#pragma warning (disable: 4146)
#endif

#define C32   SPH_C32

#include "aes_helper.c"

static const sph_u32 IV512[] = {
	C32(0x72FCCDD8), C32(0x79CA4727), C32(0x128A077B), C32(0x40D55AEC),
	C32(0xD1901A06), C32(0x430AE307), C32(0xB29F5CD1), C32(0xDF07FBFC),
	C32(0x8E45D73D), C32(0x681AB538), C32(0xBDE86578), C32(0xDD577E47),
	C32(0xE275EADE), C32(0x502D9FCD), C32(0xB9357178), C32(0x022A4B9A)
};

#define AES_ROUND_NOKEY(x0, x1, x2, x3)   do { \
		sph_u32 t0 = (x0); \
		sph_u32 t1 = (x1); \
		sph_u32 t2 = (x2); \
		sph_u32 t3 = (x3); \
		AES_ROUND_NOKEY_LE(t0, t1, t2, t3, x0, x1, x2, x3); \
	} while (0)

#define KEY_EXPAND_ELT(k0, k1, k2, k3)   do { \
		sph_u32 kt; \
		AES_ROUND_NOKEY(k1, k2, k3, k0); \
		kt = (k0); \
		(k0) = (k1); \
		(k1) = (k2); \
		(k2) = (k3); \
		(k3) = kt; \
	} while (0)

/*
 * Keep the key updates interleaved with the AES steps. Odd rounds
 * expand a group of four words, then mix in the previous group.
 * Counter injections must precede both USE_KEY and the next expansion.
 */
#define EXPAND_KEY(k0, k1, k2, k3, w0, w1, w2, w3)   do { \
		KEY_EXPAND_ELT(k0, k1, k2, k3); \
		k0 ^= w0; \
		k1 ^= w1; \
		k2 ^= w2; \
		k3 ^= w3; \
	} while (0)

#define USE_KEY(k0, k1, k2, k3)   do { \
		x0 ^= k0; \
		x1 ^= k1; \
		x2 ^= k2; \
		x3 ^= k3; \
		AES_ROUND_NOKEY(x0, x1, x2, x3); \
	} while (0)

/* Even rounds use the word seven positions back in the rolling key. */
#define LINEAR_STEP(k0, k1, k2, k3, w0, w1, w2, w3)   do { \
		k0 ^= w0; \
		x0 ^= k0; \
		k1 ^= w1; \
		x1 ^= k1; \
		k2 ^= w2; \
		x2 ^= k2; \
		k3 ^= w3; \
		x3 ^= k3; \
		AES_ROUND_NOKEY(x0, x1, x2, x3); \
	} while (0)

/* The first round takes the key words straight from the message. */
#define LOAD_STEP(k0, k1, k2, k3, offset)   do { \
		k0 = sph_dec32le_aligned((const unsigned char *)msg + (offset)); \
		x0 ^= k0; \
		k1 = sph_dec32le_aligned((const unsigned char *)msg + (offset) + 4); \
		x1 ^= k1; \
		k2 = sph_dec32le_aligned((const unsigned char *)msg + (offset) + 8); \
		x2 ^= k2; \
		k3 = sph_dec32le_aligned((const unsigned char *)msg + (offset) + 12); \
		x3 ^= k3; \
		AES_ROUND_NOKEY(x0, x1, x2, x3); \
	} while (0)

#define START_BRANCH(a, b, c, d, k0, k1, k2, k3)   do { \
		x0 = a ^ k0; \
		x1 = b ^ k1; \
		x2 = c ^ k2; \
		x3 = d ^ k3; \
		AES_ROUND_NOKEY(x0, x1, x2, x3); \
	} while (0)

#define FINISH_BRANCH(a, b, c, d)   do { \
		a ^= x0; \
		b ^= x1; \
		c ^= x2; \
		d ^= x3; \
	} while (0)

/*
 * This function assumes that "msg" is aligned for 32-bit access.
 */
static void
c512(sph_shavite_big_context *sc, const void *msg)
{
	sph_u32 p0, p1, p2, p3, p4, p5, p6, p7;
	sph_u32 p8, p9, pA, pB, pC, pD, pE, pF;
	sph_u32 x0, x1, x2, x3;
	sph_u32 rk00, rk01, rk02, rk03, rk04, rk05, rk06, rk07;
	sph_u32 rk08, rk09, rk0A, rk0B, rk0C, rk0D, rk0E, rk0F;
	sph_u32 rk10, rk11, rk12, rk13, rk14, rk15, rk16, rk17;
	sph_u32 rk18, rk19, rk1A, rk1B, rk1C, rk1D, rk1E, rk1F;
	int r;

	p0 = sc->h[0x0];
	p1 = sc->h[0x1];
	p2 = sc->h[0x2];
	p3 = sc->h[0x3];
	p4 = sc->h[0x4];
	p5 = sc->h[0x5];
	p6 = sc->h[0x6];
	p7 = sc->h[0x7];
	p8 = sc->h[0x8];
	p9 = sc->h[0x9];
	pA = sc->h[0xA];
	pB = sc->h[0xB];
	pC = sc->h[0xC];
	pD = sc->h[0xD];
	pE = sc->h[0xE];
	pF = sc->h[0xF];
	/* round 0 */
	rk00 = sph_dec32le_aligned((const unsigned char *)msg +   0);
	x0 = p4 ^ rk00;
	rk01 = sph_dec32le_aligned((const unsigned char *)msg +   4);
	x1 = p5 ^ rk01;
	rk02 = sph_dec32le_aligned((const unsigned char *)msg +   8);
	x2 = p6 ^ rk02;
	rk03 = sph_dec32le_aligned((const unsigned char *)msg +  12);
	x3 = p7 ^ rk03;
	AES_ROUND_NOKEY(x0, x1, x2, x3);
	LOAD_STEP(rk04, rk05, rk06, rk07, 16);
	LOAD_STEP(rk08, rk09, rk0A, rk0B, 32);
	LOAD_STEP(rk0C, rk0D, rk0E, rk0F, 48);
	FINISH_BRANCH(p0, p1, p2, p3);

	rk10 = sph_dec32le_aligned((const unsigned char *)msg +  64);
	x0 = pC ^ rk10;
	rk11 = sph_dec32le_aligned((const unsigned char *)msg +  68);
	x1 = pD ^ rk11;
	rk12 = sph_dec32le_aligned((const unsigned char *)msg +  72);
	x2 = pE ^ rk12;
	rk13 = sph_dec32le_aligned((const unsigned char *)msg +  76);
	x3 = pF ^ rk13;
	AES_ROUND_NOKEY(x0, x1, x2, x3);
	LOAD_STEP(rk14, rk15, rk16, rk17, 80);
	LOAD_STEP(rk18, rk19, rk1A, rk1B, 96);
	LOAD_STEP(rk1C, rk1D, rk1E, rk1F, 112);
	FINISH_BRANCH(p8, p9, pA, pB);

	for (r = 0; r < 3; r ++) {
		/* round 1, 5, 9 */
		EXPAND_KEY(rk00, rk01, rk02, rk03, rk1C, rk1D, rk1E, rk1F);
		if (r == 0) {
			rk00 ^= sc->count0;
			rk01 ^= sc->count1;
			rk02 ^= sc->count2;
			rk03 ^= SPH_T32(~sc->count3);
		}
		START_BRANCH(p0, p1, p2, p3, rk00, rk01, rk02, rk03);
		EXPAND_KEY(rk04, rk05, rk06, rk07, rk00, rk01, rk02, rk03);
		if (r == 1) {
			rk04 ^= sc->count3;
			rk05 ^= sc->count2;
			rk06 ^= sc->count1;
			rk07 ^= SPH_T32(~sc->count0);
		}
		USE_KEY(rk04, rk05, rk06, rk07);
		EXPAND_KEY(rk08, rk09, rk0A, rk0B, rk04, rk05, rk06, rk07);
		USE_KEY(rk08, rk09, rk0A, rk0B);
		EXPAND_KEY(rk0C, rk0D, rk0E, rk0F, rk08, rk09, rk0A, rk0B);
		USE_KEY(rk0C, rk0D, rk0E, rk0F);
		FINISH_BRANCH(pC, pD, pE, pF);

		EXPAND_KEY(rk10, rk11, rk12, rk13, rk0C, rk0D, rk0E, rk0F);
		START_BRANCH(p8, p9, pA, pB, rk10, rk11, rk12, rk13);
		EXPAND_KEY(rk14, rk15, rk16, rk17, rk10, rk11, rk12, rk13);
		USE_KEY(rk14, rk15, rk16, rk17);
		EXPAND_KEY(rk18, rk19, rk1A, rk1B, rk14, rk15, rk16, rk17);
		USE_KEY(rk18, rk19, rk1A, rk1B);
		EXPAND_KEY(rk1C, rk1D, rk1E, rk1F, rk18, rk19, rk1A, rk1B);
		if (r == 2) {
			rk1C ^= sc->count2;
			rk1D ^= sc->count3;
			rk1E ^= sc->count0;
			rk1F ^= SPH_T32(~sc->count1);
		}
		USE_KEY(rk1C, rk1D, rk1E, rk1F);
		FINISH_BRANCH(p4, p5, p6, p7);

		/* round 2, 6, 10 */
		rk00 ^= rk19;
		x0 = pC ^ rk00;
		rk01 ^= rk1A;
		x1 = pD ^ rk01;
		rk02 ^= rk1B;
		x2 = pE ^ rk02;
		rk03 ^= rk1C;
		x3 = pF ^ rk03;
		AES_ROUND_NOKEY(x0, x1, x2, x3);
		LINEAR_STEP(rk04, rk05, rk06, rk07, rk1D, rk1E, rk1F, rk00);
		LINEAR_STEP(rk08, rk09, rk0A, rk0B, rk01, rk02, rk03, rk04);
		LINEAR_STEP(rk0C, rk0D, rk0E, rk0F, rk05, rk06, rk07, rk08);
		FINISH_BRANCH(p8, p9, pA, pB);

		rk10 ^= rk09;
		x0 = p4 ^ rk10;
		rk11 ^= rk0A;
		x1 = p5 ^ rk11;
		rk12 ^= rk0B;
		x2 = p6 ^ rk12;
		rk13 ^= rk0C;
		x3 = p7 ^ rk13;
		AES_ROUND_NOKEY(x0, x1, x2, x3);
		LINEAR_STEP(rk14, rk15, rk16, rk17, rk0D, rk0E, rk0F, rk10);
		LINEAR_STEP(rk18, rk19, rk1A, rk1B, rk11, rk12, rk13, rk14);
		LINEAR_STEP(rk1C, rk1D, rk1E, rk1F, rk15, rk16, rk17, rk18);
		FINISH_BRANCH(p0, p1, p2, p3);

		/* round 3, 7, 11 */
		EXPAND_KEY(rk00, rk01, rk02, rk03, rk1C, rk1D, rk1E, rk1F);
		START_BRANCH(p8, p9, pA, pB, rk00, rk01, rk02, rk03);
		EXPAND_KEY(rk04, rk05, rk06, rk07, rk00, rk01, rk02, rk03);
		USE_KEY(rk04, rk05, rk06, rk07);
		EXPAND_KEY(rk08, rk09, rk0A, rk0B, rk04, rk05, rk06, rk07);
		USE_KEY(rk08, rk09, rk0A, rk0B);
		EXPAND_KEY(rk0C, rk0D, rk0E, rk0F, rk08, rk09, rk0A, rk0B);
		USE_KEY(rk0C, rk0D, rk0E, rk0F);
		FINISH_BRANCH(p4, p5, p6, p7);

		EXPAND_KEY(rk10, rk11, rk12, rk13, rk0C, rk0D, rk0E, rk0F);
		START_BRANCH(p0, p1, p2, p3, rk10, rk11, rk12, rk13);
		EXPAND_KEY(rk14, rk15, rk16, rk17, rk10, rk11, rk12, rk13);
		USE_KEY(rk14, rk15, rk16, rk17);
		EXPAND_KEY(rk18, rk19, rk1A, rk1B, rk14, rk15, rk16, rk17);
		USE_KEY(rk18, rk19, rk1A, rk1B);
		EXPAND_KEY(rk1C, rk1D, rk1E, rk1F, rk18, rk19, rk1A, rk1B);
		USE_KEY(rk1C, rk1D, rk1E, rk1F);
		FINISH_BRANCH(pC, pD, pE, pF);

		/* round 4, 8, 12 */
		rk00 ^= rk19;
		x0 = p4 ^ rk00;
		rk01 ^= rk1A;
		x1 = p5 ^ rk01;
		rk02 ^= rk1B;
		x2 = p6 ^ rk02;
		rk03 ^= rk1C;
		x3 = p7 ^ rk03;
		AES_ROUND_NOKEY(x0, x1, x2, x3);
		LINEAR_STEP(rk04, rk05, rk06, rk07, rk1D, rk1E, rk1F, rk00);
		LINEAR_STEP(rk08, rk09, rk0A, rk0B, rk01, rk02, rk03, rk04);
		LINEAR_STEP(rk0C, rk0D, rk0E, rk0F, rk05, rk06, rk07, rk08);
		FINISH_BRANCH(p0, p1, p2, p3);

		rk10 ^= rk09;
		x0 = pC ^ rk10;
		rk11 ^= rk0A;
		x1 = pD ^ rk11;
		rk12 ^= rk0B;
		x2 = pE ^ rk12;
		rk13 ^= rk0C;
		x3 = pF ^ rk13;
		AES_ROUND_NOKEY(x0, x1, x2, x3);
		LINEAR_STEP(rk14, rk15, rk16, rk17, rk0D, rk0E, rk0F, rk10);
		LINEAR_STEP(rk18, rk19, rk1A, rk1B, rk11, rk12, rk13, rk14);
		LINEAR_STEP(rk1C, rk1D, rk1E, rk1F, rk15, rk16, rk17, rk18);
		FINISH_BRANCH(p8, p9, pA, pB);

	}
	/* round 13 */
	EXPAND_KEY(rk00, rk01, rk02, rk03, rk1C, rk1D, rk1E, rk1F);
	START_BRANCH(p0, p1, p2, p3, rk00, rk01, rk02, rk03);
	EXPAND_KEY(rk04, rk05, rk06, rk07, rk00, rk01, rk02, rk03);
	USE_KEY(rk04, rk05, rk06, rk07);
	EXPAND_KEY(rk08, rk09, rk0A, rk0B, rk04, rk05, rk06, rk07);
	USE_KEY(rk08, rk09, rk0A, rk0B);
	EXPAND_KEY(rk0C, rk0D, rk0E, rk0F, rk08, rk09, rk0A, rk0B);
	USE_KEY(rk0C, rk0D, rk0E, rk0F);
	FINISH_BRANCH(pC, pD, pE, pF);

	EXPAND_KEY(rk10, rk11, rk12, rk13, rk0C, rk0D, rk0E, rk0F);
	START_BRANCH(p8, p9, pA, pB, rk10, rk11, rk12, rk13);
	EXPAND_KEY(rk14, rk15, rk16, rk17, rk10, rk11, rk12, rk13);
	USE_KEY(rk14, rk15, rk16, rk17);
	KEY_EXPAND_ELT(rk18, rk19, rk1A, rk1B);
	rk18 ^= rk14 ^ sc->count1;
	rk19 ^= rk15 ^ sc->count0;
	rk1A ^= rk16 ^ sc->count3;
	rk1B ^= rk17 ^ SPH_T32(~sc->count2);
	USE_KEY(rk18, rk19, rk1A, rk1B);
	EXPAND_KEY(rk1C, rk1D, rk1E, rk1F, rk18, rk19, rk1A, rk1B);
	USE_KEY(rk1C, rk1D, rk1E, rk1F);
	FINISH_BRANCH(p4, p5, p6, p7);

	sc->h[0x0] ^= p8;
	sc->h[0x1] ^= p9;
	sc->h[0x2] ^= pA;
	sc->h[0x3] ^= pB;
	sc->h[0x4] ^= pC;
	sc->h[0x5] ^= pD;
	sc->h[0x6] ^= pE;
	sc->h[0x7] ^= pF;
	sc->h[0x8] ^= p0;
	sc->h[0x9] ^= p1;
	sc->h[0xA] ^= p2;
	sc->h[0xB] ^= p3;
	sc->h[0xC] ^= p4;
	sc->h[0xD] ^= p5;
	sc->h[0xE] ^= p6;
	sc->h[0xF] ^= p7;
}

void
sph_shavite512_init(void *cc)
{
	sph_shavite_big_context *sc = cc;

	memcpy(sc->h, IV512, sizeof sc->h);
	sc->ptr = 0;
	sc->count0 = 0;
	sc->count1 = 0;
	sc->count2 = 0;
	sc->count3 = 0;
}

void
sph_shavite512(void *cc, const void *data, size_t len)
{
	sph_shavite_big_context *sc = cc;
	unsigned char *buf = sc->buf;
	size_t ptr = sc->ptr;

	while (len > 0) {
		size_t clen = (sizeof sc->buf) - ptr;
		if (clen > len)
			clen = len;
		memcpy(buf + ptr, data, clen);
		data = (const unsigned char *)data + clen;
		ptr += clen;
		len -= clen;
		if (ptr == sizeof sc->buf) {
			if ((sc->count0 = SPH_T32(sc->count0 + 1024)) == 0) {
				sc->count1 = SPH_T32(sc->count1 + 1);
				if (sc->count1 == 0) {
					sc->count2 = SPH_T32(sc->count2 + 1);
					if (sc->count2 == 0)
						sc->count3 = SPH_T32(sc->count3 + 1);
				}
			}
			c512(sc, buf);
			ptr = 0;
		}
	}
	sc->ptr = ptr;
}

void
sph_shavite512_close(void *cc, void *dst)
{
	sph_shavite_big_context *sc = cc;
	unsigned char *buf = sc->buf;
	size_t ptr = sc->ptr;
	size_t u;
	sph_u32 count0 = (sc->count0 += (sph_u32)(ptr << 3));
	sph_u32 count1 = sc->count1;
	sph_u32 count2 = sc->count2;
	sph_u32 count3 = sc->count3;

	if (ptr == 0) {
		buf[0] = 0x80;
		memset(buf + 1, 0, 109);
		sc->count0 = sc->count1 = sc->count2 = sc->count3 = 0;
	} else if (ptr < 110) {
		buf[ptr ++] = 0x80;
		memset(buf + ptr, 0, 110 - ptr);
	} else {
		buf[ptr ++] = 0x80;
		memset(buf + ptr, 0, 128 - ptr);
		c512(sc, buf);
		memset(buf, 0, 110);
		sc->count0 = sc->count1 = sc->count2 = sc->count3 = 0;
	}
	sph_enc32le(buf + 110, count0);
	sph_enc32le(buf + 114, count1);
	sph_enc32le(buf + 118, count2);
	sph_enc32le(buf + 122, count3);
	buf[126] = 0;
	buf[127] = 2;
	c512(sc, buf);
	for (u = 0; u < 16; u ++)
		sph_enc32le((unsigned char *)dst + (u << 2), sc->h[u]);
	sph_shavite512_init(sc);
}

#ifdef __cplusplus
}
#endif
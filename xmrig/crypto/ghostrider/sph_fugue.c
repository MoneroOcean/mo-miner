#include <stddef.h>
#include <string.h>

#include "sph_fugue.h"
#include "../aes_tables.h"

#ifdef __cplusplus
extern "C"{
#endif

#ifdef _MSC_VER
#pragma warning (disable: 4146)
#endif

static const sph_u32 IV512[] = {
	SPH_C32(0x8807a57e), SPH_C32(0xe616af75), SPH_C32(0xc5d3e4db),
	SPH_C32(0xac9ab027), SPH_C32(0xd915f117), SPH_C32(0xb6eecc54),
	SPH_C32(0x06e8020b), SPH_C32(0x4a92efd1), SPH_C32(0xaac6e2c9),
	SPH_C32(0xddb21398), SPH_C32(0xcae65838), SPH_C32(0x437f203f),
	SPH_C32(0x25ea78e7), SPH_C32(0x951fddd6), SPH_C32(0xda6ed11d),
	SPH_C32(0xe13e3567)
};

/* SMIX uses the AES S-box with a different mixing column. From the
 * high byte down its coefficients are 1, 1, 7, 4 in GF(2^8). Each
 * subsequent column rotates the result right by one more byte. */
#define fugue_mul4(x)   saes_f2(saes_f2(x))
#define fugue_mul7(x)   (fugue_mul4(x) ^ saes_f3(x))
#define fugue_mix0(x)   saes_b2w(fugue_mul4(x), fugue_mul7(x), x, x)
#define fugue_mix1(x)   SPH_ROTR32(fugue_mix0(x), 8)
#define fugue_mix2(x)   SPH_ROTR32(fugue_mix0(x), 16)
#define fugue_mix3(x)   SPH_ROTR32(fugue_mix0(x), 24)

static const sph_u32 mixtab0[256] = saes_data(fugue_mix0);
static const sph_u32 mixtab1[256] = saes_data(fugue_mix1);
static const sph_u32 mixtab2[256] = saes_data(fugue_mix2);
static const sph_u32 mixtab3[256] = saes_data(fugue_mix3);

#define TIX4(q, x00, x01, x04, x07, x08, x22, x24, x27, x30)   do { \
		x22 ^= x00; \
		x00 = (q); \
		x08 ^= x00; \
		x01 ^= x24; \
		x04 ^= x27; \
		x07 ^= x30; \
	} while (0)

#define CMIX36(x00, x01, x02, x04, x05, x06, x18, x19, x20)   do { \
		x00 ^= x04; \
		x01 ^= x05; \
		x02 ^= x06; \
		x18 ^= x04; \
		x19 ^= x05; \
		x20 ^= x06; \
	} while (0)

#define SMIX(x0, x1, x2, x3)   do { \
		sph_u32 c0 = 0; \
		sph_u32 c1 = 0; \
		sph_u32 c2 = 0; \
		sph_u32 c3 = 0; \
		sph_u32 r0 = 0; \
		sph_u32 r1 = 0; \
		sph_u32 r2 = 0; \
		sph_u32 r3 = 0; \
		sph_u32 tmp; \
		tmp = mixtab0[x0 >> 24]; \
		c0 ^= tmp; \
		tmp = mixtab1[(x0 >> 16) & 0xFF]; \
		c0 ^= tmp; \
		r1 ^= tmp; \
		tmp = mixtab2[(x0 >>  8) & 0xFF]; \
		c0 ^= tmp; \
		r2 ^= tmp; \
		tmp = mixtab3[x0 & 0xFF]; \
		c0 ^= tmp; \
		r3 ^= tmp; \
		tmp = mixtab0[x1 >> 24]; \
		c1 ^= tmp; \
		r0 ^= tmp; \
		tmp = mixtab1[(x1 >> 16) & 0xFF]; \
		c1 ^= tmp; \
		tmp = mixtab2[(x1 >>  8) & 0xFF]; \
		c1 ^= tmp; \
		r2 ^= tmp; \
		tmp = mixtab3[x1 & 0xFF]; \
		c1 ^= tmp; \
		r3 ^= tmp; \
		tmp = mixtab0[x2 >> 24]; \
		c2 ^= tmp; \
		r0 ^= tmp; \
		tmp = mixtab1[(x2 >> 16) & 0xFF]; \
		c2 ^= tmp; \
		r1 ^= tmp; \
		tmp = mixtab2[(x2 >>  8) & 0xFF]; \
		c2 ^= tmp; \
		tmp = mixtab3[x2 & 0xFF]; \
		c2 ^= tmp; \
		r3 ^= tmp; \
		tmp = mixtab0[x3 >> 24]; \
		c3 ^= tmp; \
		r0 ^= tmp; \
		tmp = mixtab1[(x3 >> 16) & 0xFF]; \
		c3 ^= tmp; \
		r1 ^= tmp; \
		tmp = mixtab2[(x3 >>  8) & 0xFF]; \
		c3 ^= tmp; \
		r2 ^= tmp; \
		tmp = mixtab3[x3 & 0xFF]; \
		c3 ^= tmp; \
		x0 = ((c0 ^ r0) & SPH_C32(0xFF000000)) \
			| ((c1 ^ r1) & SPH_C32(0x00FF0000)) \
			| ((c2 ^ r2) & SPH_C32(0x0000FF00)) \
			| ((c3 ^ r3) & SPH_C32(0x000000FF)); \
		x1 = ((c1 ^ (r0 << 8)) & SPH_C32(0xFF000000)) \
			| ((c2 ^ (r1 << 8)) & SPH_C32(0x00FF0000)) \
			| ((c3 ^ (r2 << 8)) & SPH_C32(0x0000FF00)) \
			| ((c0 ^ (r3 >> 24)) & SPH_C32(0x000000FF)); \
		x2 = ((c2 ^ (r0 << 16)) & SPH_C32(0xFF000000)) \
			| ((c3 ^ (r1 << 16)) & SPH_C32(0x00FF0000)) \
			| ((c0 ^ (r2 >> 16)) & SPH_C32(0x0000FF00)) \
			| ((c1 ^ (r3 >> 16)) & SPH_C32(0x000000FF)); \
		x3 = ((c3 ^ (r0 << 24)) & SPH_C32(0xFF000000)) \
			| ((c0 ^ (r1 >> 8)) & SPH_C32(0x00FF0000)) \
			| ((c1 ^ (r2 >> 8)) & SPH_C32(0x0000FF00)) \
			| ((c2 ^ (r3 >> 8)) & SPH_C32(0x000000FF)); \
		/* */ \
	} while (0)

#define S00   ((sc)->S[ 0])
#define S01   ((sc)->S[ 1])
#define S02   ((sc)->S[ 2])
#define S03   ((sc)->S[ 3])
#define S04   ((sc)->S[ 4])
#define S05   ((sc)->S[ 5])
#define S06   ((sc)->S[ 6])
#define S07   ((sc)->S[ 7])
#define S08   ((sc)->S[ 8])
#define S09   ((sc)->S[ 9])
#define S10   ((sc)->S[10])
#define S11   ((sc)->S[11])
#define S12   ((sc)->S[12])
#define S13   ((sc)->S[13])
#define S14   ((sc)->S[14])
#define S15   ((sc)->S[15])
#define S16   ((sc)->S[16])
#define S17   ((sc)->S[17])
#define S18   ((sc)->S[18])
#define S19   ((sc)->S[19])
#define S20   ((sc)->S[20])
#define S21   ((sc)->S[21])
#define S22   ((sc)->S[22])
#define S23   ((sc)->S[23])
#define S24   ((sc)->S[24])
#define S25   ((sc)->S[25])
#define S26   ((sc)->S[26])
#define S27   ((sc)->S[27])
#define S28   ((sc)->S[28])
#define S29   ((sc)->S[29])
#define S30   ((sc)->S[30])
#define S31   ((sc)->S[31])
#define S32   ((sc)->S[32])
#define S33   ((sc)->S[33])
#define S34   ((sc)->S[34])
#define S35   ((sc)->S[35])

#define NEXT(rc) \
	if (len <= 4) { \
		rshift = (rc); \
		break; \
	} \
	p = sph_dec32be(data); \
	data = (const unsigned char *)data + 4; \
	len -= 4

static void
fugue4_core(sph_fugue_context *sc, const void *data, size_t len)
{
	sph_u32 p;
	unsigned plen, rshift;

	sc->bit_count += (sph_u64)len << 3;
	p = sc->partial;
	plen = sc->partial_len;
	if (plen < 4) {
		unsigned count = 4 - plen;
		if (len < count)
			count = (unsigned)len;
		plen += count;
		while (count -- > 0) {
			p = (p << 8) | *(const unsigned char *)data;
			data = (const unsigned char *)data + 1;
			len --;
		}
		if (len == 0) {
			sc->partial = p;
			sc->partial_len = plen;
			return;
		}
	}
	rshift = sc->round_shift;
	switch (rshift) {
		for (;;) {
			sph_u32 q;

		case 0:
			q = p;
			TIX4(q, S00, S01, S04, S07, S08, S22, S24, S27, S30);
			CMIX36(S33, S34, S35, S01, S02, S03, S15, S16, S17);
			SMIX(S33, S34, S35, S00);
			CMIX36(S30, S31, S32, S34, S35, S00, S12, S13, S14);
			SMIX(S30, S31, S32, S33);
			CMIX36(S27, S28, S29, S31, S32, S33, S09, S10, S11);
			SMIX(S27, S28, S29, S30);
			CMIX36(S24, S25, S26, S28, S29, S30, S06, S07, S08);
			SMIX(S24, S25, S26, S27);
			NEXT(1);
			/* fall through */
		case 1:
			q = p;
			TIX4(q, S24, S25, S28, S31, S32, S10, S12, S15, S18);
			CMIX36(S21, S22, S23, S25, S26, S27, S03, S04, S05);
			SMIX(S21, S22, S23, S24);
			CMIX36(S18, S19, S20, S22, S23, S24, S00, S01, S02);
			SMIX(S18, S19, S20, S21);
			CMIX36(S15, S16, S17, S19, S20, S21, S33, S34, S35);
			SMIX(S15, S16, S17, S18);
			CMIX36(S12, S13, S14, S16, S17, S18, S30, S31, S32);
			SMIX(S12, S13, S14, S15);
			NEXT(2);
			/* fall through */
		case 2:
			q = p;
			TIX4(q, S12, S13, S16, S19, S20, S34, S00, S03, S06);
			CMIX36(S09, S10, S11, S13, S14, S15, S27, S28, S29);
			SMIX(S09, S10, S11, S12);
			CMIX36(S06, S07, S08, S10, S11, S12, S24, S25, S26);
			SMIX(S06, S07, S08, S09);
			CMIX36(S03, S04, S05, S07, S08, S09, S21, S22, S23);
			SMIX(S03, S04, S05, S06);
			CMIX36(S00, S01, S02, S04, S05, S06, S18, S19, S20);
			SMIX(S00, S01, S02, S03);
			NEXT(0);
		}
	}
	p = 0;
	sc->partial_len = (unsigned)len;
	while (len -- > 0) {
		p = (p << 8) | *(const unsigned char *)data;
		data = (const unsigned char *)data + 1;
	}
	sc->partial = p;
	sc->round_shift = rshift;
}

#define ROR(n, s)   do { \
		sph_u32 tmp[n]; \
		/* ICX miscompiles the overlapping memmove. Copy backwards to preserve the rotation. */ \
		unsigned u; \
		memcpy(tmp, S + ((s) - (n)), (n) * sizeof(sph_u32)); \
		for (u = (s) - 1; u >= (n); --u) \
			S[u] = S[u - (n)]; \
		memcpy(S, tmp, (n) * sizeof(sph_u32)); \
	} while (0)

void
sph_fugue512_init(void *cc)
{
	sph_fugue_context *sc = cc;

	memset(sc->S, 0, 20 * sizeof(sph_u32));
	memcpy(&sc->S[20], IV512, sizeof IV512);
	sc->partial = 0;
	sc->partial_len = 0;
	sc->round_shift = 0;
	sc->bit_count = 0;
}

void
sph_fugue512(void *cc, const void *data, size_t len)
{
	fugue4_core(cc, data, len);
}

void
sph_fugue512_close(void *cc, void *dst)
{
	sph_fugue_context *sc = cc;
	unsigned char buf[16] = { 0 };
	unsigned plen = sc->partial_len;
	unsigned rms;
	unsigned char *out = dst;
	sph_u32 S[36];
	int i;

	sph_enc64be(buf + 4, sc->bit_count);
	if (plen == 0)
		plen = 4;
	fugue4_core(sc, buf + plen, (sizeof buf) - plen);
	rms = sc->round_shift * 12;
	memcpy(S, sc->S + 36 - rms, rms * sizeof(sph_u32));
	memcpy(S + rms, sc->S, (36 - rms) * sizeof(sph_u32));
	for (i = 0; i < 32; i ++) {
		ROR(3, 36);
		CMIX36(S[0], S[1], S[2], S[4], S[5], S[6], S[18], S[19], S[20]);
		SMIX(S[0], S[1], S[2], S[3]);
	}
	for (i = 0; i < 13; i ++) {
		S[4] ^= S[0];
		S[9] ^= S[0];
		S[18] ^= S[0];
		S[27] ^= S[0];
		ROR(9, 36);
		SMIX(S[0], S[1], S[2], S[3]);
		S[4] ^= S[0];
		S[10] ^= S[0];
		S[18] ^= S[0];
		S[27] ^= S[0];
		ROR(9, 36);
		SMIX(S[0], S[1], S[2], S[3]);
		S[4] ^= S[0];
		S[10] ^= S[0];
		S[19] ^= S[0];
		S[27] ^= S[0];
		ROR(9, 36);
		SMIX(S[0], S[1], S[2], S[3]);
		S[4] ^= S[0];
		S[10] ^= S[0];
		S[19] ^= S[0];
		S[28] ^= S[0];
		ROR(8, 36);
		SMIX(S[0], S[1], S[2], S[3]);
	}
	S[4] ^= S[0];
	S[9] ^= S[0];
	S[18] ^= S[0];
	S[27] ^= S[0];
	sph_enc32be(out +  0, S[ 1]);
	sph_enc32be(out +  4, S[ 2]);
	sph_enc32be(out +  8, S[ 3]);
	sph_enc32be(out + 12, S[ 4]);
	sph_enc32be(out + 16, S[ 9]);
	sph_enc32be(out + 20, S[10]);
	sph_enc32be(out + 24, S[11]);
	sph_enc32be(out + 28, S[12]);
	sph_enc32be(out + 32, S[18]);
	sph_enc32be(out + 36, S[19]);
	sph_enc32be(out + 40, S[20]);
	sph_enc32be(out + 44, S[21]);
	sph_enc32be(out + 48, S[27]);
	sph_enc32be(out + 52, S[28]);
	sph_enc32be(out + 56, S[29]);
	sph_enc32be(out + 60, S[30]);
}
#ifdef __cplusplus
}
#endif

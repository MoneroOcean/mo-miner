/* $Id: sph_simd.h 154 2010-04-26 17:00:24Z tp $ */
/*
 * SIMD-512 interface (512-bit subset for GhostRider).
 * Copyright (c) 2007-2010  Projet RNRT SAPHIR (MIT license).
 * @author   Thomas Pornin <thomas.pornin@cryptolog.com>
 */

#ifndef SPH_SIMD_H__
#define SPH_SIMD_H__

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include "sph_types.h"

#define SPH_SIZE_simd512   512

typedef struct {
	unsigned char buf[128];    /* first field, for alignment */
	size_t ptr;
	sph_u32 state[32];
	sph_u32 count_low, count_high;
} sph_simd_big_context;

typedef sph_simd_big_context sph_simd512_context;

void sph_simd512_init(void *cc);
void sph_simd512(void *cc, const void *data, size_t len);
void sph_simd512_close(void *cc, void *dst);

#ifdef __cplusplus
}
#endif

#endif

/* $Id: sph_shavite.h 208 2010-06-02 20:33:00Z tp $ */
/*
 * SHAvite-3-512 interface (512-bit subset for GhostRider).
 * Copyright (c) 2007-2010  Projet RNRT SAPHIR (MIT license).
 * @author   Thomas Pornin <thomas.pornin@cryptolog.com>
 */

#ifndef SPH_SHAVITE_H__
#define SPH_SHAVITE_H__

#include <stddef.h>
#include "sph_types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPH_SIZE_shavite512   512

typedef struct {
	unsigned char buf[128];    /* first field, for alignment */
	size_t ptr;
	sph_u32 h[16];
	sph_u32 count0, count1, count2, count3;
} sph_shavite_big_context;

typedef sph_shavite_big_context sph_shavite512_context;

void sph_shavite512_init(void *cc);
void sph_shavite512(void *cc, const void *data, size_t len);
void sph_shavite512_close(void *cc, void *dst);

#ifdef __cplusplus
}
#endif

#endif

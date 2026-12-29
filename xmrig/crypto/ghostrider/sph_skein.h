/* $Id: sph_skein.h 253 2011-06-07 18:33:10Z tp $ */
/*
 * Skein-512 interface (64-bit / 512-bit subset for GhostRider).
 * Copyright (c) 2007-2010  Projet RNRT SAPHIR (MIT license).
 * @author   Thomas Pornin <thomas.pornin@cryptolog.com>
 */

#ifndef SPH_SKEIN_H__
#define SPH_SKEIN_H__

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include "sph_types.h"

#define SPH_SIZE_skein512   512

typedef struct {
	unsigned char buf[64];    /* first field, for alignment */
	size_t ptr;
	sph_u64 h0, h1, h2, h3, h4, h5, h6, h7;
	sph_u64 bcount;
} sph_skein_big_context;

typedef sph_skein_big_context sph_skein512_context;

void sph_skein512_init(void *cc);
void sph_skein512(void *cc, const void *data, size_t len);
void sph_skein512_close(void *cc, void *dst);

#ifdef __cplusplus
}
#endif

#endif

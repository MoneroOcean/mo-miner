/* $Id: sph_jh.h 216 2010-06-08 09:46:57Z tp $ */
/*
 * JH-512 interface (64-bit / x86-64 subset for GhostRider).
 * Copyright (c) 2007-2010  Projet RNRT SAPHIR (MIT license).
 * @author   Thomas Pornin <thomas.pornin@cryptolog.com>
 */

#ifndef SPH_JH_H__
#define SPH_JH_H__

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include "sph_types.h"

#define SPH_SIZE_jh512   512

typedef struct {
	unsigned char buf[64];    /* first field, for alignment */
	size_t ptr;
	sph_u64 H[16];
	sph_u64 block_count;
} sph_jh_context;

typedef sph_jh_context sph_jh512_context;

void sph_jh512_init(void *cc);
void sph_jh512(void *cc, const void *data, size_t len);
void sph_jh512_close(void *cc, void *dst);

#ifdef __cplusplus
}
#endif

#endif

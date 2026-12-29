/* $Id: sph_luffa.h 154 2010-04-26 17:00:24Z tp $ */
/*
 * Luffa-512 interface (512-bit / x86-64 subset for GhostRider).
 * Copyright (c) 2007-2010  Projet RNRT SAPHIR (MIT license).
 * @author   Thomas Pornin <thomas.pornin@cryptolog.com>
 */

#ifndef SPH_LUFFA_H__
#define SPH_LUFFA_H__

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include "sph_types.h"

#define SPH_SIZE_luffa512   512

typedef struct {
	unsigned char buf[32];    /* first field, for alignment */
	size_t ptr;
	sph_u32 V[5][8];
} sph_luffa512_context;

void sph_luffa512_init(void *cc);
void sph_luffa512(void *cc, const void *data, size_t len);
void sph_luffa512_close(void *cc, void *dst);

#ifdef __cplusplus
}
#endif

#endif

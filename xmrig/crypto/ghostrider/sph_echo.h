/* $Id: sph_echo.h 216 2010-06-08 09:46:57Z tp $ */
/*
 * ECHO-512 interface (512-bit / x86-64 subset for GhostRider).
 * Copyright (c) 2007-2010  Projet RNRT SAPHIR (MIT license).
 * @author   Thomas Pornin <thomas.pornin@cryptolog.com>
 */

#ifndef SPH_ECHO_H__
#define SPH_ECHO_H__

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include "sph_types.h"

#define SPH_SIZE_echo512   512

typedef struct {
	unsigned char buf[128];    /* first field, for alignment */
	size_t ptr;
	sph_u64 Vb[8][2];
	sph_u32 C0, C1, C2, C3;
} sph_echo_big_context;

typedef sph_echo_big_context sph_echo512_context;

void sph_echo512_init(void *cc);
void sph_echo512(void *cc, const void *data, size_t len);
void sph_echo512_close(void *cc, void *dst);

#ifdef __cplusplus
}
#endif
#endif

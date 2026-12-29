/* $Id: sph_shabal.h 175 2010-05-07 16:03:20Z tp $ */
/*
 * Shabal-512 interface (512-bit subset for GhostRider).
 * Copyright (c) 2007-2010  Projet RNRT SAPHIR (MIT license).
 * @author   Thomas Pornin <thomas.pornin@cryptolog.com>
 */

#ifndef SPH_SHABAL_H__
#define SPH_SHABAL_H__

#include <stddef.h>
#include "sph_types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPH_SIZE_shabal512 512

typedef struct {
  unsigned char buf[64]; /* first field, for alignment */
  size_t ptr;
  sph_u32 A[12], B[16], C[16];
  sph_u32 Whigh, Wlow;
} sph_shabal_context;

typedef sph_shabal_context sph_shabal512_context;

void sph_shabal512_init(void *cc);
void sph_shabal512(void *cc, const void *data, size_t len);
void sph_shabal512_close(void *cc, void *dst);

#ifdef __cplusplus
}
#endif

#endif
